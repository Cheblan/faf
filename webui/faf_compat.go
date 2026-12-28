package main

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
)

// Mirrors formats/faf.hpp (kFafOldestVersion..kFafVersion and FafEncoding).
const (
	fafOldestVersion uint32 = 1
	fafLatestVersion uint32 = 7
	fafMaxIndexBytes uint64 = 16 << 20
)

var fafEncodingNames = map[uint8]string{
	1:  "q4",
	2:  "q4-chunk-major",
	3:  "bf16",
	4:  "f32",
	5:  "i64",
	6:  "q8",
	7:  "q8-chunk-major",
	8:  "q6",
	9:  "q5",
	10: "ht4",
	11: "mxfp4",
	12: "ht3",
}

var fafKnownArchs = []string{"qwen4moe", "qwen4exp", "mistral5"}

type fafHeaderInfo struct {
	Magic     string   `json:"magic"`
	Version   uint32   `json:"version"`
	Arch      string   `json:"arch"`
	Encodings []string `json:"encodings,omitempty"`
	Unknown   []uint8  `json:"unknown_encodings,omitempty"`
	Legacy    bool     `json:"legacy,omitempty"`
	Tensors   uint32   `json:"tensors,omitempty"`
}

func (info fafHeaderInfo) Summary() string {
	parts := []string{fmt.Sprintf("v%d", info.Version)}
	if info.Legacy {
		parts[0] = "legacy strixw"
	}
	if info.Arch != "" {
		parts = append(parts, info.Arch)
	}
	for _, enc := range []string{"ht3", "ht4", "mxfp4"} {
		if slices.Contains(info.Encodings, enc) {
			parts = append(parts, enc)
		}
	}
	return strings.Join(parts, " · ")
}

func readFafHeader(path string) (fafHeaderInfo, error) {
	f, err := os.Open(path)
	if err != nil {
		return fafHeaderInfo{}, err
	}
	defer f.Close()

	var hdr [128]byte
	if _, err := io.ReadFull(f, hdr[:]); err != nil {
		return fafHeaderInfo{}, fmt.Errorf("cannot read .faf header: %w", err)
	}
	magic := string(hdr[:8])
	if magic != "FASTASFK" && magic != "STRIXWT\x00" {
		return fafHeaderInfo{}, errors.New("not a valid .faf weights file (bad magic)")
	}
	info := fafHeaderInfo{
		Magic:   magic,
		Version: binary.LittleEndian.Uint32(hdr[8:12]),
		Legacy:  magic == "STRIXWT\x00",
	}
	indexBytes := binary.LittleEndian.Uint64(hdr[24:32])
	if indexBytes < 4 || indexBytes > fafMaxIndexBytes {
		return info, fmt.Errorf("invalid .faf index size (%d bytes)", indexBytes)
	}
	buf := make([]byte, indexBytes)
	if _, err := io.ReadFull(f, buf); err != nil {
		return info, fmt.Errorf("truncated .faf index: %w", err)
	}

	metaCount := binary.LittleEndian.Uint32(buf[0:4])
	off := uint64(4)
	for i := uint32(0); i < metaCount; i++ {
		if off+2 > indexBytes {
			return info, errors.New("truncated .faf metadata key")
		}
		klen := uint64(binary.LittleEndian.Uint16(buf[off : off+2]))
		off += 2
		if off+klen+4 > indexBytes {
			return info, errors.New("truncated .faf metadata value length")
		}
		key := string(buf[off : off+klen])
		off += klen
		vlen := uint64(binary.LittleEndian.Uint32(buf[off : off+4]))
		off += 4
		if off+vlen > indexBytes {
			return info, errors.New("truncated .faf metadata value")
		}
		val := string(buf[off : off+vlen])
		off += vlen
		if key == "arch" {
			info.Arch = val
		}
	}

	// Best-effort tensor encoding scan (legacy/minimal synthetic headers may omit tensors).
	if off+4 <= indexBytes {
		tensorCount := binary.LittleEndian.Uint32(buf[off : off+4])
		off += 4
		info.Tensors = tensorCount
		seen := make(map[uint8]bool)
		for i := uint32(0); i < tensorCount; i++ {
			if off+2 > indexBytes {
				break
			}
			nlen := uint64(binary.LittleEndian.Uint16(buf[off : off+2]))
			off += 2 + nlen
			if off+2 > indexBytes {
				break
			}
			enc := buf[off]
			dims := uint64(buf[off+1])
			off += 2
			if off+dims*8+18 > indexBytes {
				break
			}
			off += dims*8 + 16 // shape + group_size + experts
			parts := uint64(binary.LittleEndian.Uint16(buf[off : off+2]))
			off += 2
			ok := true
			for p := uint64(0); p < parts; p++ {
				if off+2 > indexBytes {
					ok = false
					break
				}
				slen := uint64(binary.LittleEndian.Uint16(buf[off : off+2]))
				off += 2 + slen + 16
				if off > indexBytes {
					ok = false
					break
				}
			}
			if !ok || off+1 > indexBytes {
				break
			}
			comps := uint64(buf[off])
			off += 1 + comps*25 // role(1) + offset(8) + bytes(8) + hash(8)
			if off > indexBytes {
				break
			}
			if !seen[enc] {
				seen[enc] = true
				if name, known := fafEncodingNames[enc]; known {
					info.Encodings = append(info.Encodings, name)
				} else {
					info.Unknown = append(info.Unknown, enc)
				}
			}
		}
		slices.Sort(info.Encodings)
		slices.Sort(info.Unknown)
	}
	return info, nil
}

// checkFafCompat validates that a local .faf weights file uses a container
// version and tensor encodings understood by this engine build.
func checkFafCompat(path string) (fafHeaderInfo, error) {
	info, err := readFafHeader(path)
	if err != nil {
		return info, err
	}
	if !info.Legacy && (info.Version < fafOldestVersion || info.Version > fafLatestVersion) {
		return info, fmt.Errorf("unsupported .faf format v%d (this engine supports v%d..v%d); update faf",
			info.Version, fafOldestVersion, fafLatestVersion)
	}
	if len(info.Unknown) > 0 {
		return info, fmt.Errorf("unsupported .faf tensor encoding(s) %v; update faf", info.Unknown)
	}
	if info.Arch != "" && !slices.Contains(fafKnownArchs, info.Arch) {
		return info, fmt.Errorf("unsupported model architecture %q (expected one of %s)",
			info.Arch, strings.Join(fafKnownArchs, ", "))
	}
	return info, nil
}
