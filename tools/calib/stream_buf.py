"""Reusable NVMe streaming buffers (os.preadv / os.pwritev) for multi-half GPTQ calibration.

Avoids np.memmap + ROCm PyTorch page-fault stalls / segfaults under heavy unified/discrete memory load:
each slice is read/written into a small reusable plain-RAM CPU tensor (e.g. 128 MiB per 2-seq batch)
using POSIX preadv/pwritev with zero mmap and zero per-batch fsync.
"""
import os
import torch


class StreamHalfFile:
    def __init__(self, path: str, n_seqs: int, seq_len: int, streams: int, d_model: int):
        self.path = path
        self.n_seqs = n_seqs
        self.shape_tail = (seq_len, streams, d_model)
        self.seq_bytes = seq_len * streams * d_model * 2  # bfloat16
        self.fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        os.ftruncate(self.fd, n_seqs * self.seq_bytes)
        self._bufs = {}

    def _scratch(self, cnt: int) -> torch.Tensor:
        t = self._bufs.get(cnt)
        if t is None:
            t = torch.empty((cnt, *self.shape_tail), dtype=torch.bfloat16)
            self._bufs[cnt] = t
        return t

    def read(self, b0: int, b1: int) -> torch.Tensor:
        cnt = b1 - b0
        t = self._scratch(cnt)
        mv = memoryview(t.view(torch.uint8).numpy().reshape(-1))
        need = cnt * self.seq_bytes
        off = b0 * self.seq_bytes
        pos = 0
        while pos < need:
            got = os.preadv(self.fd, [mv[pos:]], off + pos)
            if got <= 0:
                raise IOError(f"Short preadv on {self.path}: got {got} at {pos}/{need}")
            pos += got
        return t

    def write(self, b0: int, b1: int, t: torch.Tensor):
        t_c = t.contiguous()
        mv = memoryview(t_c.view(torch.uint8).numpy().reshape(-1))
        need = (b1 - b0) * self.seq_bytes
        off = b0 * self.seq_bytes
        pos = 0
        while pos < need:
            put = os.pwritev(self.fd, [mv[pos:]], off + pos)
            if put <= 0:
                raise IOError(f"Short pwritev on {self.path}: put {put} at {pos}/{need}")
            pos += put

    def flush(self):
        pass

    def close(self):
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1
        self._bufs.clear()


class RamHalfView:
    def __init__(self, tensor: torch.Tensor):
        self.t = tensor

    def read(self, b0: int, b1: int) -> torch.Tensor:
        return self.t[b0:b1]

    def write(self, b0: int, b1: int, val: torch.Tensor):
        self.t[b0:b1].copy_(val)

    def flush(self):
        pass

    def close(self):
        pass


def open_half_specs(n_seqs: int, stream_dir: str = "", out_dir: str = "", max_ram_seqs: int = 128, n_halves: int = 2):
    """Return (use_streaming, half_specs, stream_dir, half_paths)."""
    if n_seqs > max_ram_seqs:
        assert n_halves >= 2 and n_seqs % n_halves == 0, f"Streaming {n_halves}-chunk mode requires n_seqs divisible by {n_halves}, got {n_seqs}"
        chunk_n = n_seqs // n_halves
        sdir = stream_dir or os.path.join(out_dir, "_stream_buf")
        os.makedirs(sdir, exist_ok=True)
        specs = [(i * chunk_n, (i + 1) * chunk_n) for i in range(n_halves)]
        paths = [os.path.join(sdir, f"half_{i}.bin") for i in range(n_halves)]
        return True, specs, sdir, paths
    return False, [(0, n_seqs)], "", None
