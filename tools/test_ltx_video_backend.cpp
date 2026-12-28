// In-process test of the LTX-2.5 video backend (serve/video_backend.hpp's make_ltx_video_gen_backend):
// builds the connectors + joint video/audio DiT + conv-VAE stack, renders a GIF through the HTTP
// layer's entry point (VideoGen::generate_gif), and checks the GIF89a magic + that a bad request is
// rejected. The Gemma4Unified text encoder is unwired, so conditioning comes from pre-computed
// connector tokens: set STRIX_LTX2_TEST_TOKENS=<golden dir> (video_tokens.bin / audio_tokens.bin /
// text_mask.bin) or pass it as the last arg. This validates connectors-bypass -> flow-match DiT ->
// denorm -> conv-VAE -> GIF without the LLM server or the TE running.
//
// Usage: test_ltx_video_backend <ltx2_conn.faf> <ltx2_dit.faf> <ltx2_vae.faf> <ltx2_vae_norm.bin>
//                                [out.gif] [steps] [width] [height] [golden_tokens_dir]

#include "serve/video_backend.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    std::setvbuf(stdout, NULL, _IONBF, 0);  // unbuffered: progress must be visible when redirected to a file
    if (argc < 5) {
        std::fprintf(stderr,
                     "usage: test_ltx_video_backend <ltx2_conn.faf> <ltx2_dit.faf> <ltx2_vae.faf> "
                     "<ltx2_vae_norm.bin> [out.gif] [steps] [width] [height] [golden_tokens_dir]\n");
        return 2;
    }
    const std::string conn = argv[1], dit = argv[2], vae = argv[3], norm = argv[4];
    if (argc > 9) ::setenv("STRIX_LTX2_TEST_TOKENS", argv[9], 1);
    if (!::getenv("STRIX_LTX2_TEST_TOKENS")) {
        std::fprintf(stderr,
                     "test_ltx_video_backend: STRIX_LTX2_TEST_TOKENS (or golden_tokens_dir arg) is required "
                     "until the Gemma4 text encoder is wired\n");
        return 2;
    }

    auto backend = strix::make_ltx_video_gen_backend(conn, dit, vae, norm);
    std::printf("backend: %s\n", backend->describe().c_str());

    // Bad requests must throw: empty prompt, and a width that isn't a multiple of the VAE spatial scale.
    int rejected = 0;
    try {
        strix::VideoGenRequest bad;
        bad.prompt = "";
        backend->generate_gif(bad);
    } catch (const std::exception &) { ++rejected; }
    try {
        strix::VideoGenRequest bad;
        bad.prompt = "x";
        bad.width = 100;  // not a multiple of 32
        backend->generate_gif(bad);
    } catch (const std::exception &) { ++rejected; }
    std::printf("rejections (expect 2): %d\n", rejected);
    if (rejected != 2) return 1;

    strix::VideoGenRequest req;
    req.prompt = "test (conditioning from STRIX_LTX2_TEST_TOKENS)";
    req.width = (argc > 7) ? std::atoi(argv[7]) : 512;
    req.height = (argc > 8) ? std::atoi(argv[8]) : 512;
    req.num_frames = std::getenv("STRIX_LTX2_TEST_FRAMES") ? std::atoi(std::getenv("STRIX_LTX2_TEST_FRAMES")) : 49;
    req.steps = (argc > 6) ? std::atoi(argv[6]) : 32;
    req.seed = 1234;
    req.fps = 24;
    const std::vector<uint8_t> gif = backend->generate_gif(req);

    // GIF89a magic: "GIF89a" (47 49 46 38 39 61).
    static const char magic[6] = {'G', 'I', 'F', '8', '9', 'a'};
    if (gif.size() < 6 || std::memcmp(gif.data(), magic, 6) != 0) {
        std::fprintf(stderr, "test_ltx_video_backend: bad GIF (size %zu)\n", gif.size());
        return 1;
    }
    std::printf("generated GIF %zu bytes, magic ok\n", gif.size());

    if (argc > 5) {
        std::FILE *f = std::fopen(argv[5], "wb");
        if (f) {
            std::fwrite(gif.data(), 1, gif.size(), f);
            std::fclose(f);
            std::printf("wrote %s\n", argv[5]);
        }
    }

    // Audio: generate_wav returns the 48 kHz stereo WAV the joint DiT's audio stream decodes to (the
    // same DiT run as generate_gif — the backend caches the denoised latents). RIFF/WAVE magic check.
    const std::vector<uint8_t> wav = backend->generate_wav(req);
    if (wav.size() >= 12 && std::memcmp(wav.data(), "RIFF", 4) == 0 && std::memcmp(wav.data() + 8, "WAVE", 4) == 0) {
        std::printf("generated WAV %zu bytes, magic ok\n", wav.size());
        if (argc > 5) {
            std::string wav_path = argv[5];
            const size_t dot = wav_path.rfind('.');
            if (dot != std::string::npos) wav_path = wav_path.substr(0, dot) + ".wav";
            std::FILE *wf = std::fopen(wav_path.c_str(), "wb");
            if (wf) {
                std::fwrite(wav.data(), 1, wav.size(), wf);
                std::fclose(wf);
                std::printf("wrote %s\n", wav_path.c_str());
            }
        }
    } else {
        std::printf("no audio track (wav size %zu) — audio stack not loaded?\n", wav.size());
    }

    // MP4: generate_mp4 returns the h264+AAC MP4 (decoded frames + waveform muxed in-process via the
    // FFmpeg libraries). ftyp magic check (bytes 4..8 == "ftyp"). Empty when the build lacked FFmpeg or
    // the audio stack is absent (no PCM to mux).
    const std::vector<uint8_t> mp4 = backend->generate_mp4(req);
    if (mp4.size() >= 12 && std::memcmp(mp4.data() + 4, "ftyp", 4) == 0) {
        std::printf("generated MP4 %zu bytes, ftyp magic ok\n", mp4.size());
        if (argc > 5) {
            std::string mp4_path = argv[5];
            const size_t dot = mp4_path.rfind('.');
            if (dot != std::string::npos) mp4_path = mp4_path.substr(0, dot) + ".mp4";
            std::FILE *mf = std::fopen(mp4_path.c_str(), "wb");
            if (mf) {
                std::fwrite(mp4.data(), 1, mp4.size(), mf);
                std::fclose(mf);
                std::printf("wrote %s\n", mp4_path.c_str());
            }
        }
    } else {
        std::printf("no MP4 (size %zu) — build without FFmpeg, or audio stack absent?\n", mp4.size());
    }
    std::printf("test_ltx_video_backend: PASS\n");
    return 0;
}
