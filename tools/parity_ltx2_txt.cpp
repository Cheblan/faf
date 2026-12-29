// LTX-2.5 Gemma4 text-encoder parity: run runtime/ltx2_txt's Ltx2Txt over a prompt's real token
// ids and compare the packed per-layer hidden states [L, 188160] against the golden TE dump
// (tools/gold_ltx2_txt.py's prompt_embeds.bin). This is the gate for the in-engine TE port.
//
// Usage: parity_ltx2_txt <ltx2_txt.faf> <real_ids.bin> <ref_prompt_embeds.bin> <ref_seq>
//   real_ids.bin        int32 [L] - the prompt's real (unpadded) token ids, left-padding stripped.
//   ref_prompt_embeds   fp32 [1, ref_seq, 188160] - the golden packed hidden states (bf16 values,
//                       exactly representable in fp32). Left-padded: the real tokens sit at the
//                       tail, so they are compared against ref[0, ref_seq-L : ref_seq, :].
//
// The engine is BF16; the golden is the bf16 torch result widened to fp32. Reports l2_rel + cos on
// the full packed tensor and per hidden-state (house gate: l2_rel < 1e-2, cos > 0.999).
//
// Why unpadded ids are valid: the reference runs the TE on the left-padded sequence with the pad
// positions masked out of attention. RoPE attention is relative (score depends on key-query
// position), so the real tokens' hidden states equal those of the TE run on the unpadded real
// tokens with plain causal attention - which is what Ltx2Txt::forward does (no pad mask needed).

#include "runtime/ltx2_txt.hpp"

#include <common/check.hpp>
#include <common/hip_check.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

std::vector<float> read_fp32(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    STRIX_CHECK(f.good(), "cannot open ", path);
    std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    STRIX_CHECK(buf.size() % 4 == 0, path, ": size ", buf.size(), " not a multiple of 4");
    std::vector<float> v(buf.size() / 4);
    std::memcpy(v.data(), buf.data(), v.size() * 4);
    return v;
}

std::vector<int32_t> read_i32(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    STRIX_CHECK(f.good(), "cannot open ", path);
    std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    STRIX_CHECK(buf.size() % 4 == 0, path, ": size ", buf.size(), " not a multiple of 4");
    std::vector<int32_t> v(buf.size() / 4);
    std::memcpy(v.data(), buf.data(), v.size() * 4);
    return v;
}

struct Cmp {
    double l2_rel = 0, cos = 0;
    bool pass = false;
};

Cmp cmp(const std::vector<float> &eng, const std::vector<float> &gold) {
    STRIX_CHECK(eng.size() == gold.size(), "size mismatch eng=", eng.size(), " gold=", gold.size());
    double se = 0, sg2 = 0, dot = 0, ne = 0;
    for (size_t i = 0; i < eng.size(); ++i) {
        const double d = (double)eng[i] - (double)gold[i];
        se += d * d;
        sg2 += (double)gold[i] * (double)gold[i];
        dot += (double)eng[i] * (double)gold[i];
        ne += (double)eng[i] * (double)eng[i];
    }
    Cmp c;
    c.l2_rel = std::sqrt(se / std::max(sg2, 1e-30));
    c.cos = dot / std::sqrt(std::max(ne * sg2, 1e-30));
    c.pass = c.l2_rel < 1e-2 && c.cos > 0.999;
    return c;
}

}  // namespace

int main(int argc, char **argv) {
    STRIX_CHECK(argc >= 5, "usage: parity_ltx2_txt <ltx2_txt.faf> <real_ids.bin> <ref_prompt_embeds.bin> <ref_seq> [pe_out.bin]");
    const std::string faf = argv[1], ids_path = argv[2], ref_path = argv[3];
    const int64_t ref_seq = std::stoll(argv[4]);

    const std::vector<int32_t> ids = read_i32(ids_path);
    const int64_t L = (int64_t)ids.size();
    STRIX_CHECK(L >= 1 && L <= ref_seq, "real ids count ", L, " not in [1, ", ref_seq, "]");
    const int64_t offset = ref_seq - L;  // left padding: real tokens at the tail
    std::printf("real tokens: L=%lld (ref positions %lld..%lld)\n", (long long)L, (long long)offset,
                (long long)ref_seq - 1);

    const std::vector<float> ref = read_fp32(ref_path);  // [1, ref_seq, 188160]
    const int64_t packed = 188160;
    STRIX_CHECK((int64_t)ref.size() == ref_seq * packed, "ref size ", ref.size(), " != ", ref_seq * packed);

    // ---- engine forward
    hipStream_t stream;
    STRIX_HIP_CHECK(hipStreamCreate(&stream), "parity: stream");
    void *d_ids;
    STRIX_HIP_CHECK(hipMalloc(&d_ids, (size_t)L * 4), "alloc ids");
    STRIX_HIP_CHECK(hipMemcpy(d_ids, ids.data(), (size_t)L * 4, hipMemcpyHostToDevice), "up ids");

    strix::Ltx2Txt txt(faf);
    std::printf("loaded %s: hidden=%lld layers=%lld inter=%lld vocab=%lld heads=%lld eps=%g embed_scale=%g\n",
                faf.c_str(), (long long)txt.dims().hidden, (long long)txt.dims().layers,
                (long long)txt.dims().inter, (long long)txt.dims().vocab, (long long)txt.dims().heads,
                txt.dims().eps, txt.dims().embed_scale);

    strix::Ltx2TxtScratchBuffers bufs;
    bufs.ensure(txt, L);
    const strix::Ltx2TxtScratch s = bufs.scratch();
    const auto t0 = std::chrono::steady_clock::now();
    txt.forward((const int32_t *)d_ids, L, s, stream);
    STRIX_HIP_CHECK(hipStreamSynchronize(stream), "parity: sync after forward");
    std::vector<float> pe;
    txt.pack(s, L, pe, stream);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("forward+pack: %.3f s, pe=%zu floats\n", secs, pe.size());
    STRIX_CHECK((int64_t)pe.size() == L * packed, "pe size ", pe.size(), " != ", L * packed);

    // Optional dump of the engine's packed output for offline analysis.
    if (argc >= 6) {
        std::ofstream po(argv[5], std::ios::binary);
        STRIX_CHECK(po.good(), "cannot open ", argv[5]);
        po.write((const char *)pe.data(), (std::streamsize)pe.size() * 4);
        std::printf("dumped engine pe -> %s\n", argv[5]);
    }

    // ---- compare the full packed tensor + per hidden-state
    std::vector<float> gold((size_t)L * packed);
    for (int64_t t = 0; t < L; ++t)
        std::memcpy(&gold[(size_t)t * packed], &ref[((size_t)(offset + t)) * packed], (size_t)packed * 4);

    const Cmp full = cmp(pe, gold);
    std::printf("%-28s l2_rel=%.6f cos=%.6f %s\n", "packed (all 49 hidden)", full.l2_rel, full.cos,
                full.pass ? "PASS" : "FAIL");

    // Per hidden-state l: pe[t, c*49 + l] vs gold at the same index. Stride-49 gather.
    int fails = full.pass ? 0 : 1;
    const int64_t H = txt.dims().hidden;
    double worst_l2 = 0, worst_cos = 1;
    int worst_l = -1;
    for (int64_t l = 0; l <= txt.dims().layers; ++l) {
        std::vector<float> e((size_t)L * H), g((size_t)L * H);
        for (int64_t t = 0; t < L; ++t)
            for (int64_t c = 0; c < H; ++c) {
                e[(size_t)t * H + c] = pe[(size_t)t * packed + (size_t)c * 49 + l];
                g[(size_t)t * H + c] = gold[(size_t)t * packed + (size_t)c * 49 + l];
            }
        const Cmp c = cmp(e, g);
        if (c.l2_rel > worst_l2) {
            worst_l2 = c.l2_rel;
            worst_cos = c.cos;
            worst_l = (int)l;
        }
        if (!c.pass) {
            std::printf("  hidden[%2lld] FAIL l2_rel=%.6f cos=%.6f\n", (long long)l, c.l2_rel, c.cos);
            ++fails;
        }
    }
    std::printf("worst hidden-state: l=%d l2_rel=%.6f cos=%.6f\n", worst_l, worst_l2, worst_cos);
    std::printf("done (%d errors)\n", fails);
    return fails ? 1 : 0;
}
