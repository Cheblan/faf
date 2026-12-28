// Streams a calibration token ID matrix [n_seqs, seq_len] (raw int32 .ids.bin) through
// Mistral5Model/Mistral5Session in native BF16 prefill and dumps per-MoE-block
// (moe_lat [N_tok, 768] BF16 + moe_ids [N_tok, 10] int16) for downstream HT3 LDLQ calibration.
//
// Only 1.52 GiB per MoE layer for 1M tokens (42.6 GiB total across all 28 trunk layers vs
// 896 GiB for precomputed 512 x 4096 x 4096 FP32 W2 Hessians). Supports sequence-slice
// sharding (--start-seq / --n-seqs) across multiple hosts.

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "runtime/mistral5.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace faf;

int main(int argc, char **argv) {
    std::string weights_path;
    std::string ids_bin_path;
    std::string out_dir;
    int64_t total_seqs = 256;
    int64_t seq_len = 4096;
    int64_t start_seq = 0;
    int64_t n_seqs = -1;
    std::set<int64_t> only_blocks;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--ids-bin" && i + 1 < argc) ids_bin_path = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--total-seqs" && i + 1 < argc) total_seqs = std::stoll(argv[++i]);
        else if (a == "--seq-len" && i + 1 < argc) seq_len = std::stoll(argv[++i]);
        else if (a == "--start-seq" && i + 1 < argc) start_seq = std::stoll(argv[++i]);
        else if (a == "--n-seqs" && i + 1 < argc) n_seqs = std::stoll(argv[++i]);
        else if (a == "--blocks" && i + 1 < argc) {
            std::string s = argv[++i];
            size_t pos = 0;
            while (pos < s.size()) {
                size_t comma = s.find(',', pos);
                std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
                if (!tok.empty()) only_blocks.insert(std::stoll(tok));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        } else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }
    if (weights_path.empty() || ids_bin_path.empty() || out_dir.empty()) {
        std::fprintf(stderr,
                     "Usage: %s --weights <weights.faf> --ids-bin <calib.ids.bin> --out-dir <dir> "
                     "[--total-seqs 256] [--seq-len 4096] [--start-seq 0] [--n-seqs N] [--blocks 3,5,...]\n",
                     argv[0]);
        return 2;
    }
    if (n_seqs < 0) n_seqs = total_seqs - start_seq;
    FAF_CHECK(start_seq >= 0 && n_seqs > 0 && start_seq + n_seqs <= total_seqs, "invalid seq range");

    // Read token IDs [total_seqs, seq_len]
    std::vector<int32_t> all_ids(static_cast<size_t>(total_seqs * seq_len));
    {
        std::ifstream ifs(ids_bin_path, std::ios::binary);
        FAF_CHECK(ifs.good(), "failed to open ", ids_bin_path);
        ifs.read(reinterpret_cast<char *>(all_ids.data()), static_cast<std::streamsize>(all_ids.size() * 4));
        FAF_CHECK(ifs.good(), "short read on ", ids_bin_path);
    }

    std::filesystem::create_directories(out_dir);

    std::printf("Loading %s (BF16)...\n", weights_path.c_str());
    Mistral5Model model(weights_path, kernels::Act::BF16);
    const auto &dm = model.dims();
    FAF_CHECK(dm.exp_latent == 768 && dm.top_k == 10, "unexpected MoE dims");

    std::vector<int64_t> moe_blocks;
    for (int64_t bi = 0; bi < dm.n_blocks; ++bi) {
        if (dm.blocks[static_cast<size_t>(bi)].ffn == 'E') {
            if (only_blocks.empty() || only_blocks.count(bi)) moe_blocks.push_back(bi);
        }
    }
    FAF_CHECK(!moe_blocks.empty(), "no MoE blocks selected");
    std::printf("Selected %zu MoE blocks; running seqs [%lld, %lld) x %lld tokens = %lld tokens\n", moe_blocks.size(),
                (long long)start_seq, (long long)(start_seq + n_seqs), (long long)seq_len,
                (long long)(n_seqs * seq_len));

    // Open output files per selected MoE block (one BF16 lat file + one int16 ids file)
    struct LayerFiles {
        std::FILE *f_lat = nullptr;
        std::FILE *f_ids = nullptr;
    };
    std::map<int64_t, LayerFiles> files;
    const std::string suffix =
        (start_seq == 0 && n_seqs == total_seqs)
            ? ""
            : ("_s" + std::to_string(start_seq) + "_n" + std::to_string(n_seqs));
    for (int64_t bi : moe_blocks) {
        char buf_lat[512], buf_ids[512];
        std::snprintf(buf_lat, sizeof(buf_lat), "%s/blk_%02lld_lat%s.bf16", out_dir.c_str(), (long long)bi,
                      suffix.c_str());
        std::snprintf(buf_ids, sizeof(buf_ids), "%s/blk_%02lld_ids%s.i16", out_dir.c_str(), (long long)bi,
                      suffix.c_str());
        FILE *fl = std::fopen(buf_lat, "wb");
        FILE *fi = std::fopen(buf_ids, "wb");
        FAF_CHECK(fl && fi, "failed to open output files for blk ", bi);
        files[bi] = {fl, fi};
    }

    // Session sized tightly for 1 sequence of seq_len tokens (minimal KV pool memory!)
    Mistral5Session sess(model, /*capacity=*/seq_len + 64, /*max_chunk=*/seq_len, /*n_seqs=*/1,
                         /*use_mtp=*/false, /*pool_capacity=*/0, /*kv_q8=*/false);

    std::vector<uint16_t> host_lat(static_cast<size_t>(seq_len * dm.exp_latent));
    std::vector<int32_t> host_ids32(static_cast<size_t>(seq_len * dm.top_k));
    std::vector<int16_t> host_ids16(static_cast<size_t>(seq_len * dm.top_k));

    sess.set_moe_lat_hook([&](int64_t bi, const void *d_lat, const int32_t *d_ids, int64_t T, hipStream_t stream) {
        auto it = files.find(bi);
        if (it == files.end()) return;
        const size_t lat_elems = static_cast<size_t>(T * dm.exp_latent);
        const size_t id_elems = static_cast<size_t>(T * dm.top_k);
        FAF_HIP_CHECK(hipMemcpyAsync(host_lat.data(), d_lat, lat_elems * 2, hipMemcpyDeviceToHost, stream), "d2h lat");
        FAF_HIP_CHECK(hipMemcpyAsync(host_ids32.data(), d_ids, id_elems * 4, hipMemcpyDeviceToHost, stream), "d2h ids");
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync hook");
        for (size_t i = 0; i < id_elems; ++i) host_ids16[i] = static_cast<int16_t>(host_ids32[i]);
        FAF_CHECK(std::fwrite(host_lat.data(), 2, lat_elems, it->second.f_lat) == lat_elems, "write lat");
        FAF_CHECK(std::fwrite(host_ids16.data(), 2, id_elems, it->second.f_ids) == id_elems, "write ids");
    });

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> seq_tokens(static_cast<size_t>(seq_len));
    for (int64_t s = 0; s < n_seqs; ++s) {
        const int64_t sid = start_seq + s;
        std::memcpy(seq_tokens.data(), all_ids.data() + static_cast<size_t>(sid * seq_len),
                    static_cast<size_t>(seq_len) * 4);
        sess.reset(0);
        (void)sess.forward(seq_tokens, /*n_logits=*/1, /*seq=*/0);
        if ((s + 1) % 8 == 0 || s + 1 == n_seqs) {
            const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const double tok_s = static_cast<double>((s + 1) * seq_len) / el;
            const double eta_s = static_cast<double>((n_seqs - s - 1) * seq_len) / tok_s;
            std::printf("  [%3lld / %3lld seqs] %7lld tok | %7.1f tok/s | elapsed %5.1fs | ETA %5.1fs\n",
                        (long long)(s + 1), (long long)n_seqs, (long long)((s + 1) * seq_len), tok_s, el, eta_s);
            std::fflush(stdout);
        }
    }

    for (auto &[bi, lf] : files) {
        std::fclose(lf.f_lat);
        std::fclose(lf.f_ids);
    }
    const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("DONE: %lld seqs (%lld tokens) across %zu MoE blocks in %.1fs (%.1f tok/s)\n", (long long)n_seqs,
                (long long)(n_seqs * seq_len), moe_blocks.size(), total_s,
                static_cast<double>(n_seqs * seq_len) / total_s);
    return 0;
}
