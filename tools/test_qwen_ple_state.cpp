// Weight-free checks of tentative Qwen PLE and MTP state with the BF16 runtime kernels, and of whole sessions on a
// small random model: a session with a small chunk must give the bytes of one with a large chunk for the same forwards.
//   test_qwen_ple_state [--qwen4exp] [chunk...]
// --qwen4exp: the sessions run qwen4exp instead of qwen4moe. Its widths are fixed in the code, so the file is about 1.8 GB.
// chunk: the small chunks to compare, default 32 64 256 511.
#include "common/bf16.hpp"
#include "common/check.hpp"
#include "formats/faf.hpp"
#include "formats/ngram_table.hpp"
#include "kernels/norm.hpp"
#include "kernels/ple.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/qwen_verify.hpp"
#include "serve/qwen4exp_backend.hpp"
#include "serve/qwen4moe_backend.hpp"
#include "tools/test_support.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace faf;
using namespace faf::kernels;

namespace {

DeviceBuffer<uint16_t> words(size_t count, size_t seed) {
    std::vector<uint16_t> data(count);
    for (size_t i = 0; i < count; ++i) data[i] = (uint16_t)(0x3d80 + (i * 13 + i / 17 + seed) % 512);
    return DeviceBuffer<uint16_t>::from_host(data, "BF16 rows");
}

// Compare a chain of speculative decisions with a straight forward over exactly the accepted rows.
// The MTP input of each step reads the previous step's committed streams.
void ple_mtp() {
    constexpr int H = 2, d = 32, width = H * d, ld = width + d, taps = 3, dilation = 2, S = (taps - 1) * dilation;
    constexpr size_t row = width * sizeof(uint16_t);
    constexpr Act act = Act::BF16;
    struct Slot {
        DeviceBuffer<uint8_t> ple_state, mtp_prev, ple_state_spare, mtp_prev_spare;
        bool gdn_to_spare = false;
    };
    auto init = [](size_t n) { return DeviceBuffer<uint8_t>::from_host(std::vector<uint8_t>(n), "state"); };
    Slot ref{init(S * row), init(row), {}, {}};
    Slot sq{init(S * row), init(row), init(S * row), init(row)};
    auto w = DeviceBuffer<float>::from_host(std::vector<float>(width, 0.05f), "norm");
    auto conv = DeviceBuffer<float>::from_host(std::vector<float>(width * taps, 0.125f), "convolution");
    auto copy = [](void *dst, const void *src, size_t n) {
        FAF_HIP_CHECK(hipMemcpyAsync(dst, src, n, hipMemcpyDeviceToDevice, nullptr), "state copy");
    };
    constexpr struct { int rows, keep; } steps[] = {
        {6, 6}, {3, 0}, {4, 2}, {2, 1}, {1, 1}, {5, 0}, {6, 5}, {2, 2},
    };
    int seed = 0;
    for (const auto [rows, keep] : steps) {
        seed += 37;
        auto kv = words(rows * ld, seed);
        auto forward = [&](Slot &slot, int T, bool verify) {
            const PleShape sh{T, H, d, taps, dilation, ld};
            auto x = words(T * width, seed + 7);
            DeviceBuffer<uint16_t> hist((S + T) * width, "history"), prev(width, "MTP input");
            DeviceBuffer<float> sigma(H * T, "sigma");
            slot.gdn_to_spare = verify;
            ple_gate(kv.get(), x.get(), w.get(), w.get(), w.get(), slot.ple_state.get(), sh, 1e-5f, hist.get(),
                     sigma.get(), act, nullptr);
            ple_conv(hist.get(), sigma.get(), kv.get(), conv.get(), sh, x.get(), runtime::qwen_ple_state_out(slot),
                     act, nullptr);
            group_rmsnorm_zc(slot.mtp_prev.get(), w.get(), prev.get(), 1, H, d, 1e-5f, act, nullptr);
            copy(runtime::qwen_mtp_prev_out(slot), x.get() + (T - 1) * width, row);
            slot.gdn_to_spare = false;
            if (verify) {
                FAF_CHECK(slot.ple_state.to_host() == ref.ple_state.to_host(), "verify changed committed PLE");
                FAF_CHECK(slot.mtp_prev.to_host() == ref.mtp_prev.to_host(), "verify changed committed MTP");
                if (keep == rows) runtime::qwen_keep_ple_mtp(slot);
                else if (keep) {
                    copy(slot.ple_state.get(), hist.get() + keep * width, S * row);
                    copy(slot.mtp_prev.get(), x.get() + (keep - 1) * width, row);
                }
            }
            auto out = x.to_host();
            out.resize(keep * width);
            return std::make_pair(prev.to_host(), out);
        };
        auto speculative = forward(sq, rows, true);
        if (keep) FAF_CHECK(speculative == forward(ref, keep, false), "activation mismatch at ", rows, "/", keep);
        FAF_CHECK(sq.ple_state.to_host() == ref.ple_state.to_host(), "PLE mismatch at ", rows, "/", keep);
        FAF_CHECK(sq.mtp_prev.to_host() == ref.mtp_prev.to_host(), "MTP mismatch at ", rows, "/", keep);
    }
}

// Random Q8 weights: an attention layer with the PLE, a GDN layer and the MTP head.
template <typename Dims>
void write_random_model(const std::string &path, const std::string &arch, const Dims &D) {
    const std::string lm = "model.language_model.", fingerprint = "random";
    const int64_t n4 = D.H * D.d, slots = D.experts + 1;
    std::map<std::string, std::string> meta = {{"arch", arch}, {"globals", "yes"}, {"layers", "all"},
        {"layout", "random"}, {"shared_expert", "stacked"}, {"source_fingerprint", fingerprint}, {"top_k", std::to_string(D.top_k)},
        {"qsa_budget", std::to_string(D.qsa_budget)}, {"ple_taps", std::to_string(D.ple_taps)},
        {"ple_dil", std::to_string(D.ple_dil)}, {"trained_positions", std::to_string(D.trained_positions)},
        {"rope_theta", "10000000"}, {"rms_norm_eps", "0.000001"}};
    std::vector<FafTensor> ts;
    auto add = [&](const std::string &name, FafEncoding e, std::vector<int64_t> shape, int64_t group = 0) {
        FafTensor t;
        t.name = name, t.encoding = e, t.shape = std::move(shape), t.group_size = group;
        ts.push_back(std::move(t));
    };
    auto f32 = [&](const std::string &n, std::vector<int64_t> sh) { add(n, FafEncoding::F32, std::move(sh)); };
    auto q8 = [&](const std::string &n, int64_t N, int64_t K) { add(n, FafEncoding::Q8RowMajor, {N, K}, 64); };
    auto hc = [&](const std::string &p, bool inject) {
        q8(p + "mix_down", D.r + (inject ? D.H : 0), n4);
        add(p + "mix_up", FafEncoding::Q8ChunkMajor, {n4, D.r}, 64);
        f32(p + "hc_norm.weight", {n4});
    };
    auto layer = [&](const std::string &p, bool attention) {
        hc(p + "attn_hyper_connection.", true), hc(p + "mlp_hyper_connection.", true);
        if (attention) {
            const std::string a = p + "self_attn.";
            q8(a + "qkv", D.astride, D.d), q8(a + "o_proj.weight", D.d, D.hq * D.hd);
            f32(a + "q_norm.weight", {D.hd}), f32(a + "k_norm.weight", {D.hd});
            f32(a + "indexer.q_layernorm.weight", {D.idx_d}), f32(a + "indexer.k_layernorm.weight", {D.idx_d});
        } else {
            const std::string g = p + "linear_attn.";
            q8(g + "in_proj", D.gstride, D.d), q8(g + "out_proj.weight", D.d, D.gz);
            f32(g + "conv1d.weight", {D.conv_c, 1, 4}), f32(g + "A_log", {D.gv}), f32(g + "dt_bias", {D.gv});
            f32(g + "norm.weight", {128});
        }
        q8(p + "mlp.experts_gate_up", slots * 2 * D.inter, D.d), q8(p + "mlp.experts_down", slots * D.d, D.inter);
        add(p + "mlp.router", FafEncoding::BF16, {slots, D.d});
    };
    q8(lm + "embed_tokens.weight", D.vocab, D.d), q8("lm_head.weight", D.vocab, D.d);
    hc(lm + "hyper_connection_mixer.", false);
    layer(lm + "layers.0.", true), layer(lm + "layers.1.", false);
    const std::string ple = lm + "layers.0.ple.";
    q8(ple + "kv_proj", D.ple_ld, D.ple_e), f32(ple + "conv1d.weight", {n4, 1, D.ple_taps});
    for (const char *w : {"norm_key.weight", "norm_query.weight", "norm_conv.weight"}) f32(ple + w, {n4});
    q8("mtp.fc_embedding.weight", D.d, D.d), q8("mtp.fc_hidden.weight", D.d, D.d);
    f32("mtp.pre_fc_norm_embedding.weight", {D.d}), f32("mtp.pre_fc_norm_hidden.weight", {n4});
    hc("mtp.hyper_connection_mixer.", false);
    layer("mtp.layers.0.", true);

    FafWriter writer(path, meta, ts);
    std::mt19937_64 rng(20261231);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (size_t i = 0; i < writer.tensors().size(); ++i) {
        const FafTensor &t = writer.tensors()[i];
        const float amp = 0.9f / std::sqrt((float)t.shape.back());
        for (const FafComponent &c : t.components) {
            std::vector<uint8_t> raw(c.bytes);
            if (c.role == FafRole::Q) {
                for (size_t j = 0; j < raw.size(); j += 8) {
                    const uint64_t x = rng();
                    std::memcpy(raw.data() + j, &x, std::min<size_t>(8, raw.size() - j));
                }
            } else if (t.encoding == FafEncoding::F32) {
                for (size_t j = 0; j < raw.size(); j += 4) {
                    const float x = 0.1f * u(rng);
                    std::memcpy(raw.data() + j, &x, 4);
                }
            } else {
                for (size_t j = 0; j < raw.size(); j += 2) {
                    const uint16_t x = f32_to_bf16_bits(c.role == FafRole::Scale ? 2 * amp / 255
                                                        : c.role == FafRole::Min ? -amp : amp * u(rng));
                    std::memcpy(raw.data() + j, &x, 2);
                }
            }
            writer.write(i, c.role, raw.data(), raw.size());
        }
    }
    writer.finish();

    NgramTableInfo info;
    info.source_fingerprint = fingerprint;
    info.rows = info.params.table_rows = 16 * 17;
    info.row_dim = D.ple_e / 16;
    info.params.multipliers = {3, 7, 11};
    for (int i = 0; i < 16; ++i) info.params.vocab[i] = 17, info.params.offset[i] = i * 17;
    std::vector<uint16_t> rows(info.rows * info.row_dim);
    for (uint16_t &x : rows) x = f32_to_bf16_bits(0.05f * u(rng));
    NgramTableWriter table(path + ".ngram", info);
    table.write_rows(rows.data(), info.rows);
    table.finish();
}

// Four slots: prefill in forwards of at most `chunk` rows, then two rounds of draft, a verify of up to 64 rows over all
// slots, a full, partial or no accept, and one plain batched step. Returns every logit and every slot's exported state.
template <typename Backend>
std::vector<uint8_t> run_session(const typename Backend::Model &model, int64_t max_tokens, int64_t chunk, KvFormat kv) {
    using Session = typename Backend::Session;
    constexpr int kSlots = 4;
    Backend backend(model, 1024, max_tokens, true, 0, {}, kv, kSlots);
    FAF_CHECK(backend.max_verify_rows() == std::min<int64_t>(max_tokens, 64), "a verify budget of ",
              backend.max_verify_rows(), " rows for chunk ", max_tokens);
    Session &s = backend.session();
    std::vector<uint8_t> out;
    auto keep = [&](const std::vector<float> &v) {
        const auto *p = reinterpret_cast<const uint8_t *>(v.data());
        out.insert(out.end(), p, p + v.size() * 4);
    };
    auto ids = [](int64_t n, int64_t seed) {
        std::vector<int32_t> v((size_t)n);
        for (int64_t i = 0; i < n; ++i) v[(size_t)i] = (int32_t)((seed * 31 + i * 17) % 500);
        return v;
    };
    // The first slot fills whole chunks, the others end in 17, 18 and 19 rows.
    for (int q = 0; q < kSlots; ++q)
        for (int64_t n : {chunk, (int64_t)(16 + q)}) {
            std::vector<typename Session::BatchRun> run = {{q, ids(n, q + n), 1}};
            keep(s.forward_batch(run));
        }
    const int64_t rows = std::min<int64_t>(chunk, 64) / kSlots;
    for (int round = 0; round < 2; ++round) {
        std::vector<typename Session::MtpDraftRun> drafts;
        std::vector<typename Session::BatchRun> verify, step;
        for (int q = 0; q < kSlots; ++q) {
            drafts.push_back({q, 7 * q + round, 0, 1.0f});
            verify.push_back({q, ids(rows, 5 * q + round), rows});
            step.push_back({q, {90 + q}, 1});
        }
        for (const auto &d : s.forward_mtp_top2_batch(drafts)) keep({(float)d.best, d.best_v, d.second_v});
        keep(s.forward_batch_verify(verify));
        s.keep_verify(0, rows), s.keep_verify(1, 1), s.keep_verify(2, rows - 1), s.drop_verify(3);
        keep(s.forward_batch(step));
    }
    for (int q = 0; q < kSlots; ++q) {
        auto snapshot = s.make_snapshot(q);
        s.save(q, snapshot);
        const size_t at = out.size(), n = s.state_bytes(s.pos(q));
        out.resize(at + n);
        s.export_state(q, snapshot, out.data() + at, n);
    }
    return out;
}

template <typename Backend, typename Dims>
void small_chunk(const std::string &arch, const Dims &dims, const std::vector<int64_t> &chunks) {
    const test_support::TempDir dir("faf_small_chunk", arch);
    const std::string path = dir.path + "/random.faf";
    write_random_model(path, arch, dims);
    const typename Backend::Model model(path, path + ".ngram", Act::BF16);
    for (const int64_t chunk : chunks)
        for (const KvFormat kv : {KvFormat::Act, KvFormat::Q8}) {
            const char *name = kv == KvFormat::Q8 ? "q8" : "bf16";
            const auto small = run_session<Backend>(model, chunk, chunk, kv);
            const auto large = run_session<Backend>(model, 1024, chunk, kv);
            FAF_CHECK(small == large, arch, " kv ", name, ": chunk ", chunk, " differs from chunk 1024 in ",
                      small.size() == large.size() ? "bytes" : "size");
            const size_t digest = std::hash<std::string_view>{}({(const char *)small.data(), small.size()});
            std::printf("PASS: %s kv %s: chunk %lld gives the %zu bytes of chunk 1024, digest %016zx\n", arch.c_str(),
                        name, (long long)chunk, small.size(), digest);
        }
}

}  // namespace

int main(int argc, char **argv) {
    try {
        bool qwen4exp = false;
        std::vector<int64_t> chunks;
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--qwen4exp") qwen4exp = true;
            else chunks.push_back(std::atoll(argv[i]));
        }
        if (chunks.empty()) chunks = {32, 64, 256, 511};
        for (const int64_t c : chunks) FAF_CHECK(c >= 8 && c <= 512, "chunk ", c, ", expected 8..512");
        ple_mtp();
        std::puts("PASS: Qwen PLE and MTP state and accepted activations match after full, partial and dropped verifies");
        if (qwen4exp) {
            Qwen4ExpDims D;
            D.experts = 12;
            small_chunk<Qwen4ExpBackend>("qwen4exp", D, chunks);
        } else {
            Qwen4MoeDims D;
            D.d = 128, D.r = 64, D.vocab = 512, D.experts = 8, D.inter = 128, D.top_k = 2, D.qsa_budget = 128;
            D.gk = 2, D.gv = 4, D.gz = D.gv * 128, D.conv_c = 2 * D.gk * 128 + D.gz, D.gstride = D.conv_c + D.gz + 2 * D.gv;
            D.hq = 2, D.hkv = 1, D.idx_col = 2 * (D.hq + D.hkv) * D.hd, D.astride = D.idx_col + (D.idx_h + 1) * D.idx_d;
            D.ple_e = D.d, D.ple_ld = (D.H + 1) * D.d;
            small_chunk<Qwen4MoeBackend>("qwen4moe", D, chunks);
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
