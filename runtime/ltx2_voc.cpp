// LTX-2.5 vocoder runtime. See runtime/ltx2_voc.hpp for the structure + semantics.
//
// This file implements the load + the two foundational building blocks (conv1d, snakebeta). The
// ConvTranspose1d upsample, the Kaiser-sinc antialias up/down-sample, the causal MelSTFT and the full
// LTX2VocoderWithBWE forward are added as those kernels land.

#include "runtime/ltx2_voc.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/ltx2_voc.hpp"
#include "kernels/vision.hpp"

#include <algorithm>

namespace strix {

// ---------------------------------------------------------------- load

const uint16_t *Ltx2Voc::tensor(const std::string &name, std::vector<int64_t> shape) const {
    return w_->bf16(name, std::move(shape));
}

void Ltx2Voc::arena_reset(size_t need) {
    need = need + need / 2 + (1u << 20);
    if (!arena_ || arena_->size() < need) {
        size_t cap = std::max(need, arena_ ? arena_->size() * 2 : (size_t)1 << 22);
        arena_ = std::make_unique<DeviceBuffer<uint8_t>>(cap, "ltx2 voc scratch");
    }
    arena_off_ = 0;
}

void *Ltx2Voc::arena_alloc(size_t bytes) {
    arena_off_ = (arena_off_ + 255) & ~(size_t)255;
    STRIX_CHECK(arena_off_ + bytes <= arena_->size(), "Ltx2Voc: scratch overflow (want ", bytes, " B, cap ",
                arena_->size(), " B)");
    void *p = arena_->get() + arena_off_;
    arena_off_ += bytes;
    return p;
}

Ltx2Voc::Ltx2Voc(const std::string &faf, kernels::Act act) : act_(act) {
    const char *fn = "Ltx2Voc::Ltx2Voc";
    STRIX_CHECK(act == kernels::Act::BF16, fn, ": only BF16 is supported, got ", kernels::act_name(act));
    w_ = std::make_unique<FafDevice>(faf, 8);
    const FafFile &f = w_->file();

    // Load every tensor verbatim as BF16.
    for (const auto &t : f.tensors()) {
        STRIX_CHECK(t.encoding == FafEncoding::BF16, fn, ": ", t.name, " is not BF16");
        weights_[t.name] = tensor(t.name, t.shape);
    }
}

// ---------------------------------------------------------------- building blocks

void Ltx2Voc::conv1d(const void *x, int64_t L, int64_t Cin, int64_t Cout, int64_t k, int64_t d,
                     const std::string &wname, const std::string &bname, void *out, void *col,
                     hipStream_t stream) {
    const int64_t K = Cin * k;
    const int64_t p = (k - 1) * d / 2;  // PyTorch padding="same" symmetric pad for stride 1.
    const int64_t ld = (K % 16 == 0) ? K : ((K + 15) / 16) * 16;
    kernels::im2col_1d(x, col, L, Cin, k, d, p, ld, stream);
    const uint16_t *w = weights_.at(wname);
    kernels::vision_linear_bias(col, w, weights_.at(bname), out, L, Cout, ld, act_, stream);
}

void Ltx2Voc::snakebeta(const void *x, const std::string &aname, const std::string &bname, void *out, int64_t n,
                        int64_t C, hipStream_t stream) {
    kernels::snakebeta(x, weights_.at(aname), weights_.at(bname), out, n, C, 1e-9f, stream);
}

}  // namespace strix
