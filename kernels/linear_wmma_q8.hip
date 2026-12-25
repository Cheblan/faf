#include "kernels/linear_wmma_impl.hiph"

namespace faf::kernels {

void linear_q8_wmma(const void *x, const Q8DeviceView &w, void *y, int64_t M, Act act, Act out_act, hipStream_t stream) {
    linear_wmma<8>("linear_q8_wmma", x, {w.q, w.scale, w.minv, w.N, w.K, w.G, w.layout}, y, M, act, out_act, stream);
}

void linear_q8_wmma_packed(const uint16_t *x_packed, const Q8DeviceView &w, void *y, int64_t M, Act out_act,
                           hipStream_t stream, uint16_t *expand_ws, size_t expand_ws_bytes) {
    linear_wmma_packed<8>("linear_q8_wmma_packed", x_packed, {w.q, w.scale, w.minv, w.N, w.K, w.G, w.layout}, y, M,
                          out_act, stream, expand_ws, expand_ws_bytes);
}

void linear_q8_wmma_packed_relu2_pack_f16(const uint16_t *x_packed_in, const Q8DeviceView &w, uint16_t *x_packed_out,
                                          int64_t M, float clamp_scale, hipStream_t stream,
                                          uint16_t *expand_ws, size_t expand_ws_bytes) {
    linear_wmma_packed_relu2_pack<8>("linear_q8_wmma_packed_relu2_pack_f16", x_packed_in,
                                     {w.q, w.scale, w.minv, w.N, w.K, w.G, w.layout}, x_packed_out, M, clamp_scale,
                                     stream, expand_ws, expand_ws_bytes);
}

bool try_linear_q8_wmma_gdn_prep(const void *x, const Q8DeviceView &w, void *gp_out, int64_t M, const GdnPrepEpi &epi,
                                 hipStream_t stream) {
    return try_linear_wmma_gdn_prep<8>("try_linear_q8_wmma_gdn_prep", x, {w.q, w.scale, w.minv, w.N, w.K, w.G, w.layout},
                                       gp_out, M, epi, stream);
}

}  // namespace faf::kernels
