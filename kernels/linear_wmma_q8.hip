#include "kernels/linear_wmma_impl.hiph"

namespace strix::kernels {

void linear_q8_wmma(const void *x, const Q8DeviceView &w, void *y, int64_t M, Act act, Act out_act, hipStream_t stream) {
    linear_wmma<8>("linear_q8_wmma", x, {w.q, w.scale, w.minv, w.N, w.K, w.G, w.layout}, y, M, act, out_act, stream);
}

}  // namespace strix::kernels
