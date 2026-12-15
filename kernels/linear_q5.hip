#include "kernels/linear_q5.hpp"

#include "common/hip_check.hpp"
#include "kernels/linear_q_common.hpp"

#include <cstdint>

namespace strix::kernels {

void linear_q5(const void *x, const Q5DeviceView &w, void *y, int64_t M, Act act, hipStream_t stream) {
    linear_q5(x, w, y, M, act, act, stream);
}

void linear_q5(const void *x, const Q5DeviceView &w, void *y, int64_t M, Act act, Act out_act, hipStream_t stream) {
    constexpr const char *fn = "linear_q5";
    linear_q_validate_dense<5>(fn, x, w, y, M, act, out_act);
    if (act == Act::F32) linear_q_launch_dense<5>(fn, static_cast<const float *>(x), w, static_cast<float *>(y), M, stream);
    else if (out_act == Act::F32)
        linear_q_launch_dense<5>(fn, static_cast<const uint16_t *>(x), w, static_cast<float *>(y), M, stream);
    else linear_q_launch_dense<5>(fn, static_cast<const uint16_t *>(x), w, static_cast<uint16_t *>(y), M, stream);
    STRIX_HIP_CHECK_LAUNCH(fn, " ", act_name(act), "->", act_name(out_act), " M=", M, " N=", w.N, " K=", w.K, " G=", w.G);
}

}  // namespace strix::kernels
