#include "kernels/launch_lanes.hpp"

#include "common/check.hpp"

#include <algorithm>

extern "C" hipError_t __real_hipLaunchKernel(const void *kernel, dim3 grid, dim3 block, void **args, size_t lds_bytes,
                                             hipStream_t stream);

// Every <<<>>> and hipLaunchKernelGGL ends in hipLaunchKernel; the linker sends those calls here (--wrap).
extern "C" hipError_t __wrap_hipLaunchKernel(const void *kernel, dim3 grid, dim3 block, void **args, size_t lds_bytes,
                                             hipStream_t stream) {
    faf::kernels::LaunchLanes *lanes = faf::kernels::LaunchLanes::current();
    if (lanes == nullptr || lanes->stream() != stream)
        return __real_hipLaunchKernel(kernel, grid, block, args, lds_bytes, stream);
    return lanes->launch(kernel, grid, block, args, lds_bytes);
}

namespace faf::kernels {

thread_local LaunchLanes *LaunchLanes::current_ = nullptr;

LaunchLanes::LaunchLanes(hipStream_t stream, bool enabled) : stream_(stream), enabled_(enabled) {
    if (!enabled_) return;
    FAF_CHECK(current_ == nullptr, "LaunchLanes: already active on this thread");
    current_ = this;
}

LaunchLanes::~LaunchLanes() {
    if (enabled_) current_ = nullptr;
}

hipError_t LaunchLanes::launch(const void *kernel, dim3 grid, dim3 block, void **args, size_t lds_bytes) {
    Lane &l = lane_[cur_];
    const int behind = side_ ? std::max(l.prev, side_last_) : l.last;
    const bool any_order = behind < level_;
    if (!any_order) ++level_;
    if (side_) {
        side_last_ = level_;
    } else {
        l.prev = l.last;
        l.last = level_;
    }
    const hipError_t err = any_order ? hipExtLaunchKernel(kernel, grid, block, args, lds_bytes, stream_, nullptr,
                                                          nullptr, hipExtAnyOrderLaunch)
                                     : __real_hipLaunchKernel(kernel, grid, block, args, lds_bytes, stream_);
    // Leave a failed launch for the caller's hipGetLastError() check: no further launch may overwrite it.
    if (err != hipSuccess || cur_ != 0 || side_ || !forked_) return err;
    if (!started_) {
        started_ = true;
        lane_[1].last = lane_[1].prev = lane_[0].last;
    }
    if (!done_ && lane_[1].last < level_) issue_step();
    return err;
}

void LaunchLanes::issue_step() {
    cur_ = 1;
    done_ = !steps_(next_step_++);
    cur_ = 0;
}

void LaunchLanes::fork(Steps steps) {
    FAF_CHECK(enabled_ && !forked_ && level_ == 0, "LaunchLanes::fork: needs an enabled object without launches");
    steps_ = std::move(steps);
    forked_ = true;
}

void LaunchLanes::join() {
    FAF_CHECK(forked_ && started_ && cur_ == 0 && !side_, "LaunchLanes::join: no second lane to join");
    while (!done_) issue_step();
    lane_[0].last = lane_[0].prev = std::max(lane_[0].last, lane_[1].last);
    forked_ = false;
}

void LaunchLanes::begin_side() {
    FAF_CHECK(!side_, "LaunchLanes::beside_last: nested");
    side_ = true;
    side_last_ = 0;
}

void LaunchLanes::end_side() {
    side_ = false;
    Lane &l = lane_[cur_];
    l.last = std::max(l.last, side_last_);
}

}  // namespace faf::kernels
