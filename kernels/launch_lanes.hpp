#pragma once

// Several in-order lanes in one HIP stream.
//
// Every ordinary launch carries the AQL barrier bit, so it waits for all earlier launches of its stream, related or
// not. hipExtAnyOrderLaunch leaves the bit out. When such a launch may then start is defined by the HSA Platform
// System Architecture Specification 1.2, section 2.9.2, not by the HIP documentation ("can be launched in any order"):
//   - a packet launches only after all preceding packets have completed their launch phase;
//   - with the barrier bit, only after all preceding packets have completed.
// So a launch without the bit still starts after everything the last launch with the bit waited for. Call an ordinary
// launch plus the any-order launches behind it a level: a launch may join the current level when everything it depends
// on is in an earlier one. LaunchLanes counts levels per lane and picks the flag, so each lane keeps its own order and
// different lanes overlap.
//
// While an enabled LaunchLanes exists, every kernel launch this thread makes on its stream passes through it (the
// linker wraps hipLaunchKernel, see CMakeLists.txt), so a function that issues several dependent kernels stays correct.
// Inside its lifetime do not issue copies, memsets or events on the stream: they are not tracked.
// Without one, launches go straight to hipLaunchKernel.

#include "common/hip_runtime.hpp"

#include <functional>
#include <utility>

namespace faf::kernels {

class LaunchLanes {
public:
    // Issues step k of the second lane and returns true, or returns false when there is no step k.
    using Steps = std::function<bool(int)>;

    LaunchLanes(hipStream_t stream, bool enabled);
    ~LaunchLanes();
    LaunchLanes(const LaunchLanes &) = delete;
    LaunchLanes &operator=(const LaunchLanes &) = delete;

    // Starts a second lane behind the next launch of the main lane: `steps` may use what that launch writes. From then
    // on the two lanes must not touch the same bytes (unless both only read) until join(). The steps are issued one at
    // a time behind the main lane's launches. Only with an enabled object, before its first launch.
    void fork(Steps steps);
    // Issues the steps that are left. The next launch waits for both lanes.
    void join();

    // Runs fn, whose launches depend neither on the previous launch of the current lane nor on another beside_last()
    // since then. The next launch of the lane waits for them. Without an active object it just runs fn.
    template <typename F>
    static void beside_last(F &&fn) {
        LaunchLanes *l = current_;
        if (l == nullptr) {
            std::forward<F>(fn)();
            return;
        }
        l->begin_side();
        std::forward<F>(fn)();
        l->end_side();
    }

    static LaunchLanes *current() { return current_; }
    hipStream_t stream() const { return stream_; }
    hipError_t launch(const void *kernel, dim3 grid, dim3 block, void **args, size_t lds_bytes);

private:
    struct Lane {
        int last = 0;  // level the next launch must be behind
        int prev = 0;  // the same without the last launch, for beside_last()
    };

    static thread_local LaunchLanes *current_;

    void begin_side();
    void end_side();
    void issue_step();

    hipStream_t stream_ = nullptr;
    bool enabled_ = false, forked_ = false, started_ = false, done_ = false;
    int level_ = 0;  // number of ordinary launches so far
    int cur_ = 0;    // lane being issued: 0 main, 1 second
    int next_step_ = 0;
    bool side_ = false;
    int side_last_ = 0;
    Lane lane_[2];
    Steps steps_;
};

}  // namespace faf::kernels
