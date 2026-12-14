#pragma once

#include "runtime/device_buffer.hpp"

#include <cstdlib>
#include <cstring>

namespace strix {

// Session opt-in. The CPU still waits for the draft stream before consuming any result or
// reusing the buffers. Only the small, write-only final picks and candidates are mapped.
inline bool mtp_mapped_readback() {
    const char *flag = std::getenv("FAF_MTP_MAPPED_READBACK");
    if (!flag || std::strcmp(flag, "1") != 0) return false;
    int dev = 0, supported = 0;
    STRIX_HIP_CHECK(hipGetDevice(&dev), "MTP readback device");
    STRIX_HIP_CHECK(hipDeviceGetAttribute(&supported, hipDeviceAttributeCanMapHostMemory, dev),
                    "MTP host mapping support");
    return supported != 0;
}

template <typename T>
class MtpReadback {
public:
    void allocate(size_t n, const char *name, bool mapped) {
        STRIX_CHECK(!host_.get(), "MTP readback already allocated");
        STRIX_CHECK(n && n <= SIZE_MAX / sizeof(T), "MTP readback: invalid element count ", n);
        const unsigned flags = mapped ? hipHostMallocMapped | hipHostMallocCoherent : hipHostMallocDefault;
        host_ = PinnedHostBuffer(n * sizeof(T), std::string("batched host MTP ") + name, flags);
        if (mapped) {
            STRIX_HIP_CHECK(hipHostGetDevicePointer(&alias_, host_.get(), 0), "mapping MTP ", name);
            STRIX_CHECK(alias_ != nullptr, "null MTP device mapping for ", name);
        } else {
            device_ = DeviceBuffer<T>(n, std::string("batched MTP ") + name);
        }
    }

    T *get() const { return alias_ ? static_cast<T *>(alias_) : device_.get(); }

    // Enqueue the copy when staged. The returned pointer is readable only after stream synchronization.
    const T *enqueue(size_t n, hipStream_t stream) const {
        STRIX_CHECK(n && n <= host_.size() / sizeof(T), "MTP readback: invalid count ", n);
        if (!alias_)
            STRIX_HIP_CHECK(hipMemcpyAsync(host_.get(), device_.get(), n * sizeof(T), hipMemcpyDeviceToHost, stream),
                            "reading ", device_.name());
        return static_cast<const T *>(host_.get());
    }

private:
    DeviceBuffer<T> device_;
    PinnedHostBuffer host_;
    void *alias_ = nullptr;
};

}  // namespace strix
