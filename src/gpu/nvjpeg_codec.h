#pragma once
#include "gpu/device.h"
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace geosun {

struct JpegAppMarker {
  uint8_t marker = 0;
  std::vector<uint8_t> data;
};

struct JpegHeaderScan {
  int width = 0;
  int height = 0;
  int components = 0;
  std::array<int, 3> h_samp{2, 1, 1};
  std::array<int, 3> v_samp{2, 1, 1};
  std::vector<JpegAppMarker> non_exif_markers;
  bool supported_by_nvjpeg_encode = false;
};

JpegHeaderScan ScanJpegHeaderAndMarkers(const uint8_t* bytes, size_t size);
void SpliceNonExifMarkersIntoJpeg(const std::vector<uint8_t>& raw_jpeg,
                                  const std::vector<JpegAppMarker>& markers,
                                  std::vector<uint8_t>& out_jpeg);

class NvJpegPool {
 public:
  struct Slot {
    struct Impl;
    std::unique_ptr<Impl> impl;
    Slot();
    ~Slot();
    Slot(const Slot&) = delete;
    Slot& operator=(const Slot&) = delete;
    Slot(Slot&&) noexcept;
    Slot& operator=(Slot&&) noexcept;
    StreamHandle Stream() const noexcept;
  };

  class SlotGuard {
   public:
    SlotGuard() = default;
    SlotGuard(NvJpegPool* pool, size_t index) noexcept : pool_(pool), index_(index) {}
    ~SlotGuard();
    SlotGuard(const SlotGuard&) = delete;
    SlotGuard& operator=(const SlotGuard&) = delete;
    SlotGuard(SlotGuard&& other) noexcept : pool_(other.pool_), index_(other.index_) {
      other.pool_ = nullptr;
      other.index_ = 0;
    }
    SlotGuard& operator=(SlotGuard&& other) noexcept;

    Slot& Get() const noexcept { return pool_->slots_[index_]; }
    Slot& operator*() const noexcept { return Get(); }
    Slot* operator->() const noexcept { return &Get(); }
    StreamHandle Stream() const noexcept { return Get().Stream(); }
    explicit operator bool() const noexcept { return pool_ != nullptr; }

   private:
    NvJpegPool* pool_ = nullptr;
    size_t index_ = 0;
  };

  // stream_count == 0 derives slot count from ActiveHardwareProfile().NvJpegStreams().
  explicit NvJpegPool(size_t stream_count = 0);
  ~NvJpegPool();
  NvJpegPool(const NvJpegPool&) = delete;
  NvJpegPool& operator=(const NvJpegPool&) = delete;

  bool GpuAvailable() const noexcept { return gpu_available_; }
  size_t SlotCount() const noexcept { return slots_.size(); }
  SlotGuard AcquireSlot();

  // Decodes JPEG bytes into the slot's reusable interleaved RGB device buffer (pitch = out_w * 3).
  // Returns true when decoded on GPU via nvJPEG, false on libjpeg-turbo + H2D fallback.
  // Throws immediately on corrupt/truncated JPEG or fatal CUDA errors.
  bool DecodeToDeviceRgb(Slot& slot, const uint8_t* bytes, size_t size, int& out_w, int& out_h,
                         uint8_t*& d_rgb_out);

  // Encodes interleaved RGB device buffer (pitch = w * 3) into JPEG bytes with source-matched
  // chroma subsampling, EXIF APP1 stripped, and non-EXIF APP/COM markers spliced without duplicates.
  // Returns true when encoded on GPU via nvJPEG, false on libjpeg-turbo fallback.
  bool EncodeFromDeviceRgb(Slot& slot, const uint8_t* d_rgb, int w, int h, int quality,
                           const JpegHeaderScan& hdr, std::vector<uint8_t>& out_jpeg);

  uint64_t GpuDecoded() const noexcept { return gpu_decoded_.load(std::memory_order_relaxed); }
  uint64_t CpuFallbackDecoded() const noexcept {
    return cpu_fallback_decoded_.load(std::memory_order_relaxed);
  }
  uint64_t GpuEncoded() const noexcept { return gpu_encoded_.load(std::memory_order_relaxed); }
  uint64_t CpuFallbackEncoded() const noexcept {
    return cpu_fallback_encoded_.load(std::memory_order_relaxed);
  }

 private:
  void ReleaseSlot(size_t index) noexcept;

  int device_index_ = 0;
  bool gpu_available_ = false;
  std::vector<Slot> slots_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::vector<size_t> free_slots_;
  std::atomic<uint64_t> gpu_decoded_{0};
  std::atomic<uint64_t> cpu_fallback_decoded_{0};
  std::atomic<uint64_t> gpu_encoded_{0};
  std::atomic<uint64_t> cpu_fallback_encoded_{0};
};

}  // namespace geosun
