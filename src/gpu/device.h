#pragma once
#include "core/runtime.h"
#include <cstddef>
#include <cstdint>
#include <optional>

namespace geosun {
struct Vec3i {
  int32_t x = 0, y = 0, z = 0;
};
struct alignas(8) Vec2f {
  float x = 0.f, y = 0.f;
};
struct Vec3f {
  float x = 0.f, y = 0.f, z = 0.f;
};
struct alignas(16) Vec4f {
  float x = 0.f, y = 0.f, z = 0.f, w = 0.f;
};
struct Vec3d {
  double x = 0., y = 0., z = 0.;
};

struct StreamHandle {
  void* native = nullptr;
  explicit operator bool() const { return native != nullptr; }
};

class ComputeEvent {
  void* native_ = nullptr;

 public:
  ComputeEvent();
  ~ComputeEvent();
  ComputeEvent(const ComputeEvent&) = delete;
  ComputeEvent& operator=(const ComputeEvent&) = delete;
  ComputeEvent(ComputeEvent&& other) noexcept : native_(other.native_) { other.native_ = nullptr; }
  ComputeEvent& operator=(ComputeEvent&& other) noexcept;

  void Record(StreamHandle stream);
  void Synchronize() const;
  void* Native() const { return native_; }
};

class ComputeStream {
  void* native_ = nullptr;

 public:
  ComputeStream();
  ~ComputeStream();
  ComputeStream(const ComputeStream&) = delete;
  ComputeStream& operator=(const ComputeStream&) = delete;
  ComputeStream(ComputeStream&& other) noexcept : native_(other.native_) { other.native_ = nullptr; }
  ComputeStream& operator=(ComputeStream&& other) noexcept;

  StreamHandle Handle() const { return {native_}; }
  void Synchronize() const;
  void Wait(const ComputeEvent& event) const;
};

struct DeviceBuffer {
  void* data = nullptr;
  size_t bytes = 0;
  explicit DeviceBuffer(size_t bytes);
  ~DeviceBuffer();
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

// Page-locked host memory; model outputs and async transfers reuse these buffers.
struct HostBuffer {
  void* data = nullptr;
  size_t bytes = 0;
  explicit HostBuffer(size_t bytes);
  ~HostBuffer();
  HostBuffer(const HostBuffer&) = delete;
  HostBuffer& operator=(const HostBuffer&) = delete;
};

void CopyH2D(void* dst, const void* src, size_t bytes);
void CopyH2DAsync(void* dst, const void* src, size_t bytes, StreamHandle stream);
void CopyD2HAsync(void* dst, const void* src, size_t bytes, StreamHandle stream);
void CopyD2DAsync(void* dst, const void* src, size_t bytes, StreamHandle stream);
void MemsetDevice(void* dst, int value, size_t bytes);
void MemsetDeviceAsync(void* dst, int value, size_t bytes, StreamHandle stream);
void StreamWaitEvent(StreamHandle stream, const ComputeEvent& event);
void SynchronizeStream(StreamHandle stream);

struct DeviceMemoryInfo {
  size_t free_bytes = 0, total_bytes = 0;
};
struct CudaDeviceSelection {
  int device_index = 0;
  int device_count = 0;
  std::string name;
  int sm_major = 0;
  int sm_minor = 0;
  int sm_count = 0;
  size_t total_bytes = 0;
  size_t free_bytes = 0;
};

DeviceMemoryInfo QueryDeviceMemory();
bool TryQueryDeviceMemory(DeviceMemoryInfo& out) noexcept;
bool TryQueryDeviceComputeInfo(int& sm_count, int& sm_arch) noexcept;
bool HasFatalCudaError() noexcept;
Json GpuInfo();

std::optional<int> ParseGpuDeviceArg(const Arguments& args);
CudaDeviceSelection SelectCudaDevice(std::optional<int> requested_device = std::nullopt,
                                     int min_sm = 80);
CudaDeviceSelection SelectCudaDeviceFromArgs(const Arguments& args, int min_sm = 80);
int ActiveCudaDevice();
void EnsureCudaDeviceOnCurrentThread();
}  // namespace geosun
