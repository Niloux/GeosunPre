#pragma once
#include "core/runtime.h"
#include <cstddef>
#include <cstdint>

namespace geosun {
struct Vec3i {
  int32_t x = 0, y = 0, z = 0;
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
void SynchronizeStream(StreamHandle stream);

struct DeviceMemoryInfo {
  size_t free_bytes = 0, total_bytes = 0;
};
DeviceMemoryInfo QueryDeviceMemory();
bool TryQueryDeviceMemory(DeviceMemoryInfo& out) noexcept;
Json GpuInfo();
}  // namespace geosun
