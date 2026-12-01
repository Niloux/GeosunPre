#include "gpu/device_cuda.h"
#include <stdexcept>
#include <string>

namespace geosun {
void CudaCheck(cudaError_t e) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(e));
}

ComputeEvent::ComputeEvent() {
  cudaEvent_t ev = nullptr;
  CudaCheck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
  native_ = ev;
}

ComputeEvent::~ComputeEvent() {
  if (native_)
    cudaEventDestroy(static_cast<cudaEvent_t>(native_));
}

ComputeEvent& ComputeEvent::operator=(ComputeEvent&& other) noexcept {
  if (this != &other) {
    if (native_)
      cudaEventDestroy(static_cast<cudaEvent_t>(native_));
    native_ = other.native_;
    other.native_ = nullptr;
  }
  return *this;
}

void ComputeEvent::Record(StreamHandle stream) {
  CudaCheck(cudaEventRecord(static_cast<cudaEvent_t>(native_), ToCudaStream(stream)));
}

void ComputeEvent::Synchronize() const {
  CudaCheck(cudaEventSynchronize(static_cast<cudaEvent_t>(native_)));
}

ComputeStream::ComputeStream() {
  cudaStream_t s = nullptr;
  CudaCheck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  native_ = s;
}

ComputeStream::~ComputeStream() {
  if (native_) {
    auto s = static_cast<cudaStream_t>(native_);
    cudaStreamSynchronize(s);
    cudaStreamDestroy(s);
  }
}

ComputeStream& ComputeStream::operator=(ComputeStream&& other) noexcept {
  if (this != &other) {
    if (native_) {
      auto s = static_cast<cudaStream_t>(native_);
      cudaStreamSynchronize(s);
      cudaStreamDestroy(s);
    }
    native_ = other.native_;
    other.native_ = nullptr;
  }
  return *this;
}

void ComputeStream::Synchronize() const {
  CudaCheck(cudaStreamSynchronize(static_cast<cudaStream_t>(native_)));
}

void ComputeStream::Wait(const ComputeEvent& event) const {
  CudaCheck(cudaStreamWaitEvent(static_cast<cudaStream_t>(native_), ToCudaEvent(event), 0));
}

DeviceBuffer::DeviceBuffer(size_t n) : bytes(n) {
  if (n)
    CudaCheck(cudaMalloc(&data, n));
}

DeviceBuffer::~DeviceBuffer() {
  if (data)
    cudaFree(data);
}

HostBuffer::HostBuffer(size_t n) : bytes(n) {
  if (n)
    CudaCheck(cudaHostAlloc(&data, n, cudaHostAllocDefault));
}

HostBuffer::~HostBuffer() {
  if (data)
    cudaFreeHost(data);
}

void CopyH2D(void* dst, const void* src, size_t bytes) {
  if (bytes)
    CudaCheck(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}

void CopyH2DAsync(void* dst, const void* src, size_t bytes, StreamHandle stream) {
  if (bytes)
    CudaCheck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, ToCudaStream(stream)));
}

void CopyD2HAsync(void* dst, const void* src, size_t bytes, StreamHandle stream) {
  if (bytes)
    CudaCheck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, ToCudaStream(stream)));
}

void CopyD2DAsync(void* dst, const void* src, size_t bytes, StreamHandle stream) {
  if (bytes)
    CudaCheck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, ToCudaStream(stream)));
}

void MemsetDevice(void* dst, int value, size_t bytes) {
  if (bytes)
    CudaCheck(cudaMemset(dst, value, bytes));
}

void MemsetDeviceAsync(void* dst, int value, size_t bytes, StreamHandle stream) {
  if (bytes)
    CudaCheck(cudaMemsetAsync(dst, value, bytes, ToCudaStream(stream)));
}

void SynchronizeStream(StreamHandle stream) {
  CudaCheck(cudaStreamSynchronize(ToCudaStream(stream)));
}

DeviceMemoryInfo QueryDeviceMemory() {
  DeviceMemoryInfo info;
  CudaCheck(cudaMemGetInfo(&info.free_bytes, &info.total_bytes));
  return info;
}

bool TryQueryDeviceMemory(DeviceMemoryInfo& out) noexcept {
  return cudaMemGetInfo(&out.free_bytes, &out.total_bytes) == cudaSuccess;
}

Json GpuInfo() {
  int count = 0;
  CudaCheck(cudaGetDeviceCount(&count));
  if (count < 1)
    throw std::runtime_error("No CUDA device");
  cudaDeviceProp p;
  CudaCheck(cudaGetDeviceProperties(&p, 0));
  size_t free_bytes = 0, total_bytes = 0;
  CudaCheck(cudaMemGetInfo(&free_bytes, &total_bytes));
  return {{"name", p.name},
          {"compute_capability", {p.major, p.minor}},
          {"memory_total", total_bytes},
          {"memory_free", free_bytes}};
}
}  // namespace geosun
