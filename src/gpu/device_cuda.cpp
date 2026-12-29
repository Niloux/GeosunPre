#include "gpu/device_cuda.h"
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>

namespace geosun {
namespace {
std::atomic<int> g_active_cuda_device{-1};
std::mutex g_cuda_device_mutex;
thread_local int g_tls_cuda_device = -1;

int ParseDeviceOrdinal(const std::string& raw, const char* source) {
  if (raw.empty())
    throw std::invalid_argument(std::string(source) + " must not be empty");
  size_t pos = 0;
  int idx = -1;
  try {
    idx = std::stoi(raw, &pos, 10);
  } catch (const std::exception&) {
    throw std::invalid_argument(std::string("Invalid CUDA device index in ") + source + ": " + raw);
  }
  if (pos != raw.size() || idx < 0)
    throw std::invalid_argument(std::string("Invalid CUDA device index in ") + source + ": " + raw);
  return idx;
}

std::optional<int> ReadEnvDeviceOverride() {
  for (const char* var : {"GEOSUN_GPU_DEVICE", "GSPLAT_GPU_DEVICE"}) {
#ifdef _WIN32
    char* raw = nullptr;
    size_t len = 0;
    if (_dupenv_s(&raw, &len, var) == 0 && raw) {
      std::string val(raw);
      std::free(raw);
      if (!val.empty())
        return ParseDeviceOrdinal(val, var);
    }
#else
    if (const char* val = std::getenv(var); val && *val)
      return ParseDeviceOrdinal(val, var);
#endif
  }
  return std::nullopt;
}

CudaDeviceSelection DescribeDevice(int index, int count, const cudaDeviceProp& prop) {
  CudaCheck(cudaSetDevice(index));
  g_tls_cuda_device = index;
  size_t free_bytes = 0, total_bytes = 0;
  CudaCheck(cudaMemGetInfo(&free_bytes, &total_bytes));
  return CudaDeviceSelection{index,       count,       prop.name,  prop.major,
                             prop.minor,  prop.multiProcessorCount, total_bytes, free_bytes};
}
}  // namespace

std::optional<int> ParseGpuDeviceArg(const Arguments& args) {
  const std::string raw = args.Get("--gpu");
  if (raw.empty())
    return std::nullopt;
  return ParseDeviceOrdinal(raw, "--gpu");
}

CudaDeviceSelection SelectCudaDevice(std::optional<int> requested_device, int min_sm) {
  std::lock_guard<std::mutex> lock(g_cuda_device_mutex);
  int count = 0;
  CudaCheck(cudaGetDeviceCount(&count));
  if (count < 1)
    throw std::runtime_error("No CUDA device");

  const std::optional<int> chosen = requested_device ? requested_device : ReadEnvDeviceOverride();
  if (chosen) {
    if (*chosen < 0 || *chosen >= count) {
      throw std::runtime_error("CUDA device index " + std::to_string(*chosen) +
                               " out of range (available: 0.." + std::to_string(count - 1) + ")");
    }
    cudaDeviceProp p{};
    CudaCheck(cudaGetDeviceProperties(&p, *chosen));
    const int sm = p.major * 10 + p.minor;
    if (min_sm > 0 && sm < min_sm) {
      throw std::runtime_error("Selected CUDA device " + std::to_string(*chosen) + " (" + p.name +
                               ") has SM " + std::to_string(p.major) + "." +
                               std::to_string(p.minor) + ", below required SM " +
                               std::to_string(min_sm / 10) + "." + std::to_string(min_sm % 10));
    }
    const auto info = DescribeDevice(*chosen, count, p);
    g_active_cuda_device.store(info.device_index, std::memory_order_release);
    return info;
  }

  int best_index = -1;
  cudaDeviceProp best_prop{};
  for (int i = 0; i < count; ++i) {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, i) != cudaSuccess) {
      (void)cudaGetLastError();
      continue;
    }
    const int sm = p.major * 10 + p.minor;
    if (min_sm > 0 && sm < min_sm)
      continue;
    const int best_sm = best_prop.major * 10 + best_prop.minor;
    const bool is_better =
        best_index < 0 || p.totalGlobalMem > best_prop.totalGlobalMem ||
        (p.totalGlobalMem == best_prop.totalGlobalMem &&
         (sm > best_sm || (sm == best_sm && i < best_index)));
    if (is_better) {
      best_index = i;
      best_prop = p;
    }
  }
  if (best_index < 0) {
    throw std::runtime_error("No CUDA device meets minimum compute capability SM " +
                             std::to_string(min_sm / 10) + "." + std::to_string(min_sm % 10));
  }
  const auto best = DescribeDevice(best_index, count, best_prop);
  g_active_cuda_device.store(best.device_index, std::memory_order_release);
  return best;
}

CudaDeviceSelection SelectCudaDeviceFromArgs(const Arguments& args, int min_sm) {
  return SelectCudaDevice(ParseGpuDeviceArg(args), min_sm);
}

int ActiveCudaDevice() {
  int dev = g_active_cuda_device.load(std::memory_order_acquire);
  if (dev < 0)
    dev = SelectCudaDevice(std::nullopt, 0).device_index;
  return dev;
}

void EnsureCudaDeviceOnCurrentThread() {
  const int dev = ActiveCudaDevice();
  if (g_tls_cuda_device != dev) {
    CudaCheck(cudaSetDevice(dev));
    g_tls_cuda_device = dev;
  }
}

void CudaCheck(cudaError_t e) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(e));
}

bool IsFatalCudaError(cudaError_t err) noexcept {
  switch (err) {
    case cudaErrorIllegalAddress:
    case cudaErrorLaunchFailure:
    case cudaErrorIllegalInstruction:
    case cudaErrorMisalignedAddress:
    case cudaErrorAssert:
    case cudaErrorHardwareStackError:
    case cudaErrorUnknown:
    case cudaErrorDeviceUninitialized:
    case cudaErrorContextIsDestroyed:
      return true;
    default:
      return false;
  }
}

bool HasFatalCudaError() noexcept { return IsFatalCudaError(cudaPeekAtLastError()); }

ComputeEvent::ComputeEvent() {
  EnsureCudaDeviceOnCurrentThread();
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
  EnsureCudaDeviceOnCurrentThread();
  CudaCheck(cudaEventRecord(static_cast<cudaEvent_t>(native_), ToCudaStream(stream)));
}

void ComputeEvent::Synchronize() const {
  EnsureCudaDeviceOnCurrentThread();
  CudaCheck(cudaEventSynchronize(static_cast<cudaEvent_t>(native_)));
}

ComputeStream::ComputeStream() {
  EnsureCudaDeviceOnCurrentThread();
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
  EnsureCudaDeviceOnCurrentThread();
  CudaCheck(cudaStreamSynchronize(static_cast<cudaStream_t>(native_)));
}

void ComputeStream::Wait(const ComputeEvent& event) const {
  EnsureCudaDeviceOnCurrentThread();
  CudaCheck(cudaStreamWaitEvent(static_cast<cudaStream_t>(native_), ToCudaEvent(event), 0));
}

void StreamWaitEvent(StreamHandle stream, const ComputeEvent& event) {
  EnsureCudaDeviceOnCurrentThread();
  CudaCheck(cudaStreamWaitEvent(ToCudaStream(stream), ToCudaEvent(event), 0));
}

DeviceBuffer::DeviceBuffer(size_t n) : bytes(n) {
  if (n) {
    EnsureCudaDeviceOnCurrentThread();
    CudaCheck(cudaMalloc(&data, n));
  }
}

DeviceBuffer::~DeviceBuffer() {
  if (data)
    cudaFree(data);
}

HostBuffer::HostBuffer(size_t n) : bytes(n) {
  if (n) {
    EnsureCudaDeviceOnCurrentThread();
    CudaCheck(cudaHostAlloc(&data, n, cudaHostAllocDefault));
  }
}

HostBuffer::~HostBuffer() {
  if (data)
    cudaFreeHost(data);
}

void CopyH2D(void* dst, const void* src, size_t bytes) {
  if (bytes) {
    EnsureCudaDeviceOnCurrentThread();
    CudaCheck(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    // Pageable-source cudaMemcpy returns once staging completes on stream 0 without ordering
    // cudaStreamNonBlocking consumers; synchronize stream 0 so all streams see the upload.
    CudaCheck(cudaStreamSynchronize(nullptr));
  }
}

void CopyH2DAsync(void* dst, const void* src, size_t bytes, StreamHandle stream) {
  if (bytes) {
    EnsureCudaDeviceOnCurrentThread();
    CudaCheck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, ToCudaStream(stream)));
  }
}

void CopyD2HAsync(void* dst, const void* src, size_t bytes, StreamHandle stream) {
  if (bytes) {
    EnsureCudaDeviceOnCurrentThread();
    CudaCheck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, ToCudaStream(stream)));
  }
}

void CopyD2DAsync(void* dst, const void* src, size_t bytes, StreamHandle stream) {
  if (bytes) {
    EnsureCudaDeviceOnCurrentThread();
    CudaCheck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, ToCudaStream(stream)));
  }
}

void MemsetDevice(void* dst, int value, size_t bytes) {
  if (bytes) {
    EnsureCudaDeviceOnCurrentThread();
    CudaCheck(cudaMemset(dst, value, bytes));
    // Keep synchronous semantics across cudaStreamNonBlocking consumers.
    CudaCheck(cudaStreamSynchronize(nullptr));
  }
}

void MemsetDeviceAsync(void* dst, int value, size_t bytes, StreamHandle stream) {
  if (bytes) {
    EnsureCudaDeviceOnCurrentThread();
    CudaCheck(cudaMemsetAsync(dst, value, bytes, ToCudaStream(stream)));
  }
}

void SynchronizeStream(StreamHandle stream) {
  EnsureCudaDeviceOnCurrentThread();
  CudaCheck(cudaStreamSynchronize(ToCudaStream(stream)));
}

DeviceMemoryInfo QueryDeviceMemory() {
  EnsureCudaDeviceOnCurrentThread();
  DeviceMemoryInfo info;
  CudaCheck(cudaMemGetInfo(&info.free_bytes, &info.total_bytes));
  return info;
}

namespace {
bool TryEnsureActiveDevice(int& out_dev) noexcept {
  int dev = g_active_cuda_device.load(std::memory_order_acquire);
  if (dev < 0) {
    try {
      dev = ActiveCudaDevice();
    } catch (...) {
      return false;
    }
  }
  if (g_tls_cuda_device != dev) {
    if (cudaSetDevice(dev) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    g_tls_cuda_device = dev;
  }
  out_dev = dev;
  return true;
}
}  // namespace

bool TryQueryDeviceMemory(DeviceMemoryInfo& out) noexcept {
  int dev = -1;
  if (!TryEnsureActiveDevice(dev))
    return false;
  if (cudaMemGetInfo(&out.free_bytes, &out.total_bytes) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

bool TryQueryDeviceComputeInfo(int& sm_count, int& sm_arch) noexcept {
  int dev = -1;
  if (!TryEnsureActiveDevice(dev))
    return false;
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  sm_count = p.multiProcessorCount;
  sm_arch = p.major * 10 + p.minor;
  return true;
}

Json GpuInfo() {
  int count = 0;
  CudaCheck(cudaGetDeviceCount(&count));
  if (count < 1)
    throw std::runtime_error("No CUDA device");
  const int dev = ActiveCudaDevice();
  EnsureCudaDeviceOnCurrentThread();
  cudaDeviceProp p{};
  CudaCheck(cudaGetDeviceProperties(&p, dev));
  size_t free_bytes = 0, total_bytes = 0;
  CudaCheck(cudaMemGetInfo(&free_bytes, &total_bytes));
  return {{"device_index", dev},
          {"device_count", count},
          {"name", p.name},
          {"compute_capability", {p.major, p.minor}},
          {"memory_total", total_bytes},
          {"memory_free", free_bytes}};
}
}  // namespace geosun
