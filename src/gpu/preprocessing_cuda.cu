#include "gpu/preprocessing.h"
#include "gpu/device_cuda.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace geosun {
namespace {
struct PinnedBuffer {
  void* data = nullptr;
  size_t bytes = 0;
  ~PinnedBuffer() {
    if (data)
      cudaFreeHost(data);
  }
  void Reserve(size_t size) {
    if (size <= bytes)
      return;
    if (data)
      CudaCheck(cudaFreeHost(data));
    data = nullptr;
    bytes = 0;
    CudaCheck(cudaHostAlloc(&data, size, cudaHostAllocDefault));
    bytes = size;
  }
};
void Reserve(std::shared_ptr<DeviceBuffer>& buffer, size_t bytes) {
  if (!buffer || buffer->bytes < bytes || buffer.use_count() > 1)
    buffer = std::make_shared<DeviceBuffer>(bytes);
}
struct Weights {
  DeviceBuffer offsets, starts, values;
  Weights(const std::vector<ResizeCoefficients>& rows)
      : offsets((rows.size() + 1) * sizeof(int)), starts(rows.size() * sizeof(int)), values([&] {
          size_t n = 0;
          for (const auto& row : rows)
            n += row.values.size();
          return n * sizeof(int);
        }()) {
    std::vector<int> host_offsets{0}, host_starts, host_values;
    for (const auto& row : rows) {
      host_starts.push_back(row.start);
      host_values.insert(host_values.end(), row.values.begin(), row.values.end());
      host_offsets.push_back(int(host_values.size()));
    }
    CudaCheck(cudaMemcpy(offsets.data, host_offsets.data(), offsets.bytes, cudaMemcpyHostToDevice));
    CudaCheck(cudaMemcpy(starts.data, host_starts.data(), starts.bytes, cudaMemcpyHostToDevice));
    CudaCheck(cudaMemcpy(values.data, host_values.data(), values.bytes, cudaMemcpyHostToDevice));
  }
};
struct ResizePlan {
  Weights horizontal, vertical;
  ResizePlan(int input_w, int input_h, int output_w, int output_h)
      : horizontal(ResizeWeights(input_w, output_w)), vertical(ResizeWeights(input_h, output_h)) {}
};
__device__ uint8_t RoundPixel(int64_t sum) {
  return uint8_t(max(int64_t(0), min(int64_t(255), sum >> 22)));
}
__global__ void Horizontal(const uint8_t* input, uint8_t* output, int input_w, int output_w,
                           int height, const int* offsets, const int* starts,
                           const int* coefficients) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= output_w * height * 3)
    return;
  const int c = index % 3, x = (index / 3) % output_w, y = index / (3 * output_w);
  int64_t sum = int64_t(1) << 21;
  const int begin = offsets[x], end = offsets[x + 1];
  for (int k = begin; k < end; ++k)
    sum += int64_t(input[(y * input_w + starts[x] + k - begin) * 3 + c]) * coefficients[k];
  output[index] = RoundPixel(sum);
}
__global__ void VerticalNormalize(const uint8_t* input, float* output, int width, int height,
                                  const int* offsets, const int* starts, const int* coefficients,
                                  float3 mean, float3 deviation) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int pixels = width * height;
  if (index >= pixels * 3)
    return;
  const int c = index % 3, x = (index / 3) % width, y = index / (3 * width);
  int64_t sum = int64_t(1) << 21;
  const int begin = offsets[y], end = offsets[y + 1];
  for (int k = begin; k < end; ++k)
    sum += int64_t(input[((starts[y] + k - begin) * width + x) * 3 + c]) * coefficients[k];
  const float m = c == 0 ? mean.x : c == 1 ? mean.y : mean.z;
  const float d = c == 0 ? deviation.x : c == 1 ? deviation.y : deviation.z;
  output[c * pixels + index / 3] = (RoundPixel(sum) / 255.f - m) / d;
}
__global__ void NormalizePixels(const uint8_t* input, float* output, int pixels, float3 mean,
                                float3 deviation) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= pixels)
    return;
  output[i] = (input[3 * i] / 255.f - mean.x) / deviation.x;
  output[pixels + i] = (input[3 * i + 1] / 255.f - mean.y) / deviation.y;
  output[2 * pixels + i] = (input[3 * i + 2] / 255.f - mean.z) / deviation.z;
}
}  // namespace
struct ImagePreprocessor::Implementation {
  cudaStream_t stream;
  std::array<cudaEvent_t, 2> copied{nullptr, nullptr};
  std::array<PinnedBuffer, 2> host;
  cudaEvent_t pinned_copied = nullptr;
  size_t slot = 0;
  std::shared_ptr<DeviceBuffer> source, intermediate, normalized;
  const uint8_t* external_source = nullptr;
  std::map<std::array<int, 4>, std::unique_ptr<ResizePlan>> plans;
  int width = 0, height = 0;
  explicit Implementation(cudaStream_t value) : stream(value) {
    EnsureCudaDeviceOnCurrentThread();
    for (auto& ev : copied)
      CudaCheck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    CudaCheck(cudaEventCreateWithFlags(&pinned_copied, cudaEventDisableTiming));
  }
  ~Implementation() {
    cudaStreamSynchronize(stream);
    for (auto& ev : copied)
      if (ev)
        cudaEventDestroy(ev);
    if (pinned_copied)
      cudaEventDestroy(pinned_copied);
  }
};
ImagePreprocessor::ImagePreprocessor(StreamHandle stream)
    : impl_(std::make_unique<Implementation>(ToCudaStream(stream))) {}
ImagePreprocessor::~ImagePreprocessor() = default;
void ImagePreprocessor::Upload(ImageView rgb) {
  EnsureCudaDeviceOnCurrentThread();
  if (rgb.Empty() || rgb.type != PixelType::U8 || rgb.channels != 3)
    throw std::runtime_error("Expected contiguous RGB8 image");
  auto& p = *impl_;
  const size_t s = p.slot;
  p.slot ^= 1;
  CudaCheck(cudaEventSynchronize(p.copied[s]));
  const size_t bytes = rgb.ByteSize();
  p.host[s].Reserve(bytes);
  Reserve(p.source, bytes);
  std::memcpy(p.host[s].data, rgb.data, bytes);
  CudaCheck(
      cudaMemcpyAsync(p.source->data, p.host[s].data, bytes, cudaMemcpyHostToDevice, p.stream));
  CudaCheck(cudaEventRecord(p.copied[s], p.stream));
  p.external_source = nullptr;
  p.width = rgb.width;
  p.height = rgb.height;
}
void ImagePreprocessor::UploadPinned(const void* pinned_rgb, int width, int height) {
  EnsureCudaDeviceOnCurrentThread();
  if (!pinned_rgb || width <= 0 || height <= 0)
    throw std::runtime_error("Expected valid pinned RGB8 image");
  auto& p = *impl_;
  const size_t bytes = size_t(width) * size_t(height) * 3;
  Reserve(p.source, bytes);
  CudaCheck(cudaMemcpyAsync(p.source->data, pinned_rgb, bytes, cudaMemcpyHostToDevice, p.stream));
  CudaCheck(cudaEventRecord(p.pinned_copied, p.stream));
  p.external_source = nullptr;
  p.width = width;
  p.height = height;
}
void ImagePreprocessor::AttachDeviceRgb(const uint8_t* d_rgb, int width, int height) {
  EnsureCudaDeviceOnCurrentThread();
  if (!d_rgb || width <= 0 || height <= 0)
    throw std::runtime_error("Expected valid device RGB8 image");
  auto& p = *impl_;
  p.external_source = d_rgb;
  p.width = width;
  p.height = height;
}
void ImagePreprocessor::WaitUpload() {
  EnsureCudaDeviceOnCurrentThread();
  CudaCheck(cudaEventSynchronize(impl_->pinned_copied));
}
Tensor ImagePreprocessor::Normalize(int width, int height, const std::array<float, 3>& mean,
                                    const std::array<float, 3>& deviation) {
  EnsureCudaDeviceOnCurrentThread();
  auto& p = *impl_;
  const uint8_t* src_ptr = p.external_source ? p.external_source
                                             : (p.source ? static_cast<const uint8_t*>(p.source->data)
                                                         : nullptr);
  if (!src_ptr || p.width <= 0 || p.height <= 0)
    throw std::runtime_error("ImagePreprocessor::Normalize called before Upload");
  if (width <= 0 || height <= 0)
    throw std::invalid_argument("ImagePreprocessor::Normalize requires positive dimensions");
  for (int c = 0; c < 3; ++c) {
    if (!std::isfinite(mean[size_t(c)]) || !std::isfinite(deviation[size_t(c)]) ||
        deviation[size_t(c)] == 0.f)
      throw std::invalid_argument("ImagePreprocessor::Normalize received invalid mean/deviation");
  }
  const size_t count = size_t(width) * height;
  Reserve(p.normalized, count * 3 * sizeof(float));
  const auto m = make_float3(mean[0], mean[1], mean[2]),
             d = make_float3(deviation[0], deviation[1], deviation[2]);
  if (width == p.width && height == p.height)
    NormalizePixels<<<unsigned((count + 255) / 256), 256, 0, p.stream>>>(
        src_ptr, static_cast<float*>(p.normalized->data), int(count), m, d);
  else {
    const std::array<int, 4> key{p.width, p.height, width, height};
    auto found = p.plans.find(key);
    if (found == p.plans.end()) {
      if (p.plans.size() == 4) {
        CudaCheck(cudaStreamSynchronize(p.stream));
        p.plans.clear();
      }
      found = p.plans.emplace(key, std::make_unique<ResizePlan>(p.width, p.height, width, height))
                  .first;
    }
    const auto& plan = *found->second;
    const size_t horizontal = size_t(p.height) * width * 3;
    Reserve(p.intermediate, horizontal);
    Horizontal<<<unsigned((horizontal + 255) / 256), 256, 0, p.stream>>>(
        src_ptr, static_cast<uint8_t*>(p.intermediate->data), p.width, width, p.height,
        static_cast<const int*>(plan.horizontal.offsets.data),
        static_cast<const int*>(plan.horizontal.starts.data),
        static_cast<const int*>(plan.horizontal.values.data));
    CudaCheck(cudaGetLastError());
    VerticalNormalize<<<unsigned((count * 3 + 255) / 256), 256, 0, p.stream>>>(
        static_cast<const uint8_t*>(p.intermediate->data), static_cast<float*>(p.normalized->data),
        width, height, static_cast<const int*>(plan.vertical.offsets.data),
        static_cast<const int*>(plan.vertical.starts.data),
        static_cast<const int*>(plan.vertical.values.data), m, d);
  }
  CudaCheck(cudaGetLastError());
  Tensor result;
  result.shape = {1, 3, height, width};
  result.device = p.normalized;
  return result;
}
}  // namespace geosun
