#include "gpu/inference.h"
#include "gpu/device_cuda.h"
#include <algorithm>
#include <cmath>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/iterator/transform_input_iterator.cuh>
#include <limits>
#include <math_constants.h>
#include <numeric>

namespace geosun {
namespace {
struct ExpShift {
  const float* highest;
  __device__ double operator()(float value) const { return exp(double(value) - *highest); }
};
// Order-preserving 64-bit descending sort key matching:
//   a.value > b.value || (a.value == b.value && a.index < b.index)
__device__ __forceinline__ uint64_t PackPeakKey(float value, uint32_t index) {
  const float normalized = (value == 0.0f) ? 0.0f : value;
  const uint32_t bits = __float_as_uint(normalized);
  const uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  const uint32_t ordered_val = bits ^ mask;
  return (uint64_t(ordered_val) << 32) | uint64_t(~index);
}
__global__ void Candidates(const float* logits, const uint8_t* valid_mask, uint64_t* keys,
                           uint32_t* indices, uint32_t* count, int w, int h) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= w * h)
    return;
  const int x = i % w, y = i / w;
  const float value = logits[i];
  bool maximum = true;
  for (int dy = -1; dy <= 1; ++dy)
    for (int dx = -1; dx <= 1; ++dx) {
      const int xx = x + dx, yy = y + dy;
      if (xx >= 0 && yy >= 0 && xx < w && yy < h && logits[yy * w + xx] > value)
        maximum = false;
    }
  if (maximum && isfinite(value) && (!valid_mask || valid_mask[i] != 0)) {
    const uint32_t slot = atomicAdd(count, 1u);
    keys[slot] = PackPeakKey(value, uint32_t(i));
    indices[slot] = uint32_t(i);
  }
}
__global__ void Subpixel(const float* logits, const uint32_t* peak_indices, float* output,
                         int count, int w, int h, const float* highest, const double* total) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const uint32_t id = peak_indices[i];
  const int x = int(id % w), y = int(id / w);
  double local_max = -CUDART_INF;
  for (int dy = -1; dy <= 1; ++dy)
    for (int dx = -1; dx <= 1; ++dx) {
      const int xx = x + dx, yy = y + dy;
      if (xx < 0 || yy < 0 || xx >= w || yy >= h)
        continue;
      local_max = fmax(local_max, double(logits[yy * w + xx]) / .5);
    }
  double mass = 0, ox = 0, oy = 0;
  for (int dy = -1; dy <= 1; ++dy)
    for (int dx = -1; dx <= 1; ++dx) {
      const int xx = x + dx, yy = y + dy;
      if (xx < 0 || yy < 0 || xx >= w || yy >= h)
        continue;
      const double p = exp(double(logits[yy * w + xx]) / .5 - local_max);
      mass += p;
      ox += dx * p;
      oy += dy * p;
    }
  output[3 * i] = float(2 * (x + .5 + ox / mass) / w - 1);
  output[3 * i + 1] = float(2 * (y + .5 + oy / mass) / h - 1);
  output[3 * i + 2] = float(exp(double(logits[id]) - *highest) / *total);
}
}  // namespace
struct KeypointDetector::Implementation {
  std::unique_ptr<DeviceBuffer> source, mask_buf, keys_in, keys_out, indices_in, indices_out,
      counter, highest, total, workspace, output;
  void Ensure(std::unique_ptr<DeviceBuffer>& buf, size_t bytes) {
    if (!buf || buf->bytes < bytes)
      buf = std::make_unique<DeviceBuffer>(bytes);
  }
};
KeypointDetector::KeypointDetector() : impl_(std::make_unique<Implementation>()) {}
KeypointDetector::~KeypointDetector() = default;
std::vector<std::array<float, 3>> KeypointDetector::Detect(const Tensor& logits, int w, int h,
                                                           size_t maximum, StreamHandle stream_handle,
                                                           const uint8_t* valid_mask) {
  EnsureCudaDeviceOnCurrentThread();
  if (w <= 0 || h <= 0 || logits.Count() != size_t(w) * size_t(h))
    throw std::runtime_error("Unexpected detector output dimensions");
  const cudaStream_t stream = ToCudaStream(stream_handle);
  const size_t size = size_t(w) * h;
  auto& d = *impl_;
  if (!logits.device) {
    d.Ensure(d.source, size * sizeof(float));
    CudaCheck(cudaMemcpyAsync(d.source->data, logits.Floats(), size * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
  }
  const uint8_t* mask_dev = nullptr;
  if (valid_mask) {
    d.Ensure(d.mask_buf, size);
    CudaCheck(cudaMemcpyAsync(d.mask_buf->data, valid_mask, size, cudaMemcpyHostToDevice, stream));
    mask_dev = static_cast<const uint8_t*>(d.mask_buf->data);
  }
  const auto* data = static_cast<const float*>(logits.device ? logits.device->data : d.source->data);
  d.Ensure(d.keys_in, size * sizeof(uint64_t));
  d.Ensure(d.indices_in, size * sizeof(uint32_t));
  d.Ensure(d.counter, sizeof(uint32_t));
  d.Ensure(d.highest, sizeof(float));
  d.Ensure(d.total, sizeof(double));
  size_t max_bytes = 0, sum_bytes = 0;
  CudaCheck(cub::DeviceReduce::Max(nullptr, max_bytes, data, static_cast<float*>(d.highest->data),
                                   int(size), stream));
  auto exponent = cub::TransformInputIterator<double, ExpShift, const float*>(
      data, ExpShift{static_cast<const float*>(d.highest->data)});
  CudaCheck(cub::DeviceReduce::Sum(nullptr, sum_bytes, exponent, static_cast<double*>(d.total->data),
                                   int(size), stream));
  d.Ensure(d.workspace, std::max(max_bytes, sum_bytes));
  CudaCheck(cub::DeviceReduce::Max(d.workspace->data, max_bytes, data,
                                   static_cast<float*>(d.highest->data), int(size), stream));
  CudaCheck(cub::DeviceReduce::Sum(d.workspace->data, sum_bytes, exponent,
                                   static_cast<double*>(d.total->data), int(size), stream));
  CudaCheck(cudaMemsetAsync(d.counter->data, 0, sizeof(uint32_t), stream));
  Candidates<<<(w * h + 255) / 256, 256, 0, stream>>>(
      data, mask_dev, static_cast<uint64_t*>(d.keys_in->data),
      static_cast<uint32_t*>(d.indices_in->data), static_cast<uint32_t*>(d.counter->data), w, h);
  CudaCheck(cudaGetLastError());
  uint32_t count = 0;
  double mass = 0.0;
  struct StreamSyncOnUnwind {
    cudaStream_t stream = nullptr;
    bool armed = true;
    ~StreamSyncOnUnwind() {
      if (armed)
        (void)cudaStreamSynchronize(stream);
    }
  } sync_guard{stream, true};
  CudaCheck(cudaMemcpyAsync(&count, d.counter->data, sizeof(count), cudaMemcpyDeviceToHost, stream));
  CudaCheck(cudaMemcpyAsync(&mass, d.total->data, sizeof(mass), cudaMemcpyDeviceToHost, stream));
  sync_guard.armed = false;
  CudaCheck(cudaStreamSynchronize(stream));
  if (!std::isfinite(mass) || mass <= 0)
    throw std::runtime_error("Nonfinite detector density");
  maximum = std::min(maximum, size_t(count));
  std::vector<std::array<float, 3>> out(maximum);
  if (!maximum)
    return out;
  const uint32_t* sorted_indices = static_cast<const uint32_t*>(d.indices_in->data);
  if (count > 1) {
    d.Ensure(d.keys_out, size_t(count) * sizeof(uint64_t));
    d.Ensure(d.indices_out, size_t(count) * sizeof(uint32_t));
    size_t sort_bytes = 0;
    CudaCheck(cub::DeviceRadixSort::SortPairsDescending(
        nullptr, sort_bytes, static_cast<const uint64_t*>(d.keys_in->data),
        static_cast<uint64_t*>(d.keys_out->data), static_cast<const uint32_t*>(d.indices_in->data),
        static_cast<uint32_t*>(d.indices_out->data), int(count), 0, 64, stream));
    d.Ensure(d.workspace, sort_bytes);
    CudaCheck(cub::DeviceRadixSort::SortPairsDescending(
        d.workspace->data, sort_bytes, static_cast<const uint64_t*>(d.keys_in->data),
        static_cast<uint64_t*>(d.keys_out->data), static_cast<const uint32_t*>(d.indices_in->data),
        static_cast<uint32_t*>(d.indices_out->data), int(count), 0, 64, stream));
    sorted_indices = static_cast<const uint32_t*>(d.indices_out->data);
  }
  const size_t out_bytes = maximum * sizeof(out[0]);
  d.Ensure(d.output, out_bytes);
  Subpixel<<<unsigned((maximum + 255) / 256), 256, 0, stream>>>(
      data, sorted_indices, static_cast<float*>(d.output->data), int(maximum), w, h,
      static_cast<const float*>(d.highest->data), static_cast<const double*>(d.total->data));
  CudaCheck(cudaGetLastError());
  CudaCheck(cudaMemcpyAsync(out.data(), d.output->data, out_bytes, cudaMemcpyDeviceToHost, stream));
  CudaCheck(cudaStreamSynchronize(stream));
  return out;
}
std::vector<std::array<float, 3>> DetectKeypoints(const Tensor& logits, int w, int h,
                                                  size_t maximum, StreamHandle stream) {
  KeypointDetector detector;
  return detector.Detect(logits, w, h, maximum, stream);
}
}  // namespace geosun
