#include "nn/ops.h"
#include "gpu/device_cuda.h"
#include <cuda_fp16.h>
#include <cuda_pipeline.h>
#include <mma.h>
#include <stdexcept>
#include <type_traits>

namespace geosun::nn {
namespace {

namespace wmma = nvcuda::wmma;
constexpr int kPixels = 64;
constexpr int kInputChannels = 64;
constexpr int kInputStride = kInputChannels + 16;  // Each halo pixel must be 32-byte aligned.
constexpr int kWeightStride = kInputChannels + 8;
constexpr int kThreads = 128;

template <int TileChannels>
struct alignas(32) ConvTiles {
  __half input[2][kPixels + 2][kInputStride];
  __half weight[2][TileChannels][kWeightStride];
};

// A CTA shares each source row (including its horizontal halo) across the three kernel columns.
// One warp accumulates sixteen output pixels across the output-channel tile.
template <int TileChannels, typename Output>
__global__ void Conv3x3ReplicateNhwcKernel(const __half* __restrict__ input,
                                           const __half* __restrict__ weight,
                                           const float* __restrict__ bias, Output* __restrict__ out,
                                           int h, int w, int cin, int cout, bool relu,
                                           bool accumulate) {
  constexpr size_t stage_bytes = sizeof(ConvTiles<TileChannels>);
  constexpr size_t result_bytes = kPixels * TileChannels * sizeof(float);
  __shared__ __align__(32) unsigned char shared[stage_bytes > result_bytes ? stage_bytes
                                                                       : result_bytes];
  auto& tiles = *reinterpret_cast<ConvTiles<TileChannels>*>(shared);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_pixel = (tid / 32) * 16;
  const int x_base = static_cast<int>(blockIdx.x) * kPixels;
  const int y = static_cast<int>(blockIdx.y);
  const int z = static_cast<int>(blockIdx.z);
  const int groups = cout / TileChannels;
  const int b = z / groups;
  const int out_channel = (z % groups) * TileChannels;
  const int channel_tiles = cin / kInputChannels;
  const int steps = 9 * channel_tiles;

  auto load_tile = [&](int step) {
    const int row_tile = step / 3;
    const int filter_y = row_tile / channel_tiles;
    const int filter_x = step % 3;
    const int c_base = (row_tile % channel_tiles) * kInputChannels;
    constexpr int vectors_per_row = kInputChannels / 8;
    if (filter_x == 0) {
      const int src_y = max(0, min(y + filter_y - 1, h - 1));
      const __half* input_row = input + (static_cast<int64_t>(b) * h + src_y) * w * cin;
#pragma unroll
      for (int i = tid; i < (kPixels + 2) * vectors_per_row; i += kThreads) {
        const int pixel = i / vectors_per_row;
        const int c = (i % vectors_per_row) * 8;
        const int src_x = max(0, min(x_base + pixel - 1, w - 1));
        __pipeline_memcpy_async(&tiles.input[row_tile & 1][pixel][c],
                                input_row + src_x * cin + c_base + c, 16);
      }
    }
    const int filter = filter_y * 3 + filter_x;
    const __half* weight_rows = weight + (static_cast<int64_t>(filter) * cout + out_channel) * cin;
#pragma unroll
    for (int i = tid; i < TileChannels * vectors_per_row; i += kThreads) {
      const int oc = i / vectors_per_row;
      const int c = (i % vectors_per_row) * 8;
      __pipeline_memcpy_async(&tiles.weight[step & 1][oc][c], weight_rows + oc * cin + c_base + c,
                              16);
    }
    __syncwarp();
    __pipeline_commit();
  };

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> accum[TileChannels / 16];
#pragma unroll
  for (int j = 0; j < TileChannels / 16; ++j)
    wmma::fill_fragment(accum[j], 0.0f);

  load_tile(0);
  __pipeline_wait_prior(0);
  __syncthreads();
  for (int step = 0; step < steps; ++step) {
    if (step + 1 < steps)
      load_tile(step + 1);
    const __half* pixels = tiles.input[(step / 3) & 1][warp_pixel + step % 3];
    const auto& weights = tiles.weight[step & 1];
#pragma unroll
    for (int i = 0; i < kInputChannels; i += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
      wmma::load_matrix_sync(a, pixels + i, kInputStride);
#pragma unroll
      for (int j = 0; j < TileChannels / 16; ++j) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> rhs;
        wmma::load_matrix_sync(rhs, &weights[j * 16][i], kWeightStride);
        wmma::mma_sync(accum[j], a, rhs, accum[j]);
      }
    }
    __pipeline_wait_prior(0);
    __syncthreads();
  }

  float* result = reinterpret_cast<float*>(shared);
#pragma unroll
  for (int j = 0; j < TileChannels / 16; ++j)
    wmma::store_matrix_sync(result + warp_pixel * TileChannels + j * 16, accum[j], TileChannels,
                            wmma::mem_row_major);
  __syncthreads();

  Output* row = out + (static_cast<int64_t>(b) * h + y) * w * cout;
  for (int i = tid; i < kPixels * TileChannels; i += kThreads) {
    const int x = x_base + i / TileChannels;
    if (x >= w)
      continue;
    const int c = out_channel + i % TileChannels;
    float v = result[i];
    // Preserve the FP16 GEMM rounding point before the bias of the original decoder.
    if constexpr (sizeof(Output) == sizeof(__half))
      v = __half2float(__float2half_rn(v));
    v += bias[c];
    if (relu)
      v = fmaxf(v, 0.0f);
    const int offset = x * cout + c;
    if constexpr (sizeof(Output) == sizeof(__half)) {
      row[offset] = __float2half_rn(v);
    } else {
      if (accumulate)
        v += row[offset];
      row[offset] = v;
    }
  }
}

__global__ void Shuffle2x2BiasNhwcKernel(const __half* __restrict__ projected,
                                        const float* __restrict__ bias, __half* __restrict__ out,
                                        int w, int channels, int64_t count) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const int c = static_cast<int>(i % channels);
  const int64_t pixel = i / channels;
  const int x = static_cast<int>(pixel % (2 * w));
  const int64_t y = pixel / (2 * w);  // Includes the batch index.
  const int64_t src = (((y / 2) * w + x / 2) * 4 + (y % 2) * 2 + x % 2) * channels + c;
  out[i] = __float2half_rn(__half2float(projected[src]) + bias[c]);
}

}  // namespace

void Conv3x3ReplicateNhwc(StreamHandle stream, NnTensor input, NnTensor weight, NnTensor bias,
                          NnTensor out, Activation act, bool accumulate) {
  if (input.Rank() != 4 || weight.Rank() != 4 || out.Rank() != 4 ||
      input.dtype != DType::F16 || weight.dtype != DType::F16 || bias.dtype != DType::F32 ||
      (out.dtype != DType::F16 && out.dtype != DType::F32) ||
      (accumulate && out.dtype != DType::F32) ||
      (act != Activation::Relu && act != Activation::None))
    throw std::runtime_error("Invalid operands for NHWC 3x3 convolution");
  const int n = static_cast<int>(input.shape[0]);
  const int h = static_cast<int>(input.shape[1]);
  const int w = static_cast<int>(input.shape[2]);
  const int cin = static_cast<int>(input.shape[3]);
  const int cout = static_cast<int>(weight.shape[2]);
  if (weight.shape[0] != 3 || weight.shape[1] != 3 || weight.shape[3] != cin ||
      cin <= 0 || cin % kInputChannels || cout <= 0 || cout % 32 ||
      out.shape[0] != n || out.shape[1] != h || out.shape[2] != w || out.shape[3] != cout ||
      bias.Numel() != static_cast<size_t>(cout))
    throw std::runtime_error("Invalid shapes for NHWC 3x3 convolution");
  if (out.Empty())
    return;

  const cudaStream_t cu_stream = ToCudaStream(stream);
  auto launch = [&](auto tile_channels, auto* dst) {
    constexpr int kChannels = decltype(tile_channels)::value;
    const dim3 grid(static_cast<unsigned>((w + kPixels - 1) / kPixels),
                    static_cast<unsigned>(h), static_cast<unsigned>(n * (cout / kChannels)));
    Conv3x3ReplicateNhwcKernel<kChannels><<<grid, kThreads, 0, cu_stream>>>(
        input.Ptr<__half>(), weight.Ptr<__half>(), bias.Ptr<float>(), dst, h, w, cin, cout,
        act == Activation::Relu, accumulate);
  };
  auto dispatch = [&](auto* dst) {
    if (cout % 64 == 0)
      launch(std::integral_constant<int, 64>{}, dst);
    else
      launch(std::integral_constant<int, 32>{}, dst);
  };
  if (out.dtype == DType::F16)
    dispatch(out.Ptr<__half>());
  else
    dispatch(out.Ptr<float>());
  CudaCheck(cudaGetLastError());
}

NnTensor Shuffle2x2BiasNhwc(ActivationArena& arena, StreamHandle stream, NnTensor projected,
                            NnTensor bias) {
  if (projected.Rank() != 4 || projected.dtype != DType::F16 || bias.dtype != DType::F32 ||
      projected.shape[3] != static_cast<int64_t>(4 * bias.Numel()))
    throw std::runtime_error("Expected NHWC F16 projections and F32 bias for 2x2 shuffle");
  const int64_t h = projected.shape[1], w = projected.shape[2];
  const int64_t channels = projected.shape[3] / 4;
  NnTensor out = arena.Allocate({projected.shape[0], 2 * h, 2 * w, channels}, DType::F16);
  if (out.Empty())
    return out;
  const auto count = static_cast<int64_t>(out.Numel());
  Shuffle2x2BiasNhwcKernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0,
                            ToCudaStream(stream)>>>(
      projected.Ptr<__half>(), bias.Ptr<float>(), out.Ptr<__half>(), static_cast<int>(w),
      static_cast<int>(channels), count);
  CudaCheck(cudaGetLastError());
  return out;
}

}  // namespace geosun::nn
