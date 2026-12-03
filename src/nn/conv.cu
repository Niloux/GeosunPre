#include "nn/ops.h"
#include "gpu/device_cuda.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace geosun::nn {
namespace {

constexpr size_t kMaxScratchBytes = 256ull << 20;

__device__ __forceinline__ float ActConvDevice(float x, int act) {
  switch (act) {
    case 1:
      return x > 0.0f ? x : 0.0f;
    case 2:
      return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
    case 3:
      return 0.5f * x *
             (1.0f + tanhf(0.7978845608028653559f * (x + 0.044715f * x * x * x)));
    case 4:
      return x / (1.0f + expf(-x));
    case 5:
      return 1.0f / (1.0f + expf(-x));
    case 6:
      return expf(x);
    default:
      return x;
  }
}

__device__ __forceinline__ float ReadConvElem(const void* ptr, int64_t idx, DType dt) {
  if (dt == DType::F16)
    return __half2float(static_cast<const __half*>(ptr)[idx]);
  return static_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ void WriteConvElem(void* ptr, int64_t idx, float val, DType dt) {
  if (dt == DType::F16)
    static_cast<__half*>(ptr)[idx] = __float2half_rn(val);
  else
    static_cast<float*>(ptr)[idx] = val;
}

__global__ void Im2ColChunkKernel(const void* __restrict__ input, void* __restrict__ col, int N,
                                  int Cin_g, int H, int W, int Hout, int Wout, int Kh, int Kw,
                                  int stride_h, int stride_w, int pad_h, int pad_w, int dilation_h,
                                  int dilation_w, int p_start, int p_count, int64_t in_batch_stride,
                                  int64_t col_batch_stride, int pad_mode, DType in_dt,
                                  DType col_dt) {
  const int64_t K_col = static_cast<int64_t>(Cin_g) * Kh * Kw;
  const int64_t per_batch = K_col * p_count;
  const int64_t total = static_cast<int64_t>(N) * per_batch;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const int n = static_cast<int>(idx / per_batch);
  const int64_t rem = idx - static_cast<int64_t>(n) * per_batch;
  const int p_local = static_cast<int>(rem % p_count);
  const int64_t k_row = rem / p_count;
  const int p = p_start + p_local;
  const int oh = p / Wout;
  const int ow = p - oh * Wout;

  const int kw = static_cast<int>(k_row % Kw);
  const int64_t tmp = k_row / Kw;
  const int kh = static_cast<int>(tmp % Kh);
  const int ic = static_cast<int>(tmp / Kh);

  int ih = oh * stride_h - pad_h + kh * dilation_h;
  int iw = ow * stride_w - pad_w + kw * dilation_w;

  const int64_t in_base = static_cast<int64_t>(n) * in_batch_stride;
  const int64_t out_idx = static_cast<int64_t>(n) * col_batch_stride + k_row * p_count + p_local;

  float val = 0.0f;
  if (pad_mode == 1) {  // Replicate
    ih = ih < 0 ? 0 : (ih >= H ? H - 1 : ih);
    iw = iw < 0 ? 0 : (iw >= W ? W - 1 : iw);
    val = ReadConvElem(input, in_base + (static_cast<int64_t>(ic) * H + ih) * W + iw, in_dt);
  } else {
    if (ih >= 0 && ih < H && iw >= 0 && iw < W)
      val = ReadConvElem(input, in_base + (static_cast<int64_t>(ic) * H + ih) * W + iw, in_dt);
  }
  WriteConvElem(col, out_idx, val, col_dt);
}

__global__ void Im2ColChunk3DKernel(const void* __restrict__ input, void* __restrict__ col,
                                    int Cin_g, int H, int W, int Wout, int Kh, int Kw, int stride_h,
                                    int stride_w, int pad_h, int pad_w, int dilation_h,
                                    int dilation_w, int p_start, int p_count,
                                    int64_t in_batch_stride, int64_t col_batch_stride,
                                    int pad_mode, DType in_dt, DType col_dt) {
  const int p_local = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                      static_cast<int>(threadIdx.x);
  if (p_local >= p_count)
    return;
  const int k_row = static_cast<int>(blockIdx.y);
  const int n = static_cast<int>(blockIdx.z);
  const int p = p_start + p_local;
  const int oh = p / Wout;
  const int ow = p - oh * Wout;

  const int kw = k_row % Kw;
  const int tmp = k_row / Kw;
  const int kh = tmp % Kh;
  const int ic = tmp / Kh;

  int ih = oh * stride_h - pad_h + kh * dilation_h;
  int iw = ow * stride_w - pad_w + kw * dilation_w;

  const int64_t in_base = static_cast<int64_t>(n) * in_batch_stride;
  const int64_t out_idx = static_cast<int64_t>(n) * col_batch_stride +
                          static_cast<int64_t>(k_row) * p_count + p_local;

  float val = 0.0f;
  if (pad_mode == 1) {  // Replicate
    ih = ih < 0 ? 0 : (ih >= H ? H - 1 : ih);
    iw = iw < 0 ? 0 : (iw >= W ? W - 1 : iw);
    val = ReadConvElem(input, in_base + (static_cast<int64_t>(ic) * H + ih) * W + iw, in_dt);
  } else {
    if (ih >= 0 && ih < H && iw >= 0 && iw < W)
      val = ReadConvElem(input, in_base + (static_cast<int64_t>(ic) * H + ih) * W + iw, in_dt);
  }
  WriteConvElem(col, out_idx, val, col_dt);
}

template <typename TCol>
__global__ void Im2Col3x3TiledKernel(const void* __restrict__ input, TCol* __restrict__ col,
                                      int Cin_g, int H, int W, int h_start, int h_count,
                                      int64_t in_batch_stride, int64_t col_batch_stride,
                                      int pad_mode, DType in_dt) {
  __shared__ TCol sTile[10][34];

  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const int tid = (ty << 5) | tx;

  const int block_w0 = static_cast<int>(blockIdx.x) * 32;
  const int block_h0 = h_start + static_cast<int>(blockIdx.y) * 8;
  const int nc = static_cast<int>(blockIdx.z);
  const int n = nc / Cin_g;
  const int ic = nc - n * Cin_g;

  const int64_t ch_base = static_cast<int64_t>(n) * in_batch_stride +
                          static_cast<int64_t>(ic) * H * W;

  for (int idx = tid; idx < 340; idx += 256) {
    const int sr = idx / 34;
    const int sc = idx - sr * 34;
    int ih = block_h0 - 1 + sr;
    int iw = block_w0 - 1 + sc;
    float v = 0.0f;
    if (pad_mode == 1) {
      ih = ih < 0 ? 0 : (ih >= H ? H - 1 : ih);
      iw = iw < 0 ? 0 : (iw >= W ? W - 1 : iw);
      v = ReadConvElem(input, ch_base + static_cast<int64_t>(ih) * W + iw, in_dt);
    } else if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
      v = ReadConvElem(input, ch_base + static_cast<int64_t>(ih) * W + iw, in_dt);
    }
    if constexpr (sizeof(TCol) == 2)
      sTile[sr][sc] = __float2half_rn(v);
    else
      sTile[sr][sc] = v;
  }
  __syncthreads();

  const int h_local = static_cast<int>(blockIdx.y) * 8 + ty;
  const int ow = block_w0 + tx;
  if (h_local >= h_count || ow >= W)
    return;

  const int p_count = h_count * W;
  const int p_local = h_local * W + ow;
  const int64_t col_base = static_cast<int64_t>(n) * col_batch_stride;
  const int base_k = ic * 9;
#pragma unroll
  for (int kh = 0; kh < 3; ++kh) {
#pragma unroll
    for (int kw = 0; kw < 3; ++kw) {
      const int64_t k_row = static_cast<int64_t>(base_k + kh * 3 + kw);
      col[col_base + k_row * p_count + p_local] = sTile[ty + kh][tx + kw];
    }
  }
}

void LaunchIm2ColChunk(cudaStream_t cu_stream, const void* input, void* col, int N, int Cin_g,
                       int H, int W, int Hout, int Wout, int Kh, int Kw, int stride_h, int stride_w,
                       int pad_h, int pad_w, int dilation_h, int dilation_w, int p_start,
                       int p_count, int64_t in_batch_stride, int64_t col_batch_stride,
                       int pad_mode, DType in_dt, DType col_dt) {
  if (Kh == 3 && Kw == 3 && stride_h == 1 && stride_w == 1 && pad_h == 1 && pad_w == 1 &&
      dilation_h == 1 && dilation_w == 1 && Hout == H && Wout == W &&
      static_cast<int64_t>(N) * Cin_g <= 65535 && (p_start % W) == 0 && (p_count % W) == 0) {
    const int h_start = p_start / W;
    const int h_count = p_count / W;
    const dim3 grid(static_cast<unsigned>((W + 31) / 32),
                    static_cast<unsigned>((h_count + 7) / 8),
                    static_cast<unsigned>(N * Cin_g));
    const dim3 block(32, 8, 1);
    if (col_dt == DType::F16) {
      Im2Col3x3TiledKernel<__half><<<grid, block, 0, cu_stream>>>(
          input, static_cast<__half*>(col), Cin_g, H, W, h_start, h_count, in_batch_stride,
          col_batch_stride, pad_mode, in_dt);
    } else {
      Im2Col3x3TiledKernel<float><<<grid, block, 0, cu_stream>>>(
          input, static_cast<float*>(col), Cin_g, H, W, h_start, h_count, in_batch_stride,
          col_batch_stride, pad_mode, in_dt);
    }
    CudaCheck(cudaGetLastError());
    return;
  }

  const int64_t K_col = static_cast<int64_t>(Cin_g) * Kh * Kw;
  if (K_col <= 65535 && N <= 65535) {
    const dim3 grid(static_cast<unsigned>((p_count + 255) / 256), static_cast<unsigned>(K_col),
                    static_cast<unsigned>(N));
    Im2ColChunk3DKernel<<<grid, 256, 0, cu_stream>>>(
        input, col, Cin_g, H, W, Wout, Kh, Kw, stride_h, stride_w, pad_h, pad_w, dilation_h,
        dilation_w, p_start, p_count, in_batch_stride, col_batch_stride, pad_mode, in_dt, col_dt);
  } else {
    const int64_t col_total = static_cast<int64_t>(N) * K_col * p_count;
    Im2ColChunkKernel<<<static_cast<unsigned>((col_total + 255) / 256), 256, 0, cu_stream>>>(
        input, col, N, Cin_g, H, W, Hout, Wout, Kh, Kw, stride_h, stride_w, pad_h, pad_w,
        dilation_h, dilation_w, p_start, p_count, in_batch_stride, col_batch_stride, pad_mode,
        in_dt, col_dt);
  }
  CudaCheck(cudaGetLastError());
}

__global__ void Transpose2dWeightKernel(const void* __restrict__ src, void* __restrict__ dst,
                                        int rows, int cols, DType src_dt, DType dst_dt) {
  __shared__ float tile[16][17];
  const int x = static_cast<int>(blockIdx.x) * 16 + static_cast<int>(threadIdx.x);
  const int y = static_cast<int>(blockIdx.y) * 16 + static_cast<int>(threadIdx.y);
  if (x < cols && y < rows)
    tile[threadIdx.y][threadIdx.x] =
        ReadConvElem(src, static_cast<int64_t>(y) * cols + x, src_dt);
  __syncthreads();
  const int ox = static_cast<int>(blockIdx.y) * 16 + static_cast<int>(threadIdx.x);
  const int oy = static_cast<int>(blockIdx.x) * 16 + static_cast<int>(threadIdx.y);
  if (ox < rows && oy < cols)
    WriteConvElem(dst, static_cast<int64_t>(oy) * rows + ox,
                  tile[threadIdx.x][threadIdx.y], dst_dt);
}

__global__ void Col2ImNonOverlapBiasActKernel(const void* __restrict__ col,
                                              const void* __restrict__ bias, void* __restrict__ out,
                                              int Cout, int Kh, int Kw, int W, int Hout, int Wout,
                                              int p_start, int p_count, DType col_dt, DType bias_dt,
                                              DType out_dt, int act) {
  const int p_local = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                      static_cast<int>(threadIdx.x);
  if (p_local >= p_count)
    return;
  const int k_row = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int K_col = Cout * Kh * Kw;

  const int p = p_start + p_local;
  const int ih = p / W;
  const int iw = p - ih * W;

  const int kw = k_row % Kw;
  const int tmp = k_row / Kw;
  const int kh = tmp % Kh;
  const int oc = tmp / Kh;

  const int oh = ih * Kh + kh;
  const int ow = iw * Kw + kw;

  float v = ReadConvElem(col,
                         (static_cast<int64_t>(b) * K_col + k_row) * p_count + p_local, col_dt);
  if (bias)
    v += ReadConvElem(bias, oc, bias_dt);
  if (act != 0)
    v = ActConvDevice(v, act);
  WriteConvElem(out, ((static_cast<int64_t>(b) * Cout + oc) * Hout + oh) * Wout + ow, v, out_dt);
}

__global__ void CopyChannelsBiasActKernel(const void* __restrict__ src, void* __restrict__ dst,
                                          const void* __restrict__ bias, int C, int src_stride,
                                          int dst_stride, int dst_offset, int count, DType dt,
                                          DType bias_dt, int act) {
  const int64_t total = static_cast<int64_t>(C) * count;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const int c = static_cast<int>(idx / count);
  const int p = static_cast<int>(idx % count);
  float v = ReadConvElem(src, static_cast<int64_t>(c) * src_stride + p, dt);
  if (bias)
    v += ReadConvElem(bias, c, bias_dt);
  if (act != 0)
    v = ActConvDevice(v, act);
  WriteConvElem(dst, static_cast<int64_t>(c) * dst_stride + dst_offset + p, v, dt);
}

__global__ void ScatterCol2ImTapKernel(const float* __restrict__ col, float* __restrict__ out_accum,
                                       int Cout, int Kh, int Kw, int W, int Hout, int Wout,
                                       int stride_h, int stride_w, int pad_h, int pad_w,
                                       int p_start, int p_count, int kh, int kw) {
  const int64_t total = static_cast<int64_t>(Cout) * p_count;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const int oc = static_cast<int>(idx / p_count);
  const int p_local = static_cast<int>(idx % p_count);
  const int p = p_start + p_local;
  const int ih = p / W;
  const int iw = p % W;

  const int oh = ih * stride_h - pad_h + kh;
  const int ow = iw * stride_w - pad_w + kw;
  if (oh < 0 || oh >= Hout || ow < 0 || ow >= Wout)
    return;

  const int64_t col_row = (static_cast<int64_t>(oc) * Kh + kh) * Kw + kw;
  out_accum[(static_cast<int64_t>(oc) * Hout + oh) * Wout + ow] += col[col_row * p_count + p_local];
}

__global__ void ConvTransposeEpilogueKernel(const float* __restrict__ accum, void* __restrict__ out,
                                           const void* __restrict__ bias, int Cout, int spatial,
                                           DType out_dt, DType bias_dt, int act) {
  const int64_t total = static_cast<int64_t>(Cout) * spatial;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const int oc = static_cast<int>(idx / spatial);
  float v = accum[idx];
  if (bias)
    v += ReadConvElem(bias, oc, bias_dt);
  if (act != 0)
    v = ActConvDevice(v, act);
  WriteConvElem(out, idx, v, out_dt);
}

// Shared-memory 5x5 depthwise conv (stride=1, dilation=1, block 32x8 over Wout x Hout).
__global__ void DepthwiseConv5x5Kernel(const void* __restrict__ input, const void* __restrict__ weight,
                                       const void* __restrict__ bias, void* __restrict__ output,
                                       int C, int H, int W, int Hout, int Wout, int pad_h,
                                       int pad_w, int pad_mode, DType in_dt, DType w_dt,
                                       DType bias_dt, DType out_dt, int act) {
  constexpr int kTileW = 32;
  constexpr int kTileH = 8;
  constexpr int kSmW = kTileW + 4;
  constexpr int kSmH = kTileH + 4;

  __shared__ float sIn[kSmH][kSmW];
  __shared__ float sW[25];

  const int nc = static_cast<int>(blockIdx.z);
  const int c = nc % C;
  const int tx = static_cast<int>(threadIdx.x);  // 0..31
  const int ty = static_cast<int>(threadIdx.y);  // 0..7
  const int tid = ty * kTileW + tx;

  if (tid < 25)
    sW[tid] = ReadConvElem(weight, static_cast<int64_t>(c) * 25 + tid, w_dt);

  const int base_x = static_cast<int>(blockIdx.x) * kTileW - pad_w;
  const int base_y = static_cast<int>(blockIdx.y) * kTileH - pad_h;
  const int64_t in_base = static_cast<int64_t>(nc) * H * W;

  for (int idx = tid; idx < kSmH * kSmW; idx += kTileW * kTileH) {
    const int sy = idx / kSmW;
    const int sx = idx - sy * kSmW;
    int ih = base_y + sy;
    int iw = base_x + sx;
    float v = 0.0f;
    if (pad_mode == 1) {
      ih = ih < 0 ? 0 : (ih >= H ? H - 1 : ih);
      iw = iw < 0 ? 0 : (iw >= W ? W - 1 : iw);
      v = ReadConvElem(input, in_base + static_cast<int64_t>(ih) * W + iw, in_dt);
    } else if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
      v = ReadConvElem(input, in_base + static_cast<int64_t>(ih) * W + iw, in_dt);
    }
    sIn[sy][sx] = v;
  }
  __syncthreads();

  const int ow = static_cast<int>(blockIdx.x) * kTileW + tx;
  const int oh = static_cast<int>(blockIdx.y) * kTileH + ty;
  if (ow >= Wout || oh >= Hout)
    return;

  float acc = 0.0f;
#pragma unroll
  for (int kh = 0; kh < 5; ++kh) {
#pragma unroll
    for (int kw = 0; kw < 5; ++kw) {
      acc += sIn[ty + kh][tx + kw] * sW[kh * 5 + kw];
    }
  }
  if (bias)
    acc += ReadConvElem(bias, c, bias_dt);
  if (act != 0)
    acc = ActConvDevice(acc, act);
  const int64_t out_idx = (static_cast<int64_t>(nc) * Hout + oh) * Wout + ow;
  WriteConvElem(output, out_idx, acc, out_dt);
}

__global__ void DepthwiseConv2dKernel(const void* __restrict__ input, const void* __restrict__ weight,
                                      const void* __restrict__ bias, void* __restrict__ output,
                                      int N, int C, int H, int W, int Hout, int Wout, int Kh,
                                      int Kw, int stride_h, int stride_w, int pad_h, int pad_w,
                                      int dilation_h, int dilation_w, int pad_mode, DType in_dt,
                                      DType w_dt, DType bias_dt, DType out_dt, int act) {
  const int64_t total = static_cast<int64_t>(N) * C * Hout * Wout;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const int ow = static_cast<int>(idx % Wout);
  int64_t t = idx / Wout;
  const int oh = static_cast<int>(t % Hout);
  t /= Hout;
  const int c = static_cast<int>(t % C);
  const int n = static_cast<int>(t / C);

  const int64_t in_base = (static_cast<int64_t>(n) * C + c) * H * W;
  const int64_t w_base = static_cast<int64_t>(c) * Kh * Kw;
  float acc = 0.0f;
  for (int kh = 0; kh < Kh; ++kh) {
    int ih = oh * stride_h - pad_h + kh * dilation_h;
    bool h_valid = (ih >= 0 && ih < H);
    if (!h_valid) {
      if (pad_mode == 1)
        ih = ih < 0 ? 0 : H - 1;
      else
        continue;
    }
    for (int kw = 0; kw < Kw; ++kw) {
      int iw = ow * stride_w - pad_w + kw * dilation_w;
      if (iw < 0 || iw >= W) {
        if (pad_mode == 1)
          iw = iw < 0 ? 0 : W - 1;
        else
          continue;
      }
      const float xv = ReadConvElem(input, in_base + static_cast<int64_t>(ih) * W + iw, in_dt);
      const float wv = ReadConvElem(weight, w_base + static_cast<int64_t>(kh) * Kw + kw, w_dt);
      acc += xv * wv;
    }
  }
  if (bias)
    acc += ReadConvElem(bias, c, bias_dt);
  if (act != 0)
    acc = ActConvDevice(acc, act);
  WriteConvElem(output, idx, acc, out_dt);
}

__global__ void MaxPool2dKernel(const void* __restrict__ input, void* __restrict__ output, int N,
                                int C, int H, int W, int Hout, int Wout, int Kh, int Kw,
                                int stride_h, int stride_w, int pad_h, int pad_w, DType dt) {
  const int64_t total = static_cast<int64_t>(N) * C * Hout * Wout;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const int ow = static_cast<int>(idx % Wout);
  int64_t t = idx / Wout;
  const int oh = static_cast<int>(t % Hout);
  t /= Hout;
  const int c = static_cast<int>(t % C);
  const int n = static_cast<int>(t / C);

  const int64_t in_base = (static_cast<int64_t>(n) * C + c) * H * W;
  float best = -FLT_MAX;
  bool any = false;
  for (int kh = 0; kh < Kh; ++kh) {
    const int ih = oh * stride_h - pad_h + kh;
    if (ih < 0 || ih >= H)
      continue;
    for (int kw = 0; kw < Kw; ++kw) {
      const int iw = ow * stride_w - pad_w + kw;
      if (iw < 0 || iw >= W)
        continue;
      const float v = ReadConvElem(input, in_base + static_cast<int64_t>(ih) * W + iw, dt);
      if (!any || v > best) {
        best = v;
        any = true;
      }
    }
  }
  WriteConvElem(output, idx, any ? best : -FLT_MAX, dt);
}

}  // namespace

NnTensor Conv2d(ActivationArena& arena, StreamHandle stream, NnTensor input, NnTensor weight,
                const NnTensor* bias, const Conv2dConfig& cfg, DType out_dtype) {
  if (input.Rank() != 4 || weight.Rank() != 4)
    throw std::runtime_error("Conv2d expects NCHW input and weight tensors");
  if ((input.dtype != DType::F32 && input.dtype != DType::F16) ||
      (weight.dtype != DType::F32 && weight.dtype != DType::F16))
    throw std::runtime_error("Conv2d expects F32 or F16 input and weight");
  if (out_dtype != DType::F32 && out_dtype != DType::F16)
    throw std::runtime_error("Conv2d out_dtype must be F32 or F16");
  if (cfg.groups < 1 || cfg.stride_h < 1 || cfg.stride_w < 1 || cfg.dilation_h < 1 ||
      cfg.dilation_w < 1)
    throw std::runtime_error("Conv2d invalid stride/dilation/groups");

  const int64_t N = input.shape[0];
  const int64_t Cin = input.shape[1];
  const int64_t H = input.shape[2];
  const int64_t W = input.shape[3];
  const int64_t Cout = weight.shape[0];
  const int64_t Cin_g = weight.shape[1];
  const int64_t Kh = weight.shape[2];
  const int64_t Kw = weight.shape[3];

  if (Cin % cfg.groups != 0 || Cout % cfg.groups != 0 || Cin / cfg.groups != Cin_g)
    throw std::runtime_error("Conv2d channel/group mismatch");
  if (bias) {
    if (bias->Numel() != static_cast<size_t>(Cout))
      throw std::runtime_error("Conv2d bias size mismatch");
    if (bias->dtype != DType::F32 && bias->dtype != DType::F16)
      throw std::runtime_error("Conv2d bias must be F32 or F16");
  }

  const int64_t eff_kh = cfg.dilation_h * (Kh - 1) + 1;
  const int64_t eff_kw = cfg.dilation_w * (Kw - 1) + 1;
  const int64_t Hout = (H + 2 * cfg.pad_h - eff_kh) / cfg.stride_h + 1;
  const int64_t Wout = (W + 2 * cfg.pad_w - eff_kw) / cfg.stride_w + 1;
  if (Hout <= 0 || Wout <= 0)
    throw std::runtime_error("Conv2d non-positive output spatial dimensions");

  const int64_t P = Hout * Wout;
  const int64_t Cout_g = Cout / cfg.groups;
  const int64_t K_col = Cin_g * Kh * Kw;
  const cudaStream_t cu_stream = ToCudaStream(stream);
  const void* bias_ptr = bias ? bias->data : nullptr;
  const DType bias_dt = bias ? bias->dtype : DType::F32;

  // Fast path: depthwise convolution (groups == Cin == Cout > 1).
  if (cfg.groups == Cin && Cin == Cout && Cin > 1) {
    NnTensor out = arena.Allocate({N, Cout, Hout, Wout}, out_dtype);
    if (out.Empty())
      return out;
    if (Kh == 5 && Kw == 5 && cfg.stride_h == 1 && cfg.stride_w == 1 && cfg.dilation_h == 1 &&
        cfg.dilation_w == 1) {
      const dim3 grid(static_cast<unsigned>((Wout + 31) / 32),
                      static_cast<unsigned>((Hout + 7) / 8), static_cast<unsigned>(N * Cin));
      const dim3 block(32, 8, 1);
      DepthwiseConv5x5Kernel<<<grid, block, 0, cu_stream>>>(
          input.data, weight.data, bias_ptr, out.data, static_cast<int>(Cin), static_cast<int>(H),
          static_cast<int>(W), static_cast<int>(Hout), static_cast<int>(Wout), cfg.pad_h, cfg.pad_w,
          static_cast<int>(cfg.pad_mode), input.dtype, weight.dtype, bias_dt, out_dtype,
          static_cast<int>(cfg.act));
    } else {
      const int64_t total = out.Numel();
      DepthwiseConv2dKernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, cu_stream>>>(
          input.data, weight.data, bias_ptr, out.data, static_cast<int>(N), static_cast<int>(Cin),
          static_cast<int>(H), static_cast<int>(W), static_cast<int>(Hout),
          static_cast<int>(Wout), static_cast<int>(Kh), static_cast<int>(Kw), cfg.stride_h,
          cfg.stride_w, cfg.pad_h, cfg.pad_w, cfg.dilation_h, cfg.dilation_w,
          static_cast<int>(cfg.pad_mode), input.dtype, weight.dtype, bias_dt, out_dtype,
          static_cast<int>(cfg.act));
    }
    CudaCheck(cudaGetLastError());
    return out;
  }

  // Fast path: 1x1, stride=1, pad=0, groups=1 -> single batched GEMM with fused row_bias & act.
  if (Kh == 1 && Kw == 1 && cfg.stride_h == 1 && cfg.stride_w == 1 && cfg.pad_h == 0 &&
      cfg.pad_w == 0 && cfg.groups == 1) {
    NnTensor out = arena.Allocate({N, Cout, Hout, Wout}, out_dtype);
    if (out.Empty())
      return out;
    ArenaScope cast_scope(arena);
    NnTensor in_eff = input;
    NnTensor w_eff = weight;
    if (w_eff.dtype != in_eff.dtype) {
      if (in_eff.dtype == DType::F32)
        in_eff = Cast(arena, stream, in_eff, DType::F16);
      else
        w_eff = Cast(arena, stream, w_eff, DType::F16);
    }
    const bool need_f32_tmp =
        (w_eff.dtype == DType::F32 && in_eff.dtype == DType::F32 && out_dtype == DType::F16);
    NnTensor out_target = need_f32_tmp ? arena.Allocate(out.shape, DType::F32) : out;
    GemmIntoStrided(stream, w_eff.data, w_eff.dtype, in_eff.data, in_eff.dtype, out_target.data,
                    out_target.dtype, bias_ptr, bias_dt, nullptr, DType::F32, static_cast<int>(N),
                    Cout, P, Cin, 0, Cin * P, Cout * P, 0, P, false, false, /*row_bias=*/true,
                    1.0f, cfg.act);
    if (need_f32_tmp)
      CastInto(stream, out_target, out);
    return out;
  }

  NnTensor out = arena.Allocate({N, Cout, Hout, Wout}, out_dtype);
  if (out.Empty())
    return out;

  const DType col_dt = (weight.dtype == DType::F16) ? DType::F16 : input.dtype;
  const size_t col_row_bytes = static_cast<size_t>(K_col) * DTypeBytes(col_dt);
  const bool need_f32_tmp =
      (weight.dtype == DType::F32 && col_dt == DType::F32 && out_dtype == DType::F16);

  // Full batched im2col + batched GEMM when groups==1 and scratch fits within limit.
  const size_t full_col_bytes = static_cast<size_t>(N) * static_cast<size_t>(P) * col_row_bytes;
  if (cfg.groups == 1 && full_col_bytes <= kMaxScratchBytes) {
    ArenaScope full_scope(arena);
    NnTensor col = arena.Allocate({N, K_col, P}, col_dt);
    LaunchIm2ColChunk(cu_stream, input.data, col.data, static_cast<int>(N), static_cast<int>(Cin),
                      static_cast<int>(H), static_cast<int>(W), static_cast<int>(Hout),
                      static_cast<int>(Wout), static_cast<int>(Kh), static_cast<int>(Kw),
                      cfg.stride_h, cfg.stride_w, cfg.pad_h, cfg.pad_w, cfg.dilation_h,
                      cfg.dilation_w, 0, static_cast<int>(P), Cin * H * W, K_col * P,
                      static_cast<int>(cfg.pad_mode), input.dtype, col_dt);

    NnTensor w_eff = (weight.dtype == col_dt) ? weight : Cast(arena, stream, weight, col_dt);
    NnTensor out_target = need_f32_tmp ? arena.Allocate(out.shape, DType::F32) : out;
    GemmIntoStrided(stream, w_eff.data, w_eff.dtype, col.data, col_dt, out_target.data,
                    out_target.dtype, bias_ptr, bias_dt, nullptr, DType::F32, static_cast<int>(N),
                    Cout, P, K_col, 0, K_col * P, Cout * P, 0, P, false, false, /*row_bias=*/true,
                    1.0f, cfg.act);
    if (need_f32_tmp)
      CastInto(stream, out_target, out);
    return out;
  }

  int64_t max_chunk =
      std::max<int64_t>(1, static_cast<int64_t>(kMaxScratchBytes / std::max<size_t>(1, col_row_bytes)));
  const bool is_3x3_unit = (Kh == 3 && Kw == 3 && cfg.stride_h == 1 && cfg.stride_w == 1 &&
                            cfg.pad_h == 1 && cfg.pad_w == 1 && cfg.dilation_h == 1 &&
                            cfg.dilation_w == 1 && Hout == H && Wout == W && Cin_g <= 65535);
  int64_t chunk_p = std::min(P, max_chunk);
  if (is_3x3_unit && max_chunk >= W) {
    const int64_t h_chunk = std::clamp<int64_t>(max_chunk / W, 1, H);
    chunk_p = std::min(P, h_chunk * W);
  } else if (max_chunk >= 8) {
    max_chunk &= ~int64_t{7};
    chunk_p = std::min(P, max_chunk);
  }

  ArenaScope work_scope(arena);
  NnTensor work_out = need_f32_tmp ? arena.Allocate(out.shape, DType::F32) : out;
  const DType work_dt = work_out.dtype;
  const size_t work_elem_bytes = DTypeBytes(work_dt);
  NnTensor weight_eff = (weight.dtype == col_dt) ? weight : Cast(arena, stream, weight, col_dt);

  for (int64_t n = 0; n < N; ++n) {
    NnTensor in_n = input.Slice0(n, 1).View({Cin, H, W});
    NnTensor out_n = work_out.Slice0(n, 1).View({Cout, P});

    for (int g = 0; g < cfg.groups; ++g) {
      NnTensor in_g = in_n.Slice0(g * Cin_g, Cin_g);
      NnTensor w_g = weight_eff.Slice0(g * Cout_g, Cout_g).View({Cout_g, K_col});
      NnTensor out_g = out_n.Slice0(g * Cout_g, Cout_g);
      const void* bias_g_ptr =
          bias ? static_cast<const uint8_t*>(bias->data) +
                     static_cast<size_t>(g * Cout_g) * DTypeBytes(bias->dtype)
               : nullptr;

      for (int64_t p0 = 0; p0 < P; p0 += chunk_p) {
        ArenaScope scope(arena);
        const int64_t p_cnt = std::min(chunk_p, P - p0);
        NnTensor col = arena.Allocate({K_col, p_cnt}, col_dt);
        LaunchIm2ColChunk(cu_stream, in_g.data, col.data, 1, static_cast<int>(Cin_g),
                          static_cast<int>(H), static_cast<int>(W), static_cast<int>(Hout),
                          static_cast<int>(Wout), static_cast<int>(Kh), static_cast<int>(Kw),
                          cfg.stride_h, cfg.stride_w, cfg.pad_h, cfg.pad_w, cfg.dilation_h,
                          cfg.dilation_w, static_cast<int>(p0), static_cast<int>(p_cnt),
                          Cin_g * H * W, K_col * p_cnt, static_cast<int>(cfg.pad_mode), input.dtype,
                          col_dt);

        void* out_ptr =
            static_cast<uint8_t*>(out_g.data) + static_cast<size_t>(p0) * work_elem_bytes;
        GemmIntoStrided(stream, w_g.data, w_g.dtype, col.data, col_dt, out_ptr, work_dt,
                        bias_g_ptr, bias_dt, nullptr, DType::F32, 1, Cout_g, p_cnt, K_col, 0, 0, 0,
                        0, P, false, false, /*row_bias=*/true, 1.0f, cfg.act);
      }
    }
  }
  if (need_f32_tmp)
    CastInto(stream, work_out, out);
  return out;
}

NnTensor ConvTranspose2d(ActivationArena& arena, StreamHandle stream, NnTensor input,
                         NnTensor weight, const NnTensor* bias, int stride_h, int stride_w,
                         int pad_h, int pad_w, int output_pad_h, int output_pad_w, Activation act,
                         DType out_dtype) {
  if (input.Rank() != 4 || weight.Rank() != 4)
    throw std::runtime_error("ConvTranspose2d expects NCHW input and weight tensors");
  if ((input.dtype != DType::F32 && input.dtype != DType::F16) ||
      (weight.dtype != DType::F32 && weight.dtype != DType::F16))
    throw std::runtime_error("ConvTranspose2d expects F32 or F16 operands");
  if (out_dtype != DType::F32 && out_dtype != DType::F16)
    throw std::runtime_error("ConvTranspose2d out_dtype must be F32 or F16");
  if (stride_h < 1 || stride_w < 1)
    throw std::runtime_error("ConvTranspose2d stride must be >= 1");

  const int64_t N = input.shape[0];
  const int64_t Cin = input.shape[1];
  const int64_t H = input.shape[2];
  const int64_t W = input.shape[3];
  const int64_t W_Cin = weight.shape[0];
  const int64_t Cout = weight.shape[1];
  const int64_t Kh = weight.shape[2];
  const int64_t Kw = weight.shape[3];

  if (Cin != W_Cin)
    throw std::runtime_error("ConvTranspose2d Cin mismatch");
  if (bias) {
    if (bias->Numel() != static_cast<size_t>(Cout))
      throw std::runtime_error("ConvTranspose2d bias size mismatch");
    if (bias->dtype != DType::F32 && bias->dtype != DType::F16)
      throw std::runtime_error("ConvTranspose2d bias must be F32 or F16");
  }

  const int64_t Hout = (H - 1) * stride_h - 2 * pad_h + Kh + output_pad_h;
  const int64_t Wout = (W - 1) * stride_w - 2 * pad_w + Kw + output_pad_w;
  if (Hout <= 0 || Wout <= 0)
    throw std::runtime_error("ConvTranspose2d non-positive output size");

  NnTensor out = arena.Allocate({N, Cout, Hout, Wout}, out_dtype);
  if (out.Empty())
    return out;

  const int64_t K_col = Cout * Kh * Kw;
  const int64_t P_in = H * W;
  const int64_t spatial_out = Hout * Wout;
  const cudaStream_t cu_stream = ToCudaStream(stream);
  const DType col_dt = (weight.dtype == DType::F16) ? DType::F16 : input.dtype;
  const void* bias_ptr = bias ? bias->data : nullptr;
  const DType bias_dt = bias ? bias->dtype : DType::F32;

  ArenaScope w_scope(arena);
  NnTensor w_t = arena.Allocate({K_col, Cin}, col_dt);
  {
    const dim3 tgrid(static_cast<unsigned>((K_col + 15) / 16),
                     static_cast<unsigned>((Cin + 15) / 16));
    Transpose2dWeightKernel<<<tgrid, dim3(16, 16), 0, cu_stream>>>(
        weight.data, w_t.data, static_cast<int>(Cin), static_cast<int>(K_col), weight.dtype,
        col_dt);
    CudaCheck(cudaGetLastError());
  }

  const bool non_overlap = (Kh == stride_h && Kw == stride_w && pad_h == 0 && pad_w == 0 &&
                            output_pad_h == 0 && output_pad_w == 0);
  if (non_overlap && K_col <= 65535) {
    NnTensor in_cast = (input.dtype == col_dt) ? input : Cast(arena, stream, input, col_dt);
    const size_t full_col_bytes =
        static_cast<size_t>(N) * static_cast<size_t>(K_col) * static_cast<size_t>(P_in) *
        DTypeBytes(col_dt);
    if (full_col_bytes <= kMaxScratchBytes && N <= 65535) {
      NnTensor col = arena.Allocate({N, K_col, P_in}, col_dt);
      GemmIntoStrided(stream, w_t.data, col_dt, in_cast.data, col_dt, col.data, col_dt, nullptr,
                      DType::F32, nullptr, DType::F32, static_cast<int>(N), K_col, P_in, Cin, 0,
                      Cin * P_in, K_col * P_in, 0, P_in, false, false, false, 1.0f,
                      Activation::None);
      const dim3 cgrid(static_cast<unsigned>((P_in + 255) / 256), static_cast<unsigned>(K_col),
                       static_cast<unsigned>(N));
      Col2ImNonOverlapBiasActKernel<<<cgrid, 256, 0, cu_stream>>>(
          col.data, bias_ptr, out.data, static_cast<int>(Cout), static_cast<int>(Kh),
          static_cast<int>(Kw), static_cast<int>(W), static_cast<int>(Hout),
          static_cast<int>(Wout), 0, static_cast<int>(P_in), col_dt, bias_dt, out_dtype,
          static_cast<int>(act));
      CudaCheck(cudaGetLastError());
      return out;
    }

    const size_t col_row_bytes = static_cast<size_t>(K_col) * DTypeBytes(col_dt);
    int64_t max_chunk =
        std::max<int64_t>(1, static_cast<int64_t>(kMaxScratchBytes / std::max<size_t>(1, col_row_bytes)));
    if (max_chunk >= 8)
      max_chunk &= ~int64_t{7};
    const int64_t chunk_p = std::min(P_in, max_chunk);
    for (int64_t n = 0; n < N; ++n) {
      NnTensor in_n = in_cast.Slice0(n, 1).View({Cin, P_in});
      NnTensor out_n = out.Slice0(n, 1);
      for (int64_t p0 = 0; p0 < P_in; p0 += chunk_p) {
        ArenaScope chunk_scope(arena);
        const int64_t p_cnt = std::min(chunk_p, P_in - p0);
        NnTensor in_chunk = in_n;
        if (p_cnt < P_in) {
          in_chunk = arena.Allocate({Cin, p_cnt}, col_dt);
          const void* src_off =
              static_cast<const uint8_t*>(in_n.data) + static_cast<size_t>(p0) * DTypeBytes(col_dt);
          const int64_t copy_in = Cin * p_cnt;
          CopyChannelsBiasActKernel<<<static_cast<unsigned>((copy_in + 255) / 256), 256, 0,
                                      cu_stream>>>(
              src_off, in_chunk.data, nullptr, static_cast<int>(Cin), static_cast<int>(P_in),
              static_cast<int>(p_cnt), 0, static_cast<int>(p_cnt), col_dt, DType::F32, 0);
          CudaCheck(cudaGetLastError());
        }
        NnTensor col = arena.Allocate({K_col, p_cnt}, col_dt);
        GemmIntoStrided(stream, w_t.data, col_dt, in_chunk.data, col_dt, col.data, col_dt, nullptr,
                        DType::F32, nullptr, DType::F32, 1, K_col, p_cnt, Cin, 0, 0, 0, 0, p_cnt,
                        false, false, false, 1.0f, Activation::None);
        const dim3 cgrid(static_cast<unsigned>((p_cnt + 255) / 256), static_cast<unsigned>(K_col),
                         1);
        Col2ImNonOverlapBiasActKernel<<<cgrid, 256, 0, cu_stream>>>(
            col.data, bias_ptr, out_n.data, static_cast<int>(Cout), static_cast<int>(Kh),
            static_cast<int>(Kw), static_cast<int>(W), static_cast<int>(Hout),
            static_cast<int>(Wout), static_cast<int>(p0), static_cast<int>(p_cnt), col_dt, bias_dt,
            out_dtype, static_cast<int>(act));
        CudaCheck(cudaGetLastError());
      }
    }
    return out;
  }

  const size_t col_row_bytes = static_cast<size_t>(K_col) * sizeof(float);
  const int64_t max_chunk =
      std::max<int64_t>(1, static_cast<int64_t>(kMaxScratchBytes / std::max<size_t>(1, col_row_bytes)));
  const int64_t chunk_p = std::min(P_in, max_chunk);

  for (int64_t n = 0; n < N; ++n) {
    ArenaScope scope(arena);
    NnTensor accum = arena.Allocate({Cout, Hout, Wout}, DType::F32);
    MemsetDeviceAsync(accum.data, 0, accum.Bytes(), stream);

    NnTensor in_n = input.Slice0(n, 1).View({Cin, P_in});
    for (int64_t p0 = 0; p0 < P_in; p0 += chunk_p) {
      ArenaScope chunk_scope(arena);
      const int64_t p_cnt = std::min(chunk_p, P_in - p0);
      NnTensor in_chunk = in_n;
      if (p_cnt < P_in) {
        in_chunk = arena.Allocate({Cin, p_cnt}, in_n.dtype);
        const void* src_off = static_cast<const uint8_t*>(in_n.data) +
                              static_cast<size_t>(p0) * DTypeBytes(in_n.dtype);
        const int64_t copy_in = Cin * p_cnt;
        CopyChannelsBiasActKernel<<<static_cast<unsigned>((copy_in + 255) / 256), 256, 0,
                                    cu_stream>>>(
            src_off, in_chunk.data, nullptr, static_cast<int>(Cin), static_cast<int>(P_in),
            static_cast<int>(p_cnt), 0, static_cast<int>(p_cnt), in_n.dtype, DType::F32, 0);
        CudaCheck(cudaGetLastError());
      }

      NnTensor col = Gemm(arena, stream, w_t, in_chunk, false, false, nullptr, Activation::None,
                          nullptr, DType::F32, 1.0f);
      const int64_t tap_total = Cout * p_cnt;
      for (int64_t kh = 0; kh < Kh; ++kh) {
        for (int64_t kw = 0; kw < Kw; ++kw) {
          ScatterCol2ImTapKernel<<<static_cast<unsigned>((tap_total + 255) / 256), 256, 0,
                                   cu_stream>>>(
              col.Ptr<float>(), accum.Ptr<float>(), static_cast<int>(Cout), static_cast<int>(Kh),
              static_cast<int>(Kw), static_cast<int>(W), static_cast<int>(Hout),
              static_cast<int>(Wout), stride_h, stride_w, pad_h, pad_w, static_cast<int>(p0),
              static_cast<int>(p_cnt), static_cast<int>(kh), static_cast<int>(kw));
          CudaCheck(cudaGetLastError());
        }
      }
    }

    NnTensor out_n = out.Slice0(n, 1);
    const int64_t epi_total = Cout * spatial_out;
    ConvTransposeEpilogueKernel<<<static_cast<unsigned>((epi_total + 255) / 256), 256, 0,
                                  cu_stream>>>(
        accum.Ptr<float>(), out_n.data, bias ? bias->data : nullptr, static_cast<int>(Cout),
        static_cast<int>(spatial_out), out_dtype, bias ? bias->dtype : DType::F32,
        static_cast<int>(act));
    CudaCheck(cudaGetLastError());
  }
  return out;
}

NnTensor MaxPool2d(ActivationArena& arena, StreamHandle stream, NnTensor input, int kernel_h,
                   int kernel_w, int stride_h, int stride_w, int pad_h, int pad_w) {
  if (input.Rank() != 4)
    throw std::runtime_error("MaxPool2d expects NCHW input");
  if (input.dtype != DType::F32 && input.dtype != DType::F16)
    throw std::runtime_error("MaxPool2d expects F32 or F16 input");
  if (kernel_h < 1 || kernel_w < 1 || stride_h < 1 || stride_w < 1)
    throw std::runtime_error("MaxPool2d invalid kernel/stride");

  const int64_t N = input.shape[0];
  const int64_t C = input.shape[1];
  const int64_t H = input.shape[2];
  const int64_t W = input.shape[3];
  const int64_t Hout = (H + 2 * pad_h - kernel_h) / stride_h + 1;
  const int64_t Wout = (W + 2 * pad_w - kernel_w) / stride_w + 1;
  if (Hout <= 0 || Wout <= 0)
    throw std::runtime_error("MaxPool2d non-positive output dimensions");

  NnTensor out = arena.Allocate({N, C, Hout, Wout}, input.dtype);
  if (out.Empty())
    return out;

  const int64_t total = out.Numel();
  const cudaStream_t cu_stream = ToCudaStream(stream);
  MaxPool2dKernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, cu_stream>>>(
      input.data, out.data, static_cast<int>(N), static_cast<int>(C), static_cast<int>(H),
      static_cast<int>(W), static_cast<int>(Hout), static_cast<int>(Wout), kernel_h, kernel_w,
      stride_h, stride_w, pad_h, pad_w, input.dtype);
  CudaCheck(cudaGetLastError());
  return out;
}

}  // namespace geosun::nn