#include "nn/ops.h"
#include "gpu/device_cuda.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace geosun::nn {
namespace {

__device__ __forceinline__ float ActElemDevice(float x, int act) {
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

__device__ __forceinline__ float ReadF(const void* ptr, int64_t idx, DType dt) {
  if (dt == DType::F16)
    return __half2float(static_cast<const __half*>(ptr)[idx]);
  return static_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ void WriteF(void* ptr, int64_t idx, float val, DType dt) {
  if (dt == DType::F16)
    static_cast<__half*>(ptr)[idx] = __float2half_rn(val);
  else
    static_cast<float*>(ptr)[idx] = val;
}

__device__ __forceinline__ float WarpSum(float val) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1)
    val += __shfl_xor_sync(0xFFFFFFFFu, val, mask);
  return val;
}

__device__ __forceinline__ float BlockReduceSum(float val, float* smem) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  val = WarpSum(val);
  if (lane == 0)
    smem[warp] = val;
  __syncthreads();
  float out = 0.0f;
  if (warp == 0) {
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    out = (lane < nwarps) ? smem[lane] : 0.0f;
    out = WarpSum(out);
    if (lane == 0)
      smem[0] = out;
  }
  __syncthreads();
  const float res = smem[0];
  __syncthreads();
  return res;
}

__device__ __forceinline__ float BlockReduceMax(float val, float* smem) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1)
    val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, mask));
  if (lane == 0)
    smem[warp] = val;
  __syncthreads();
  if (warp == 0) {
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    float out = (lane < nwarps) ? smem[lane] : -CUDART_INF_F;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
      out = fmaxf(out, __shfl_xor_sync(0xFFFFFFFFu, out, mask));
    if (lane == 0)
      smem[0] = out;
  }
  __syncthreads();
  const float res = smem[0];
  __syncthreads();
  return res;
}

// --- Cast ---

__global__ void CastKernel(const void* __restrict__ src, void* __restrict__ dst, int64_t n,
                           DType src_dt, DType dst_dt) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  WriteF(dst, idx, ReadF(src, idx, src_dt), dst_dt);
}

__global__ void CastF32ToF16Vec4Kernel(const float4* __restrict__ src, uint2* __restrict__ dst,
                                       int64_t n4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n4)
    return;
  const float4 f = src[idx];
  const __half2 lo = __floats2half2_rn(f.x, f.y);
  const __half2 hi = __floats2half2_rn(f.z, f.w);
  uint2 u;
  u.x = *reinterpret_cast<const unsigned int*>(&lo);
  u.y = *reinterpret_cast<const unsigned int*>(&hi);
  dst[idx] = u;
}

__global__ void CastF16ToF32Vec4Kernel(const uint2* __restrict__ src, float4* __restrict__ dst,
                                       int64_t n4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n4)
    return;
  const uint2 u = src[idx];
  const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  dst[idx] = make_float4(lo.x, lo.y, hi.x, hi.y);
}

// --- Broadcast binary ops (up to 6D) ---

struct BroadcastPlan6D {
  int rank = 0;
  int64_t out_dims[6] = {1, 1, 1, 1, 1, 1};
  int64_t a_strides[6] = {};
  int64_t b_strides[6] = {};
  std::vector<int64_t> out_shape;
};

BroadcastPlan6D MakeBroadcastPlan(const NnTensor& a, const NnTensor& b) {
  const int r = std::max(a.Rank(), b.Rank());
  if (r == 0 || r > 6)
    throw std::runtime_error("Broadcast op supports tensor ranks 1..6");

  BroadcastPlan6D plan;
  plan.rank = r;
  int64_t a_dims[6] = {1, 1, 1, 1, 1, 1};
  int64_t b_dims[6] = {1, 1, 1, 1, 1, 1};
  for (int i = 0; i < a.Rank(); ++i)
    a_dims[r - a.Rank() + i] = a.shape[static_cast<size_t>(i)];
  for (int i = 0; i < b.Rank(); ++i)
    b_dims[r - b.Rank() + i] = b.shape[static_cast<size_t>(i)];

  plan.out_shape.resize(static_cast<size_t>(r));
  for (int i = 0; i < r; ++i) {
    if (a_dims[i] != b_dims[i] && a_dims[i] != 1 && b_dims[i] != 1)
      throw std::runtime_error("Incompatible shapes for broadcast binary op");
    plan.out_dims[i] = std::max(a_dims[i], b_dims[i]);
    plan.out_shape[static_cast<size_t>(i)] = plan.out_dims[i];
  }

  int64_t sa = 1, sb = 1;
  for (int i = r - 1; i >= 0; --i) {
    plan.a_strides[i] = (a_dims[i] == 1) ? 0 : sa;
    plan.b_strides[i] = (b_dims[i] == 1) ? 0 : sb;
    sa *= a_dims[i];
    sb *= b_dims[i];
  }
  return plan;
}

__global__ void BroadcastBinaryKernel(const void* __restrict__ a, const void* __restrict__ b,
                                      void* __restrict__ out, int64_t n, BroadcastPlan6D plan,
                                      DType a_dt, DType b_dt, DType out_dt, int op) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;

  int64_t rem = idx;
  int64_t off_a = 0;
  int64_t off_b = 0;
  for (int d = plan.rank - 1; d >= 0; --d) {
    const int64_t dim = plan.out_dims[d];
    const int64_t coord = rem % dim;
    rem /= dim;
    off_a += coord * plan.a_strides[d];
    off_b += coord * plan.b_strides[d];
  }

  const float va = ReadF(a, off_a, a_dt);
  const float vb = ReadF(b, off_b, b_dt);
  const float res = (op == 0) ? (va + vb) : (va * vb);
  WriteF(out, idx, res, out_dt);
}

__global__ void ContiguousBinaryScalarKernel(const void* __restrict__ a, const void* __restrict__ b,
                                             void* __restrict__ out, int64_t n, DType a_dt,
                                             DType b_dt, DType out_dt, int op) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  const float va = ReadF(a, idx, a_dt);
  const float vb = ReadF(b, idx, b_dt);
  WriteF(out, idx, (op == 0) ? (va + vb) : (va * vb), out_dt);
}

__global__ void ContiguousBinaryF32Vec4Kernel(const float4* __restrict__ a,
                                              const float4* __restrict__ b,
                                              float4* __restrict__ out, int64_t n4, int op) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n4)
    return;
  const float4 va = a[idx];
  const float4 vb = b[idx];
  out[idx] = (op == 0) ? make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w)
                       : make_float4(va.x * vb.x, va.y * vb.y, va.z * vb.z, va.w * vb.w);
}

__global__ void ContiguousBinaryF16Vec4Kernel(const uint2* __restrict__ a,
                                              const uint2* __restrict__ b,
                                              uint2* __restrict__ out, int64_t n4, int op) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n4)
    return;
  const uint2 ua = a[idx];
  const uint2 ub = b[idx];
  const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&ua.x));
  const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&ua.y));
  const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&ub.x));
  const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&ub.y));
  const __half2 o0 = (op == 0) ? __floats2half2_rn(a0.x + b0.x, a0.y + b0.y)
                               : __floats2half2_rn(a0.x * b0.x, a0.y * b0.y);
  const __half2 o1 = (op == 0) ? __floats2half2_rn(a1.x + b1.x, a1.y + b1.y)
                               : __floats2half2_rn(a1.x * b1.x, a1.y * b1.y);
  uint2 res;
  res.x = *reinterpret_cast<const unsigned int*>(&o0);
  res.y = *reinterpret_cast<const unsigned int*>(&o1);
  out[idx] = res;
}

__global__ void ScaleBiasKernel(const void* __restrict__ x, void* __restrict__ out, int64_t n,
                                float scale, float bias, DType dt) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  WriteF(out, idx, ReadF(x, idx, dt) * scale + bias, dt);
}

__global__ void ActivationKernel(const void* __restrict__ x, void* __restrict__ out, int64_t n,
                                 int act, DType in_dt, DType out_dt) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  WriteF(out, idx, ActElemDevice(ReadF(x, idx, in_dt), act), out_dt);
}

// --- LayerNorm / LayerNorm2d / GroupNorm / Softmax ---

__global__ void LayerNormFastKernel(const void* __restrict__ x, const void* __restrict__ residual,
                                    const void* __restrict__ weight, const void* __restrict__ bias,
                                    void* __restrict__ out, int rows, int D, float eps, DType x_dt,
                                    DType r_dt, DType w_dt, DType b_dt, DType o_dt, int act) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows)
    return;
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  __shared__ float smem[32];

  const int64_t base = static_cast<int64_t>(row) * D;
  float vals[8];
  float sum = 0.0f;
  int count = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = tid + i * bdim;
    if (d < D) {
      float v = ReadF(x, base + d, x_dt);
      if (residual)
        v += ReadF(residual, base + d, r_dt);
      vals[i] = v;
      sum += v;
      count = i + 1;
    }
  }
  const float mean = BlockReduceSum(sum, smem) / static_cast<float>(D);

  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (i < count) {
      const float diff = vals[i] - mean;
      sq += diff * diff;
    }
  }
  const float var = BlockReduceSum(sq, smem) / static_cast<float>(D);
  const float inv_std = rsqrtf(var + eps);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = tid + i * bdim;
    if (d < D) {
      float norm = (vals[i] - mean) * inv_std;
      if (weight)
        norm *= ReadF(weight, d, w_dt);
      if (bias)
        norm += ReadF(bias, d, b_dt);
      if (act != 0)
        norm = ActElemDevice(norm, act);
      WriteF(out, base + d, norm, o_dt);
    }
  }
}

__global__ void LayerNormKernel(const void* __restrict__ x, const void* __restrict__ residual,
                                const void* __restrict__ weight, const void* __restrict__ bias,
                                void* __restrict__ out, int rows, int D, float eps, DType x_dt,
                                DType r_dt, DType w_dt, DType b_dt, DType o_dt, int act) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows)
    return;
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  __shared__ float smem[32];

  const int64_t base = static_cast<int64_t>(row) * D;
  float sum = 0.0f;
  for (int d = tid; d < D; d += bdim) {
    float v = ReadF(x, base + d, x_dt);
    if (residual)
      v += ReadF(residual, base + d, r_dt);
    sum += v;
  }
  const float mean = BlockReduceSum(sum, smem) / static_cast<float>(D);

  float sq = 0.0f;
  for (int d = tid; d < D; d += bdim) {
    float v = ReadF(x, base + d, x_dt);
    if (residual)
      v += ReadF(residual, base + d, r_dt);
    const float diff = v - mean;
    sq += diff * diff;
  }
  const float var = BlockReduceSum(sq, smem) / static_cast<float>(D);
  const float inv_std = rsqrtf(var + eps);

  for (int d = tid; d < D; d += bdim) {
    float v = ReadF(x, base + d, x_dt);
    if (residual)
      v += ReadF(residual, base + d, r_dt);
    float norm = (v - mean) * inv_std;
    if (weight)
      norm *= ReadF(weight, d, w_dt);
    if (bias)
      norm += ReadF(bias, d, b_dt);
    if (act != 0)
      norm = ActElemDevice(norm, act);
    WriteF(out, base + d, norm, o_dt);
  }
}

// 4 warps per block, 1 warp per spatial location (n, h, w).
__global__ void LayerNorm2dKernel(const void* __restrict__ x, const void* __restrict__ weight,
                                  const void* __restrict__ bias, void* __restrict__ out, int N,
                                  int C, int spatial, float eps, DType x_dt, DType w_dt,
                                  DType b_dt) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int pos = static_cast<int>(blockIdx.x) * 4 + warp_id;
  const int total_pos = N * spatial;
  if (pos >= total_pos)
    return;

  const int n = pos / spatial;
  const int p = pos % spatial;
  const int64_t base = static_cast<int64_t>(n) * C * spatial + p;

  float sum = 0.0f;
  for (int c = lane; c < C; c += 32)
    sum += ReadF(x, base + static_cast<int64_t>(c) * spatial, x_dt);
  const float mean = WarpSum(sum) / static_cast<float>(C);

  float sq = 0.0f;
  for (int c = lane; c < C; c += 32) {
    const float diff = ReadF(x, base + static_cast<int64_t>(c) * spatial, x_dt) - mean;
    sq += diff * diff;
  }
  const float var = WarpSum(sq) / static_cast<float>(C);
  const float inv_std = rsqrtf(var + eps);

  for (int c = lane; c < C; c += 32) {
    float norm = (ReadF(x, base + static_cast<int64_t>(c) * spatial, x_dt) - mean) * inv_std;
    if (weight)
      norm *= ReadF(weight, c, w_dt);
    if (bias)
      norm += ReadF(bias, c, b_dt);
    WriteF(out, base + static_cast<int64_t>(c) * spatial, norm, x_dt);
  }
}

__global__ void GroupNormKernel(const void* __restrict__ x, const void* __restrict__ weight,
                                const void* __restrict__ bias, void* __restrict__ out, int N,
                                int C, int spatial, int num_groups, float eps, DType x_dt,
                                DType w_dt, DType b_dt) {
  const int ng = static_cast<int>(blockIdx.x);
  if (ng >= N * num_groups)
    return;
  const int n = ng / num_groups;
  const int g = ng % num_groups;
  const int c_per_g = C / num_groups;
  const int64_t group_elems = static_cast<int64_t>(c_per_g) * spatial;
  const int64_t base = (static_cast<int64_t>(n) * C + g * c_per_g) * spatial;

  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  __shared__ float smem[32];

  float sum = 0.0f;
  for (int64_t i = tid; i < group_elems; i += bdim)
    sum += ReadF(x, base + i, x_dt);
  const float mean = BlockReduceSum(sum, smem) / static_cast<float>(group_elems);

  float sq = 0.0f;
  for (int64_t i = tid; i < group_elems; i += bdim) {
    const float diff = ReadF(x, base + i, x_dt) - mean;
    sq += diff * diff;
  }
  const float var = BlockReduceSum(sq, smem) / static_cast<float>(group_elems);
  const float inv_std = rsqrtf(var + eps);

  for (int64_t i = tid; i < group_elems; i += bdim) {
    const int c = g * c_per_g + static_cast<int>(i / spatial);
    float norm = (ReadF(x, base + i, x_dt) - mean) * inv_std;
    if (weight)
      norm *= ReadF(weight, c, w_dt);
    if (bias)
      norm += ReadF(bias, c, b_dt);
    WriteF(out, base + i, norm, x_dt);
  }
}

__global__ void GroupNormSumKernel(const void* __restrict__ x, float* __restrict__ stats, int C,
                                   int spatial, int num_groups, DType x_dt) {
  const int tile = static_cast<int>(blockIdx.x);
  const int ng = static_cast<int>(blockIdx.y);
  const int n = ng / num_groups;
  const int g = ng - n * num_groups;
  const int c_per_g = C / num_groups;
  const int64_t group_elems = static_cast<int64_t>(c_per_g) * spatial;
  const int64_t base = (static_cast<int64_t>(n) * C + g * c_per_g) * spatial;

  const int tid = static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
  const int64_t start = static_cast<int64_t>(tile) * blockDim.x + tid;
  __shared__ float smem[32];

  float sum = 0.0f;
  const bool vec4_f32 = (x_dt == DType::F32) && ((group_elems & 3) == 0) &&
                        ((reinterpret_cast<uintptr_t>(x) & 15) == 0) && ((base & 3) == 0);
  if (vec4_f32) {
    const float4* xf = reinterpret_cast<const float4*>(static_cast<const float*>(x) + base);
    const int64_t n4 = group_elems >> 2;
    for (int64_t i4 = start; i4 < n4; i4 += stride) {
      const float4 v = xf[i4];
      sum += v.x + v.y + v.z + v.w;
    }
  } else {
    for (int64_t i = start; i < group_elems; i += stride)
      sum += ReadF(x, base + i, x_dt);
  }
  const float bsum = BlockReduceSum(sum, smem);
  if (tid == 0)
    atomicAdd(&stats[ng * 2 + 0], bsum);
}

__global__ void GroupNormVarKernel(const void* __restrict__ x, float* __restrict__ stats, int C,
                                   int spatial, int num_groups, DType x_dt) {
  const int tile = static_cast<int>(blockIdx.x);
  const int ng = static_cast<int>(blockIdx.y);
  const int n = ng / num_groups;
  const int g = ng - n * num_groups;
  const int c_per_g = C / num_groups;
  const int64_t group_elems = static_cast<int64_t>(c_per_g) * spatial;
  const int64_t base = (static_cast<int64_t>(n) * C + g * c_per_g) * spatial;

  const float mean = stats[ng * 2 + 0] / static_cast<float>(group_elems);
  const int tid = static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
  const int64_t start = static_cast<int64_t>(tile) * blockDim.x + tid;
  __shared__ float smem[32];

  float sq = 0.0f;
  const bool vec4_f32 = (x_dt == DType::F32) && ((group_elems & 3) == 0) &&
                        ((reinterpret_cast<uintptr_t>(x) & 15) == 0) && ((base & 3) == 0);
  if (vec4_f32) {
    const float4* xf = reinterpret_cast<const float4*>(static_cast<const float*>(x) + base);
    const int64_t n4 = group_elems >> 2;
    for (int64_t i4 = start; i4 < n4; i4 += stride) {
      const float4 v = xf[i4];
      const float d0 = v.x - mean;
      const float d1 = v.y - mean;
      const float d2 = v.z - mean;
      const float d3 = v.w - mean;
      sq += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
    }
  } else {
    for (int64_t i = start; i < group_elems; i += stride) {
      const float d = ReadF(x, base + i, x_dt) - mean;
      sq += d * d;
    }
  }
  const float bsq = BlockReduceSum(sq, smem);
  if (tid == 0)
    atomicAdd(&stats[ng * 2 + 1], bsq);
}

__global__ void GroupNormApplyKernel(const void* __restrict__ x, const float* __restrict__ stats,
                                     const void* __restrict__ weight, const void* __restrict__ bias,
                                     void* __restrict__ out, int C, int spatial, int num_groups,
                                     float eps, DType x_dt, DType w_dt, DType b_dt) {
  const int tile = static_cast<int>(blockIdx.x);
  const int ng = static_cast<int>(blockIdx.y);
  const int n = ng / num_groups;
  const int g = ng - n * num_groups;
  const int c_per_g = C / num_groups;
  const int64_t group_elems = static_cast<int64_t>(c_per_g) * spatial;
  const int64_t base = (static_cast<int64_t>(n) * C + g * c_per_g) * spatial;

  const float mean = stats[ng * 2 + 0] / static_cast<float>(group_elems);
  const float var = stats[ng * 2 + 1] / static_cast<float>(group_elems);
  const float inv_std = rsqrtf(var + eps);

  const int tid = static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
  const int64_t start = static_cast<int64_t>(tile) * blockDim.x + tid;

  for (int64_t i = start; i < group_elems; i += stride) {
    const int c = g * c_per_g + static_cast<int>(i / spatial);
    float norm = (ReadF(x, base + i, x_dt) - mean) * inv_std;
    if (weight)
      norm *= ReadF(weight, c, w_dt);
    if (bias)
      norm += ReadF(bias, c, b_dt);
    WriteF(out, base + i, norm, x_dt);
  }
}

__global__ void SoftmaxKernel(const void* __restrict__ x, void* __restrict__ out, int rows, int D,
                              DType dt) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows)
    return;
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  __shared__ float smem[32];

  const int64_t base = static_cast<int64_t>(row) * D;
  float mx = -CUDART_INF_F;
  for (int d = tid; d < D; d += bdim)
    mx = fmaxf(mx, ReadF(x, base + d, dt));
  mx = BlockReduceMax(mx, smem);

  float sum = 0.0f;
  for (int d = tid; d < D; d += bdim)
    sum += expf(ReadF(x, base + d, dt) - mx);
  sum = BlockReduceSum(sum, smem);
  const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

  for (int d = tid; d < D; d += bdim)
    WriteF(out, base + d, expf(ReadF(x, base + d, dt) - mx) * inv, dt);
}

// --- Permute / Concat ---

struct PermutePlan {
  int rank = 0;
  int64_t out_dims[5] = {1, 1, 1, 1, 1};
  int64_t in_strides_for_out[5] = {};
};

__global__ void PermuteKernel(const void* __restrict__ src, void* __restrict__ dst, int64_t n,
                              PermutePlan plan, DType dt) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  int64_t rem = idx;
  int64_t src_idx = 0;
  for (int d = plan.rank - 1; d >= 0; --d) {
    const int64_t dim = plan.out_dims[d];
    const int64_t coord = rem % dim;
    rem /= dim;
    src_idx += coord * plan.in_strides_for_out[d];
  }
  WriteF(dst, idx, ReadF(src, src_idx, dt), dt);
}

template <typename T>
__global__ void Permute0213Kernel(const T* __restrict__ src, T* __restrict__ dst, int B, int N,
                                  int H, int D) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  const int total_rows = B * H * N;
  if (row >= total_rows)
    return;

  const int n = row % N;
  const int rem = row / N;
  const int h = rem % H;
  const int b = rem / H;

  const int64_t src_row = ((static_cast<int64_t>(b) * N + n) * H + h) * D;
  const int64_t dst_row = static_cast<int64_t>(row) * D;
  for (int d = lane; d < D; d += 32)
    dst[dst_row + d] = src[src_row + d];
}

template <typename T>
__global__ void TransposeLast2DTiledKernel(const T* __restrict__ src, T* __restrict__ dst, int M,
                                           int N) {
  __shared__ T tile[32][33];
  const int b = static_cast<int>(blockIdx.z);
  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const int x = static_cast<int>(blockIdx.x) * 32 + tx;
  const int y0 = static_cast<int>(blockIdx.y) * 32 + ty;
  const int64_t base = static_cast<int64_t>(b) * M * N;

#pragma unroll
  for (int k = 0; k < 32; k += 8) {
    if (x < N && (y0 + k) < M)
      tile[ty + k][tx] = src[base + static_cast<int64_t>(y0 + k) * N + x];
  }
  __syncthreads();

  const int ox = static_cast<int>(blockIdx.y) * 32 + tx;
  const int oy0 = static_cast<int>(blockIdx.x) * 32 + ty;
#pragma unroll
  for (int k = 0; k < 32; k += 8) {
    if (ox < M && (oy0 + k) < N)
      dst[base + static_cast<int64_t>(oy0 + k) * M + ox] = tile[tx][ty + k];
  }
}

__global__ void PermuteI32Kernel(const int32_t* __restrict__ src, int32_t* __restrict__ dst,
                                 int64_t n, PermutePlan plan) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  int64_t rem = idx;
  int64_t src_idx = 0;
  for (int d = plan.rank - 1; d >= 0; --d) {
    const int64_t dim = plan.out_dims[d];
    const int64_t coord = rem % dim;
    rem /= dim;
    src_idx += coord * plan.in_strides_for_out[d];
  }
  dst[idx] = src[src_idx];
}

__global__ void ConcatSliceKernel(const void* __restrict__ src, void* __restrict__ dst,
                                  int64_t outer, int64_t inner, int64_t src_axis_dim,
                                  int64_t dst_axis_dim, int64_t axis_offset, DType dt) {
  const int64_t total = outer * src_axis_dim * inner;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const int64_t in_coord = idx % inner;
  const int64_t tmp = idx / inner;
  const int64_t a_coord = tmp % src_axis_dim;
  const int64_t o_coord = tmp / src_axis_dim;

  const int64_t dst_idx = ((o_coord * dst_axis_dim) + (axis_offset + a_coord)) * inner + in_coord;
  if (dt == DType::I32)
    static_cast<int32_t*>(dst)[dst_idx] = static_cast<const int32_t*>(src)[idx];
  else if (dt == DType::I64)
    static_cast<int64_t*>(dst)[dst_idx] = static_cast<const int64_t*>(src)[idx];
  else
    WriteF(dst, dst_idx, ReadF(src, idx, dt), dt);
}

// --- Resize2d & GridSample2d ---

__device__ __forceinline__ float CubicConv1(float x) {
  constexpr float a = -0.75f;
  return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
}

__device__ __forceinline__ float CubicConv2(float x) {
  constexpr float a = -0.75f;
  return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
}

__device__ __forceinline__ int ClampIdx(int i, int hi) {
  return i < 0 ? 0 : (i > hi ? hi : i);
}

template <bool ChannelsLast>
__global__ void Resize2dKernel(const void* __restrict__ input, void* __restrict__ output, int N,
                               int C, int H, int W, int Hout, int Wout, int mode,
                               bool align_corners, DType in_dt, DType out_dt) {
  const int64_t total = static_cast<int64_t>(N) * C * Hout * Wout;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const int64_t pixel = ChannelsLast ? idx / C : idx;
  const int ow = static_cast<int>(pixel % Wout);
  const int64_t row = pixel / Wout;
  const int oh = static_cast<int>(row % Hout);
  const int64_t plane = row / Hout;
  const int64_t base = ChannelsLast ? plane * H * W * C + idx % C : plane * H * W;
  auto read = [&](int y, int x) {
    const int64_t src = static_cast<int64_t>(y) * W + x;
    return ReadF(input, base + src * (ChannelsLast ? C : 1), in_dt);
  };

  if (mode == 0) {  // Nearest
    const float sy = static_cast<float>(H) / static_cast<float>(Hout);
    const float sx = static_cast<float>(W) / static_cast<float>(Wout);
    const int iy = min(static_cast<int>(floorf(static_cast<float>(oh) * sy)), H - 1);
    const int ix = min(static_cast<int>(floorf(static_cast<float>(ow) * sx)), W - 1);
    WriteF(output, idx, read(iy, ix), out_dt);
    return;
  }

  auto map_coord = [align_corners](int dst, int in_sz, int out_sz) -> float {
    if (align_corners) {
      if (out_sz <= 1)
        return 0.0f;
      return static_cast<float>(dst) * static_cast<float>(in_sz - 1) /
             static_cast<float>(out_sz - 1);
    }
    return (static_cast<float>(dst) + 0.5f) * (static_cast<float>(in_sz) / out_sz) - 0.5f;
  };

  const float ry = map_coord(oh, H, Hout);
  const float rx = map_coord(ow, W, Wout);

  if (mode == 1) {  // Bilinear
    const float cy = fminf(fmaxf(ry, 0.0f), static_cast<float>(H - 1));
    const float cx = fminf(fmaxf(rx, 0.0f), static_cast<float>(W - 1));
    const int y0 = static_cast<int>(floorf(cy));
    const int x0 = static_cast<int>(floorf(cx));
    const int y1 = min(y0 + 1, H - 1);
    const int x1 = min(x0 + 1, W - 1);
    const float wy1 = cy - static_cast<float>(y0);
    const float wx1 = cx - static_cast<float>(x0);
    const float wy0 = 1.0f - wy1;
    const float wx0 = 1.0f - wx1;

    const float v00 = read(y0, x0);
    const float v01 = read(y0, x1);
    const float v10 = read(y1, x0);
    const float v11 = read(y1, x1);
    const float out_v = wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11);
    WriteF(output, idx, out_v, out_dt);
    return;
  }

  // Bicubic (PyTorch Keys cubic a = -0.75).
  const int by = static_cast<int>(floorf(ry));
  const int bx = static_cast<int>(floorf(rx));
  const float ty = ry - static_cast<float>(by);
  const float tx = rx - static_cast<float>(bx);

  const float wy[4] = {CubicConv2(1.0f + ty), CubicConv1(ty), CubicConv1(1.0f - ty),
                       CubicConv2(2.0f - ty)};
  const float wx[4] = {CubicConv2(1.0f + tx), CubicConv1(tx), CubicConv1(1.0f - tx),
                       CubicConv2(2.0f - tx)};

  float sum = 0.0f;
  for (int j = 0; j < 4; ++j) {
    const int iy = ClampIdx(by - 1 + j, H - 1);
    float row_sum = 0.0f;
    for (int i = 0; i < 4; ++i) {
      const int ix = ClampIdx(bx - 1 + i, W - 1);
      row_sum += wx[i] * read(iy, ix);
    }
    sum += wy[j] * row_sum;
  }
  WriteF(output, idx, sum, out_dt);
}

__global__ void GridSample2dKernel(const void* __restrict__ input, const void* __restrict__ grid,
                                   void* __restrict__ output, int N, int C, int H, int W,
                                   int Hout, int Wout, bool align_corners, DType in_dt,
                                   DType g_dt) {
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

  const int64_t g_idx = ((static_cast<int64_t>(n) * Hout + oh) * Wout + ow) * 2;
  const float gx = ReadF(grid, g_idx, g_dt);
  const float gy = ReadF(grid, g_idx + 1, g_dt);

  const float ix = align_corners ? (W > 1 ? ((gx + 1.0f) * 0.5f * static_cast<float>(W - 1)) : 0.0f)
                                 : (((gx + 1.0f) * static_cast<float>(W) - 1.0f) * 0.5f);
  const float iy = align_corners ? (H > 1 ? ((gy + 1.0f) * 0.5f * static_cast<float>(H - 1)) : 0.0f)
                                 : (((gy + 1.0f) * static_cast<float>(H) - 1.0f) * 0.5f);

  const int ix_nw = static_cast<int>(floorf(ix));
  const int iy_nw = static_cast<int>(floorf(iy));
  const int ix_ne = ix_nw + 1;
  const int iy_ne = iy_nw;
  const int ix_sw = ix_nw;
  const int iy_sw = iy_nw + 1;
  const int ix_se = ix_nw + 1;
  const int iy_se = iy_nw + 1;

  const float nw = (static_cast<float>(ix_se) - ix) * (static_cast<float>(iy_se) - iy);
  const float ne = (ix - static_cast<float>(ix_sw)) * (static_cast<float>(iy_sw) - iy);
  const float sw = (static_cast<float>(ix_ne) - ix) * (iy - static_cast<float>(iy_ne));
  const float se = (ix - static_cast<float>(ix_nw)) * (iy - static_cast<float>(iy_nw));

  const int64_t base = (static_cast<int64_t>(n) * C + c) * H * W;
  float val = 0.0f;
  if (ix_nw >= 0 && ix_nw < W && iy_nw >= 0 && iy_nw < H)
    val += nw * ReadF(input, base + static_cast<int64_t>(iy_nw) * W + ix_nw, in_dt);
  if (ix_ne >= 0 && ix_ne < W && iy_ne >= 0 && iy_ne < H)
    val += ne * ReadF(input, base + static_cast<int64_t>(iy_ne) * W + ix_ne, in_dt);
  if (ix_sw >= 0 && ix_sw < W && iy_sw >= 0 && iy_sw < H)
    val += sw * ReadF(input, base + static_cast<int64_t>(iy_sw) * W + ix_sw, in_dt);
  if (ix_se >= 0 && ix_se < W && iy_se >= 0 && iy_se < H)
    val += se * ReadF(input, base + static_cast<int64_t>(iy_se) * W + ix_se, in_dt);

  WriteF(output, idx, val, in_dt);
}

// --- RoPE Paired ---

__global__ void ApplyRopePairedKernel(const void* __restrict__ x, const void* __restrict__ cos_buf,
                                      const void* __restrict__ sin_buf, void* __restrict__ out,
                                      int B, int H, int S, int D, bool broadcast_b, DType x_dt,
                                      DType cs_dt) {
  const int half_d = D / 2;
  const int64_t total = static_cast<int64_t>(B) * H * S * half_d;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const int pair = static_cast<int>(idx % half_d);
  int64_t t = idx / half_d;
  const int s = static_cast<int>(t % S);
  t /= S;
  const int h = static_cast<int>(t % H);
  const int b = static_cast<int>(t / H);

  const int d0 = pair * 2;
  const int d1 = d0 + 1;
  const int64_t x_base = ((static_cast<int64_t>(b) * H + h) * S + s) * D;
  const int64_t cs_base = (static_cast<int64_t>(broadcast_b ? 0 : b) * S + s) * D;

  const float x0 = ReadF(x, x_base + d0, x_dt);
  const float x1 = ReadF(x, x_base + d1, x_dt);
  const float c0 = ReadF(cos_buf, cs_base + d0, cs_dt);
  const float s0 = ReadF(sin_buf, cs_base + d0, cs_dt);
  const float c1 = ReadF(cos_buf, cs_base + d1, cs_dt);
  const float s1 = ReadF(sin_buf, cs_base + d1, cs_dt);

  WriteF(out, x_base + d0, x0 * c0 - x1 * s0, x_dt);
  WriteF(out, x_base + d1, x1 * c1 + x0 * s1, x_dt);
}

__global__ void CosSinInterleaveKernel(const void* __restrict__ proj, float* __restrict__ out_cos,
                                       float* __restrict__ out_sin, int64_t n, DType dt) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  const float angle = ReadF(proj, idx, dt);
  float s = 0.0f, c = 0.0f;
  sincosf(angle, &s, &c);
  out_cos[2 * idx] = c;
  out_cos[2 * idx + 1] = c;
  out_sin[2 * idx] = s;
  out_sin[2 * idx + 1] = s;
}

// --- SplitQkv & MergeHeads ---

__global__ void SplitQkvPairKernel(const void* __restrict__ qkv, const void* __restrict__ cos_buf,
                                   const void* __restrict__ sin_buf, void* __restrict__ out_q,
                                   void* __restrict__ out_k, void* __restrict__ out_v, int B, int S,
                                   int H, int Dh, bool broadcast_b, DType dt, DType cs_dt) {
  const int half_d = Dh / 2;
  const int H_half_d = H * half_d;
  const int64_t total = static_cast<int64_t>(B) * H * S * half_d;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const int idx_i = static_cast<int>(idx);
  const int pair = idx_i % half_d;
  int rem = idx_i / half_d;
  const int s = rem % S;
  rem /= S;
  const int h = rem % H;
  const int b = rem / H;

  const int bs = b * S + s;
  const int base_pairs = (bs * 3 * H + h) * half_d + pair;
  const int q_pair_in = base_pairs;
  const int k_pair_in = base_pairs + H_half_d;
  const int v_pair_in = base_pairs + 2 * H_half_d;
  const int out_pair = ((b * H + h) * S + s) * half_d + pair;

  if (dt == DType::F16) {
    const __half2* src2 = static_cast<const __half2*>(qkv);
    const float2 qf = __half22float2(src2[q_pair_in]);
    const float2 kf = __half22float2(src2[k_pair_in]);
    const __half2 vh = src2[v_pair_in];
    *static_cast<__half2*>(static_cast<__half2*>(out_v) + out_pair) = vh;

    if (cos_buf) {
      const int cs_base = ((broadcast_b ? 0 : b) * S + s) * Dh + pair * 2;
      const float c0 = ReadF(cos_buf, cs_base + 0, cs_dt);
      const float s0 = ReadF(sin_buf, cs_base + 0, cs_dt);
      const float c1 = ReadF(cos_buf, cs_base + 1, cs_dt);
      const float s1 = ReadF(sin_buf, cs_base + 1, cs_dt);
      static_cast<__half2*>(out_q)[out_pair] =
          __floats2half2_rn(qf.x * c0 - qf.y * s0, qf.y * c1 + qf.x * s1);
      static_cast<__half2*>(out_k)[out_pair] =
          __floats2half2_rn(kf.x * c0 - kf.y * s0, kf.y * c1 + kf.x * s1);
    } else {
      static_cast<__half2*>(out_q)[out_pair] = src2[q_pair_in];
      static_cast<__half2*>(out_k)[out_pair] = src2[k_pair_in];
    }
  } else {
    const float2* src2 = static_cast<const float2*>(qkv);
    const float2 qf = src2[q_pair_in];
    const float2 kf = src2[k_pair_in];
    static_cast<float2*>(out_v)[out_pair] = src2[v_pair_in];
    if (cos_buf) {
      const int cs_base = ((broadcast_b ? 0 : b) * S + s) * Dh + pair * 2;
      const float c0 = ReadF(cos_buf, cs_base + 0, cs_dt);
      const float s0 = ReadF(sin_buf, cs_base + 0, cs_dt);
      const float c1 = ReadF(cos_buf, cs_base + 1, cs_dt);
      const float s1 = ReadF(sin_buf, cs_base + 1, cs_dt);
      static_cast<float2*>(out_q)[out_pair] =
          make_float2(qf.x * c0 - qf.y * s0, qf.y * c1 + qf.x * s1);
      static_cast<float2*>(out_k)[out_pair] =
          make_float2(kf.x * c0 - kf.y * s0, kf.y * c1 + kf.x * s1);
    } else {
      static_cast<float2*>(out_q)[out_pair] = qf;
      static_cast<float2*>(out_k)[out_pair] = kf;
    }
  }
}

__global__ void SplitQkvScalarKernel(const void* __restrict__ qkv, void* __restrict__ out_q,
                                     void* __restrict__ out_k, void* __restrict__ out_v, int B,
                                     int S, int H, int Dh, DType dt) {
  const int H_Dh = H * Dh;
  const int64_t total = static_cast<int64_t>(B) * H * S * Dh;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const int idx_i = static_cast<int>(idx);
  const int d = idx_i % Dh;
  int rem = idx_i / Dh;
  const int s = rem % S;
  rem /= S;
  const int h = rem % H;
  const int b = rem / H;

  const int bs = b * S + s;
  const int base_in = (bs * 3 * H + h) * Dh + d;
  const int out_i = ((b * H + h) * S + s) * Dh + d;

  WriteF(out_q, out_i, ReadF(qkv, base_in, dt), dt);
  WriteF(out_k, out_i, ReadF(qkv, base_in + H_Dh, dt), dt);
  WriteF(out_v, out_i, ReadF(qkv, base_in + 2 * H_Dh, dt), dt);
}

__global__ void MergeHeadsPairKernel(const void* __restrict__ src, void* __restrict__ dst, int B,
                                     int H, int S, int Dh, DType dt) {
  const int half_d = Dh / 2;
  const int64_t total = static_cast<int64_t>(B) * S * H * half_d;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const int idx_i = static_cast<int>(idx);
  const int pair = idx_i % half_d;
  int rem = idx_i / half_d;
  const int h = rem % H;
  rem /= H;
  const int s = rem % S;
  const int b = rem / S;

  const int src_pair = ((b * H + h) * S + s) * half_d + pair;
  if (dt == DType::F16)
    static_cast<__half2*>(dst)[idx_i] = static_cast<const __half2*>(src)[src_pair];
  else
    static_cast<float2*>(dst)[idx_i] = static_cast<const float2*>(src)[src_pair];
}

__global__ void MergeHeadsScalarKernel(const void* __restrict__ src, void* __restrict__ dst, int B,
                                       int H, int S, int Dh, DType dt) {
  const int64_t total = static_cast<int64_t>(B) * S * H * Dh;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const int idx_i = static_cast<int>(idx);
  const int d = idx_i % Dh;
  int rem = idx_i / Dh;
  const int h = rem % H;
  rem /= H;
  const int s = rem % S;
  const int b = rem / S;

  const int src_i = ((b * H + h) * S + s) * Dh + d;
  WriteF(dst, idx_i, ReadF(src, src_i, dt), dt);
}

// --- DualSoftmaxMatch ---

__global__ void DualSoftmaxRowLseKernel(const void* __restrict__ sim, const void* __restrict__ mb,
                                        float* __restrict__ lse_row, int B, int Na, int Nb,
                                        DType sim_dt, DType mb_dt) {
  const int bi = static_cast<int>(blockIdx.x);
  if (bi >= B * Na)
    return;
  const int b = bi / Na;
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  __shared__ float smem[32];

  const int64_t row_base = static_cast<int64_t>(bi) * Nb;
  if (Nb <= 4096) {
    float cached[16];
    int n_reg = 0;
    float mx = -CUDART_INF_F;
#pragma unroll
    for (int iter = 0; iter < 16; ++iter) {
      const int j = tid + iter * bdim;
      if (j < Nb) {
        const float valid = mb ? ReadF(mb, static_cast<int64_t>(b) * Nb + j, mb_dt) : 1.0f;
        const float v = (valid > 0.0f) ? ReadF(sim, row_base + j, sim_dt) : -10000.0f;
        cached[iter] = v;
        n_reg = iter + 1;
        mx = fmaxf(mx, v);
      }
    }
    mx = BlockReduceMax(mx, smem);
    float sum = 0.0f;
#pragma unroll
    for (int iter = 0; iter < 16; ++iter) {
      if (iter < n_reg)
        sum += expf(cached[iter] - mx);
    }
    sum = BlockReduceSum(sum, smem);
    if (tid == 0)
      lse_row[bi] = mx + logf(fmaxf(sum, 1e-38f));
    return;
  }

  float mx = -CUDART_INF_F;
  for (int j = tid; j < Nb; j += bdim) {
    const float valid = mb ? ReadF(mb, static_cast<int64_t>(b) * Nb + j, mb_dt) : 1.0f;
    const float v = (valid > 0.0f) ? ReadF(sim, row_base + j, sim_dt) : -10000.0f;
    mx = fmaxf(mx, v);
  }
  mx = BlockReduceMax(mx, smem);

  float sum = 0.0f;
  for (int j = tid; j < Nb; j += bdim) {
    const float valid = mb ? ReadF(mb, static_cast<int64_t>(b) * Nb + j, mb_dt) : 1.0f;
    const float v = (valid > 0.0f) ? ReadF(sim, row_base + j, sim_dt) : -10000.0f;
    sum += expf(v - mx);
  }
  sum = BlockReduceSum(sum, smem);
  if (tid == 0)
    lse_row[bi] = mx + logf(fmaxf(sum, 1e-38f));
}

// Coalesced column LSE: 32 contiguous columns per block x 8 warps along rows.
__global__ void DualSoftmaxColLseKernel(const void* __restrict__ sim, const void* __restrict__ ma,
                                        float* __restrict__ lse_col, int B, int Na, int Nb,
                                        DType sim_dt, DType ma_dt) {
  const int b = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int tx = tid & 31;
  const int ty = tid >> 5;
  const int j = static_cast<int>(blockIdx.x) * 32 + tx;
  const bool col_valid = (b < B && j < Nb);

  const int64_t batch_base = static_cast<int64_t>(b) * Na * Nb;
  float mx = -CUDART_INF_F;
  if (col_valid) {
    for (int i = ty; i < Na; i += 8) {
      const float valid = ma ? ReadF(ma, static_cast<int64_t>(b) * Na + i, ma_dt) : 1.0f;
      const float v =
          (valid > 0.0f) ? ReadF(sim, batch_base + static_cast<int64_t>(i) * Nb + j, sim_dt)
                         : -10000.0f;
      mx = fmaxf(mx, v);
    }
  }

  __shared__ float s_col[8][33];
  __shared__ float s_mx[32];
  s_col[ty][tx] = mx;
  __syncthreads();
  if (ty == 0) {
    float best = s_col[0][tx];
#pragma unroll
    for (int w = 1; w < 8; ++w)
      best = fmaxf(best, s_col[w][tx]);
    s_mx[tx] = best;
  }
  __syncthreads();
  const float col_mx = s_mx[tx];

  float sum = 0.0f;
  if (col_valid) {
    for (int i = ty; i < Na; i += 8) {
      const float valid = ma ? ReadF(ma, static_cast<int64_t>(b) * Na + i, ma_dt) : 1.0f;
      const float v =
          (valid > 0.0f) ? ReadF(sim, batch_base + static_cast<int64_t>(i) * Nb + j, sim_dt)
                         : -10000.0f;
      sum += expf(v - col_mx);
    }
  }
  s_col[ty][tx] = sum;
  __syncthreads();
  if (ty == 0 && col_valid) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w)
      total += s_col[w][tx];
    lse_col[static_cast<int64_t>(b) * Nb + j] = col_mx + logf(fmaxf(total, 1e-38f));
  }
}

__global__ void DualSoftmaxRowArgmaxKernel(const void* __restrict__ sim,
                                           const void* __restrict__ ma,
                                           const void* __restrict__ mb,
                                           const float* __restrict__ lse_row,
                                           const float* __restrict__ lse_col,
                                           float* __restrict__ row_max,
                                           int32_t* __restrict__ row_argmax, int B, int Na, int Nb,
                                           DType sim_dt, DType ma_dt, DType mb_dt) {
  const int bi = static_cast<int>(blockIdx.x);
  if (bi >= B * Na)
    return;
  const int b = bi / Na;
  const int i = bi % Na;
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);

  const float va_raw = ma ? ReadF(ma, static_cast<int64_t>(b) * Na + i, ma_dt) : 1.0f;
  const float ma_w = (va_raw > 0.0f) ? va_raw : 0.0f;
  const float lse_r = lse_row[bi];
  const int64_t row_base = static_cast<int64_t>(bi) * Nb;

  float best_val = -1.0f;
  int32_t best_idx = 0;
  for (int j = tid; j < Nb; j += bdim) {
    const float vb_raw = mb ? ReadF(mb, static_cast<int64_t>(b) * Nb + j, mb_dt) : 1.0f;
    const float mb_w = (vb_raw > 0.0f) ? vb_raw : 0.0f;
    float score = 0.0f;
    if (ma_w > 0.0f && mb_w > 0.0f) {
      const float s = ReadF(sim, row_base + j, sim_dt);
      score = expf((s - lse_r) + (s - lse_col[static_cast<int64_t>(b) * Nb + j])) * ma_w * mb_w;
    }
    if (score > best_val || (score == best_val && j < best_idx)) {
      best_val = score;
      best_idx = j;
    }
  }

  __shared__ float s_val[256];
  __shared__ int32_t s_idx[256];
  s_val[tid] = best_val;
  s_idx[tid] = best_idx;
  __syncthreads();
  for (int stride = bdim >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) {
      const float ov = s_val[tid + stride];
      const int32_t oi = s_idx[tid + stride];
      if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
        s_val[tid] = ov;
        s_idx[tid] = oi;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    row_max[bi] = s_val[0];
    row_argmax[bi] = s_idx[0];
  }
}

// Coalesced column argmax: 32 contiguous columns per block x 8 warps along rows.
__global__ void DualSoftmaxColArgmaxKernel(const void* __restrict__ sim,
                                           const void* __restrict__ ma,
                                           const void* __restrict__ mb,
                                           const float* __restrict__ lse_row,
                                           const float* __restrict__ lse_col,
                                           int32_t* __restrict__ col_argmax, int B, int Na, int Nb,
                                           DType sim_dt, DType ma_dt, DType mb_dt) {
  const int b = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int tx = tid & 31;
  const int ty = tid >> 5;
  const int j = static_cast<int>(blockIdx.x) * 32 + tx;
  const bool col_valid = (b < B && j < Nb);

  float best_val = -1.0f;
  int32_t best_idx = 0;
  if (col_valid) {
    const int64_t bj = static_cast<int64_t>(b) * Nb + j;
    const float vb_raw = mb ? ReadF(mb, bj, mb_dt) : 1.0f;
    const float mb_w = (vb_raw > 0.0f) ? vb_raw : 0.0f;
    const float lse_c = lse_col[bj];
    const int64_t batch_base = static_cast<int64_t>(b) * Na * Nb;

    for (int i = ty; i < Na; i += 8) {
      const float va_raw = ma ? ReadF(ma, static_cast<int64_t>(b) * Na + i, ma_dt) : 1.0f;
      const float ma_w = (va_raw > 0.0f) ? va_raw : 0.0f;
      float score = 0.0f;
      if (ma_w > 0.0f && mb_w > 0.0f) {
        const float s = ReadF(sim, batch_base + static_cast<int64_t>(i) * Nb + j, sim_dt);
        score = expf((s - lse_row[static_cast<int64_t>(b) * Na + i]) + (s - lse_c)) * ma_w * mb_w;
      }
      if (score > best_val || (score == best_val && i < best_idx)) {
        best_val = score;
        best_idx = i;
      }
    }
  }

  __shared__ float s_val[8][33];
  __shared__ int32_t s_idx[8][33];
  s_val[ty][tx] = best_val;
  s_idx[ty][tx] = best_idx;
  __syncthreads();
  if (ty == 0 && col_valid) {
    float bv = s_val[0][tx];
    int32_t bi = s_idx[0][tx];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      const float ov = s_val[w][tx];
      const int32_t oi = s_idx[w][tx];
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    col_argmax[static_cast<int64_t>(b) * Nb + j] = bi;
  }
}

__global__ void DualSoftmaxMutualKernel(const void* __restrict__ ma, const void* __restrict__ mb,
                                        const float* __restrict__ row_max,
                                        const int32_t* __restrict__ row_argmax,
                                        const int32_t* __restrict__ col_argmax,
                                        int32_t* __restrict__ out_matches,
                                        float* __restrict__ out_conf, int B, int Na, int Nb,
                                        float min_conf, DType ma_dt, DType mb_dt) {
  const int64_t bi = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bi >= static_cast<int64_t>(B) * Na)
    return;
  const int b = static_cast<int>(bi / Na);
  const int i = static_cast<int>(bi % Na);
  const int32_t j = row_argmax[bi];
  const float conf = row_max[bi];
  const bool mutual = (j >= 0 && j < Nb && col_argmax[static_cast<int64_t>(b) * Nb + j] == i);
  const float va = ma ? ReadF(ma, bi, ma_dt) : 1.0f;
  const float vb =
      (mb && j >= 0 && j < Nb) ? ReadF(mb, static_cast<int64_t>(b) * Nb + j, mb_dt) : 1.0f;
  const bool valid = mutual && (conf > min_conf) && (va > 0.0f) && (vb > 0.0f);
  out_matches[bi] = valid ? j : -1;
  out_conf[bi] = mutual ? conf : 0.0f;
}

__global__ void FillEmptyMatchKernel(int32_t* __restrict__ out_matches,
                                     float* __restrict__ out_conf, int64_t n) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  out_matches[idx] = -1;
  out_conf[idx] = 0.0f;
}

// --- TopKRows ---

__global__ void TopKRowsKernel(const float* __restrict__ scores, float* __restrict__ out_vals,
                               int32_t* __restrict__ out_idx, int R, int C, int k,
                               uint32_t* __restrict__ global_used, int words_per_row) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R)
    return;
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);

  extern __shared__ uint32_t s_used_dyn[];
  __shared__ float s_val[256];
  __shared__ int32_t s_idx[256];

  uint32_t* used =
      global_used ? (global_used + static_cast<int64_t>(r) * words_per_row) : s_used_dyn;
  for (int w = tid; w < words_per_row; w += bdim)
    used[w] = 0u;
  __syncthreads();

  const float* row = scores + static_cast<int64_t>(r) * C;
  float* dst_v = out_vals + static_cast<int64_t>(r) * k;
  int32_t* dst_i = out_idx + static_cast<int64_t>(r) * k;

  for (int step = 0; step < k; ++step) {
    float best_v = -CUDART_INF_F;
    int32_t best_c = C;
    for (int c = tid; c < C; c += bdim) {
      if ((used[c >> 5] & (1u << (c & 31))) != 0u)
        continue;
      const float v = row[c];
      if (v > best_v || (v == best_v && c < best_c) || best_c == C) {
        best_v = v;
        best_c = c;
      }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_c;
    __syncthreads();

    for (int stride = bdim >> 1; stride > 0; stride >>= 1) {
      if (tid < stride) {
        const float ov = s_val[tid + stride];
        const int32_t oi = s_idx[tid + stride];
        if (oi < C && (s_idx[tid] >= C || ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid]))) {
          s_val[tid] = ov;
          s_idx[tid] = oi;
        }
      }
      __syncthreads();
    }

    if (tid == 0) {
      const int32_t win = s_idx[0];
      dst_v[step] = s_val[0];
      dst_i[step] = win;
      used[win >> 5] |= (1u << (win & 31));
    }
    __syncthreads();
  }
}

}  // namespace

void CastInto(StreamHandle stream, NnTensor src, NnTensor dst) {
  if (src.shape != dst.shape)
    throw std::runtime_error("CastInto shape mismatch");
  if ((src.dtype != DType::F32 && src.dtype != DType::F16) ||
      (dst.dtype != DType::F32 && dst.dtype != DType::F16))
    throw std::runtime_error("CastInto only supports F32 and F16");
  const int64_t n = static_cast<int64_t>(src.Numel());
  if (n == 0)
    return;
  if (src.dtype == dst.dtype) {
    CopyD2DAsync(dst.data, src.data, src.Bytes(), stream);
    return;
  }
  const cudaStream_t cu_stream = ToCudaStream(stream);
  if ((n & 3) == 0 && src.dtype == DType::F32 && dst.dtype == DType::F16 &&
      ((reinterpret_cast<uintptr_t>(src.data) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(dst.data) & 7) == 0)) {
    const int64_t n4 = n >> 2;
    CastF32ToF16Vec4Kernel<<<static_cast<unsigned>((n4 + 255) / 256), 256, 0, cu_stream>>>(
        static_cast<const float4*>(src.data), static_cast<uint2*>(dst.data), n4);
  } else if ((n & 3) == 0 && src.dtype == DType::F16 && dst.dtype == DType::F32 &&
             ((reinterpret_cast<uintptr_t>(src.data) & 7) == 0) &&
             ((reinterpret_cast<uintptr_t>(dst.data) & 15) == 0)) {
    const int64_t n4 = n >> 2;
    CastF16ToF32Vec4Kernel<<<static_cast<unsigned>((n4 + 255) / 256), 256, 0, cu_stream>>>(
        static_cast<const uint2*>(src.data), static_cast<float4*>(dst.data), n4);
  } else {
    CastKernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, cu_stream>>>(
        src.data, dst.data, n, src.dtype, dst.dtype);
  }
  CudaCheck(cudaGetLastError());
}

NnTensor Cast(ActivationArena& arena, StreamHandle stream, NnTensor x, DType dst_dtype) {
  if (x.dtype == dst_dtype)
    return x;
  NnTensor out = arena.Allocate(x.shape, dst_dtype);
  CastInto(stream, x, out);
  return out;
}

namespace {

void LaunchContiguousBinary(cudaStream_t cu_stream, const NnTensor& a, const NnTensor& b,
                            const NnTensor& out, int op) {
  const int64_t n = static_cast<int64_t>(out.Numel());
  if (n == 0)
    return;
  if ((n & 3) == 0 && a.dtype == b.dtype && b.dtype == out.dtype) {
    if (out.dtype == DType::F32 && ((reinterpret_cast<uintptr_t>(a.data) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(b.data) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(out.data) & 15) == 0)) {
      const int64_t n4 = n >> 2;
      ContiguousBinaryF32Vec4Kernel<<<static_cast<unsigned>((n4 + 255) / 256), 256, 0, cu_stream>>>(
          static_cast<const float4*>(a.data), static_cast<const float4*>(b.data),
          static_cast<float4*>(out.data), n4, op);
      CudaCheck(cudaGetLastError());
      return;
    }
    if (out.dtype == DType::F16 && ((reinterpret_cast<uintptr_t>(a.data) & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(b.data) & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(out.data) & 7) == 0)) {
      const int64_t n4 = n >> 2;
      ContiguousBinaryF16Vec4Kernel<<<static_cast<unsigned>((n4 + 255) / 256), 256, 0, cu_stream>>>(
          static_cast<const uint2*>(a.data), static_cast<const uint2*>(b.data),
          static_cast<uint2*>(out.data), n4, op);
      CudaCheck(cudaGetLastError());
      return;
    }
  }
  ContiguousBinaryScalarKernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, cu_stream>>>(
      a.data, b.data, out.data, n, a.dtype, b.dtype, out.dtype, op);
  CudaCheck(cudaGetLastError());
}

NnTensor RunBinaryOp(ActivationArena& arena, StreamHandle stream, const NnTensor& a,
                     const NnTensor& b, int op) {
  if ((a.dtype != DType::F32 && a.dtype != DType::F16) ||
      (b.dtype != DType::F32 && b.dtype != DType::F16))
    throw std::runtime_error("Binary op expects F32 or F16 operands");
  const DType out_dt = (a.dtype == DType::F32 || b.dtype == DType::F32) ? DType::F32 : DType::F16;
  if (a.shape == b.shape) {
    NnTensor out = arena.Allocate(a.shape, out_dt);
    LaunchContiguousBinary(ToCudaStream(stream), a, b, out, op);
    return out;
  }
  const BroadcastPlan6D plan = MakeBroadcastPlan(a, b);
  NnTensor out = arena.Allocate(plan.out_shape, out_dt);
  if (out.Empty())
    return out;
  const int64_t n = static_cast<int64_t>(out.Numel());
  BroadcastBinaryKernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, ToCudaStream(stream)>>>(
      a.data, b.data, out.data, n, plan, a.dtype, b.dtype, out_dt, op);
  CudaCheck(cudaGetLastError());
  return out;
}

}  // namespace

NnTensor Add(ActivationArena& arena, StreamHandle stream, NnTensor a, NnTensor b) {
  return RunBinaryOp(arena, stream, a, b, 0);
}

void AddInPlace(StreamHandle stream, NnTensor dst, NnTensor src) {
  if ((dst.dtype != DType::F32 && dst.dtype != DType::F16) ||
      (src.dtype != DType::F32 && src.dtype != DType::F16))
    throw std::runtime_error("AddInPlace expects F32 or F16 operands");
  if (dst.shape != src.shape)
    throw std::runtime_error("AddInPlace requires identical tensor shapes");
  LaunchContiguousBinary(ToCudaStream(stream), dst, src, dst, 0);
}

NnTensor Mul(ActivationArena& arena, StreamHandle stream, NnTensor a, NnTensor b) {
  return RunBinaryOp(arena, stream, a, b, 1);
}

NnTensor ScaleBias(ActivationArena& arena, StreamHandle stream, NnTensor x, float scale,
                   float bias) {
  if (x.dtype != DType::F32 && x.dtype != DType::F16)
    throw std::runtime_error("ScaleBias expects F32 or F16 tensor");
  NnTensor out = arena.Allocate(x.shape, x.dtype);
  if (out.Empty())
    return out;
  const int64_t n = static_cast<int64_t>(out.Numel());
  ScaleBiasKernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, ToCudaStream(stream)>>>(
      x.data, out.data, n, scale, bias, x.dtype);
  CudaCheck(cudaGetLastError());
  return out;
}

NnTensor ApplyActivation(ActivationArena& arena, StreamHandle stream, NnTensor x, Activation act) {
  return ApplyActivation(arena, stream, x, act, x.dtype);
}

NnTensor ApplyActivation(ActivationArena& arena, StreamHandle stream, NnTensor x, Activation act,
                         DType out_dtype) {
  if ((x.dtype != DType::F32 && x.dtype != DType::F16) ||
      (out_dtype != DType::F32 && out_dtype != DType::F16))
    throw std::runtime_error("ApplyActivation expects F32 or F16 tensor");
  NnTensor out = arena.Allocate(x.shape, out_dtype);
  if (out.Empty())
    return out;
  const int64_t n = static_cast<int64_t>(out.Numel());
  ActivationKernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, ToCudaStream(stream)>>>(
      x.data, out.data, n, static_cast<int>(act), x.dtype, out_dtype);
  CudaCheck(cudaGetLastError());
  return out;
}

NnTensor LayerNorm(ActivationArena& arena, StreamHandle stream, NnTensor x, const NnTensor* weight,
                   const NnTensor* bias, float eps, const NnTensor* residual, DType out_dtype,
                   Activation act) {
  if (x.Rank() < 1)
    throw std::runtime_error("LayerNorm expects rank >= 1");
  if (x.dtype != DType::F32 && x.dtype != DType::F16)
    throw std::runtime_error("LayerNorm expects F32 or F16 tensor");
  if (out_dtype != DType::F32 && out_dtype != DType::F16)
    throw std::runtime_error("LayerNorm out_dtype must be F32 or F16");
  const int64_t D = x.shape.back();
  if (D <= 0)
    throw std::runtime_error("LayerNorm normalized dimension must be > 0");
  if (weight && weight->Numel() != static_cast<size_t>(D))
    throw std::runtime_error("LayerNorm weight size mismatch");
  if (bias && bias->Numel() != static_cast<size_t>(D))
    throw std::runtime_error("LayerNorm bias size mismatch");
  if (residual && residual->shape != x.shape)
    throw std::runtime_error("LayerNorm residual shape mismatch");

  NnTensor out = arena.Allocate(x.shape, out_dtype);
  if (out.Empty())
    return out;
  const int rows = static_cast<int>(x.Numel() / static_cast<size_t>(D));
  const cudaStream_t cu_stream = ToCudaStream(stream);
  if (D <= 2048) {
    LayerNormFastKernel<<<static_cast<unsigned>(rows), 256u, 0, cu_stream>>>(
        x.data, residual ? residual->data : nullptr, weight ? weight->data : nullptr,
        bias ? bias->data : nullptr, out.data, rows, static_cast<int>(D), eps, x.dtype,
        residual ? residual->dtype : DType::F32, weight ? weight->dtype : DType::F32,
        bias ? bias->dtype : DType::F32, out_dtype, static_cast<int>(act));
  } else {
    LayerNormKernel<<<static_cast<unsigned>(rows), 256, 0, cu_stream>>>(
        x.data, residual ? residual->data : nullptr, weight ? weight->data : nullptr,
        bias ? bias->data : nullptr, out.data, rows, static_cast<int>(D), eps, x.dtype,
        residual ? residual->dtype : DType::F32, weight ? weight->dtype : DType::F32,
        bias ? bias->dtype : DType::F32, out_dtype, static_cast<int>(act));
  }
  CudaCheck(cudaGetLastError());
  return out;
}

NnTensor LayerNorm2d(ActivationArena& arena, StreamHandle stream, NnTensor x, NnTensor weight,
                     NnTensor bias, float eps) {
  if (x.Rank() != 4)
    throw std::runtime_error("LayerNorm2d expects NCHW tensor");
  if (x.dtype != DType::F32 && x.dtype != DType::F16)
    throw std::runtime_error("LayerNorm2d expects F32 or F16 tensor");
  const int64_t N = x.shape[0];
  const int64_t C = x.shape[1];
  const int64_t spatial = x.shape[2] * x.shape[3];
  if (!weight.Empty() && weight.Numel() != static_cast<size_t>(C))
    throw std::runtime_error("LayerNorm2d weight size mismatch");
  if (!bias.Empty() && bias.Numel() != static_cast<size_t>(C))
    throw std::runtime_error("LayerNorm2d bias size mismatch");

  NnTensor out = arena.Allocate(x.shape, x.dtype);
  if (out.Empty())
    return out;
  const int64_t total_pos = N * spatial;
  LayerNorm2dKernel<<<static_cast<unsigned>((total_pos + 3) / 4), 128, 0, ToCudaStream(stream)>>>(
      x.data, weight.Empty() ? nullptr : weight.data, bias.Empty() ? nullptr : bias.data,
      out.data, static_cast<int>(N), static_cast<int>(C), static_cast<int>(spatial), eps,
      x.dtype, weight.dtype, bias.dtype);
  CudaCheck(cudaGetLastError());
  return out;
}

NnTensor GroupNorm(ActivationArena& arena, StreamHandle stream, NnTensor x, const NnTensor* weight,
                   const NnTensor* bias, int num_groups, float eps) {
  if (x.Rank() != 4)
    throw std::runtime_error("GroupNorm expects NCHW tensor");
  if (x.dtype != DType::F32 && x.dtype != DType::F16)
    throw std::runtime_error("GroupNorm expects F32 or F16 tensor");
  const int64_t N = x.shape[0];
  const int64_t C = x.shape[1];
  const int64_t spatial = x.shape[2] * x.shape[3];
  if (num_groups <= 0 || C % num_groups != 0)
    throw std::runtime_error("GroupNorm num_groups must divide C");
  if (weight && weight->Numel() != static_cast<size_t>(C))
    throw std::runtime_error("GroupNorm weight size mismatch");
  if (bias && bias->Numel() != static_cast<size_t>(C))
    throw std::runtime_error("GroupNorm bias size mismatch");

  NnTensor out = arena.Allocate(x.shape, x.dtype);
  if (out.Empty())
    return out;
  const int64_t group_elems = (C / num_groups) * spatial;
  const cudaStream_t cu_stream = ToCudaStream(stream);
  if (group_elems >= 8192 && (N * num_groups) <= 65535) {
    ArenaScope stat_scope(arena);
    NnTensor stats = arena.Allocate({N * num_groups, 2}, DType::F32);
    MemsetDeviceAsync(stats.data, 0, stats.Bytes(), stream);
    const int tiles_per_group =
        static_cast<int>(std::clamp<int64_t>((group_elems + 1023) / 1024, 1, 64));
    const dim3 grid(static_cast<unsigned>(tiles_per_group), static_cast<unsigned>(N * num_groups),
                    1);
    const void* w_ptr = weight ? weight->data : nullptr;
    const void* b_ptr = bias ? bias->data : nullptr;
    const DType w_dt = weight ? weight->dtype : DType::F32;
    const DType b_dt = bias ? bias->dtype : DType::F32;
    GroupNormSumKernel<<<grid, 256, 0, cu_stream>>>(x.data, stats.Ptr<float>(), static_cast<int>(C),
                                                    static_cast<int>(spatial), num_groups, x.dtype);
    CudaCheck(cudaGetLastError());
    GroupNormVarKernel<<<grid, 256, 0, cu_stream>>>(x.data, stats.Ptr<float>(), static_cast<int>(C),
                                                    static_cast<int>(spatial), num_groups, x.dtype);
    CudaCheck(cudaGetLastError());
    GroupNormApplyKernel<<<grid, 256, 0, cu_stream>>>(
        x.data, stats.Ptr<float>(), w_ptr, b_ptr, out.data, static_cast<int>(C),
        static_cast<int>(spatial), num_groups, eps, x.dtype, w_dt, b_dt);
    CudaCheck(cudaGetLastError());
    return out;
  }

  GroupNormKernel<<<static_cast<unsigned>(N * num_groups), 256, 0, cu_stream>>>(
      x.data, weight ? weight->data : nullptr, bias ? bias->data : nullptr, out.data,
      static_cast<int>(N), static_cast<int>(C), static_cast<int>(spatial), num_groups, eps,
      x.dtype, weight ? weight->dtype : DType::F32, bias ? bias->dtype : DType::F32);
  CudaCheck(cudaGetLastError());
  return out;
}

NnTensor Softmax(ActivationArena& arena, StreamHandle stream, NnTensor x) {
  if (x.Rank() < 1)
    throw std::runtime_error("Softmax expects rank >= 1");
  if (x.dtype != DType::F32 && x.dtype != DType::F16)
    throw std::runtime_error("Softmax expects F32 or F16 tensor");
  const int64_t D = x.shape.back();
  if (D <= 0)
    throw std::runtime_error("Softmax last dim must be > 0");
  NnTensor out = arena.Allocate(x.shape, x.dtype);
  if (out.Empty())
    return out;
  const int rows = static_cast<int>(x.Numel() / static_cast<size_t>(D));
  SoftmaxKernel<<<static_cast<unsigned>(rows), 256, 0, ToCudaStream(stream)>>>(
      x.data, out.data, rows, static_cast<int>(D), x.dtype);
  CudaCheck(cudaGetLastError());
  return out;
}

NnTensor Permute(ActivationArena& arena, StreamHandle stream, NnTensor x,
                 const std::vector<int>& order) {
  const int r = x.Rank();
  if (r < 1 || r > 5 || static_cast<int>(order.size()) != r)
    throw std::runtime_error("Permute supports ranks 1..5 with matching order length");
  bool seen[5] = {};
  for (int axis : order) {
    if (axis < 0 || axis >= r || seen[axis])
      throw std::runtime_error("Invalid axis permutation in Permute");
    seen[axis] = true;
  }

  int64_t in_strides[5] = {};
  int64_t s = 1;
  for (int d = r - 1; d >= 0; --d) {
    in_strides[d] = s;
    s *= x.shape[static_cast<size_t>(d)];
  }

  PermutePlan plan;
  plan.rank = r;
  std::vector<int64_t> out_shape(static_cast<size_t>(r));
  for (int d = 0; d < r; ++d) {
    const int src_axis = order[static_cast<size_t>(d)];
    out_shape[static_cast<size_t>(d)] = x.shape[static_cast<size_t>(src_axis)];
    plan.out_dims[d] = out_shape[static_cast<size_t>(d)];
    plan.in_strides_for_out[d] = in_strides[src_axis];
  }

  NnTensor out = arena.Allocate(out_shape, x.dtype);
  if (out.Empty())
    return out;
  const int64_t n = static_cast<int64_t>(out.Numel());
  const cudaStream_t cu_stream = ToCudaStream(stream);
  if (x.dtype != DType::I32 && x.dtype != DType::F32 && x.dtype != DType::F16)
    throw std::runtime_error("Permute unsupported dtype");

  if (r == 4 && order[0] == 0 && order[1] == 2 && order[2] == 1 && order[3] == 3) {
    const int B = static_cast<int>(x.shape[0]);
    const int N_seq = static_cast<int>(x.shape[1]);
    const int H_heads = static_cast<int>(x.shape[2]);
    const int D_head = static_cast<int>(x.shape[3]);
    const unsigned grid_rows = static_cast<unsigned>((static_cast<int64_t>(B) * H_heads * N_seq + 7) / 8);
    if (x.dtype == DType::F16) {
      Permute0213Kernel<uint16_t><<<grid_rows, 256, 0, cu_stream>>>(
          static_cast<const uint16_t*>(x.data), static_cast<uint16_t*>(out.data), B, N_seq,
          H_heads, D_head);
    } else {
      Permute0213Kernel<uint32_t><<<grid_rows, 256, 0, cu_stream>>>(
          static_cast<const uint32_t*>(x.data), static_cast<uint32_t*>(out.data), B, N_seq,
          H_heads, D_head);
    }
    CudaCheck(cudaGetLastError());
    return out;
  }

  int64_t t_batch = 0, t_m = 0, t_n = 0;
  if (r == 3 && order[0] == 0 && order[1] == 2 && order[2] == 1) {
    t_batch = x.shape[0];
    t_m = x.shape[1];
    t_n = x.shape[2];
  } else if (r == 4 && order[0] == 0 && order[1] == 3 && order[2] == 1 && order[3] == 2) {
    t_batch = x.shape[0];
    t_m = x.shape[1] * x.shape[2];
    t_n = x.shape[3];
  } else if (r == 4 && order[0] == 0 && order[1] == 2 && order[2] == 3 && order[3] == 1) {
    t_batch = x.shape[0];
    t_m = x.shape[1];
    t_n = x.shape[2] * x.shape[3];
  }
  if (t_batch > 0 && t_batch <= 65535 && t_m > 0 && t_n > 0) {
    const dim3 tgrid(static_cast<unsigned>((t_n + 31) / 32),
                     static_cast<unsigned>((t_m + 31) / 32), static_cast<unsigned>(t_batch));
    const dim3 tblock(32, 8, 1);
    if (x.dtype == DType::F16) {
      TransposeLast2DTiledKernel<uint16_t><<<tgrid, tblock, 0, cu_stream>>>(
          static_cast<const uint16_t*>(x.data), static_cast<uint16_t*>(out.data),
          static_cast<int>(t_m), static_cast<int>(t_n));
    } else {
      TransposeLast2DTiledKernel<uint32_t><<<tgrid, tblock, 0, cu_stream>>>(
          static_cast<const uint32_t*>(x.data), static_cast<uint32_t*>(out.data),
          static_cast<int>(t_m), static_cast<int>(t_n));
    }
    CudaCheck(cudaGetLastError());
    return out;
  }

  if (x.dtype == DType::I32) {
    PermuteI32Kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, cu_stream>>>(
        x.Ptr<int32_t>(), out.Ptr<int32_t>(), n, plan);
  } else {
    PermuteKernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, cu_stream>>>(
        x.data, out.data, n, plan, x.dtype);
  }
  CudaCheck(cudaGetLastError());
  return out;
}

NnTensor Concat(ActivationArena& arena, StreamHandle stream, const std::vector<NnTensor>& inputs,
                int axis) {
  if (inputs.empty())
    throw std::runtime_error("Concat requires at least one tensor");
  const int r = inputs[0].Rank();
  if (r == 0)
    throw std::runtime_error("Concat cannot operate on rank-0 tensors");
  const int ax = axis < 0 ? r + axis : axis;
  if (ax < 0 || ax >= r)
    throw std::runtime_error("Concat axis out of range");

  const DType dt = inputs[0].dtype;
  std::vector<int64_t> out_shape = inputs[0].shape;
  int64_t total_axis = 0;
  for (const auto& t : inputs) {
    if (t.Rank() != r || t.dtype != dt)
      throw std::runtime_error("Concat rank or dtype mismatch");
    for (int d = 0; d < r; ++d) {
      if (d != ax && t.shape[static_cast<size_t>(d)] != out_shape[static_cast<size_t>(d)])
        throw std::runtime_error("Concat shape mismatch along non-concat dimension");
    }
    total_axis += t.shape[static_cast<size_t>(ax)];
  }
  out_shape[static_cast<size_t>(ax)] = total_axis;

  NnTensor out = arena.Allocate(out_shape, dt);
  if (out.Empty())
    return out;

  int64_t outer = 1;
  for (int d = 0; d < ax; ++d)
    outer *= out_shape[static_cast<size_t>(d)];
  int64_t inner = 1;
  for (int d = ax + 1; d < r; ++d)
    inner *= out_shape[static_cast<size_t>(d)];

  const cudaStream_t cu_stream = ToCudaStream(stream);
  int64_t offset = 0;
  for (const auto& t : inputs) {
    const int64_t src_axis = t.shape[static_cast<size_t>(ax)];
    const int64_t n = outer * src_axis * inner;
    if (n > 0) {
      ConcatSliceKernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, cu_stream>>>(
          t.data, out.data, outer, inner, src_axis, total_axis, offset, dt);
      CudaCheck(cudaGetLastError());
    }
    offset += src_axis;
  }
  return out;
}

NnTensor Resize2d(ActivationArena& arena, StreamHandle stream, NnTensor x, int out_h, int out_w,
                  ResizeMode mode, bool align_corners) {
  if (x.Rank() != 4)
    throw std::runtime_error("Resize2d expects NCHW tensor");
  if (x.dtype != DType::F32 && x.dtype != DType::F16)
    throw std::runtime_error("Resize2d expects F32 or F16 tensor");
  if (out_h <= 0 || out_w <= 0)
    throw std::runtime_error("Resize2d output dimensions must be positive");

  const int64_t N = x.shape[0];
  const int64_t C = x.shape[1];
  const int64_t H = x.shape[2];
  const int64_t W = x.shape[3];
  NnTensor out = arena.Allocate({N, C, out_h, out_w}, x.dtype);
  if (out.Empty())
    return out;
  const int64_t total = static_cast<int64_t>(out.Numel());
  Resize2dKernel<false><<<static_cast<unsigned>((total + 255) / 256), 256, 0, ToCudaStream(stream)>>>(
      x.data, out.data, static_cast<int>(N), static_cast<int>(C), static_cast<int>(H),
      static_cast<int>(W), out_h, out_w, static_cast<int>(mode), align_corners, x.dtype, out.dtype);
  CudaCheck(cudaGetLastError());
  return out;
}

NnTensor ResizeBilinearNhwc(ActivationArena& arena, StreamHandle stream, NnTensor x, int out_h,
                            int out_w, DType out_dtype) {
  if (x.Rank() != 4 || (x.dtype != DType::F32 && x.dtype != DType::F16) ||
      (out_dtype != DType::F32 && out_dtype != DType::F16) || out_h <= 0 || out_w <= 0)
    throw std::runtime_error("Invalid NHWC bilinear resize operands");

  NnTensor out = arena.Allocate({x.shape[0], out_h, out_w, x.shape[3]}, out_dtype);
  if (out.Empty())
    return out;
  const int64_t total = static_cast<int64_t>(out.Numel());
  Resize2dKernel<true><<<static_cast<unsigned>((total + 255) / 256), 256, 0, ToCudaStream(stream)>>>(
      x.data, out.data, static_cast<int>(x.shape[0]), static_cast<int>(x.shape[3]),
      static_cast<int>(x.shape[1]), static_cast<int>(x.shape[2]), out_h, out_w,
      static_cast<int>(ResizeMode::Bilinear), false, x.dtype, out_dtype);
  CudaCheck(cudaGetLastError());
  return out;
}

NnTensor GridSample2d(ActivationArena& arena, StreamHandle stream, NnTensor input, NnTensor grid,
                      bool align_corners) {
  if (input.Rank() != 4 || grid.Rank() != 4 || grid.shape[3] != 2)
    throw std::runtime_error("GridSample2d expects NCHW input and [N, Hout, Wout, 2] grid");
  if ((input.dtype != DType::F32 && input.dtype != DType::F16) ||
      (grid.dtype != DType::F32 && grid.dtype != DType::F16))
    throw std::runtime_error("GridSample2d expects F32 or F16 tensors");
  if (input.shape[0] != grid.shape[0])
    throw std::runtime_error("GridSample2d batch size mismatch");

  const int64_t N = input.shape[0];
  const int64_t C = input.shape[1];
  const int64_t H = input.shape[2];
  const int64_t W = input.shape[3];
  const int64_t Hout = grid.shape[1];
  const int64_t Wout = grid.shape[2];

  NnTensor out = arena.Allocate({N, C, Hout, Wout}, input.dtype);
  if (out.Empty())
    return out;
  const int64_t total = static_cast<int64_t>(out.Numel());
  GridSample2dKernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, ToCudaStream(stream)>>>(
      input.data, grid.data, out.data, static_cast<int>(N), static_cast<int>(C),
      static_cast<int>(H), static_cast<int>(W), static_cast<int>(Hout), static_cast<int>(Wout),
      align_corners, input.dtype, grid.dtype);
  CudaCheck(cudaGetLastError());
  return out;
}

NnTensor ApplyRopePaired(ActivationArena& arena, StreamHandle stream, NnTensor x, NnTensor cos_buf,
                         NnTensor sin_buf) {
  if (x.Rank() != 4 || cos_buf.Rank() != 4 || sin_buf.Rank() != 4)
    throw std::runtime_error("ApplyRopePaired expects rank-4 tensors");
  if (x.dtype != DType::F32 && x.dtype != DType::F16)
    throw std::runtime_error("ApplyRopePaired expects F32 or F16 tensor");
  const int64_t B = x.shape[0];
  const int64_t H = x.shape[1];
  const int64_t S = x.shape[2];
  const int64_t D = x.shape[3];
  if (D % 2 != 0)
    throw std::runtime_error("ApplyRopePaired requires even head dim D");
  if ((cos_buf.shape[0] != 1 && cos_buf.shape[0] != B) || cos_buf.shape[1] != 1 ||
      cos_buf.shape[2] != S || cos_buf.shape[3] != D || sin_buf.shape != cos_buf.shape)
    throw std::runtime_error("ApplyRopePaired cos/sin shape mismatch");

  NnTensor out = arena.Allocate(x.shape, x.dtype);
  if (out.Empty())
    return out;
  const int64_t pairs = B * H * S * (D / 2);
  ApplyRopePairedKernel<<<static_cast<unsigned>((pairs + 255) / 256), 256, 0,
                          ToCudaStream(stream)>>>(
      x.data, cos_buf.data, sin_buf.data, out.data, static_cast<int>(B), static_cast<int>(H),
      static_cast<int>(S), static_cast<int>(D), cos_buf.shape[0] == 1, x.dtype, cos_buf.dtype);
  CudaCheck(cudaGetLastError());
  return out;
}

void CosSinInterleave(ActivationArena& arena, StreamHandle stream, NnTensor proj,
                      NnTensor& out_cos, NnTensor& out_sin) {
  if (proj.Rank() != 3)
    throw std::runtime_error("CosSinInterleave expects rank-3 [B, S, F] tensor");
  if (proj.dtype != DType::F32 && proj.dtype != DType::F16)
    throw std::runtime_error("CosSinInterleave expects F32 or F16 input");
  const int64_t B = proj.shape[0];
  const int64_t S = proj.shape[1];
  const int64_t F = proj.shape[2];
  out_cos = arena.Allocate({B, 1, S, 2 * F}, DType::F32);
  out_sin = arena.Allocate({B, 1, S, 2 * F}, DType::F32);
  const int64_t n = B * S * F;
  if (n == 0)
    return;
  CosSinInterleaveKernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, ToCudaStream(stream)>>>(
      proj.data, out_cos.Ptr<float>(), out_sin.Ptr<float>(), n, proj.dtype);
  CudaCheck(cudaGetLastError());
}

void SplitQkv(ActivationArena& arena, StreamHandle stream, NnTensor qkv, int64_t num_heads,
              int64_t head_dim, const NnTensor* cos_buf, const NnTensor* sin_buf,
              NnTensor& out_q, NnTensor& out_k, NnTensor& out_v) {
  if (qkv.Rank() != 3 || num_heads <= 0 || head_dim <= 0)
    throw std::runtime_error("SplitQkv expects rank-3 [B, S, 3*H*Dh] tensor");
  if (qkv.dtype != DType::F32 && qkv.dtype != DType::F16)
    throw std::runtime_error("SplitQkv expects F32 or F16 tensor");
  const int64_t B = qkv.shape[0];
  const int64_t S = qkv.shape[1];
  if (qkv.shape[2] != 3 * num_heads * head_dim)
    throw std::runtime_error("SplitQkv last dimension mismatch with 3 * H * Dh");

  DType cs_dt = DType::F32;
  bool broadcast_b = false;
  if (cos_buf || sin_buf) {
    if (!cos_buf || !sin_buf)
      throw std::runtime_error("SplitQkv requires both cos_buf and sin_buf");
    if ((head_dim & 1) != 0)
      throw std::runtime_error("SplitQkv RoPE requires even head_dim");
    if (cos_buf->Rank() != 4 || cos_buf->shape != sin_buf->shape ||
        (cos_buf->shape[0] != 1 && cos_buf->shape[0] != B) || cos_buf->shape[1] != 1 ||
        cos_buf->shape[2] != S || cos_buf->shape[3] != head_dim)
      throw std::runtime_error("SplitQkv cos/sin shape mismatch");
    if (cos_buf->dtype != sin_buf->dtype ||
        (cos_buf->dtype != DType::F32 && cos_buf->dtype != DType::F16))
      throw std::runtime_error("SplitQkv cos/sin dtype mismatch");
    cs_dt = cos_buf->dtype;
    broadcast_b = (cos_buf->shape[0] == 1);
  }

  out_q = arena.Allocate({B, num_heads, S, head_dim}, qkv.dtype);
  out_k = arena.Allocate({B, num_heads, S, head_dim}, qkv.dtype);
  out_v = arena.Allocate({B, num_heads, S, head_dim}, qkv.dtype);
  if (out_q.Empty())
    return;

  const cudaStream_t cu_stream = ToCudaStream(stream);
  if ((head_dim & 1) == 0) {
    const int64_t pairs = B * num_heads * S * (head_dim / 2);
    SplitQkvPairKernel<<<static_cast<unsigned>((pairs + 255) / 256), 256, 0, cu_stream>>>(
        qkv.data, cos_buf ? cos_buf->data : nullptr, sin_buf ? sin_buf->data : nullptr,
        out_q.data, out_k.data, out_v.data, static_cast<int>(B), static_cast<int>(S),
        static_cast<int>(num_heads), static_cast<int>(head_dim), broadcast_b, qkv.dtype, cs_dt);
  } else {
    const int64_t total = B * num_heads * S * head_dim;
    SplitQkvScalarKernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, cu_stream>>>(
        qkv.data, out_q.data, out_k.data, out_v.data, static_cast<int>(B), static_cast<int>(S),
        static_cast<int>(num_heads), static_cast<int>(head_dim), qkv.dtype);
  }
  CudaCheck(cudaGetLastError());
}

NnTensor MergeHeads(ActivationArena& arena, StreamHandle stream, NnTensor ctx) {
  if (ctx.Rank() != 4)
    throw std::runtime_error("MergeHeads expects rank-4 [B, H, S, Dh] tensor");
  if (ctx.dtype != DType::F32 && ctx.dtype != DType::F16)
    throw std::runtime_error("MergeHeads expects F32 or F16 tensor");
  const int64_t B = ctx.shape[0];
  const int64_t H = ctx.shape[1];
  const int64_t S = ctx.shape[2];
  const int64_t Dh = ctx.shape[3];
  NnTensor out = arena.Allocate({B, S, H * Dh}, ctx.dtype);
  if (out.Empty())
    return out;
  const cudaStream_t cu_stream = ToCudaStream(stream);
  if ((Dh & 1) == 0) {
    const int64_t pairs = B * S * H * (Dh / 2);
    MergeHeadsPairKernel<<<static_cast<unsigned>((pairs + 255) / 256), 256, 0, cu_stream>>>(
        ctx.data, out.data, static_cast<int>(B), static_cast<int>(H), static_cast<int>(S),
        static_cast<int>(Dh), ctx.dtype);
  } else {
    const int64_t total = B * S * H * Dh;
    MergeHeadsScalarKernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, cu_stream>>>(
        ctx.data, out.data, static_cast<int>(B), static_cast<int>(H), static_cast<int>(S),
        static_cast<int>(Dh), ctx.dtype);
  }
  CudaCheck(cudaGetLastError());
  return out;
}

void DualSoftmaxMatch(ActivationArena& arena, StreamHandle stream, NnTensor similarity,
                      const NnTensor* mask_a, const NnTensor* mask_b, float min_confidence,
                      NnTensor& out_matches_i32, NnTensor& out_confidence_f32) {
  if (similarity.Rank() != 3)
    throw std::runtime_error("DualSoftmaxMatch expects rank-3 [B, Na, Nb] similarity");
  if (similarity.dtype != DType::F32 && similarity.dtype != DType::F16)
    throw std::runtime_error("DualSoftmaxMatch similarity must be F32 or F16");
  const int64_t B = similarity.shape[0];
  const int64_t Na = similarity.shape[1];
  const int64_t Nb = similarity.shape[2];

  if (mask_a && (mask_a->Rank() != 2 || mask_a->shape[0] != B || mask_a->shape[1] != Na))
    throw std::runtime_error("DualSoftmaxMatch mask_a must have shape [B, Na]");
  if (mask_b && (mask_b->Rank() != 2 || mask_b->shape[0] != B || mask_b->shape[1] != Nb))
    throw std::runtime_error("DualSoftmaxMatch mask_b must have shape [B, Nb]");

  out_matches_i32 = arena.Allocate({B, Na}, DType::I32);
  out_confidence_f32 = arena.Allocate({B, Na}, DType::F32);
  if (B == 0 || Na == 0)
    return;

  const cudaStream_t cu_stream = ToCudaStream(stream);
  if (Nb == 0) {
    const int64_t total = B * Na;
    FillEmptyMatchKernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, cu_stream>>>(
        out_matches_i32.Ptr<int32_t>(), out_confidence_f32.Ptr<float>(), total);
    CudaCheck(cudaGetLastError());
    return;
  }

  ArenaScope scope(arena);
  NnTensor lse_row = arena.Allocate({B, Na}, DType::F32);
  NnTensor lse_col = arena.Allocate({B, Nb}, DType::F32);
  NnTensor row_max = arena.Allocate({B, Na}, DType::F32);
  NnTensor row_argmax = arena.Allocate({B, Na}, DType::I32);
  NnTensor col_argmax = arena.Allocate({B, Nb}, DType::I32);

  const void* ma_ptr = mask_a ? mask_a->data : nullptr;
  const void* mb_ptr = mask_b ? mask_b->data : nullptr;
  const DType ma_dt = mask_a ? mask_a->dtype : DType::F32;
  const DType mb_dt = mask_b ? mask_b->dtype : DType::F32;

  DualSoftmaxRowLseKernel<<<static_cast<unsigned>(B * Na), 256, 0, cu_stream>>>(
      similarity.data, mb_ptr, lse_row.Ptr<float>(), static_cast<int>(B), static_cast<int>(Na),
      static_cast<int>(Nb), similarity.dtype, mb_dt);
  CudaCheck(cudaGetLastError());

  const dim3 col_grid(static_cast<unsigned>((Nb + 31) / 32), static_cast<unsigned>(B), 1);
  DualSoftmaxColLseKernel<<<col_grid, 256, 0, cu_stream>>>(
      similarity.data, ma_ptr, lse_col.Ptr<float>(), static_cast<int>(B), static_cast<int>(Na),
      static_cast<int>(Nb), similarity.dtype, ma_dt);
  CudaCheck(cudaGetLastError());

  DualSoftmaxRowArgmaxKernel<<<static_cast<unsigned>(B * Na), 256, 0, cu_stream>>>(
      similarity.data, ma_ptr, mb_ptr, lse_row.Ptr<float>(), lse_col.Ptr<float>(),
      row_max.Ptr<float>(), row_argmax.Ptr<int32_t>(), static_cast<int>(B), static_cast<int>(Na),
      static_cast<int>(Nb), similarity.dtype, ma_dt, mb_dt);
  CudaCheck(cudaGetLastError());

  DualSoftmaxColArgmaxKernel<<<col_grid, 256, 0, cu_stream>>>(
      similarity.data, ma_ptr, mb_ptr, lse_row.Ptr<float>(), lse_col.Ptr<float>(),
      col_argmax.Ptr<int32_t>(), static_cast<int>(B), static_cast<int>(Na), static_cast<int>(Nb),
      similarity.dtype, ma_dt, mb_dt);
  CudaCheck(cudaGetLastError());

  const int64_t total = B * Na;
  DualSoftmaxMutualKernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, cu_stream>>>(
      ma_ptr, mb_ptr, row_max.Ptr<float>(), row_argmax.Ptr<int32_t>(), col_argmax.Ptr<int32_t>(),
      out_matches_i32.Ptr<int32_t>(), out_confidence_f32.Ptr<float>(), static_cast<int>(B),
      static_cast<int>(Na), static_cast<int>(Nb), min_confidence, ma_dt, mb_dt);
  CudaCheck(cudaGetLastError());
}

void TopKRows(ActivationArena& arena, StreamHandle stream, NnTensor scores, int k,
              NnTensor& out_values_f32, NnTensor& out_indices_i32) {
  if (scores.Rank() != 2 || scores.dtype != DType::F32)
    throw std::runtime_error("TopKRows expects 2D F32 tensor");
  const int64_t R = scores.shape[0];
  const int64_t C = scores.shape[1];
  if (k < 0 || k > C)
    throw std::runtime_error("TopKRows k out of [0, C] range");

  out_values_f32 = arena.Allocate({R, k}, DType::F32);
  out_indices_i32 = arena.Allocate({R, k}, DType::I32);
  if (R == 0 || k == 0)
    return;

  const int words_per_row = static_cast<int>((C + 31) / 32);
  const size_t smem_bytes = static_cast<size_t>(words_per_row) * sizeof(uint32_t);
  ArenaScope scope(arena);
  uint32_t* global_used = nullptr;
  size_t dyn_smem = smem_bytes;
  if (smem_bytes > 16384) {
    NnTensor used_buf = arena.Allocate({R, words_per_row}, DType::I32);
    global_used = reinterpret_cast<uint32_t*>(used_buf.data);
    dyn_smem = 0;
  }

  TopKRowsKernel<<<static_cast<unsigned>(R), 256, dyn_smem, ToCudaStream(stream)>>>(
      scores.Ptr<float>(), out_values_f32.Ptr<float>(), out_indices_i32.Ptr<int32_t>(),
      static_cast<int>(R), static_cast<int>(C), k, global_used, words_per_row);
  CudaCheck(cudaGetLastError());
}

namespace {

__global__ void RemapPointsExpKernel(const float* __restrict__ in, float* __restrict__ out,
                                     int64_t num_pts) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_pts)
    return;
  const int64_t base = idx * 3;
  const float x = in[base + 0];
  const float y = in[base + 1];
  const float z = expf(in[base + 2]);
  out[base + 0] = x * z;
  out[base + 1] = y * z;
  out[base + 2] = z;
}

__global__ void L2NormalizeLastDimKernel(const float* __restrict__ in, float* __restrict__ out,
                                         int64_t rows, int D, float eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows)
    return;
  const int64_t base = row * D;
  float sum_sq = 0.0f;
  for (int d = 0; d < D; ++d) {
    const float v = in[base + d];
    sum_sq += v * v;
  }
  const float inv = 1.0f / fmaxf(sqrtf(sum_sq), eps);
  for (int d = 0; d < D; ++d)
    out[base + d] = in[base + d] * inv;
}

}  // namespace

NnTensor RemapPointsExp(ActivationArena& arena, StreamHandle stream, NnTensor points_nhwc) {
  if (points_nhwc.dtype != DType::F32 || points_nhwc.Rank() < 1 || points_nhwc.shape.back() != 3)
    throw std::runtime_error("RemapPointsExp expects [..., 3] F32 tensor");
  NnTensor out = arena.Allocate(points_nhwc.shape, DType::F32);
  if (out.Empty())
    return out;
  const int64_t num_pts = static_cast<int64_t>(points_nhwc.Numel() / 3);
  RemapPointsExpKernel<<<static_cast<unsigned>((num_pts + 255) / 256), 256, 0,
                         ToCudaStream(stream)>>>(points_nhwc.Ptr<float>(), out.Ptr<float>(),
                                                 num_pts);
  CudaCheck(cudaGetLastError());
  return out;
}

NnTensor L2NormalizeLastDim(ActivationArena& arena, StreamHandle stream, NnTensor x, float eps) {
  if (x.dtype != DType::F32 || x.Rank() < 1 || x.shape.back() < 1)
    throw std::runtime_error("L2NormalizeLastDim expects [..., D] F32 tensor with D >= 1");
  NnTensor out = arena.Allocate(x.shape, DType::F32);
  if (out.Empty())
    return out;
  const int D = static_cast<int>(x.shape.back());
  const int64_t rows = static_cast<int64_t>(x.Numel() / D);
  L2NormalizeLastDimKernel<<<static_cast<unsigned>((rows + 255) / 256), 256, 0,
                             ToCudaStream(stream)>>>(x.Ptr<float>(), out.Ptr<float>(), rows, D,
                                                     eps);
  CudaCheck(cudaGetLastError());
  return out;
}

namespace {

__global__ void ClampKernel(const float* __restrict__ in, float* __restrict__ out, int64_t n,
                            float lo, float hi) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  out[idx] = fminf(fmaxf(in[idx], lo), hi);
}

__global__ void GatherRowsKernel(const float* __restrict__ src, const int32_t* __restrict__ idx_ptr,
                                 float* __restrict__ out, int B, int N, int K, int D) {
  const int64_t total = static_cast<int64_t>(B) * K * D;
  const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= total)
    return;
  const int d = static_cast<int>(g % D);
  const int64_t bk = g / D;
  const int b = static_cast<int>(bk / K);
  const int32_t row = idx_ptr[bk];
  out[g] = (row >= 0 && row < N)
               ? src[(static_cast<int64_t>(b) * N + row) * D + d]
               : 0.0f;
}

__global__ void GenSineEmbedBox4Kernel(const float* __restrict__ boxes, float* __restrict__ out,
                                       int64_t num_boxes) {
  constexpr float kScale = 6.28318530717958647692f;
  const int64_t total = num_boxes * 512;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const int64_t bq = idx / 512;
  const int c = static_cast<int>(idx % 512);
  const int block = c >> 7;   // 0=y, 1=x, 2=w, 3=h
  const int feat = c & 127;   // 0..127
  const int coord_idx = (block == 0) ? 1 : (block == 1) ? 0 : block;
  const float coord = boxes[bq * 4 + coord_idx] * kScale;
  const float exp_arg = (2.0f * static_cast<float>(feat >> 1)) / 128.0f;
  const float dim_t = powf(10000.0f, exp_arg);
  const float angle = coord / dim_t;
  out[idx] = ((feat & 1) == 0) ? sinf(angle) : cosf(angle);
}

__device__ __forceinline__ float LogNormDeltaDevice(float d) {
  const float s = d * 8.0f;
  return (s == 0.0f) ? 0.0f : copysignf(log2f(fabsf(s) + 1.0f) / 3.0f, s);
}

__global__ void BuildBoxRpbDeltasKernel(const float* __restrict__ boxes, float* __restrict__ out_dx,
                                        float* __restrict__ out_dy, int64_t num_boxes, int H,
                                        int W) {
  const int64_t total_x = num_boxes * W;
  const int64_t total_y = num_boxes * H;
  const int64_t total = (total_x > total_y) ? total_x : total_y;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  if (idx < total_x) {
    const int64_t bq = idx / W;
    const int xw = static_cast<int>(idx % W);
    const float cx = boxes[bq * 4 + 0];
    const float w = boxes[bq * 4 + 2];
    const float coord_w = static_cast<float>(xw) / static_cast<float>(W);
    out_dx[idx * 2 + 0] = LogNormDeltaDevice(coord_w - (cx - 0.5f * w));
    out_dx[idx * 2 + 1] = LogNormDeltaDevice(coord_w - (cx + 0.5f * w));
  }
  if (idx < total_y) {
    const int64_t bq = idx / H;
    const int yh = static_cast<int>(idx % H);
    const float cy = boxes[bq * 4 + 1];
    const float h = boxes[bq * 4 + 3];
    const float coord_h = static_cast<float>(yh) / static_cast<float>(H);
    out_dy[idx * 2 + 0] = LogNormDeltaDevice(coord_h - (cy - 0.5f * h));
    out_dy[idx * 2 + 1] = LogNormDeltaDevice(coord_h - (cy + 0.5f * h));
  }
}

__global__ void AssembleBoxRpbMaskKernel(const float* __restrict__ rpb_x,
                                         const float* __restrict__ rpb_y, float* __restrict__ out,
                                         int B, int Q, int Q_out, int H, int W, int Hh,
                                         int prepend) {
  const int64_t HW = static_cast<int64_t>(H) * W;
  const int64_t total = static_cast<int64_t>(B) * Hh * Q_out * HW;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const int hw = static_cast<int>(idx % HW);
  const int64_t tmp0 = idx / HW;
  const int q_out = static_cast<int>(tmp0 % Q_out);
  const int64_t tmp1 = tmp0 / Q_out;
  const int h = static_cast<int>(tmp1 % Hh);
  const int b = static_cast<int>(tmp1 / Hh);

  if (prepend && q_out == 0) {
    out[idx] = 0.0f;
    return;
  }
  const int q = q_out - prepend;
  const int yh = hw / W;
  const int xw = hw % W;
  const int64_t x_off = ((static_cast<int64_t>(b) * Q + q) * W + xw) * Hh + h;
  const int64_t y_off = ((static_cast<int64_t>(b) * Q + q) * H + yh) * Hh + h;
  out[idx] = rpb_y[y_off] + rpb_x[x_off];
}

__global__ void RefineBoxesInverseSigmoidKernel(const float* __restrict__ ref_boxes,
                                                const float* __restrict__ delta,
                                                float* __restrict__ out, int64_t n, float eps) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  const float x = fminf(fmaxf(ref_boxes[idx], 0.0f), 1.0f);
  const float x1 = fmaxf(x, eps);
  const float x2 = fmaxf(1.0f - x, eps);
  const float inv = logf(x1 / x2);
  out[idx] = 1.0f / (1.0f + expf(-(inv + delta[idx])));
}

}  // namespace

NnTensor Clamp(ActivationArena& arena, StreamHandle stream, NnTensor x, float lo, float hi) {
  if (x.dtype != DType::F32)
    throw std::runtime_error("Clamp expects F32 tensor");
  if (lo > hi)
    throw std::runtime_error("Clamp expects lo <= hi");
  NnTensor out = arena.Allocate(x.shape, DType::F32);
  if (out.Empty())
    return out;
  const int64_t n = static_cast<int64_t>(x.Numel());
  ClampKernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, ToCudaStream(stream)>>>(
      x.Ptr<float>(), out.Ptr<float>(), n, lo, hi);
  CudaCheck(cudaGetLastError());
  return out;
}

NnTensor GatherRows(ActivationArena& arena, StreamHandle stream, NnTensor src,
                    NnTensor indices_i32) {
  if (src.Rank() != 3 || src.dtype != DType::F32)
    throw std::runtime_error("GatherRows expects rank-3 F32 src [B, N, D]");
  if (indices_i32.Rank() != 2 || indices_i32.dtype != DType::I32)
    throw std::runtime_error("GatherRows expects rank-2 I32 indices [B, K]");
  const int64_t B = src.shape[0];
  const int64_t N = src.shape[1];
  const int64_t D = src.shape[2];
  const int64_t K = indices_i32.shape[1];
  if (indices_i32.shape[0] != B)
    throw std::runtime_error("GatherRows batch size mismatch");
  NnTensor out = arena.Allocate({B, K, D}, DType::F32);
  if (out.Empty())
    return out;
  const int64_t total = B * K * D;
  GatherRowsKernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, ToCudaStream(stream)>>>(
      src.Ptr<float>(), indices_i32.Ptr<int32_t>(), out.Ptr<float>(), static_cast<int>(B),
      static_cast<int>(N), static_cast<int>(K), static_cast<int>(D));
  CudaCheck(cudaGetLastError());
  return out;
}

NnTensor GenSineEmbedBox4(ActivationArena& arena, StreamHandle stream, NnTensor boxes) {
  if (boxes.Rank() != 3 || boxes.shape[2] != 4 || boxes.dtype != DType::F32)
    throw std::runtime_error("GenSineEmbedBox4 expects [B, Q, 4] F32 tensor");
  const int64_t B = boxes.shape[0];
  const int64_t Q = boxes.shape[1];
  NnTensor out = arena.Allocate({B, Q, 512}, DType::F32);
  if (out.Empty())
    return out;
  const int64_t num_boxes = B * Q;
  const int64_t total = num_boxes * 512;
  GenSineEmbedBox4Kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0,
                           ToCudaStream(stream)>>>(boxes.Ptr<float>(), out.Ptr<float>(),
                                                   num_boxes);
  CudaCheck(cudaGetLastError());
  return out;
}

void BuildBoxRpbDeltas(ActivationArena& arena, StreamHandle stream, NnTensor boxes, int H, int W,
                       NnTensor& out_dx, NnTensor& out_dy) {
  if (boxes.Rank() != 3 || boxes.shape[2] != 4 || boxes.dtype != DType::F32)
    throw std::runtime_error("BuildBoxRpbDeltas expects [B, Q, 4] F32 tensor");
  if (H <= 0 || W <= 0)
    throw std::runtime_error("BuildBoxRpbDeltas H and W must be positive");
  const int64_t B = boxes.shape[0];
  const int64_t Q = boxes.shape[1];
  out_dx = arena.Allocate({B, Q, W, 2}, DType::F32);
  out_dy = arena.Allocate({B, Q, H, 2}, DType::F32);
  const int64_t num_boxes = B * Q;
  if (num_boxes == 0)
    return;
  const int64_t total = num_boxes * std::max(H, W);
  BuildBoxRpbDeltasKernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0,
                            ToCudaStream(stream)>>>(
      boxes.Ptr<float>(), out_dx.Ptr<float>(), out_dy.Ptr<float>(), num_boxes, H, W);
  CudaCheck(cudaGetLastError());
}

NnTensor AssembleBoxRpbMask(ActivationArena& arena, StreamHandle stream, NnTensor rpb_x,
                            NnTensor rpb_y, bool prepend_zero_row) {
  if (rpb_x.Rank() != 4 || rpb_y.Rank() != 4 || rpb_x.dtype != DType::F32 ||
      rpb_y.dtype != DType::F32)
    throw std::runtime_error("AssembleBoxRpbMask expects rank-4 F32 tensors");
  const int64_t B = rpb_x.shape[0];
  const int64_t Q = rpb_x.shape[1];
  const int64_t W = rpb_x.shape[2];
  const int64_t Hh = rpb_x.shape[3];
  const int64_t H = rpb_y.shape[2];
  if (rpb_y.shape[0] != B || rpb_y.shape[1] != Q || rpb_y.shape[3] != Hh)
    throw std::runtime_error("AssembleBoxRpbMask shape mismatch between rpb_x and rpb_y");
  const int64_t prepend = prepend_zero_row ? 1 : 0;
  const int64_t Q_out = Q + prepend;
  NnTensor out = arena.Allocate({B, Hh, Q_out, H * W}, DType::F32);
  if (out.Empty())
    return out;
  const int64_t total = B * Hh * Q_out * H * W;
  AssembleBoxRpbMaskKernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0,
                             ToCudaStream(stream)>>>(
      rpb_x.Ptr<float>(), rpb_y.Ptr<float>(), out.Ptr<float>(), static_cast<int>(B),
      static_cast<int>(Q), static_cast<int>(Q_out), static_cast<int>(H), static_cast<int>(W),
      static_cast<int>(Hh), static_cast<int>(prepend));
  CudaCheck(cudaGetLastError());
  return out;
}

NnTensor RefineBoxesInverseSigmoid(ActivationArena& arena, StreamHandle stream, NnTensor ref_boxes,
                                   NnTensor delta, float eps) {
  if (ref_boxes.dtype != DType::F32 || delta.dtype != DType::F32 || ref_boxes.shape != delta.shape)
    throw std::runtime_error("RefineBoxesInverseSigmoid expects matching F32 shapes");
  NnTensor out = arena.Allocate(ref_boxes.shape, DType::F32);
  if (out.Empty())
    return out;
  const int64_t n = static_cast<int64_t>(ref_boxes.Numel());
  RefineBoxesInverseSigmoidKernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0,
                                    ToCudaStream(stream)>>>(ref_boxes.Ptr<float>(),
                                                            delta.Ptr<float>(), out.Ptr<float>(),
                                                            n, eps);
  CudaCheck(cudaGetLastError());
  return out;
}

}  // namespace geosun::nn
