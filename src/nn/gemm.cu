#include "nn/ops.h"
#include "gpu/device_cuda.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace geosun::nn {
namespace {

__device__ __forceinline__ float ApplyActDevice(float x, int act) {
  switch (act) {
    case 1:  // Relu
      return x > 0.0f ? x : 0.0f;
    case 2:  // GeluErf
      return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
    case 3:  // GeluTanh
      return 0.5f * x *
             (1.0f + tanhf(0.7978845608028653559f * (x + 0.044715f * x * x * x)));
    case 4:  // Silu
      return x / (1.0f + expf(-x));
    case 5:  // Sigmoid
      return 1.0f / (1.0f + expf(-x));
    case 6:  // Exp
      return expf(x);
    default:
      return x;
  }
}

__device__ __forceinline__ float ReadScalarAsFloat(const void* ptr, int64_t idx, DType dt) {
  if (dt == DType::F16)
    return __half2float(static_cast<const __half*>(ptr)[idx]);
  return static_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ __half ReadElemAsHalf(const void* ptr, int64_t idx, DType dt) {
  if (dt == DType::F16)
    return static_cast<const __half*>(ptr)[idx];
  return __float2half_rn(static_cast<const float*>(ptr)[idx]);
}

__device__ __forceinline__ void WriteScalarFromFloat(void* ptr, int64_t idx, float val, DType dt) {
  if (dt == DType::F16)
    static_cast<__half*>(ptr)[idx] = __float2half_rn(val);
  else
    static_cast<float*>(ptr)[idx] = val;
}

__device__ __forceinline__ void MmaM16N8K16(float& d0, float& d1, float& d2, float& d3,
                                            uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1, float c0, float c1, float c2,
                                            float c3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2),
        "f"(c3));
#else
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
  d0 = c0;
  d1 = c1;
  d2 = c2;
  d3 = c3;
#endif
}

__device__ __forceinline__ void CpAsync16OrZero(void* smem_ptr, const void* gmem_ptr, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (valid) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_ptr));
  } else {
    *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0, 0, 0, 0);
  }
#else
  (void)smem_ptr;
  (void)gmem_ptr;
  (void)valid;
#endif
}

__device__ __forceinline__ void CpAsyncCommit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ void CpAsyncWaitAll() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

__device__ __forceinline__ void LdMatrixX4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                           const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
#else
  (void)smem_ptr;
  r0 = r1 = r2 = r3 = 0;
#endif
}

__device__ __forceinline__ void LdMatrixX4Trans(uint32_t& r0, uint32_t& r1, uint32_t& r2,
                                                uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
#else
  (void)smem_ptr;
  r0 = r1 = r2 = r3 = 0;
#endif
}

// High-throughput sm_80+ FP16 Tensor Core GEMM:
// cp.async double-buffered global->shared + XOR-swizzled shared memory + ldmatrix + mma.sync.
// Preconditions: A and B are F16 and 16-byte aligned; !trans_a; K % 8 == 0;
// (trans_b ? K % 8 == 0 : N % 8 == 0); stride_a % 8 == 0; stride_b % 8 == 0.
template <bool kTransB, int kBM, int kBN>
__global__ void GemmTcF16FastKernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                    void* __restrict__ C, const void* __restrict__ bias,
                                    const void* __restrict__ residual, int M, int N, int K,
                                    int64_t stride_a, int64_t stride_b, int64_t stride_c,
                                    int64_t stride_res, int64_t ldc, DType c_dt, DType bias_dt,
                                    DType res_dt, bool row_bias, float alpha, int act) {
  constexpr int kBK = 32;
  constexpr int kWarpsM = 2;
  constexpr int kWarpsN = (kBN == 128) ? 4 : 2;
  constexpr int kThreads = kWarpsM * kWarpsN * 32;  // 256 for 128x128, 128 for 64x64
  constexpr int kWarpTileM = kBM / kWarpsM;         // 64 for BM=128, 32 for BM=64
  constexpr int kWarpTileN = kBN / kWarpsN;         // 32 for BN=128 or BN=64
  constexpr int kWm = kWarpTileM / 16;              // 4 or 2
  constexpr int kWn = kWarpTileN / 8;               // 4
  constexpr int kBHeight = kTransB ? kBN : kBK;

  __shared__ __half sA[2][kBM][kBK];
  __shared__ __half sB[2][kBHeight][kTransB ? kBK : kBN];

  const int batch = static_cast<int>(blockIdx.z);
  const int block_m = static_cast<int>(blockIdx.y) * kBM;
  const int block_n = static_cast<int>(blockIdx.x) * kBN;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = (warp_id / kWarpsN) * kWarpTileM;
  const int warp_n = (warp_id % kWarpsN) * kWarpTileN;

  const __half* A_b = A + static_cast<int64_t>(batch) * stride_a;
  const __half* B_b = B + static_cast<int64_t>(batch) * stride_b;
  const int64_t c_base = static_cast<int64_t>(batch) * stride_c;
  const int64_t r_base = static_cast<int64_t>(batch) * stride_res;

  float acc[kWm][kWn][4];
#pragma unroll
  for (int wm = 0; wm < kWm; ++wm)
#pragma unroll
    for (int wn = 0; wn < kWn; ++wn)
#pragma unroll
      for (int e = 0; e < 4; ++e)
        acc[wm][wn][e] = 0.0f;

  constexpr int kAChunksTotal = (kBM * kBK) / 8;  // 512 (128x32) or 256 (64x32)
  constexpr int kAIters = kAChunksTotal / kThreads;
  constexpr int kBChunksTotal = (kBHeight * (kTransB ? kBK : kBN)) / 8;
  constexpr int kBIters = kBChunksTotal / kThreads;

  auto issue_tile = [&](int buf, int k0) {
#pragma unroll
    for (int i = 0; i < kAIters; ++i) {
      const int idx = tid + i * kThreads;
      const int row = idx >> 2;
      const int c8 = idx & 3;
      const int sc8 = c8 ^ ((row >> 1) & 3);
      const int gm = block_m + row;
      const int gk = k0 + c8 * 8;
      CpAsync16OrZero(&sA[buf][row][sc8 * 8],
                      A_b + static_cast<int64_t>(gm) * K + gk, gm < M && gk < K);
    }
    if constexpr (kTransB) {
#pragma unroll
      for (int i = 0; i < kBIters; ++i) {
        const int idx = tid + i * kThreads;
        const int n_row = idx >> 2;
        const int c8 = idx & 3;
        const int sc8 = c8 ^ ((n_row >> 1) & 3);
        const int gn = block_n + n_row;
        const int gk = k0 + c8 * 8;
        CpAsync16OrZero(&sB[buf][n_row][sc8 * 8],
                        B_b + static_cast<int64_t>(gn) * K + gk, gn < N && gk < K);
      }
    } else {
      constexpr int kBChunks = kBN / 8;
#pragma unroll
      for (int i = 0; i < kBIters; ++i) {
        const int idx = tid + i * kThreads;
        const int k_row = idx / kBChunks;
        const int c8 = idx % kBChunks;
        const int sc8 = c8 ^ (k_row & 7);
        const int gk = k0 + k_row;
        const int gn = block_n + c8 * 8;
        CpAsync16OrZero(&sB[buf][k_row][sc8 * 8],
                        B_b + static_cast<int64_t>(gk) * N + gn, gk < K && gn < N);
      }
    }
    CpAsyncCommit();
  };

  const int total_k_tiles = (K + kBK - 1) / kBK;
  if (total_k_tiles > 0) {
    issue_tile(0, 0);
    CpAsyncWaitAll();
    __syncthreads();
  }

  for (int kt = 0; kt < total_k_tiles; ++kt) {
    const int cur = kt & 1;
    const int nxt = cur ^ 1;
    if (kt + 1 < total_k_tiles)
      issue_tile(nxt, (kt + 1) * kBK);

#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const int c8_k0 = kh * 2;
      uint32_t a_frag[kWm][4];
#pragma unroll
      for (int wm = 0; wm < kWm; ++wm) {
        const int r = warp_m + wm * 16 + (lane & 15);
        const int c8 = c8_k0 + (lane >> 4);
        const int sc8 = c8 ^ ((r >> 1) & 3);
        LdMatrixX4(a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                   &sA[cur][r][sc8 * 8]);
      }

      uint32_t b_frag[kWn][2];
#pragma unroll
      for (int wn = 0; wn < kWn; wn += 2) {
        if constexpr (kTransB) {
          const int n_row = warp_n + wn * 8 + ((lane >> 4) * 8) + (lane & 7);
          const int c8 = c8_k0 + ((lane >> 3) & 1);
          const int sc8 = c8 ^ ((n_row >> 1) & 3);
          LdMatrixX4(b_frag[wn][0], b_frag[wn][1], b_frag[wn + 1][0], b_frag[wn + 1][1],
                     &sB[cur][n_row][sc8 * 8]);
        } else {
          const int k_row = kh * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
          const int c8 = ((warp_n + wn * 8) >> 3) + (lane >> 4);
          const int sc8 = c8 ^ (k_row & 7);
          LdMatrixX4Trans(b_frag[wn][0], b_frag[wn][1], b_frag[wn + 1][0], b_frag[wn + 1][1],
                          &sB[cur][k_row][sc8 * 8]);
        }
      }

#pragma unroll
      for (int wm = 0; wm < kWm; ++wm) {
#pragma unroll
        for (int wn = 0; wn < kWn; ++wn) {
          MmaM16N8K16(acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                      a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                      b_frag[wn][0], b_frag[wn][1],
                      acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3]);
        }
      }
    }

    if (kt + 1 < total_k_tiles) {
      CpAsyncWaitAll();
      __syncthreads();
    }
  }

  const int group_id = lane >> 2;
  const int col_pair = (lane & 3) * 2;
  const bool vec2_f16 = (c_dt == DType::F16) && ((ldc & 1) == 0) && ((c_base & 1) == 0) &&
                        ((reinterpret_cast<uintptr_t>(C) & 3) == 0) &&
                        (!residual || (res_dt == DType::F16 && ((r_base & 1) == 0) &&
                                       ((reinterpret_cast<uintptr_t>(residual) & 3) == 0)));
  const bool vec2_f32 = (c_dt == DType::F32) && ((ldc & 1) == 0) && ((c_base & 1) == 0) &&
                        ((reinterpret_cast<uintptr_t>(C) & 7) == 0) &&
                        (!residual || (res_dt == DType::F32 && ((r_base & 1) == 0) &&
                                       ((reinterpret_cast<uintptr_t>(residual) & 7) == 0)));

#pragma unroll
  for (int wm = 0; wm < kWm; ++wm) {
    const int row0 = block_m + warp_m + wm * 16 + group_id;
    const int row1 = row0 + 8;
    const int rows[2] = {row0, row1};
    float rbias[2] = {0.0f, 0.0f};
    if (bias && row_bias) {
      if (row0 < M)
        rbias[0] = ReadScalarAsFloat(bias, row0, bias_dt);
      if (row1 < M)
        rbias[1] = ReadScalarAsFloat(bias, row1, bias_dt);
    }
#pragma unroll
    for (int wn = 0; wn < kWn; ++wn) {
      const int col0 = block_n + warp_n + wn * 8 + col_pair;
      if (col0 >= N)
        continue;
      float cbias0 = 0.0f;
      float cbias1 = 0.0f;
      if (bias && !row_bias) {
        cbias0 = ReadScalarAsFloat(bias, col0, bias_dt);
        if (col0 + 1 < N)
          cbias1 = ReadScalarAsFloat(bias, col0 + 1, bias_dt);
      }
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int gm = rows[r];
        if (gm >= M)
          continue;
        float v0 = alpha * acc[wm][wn][2 * r + 0];
        float v1 = alpha * acc[wm][wn][2 * r + 1];
        if (bias) {
          v0 += row_bias ? rbias[r] : cbias0;
          v1 += row_bias ? rbias[r] : cbias1;
        }
        if (act != 0) {
          v0 = ApplyActDevice(v0, act);
          v1 = ApplyActDevice(v1, act);
        }
        const int64_t row_off = static_cast<int64_t>(gm) * ldc + col0;
        const int64_t out_idx = c_base + row_off;
        if (col0 + 1 < N) {
          if (residual) {
            if (vec2_f16) {
              const __half2 rh =
                  *reinterpret_cast<const __half2*>(static_cast<const __half*>(residual) + r_base + row_off);
              const float2 rf = __half22float2(rh);
              v0 += rf.x;
              v1 += rf.y;
            } else if (vec2_f32) {
              const float2 rf =
                  *reinterpret_cast<const float2*>(static_cast<const float*>(residual) + r_base + row_off);
              v0 += rf.x;
              v1 += rf.y;
            } else {
              v0 += ReadScalarAsFloat(residual, r_base + row_off, res_dt);
              v1 += ReadScalarAsFloat(residual, r_base + row_off + 1, res_dt);
            }
          }
          if (vec2_f16) {
            *reinterpret_cast<__half2*>(static_cast<__half*>(C) + out_idx) =
                __floats2half2_rn(v0, v1);
          } else if (vec2_f32) {
            *reinterpret_cast<float2*>(static_cast<float*>(C) + out_idx) = make_float2(v0, v1);
          } else {
            WriteScalarFromFloat(C, out_idx, v0, c_dt);
            WriteScalarFromFloat(C, out_idx + 1, v1, c_dt);
          }
        } else {
          if (residual)
            v0 += ReadScalarAsFloat(residual, r_base + row_off, res_dt);
          WriteScalarFromFloat(C, out_idx, v0, c_dt);
        }
      }
    }
  }
}

// Fallback Tensor Core GEMM (supports mixed F32/F16, trans_a, unaligned/arbitrary K/N, ldc, row_bias).
__global__ void GemmTensorCoreKernel(const void* __restrict__ A, const void* __restrict__ B,
                                     void* __restrict__ C, const void* __restrict__ bias,
                                     const void* __restrict__ residual, int M, int N, int K,
                                     int64_t stride_a, int64_t stride_b, int64_t stride_c,
                                     int64_t stride_res, int64_t ldc, DType a_dt, DType b_dt,
                                     DType c_dt, DType bias_dt, DType res_dt, bool trans_a,
                                     bool trans_b, bool row_bias, float alpha, int act) {
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int BK = 16;
  constexpr int PAD = 8;

  const int batch = static_cast<int>(blockIdx.z);
  const int block_m = static_cast<int>(blockIdx.y) * BM;
  const int block_n = static_cast<int>(blockIdx.x) * BN;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = (warp_id >> 1) * 32;
  const int warp_n = (warp_id & 1) * 32;

  const int64_t a_base = static_cast<int64_t>(batch) * stride_a;
  const int64_t b_base = static_cast<int64_t>(batch) * stride_b;
  const int64_t c_base = static_cast<int64_t>(batch) * stride_c;
  const int64_t r_base = static_cast<int64_t>(batch) * stride_res;

  __shared__ __half sA[BM][BK + PAD];
  __shared__ __half sB[BN][BK + PAD];

  float acc[2][4][4];
#pragma unroll
  for (int wm = 0; wm < 2; ++wm)
#pragma unroll
    for (int wn = 0; wn < 4; ++wn)
#pragma unroll
      for (int e = 0; e < 4; ++e)
        acc[wm][wn][e] = 0.0f;

  const __half zero_h = __float2half_rn(0.0f);

  for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int flat = tid + i * 128;
      const int row = flat >> 4;
      const int col = flat & 15;

      const int gm = block_m + row;
      const int gk = k0 + col;
      __half va = zero_h;
      if (gm < M && gk < K) {
        const int64_t idx =
            a_base + (trans_a ? (static_cast<int64_t>(gk) * M + gm)
                              : (static_cast<int64_t>(gm) * K + gk));
        va = ReadElemAsHalf(A, idx, a_dt);
      }
      sA[row][col] = va;

      const int gn = block_n + row;
      __half vb = zero_h;
      if (gn < N && gk < K) {
        const int64_t idx =
            b_base + (trans_b ? (static_cast<int64_t>(gn) * K + gk)
                              : (static_cast<int64_t>(gk) * N + gn));
        vb = ReadElemAsHalf(B, idx, b_dt);
      }
      sB[row][col] = vb;
    }
    __syncthreads();

    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int k_lo = tid_in_grp * 2;
    const int k_hi = k_lo + 8;

    uint32_t a_frag[2][4];
#pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
      const int r0 = warp_m + wm * 16 + group_id;
      const int r1 = r0 + 8;
      a_frag[wm][0] = *reinterpret_cast<const uint32_t*>(&sA[r0][k_lo]);
      a_frag[wm][1] = *reinterpret_cast<const uint32_t*>(&sA[r1][k_lo]);
      a_frag[wm][2] = *reinterpret_cast<const uint32_t*>(&sA[r0][k_hi]);
      a_frag[wm][3] = *reinterpret_cast<const uint32_t*>(&sA[r1][k_hi]);
    }

    uint32_t b_frag[4][2];
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      const int n_idx = warp_n + wn * 8 + group_id;
      b_frag[wn][0] = *reinterpret_cast<const uint32_t*>(&sB[n_idx][k_lo]);
      b_frag[wn][1] = *reinterpret_cast<const uint32_t*>(&sB[n_idx][k_hi]);
    }

#pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
      for (int wn = 0; wn < 4; ++wn) {
        MmaM16N8K16(acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                    a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                    b_frag[wn][0], b_frag[wn][1],
                    acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3]);
      }
    }
    __syncthreads();
  }

  const int group_id = lane >> 2;
  const int col_pair = (lane & 3) * 2;

#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
    const int row0 = block_m + warp_m + wm * 16 + group_id;
    const int row1 = row0 + 8;
    const int rows[2] = {row0, row1};
    float rbias[2] = {0.0f, 0.0f};
    if (bias && row_bias) {
      if (row0 < M)
        rbias[0] = ReadScalarAsFloat(bias, row0, bias_dt);
      if (row1 < M)
        rbias[1] = ReadScalarAsFloat(bias, row1, bias_dt);
    }
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      const int col0 = block_n + warp_n + wn * 8 + col_pair;
      const int col1 = col0 + 1;
      const int cols[2] = {col0, col1};
      const float vals[2][2] = {
          {acc[wm][wn][0], acc[wm][wn][1]},
          {acc[wm][wn][2], acc[wm][wn][3]},
      };
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int gm = rows[r];
        if (gm >= M)
          continue;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int gn = cols[c];
          if (gn >= N)
            continue;
          float v = alpha * vals[r][c];
          if (bias)
            v += row_bias ? rbias[r] : ReadScalarAsFloat(bias, gn, bias_dt);
          if (act != 0)
            v = ApplyActDevice(v, act);
          const int64_t row_off = static_cast<int64_t>(gm) * ldc + gn;
          if (residual)
            v += ReadScalarAsFloat(residual, r_base + row_off, res_dt);
          WriteScalarFromFloat(C, c_base + row_off, v, c_dt);
        }
      }
    }
  }
}

// Fast 128x128x8 exact FP32 GEMM (float4 global loads, 8x8 register tile per thread).
// Preconditions: !trans_a, 16-byte aligned A & B, K % 4 == 0,
// (trans_b ? K % 4 == 0 : N % 4 == 0), stride_a % 4 == 0, stride_b % 4 == 0.
template <bool kTransB>
__global__ void GemmFp32FastKernel(const float* __restrict__ A, const float* __restrict__ B,
                                   void* __restrict__ C, const void* __restrict__ bias,
                                   const void* __restrict__ residual, int M, int N, int K,
                                   int64_t stride_a, int64_t stride_b, int64_t stride_c,
                                   int64_t stride_res, int64_t ldc, DType c_dt, DType bias_dt,
                                   DType res_dt, bool row_bias, float alpha, int act) {
  constexpr int kBM = 128;
  constexpr int kBN = 128;
  constexpr int kBK = 8;

  const int batch = static_cast<int>(blockIdx.z);
  const int block_m = static_cast<int>(blockIdx.y) * kBM;
  const int block_n = static_cast<int>(blockIdx.x) * kBN;
  const int tid = static_cast<int>(threadIdx.x);  // 256 threads
  const int ty = tid >> 4;                        // 0..15 -> rows {0..3, 64..67}
  const int tx = tid & 15;                        // 0..15 -> cols {0..3, 64..67}

  const float* A_b = A + static_cast<int64_t>(batch) * stride_a;
  const float* B_b = B + static_cast<int64_t>(batch) * stride_b;
  const int64_t c_base = static_cast<int64_t>(batch) * stride_c;
  const int64_t r_base = static_cast<int64_t>(batch) * stride_res;

  __shared__ float sA[kBK][kBM + 4];
  __shared__ float sB[kBK][kBN + 4];

  float acc[8][8] = {};

  for (int k0 = 0; k0 < K; k0 += kBK) {
    // Load 128x8 of A -> 256 float4s (1 per thread), stored transposed into sA[k][m].
    {
      const int row = tid >> 1;          // 0..127
      const int col = (tid & 1) * 4;     // 0 or 4
      const int gm = block_m + row;
      const int gk = k0 + col;
      float4 va = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (gm < M && gk < K)
        va = *reinterpret_cast<const float4*>(A_b + static_cast<int64_t>(gm) * K + gk);
      sA[col + 0][row] = va.x;
      sA[col + 1][row] = va.y;
      sA[col + 2][row] = va.z;
      sA[col + 3][row] = va.w;
    }

    if constexpr (kTransB) {
      const int row = tid >> 1;          // 0..127
      const int col = (tid & 1) * 4;     // 0 or 4
      const int gn = block_n + row;
      const int gk = k0 + col;
      float4 vb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (gn < N && gk < K)
        vb = *reinterpret_cast<const float4*>(B_b + static_cast<int64_t>(gn) * K + gk);
      sB[col + 0][row] = vb.x;
      sB[col + 1][row] = vb.y;
      sB[col + 2][row] = vb.z;
      sB[col + 3][row] = vb.w;
    } else {
      const int k_row = tid >> 5;        // 0..7
      const int n_col = (tid & 31) * 4;  // 0..124
      const int gk = k0 + k_row;
      const int gn = block_n + n_col;
      float4 vb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (gk < K && gn < N)
        vb = *reinterpret_cast<const float4*>(B_b + static_cast<int64_t>(gk) * N + gn);
      *reinterpret_cast<float4*>(&sB[k_row][n_col]) = vb;
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < kBK; ++k) {
      const float4 a0 = *reinterpret_cast<const float4*>(&sA[k][ty * 4]);
      const float4 a1 = *reinterpret_cast<const float4*>(&sA[k][64 + ty * 4]);
      const float4 b0 = *reinterpret_cast<const float4*>(&sB[k][tx * 4]);
      const float4 b1 = *reinterpret_cast<const float4*>(&sB[k][64 + tx * 4]);
      const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
      for (int rm = 0; rm < 8; ++rm)
#pragma unroll
        for (int rn = 0; rn < 8; ++rn)
          acc[rm][rn] += av[rm] * bv[rn];
    }
    __syncthreads();
  }

#pragma unroll
  for (int rm = 0; rm < 8; ++rm) {
    const int gm = block_m + ((rm >> 2) * 64) + ty * 4 + (rm & 3);
    if (gm >= M)
      continue;
    const float rbias = (bias && row_bias) ? ReadScalarAsFloat(bias, gm, bias_dt) : 0.0f;
#pragma unroll
    for (int rn = 0; rn < 8; ++rn) {
      const int gn = block_n + ((rn >> 2) * 64) + tx * 4 + (rn & 3);
      if (gn >= N)
        continue;
      float v = alpha * acc[rm][rn];
      if (bias)
        v += row_bias ? rbias : ReadScalarAsFloat(bias, gn, bias_dt);
      if (act != 0)
        v = ApplyActDevice(v, act);
      const int64_t row_off = static_cast<int64_t>(gm) * ldc + gn;
      if (residual)
        v += ReadScalarAsFloat(residual, r_base + row_off, res_dt);
      WriteScalarFromFloat(C, c_base + row_off, v, c_dt);
    }
  }
}

// Pure FP32 tiled GEMM fallback: 64x64x16 tile, 256 threads.
__global__ void GemmFp32Kernel(const float* __restrict__ A, const float* __restrict__ B,
                               void* __restrict__ C, const void* __restrict__ bias,
                               const void* __restrict__ residual, int M, int N, int K,
                               int64_t stride_a, int64_t stride_b, int64_t stride_c,
                               int64_t stride_res, int64_t ldc, DType c_dt, DType bias_dt,
                               DType res_dt, bool trans_a, bool trans_b, bool row_bias,
                               float alpha, int act) {
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int BK = 16;

  const int batch = static_cast<int>(blockIdx.z);
  const int block_m = static_cast<int>(blockIdx.y) * BM;
  const int block_n = static_cast<int>(blockIdx.x) * BN;
  const int tid = static_cast<int>(threadIdx.x);
  const int ty = tid >> 4;
  const int tx = tid & 15;

  const int64_t a_base = static_cast<int64_t>(batch) * stride_a;
  const int64_t b_base = static_cast<int64_t>(batch) * stride_b;
  const int64_t c_base = static_cast<int64_t>(batch) * stride_c;
  const int64_t r_base = static_cast<int64_t>(batch) * stride_res;

  __shared__ float sA[BM][BK + 1];
  __shared__ float sB[BK][BN + 1];

  float acc[4][4] = {};

  for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int flat = tid + i * 256;
      const int a_row = flat >> 4;
      const int a_col = flat & 15;
      const int gm = block_m + a_row;
      const int gk_a = k0 + a_col;
      float va = 0.0f;
      if (gm < M && gk_a < K) {
        const int64_t idx =
            a_base + (trans_a ? (static_cast<int64_t>(gk_a) * M + gm)
                              : (static_cast<int64_t>(gm) * K + gk_a));
        va = A[idx];
      }
      sA[a_row][a_col] = va;

      const int b_row = flat >> 6;
      const int b_col = flat & 63;
      const int gk_b = k0 + b_row;
      const int gn = block_n + b_col;
      float vb = 0.0f;
      if (gk_b < K && gn < N) {
        const int64_t idx =
            b_base + (trans_b ? (static_cast<int64_t>(gn) * K + gk_b)
                              : (static_cast<int64_t>(gk_b) * N + gn));
        vb = B[idx];
      }
      sB[b_row][b_col] = vb;
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < BK; ++k) {
      float a_reg[4];
      float b_reg[4];
#pragma unroll
      for (int rm = 0; rm < 4; ++rm)
        a_reg[rm] = sA[ty * 4 + rm][k];
#pragma unroll
      for (int rn = 0; rn < 4; ++rn)
        b_reg[rn] = sB[k][tx * 4 + rn];
#pragma unroll
      for (int rm = 0; rm < 4; ++rm)
#pragma unroll
        for (int rn = 0; rn < 4; ++rn)
          acc[rm][rn] += a_reg[rm] * b_reg[rn];
    }
    __syncthreads();
  }

#pragma unroll
  for (int rm = 0; rm < 4; ++rm) {
    const int gm = block_m + ty * 4 + rm;
    if (gm >= M)
      continue;
    const float rbias = (bias && row_bias) ? ReadScalarAsFloat(bias, gm, bias_dt) : 0.0f;
#pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
      const int gn = block_n + tx * 4 + rn;
      if (gn >= N)
        continue;
      float v = alpha * acc[rm][rn];
      if (bias)
        v += row_bias ? rbias : ReadScalarAsFloat(bias, gn, bias_dt);
      if (act != 0)
        v = ApplyActDevice(v, act);
      const int64_t row_off = static_cast<int64_t>(gm) * ldc + gn;
      if (residual)
        v += ReadScalarAsFloat(residual, r_base + row_off, res_dt);
      WriteScalarFromFloat(C, c_base + row_off, v, c_dt);
    }
  }
}

void LaunchBatchedGemm(StreamHandle stream_handle, const void* a_ptr, const void* b_ptr,
                       void* c_ptr, const void* bias_ptr, const void* res_ptr, int batch, int M,
                       int N, int K, int64_t stride_a, int64_t stride_b, int64_t stride_c,
                       int64_t stride_res, int64_t ldc, DType a_dt, DType b_dt, DType c_dt,
                       DType bias_dt, DType res_dt, bool trans_a, bool trans_b, bool row_bias,
                       float alpha, Activation act) {
  if (batch == 0 || M == 0 || N == 0)
    return;
  const cudaStream_t stream = ToCudaStream(stream_handle);
  const int act_code = static_cast<int>(act);

  if (a_dt == DType::F32 && b_dt == DType::F32) {
    const bool aligned_a = (reinterpret_cast<uintptr_t>(a_ptr) & 15) == 0;
    const bool aligned_b = (reinterpret_cast<uintptr_t>(b_ptr) & 15) == 0;
    const bool f32_fast_ok = !trans_a && aligned_a && aligned_b && (K % 4 == 0) &&
                             (stride_a % 4 == 0) && (stride_b % 4 == 0) &&
                             (trans_b ? (K % 4 == 0) : (N % 4 == 0)) &&
                             (M >= 64 || N >= 128);
    if (f32_fast_ok) {
      const dim3 grid(static_cast<unsigned>((N + 127) / 128),
                      static_cast<unsigned>((M + 127) / 128), static_cast<unsigned>(batch));
      if (trans_b) {
        GemmFp32FastKernel<true><<<grid, 256, 0, stream>>>(
            static_cast<const float*>(a_ptr), static_cast<const float*>(b_ptr), c_ptr, bias_ptr,
            res_ptr, M, N, K, stride_a, stride_b, stride_c, stride_res, ldc, c_dt, bias_dt,
            res_dt, row_bias, alpha, act_code);
      } else {
        GemmFp32FastKernel<false><<<grid, 256, 0, stream>>>(
            static_cast<const float*>(a_ptr), static_cast<const float*>(b_ptr), c_ptr, bias_ptr,
            res_ptr, M, N, K, stride_a, stride_b, stride_c, stride_res, ldc, c_dt, bias_dt,
            res_dt, row_bias, alpha, act_code);
      }
    } else {
      const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64),
                      static_cast<unsigned>(batch));
      GemmFp32Kernel<<<grid, 256, 0, stream>>>(
          static_cast<const float*>(a_ptr), static_cast<const float*>(b_ptr), c_ptr, bias_ptr,
          res_ptr, M, N, K, stride_a, stride_b, stride_c, stride_res, ldc, c_dt, bias_dt,
          res_dt, trans_a, trans_b, row_bias, alpha, act_code);
    }
    CudaCheck(cudaGetLastError());
    return;
  }

  const bool aligned_a = (reinterpret_cast<uintptr_t>(a_ptr) & 15) == 0;
  const bool aligned_b = (reinterpret_cast<uintptr_t>(b_ptr) & 15) == 0;
  const bool tc_fast_ok = a_dt == DType::F16 && b_dt == DType::F16 && !trans_a && aligned_a &&
                          aligned_b && (K > 0) && (K % 8 == 0) && (stride_a % 8 == 0) &&
                          (stride_b % 8 == 0) && (trans_b ? true : (N % 8 == 0));

  if (tc_fast_ok) {
    if (M >= 96 && N >= 96) {
      const dim3 grid(static_cast<unsigned>((N + 127) / 128),
                      static_cast<unsigned>((M + 127) / 128), static_cast<unsigned>(batch));
      if (trans_b) {
        GemmTcF16FastKernel<true, 128, 128><<<grid, 256, 0, stream>>>(
            static_cast<const __half*>(a_ptr), static_cast<const __half*>(b_ptr), c_ptr, bias_ptr,
            res_ptr, M, N, K, stride_a, stride_b, stride_c, stride_res, ldc, c_dt, bias_dt,
            res_dt, row_bias, alpha, act_code);
      } else {
        GemmTcF16FastKernel<false, 128, 128><<<grid, 256, 0, stream>>>(
            static_cast<const __half*>(a_ptr), static_cast<const __half*>(b_ptr), c_ptr, bias_ptr,
            res_ptr, M, N, K, stride_a, stride_b, stride_c, stride_res, ldc, c_dt, bias_dt,
            res_dt, row_bias, alpha, act_code);
      }
    } else {
      const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64),
                      static_cast<unsigned>(batch));
      if (trans_b) {
        GemmTcF16FastKernel<true, 64, 64><<<grid, 128, 0, stream>>>(
            static_cast<const __half*>(a_ptr), static_cast<const __half*>(b_ptr), c_ptr, bias_ptr,
            res_ptr, M, N, K, stride_a, stride_b, stride_c, stride_res, ldc, c_dt, bias_dt,
            res_dt, row_bias, alpha, act_code);
      } else {
        GemmTcF16FastKernel<false, 64, 64><<<grid, 128, 0, stream>>>(
            static_cast<const __half*>(a_ptr), static_cast<const __half*>(b_ptr), c_ptr, bias_ptr,
            res_ptr, M, N, K, stride_a, stride_b, stride_c, stride_res, ldc, c_dt, bias_dt,
            res_dt, row_bias, alpha, act_code);
      }
    }
    CudaCheck(cudaGetLastError());
    return;
  }

  const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64),
                  static_cast<unsigned>(batch));
  GemmTensorCoreKernel<<<grid, 128, 0, stream>>>(
      a_ptr, b_ptr, c_ptr, bias_ptr, res_ptr, M, N, K, stride_a, stride_b, stride_c, stride_res,
      ldc, a_dt, b_dt, c_dt, bias_dt, res_dt, trans_a, trans_b, row_bias, alpha, act_code);
  CudaCheck(cudaGetLastError());
}

}  // namespace

void GemmIntoStrided(StreamHandle stream, const void* a_ptr, DType a_dt, const void* b_ptr,
                     DType b_dt, void* c_ptr, DType c_dt, const void* bias_ptr, DType bias_dt,
                     const void* res_ptr, DType res_dt, int batch, int64_t M, int64_t N,
                     int64_t K, int64_t stride_a, int64_t stride_b, int64_t stride_c,
                     int64_t stride_res, int64_t ldc, bool trans_a, bool trans_b, bool row_bias,
                     float alpha, Activation act) {
  const int64_t eff_ldc = (ldc > 0) ? ldc : N;
  LaunchBatchedGemm(stream, a_ptr, b_ptr, c_ptr, bias_ptr, res_ptr, batch, static_cast<int>(M),
                    static_cast<int>(N), static_cast<int>(K), stride_a, stride_b, stride_c,
                    stride_res, eff_ldc, a_dt, b_dt, c_dt, bias_dt, res_dt, trans_a, trans_b,
                    row_bias, alpha, act);
}

NnTensor Gemm(ActivationArena& arena, StreamHandle stream, NnTensor a, NnTensor b, bool trans_a,
              bool trans_b, const NnTensor* bias, Activation act, const NnTensor* residual,
              DType out_dtype, float alpha) {
  if (a.Rank() < 2 || b.Rank() != 2)
    throw std::runtime_error("Gemm expects rank >= 2 for A and rank == 2 for B");
  if ((a.dtype != DType::F32 && a.dtype != DType::F16) ||
      (b.dtype != DType::F32 && b.dtype != DType::F16))
    throw std::runtime_error("Gemm expects F32 or F16 operands");
  if (out_dtype != DType::F32 && out_dtype != DType::F16)
    throw std::runtime_error("Gemm output dtype must be F32 or F16");

  const int r = a.Rank();
  const int64_t a_rows = a.shape[static_cast<size_t>(r - 2)];
  const int64_t a_cols = a.shape[static_cast<size_t>(r - 1)];
  const int64_t M_local = trans_a ? a_cols : a_rows;
  const int64_t K_a = trans_a ? a_rows : a_cols;
  const int64_t K_b = trans_b ? b.shape[1] : b.shape[0];
  const int64_t N = trans_b ? b.shape[0] : b.shape[1];
  if (K_a != K_b)
    throw std::runtime_error("Gemm inner dimension K mismatch");

  std::vector<int64_t> out_shape = a.shape;
  out_shape[static_cast<size_t>(r - 2)] = M_local;
  out_shape[static_cast<size_t>(r - 1)] = N;

  int64_t leading = 1;
  for (int i = 0; i < r - 2; ++i)
    leading *= a.shape[static_cast<size_t>(i)];

  if (bias) {
    if (bias->Numel() != static_cast<size_t>(N))
      throw std::runtime_error("Gemm bias size mismatch with N");
    if (bias->dtype != DType::F32 && bias->dtype != DType::F16)
      throw std::runtime_error("Gemm bias must be F32 or F16");
  }
  if (residual) {
    if (residual->shape != out_shape)
      throw std::runtime_error("Gemm residual shape mismatch");
    if (residual->dtype != DType::F32 && residual->dtype != DType::F16)
      throw std::runtime_error("Gemm residual must be F32 or F16");
  }

  NnTensor out = arena.Allocate(out_shape, out_dtype);
  if (out.Empty())
    return out;

  const void* bias_ptr = bias ? bias->data : nullptr;
  const DType bias_dt = bias ? bias->dtype : DType::F32;
  const void* res_ptr = residual ? residual->data : nullptr;
  const DType res_dt = residual ? residual->dtype : DType::F32;

  if (!trans_a) {
    ArenaScope cast_scope(arena);
    NnTensor a_eff = a;
    NnTensor b_eff = b;
    if (a_eff.dtype != b_eff.dtype && K_a > 0 && (K_a % 8 == 0) && (trans_b || (N % 8 == 0))) {
      if (a_eff.dtype == DType::F32)
        a_eff = Cast(arena, stream, a_eff, DType::F16);
      else
        b_eff = Cast(arena, stream, b_eff, DType::F16);
    }
    const int64_t M_total = leading * M_local;
    LaunchBatchedGemm(stream, a_eff.data, b_eff.data, out.data, bias_ptr, res_ptr, 1,
                      static_cast<int>(M_total), static_cast<int>(N), static_cast<int>(K_a), 0, 0,
                      0, 0, N, a_eff.dtype, b_eff.dtype, out_dtype, bias_dt, res_dt, false, trans_b,
                      false, alpha, act);
  } else {
    const int64_t stride_a = M_local * K_a;
    const int64_t stride_c = M_local * N;
    LaunchBatchedGemm(stream, a.data, b.data, out.data, bias_ptr, res_ptr,
                      static_cast<int>(leading), static_cast<int>(M_local), static_cast<int>(N),
                      static_cast<int>(K_a), stride_a, 0, stride_c, stride_c, N, a.dtype, b.dtype,
                      out_dtype, bias_dt, res_dt, true, trans_b, false, alpha, act);
  }
  return out;
}

NnTensor Linear(ActivationArena& arena, StreamHandle stream, NnTensor x, NnTensor weight,
                const NnTensor* bias, Activation act, const NnTensor* residual, DType out_dtype) {
  return Gemm(arena, stream, std::move(x), std::move(weight), false, true, bias, act, residual,
              out_dtype, 1.0f);
}

NnTensor Bmm(ActivationArena& arena, StreamHandle stream, NnTensor a, NnTensor b, bool trans_a,
             bool trans_b, float alpha, DType out_dtype) {
  if (a.Rank() != 3 || b.Rank() != 3)
    throw std::runtime_error("Bmm expects rank-3 tensors");
  if ((a.dtype != DType::F32 && a.dtype != DType::F16) ||
      (b.dtype != DType::F32 && b.dtype != DType::F16))
    throw std::runtime_error("Bmm expects F32 or F16 operands");
  if (out_dtype != DType::F32 && out_dtype != DType::F16)
    throw std::runtime_error("Bmm output dtype must be F32 or F16");
  if (a.shape[0] != b.shape[0])
    throw std::runtime_error("Bmm batch size mismatch");

  const int64_t B = a.shape[0];
  const int64_t M = trans_a ? a.shape[2] : a.shape[1];
  const int64_t K_a = trans_a ? a.shape[1] : a.shape[2];
  const int64_t K_b = trans_b ? b.shape[2] : b.shape[1];
  const int64_t N = trans_b ? b.shape[1] : b.shape[2];
  if (K_a != K_b)
    throw std::runtime_error("Bmm inner dimension K mismatch");

  NnTensor out = arena.Allocate({B, M, N}, out_dtype);
  if (out.Empty())
    return out;

  LaunchBatchedGemm(stream, a.data, b.data, out.data, nullptr, nullptr, static_cast<int>(B),
                    static_cast<int>(M), static_cast<int>(N), static_cast<int>(K_a), M * K_a,
                    K_b * N, M * N, 0, N, a.dtype, b.dtype, out_dtype, DType::F32, DType::F32,
                    trans_a, trans_b, false, alpha, Activation::None);
  return out;
}

}  // namespace geosun::nn