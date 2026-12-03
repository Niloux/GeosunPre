#include "nn/ops.h"
#include "gpu/device_cuda.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace geosun::nn {
namespace {

struct BroadcastStrides4D {
  int64_t s0 = 0;
  int64_t s1 = 0;
  int64_t s2 = 0;
  int64_t s3 = 0;
};

BroadcastStrides4D ComputeMaskStrides(const NnTensor& mask, int64_t B, int64_t H, int64_t Nq,
                                      int64_t Nk) {
  if (mask.Rank() < 1 || mask.Rank() > 4)
    throw std::runtime_error("attn_mask rank must be between 1 and 4");
  if (mask.dtype != DType::F32 && mask.dtype != DType::F16)
    throw std::runtime_error("attn_mask must be F32 or F16");

  int64_t dims[4] = {1, 1, 1, 1};
  const int offset = 4 - mask.Rank();
  for (int i = 0; i < mask.Rank(); ++i)
    dims[offset + i] = mask.shape[static_cast<size_t>(i)];

  const int64_t target[4] = {B, H, Nq, Nk};
  for (int i = 0; i < 4; ++i) {
    if (dims[i] != 1 && dims[i] != target[i])
      throw std::runtime_error("attn_mask shape is not broadcastable to [B, H, Nq, Nk]");
  }

  int64_t raw_strides[4] = {1, 1, 1, 1};
  raw_strides[3] = 1;
  raw_strides[2] = dims[3];
  raw_strides[1] = dims[2] * raw_strides[2];
  raw_strides[0] = dims[1] * raw_strides[1];

  return BroadcastStrides4D{
      dims[0] == 1 ? 0 : raw_strides[0],
      dims[1] == 1 ? 0 : raw_strides[1],
      dims[2] == 1 ? 0 : raw_strides[2],
      dims[3] == 1 ? 0 : raw_strides[3],
  };
}

__device__ __forceinline__ float ReadElem(const void* ptr, int64_t idx, DType dt,
                                          bool round_fp16) {
  if (dt == DType::F16)
    return __half2float(static_cast<const __half*>(ptr)[idx]);
  float v = static_cast<const float*>(ptr)[idx];
  return round_fp16 ? __half2float(__float2half_rn(v)) : v;
}

__device__ __forceinline__ void WriteElem(void* ptr, int64_t idx, float val, DType dt) {
  if (dt == DType::F16)
    static_cast<__half*>(ptr)[idx] = __float2half_rn(val);
  else
    static_cast<float*>(ptr)[idx] = val;
}

__device__ __forceinline__ float WarpReduceSum(float val) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1)
    val += __shfl_xor_sync(0xFFFFFFFFu, val, mask);
  return val;
}

__device__ __forceinline__ __half ReadElemHalf(const void* ptr, int64_t idx, DType dt) {
  if (dt == DType::F16)
    return static_cast<const __half*>(ptr)[idx];
  return __float2half_rn(static_cast<const float*>(ptr)[idx]);
}

__device__ __forceinline__ void MmaAttnM16N8K16(float& d0, float& d1, float& d2, float& d3,
                                                uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1, float c0, float c1,
                                                float c2, float c3) {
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

__device__ __forceinline__ void LdMatrixX4Attn(uint32_t& r0, uint32_t& r1, uint32_t& r2,
                                               uint32_t& r3, const void* smem_ptr) {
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

__device__ __forceinline__ void LdMatrixX4TransAttn(uint32_t& r0, uint32_t& r1, uint32_t& r2,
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

__device__ __forceinline__ void CpAsync16OrZeroAttn(void* smem_dst, const void* gmem_src,
                                                    bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  if (pred) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(addr), "l"(gmem_src)
                 : "memory");
  } else {
    *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0, 0, 0, 0);
  }
#else
  if (pred)
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
  else
    *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void CpAsyncCommitAttn() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void CpAsyncWaitAllAttn() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void LoadTileRowMajorAsyncF16(__half* dst, int dst_stride,
                                                         const void* src_base, int row_start,
                                                         int max_rows, int cols, int tid,
                                                         int block_rows) {
  const int chunks = cols >> 3;
  const int total = block_rows * chunks;
  const __half* src_h = static_cast<const __half*>(src_base);
  for (int idx = tid; idx < total; idx += 128) {
    const int r = idx / chunks;
    const int c8 = idx - r * chunks;
    const int gr = row_start + r;
    CpAsync16OrZeroAttn(dst + r * dst_stride + c8 * 8,
                        src_h + static_cast<int64_t>(gr) * cols + c8 * 8, gr < max_rows);
  }
  CpAsyncCommitAttn();
}

__device__ __forceinline__ void LoadTileRowMajor(__half* dst, int dst_stride, const void* src_base,
                                                 int row_start, int max_rows, int cols, DType dt,
                                                 bool vec16_f16, bool vec16_f32, int tid,
                                                 int block_rows) {
  const __half zero_h = __float2half_rn(0.0f);
  if (vec16_f16) {
    const int chunks = cols >> 3;
    const int total = block_rows * chunks;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    const __half* src_h = static_cast<const __half*>(src_base);
    for (int idx = tid; idx < total; idx += 128) {
      const int r = idx / chunks;
      const int c8 = idx - r * chunks;
      const int gr = row_start + r;
      uint4 v = zero4;
      if (gr < max_rows)
        v = *reinterpret_cast<const uint4*>(src_h + static_cast<int64_t>(gr) * cols + c8 * 8);
      *reinterpret_cast<uint4*>(dst + r * dst_stride + c8 * 8) = v;
    }
    return;
  }
  if (vec16_f32) {
    const int chunks = cols >> 2;
    const int total = block_rows * chunks;
    const float* src_f = static_cast<const float*>(src_base);
    for (int idx = tid; idx < total; idx += 128) {
      const int r = idx / chunks;
      const int c4 = idx - r * chunks;
      const int gr = row_start + r;
      __half2 h0 = make_half2(zero_h, zero_h);
      __half2 h1 = make_half2(zero_h, zero_h);
      if (gr < max_rows) {
        const float4 f =
            *reinterpret_cast<const float4*>(src_f + static_cast<int64_t>(gr) * cols + c4 * 4);
        h0 = __floats2half2_rn(f.x, f.y);
        h1 = __floats2half2_rn(f.z, f.w);
      }
      *reinterpret_cast<__half2*>(dst + r * dst_stride + c4 * 4 + 0) = h0;
      *reinterpret_cast<__half2*>(dst + r * dst_stride + c4 * 4 + 2) = h1;
    }
    return;
  }
  const int total = block_rows * cols;
  for (int idx = tid; idx < total; idx += 128) {
    const int r = idx / cols;
    const int c = idx - r * cols;
    const int gr = row_start + r;
    dst[r * dst_stride + c] =
        (gr < max_rows) ? ReadElemHalf(src_base, static_cast<int64_t>(gr) * cols + c, dt) : zero_h;
  }
}

// Register-resident FlashAttention-2 (Br=64, Bc=64, D in {32,64,96,128}):
// - No shared P buffer (probabilities pack from registers straight into mma.sync A fragments)
// - Row-major sK/sV loaded via uint4/float4 + ldmatrix.trans for V
// - exp2f online softmax + early K-tile skip when key_padding_mask masks all 64 keys
template <int kD>
__global__ void FlashAttentionTensorCoreKernel(
    const void* __restrict__ Q, const void* __restrict__ K, const void* __restrict__ V,
    void* __restrict__ O, const void* __restrict__ attn_mask,
    const void* __restrict__ key_padding_mask, int H, int Nq, int Nk, float scale, DType q_dt,
    DType k_dt, DType v_dt, DType o_dt, DType mask_dt, DType kpm_dt, BroadcastStrides4D ms) {
  constexpr int kBr = 64;
  constexpr int kBc = 64;
  constexpr int kPad = 8;
  constexpr int kRowStride = kD + kPad;
  constexpr int kDBlocks = kD / 8;
  constexpr int kNumBufs = (kD <= 96) ? 2 : 1;

  __shared__ __half sQ[kBr][kRowStride];
  __shared__ __half sKV[kNumBufs][kBc][kRowStride];
  __shared__ uint8_t sKpm[kBc];
  __shared__ int sWarpAny[2];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  const int warp_m = warp_id * 16;

  const int head_idx = static_cast<int>(blockIdx.y);
  const int b = head_idx / H;
  const int h = head_idx % H;
  const int block_m = static_cast<int>(blockIdx.x) * kBr;

  const int64_t q_head_off = static_cast<int64_t>(head_idx) * Nq * kD;
  const int64_t kv_head_off = static_cast<int64_t>(head_idx) * Nk * kD;
  const void* q_base =
      static_cast<const uint8_t*>(Q) + static_cast<size_t>(q_head_off) * (q_dt == DType::F16 ? 2 : 4);
  const void* k_base =
      static_cast<const uint8_t*>(K) + static_cast<size_t>(kv_head_off) * (k_dt == DType::F16 ? 2 : 4);
  const void* v_base =
      static_cast<const uint8_t*>(V) + static_cast<size_t>(kv_head_off) * (v_dt == DType::F16 ? 2 : 4);

  const bool q_vec_f16 = (q_dt == DType::F16) && ((reinterpret_cast<uintptr_t>(q_base) & 15) == 0);
  const bool q_vec_f32 = (q_dt == DType::F32) && ((reinterpret_cast<uintptr_t>(q_base) & 15) == 0);
  const bool k_vec_f16 = (k_dt == DType::F16) && ((reinterpret_cast<uintptr_t>(k_base) & 15) == 0);
  const bool k_vec_f32 = (k_dt == DType::F32) && ((reinterpret_cast<uintptr_t>(k_base) & 15) == 0);
  const bool v_vec_f16 = (v_dt == DType::F16) && ((reinterpret_cast<uintptr_t>(v_base) & 15) == 0);
  const bool v_vec_f32 = (v_dt == DType::F32) && ((reinterpret_cast<uintptr_t>(v_base) & 15) == 0);

  const bool use_async_kv = (kNumBufs == 2) && k_vec_f16 && v_vec_f16;
  const int v_buf_idx = use_async_kv ? 1 : 0;

  LoadTileRowMajor(&sQ[0][0], kRowStride, q_base, block_m, Nq, kD, q_dt, q_vec_f16, q_vec_f32, tid,
                   kBr);
  if (use_async_kv && !key_padding_mask && Nk > 0) {
    LoadTileRowMajorAsyncF16(&sKV[0][0][0], kRowStride, k_base, 0, Nk, kD, tid, kBc);
    CpAsyncWaitAllAttn();
  }
  __syncthreads();

  float o_acc[kDBlocks][4];
#pragma unroll
  for (int wn = 0; wn < kDBlocks; ++wn)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      o_acc[wn][e] = 0.0f;

  float m_i[2] = {-CUDART_INF_F, -CUDART_INF_F};
  float l_i[2] = {0.0f, 0.0f};

  for (int k0 = 0; k0 < Nk; k0 += kBc) {
    if (key_padding_mask) {
      if (tid < kBc) {
        const int gk = k0 + tid;
        uint8_t valid = 0;
        if (gk < Nk) {
          const float kv =
              ReadElem(key_padding_mask, static_cast<int64_t>(b) * Nk + gk, kpm_dt, false);
          valid = (kv > 0.0f) ? 1 : 0;
        }
        sKpm[tid] = valid;
        const int w = tid >> 5;
        const int any = __any_sync(0xFFFFFFFFu, valid != 0);
        if ((tid & 31) == 0)
          sWarpAny[w] = any ? 1 : 0;
      }
      __syncthreads();
      if ((sWarpAny[0] | sWarpAny[1]) == 0)
        continue;
    }

    if (use_async_kv) {
      if (key_padding_mask) {
        LoadTileRowMajorAsyncF16(&sKV[0][0][0], kRowStride, k_base, k0, Nk, kD, tid, kBc);
        CpAsyncWaitAllAttn();
        __syncthreads();
      }
      LoadTileRowMajorAsyncF16(&sKV[1][0][0], kRowStride, v_base, k0, Nk, kD, tid, kBc);
    } else {
      LoadTileRowMajor(&sKV[0][0][0], kRowStride, k_base, k0, Nk, kD, k_dt, k_vec_f16, k_vec_f32,
                       tid, kBc);
      __syncthreads();
    }

    // S = Q_warp @ K_tile^T -> [16, 64] (8 tiles of 16x8)
    float s_acc[8][4] = {};
#pragma unroll
    for (int kd = 0; kd < kD; kd += 16) {
      uint32_t a0, a1, a2, a3;
      {
        const int r = warp_m + (lane & 15);
        const int c = kd + (lane >> 4) * 8;
        LdMatrixX4Attn(a0, a1, a2, a3, &sQ[r][c]);
      }
#pragma unroll
      for (int wn = 0; wn < 8; wn += 2) {
        const int kn = wn * 8 + (lane >> 4) * 8 + (lane & 7);
        const int kc = kd + ((lane >> 3) & 1) * 8;
        uint32_t b0, b1, b2, b3;
        LdMatrixX4Attn(b0, b1, b2, b3, &sKV[0][kn][kc]);
        MmaAttnM16N8K16(s_acc[wn][0], s_acc[wn][1], s_acc[wn][2], s_acc[wn][3], a0, a1, a2, a3,
                        b0, b1, s_acc[wn][0], s_acc[wn][1], s_acc[wn][2], s_acc[wn][3]);
        MmaAttnM16N8K16(s_acc[wn + 1][0], s_acc[wn + 1][1], s_acc[wn + 1][2], s_acc[wn + 1][3],
                        a0, a1, a2, a3, b2, b3, s_acc[wn + 1][0], s_acc[wn + 1][1],
                        s_acc[wn + 1][2], s_acc[wn + 1][3]);
      }
    }
    if (!use_async_kv) {
      __syncthreads();
      LoadTileRowMajor(&sKV[0][0][0], kRowStride, v_base, k0, Nk, kD, v_dt, v_vec_f16, v_vec_f32,
                       tid, kBc);
    }

    uint32_t p_reg[2][4][2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int gm = block_m + warp_m + group_id + 8 * r;
      float sc[16];
      float local_max = -CUDART_INF_F;
#pragma unroll
      for (int wn = 0; wn < 8; ++wn) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int kr = wn * 8 + tid_in_grp * 2 + c;
          const int gk = k0 + kr;
          float v = -CUDART_INF_F;
          if (gm < Nq && gk < Nk) {
            const bool valid = !key_padding_mask || (sKpm[kr] != 0);
            if (valid) {
              v = s_acc[wn][2 * r + c] * scale;
              if (attn_mask) {
                const int64_t m_idx = static_cast<int64_t>(b) * ms.s0 +
                                      static_cast<int64_t>(h) * ms.s1 +
                                      static_cast<int64_t>(gm) * ms.s2 +
                                      static_cast<int64_t>(gk) * ms.s3;
                v += ReadElem(attn_mask, m_idx, mask_dt, false);
              }
            }
          }
          const int idx16 = wn * 2 + c;
          sc[idx16] = v;
          if (isfinite(v))
            local_max = fmaxf(local_max, v);
        }
      }

      float tile_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, 1));
      tile_max = fmaxf(tile_max, __shfl_xor_sync(0xFFFFFFFFu, tile_max, 2));

      const float m_prev = m_i[r];
      const float m_new = fmaxf(m_prev, tile_max);
      const bool row_active = isfinite(m_new);
      const float rescale = (row_active && isfinite(m_prev)) ? expf(m_prev - m_new) : 0.0f;

      float p_val[16];
      float local_sum = 0.0f;
#pragma unroll
      for (int idx16 = 0; idx16 < 16; ++idx16) {
        const float pv = (row_active && isfinite(sc[idx16])) ? expf(sc[idx16] - m_new) : 0.0f;
        p_val[idx16] = pv;
        local_sum += pv;
      }
      float tile_sum = local_sum + __shfl_xor_sync(0xFFFFFFFFu, local_sum, 1);
      tile_sum = tile_sum + __shfl_xor_sync(0xFFFFFFFFu, tile_sum, 2);

      if (row_active) {
        m_i[r] = m_new;
        l_i[r] = l_i[r] * rescale + tile_sum;
#pragma unroll
        for (int wn = 0; wn < kDBlocks; ++wn) {
          o_acc[wn][2 * r + 0] *= rescale;
          o_acc[wn][2 * r + 1] *= rescale;
        }
      }

#pragma unroll
      for (int kp = 0; kp < 4; ++kp) {
        const __half2 h_lo = __floats2half2_rn(p_val[kp * 4 + 0], p_val[kp * 4 + 1]);
        const __half2 h_hi = __floats2half2_rn(p_val[kp * 4 + 2], p_val[kp * 4 + 3]);
        p_reg[r][kp][0] = *reinterpret_cast<const uint32_t*>(&h_lo);
        p_reg[r][kp][1] = *reinterpret_cast<const uint32_t*>(&h_hi);
      }
    }
    if (use_async_kv)
      CpAsyncWaitAllAttn();
    __syncthreads();

    const bool prefetch_k_next = use_async_kv && !key_padding_mask && (k0 + kBc < Nk);
    if (prefetch_k_next)
      LoadTileRowMajorAsyncF16(&sKV[0][0][0], kRowStride, k_base, k0 + kBc, Nk, kD, tid, kBc);

    // O_acc += P_warp @ V_tile -> [16, kD] (4 k-steps of 16)
#pragma unroll
    for (int kp = 0; kp < 4; ++kp) {
      const uint32_t a0 = p_reg[0][kp][0];
      const uint32_t a1 = p_reg[1][kp][0];
      const uint32_t a2 = p_reg[0][kp][1];
      const uint32_t a3 = p_reg[1][kp][1];
      const int k_row = kp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
      for (int wn = 0; wn < kDBlocks; wn += 2) {
        const int d_col = wn * 8 + (lane >> 4) * 8;
        uint32_t b0, b1, b2, b3;
        LdMatrixX4TransAttn(b0, b1, b2, b3, &sKV[v_buf_idx][k_row][d_col]);
        MmaAttnM16N8K16(o_acc[wn][0], o_acc[wn][1], o_acc[wn][2], o_acc[wn][3], a0, a1, a2, a3,
                        b0, b1, o_acc[wn][0], o_acc[wn][1], o_acc[wn][2], o_acc[wn][3]);
        MmaAttnM16N8K16(o_acc[wn + 1][0], o_acc[wn + 1][1], o_acc[wn + 1][2], o_acc[wn + 1][3],
                        a0, a1, a2, a3, b2, b3, o_acc[wn + 1][0], o_acc[wn + 1][1],
                        o_acc[wn + 1][2], o_acc[wn + 1][3]);
      }
    }
    if (prefetch_k_next)
      CpAsyncWaitAllAttn();
    __syncthreads();
  }

  const bool o_vec_f16 = (o_dt == DType::F16) && ((reinterpret_cast<uintptr_t>(O) & 3) == 0);
  const bool o_vec_f32 = (o_dt == DType::F32) && ((reinterpret_cast<uintptr_t>(O) & 7) == 0);

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int gm = block_m + warp_m + group_id + 8 * r;
    if (gm >= Nq)
      continue;
    const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
    const int64_t row_base = q_head_off + static_cast<int64_t>(gm) * kD;
#pragma unroll
    for (int wn = 0; wn < kDBlocks; ++wn) {
      const int d0 = wn * 8 + tid_in_grp * 2;
      const float v0 = o_acc[wn][2 * r + 0] * inv_l;
      const float v1 = o_acc[wn][2 * r + 1] * inv_l;
      if (o_vec_f16) {
        *reinterpret_cast<__half2*>(static_cast<__half*>(O) + row_base + d0) =
            __floats2half2_rn(v0, v1);
      } else if (o_vec_f32) {
        *reinterpret_cast<float2*>(static_cast<float*>(O) + row_base + d0) = make_float2(v0, v1);
      } else {
        WriteElem(O, row_base + d0 + 0, v0, o_dt);
        WriteElem(O, row_base + d0 + 1, v1, o_dt);
      }
    }
  }
}

// 4 warps per block (128 threads), 1 warp per query row.
// Dynamic shared memory holds sTile[Bk][D + 1] floats, reused for K then V.
__global__ void FlashAttentionKernel(const void* __restrict__ Q, const void* __restrict__ K,
                                     const void* __restrict__ V, void* __restrict__ O,
                                     const void* __restrict__ attn_mask,
                                     const void* __restrict__ key_padding_mask, int B, int H,
                                     int Nq, int Nk, int D, float scale, DType q_dt, DType k_dt,
                                     DType v_dt, DType o_dt, DType mask_dt, DType kpm_dt,
                                     BroadcastStrides4D ms, bool fp16_compute) {
  constexpr int kWarps = 4;
  constexpr int kBk = 32;

  extern __shared__ float smem[];
  const int tile_stride = D + 1;
  __shared__ float sScores[kWarps][kBk];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const int head_idx = static_cast<int>(blockIdx.y);
  const int b = head_idx / H;
  const int h = head_idx % H;
  const int q_row = static_cast<int>(blockIdx.x) * kWarps + warp_id;
  const bool q_valid = (q_row < Nq);

  const int64_t q_head_base = (static_cast<int64_t>(head_idx) * Nq + q_row) * D;
  const int64_t kv_head_base = static_cast<int64_t>(head_idx) * Nk * D;

  float q_reg[8] = {};
  float o_reg[8] = {};
  if (q_valid) {
    for (int i = 0; i < 8; ++i) {
      const int d = lane + i * 32;
      if (d < D)
        q_reg[i] = ReadElem(Q, q_head_base + d, q_dt, fp16_compute);
    }
  }

  float m_i = -CUDART_INF_F;
  float l_i = 0.0f;

  for (int k0 = 0; k0 < Nk; k0 += kBk) {
    const int k_count = (k0 + kBk <= Nk) ? kBk : (Nk - k0);

    const int total_elems = k_count * D;
    for (int idx = tid; idx < total_elems; idx += kWarps * 32) {
      const int kr = idx / D;
      const int kd = idx % D;
      smem[kr * tile_stride + kd] =
          ReadElem(K, kv_head_base + static_cast<int64_t>(k0 + kr) * D + kd, k_dt, fp16_compute);
    }
    __syncthreads();

    if (q_valid) {
      float tile_max = -CUDART_INF_F;
      for (int kr = 0; kr < k_count; ++kr) {
        const int gk = k0 + kr;
        bool key_valid = true;
        if (key_padding_mask) {
          const float kpm_val =
              ReadElem(key_padding_mask, static_cast<int64_t>(b) * Nk + gk, kpm_dt, false);
          if (!(kpm_val > 0.0f))
            key_valid = false;
        }

        float dot = 0.0f;
        if (key_valid) {
          const float* k_ptr = smem + kr * tile_stride;
          for (int i = 0; i < 8; ++i) {
            const int d = lane + i * 32;
            if (d < D)
              dot += q_reg[i] * k_ptr[d];
          }
          dot = WarpReduceSum(dot);
          dot *= scale;
          if (attn_mask) {
            const int64_t m_idx = static_cast<int64_t>(b) * ms.s0 +
                                  static_cast<int64_t>(h) * ms.s1 +
                                  static_cast<int64_t>(q_row) * ms.s2 +
                                  static_cast<int64_t>(gk) * ms.s3;
            dot += ReadElem(attn_mask, m_idx, mask_dt, false);
          }
        } else {
          dot = -CUDART_INF_F;
        }

        if (lane == 0)
          sScores[warp_id][kr] = dot;
        if (isfinite(dot))
          tile_max = fmaxf(tile_max, dot);
      }
      __syncwarp();

      const float m_prev = m_i;
      const float m_new = fmaxf(m_prev, tile_max);
      const float rescale = isfinite(m_prev) ? expf(m_prev - m_new) : 0.0f;

      float tile_sum = 0.0f;
      if (isfinite(m_new)) {
        for (int kr = lane; kr < k_count; kr += 32) {
          const float sc = sScores[warp_id][kr];
          const float p = isfinite(sc) ? expf(sc - m_new) : 0.0f;
          sScores[warp_id][kr] = p;
          tile_sum += p;
        }
        tile_sum = WarpReduceSum(tile_sum);
      } else {
        for (int kr = lane; kr < k_count; kr += 32)
          sScores[warp_id][kr] = 0.0f;
      }
      __syncwarp();

      if (isfinite(m_new)) {
        m_i = m_new;
        l_i = l_i * rescale + tile_sum;
        for (int i = 0; i < 8; ++i)
          o_reg[i] *= rescale;
      }
    }
    __syncthreads();

    for (int idx = tid; idx < total_elems; idx += kWarps * 32) {
      const int kr = idx / D;
      const int kd = idx % D;
      smem[kr * tile_stride + kd] =
          ReadElem(V, kv_head_base + static_cast<int64_t>(k0 + kr) * D + kd, v_dt, fp16_compute);
    }
    __syncthreads();

    if (q_valid) {
      for (int kr = 0; kr < k_count; ++kr) {
        const float p = sScores[warp_id][kr];
        if (p == 0.0f)
          continue;
        const float* v_ptr = smem + kr * tile_stride;
        for (int i = 0; i < 8; ++i) {
          const int d = lane + i * 32;
          if (d < D)
            o_reg[i] += p * v_ptr[d];
        }
      }
    }
    __syncthreads();
  }

  if (q_valid) {
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (int i = 0; i < 8; ++i) {
      const int d = lane + i * 32;
      if (d < D)
        WriteElem(O, q_head_base + d, o_reg[i] * inv_l, o_dt);
    }
  }
}

}  // namespace

NnTensor Attention(ActivationArena& arena, StreamHandle stream, NnTensor q, NnTensor k, NnTensor v,
                   const NnTensor* attn_mask, const NnTensor* key_padding_mask, float scale,
                   bool fp16_compute) {
  if (q.Rank() != 4 || k.Rank() != 4 || v.Rank() != 4)
    throw std::runtime_error("Attention expects rank-4 [B, H, N, D] tensors");
  if ((q.dtype != DType::F32 && q.dtype != DType::F16) ||
      (k.dtype != DType::F32 && k.dtype != DType::F16) ||
      (v.dtype != DType::F32 && v.dtype != DType::F16))
    throw std::runtime_error("Attention expects F32 or F16 tensors");

  const int64_t B = q.shape[0];
  const int64_t H = q.shape[1];
  const int64_t Nq = q.shape[2];
  const int64_t D = q.shape[3];
  const int64_t Nk = k.shape[2];

  if (k.shape[0] != B || k.shape[1] != H || k.shape[3] != D ||
      v.shape[0] != B || v.shape[1] != H || v.shape[2] != Nk || v.shape[3] != D)
    throw std::runtime_error("Attention Q/K/V shape mismatch");
  if (D <= 0 || D > 256)
    throw std::runtime_error("Attention head dimension D must be in [1, 256]");

  BroadcastStrides4D ms{};
  DType mask_dt = DType::F32;
  const void* mask_ptr = nullptr;
  if (attn_mask) {
    ms = ComputeMaskStrides(*attn_mask, B, H, Nq, Nk);
    mask_dt = attn_mask->dtype;
    mask_ptr = attn_mask->data;
  }

  DType kpm_dt = DType::F32;
  const void* kpm_ptr = nullptr;
  if (key_padding_mask) {
    if (key_padding_mask->Rank() != 2 || key_padding_mask->shape[0] != B ||
        key_padding_mask->shape[1] != Nk)
      throw std::runtime_error("key_padding_mask must have shape [B, Nk]");
    if (key_padding_mask->dtype != DType::F32 && key_padding_mask->dtype != DType::F16)
      throw std::runtime_error("key_padding_mask must be F32 or F16");
    kpm_dt = key_padding_mask->dtype;
    kpm_ptr = key_padding_mask->data;
  }

  NnTensor out = arena.Allocate({B, H, Nq, D}, q.dtype);
  if (out.Empty())
    return out;
  if (Nk == 0) {
    MemsetDeviceAsync(out.data, 0, out.Bytes(), stream);
    return out;
  }

  const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(D)));
  const cudaStream_t cu_stream = ToCudaStream(stream);
  if (fp16_compute && (D == 32 || D == 64 || D == 96 || D == 128)) {
    const dim3 tc_grid(static_cast<unsigned>((Nq + 63) / 64), static_cast<unsigned>(B * H), 1);
    auto launch_tc = [&](auto tag) {
      constexpr int kD = decltype(tag)::value;
      FlashAttentionTensorCoreKernel<kD><<<tc_grid, 128, 0, cu_stream>>>(
          q.data, k.data, v.data, out.data, mask_ptr, kpm_ptr, static_cast<int>(H),
          static_cast<int>(Nq), static_cast<int>(Nk), eff_scale, q.dtype, k.dtype, v.dtype,
          out.dtype, mask_dt, kpm_dt, ms);
    };
    if (D == 32)
      launch_tc(std::integral_constant<int, 32>{});
    else if (D == 64)
      launch_tc(std::integral_constant<int, 64>{});
    else if (D == 96)
      launch_tc(std::integral_constant<int, 96>{});
    else
      launch_tc(std::integral_constant<int, 128>{});
    CudaCheck(cudaGetLastError());
    return out;
  }

  const dim3 grid(static_cast<unsigned>((Nq + 3) / 4), static_cast<unsigned>(B * H), 1);
  const size_t smem_bytes = static_cast<size_t>(32) * static_cast<size_t>(D + 1) * sizeof(float);

  FlashAttentionKernel<<<grid, 128, smem_bytes, cu_stream>>>(
      q.data, k.data, v.data, out.data, mask_ptr, kpm_ptr, static_cast<int>(B),
      static_cast<int>(H), static_cast<int>(Nq), static_cast<int>(Nk), static_cast<int>(D),
      eff_scale, q.dtype, k.dtype, v.dtype, out.dtype, mask_dt, kpm_dt, ms, fp16_compute);
  CudaCheck(cudaGetLastError());
  return out;
}

}  // namespace geosun::nn