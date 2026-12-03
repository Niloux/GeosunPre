#include "nn/ops.h"
#include "gpu/device_cuda.h"
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace geosun::nn {
namespace {

constexpr size_t kCublasLtWorkspaceBytes = 32ull << 20;

void CublasLtCheck(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(what) + " failed (cublasStatus_t=" +
                             std::to_string(static_cast<int>(status)) + ")");
  }
}

cudaDataType_t ToCudaDataType(DType dt) {
  if (dt == DType::F16)
    return CUDA_R_16F;
  if (dt == DType::F32)
    return CUDA_R_32F;
  throw std::runtime_error("Unsupported cuBLASLt dtype");
}

struct LtAlgoKey {
  int batch = 1;
  int m = 0;
  int n = 0;
  int k = 0;
  int64_t ldc = 0;
  int64_t stride_a = 0;
  int64_t stride_b = 0;
  int64_t stride_c = 0;
  int64_t stride_res = 0;
  int a_dt = 0;
  int b_dt = 0;
  int c_dt = 0;
  int bias_dt = 0;
  int epilogue = 0;
  uint8_t flags = 0;  // bit0: trans_a, bit1: trans_b, bit2: has_beta, bits3-6: align16

  bool operator==(const LtAlgoKey& o) const {
    return batch == o.batch && m == o.m && n == o.n && k == o.k && ldc == o.ldc &&
           stride_a == o.stride_a && stride_b == o.stride_b && stride_c == o.stride_c &&
           stride_res == o.stride_res && a_dt == o.a_dt && b_dt == o.b_dt && c_dt == o.c_dt &&
           bias_dt == o.bias_dt && epilogue == o.epilogue && flags == o.flags;
  }
};

struct LtAlgoKeyHash {
  size_t operator()(const LtAlgoKey& k) const {
    auto mix = [](size_t h, uint64_t v) {
      h ^= static_cast<size_t>(v) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
      return h;
    };
    size_t h = 0;
    h = mix(h, static_cast<uint64_t>(k.batch));
    h = mix(h, static_cast<uint64_t>(k.m));
    h = mix(h, static_cast<uint64_t>(k.n));
    h = mix(h, static_cast<uint64_t>(k.k));
    h = mix(h, static_cast<uint64_t>(k.ldc));
    h = mix(h, static_cast<uint64_t>(k.stride_a));
    h = mix(h, static_cast<uint64_t>(k.stride_b));
    h = mix(h, static_cast<uint64_t>(k.stride_c));
    h = mix(h, static_cast<uint64_t>(k.stride_res));
    h = mix(h, static_cast<uint64_t>((k.a_dt << 24) | (k.b_dt << 16) | (k.c_dt << 8) | k.bias_dt));
    h = mix(h, static_cast<uint64_t>((k.epilogue << 8) | k.flags));
    return h;
  }
};

struct CublasLtContext {
  cublasLtHandle_t handle = nullptr;
  void* workspace = nullptr;
  std::mutex mu;
  std::unordered_map<LtAlgoKey, cublasLtMatmulAlgo_t, LtAlgoKeyHash> algo_cache;

  static CublasLtContext& Instance() {
    static auto* ctx = new CublasLtContext();
    return *ctx;
  }

 private:
  CublasLtContext() {
    CublasLtCheck(cublasLtCreate(&handle), "cublasLtCreate");
    CudaCheck(cudaMalloc(&workspace, kCublasLtWorkspaceBytes));
  }
};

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

__device__ __forceinline__ void WriteScalarFromFloat(void* ptr, int64_t idx, float val, DType dt) {
  if (dt == DType::F16)
    static_cast<__half*>(ptr)[idx] = __float2half_rn(val);
  else
    static_cast<float*>(ptr)[idx] = val;
}

__global__ void GemmPostEpilogueKernel(void* __restrict__ C, const void* __restrict__ bias,
                                        const void* __restrict__ residual, int batch, int M, int N,
                                        int64_t stride_c, int64_t stride_res, int64_t ldc,
                                        DType c_dt, DType bias_dt, DType res_dt, bool row_bias,
                                        int act) {
  const int64_t per_batch = static_cast<int64_t>(M) * N;
  const int64_t total = static_cast<int64_t>(batch) * per_batch;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const int b = static_cast<int>(idx / per_batch);
  const int64_t rem = idx - static_cast<int64_t>(b) * per_batch;
  const int gm = static_cast<int>(rem / N);
  const int gn = static_cast<int>(rem - static_cast<int64_t>(gm) * N);

  const int64_t row_off = static_cast<int64_t>(gm) * ldc + gn;
  const int64_t c_idx = static_cast<int64_t>(b) * stride_c + row_off;
  float v = ReadScalarAsFloat(C, c_idx, c_dt);
  if (bias)
    v += ReadScalarAsFloat(bias, row_bias ? gm : gn, bias_dt);
  if (act != 0)
    v = ApplyActDevice(v, act);
  if (residual)
    v += ReadScalarAsFloat(residual, static_cast<int64_t>(b) * stride_res + row_off, res_dt);
  WriteScalarFromFloat(C, c_idx, v, c_dt);
}

__global__ void GemmAddResidualVec2F32Kernel(float* __restrict__ C,
                                             const float* __restrict__ residual, int64_t n2) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n2)
    return;
  const float2 c2 = reinterpret_cast<const float2*>(C)[idx];
  const float2 r2 = reinterpret_cast<const float2*>(residual)[idx];
  reinterpret_cast<float2*>(C)[idx] = make_float2(c2.x + r2.x, c2.y + r2.y);
}

__global__ void GemmAddResidualVec2F16Kernel(__half* __restrict__ C,
                                             const __half* __restrict__ residual, int64_t n2) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n2)
    return;
  const __half2 c2 = reinterpret_cast<const __half2*>(C)[idx];
  const __half2 r2 = reinterpret_cast<const __half2*>(residual)[idx];
  const float2 cf = __half22float2(c2);
  const float2 rf = __half22float2(r2);
  reinterpret_cast<__half2*>(C)[idx] = __floats2half2_rn(cf.x + rf.x, cf.y + rf.y);
}

bool TryRunCublasLt(cudaStream_t stream, const void* a_ptr, const void* b_ptr, void* c_ptr,
                    const void* bias_ptr, const void* res_ptr, int batch, int M, int N, int K,
                    int64_t stride_a, int64_t stride_b, int64_t stride_c, int64_t stride_res,
                    int64_t ldc, DType a_dt, DType b_dt, DType c_dt, DType bias_dt, DType res_dt,
                    bool trans_a, bool trans_b, float alpha, float beta,
                    cublasLtEpilogue_t epilogue) {
  auto& ctx = CublasLtContext::Instance();

  const cudaDataType_t lt_a_type = ToCudaDataType(b_dt);
  const cudaDataType_t lt_b_type = ToCudaDataType(a_dt);
  const cudaDataType_t lt_c_type = ToCudaDataType(res_ptr ? res_dt : c_dt);
  const cudaDataType_t lt_d_type = ToCudaDataType(c_dt);

  const cublasOperation_t op_a = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_b = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  const uint64_t lt_m = static_cast<uint64_t>(N);
  const uint64_t lt_n = static_cast<uint64_t>(M);

  const int64_t a_rows = trans_b ? K : N;
  const int64_t a_cols = trans_b ? N : K;
  const int64_t lda = a_rows;
  const int64_t b_rows = trans_a ? M : K;
  const int64_t b_cols = trans_a ? K : M;
  const int64_t ldb = b_rows;

  cublasLtMatmulDesc_t matmul_desc = nullptr;
  cublasLtMatrixLayout_t a_desc = nullptr;
  cublasLtMatrixLayout_t b_desc = nullptr;
  cublasLtMatrixLayout_t c_desc = nullptr;
  cublasLtMatrixLayout_t d_desc = nullptr;

  auto cleanup = [&]() {
    if (d_desc)
      cublasLtMatrixLayoutDestroy(d_desc);
    if (c_desc)
      cublasLtMatrixLayoutDestroy(c_desc);
    if (b_desc)
      cublasLtMatrixLayoutDestroy(b_desc);
    if (a_desc)
      cublasLtMatrixLayoutDestroy(a_desc);
    if (matmul_desc)
      cublasLtMatmulDescDestroy(matmul_desc);
  };

  try {
    CublasLtCheck(cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F),
                  "cublasLtMatmulDescCreate");
    CublasLtCheck(
        cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)),
        "set TRANSA");
    CublasLtCheck(
        cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)),
        "set TRANSB");
    if (epilogue != CUBLASLT_EPILOGUE_DEFAULT) {
      CublasLtCheck(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE,
                                                   &epilogue, sizeof(epilogue)),
                    "set EPILOGUE");
      if (bias_ptr) {
        const cudaDataType_t lt_bias_dt = ToCudaDataType(bias_dt);
        CublasLtCheck(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                                     &bias_ptr, sizeof(bias_ptr)),
                      "set BIAS_POINTER");
        CublasLtCheck(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                                                     &lt_bias_dt, sizeof(lt_bias_dt)),
                      "set BIAS_DATA_TYPE");
        if (batch > 1) {
          const int64_t zero_stride = 0;
          CublasLtCheck(
              cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE,
                                             &zero_stride, sizeof(zero_stride)),
              "set BIAS_BATCH_STRIDE");
        }
      }
    }

    CublasLtCheck(cublasLtMatrixLayoutCreate(&a_desc, lt_a_type, a_rows, a_cols, lda), "layout A");
    CublasLtCheck(cublasLtMatrixLayoutCreate(&b_desc, lt_b_type, b_rows, b_cols, ldb), "layout B");
    CublasLtCheck(cublasLtMatrixLayoutCreate(&c_desc, lt_c_type, lt_m, lt_n, ldc), "layout C");
    CublasLtCheck(cublasLtMatrixLayoutCreate(&d_desc, lt_d_type, lt_m, lt_n, ldc), "layout D");
    if (batch > 1) {
      const int32_t b32 = static_cast<int32_t>(batch);
      CublasLtCheck(cublasLtMatrixLayoutSetAttribute(a_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                     &b32, sizeof(b32)),
                    "A batch");
      CublasLtCheck(
          cublasLtMatrixLayoutSetAttribute(a_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                           &stride_b, sizeof(stride_b)),
          "A stride");
      CublasLtCheck(cublasLtMatrixLayoutSetAttribute(b_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                     &b32, sizeof(b32)),
                    "B batch");
      CublasLtCheck(
          cublasLtMatrixLayoutSetAttribute(b_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                           &stride_a, sizeof(stride_a)),
          "B stride");
      CublasLtCheck(cublasLtMatrixLayoutSetAttribute(c_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                     &b32, sizeof(b32)),
                    "C batch");
      const int64_t eff_res_stride = res_ptr ? stride_res : stride_c;
      CublasLtCheck(
          cublasLtMatrixLayoutSetAttribute(c_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                           &eff_res_stride, sizeof(eff_res_stride)),
          "C stride");
      CublasLtCheck(cublasLtMatrixLayoutSetAttribute(d_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                     &b32, sizeof(b32)),
                    "D batch");
      CublasLtCheck(
          cublasLtMatrixLayoutSetAttribute(d_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                           &stride_c, sizeof(stride_c)),
          "D stride");
    }

    const uint8_t align_bits =
        static_cast<uint8_t>((((reinterpret_cast<uintptr_t>(a_ptr) & 15) == 0) ? 8 : 0) |
                             (((reinterpret_cast<uintptr_t>(b_ptr) & 15) == 0) ? 16 : 0) |
                             (((reinterpret_cast<uintptr_t>(c_ptr) & 15) == 0) ? 32 : 0) |
                             (((reinterpret_cast<uintptr_t>(res_ptr ? res_ptr : c_ptr) & 15) == 0)
                                  ? 64
                                  : 0));
    const LtAlgoKey key{
        batch,
        M,
        N,
        K,
        ldc,
        stride_a,
        stride_b,
        stride_c,
        res_ptr ? stride_res : 0,
        static_cast<int>(a_dt),
        static_cast<int>(b_dt),
        static_cast<int>(c_dt),
        bias_ptr ? static_cast<int>(bias_dt) : -1,
        static_cast<int>(epilogue),
        static_cast<uint8_t>((trans_a ? 1 : 0) | (trans_b ? 2 : 0) | (beta != 0.0f ? 4 : 0) |
                             align_bits),
    };

    cublasLtMatmulAlgo_t algo{};
    bool found = false;
    {
      std::lock_guard<std::mutex> lock(ctx.mu);
      const auto it = ctx.algo_cache.find(key);
      if (it != ctx.algo_cache.end()) {
        algo = it->second;
        found = true;
      }
    }

    if (!found) {
      cublasLtMatmulPreference_t pref = nullptr;
      CublasLtCheck(cublasLtMatmulPreferenceCreate(&pref), "cublasLtMatmulPreferenceCreate");
      const size_t max_ws = kCublasLtWorkspaceBytes;
      cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws,
                                           sizeof(max_ws));
      cublasLtMatmulHeuristicResult_t heur[1] = {};
      int returned = 0;
      const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
          ctx.handle, matmul_desc, a_desc, b_desc, c_desc, d_desc, pref, 1, heur, &returned);
      cublasLtMatmulPreferenceDestroy(pref);
      if (hs != CUBLAS_STATUS_SUCCESS || returned == 0) {
        cleanup();
        return false;
      }
      algo = heur[0].algo;
      std::lock_guard<std::mutex> lock(ctx.mu);
      ctx.algo_cache.emplace(key, algo);
    }

    const void* c_in = res_ptr ? res_ptr : c_ptr;
    const cublasStatus_t ms = cublasLtMatmul(ctx.handle, matmul_desc, &alpha, b_ptr, a_desc, a_ptr,
                                             b_desc, &beta, c_in, c_desc, c_ptr, d_desc, &algo,
                                             ctx.workspace, kCublasLtWorkspaceBytes, stream);
    cleanup();
    return ms == CUBLAS_STATUS_SUCCESS;
  } catch (...) {
    cleanup();
    throw;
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

  const bool epilogue_eligible =
      !row_bias && (act == Activation::None || act == Activation::Relu || act == Activation::GeluTanh) &&
      (!res_ptr || (act == Activation::None && res_dt == c_dt));

  bool fused_done = false;
  if (epilogue_eligible) {
    cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_DEFAULT;
    if (act == Activation::Relu)
      epi = bias_ptr ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_RELU;
    else if (act == Activation::GeluTanh)
      epi = bias_ptr ? CUBLASLT_EPILOGUE_GELU_BIAS : CUBLASLT_EPILOGUE_GELU;
    else
      epi = bias_ptr ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;

    const float beta = res_ptr ? 1.0f : 0.0f;
    fused_done = TryRunCublasLt(stream, a_ptr, b_ptr, c_ptr, bias_ptr, res_ptr, batch, M, N, K,
                                stride_a, stride_b, stride_c, stride_res, ldc, a_dt, b_dt, c_dt,
                                bias_dt, res_dt, trans_a, trans_b, alpha, beta, epi);
  }

  if (fused_done)
    return;

  if (!TryRunCublasLt(stream, a_ptr, b_ptr, c_ptr, nullptr, nullptr, batch, M, N, K, stride_a,
                      stride_b, stride_c, 0, ldc, a_dt, b_dt, c_dt, DType::F32, c_dt, trans_a,
                      trans_b, alpha, 0.0f, CUBLASLT_EPILOGUE_DEFAULT)) {
    throw std::runtime_error("cublasLtMatmul failed for requested GEMM configuration");
  }

  if (!bias_ptr && act_code == 0 && !res_ptr)
    return;

  // Fast vectorized residual add when residual matches contiguous output buffer.
  if (!bias_ptr && act_code == 0 && res_ptr && res_dt == c_dt && ldc == N &&
      (batch == 1 || (stride_c == static_cast<int64_t>(M) * N && stride_res == stride_c))) {
    const int64_t n = static_cast<int64_t>(batch) * M * N;
    if ((n & 1) == 0 && ((reinterpret_cast<uintptr_t>(c_ptr) & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(res_ptr) & 7) == 0)) {
      const int64_t n2 = n >> 1;
      if (c_dt == DType::F32) {
        GemmAddResidualVec2F32Kernel<<<static_cast<unsigned>((n2 + 255) / 256), 256, 0, stream>>>(
            static_cast<float*>(c_ptr), static_cast<const float*>(res_ptr), n2);
      } else {
        GemmAddResidualVec2F16Kernel<<<static_cast<unsigned>((n2 + 255) / 256), 256, 0, stream>>>(
            static_cast<__half*>(c_ptr), static_cast<const __half*>(res_ptr), n2);
      }
      CudaCheck(cudaGetLastError());
      return;
    }
  }

  const int64_t total = static_cast<int64_t>(batch) * M * N;
  GemmPostEpilogueKernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
      c_ptr, bias_ptr, res_ptr, batch, M, N, stride_c, stride_res, ldc, c_dt, bias_dt, res_dt,
      row_bias, act_code);
  CudaCheck(cudaGetLastError());
}

void RunGemmInto(ActivationArena& arena, StreamHandle stream, NnTensor a, NnTensor b, bool trans_a,
                 bool trans_b, const NnTensor* bias, Activation act, const NnTensor* residual,
                 NnTensor out, float alpha) {
  if (a.Rank() < 2 || b.Rank() != 2)
    throw std::runtime_error("Gemm expects rank >= 2 for A and rank == 2 for B");
  if ((a.dtype != DType::F32 && a.dtype != DType::F16) ||
      (b.dtype != DType::F32 && b.dtype != DType::F16))
    throw std::runtime_error("Gemm expects F32 or F16 operands");
  if (out.dtype != DType::F32 && out.dtype != DType::F16)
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

  std::vector<int64_t> expected_shape = a.shape;
  expected_shape[static_cast<size_t>(r - 2)] = M_local;
  expected_shape[static_cast<size_t>(r - 1)] = N;
  if (out.shape != expected_shape)
    throw std::runtime_error("Gemm output shape mismatch");

  if (bias) {
    if (bias->Numel() != static_cast<size_t>(N))
      throw std::runtime_error("Gemm bias size mismatch with N");
    if (bias->dtype != DType::F32 && bias->dtype != DType::F16)
      throw std::runtime_error("Gemm bias must be F32 or F16");
  }
  if (residual) {
    if (residual->shape != expected_shape)
      throw std::runtime_error("Gemm residual shape mismatch");
    if (residual->dtype != DType::F32 && residual->dtype != DType::F16)
      throw std::runtime_error("Gemm residual must be F32 or F16");
  }

  if (out.Empty())
    return;

  int64_t leading = 1;
  for (int i = 0; i < r - 2; ++i)
    leading *= a.shape[static_cast<size_t>(i)];

  const void* bias_ptr = bias ? bias->data : nullptr;
  const DType bias_dt = bias ? bias->dtype : DType::F32;
  const void* res_ptr = residual ? residual->data : nullptr;
  const DType res_dt = residual ? residual->dtype : DType::F32;

  ArenaScope cast_scope(arena);
  NnTensor a_eff = a;
  NnTensor b_eff = b;
  if (a_eff.dtype != b_eff.dtype) {
    if (a_eff.dtype == DType::F32)
      a_eff = Cast(arena, stream, a_eff, DType::F16);
    else
      b_eff = Cast(arena, stream, b_eff, DType::F16);
  }

  // cublasLt does not natively support F32xF32 -> F16; compute into F32 scratch and cast.
  const bool need_f32_tmp =
      (a_eff.dtype == DType::F32 && b_eff.dtype == DType::F32 && out.dtype == DType::F16);
  NnTensor c_target = need_f32_tmp ? arena.Allocate(out.shape, DType::F32) : out;

  if (!trans_a) {
    const int64_t M_total = leading * M_local;
    LaunchBatchedGemm(stream, a_eff.data, b_eff.data, c_target.data, bias_ptr, res_ptr, 1,
                      static_cast<int>(M_total), static_cast<int>(N), static_cast<int>(K_a), 0, 0,
                      0, 0, N, a_eff.dtype, b_eff.dtype, c_target.dtype, bias_dt, res_dt, false,
                      trans_b, false, alpha, act);
  } else {
    const int64_t stride_a = M_local * K_a;
    const int64_t stride_c = M_local * N;
    LaunchBatchedGemm(stream, a_eff.data, b_eff.data, c_target.data, bias_ptr, res_ptr,
                      static_cast<int>(leading), static_cast<int>(M_local), static_cast<int>(N),
                      static_cast<int>(K_a), stride_a, 0, stride_c, stride_c, N, a_eff.dtype,
                      b_eff.dtype, c_target.dtype, bias_dt, res_dt, true, trans_b, false, alpha,
                      act);
  }
  if (need_f32_tmp)
    CastInto(stream, c_target, out);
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
  if (out_dtype != DType::F32 && out_dtype != DType::F16)
    throw std::runtime_error("Gemm output dtype must be F32 or F16");
  const int r = a.Rank();
  std::vector<int64_t> out_shape = a.shape;
  out_shape[static_cast<size_t>(r - 2)] =
      trans_a ? a.shape[static_cast<size_t>(r - 1)] : a.shape[static_cast<size_t>(r - 2)];
  out_shape[static_cast<size_t>(r - 1)] = trans_b ? b.shape[0] : b.shape[1];
  NnTensor out = arena.Allocate(out_shape, out_dtype);
  RunGemmInto(arena, stream, std::move(a), std::move(b), trans_a, trans_b, bias, act, residual, out,
              alpha);
  return out;
}

NnTensor Linear(ActivationArena& arena, StreamHandle stream, NnTensor x, NnTensor weight,
                const NnTensor* bias, Activation act, const NnTensor* residual, DType out_dtype) {
  return Gemm(arena, stream, std::move(x), std::move(weight), false, true, bias, act, residual,
              out_dtype, 1.0f);
}

void LinearInto(ActivationArena& arena, StreamHandle stream, NnTensor x, NnTensor weight,
                const NnTensor* bias, Activation act, const NnTensor* residual, NnTensor out) {
  RunGemmInto(arena, stream, std::move(x), std::move(weight), false, true, bias, act, residual, out,
              1.0f);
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

  ArenaScope scope(arena);
  NnTensor a_eff = a;
  NnTensor b_eff = b;
  if (a_eff.dtype != b_eff.dtype) {
    if (a_eff.dtype == DType::F32)
      a_eff = Cast(arena, stream, a_eff, DType::F16);
    else
      b_eff = Cast(arena, stream, b_eff, DType::F16);
  }
  const bool need_f32_tmp =
      (a_eff.dtype == DType::F32 && b_eff.dtype == DType::F32 && out_dtype == DType::F16);
  NnTensor c_target = need_f32_tmp ? arena.Allocate({B, M, N}, DType::F32) : out;

  LaunchBatchedGemm(stream, a_eff.data, b_eff.data, c_target.data, nullptr, nullptr,
                    static_cast<int>(B), static_cast<int>(M), static_cast<int>(N),
                    static_cast<int>(K_a), M * K_a, K_b * N, M * N, 0, N, a_eff.dtype, b_eff.dtype,
                    c_target.dtype, DType::F32, DType::F32, trans_a, trans_b, false, alpha,
                    Activation::None);
  if (need_f32_tmp)
    CastInto(stream, c_target, out);
  return out;
}

}  // namespace geosun::nn
