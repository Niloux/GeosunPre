#pragma once

#include "gpu/device.h"
#include "nn/tensor.h"
#include <vector>

namespace geosun::nn {

enum class Activation : int {
  None = 0,
  Relu = 1,
  GeluErf = 2,
  GeluTanh = 3,
  Silu = 4,
  Sigmoid = 5,
  Exp = 6,
};

enum class PadMode : int {
  Zeros = 0,
  Replicate = 1,
};

enum class ResizeMode : int {
  Nearest = 0,
  Bilinear = 1,
  Bicubic = 2,
};

struct Conv2dConfig {
  int stride_h = 1;
  int stride_w = 1;
  int pad_h = 0;
  int pad_w = 0;
  int dilation_h = 1;
  int dilation_w = 1;
  int groups = 1;
  PadMode pad_mode = PadMode::Zeros;
  Activation act = Activation::None;
};

// --- Matrix multiplication (gemm.cu) ---

/// C = alpha * op(A) @ op(B) [+ bias] [+ activation] [+ residual].
/// Supports F32xF32, F16xF16 (sm_80+ mma.sync), and F32xF16/F16xF32 (mixed Tensor Core).
/// Leading dimensions of `a` ([..., M, K]) are preserved when `b` is 2D.
NnTensor Gemm(ActivationArena& arena, StreamHandle stream, NnTensor a, NnTensor b, bool trans_a,
              bool trans_b, const NnTensor* bias = nullptr, Activation act = Activation::None,
              const NnTensor* residual = nullptr, DType out_dtype = DType::F32,
              float alpha = 1.0f);

/// y = x @ weight^T [+ bias] [+ activation] [+ residual].
NnTensor Linear(ActivationArena& arena, StreamHandle stream, NnTensor x, NnTensor weight,
                const NnTensor* bias = nullptr, Activation act = Activation::None,
                const NnTensor* residual = nullptr, DType out_dtype = DType::F32);

/// In-place output variant of `Linear` writing directly into pre-allocated `out`.
void LinearInto(ActivationArena& arena, StreamHandle stream, NnTensor x, NnTensor weight,
                const NnTensor* bias, Activation act, const NnTensor* residual, NnTensor out);

/// Batched matrix multiply: [B, M, K] x [B, K, N] (with optional trans_a / trans_b).
NnTensor Bmm(ActivationArena& arena, StreamHandle stream, NnTensor a, NnTensor b, bool trans_a,
             bool trans_b, float alpha = 1.0f, DType out_dtype = DType::F32);

/// Low-level strided batched GEMM writing directly to `c_ptr` (row stride `ldc` >= N).
/// Supports F32/F16 operands, optional bias (`row_bias=true` indexes by row, else by col),
/// activation, residual (matching `c_dt` when `res_dt`), and custom batch strides.
void GemmIntoStrided(StreamHandle stream, const void* a_ptr, DType a_dt, const void* b_ptr,
                     DType b_dt, void* c_ptr, DType c_dt, const void* bias_ptr, DType bias_dt,
                     const void* res_ptr, DType res_dt, int batch, int64_t M, int64_t N,
                     int64_t K, int64_t stride_a, int64_t stride_b, int64_t stride_c,
                     int64_t stride_res, int64_t ldc, bool trans_a, bool trans_b, bool row_bias,
                     float alpha, Activation act);

// --- FlashAttention (attention.cu) ---

/// Online-softmax scaled dot-product attention over [B, H, Nq, D] x [B, H, Nk, D].
/// Supports D <= 256, optional additive `attn_mask` broadcastable to [B, H, Nq, Nk],
/// optional `key_padding_mask` [B, Nk] (>0 valid, <=0 masked), and optional fp16 compute.
NnTensor Attention(ActivationArena& arena, StreamHandle stream, NnTensor q, NnTensor k, NnTensor v,
                   const NnTensor* attn_mask = nullptr,
                   const NnTensor* key_padding_mask = nullptr, float scale = 0.0f,
                   bool fp16_compute = false);

/// Unmasked self-attention on F16 [B, S, 3*H*64] packed projections. Produces F16 [B, S, H*64].
NnTensor SelfAttentionPackedQkv(ActivationArena& arena, StreamHandle stream, NnTensor qkv,
                                int num_heads);

// --- Convolution & Pooling (conv.cu) ---

/// NCHW 2D convolution via fast 1x1 GEMM or bounded-memory chunked im2col + GEMM.
NnTensor Conv2d(ActivationArena& arena, StreamHandle stream, NnTensor input, NnTensor weight,
                const NnTensor* bias, const Conv2dConfig& cfg, DType out_dtype = DType::F32);

/// NCHW 2D transposed convolution (weight layout [Cin, Cout, Kh, Kw]).
NnTensor ConvTranspose2d(ActivationArena& arena, StreamHandle stream, NnTensor input,
                         NnTensor weight, const NnTensor* bias, int stride_h, int stride_w,
                         int pad_h = 0, int pad_w = 0, int output_pad_h = 0,
                         int output_pad_w = 0, Activation act = Activation::None,
                         DType out_dtype = DType::F32);

/// NCHW 2D max pooling with -FLT_MAX boundary padding.
NnTensor MaxPool2d(ActivationArena& arena, StreamHandle stream, NnTensor input, int kernel_h,
                   int kernel_w, int stride_h, int stride_w, int pad_h = 0, int pad_w = 0);

/// NHWC 3x3 convolution with stride one and one-pixel replicated borders. Input and weights
/// [3, 3, Cout, Cin] are F16 (Cin multiple of 64, Cout multiple of 32). `out` can be F16 or F32;
/// `accumulate` adds to its existing F32 values after bias and activation.
void Conv3x3ReplicateNhwc(StreamHandle stream, NnTensor input, NnTensor weight, NnTensor bias,
                          NnTensor out, Activation act, bool accumulate = false);

/// Rearranges F16 projections [B, H, W, 4*C] from a non-overlapping transposed convolution
/// into [B, 2*H, 2*W, C], with the same F32 bias applied to each of the four subpixels.
NnTensor Shuffle2x2BiasNhwc(ActivationArena& arena, StreamHandle stream, NnTensor projected,
                            NnTensor bias);

// --- Elementwise, Normalization, Spatial & Matching (elementwise.cu) ---

NnTensor Cast(ActivationArena& arena, StreamHandle stream, NnTensor x, DType dst_dtype);
void CastInto(StreamHandle stream, NnTensor src, NnTensor dst);

NnTensor Add(ActivationArena& arena, StreamHandle stream, NnTensor a, NnTensor b);
void AddInPlace(StreamHandle stream, NnTensor dst, NnTensor src);
NnTensor Mul(ActivationArena& arena, StreamHandle stream, NnTensor a, NnTensor b);
NnTensor ScaleBias(ActivationArena& arena, StreamHandle stream, NnTensor x, float scale, float bias);
NnTensor ApplyActivation(ActivationArena& arena, StreamHandle stream, NnTensor x, Activation act);
NnTensor ApplyActivation(ActivationArena& arena, StreamHandle stream, NnTensor x, Activation act,
                         DType out_dtype);

NnTensor LayerNorm(ActivationArena& arena, StreamHandle stream, NnTensor x, const NnTensor* weight,
                   const NnTensor* bias, float eps = 1e-5f, const NnTensor* residual = nullptr,
                   DType out_dtype = DType::F32, Activation act = Activation::None);
NnTensor LayerNorm2d(ActivationArena& arena, StreamHandle stream, NnTensor x, NnTensor weight,
                     NnTensor bias, float eps = 1e-6f);
NnTensor GroupNorm(ActivationArena& arena, StreamHandle stream, NnTensor x, const NnTensor* weight,
                   const NnTensor* bias, int num_groups, float eps = 1e-5f);
NnTensor Softmax(ActivationArena& arena, StreamHandle stream, NnTensor x);

NnTensor Permute(ActivationArena& arena, StreamHandle stream, NnTensor x,
                 const std::vector<int>& order);
NnTensor Concat(ActivationArena& arena, StreamHandle stream, const std::vector<NnTensor>& inputs,
                int axis);

/// NCHW spatial resize; Bicubic uses PyTorch Keys cubic (a = -0.75f).
NnTensor Resize2d(ActivationArena& arena, StreamHandle stream, NnTensor x, int out_h, int out_w,
                  ResizeMode mode, bool align_corners = false);

/// NHWC bilinear resize with half-pixel centers, optionally converting dtype on write.
NnTensor ResizeBilinearNhwc(ActivationArena& arena, StreamHandle stream, NnTensor x, int out_h,
                            int out_w, DType out_dtype);

/// NCHW bilinear zero-padded grid sampling matching PyTorch F.grid_sample.
NnTensor GridSample2d(ActivationArena& arena, StreamHandle stream, NnTensor input, NnTensor grid,
                      bool align_corners = false);

/// Interleaved-pair rotary position embedding on [B, H, S, D] with cos/sin [B|1, 1, S, D].
NnTensor ApplyRopePaired(ActivationArena& arena, StreamHandle stream, NnTensor x, NnTensor cos_buf,
                         NnTensor sin_buf);

/// Given projected angles `proj` [B, S, F] (F32/F16), outputs `out_cos` and `out_sin`
/// of shape [B, 1, S, 2*F] (F32) with out[..., 2*i] = out[..., 2*i+1] = cos/sin(proj[..., i]).
void CosSinInterleave(ActivationArena& arena, StreamHandle stream, NnTensor proj,
                      NnTensor& out_cos, NnTensor& out_sin);

/// Fused QKV unpack [B, S, 3 * H * Dh] -> three [B, H, S, Dh] tensors of `qkv.dtype`,
/// optionally applying interleaved-pair RoPE to Q and K when `cos_buf` / `sin_buf` are non-null.
void SplitQkv(ActivationArena& arena, StreamHandle stream, NnTensor qkv, int64_t num_heads,
              int64_t head_dim, const NnTensor* cos_buf, const NnTensor* sin_buf,
              NnTensor& out_q, NnTensor& out_k, NnTensor& out_v);

/// Fused head merge [B, H, S, Dh] -> [B, S, H * Dh] preserving dtype.
NnTensor MergeHeads(ActivationArena& arena, StreamHandle stream, NnTensor ctx);

/// LoMa dual-softmax + mutual-argmax matcher over similarity [B, Na, Nb].
void DualSoftmaxMatch(ActivationArena& arena, StreamHandle stream, NnTensor similarity,
                      const NnTensor* mask_a, const NnTensor* mask_b, float min_confidence,
                      NnTensor& out_matches_i32, NnTensor& out_confidence_f32);

/// Descending top-k along rows of 2D F32 tensor [R, C] -> [R, k] values and I32 indices.
void TopKRows(ActivationArena& arena, StreamHandle stream, NnTensor scores, int k,
              NnTensor& out_values_f32, NnTensor& out_indices_i32);

/// MoGe-2 exp point remap on [..., 3] F32: z = exp(p.z); out = (p.x * z, p.y * z, z).
NnTensor RemapPointsExp(ActivationArena& arena, StreamHandle stream, NnTensor points_nhwc);

/// L2 normalization along the last dimension of F32 tensor [..., D]: x / max(||x||_2, eps).
NnTensor L2NormalizeLastDim(ActivationArena& arena, StreamHandle stream, NnTensor x,
                            float eps = 1e-12f);

/// Elementwise clamp of F32 tensor `x` to [lo, hi].
NnTensor Clamp(ActivationArena& arena, StreamHandle stream, NnTensor x, float lo, float hi);

/// Gather rows `[b, indices[b, k], :]` from F32 `[B, N, D]` using I32 `[B, K]` -> `[B, K, D]`.
NnTensor GatherRows(ActivationArena& arena, StreamHandle stream, NnTensor src,
                    NnTensor indices_i32);

/// SAM 3 4D box sinusoidal position embedding: `[B, Q, 4]` (cx, cy, w, h) -> `[B, Q, 512]`
/// formatted as [pos_y, pos_x, pos_w, pos_h] matching `gen_sineembed_for_position`.
NnTensor GenSineEmbedBox4(ActivationArena& arena, StreamHandle stream, NnTensor boxes);

/// SAM 3 log-scaled box relative position deltas for `[B, Q, 4]` ->
/// `out_dx` `[B, Q, W, 2]` and `out_dy` `[B, Q, H, 2]`.
void BuildBoxRpbDeltas(ActivationArena& arena, StreamHandle stream, NnTensor boxes, int H, int W,
                       NnTensor& out_dx, NnTensor& out_dy);

/// SAM 3 box RPB attention mask assembly from `rpb_x` `[B, Q, W, Hh]` and `rpb_y` `[B, Q, H, Hh]`
/// -> `[B, Hh, Q + (prepend_zero_row ? 1 : 0), H * W]`.
NnTensor AssembleBoxRpbMask(ActivationArena& arena, StreamHandle stream, NnTensor rpb_x,
                            NnTensor rpb_y, bool prepend_zero_row);

/// SAM 3 iterative box refinement: `sigmoid(inverse_sigmoid(ref_boxes, eps) + delta)`.
NnTensor RefineBoxesInverseSigmoid(ActivationArena& arena, StreamHandle stream, NnTensor ref_boxes,
                                   NnTensor delta, float eps = 1e-3f);

}  // namespace geosun::nn
