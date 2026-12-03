#include "nn/models/dinov2.h"
#include "nn/ops.h"
#include <algorithm>
#include <stdexcept>

namespace geosun::nn::models {

DinoV2ViT DinoV2ViT::Load(const WeightFile& wf, const std::string& prefix, StreamHandle stream) {
  DinoV2ViT vit;
  vit.patch_w_ = wf.Load(prefix + ".patch.w", stream);
  vit.patch_b_ = wf.Load(prefix + ".patch.b", stream);
  vit.cls_token_ = wf.Load(prefix + ".cls_token", stream);
  vit.pos_embed_ = wf.Load(prefix + ".pos_embed", stream);
  vit.blocks_.resize(kDepth);
  for (int i = 0; i < kDepth; ++i) {
    const std::string bp = prefix + ".b." + std::to_string(i);
    auto& b = vit.blocks_[static_cast<size_t>(i)];
    b.norm1_w = wf.Load(bp + ".norm1.w", stream);
    b.norm1_b = wf.Load(bp + ".norm1.b", stream);
    b.qkv_w = wf.Load(bp + ".qkv.w", stream);
    b.qkv_b = wf.Load(bp + ".qkv.b", stream);
    b.proj_w = wf.Load(bp + ".proj.w", stream);
    b.proj_b = wf.Load(bp + ".proj.b", stream);
    b.norm2_w = wf.Load(bp + ".norm2.w", stream);
    b.norm2_b = wf.Load(bp + ".norm2.b", stream);
    b.fc1_w = wf.Load(bp + ".fc1.w", stream);
    b.fc1_b = wf.Load(bp + ".fc1.b", stream);
    b.fc2_w = wf.Load(bp + ".fc2.w", stream);
    b.fc2_b = wf.Load(bp + ".fc2.b", stream);
  }
  vit.norm_w_ = wf.Load(prefix + ".norm.w", stream);
  vit.norm_b_ = wf.Load(prefix + ".norm.b", stream);
  return vit;
}

void DinoV2ViT::Forward(ActivationArena& arena, StreamHandle stream, NnTensor image,
                        const std::vector<int>& tap_blocks, bool return_final_norm,
                        std::vector<NnTensor>& out_taps, NnTensor* out_final_grid) const {
  if (image.Rank() != 4 || image.shape[1] != 3)
    throw std::runtime_error("DinoV2ViT expects [B, 3, H, W] input");
  const int64_t B = image.shape[0];
  const int64_t H = image.shape[2];
  const int64_t W = image.shape[3];
  if (H % kPatchSize != 0 || W % kPatchSize != 0)
    throw std::runtime_error("DinoV2ViT input dimensions must be divisible by 14");

  const int64_t Gh = H / kPatchSize;
  const int64_t Gw = W / kPatchSize;
  const int64_t Np = Gh * Gw;
  const int64_t S = 1 + Np;
  if (pos_embed_.shape.size() != 3 || pos_embed_.shape[1] != S)
    throw std::runtime_error("DinoV2ViT input size does not match baked pos_embed");

  out_taps.clear();
  NnTensor x_cur = arena.Allocate({B, S, kEmbedDim}, DType::F32);
  {
    ArenaScope scope(arena);
    const Conv2dConfig patch_cfg{kPatchSize, kPatchSize, 0, 0, 1, 1, 1, PadMode::Zeros,
                                 Activation::None};
    const NnTensor pb = patch_b_.Tensor();
    NnTensor grid = Conv2d(arena, stream, image, patch_w_.Tensor(), &pb, patch_cfg, DType::F32);
    NnTensor patches = Permute(arena, stream, grid.View({B, kEmbedDim, Np}), {0, 2, 1});

    NnTensor cls_b = cls_token_.Tensor();
    if (B > 1) {
      cls_b = arena.Allocate({B, 1, kEmbedDim}, DType::F32);
      const size_t row_bytes = static_cast<size_t>(kEmbedDim) * sizeof(float);
      for (int64_t b = 0; b < B; ++b) {
        CopyD2DAsync(static_cast<uint8_t*>(cls_b.data) + static_cast<size_t>(b) * row_bytes,
                     cls_token_.buffer->data, row_bytes, stream);
      }
    }
    NnTensor tokens = Concat(arena, stream, {cls_b, patches}, 1);
    NnTensor x_init = Add(arena, stream, tokens, pos_embed_.Tensor());
    CopyD2DAsync(x_cur.data, x_init.data, x_cur.Bytes(), stream);
  }

  for (int i = 0; i < kDepth; ++i) {
    {
      ArenaScope block_scope(arena);
      const auto& blk = blocks_[static_cast<size_t>(i)];

      const NnTensor n1_w = blk.norm1_w.Tensor();
      const NnTensor n1_b = blk.norm1_b.Tensor();
      const NnTensor h1 =
          LayerNorm(arena, stream, x_cur, &n1_w, &n1_b, 1e-6f, nullptr, DType::F16);

      const NnTensor qkv_b = blk.qkv_b.Tensor();
      const NnTensor qkv = Linear(arena, stream, h1, blk.qkv_w.Tensor(), &qkv_b, Activation::None,
                                  nullptr, DType::F16);
      NnTensor q, k, v;
      SplitQkv(arena, stream, qkv, kNumHeads, kHeadDim, nullptr, nullptr, q, k, v);

      const NnTensor ctx =
          Attention(arena, stream, q, k, v, nullptr, nullptr, 0.0f, /*fp16_compute=*/true);
      const NnTensor ctx_flat = MergeHeads(arena, stream, ctx);

      const NnTensor proj_b = blk.proj_b.Tensor();
      const NnTensor x_mid = Linear(arena, stream, ctx_flat, blk.proj_w.Tensor(), &proj_b,
                                    Activation::None, &x_cur, DType::F32);

      const NnTensor n2_w = blk.norm2_w.Tensor();
      const NnTensor n2_b = blk.norm2_b.Tensor();
      const NnTensor h2 =
          LayerNorm(arena, stream, x_mid, &n2_w, &n2_b, 1e-6f, nullptr, DType::F16);

      const NnTensor fc1_b = blk.fc1_b.Tensor();
      const NnTensor mlp = Linear(arena, stream, h2, blk.fc1_w.Tensor(), &fc1_b,
                                  Activation::GeluErf, nullptr, DType::F16);

      const NnTensor fc2_b = blk.fc2_b.Tensor();
      const NnTensor x_next = Linear(arena, stream, mlp, blk.fc2_w.Tensor(), &fc2_b,
                                     Activation::None, &x_mid, DType::F32);
      CopyD2DAsync(x_cur.data, x_next.data, x_cur.Bytes(), stream);
    }

    if (std::find(tap_blocks.begin(), tap_blocks.end(), i) != tap_blocks.end()) {
      NnTensor tap = arena.Allocate({B, S, kEmbedDim}, DType::F32);
      CopyD2DAsync(tap.data, x_cur.data, tap.Bytes(), stream);
      out_taps.push_back(tap);
    }
  }

  if (return_final_norm && out_final_grid) {
    NnTensor nw = norm_w_.Tensor();
    NnTensor nb = norm_b_.Tensor();
    NnTensor x_norm = LayerNorm(arena, stream, x_cur, &nw, &nb, 1e-6f, nullptr, DType::F16);
    NnTensor patch_tokens;
    if (B == 1) {
      patch_tokens = x_norm.View({S, kEmbedDim}).Slice0(1, Np).View({1, Np, kEmbedDim});
    } else {
      patch_tokens = arena.Allocate({B, Np, kEmbedDim}, DType::F16);
      const size_t patch_bytes = static_cast<size_t>(Np * kEmbedDim) * DTypeBytes(DType::F16);
      for (int64_t b = 0; b < B; ++b) {
        NnTensor src_b = x_norm.Slice0(b, 1).View({S, kEmbedDim}).Slice0(1, Np);
        CopyD2DAsync(static_cast<uint8_t*>(patch_tokens.data) + static_cast<size_t>(b) * patch_bytes,
                     src_b.data, patch_bytes, stream);
      }
    }
    *out_final_grid =
        Permute(arena, stream, patch_tokens, {0, 2, 1}).View({B, kEmbedDim, Gh, Gw});
  }
}

NnTensor DinoV2ViT::ApplyFinalNorm(ActivationArena& arena, StreamHandle stream, NnTensor x,
                                   DType out_dtype) const {
  const NnTensor nw = norm_w_.Tensor();
  const NnTensor nb = norm_b_.Tensor();
  return LayerNorm(arena, stream, x, &nw, &nb, 1e-6f, nullptr, out_dtype);
}

}  // namespace geosun::nn::models
