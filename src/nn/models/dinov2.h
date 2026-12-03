#pragma once

#include "nn/tensor.h"
#include "nn/weight_file.h"
#include <string>
#include <vector>

namespace geosun::nn::models {

/// Reusable DINOv2 ViT-L/14 backbone (24 blocks, 16 heads, embed_dim=1024, patch=14).
class DinoV2ViT {
 public:
  static constexpr int kEmbedDim = 1024;
  static constexpr int kNumHeads = 16;
  static constexpr int kHeadDim = 64;
  static constexpr int kDepth = 24;
  static constexpr int kPatchSize = 14;

  struct BlockWeights {
    OwnedTensor norm1_w, norm1_b;
    OwnedTensor qkv_w, qkv_b;
    OwnedTensor proj_w, proj_b;  // Pre-folded with ls1.gamma
    OwnedTensor norm2_w, norm2_b;
    OwnedTensor fc1_w, fc1_b;
    OwnedTensor fc2_w, fc2_b;    // Pre-folded with ls2.gamma
  };

  static DinoV2ViT Load(const WeightFile& wf, const std::string& prefix = "vit",
                        StreamHandle stream = {});

  /// Runs ViT-L/14 on NCHW F32 image `[B, 3, H, W]` matching the baked `pos_embed` grid.
  /// Optionally captures raw block outputs at 0-based `tap_blocks` and/or final normed spatial grid.
  void Forward(ActivationArena& arena, StreamHandle stream, NnTensor image,
               const std::vector<int>& tap_blocks, bool return_final_norm,
               std::vector<NnTensor>& out_taps, NnTensor* out_final_grid) const;

  /// Applies the ViT final LayerNorm (`norm_w_`, `norm_b_`, eps=1e-6) to `[B, S, D]`.
  NnTensor ApplyFinalNorm(ActivationArena& arena, StreamHandle stream, NnTensor x,
                          DType out_dtype = DType::F32) const;

 private:
  OwnedTensor patch_w_, patch_b_;
  OwnedTensor cls_token_;
  OwnedTensor pos_embed_;
  std::vector<BlockWeights> blocks_;
  OwnedTensor norm_w_, norm_b_;
};

}  // namespace geosun::nn::models
