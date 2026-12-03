#pragma once

#include "nn/tensor.h"
#include "nn/weight_file.h"
#include <vector>

namespace geosun::nn::models {

/// LoMaB 9-layer LightGlue-style feature matcher (with dynamic keypoint counts & optional masks).
class LoMaMatcher {
 public:
  static constexpr int kEmbedDim = 256;
  static constexpr int kNumHeads = 4;
  static constexpr int kHeadDim = 64;
  static constexpr int kNumLayers = 9;
  static constexpr float kMinConfidence = 0.1f;

  struct SelfBlockWeights {
    OwnedTensor qkv_w, qkv_b;
    OwnedTensor out_w, out_b;
    OwnedTensor ffn0_w, ffn0_b;
    OwnedTensor ffn_ln_w, ffn_ln_b;
    OwnedTensor ffn1_w, ffn1_b;
  };

  struct CrossBlockWeights {
    OwnedTensor qk_w, qk_b;
    OwnedTensor v_w, v_b;
    OwnedTensor out_w, out_b;
    OwnedTensor ffn0_w, ffn0_b;
    OwnedTensor ffn_ln_w, ffn_ln_b;
    OwnedTensor ffn1_w, ffn1_b;
  };

  struct LayerWeights {
    SelfBlockWeights self_attn;
    CrossBlockWeights cross_attn;
  };

  static LoMaMatcher Load(const fs::path& gsw_path, StreamHandle stream = {});

  /// Inputs: ka [B, Na, 2], kb [B, Nb, 2], da [B, Na, 256], db [B, Nb, 256],
  /// optional mask_a [B, Na], mask_b [B, Nb].
  /// Outputs: `out_matches_i32` [B, Na] (I32), `out_confidence_f32` [B, Na] (F32).
  void Forward(ActivationArena& arena, StreamHandle stream, NnTensor ka, NnTensor kb, NnTensor da,
               NnTensor db, const NnTensor* mask_a, const NnTensor* mask_b,
               NnTensor& out_matches_i32, NnTensor& out_confidence_f32) const;

 private:
  OwnedTensor posenc_w_;
  std::vector<LayerWeights> layers_;
  OwnedTensor final_proj_w_, final_proj_b_;
};

}  // namespace geosun::nn::models
