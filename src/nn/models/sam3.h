#pragma once

#include "core/runtime.h"
#include "nn/models/conv_refiner.h"
#include "nn/tensor.h"
#include <array>
#include <vector>

namespace geosun::nn::models {

/// Native CUDA SAM 3 concept grounding model (`grounding.gsw`).
/// Evaluates the 4 baked prompts ["person", "shadow", "robot", "sky"] on `[1, 3, 1008, 1008]`
/// normalized RGB input (`image * 2 - 1`) and returns top-20 detections + 288x288 masks.
class Sam3Grounding {
 public:
  static constexpr int kInputSize = 1008;
  static constexpr int kGridSize = 72;
  static constexpr int kMaskSize = 288;
  static constexpr int kNumPrompts = 4;
  static constexpr int kTopK = 20;
  static constexpr int kNumQueries = 200;

  struct Output {
    NnTensor scores;    // [4, 20] F32
    NnTensor boxes;     // [4, 20, 4] F32
    NnTensor masks;     // [4, 20, 288, 288] F32
    NnTensor semantic;  // [4, 1, 288, 288] F32
  };

  struct LinearW {
    OwnedTensor w;
    OwnedTensor b;
  };

  struct NormW {
    OwnedTensor w;
    OwnedTensor b;
  };

  struct MhaW {
    LinearW q;
    LinearW k;
    LinearW v;
    LinearW out;
  };

  struct TrunkBlockW {
    NormW norm1;
    LinearW qkv;
    LinearW proj;
    NormW norm2;
    LinearW fc1;
    LinearW fc2;
  };

  struct PreNormLayerW {
    NormW norm1;
    MhaW sa;
    NormW norm2;
    MhaW ca;
    NormW norm3;
    LinearW fc1;
    LinearW fc2;
  };

  struct DecLayerW {
    MhaW sa;
    NormW norm2;
    MhaW ca_text;
    NormW catext_norm;
    MhaW ca_img;
    NormW norm1;
    LinearW fc1;
    LinearW fc2;
    NormW norm3;
  };

  static Sam3Grounding Load(const fs::path& gsw_path, StreamHandle stream = {});

  Output Forward(ActivationArena& arena, StreamHandle stream, NnTensor image_nchw) const;

 private:
  OwnedTensor lang_feat_;           // [4, 32, 256]
  OwnedTensor prompt_valid_mask_;   // [4, 33]
  OwnedTensor prompt_pool_weights_; // [4, 1, 33]
  OwnedTensor trunk_abs_pos_;       // [1, 72, 72, 1024]
  OwnedTensor rope_win_cos_;        // [1, 1, 576, 64]
  OwnedTensor rope_win_sin_;        // [1, 1, 576, 64]
  OwnedTensor rope_glb_cos_;        // [1, 1, 5184, 64]
  OwnedTensor rope_glb_sin_;        // [1, 1, 5184, 64]
  OwnedTensor fpn_pos_72_;          // [1, 5184, 256]

  OwnedTensor patch_w_;
  NormW ln_pre_;
  std::vector<TrunkBlockW> trunk_blocks_;  // 32

  ConvWeights fpn0_dconv0_, fpn0_dconv1_, fpn0_c1_, fpn0_c3_;
  ConvWeights fpn1_dconv_, fpn1_c1_, fpn1_c3_;
  ConvWeights fpn2_c1_, fpn2_c3_;

  OwnedTensor geo_cls_embed_;
  LinearW geo_final_proj_;
  NormW geo_norm_;
  NormW geo_encode_norm_;
  std::vector<PreNormLayerW> geo_layers_;  // 3

  std::vector<PreNormLayerW> enc_layers_;  // 6

  OwnedTensor dec_query_embed_;
  OwnedTensor dec_ref_boxes_init_;
  OwnedTensor dec_presence_token_;
  NormW dec_norm_;
  NormW dec_presence_norm_;
  std::vector<LinearW> dec_ref_head_;      // 2
  std::vector<LinearW> dec_rpb_x_;         // 2
  std::vector<LinearW> dec_rpb_y_;         // 2
  std::vector<LinearW> dec_bbox_;          // 3
  std::vector<LinearW> dec_presence_head_; // 3
  std::vector<DecLayerW> dec_layers_;      // 6

  std::vector<LinearW> score_prompt_mlp_;  // 2
  NormW score_prompt_mlp_norm_;
  LinearW score_prompt_proj_;
  LinearW score_hs_proj_;

  NormW seg_ca_norm_;
  MhaW seg_ca_;
  std::array<ConvWeights, 2> seg_pd_convs_;
  std::array<NormW, 2> seg_pd_gns_;
  ConvWeights seg_inst_;
  ConvWeights seg_sem_;
  std::vector<LinearW> seg_mask_mlp_;  // 3
};

}  // namespace geosun::nn::models
