#pragma once

#include "core/runtime.h"
#include "nn/models/conv_refiner.h"
#include "nn/models/dinov2.h"
#include "nn/tensor.h"
#include <array>
#include <vector>

namespace geosun::nn::models {

/// Native CUDA MoGe-2 ViT-L geometry estimator (`geometry.gsw`) supporting dynamic batch sizes.
class MoGeGeometry {
 public:
  static constexpr int kInputSize = 560;
  static constexpr int kBaseGrid = 40;

  struct Output {
    NnTensor points;        // [B, 560, 560, 3] F32
    NnTensor normal;        // [B, 560, 560, 3] F32
    NnTensor mask;          // [B, 560, 560] F32
    NnTensor metric_scale;  // [B] F32
  };

  struct ResConvBlockWeights {
    ConvWeights c1;
    ConvWeights c2;
  };

  struct ConvStackWeights {
    std::array<ConvWeights, 5> in_blocks;
    std::array<ConvWeights, 3> up_deconv;
    std::array<ConvWeights, 4> up_conv;
    std::array<std::vector<ResConvBlockWeights>, 5> res_blocks;
    bool has_out_conv = false;
    ConvWeights out_conv;
  };

  struct LinearWeights {
    OwnedTensor w;
    OwnedTensor b;
  };

  static MoGeGeometry Load(const fs::path& gsw_path, StreamHandle stream = {});

  Output Forward(ActivationArena& arena, StreamHandle stream, NnTensor image_nchw) const;

 private:
  DinoV2ViT vit_;
  OwnedTensor neg_mean_;
  OwnedTensor inv_std_;
  std::array<OwnedTensor, 5> uv_grids_;
  std::array<ConvWeights, 4> enc_proj_;
  ConvStackWeights neck_;
  ConvStackWeights points_head_;
  ConvStackWeights normal_head_;
  ConvStackWeights mask_head_;
  std::array<LinearWeights, 3> scale_head_;
};

}  // namespace geosun::nn::models
