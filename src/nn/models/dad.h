#pragma once

#include "nn/models/conv_refiner.h"
#include "nn/tensor.h"
#include <vector>

namespace geosun::nn::models {

/// DaD keypoint detector (VGG-11 encoder + 4-scale ConvRefiner decoder).
class DadDetector {
 public:
  static DadDetector Load(const fs::path& gsw_path, StreamHandle stream = {});

  /// Input: `image_nchw` [1, 3, H, W] F32 RGB/255.0 (H, W >= 16, multiples of 8).
  /// Output: [1, 1, H, W] F32 raw logits.
  NnTensor Forward(ActivationArena& arena, StreamHandle stream, NnTensor image_nchw) const;

 private:
  OwnedTensor neg_mean_;
  OwnedTensor inv_std_;
  std::vector<std::vector<ConvWeights>> enc_stages_;
  std::vector<ConvRefinerWeights> dec_stages_;
};

}  // namespace geosun::nn::models
