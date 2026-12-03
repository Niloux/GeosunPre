#pragma once

#include "nn/models/conv_refiner.h"
#include "nn/models/dinov2.h"
#include "nn/tensor.h"
#include <vector>

namespace geosun::nn::models {

/// DeDoDe-G dense descriptor network (VGG-19 + DINOv2 ViT-L/14 + 5-scale ConvRefiner + grid_sample).
class DeDoDeGDescriptor {
 public:
  static constexpr int kInputSize = 784;
  static constexpr int kDescDim = 256;

  static DeDoDeGDescriptor Load(const fs::path& gsw_path, StreamHandle stream = {});

  /// Inputs: `image_784` [1, 3, 784, 784] F32 RGB/255.0 (unnormalized), `keypoints` [1, N, 2] F32.
  /// Output: [1, N, 256] F32 descriptors.
  NnTensor Forward(ActivationArena& arena, StreamHandle stream, NnTensor image_784,
                   NnTensor keypoints_1xNx2) const;

 private:
  std::vector<std::vector<ConvWeights>> vgg_stages_;
  DinoV2ViT vit_;
  std::vector<ConvRefinerWeights> dec_stages_;
};

}  // namespace geosun::nn::models
