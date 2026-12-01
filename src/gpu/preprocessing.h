#pragma once
#include "core/image.h"
#include "gpu/inference.h"

namespace geosun {
// The caller owns the compute stream and keeps it alive until these helpers finish.
class ImagePreprocessor {
  struct Implementation;
  std::unique_ptr<Implementation> impl_;

 public:
  explicit ImagePreprocessor(StreamHandle stream);
  ~ImagePreprocessor();
  void Upload(ImageView rgb);
  Tensor Normalize(int width, int height, const std::array<float, 3>& mean = {0, 0, 0},
                   const std::array<float, 3>& deviation = {1, 1, 1});
};
}  // namespace geosun
