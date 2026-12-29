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
  // Zero-memcpy async H2D upload from caller-owned page-locked RGB8 host memory (must remain
  // alive until the stream completes or WaitUpload() returns).
  void UploadPinned(const void* pinned_rgb, int width, int height);
  // Zero-copy attachment of caller-owned device RGB8 memory (pitch = width * 3). Caller must keep
  // d_rgb alive and unmodified until Normalize() / downstream kernels on this stream complete.
  void AttachDeviceRgb(const uint8_t* d_rgb, int width, int height);
  void WaitUpload();
  Tensor Normalize(int width, int height, const std::array<float, 3>& mean = {0, 0, 0},
                   const std::array<float, 3>& deviation = {1, 1, 1});
};
}  // namespace geosun
