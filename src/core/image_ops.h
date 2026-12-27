#pragma once
#include "core/image.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace geosun {

enum class ResizeMode : uint8_t { Nearest, Linear, Area };
enum class MorphShape : uint8_t { Rect, Ellipse };
enum class BorderMode : uint8_t { Constant, Replicate, Reflect101 };

struct ComponentStat {
  int left = 0, top = 0, width = 0, height = 0, area = 0;
  double cx = 0.0, cy = 0.0;
};

struct ConnectedComponents {
  int count = 0;
  int width = 0, height = 0;
  std::vector<int32_t> labels;
  std::vector<ComponentStat> stats;

  int32_t At(int y, int x) const { return labels[size_t(y) * size_t(width) + size_t(x)]; }
};

size_t CountNonZero(ImageView src);
Rect BoundingRect(ImageView src);
std::vector<Point2i> FindNonZero(ImageView src);
Image Crop(ImageView src, const Rect& roi);
Image CopyMakeBorder(ImageView src, int top, int bottom, int left, int right, BorderMode mode,
                     double constant_value = 0.0);
std::vector<uint8_t> ReduceMaxCols(ImageView src);
std::vector<uint8_t> ReduceMaxRows(ImageView src);

void SwapRedBlueInPlace(Image& img);
Image SwapRedBlue(ImageView src);
Image BgrToGray(ImageView src);

Image Resize(ImageView src, int dst_w, int dst_h, ResizeMode mode);
// Single-pass L1-cached dual Area downsample for 3-channel U8 images (bit-exact with two Resize calls).
void ResizeDualAreaRgbU8(ImageView src, int w1, int h1, int w2, int h2, Image& out1, Image& out2);

struct SquareInputTransform {
  int size = 0;
  int pad_x = 0;
  int pad_y = 0;
  int content_w = 0;
  int content_h = 0;
  bool letterboxed = false;
};

// Computes the exact square/letterbox geometry used by PrepareSquareModelInput.
SquareInputTransform PlanSquareInputTransform(int width, int height, int target_size,
                                              double max_direct_aspect = 1.05);

// Resizes 3-channel U8 RGB onto a target_size x target_size square canvas.
// Near-square inputs (aspect <= max_direct_aspect) resize directly via Area; wider/taller
// inputs preserve aspect ratio centered on neutral gray (128, 128, 128).
Image PrepareSquareModelInput(ImageView rgb, int target_size,
                              SquareInputTransform& out_transform,
                              double max_direct_aspect = 1.05);

Image Erode(ImageView src, int kw, int kh, MorphShape shape,
            BorderMode border = BorderMode::Constant, double border_val = 255.0);
Image Dilate(ImageView src, int kw, int kh, MorphShape shape,
             BorderMode border = BorderMode::Constant, double border_val = 0.0);
Image MorphClose(ImageView src, int kw, int kh, MorphShape shape,
                 BorderMode border = BorderMode::Constant, double border_val = 0.0);

ConnectedComponents ConnectedComponentsWithStats(ImageView src, int connectivity = 8);

Image BoxFilterF32(ImageView src, int kw, int kh, bool normalize,
                   BorderMode border = BorderMode::Reflect101);
Image BoxFilterF64(ImageView src, int kw, int kh, bool normalize,
                   BorderMode border = BorderMode::Reflect101);
Image GaussianBlurF32(ImageView src, int kw, int kh, double sigma,
                      BorderMode border = BorderMode::Reflect101);
void Sobel3x3F32(ImageView src, Image& gx, Image& gy);
Image MagnitudeF32(ImageView gx, ImageView gy);
Image DistanceTransformL2(ImageView src);

}  // namespace geosun
