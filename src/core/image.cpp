#include "core/image.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace geosun {
namespace {
double CubicWeight(double x) {
  x = std::abs(x);
  if (x < 1)
    return ((1.5 * x - 2.5) * x) * x + 1;
  if (x < 2)
    return (((-.5 * x + 2.5) * x - 4) * x) + 2;
  return 0;
}
}  // namespace

Image Image::Create(int width, int height, int channels, PixelType type, bool zero_init) {
  if (width < 0 || height < 0 || channels <= 0)
    throw std::runtime_error("Invalid image dimensions");
  const size_t elem = PixelTypeBytes(type);
  size_t total = 0;
  if (width > 0 && height > 0) {
    const size_t w = size_t(width), h = size_t(height), c = size_t(channels);
    const size_t max_bytes = std::numeric_limits<size_t>::max();
    if (w > max_bytes / h || (w * h) > max_bytes / c || (w * h * c) > max_bytes / elem)
      throw std::overflow_error("Image byte size overflow");
    total = w * h * c * elem;
  }
  Image image;
  image.width = width;
  image.height = height;
  image.channels = channels;
  image.type = type;
  if (zero_init)
    image.bytes.assign(total, 0);
  else
    image.bytes.resize(total);
  return image;
}

std::vector<ResizeCoefficients> ResizeWeights(int input, int output) {
  if (input <= 0 || output <= 0)
    throw std::runtime_error("Invalid resize dimensions");
  const double scale = double(input) / output, filter_scale = std::max(1., scale),
               support = 2 * filter_scale;
  std::vector<ResizeCoefficients> coefficients;
  coefficients.reserve(size_t(output));
  for (int i = 0; i < output; ++i) {
    const double center = (i + .5) * scale;
    const int lo = std::max(0, int(center - support + .5));
    const int hi = std::min(input, int(center + support + .5));
    std::vector<double> raw;
    double sum = 0;
    for (int j = lo; j < hi; ++j) {
      raw.push_back(CubicWeight((j - center + .5) / filter_scale));
      sum += raw.back();
    }
    if (!std::isfinite(sum) || sum <= 0.0)
      throw std::runtime_error("Degenerate resize filter weights");
    ResizeCoefficients row{lo, {}};
    for (double weight : raw) {
      weight = weight / sum * (1 << 22);
      row.values.push_back(int32_t(weight < 0 ? weight - .5 : weight + .5));
    }
    coefficients.push_back(std::move(row));
  }
  return coefficients;
}
}  // namespace geosun
