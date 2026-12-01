#include "core/image.h"
#include <algorithm>
#include <cmath>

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
  Image image;
  image.width = width;
  image.height = height;
  image.channels = channels;
  image.type = type;
  const size_t total = size_t(width) * size_t(height) * size_t(channels) * PixelTypeBytes(type);
  if (zero_init)
    image.bytes.assign(total, 0);
  else
    image.bytes.resize(total);
  return image;
}

std::vector<ResizeCoefficients> ResizeWeights(int input, int output) {
  const double scale = double(input) / output, filter_scale = std::max(1., scale),
               support = 2 * filter_scale;
  std::vector<ResizeCoefficients> coefficients;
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
