#pragma once
#include "core/image.h"
#include <cstring>
#include <opencv2/core.hpp>

namespace geosun {
inline int ToCvType(PixelType type, int channels) {
  if (channels != 1 && channels != 3)
    throw std::runtime_error("Unsupported channel count for cv::Mat conversion");
  switch (type) {
    case PixelType::U8:
      return CV_MAKETYPE(CV_8U, channels);
    case PixelType::U16:
      return CV_MAKETYPE(CV_16U, channels);
    case PixelType::F32:
      return CV_MAKETYPE(CV_32F, channels);
  }
  throw std::runtime_error("Unsupported pixel type for cv::Mat conversion");
}

inline PixelType PixelTypeFromCvDepth(int depth) {
  switch (depth) {
    case CV_8U:
      return PixelType::U8;
    case CV_16U:
      return PixelType::U16;
    case CV_32F:
      return PixelType::F32;
  }
  throw std::runtime_error("Unsupported cv::Mat depth");
}

inline ImageView ViewCvMat(const cv::Mat& mat) {
  if (mat.empty())
    return {};
  if (!mat.isContinuous())
    throw std::runtime_error("Expected contiguous cv::Mat for ImageView");
  const int channels = mat.channels();
  if (channels != 1 && channels != 3)
    throw std::runtime_error("Unsupported cv::Mat channel count for ImageView");
  return {mat.data, mat.cols, mat.rows, channels, PixelTypeFromCvDepth(mat.depth())};
}

inline Image FromCvMat(const cv::Mat& mat) {
  if (mat.empty())
    return {};
  const int channels = mat.channels();
  if (channels != 1 && channels != 3)
    throw std::runtime_error("Unsupported cv::Mat channel count for Image");
  const PixelType type = PixelTypeFromCvDepth(mat.depth());
  Image out = Image::Create(mat.cols, mat.rows, channels, type, false);
  const size_t row_bytes = out.RowBytes();
  if (mat.isContinuous()) {
    std::memcpy(out.bytes.data(), mat.data, out.bytes.size());
  } else {
    for (int y = 0; y < mat.rows; ++y)
      std::memcpy(out.bytes.data() + size_t(y) * row_bytes, mat.ptr(y), row_bytes);
  }
  return out;
}

// Non-owning cv::Mat view; caller must keep img alive and unchanged while the cv::Mat is used.
inline cv::Mat AsCvMat(Image& img) {
  if (img.Empty())
    return {};
  return cv::Mat(img.height, img.width, ToCvType(img.type, img.channels), img.bytes.data());
}

// Read-only non-owning cv::Mat view; caller must not mutate the returned cv::Mat.
inline cv::Mat AsCvMatConst(const Image& img) {
  if (img.Empty())
    return {};
  return cv::Mat(img.height, img.width, ToCvType(img.type, img.channels),
                 const_cast<uint8_t*>(img.bytes.data()));
}

inline cv::Mat ToCvMat(const Image& img) {
  if (img.Empty())
    return {};
  return AsCvMatConst(img).clone();
}

struct OpenCvThreadsGuard {
  int previous = cv::getNumThreads();
  explicit OpenCvThreadsGuard(int threads) { cv::setNumThreads(threads); }
  ~OpenCvThreadsGuard() { cv::setNumThreads(previous); }
  OpenCvThreadsGuard(const OpenCvThreadsGuard&) = delete;
  OpenCvThreadsGuard& operator=(const OpenCvThreadsGuard&) = delete;
};
}  // namespace geosun
