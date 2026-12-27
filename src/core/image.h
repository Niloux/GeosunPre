#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace geosun {
enum class PixelType : uint8_t { U8, U16, F32, F64 };

inline size_t PixelTypeBytes(PixelType type) {
  switch (type) {
    case PixelType::U8:
      return 1;
    case PixelType::U16:
      return 2;
    case PixelType::F32:
      return 4;
    case PixelType::F64:
      return 8;
  }
  throw std::runtime_error("Unsupported pixel type");
}

struct Point2i {
  int x = 0, y = 0;
};

struct Rect {
  int x = 0, y = 0, width = 0, height = 0;
  bool Empty() const { return width <= 0 || height <= 0; }
};

enum class ImageReadMode : uint8_t {
  Gray,
  Color,
  ColorRgb,
  ColorHalf,
  ColorHalfRgb,
  ColorQuarter,
  Unchanged
};

// Non-owning contiguous packed raster view; channel ordering (e.g. RGB vs BGR) is caller-defined.
struct ImageView {
  const void* data = nullptr;
  int width = 0, height = 0, channels = 0;
  PixelType type = PixelType::U8;

  bool Empty() const { return !data || width <= 0 || height <= 0 || channels <= 0; }
  size_t Pixels() const { return Empty() ? 0 : size_t(width) * size_t(height); }
  size_t RowBytes() const {
    return Empty() ? 0 : size_t(width) * size_t(channels) * PixelTypeBytes(type);
  }
  size_t ByteSize() const { return RowBytes() * size_t(height); }

  template <class T>
  const T* TypedData() const {
    return static_cast<const T*>(data);
  }
  template <class T>
  const T* Row(int y) const {
    return TypedData<T>() + size_t(y) * size_t(width) * size_t(channels);
  }
};

// Owning contiguous packed raster container; implicitly converts to non-owning ImageView.
struct Image {
  std::vector<uint8_t> bytes;
  int width = 0, height = 0, channels = 0;
  PixelType type = PixelType::U8;

  static Image Create(int width, int height, int channels, PixelType type, bool zero_init = true);

  bool Empty() const { return bytes.empty() || width <= 0 || height <= 0 || channels <= 0; }
  size_t Pixels() const { return Empty() ? 0 : size_t(width) * size_t(height); }
  size_t RowBytes() const {
    return Empty() ? 0 : size_t(width) * size_t(channels) * PixelTypeBytes(type);
  }
  size_t ByteSize() const { return bytes.size(); }

  template <class T>
  T* Data() {
    return reinterpret_cast<T*>(bytes.data());
  }
  template <class T>
  const T* Data() const {
    return reinterpret_cast<const T*>(bytes.data());
  }
  template <class T>
  T* Row(int y) {
    return Data<T>() + size_t(y) * size_t(width) * size_t(channels);
  }
  template <class T>
  const T* Row(int y) const {
    return Data<T>() + size_t(y) * size_t(width) * size_t(channels);
  }
  template <class T>
  T& At(int y, int x) {
    return Data<T>()[size_t(y) * size_t(width) + size_t(x)];
  }
  template <class T>
  const T& At(int y, int x) const {
    return Data<T>()[size_t(y) * size_t(width) + size_t(x)];
  }
  template <class T>
  T& At(int y, int x, int c) {
    return Data<T>()[(size_t(y) * size_t(width) + size_t(x)) * size_t(channels) + size_t(c)];
  }
  template <class T>
  const T& At(int y, int x, int c) const {
    return Data<T>()[(size_t(y) * size_t(width) + size_t(x)) * size_t(channels) + size_t(c)];
  }

  ImageView View() const {
    return {Empty() ? nullptr : bytes.data(), width, height, channels, type};
  }
  operator ImageView() const { return View(); }
};

struct ResizeCoefficients {
  int start = 0;
  std::vector<int32_t> values;
};
std::vector<ResizeCoefficients> ResizeWeights(int input, int output);
}  // namespace geosun
