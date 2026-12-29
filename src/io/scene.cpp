#include "io/scene.h"
#include "core/hardware_profile.h"
#include "core/image_ops.h"
#include "geometry/model.h"
#include <algorithm>
#include <cctype>
#include <csetjmp>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <regex>
#include <set>
#include <sstream>
#include <tuple>
#include <Eigen/Eigenvalues>
extern "C" {
#include <jpeglib.h>
#include <png.h>
}
namespace geosun {
namespace {

struct alignas(16) JpegError {
  jpeg_error_mgr manager;
  std::jmp_buf jump;
  char message[JMSG_LENGTH_MAX];
};

void JpegErrorExit(j_common_ptr info) {
  auto* err = reinterpret_cast<JpegError*>(info->err);
  (*info->err->format_message)(info, err->message);
  std::longjmp(err->jump, 1);
}

struct JpegDecompGuard {
  JpegError error{};
  jpeg_decompress_struct cinfo{};
  bool created = false;
  ~JpegDecompGuard() {
    if (created)
      jpeg_destroy_decompress(&cinfo);
  }
};

struct JpegCompGuard {
  JpegError error{};
  jpeg_compress_struct cinfo{};
  bool created = false;
  unsigned char* mem_buf = nullptr;
  unsigned long mem_size = 0;
  ~JpegCompGuard() {
    if (created)
      jpeg_destroy_compress(&cinfo);
    if (mem_buf)
      std::free(mem_buf);
  }
};

struct PngReaderState {
  const uint8_t* data = nullptr;
  size_t size = 0;
  size_t offset = 0;
};

struct PngReadGuard {
  PngReaderState reader{};
  png_structp png = nullptr;
  png_infop info = nullptr;
  ~PngReadGuard() {
    if (png)
      png_destroy_read_struct(&png, info ? &info : nullptr, nullptr);
  }
};

struct PngWriteGuard {
  png_structp png = nullptr;
  png_infop info = nullptr;
  ~PngWriteGuard() {
    if (png)
      png_destroy_write_struct(&png, info ? &info : nullptr);
  }
};

#ifdef _MSC_VER
#define GEOSUN_NOINLINE __declspec(noinline)
#else
#define GEOSUN_NOINLINE __attribute__((noinline))
#endif

GEOSUN_NOINLINE bool DecodeJpegRaw(JpegDecompGuard* guard, const uint8_t* bytes, size_t size,
                                   ImageReadMode mode, int* out_w, int* out_h, int* out_ch,
                                   std::vector<uint8_t>* out_pixels, char* err_buf) {
  guard->cinfo.err = jpeg_std_error(&guard->error.manager);
  guard->error.manager.error_exit = JpegErrorExit;
  if (setjmp(guard->error.jump)) {
    std::memcpy(err_buf, guard->error.message, JMSG_LENGTH_MAX);
    return false;
  }
  jpeg_create_decompress(&guard->cinfo);
  guard->created = true;
  jpeg_mem_src(&guard->cinfo, bytes, static_cast<unsigned long>(size));
  if (jpeg_read_header(&guard->cinfo, TRUE) != JPEG_HEADER_OK) {
    std::snprintf(err_buf, JMSG_LENGTH_MAX, "Invalid JPEG header");
    return false;
  }
  if (mode == ImageReadMode::Gray) {
    guard->cinfo.out_color_space = JCS_GRAYSCALE;
  } else if (mode == ImageReadMode::Unchanged && guard->cinfo.num_components == 1) {
    guard->cinfo.out_color_space = JCS_GRAYSCALE;
  } else if (mode == ImageReadMode::ColorRgb || mode == ImageReadMode::ColorHalfRgb) {
    guard->cinfo.out_color_space = JCS_RGB;
  } else {
#ifdef JCS_EXTENSIONS
    guard->cinfo.out_color_space = JCS_EXT_BGR;
#else
    guard->cinfo.out_color_space = JCS_RGB;
#endif
  }
  if (mode == ImageReadMode::ColorHalf || mode == ImageReadMode::ColorHalfRgb) {
    guard->cinfo.scale_num = 1;
    guard->cinfo.scale_denom = 2;
  } else if (mode == ImageReadMode::ColorQuarter) {
    guard->cinfo.scale_num = 1;
    guard->cinfo.scale_denom = 4;
  }
  jpeg_start_decompress(&guard->cinfo);
  const int w = int(guard->cinfo.output_width);
  const int h = int(guard->cinfo.output_height);
  const int ch = int(guard->cinfo.output_components);
  *out_w = w;
  *out_h = h;
  *out_ch = ch;
  out_pixels->resize(size_t(w) * size_t(h) * size_t(ch));
  const size_t row_bytes = size_t(w) * size_t(ch);
  JSAMPROW row_ptrs[16]{};
  while (guard->cinfo.output_scanline < guard->cinfo.output_height) {
    const JDIMENSION batch =
        std::min<JDIMENSION>(16, guard->cinfo.output_height - guard->cinfo.output_scanline);
    for (JDIMENSION k = 0; k < batch; ++k)
      row_ptrs[k] = out_pixels->data() + size_t(guard->cinfo.output_scanline + k) * row_bytes;
    jpeg_read_scanlines(&guard->cinfo, row_ptrs, batch);
  }
  jpeg_finish_decompress(&guard->cinfo);
  return true;
}

Image DecodeJpeg(const std::vector<uint8_t>& bytes, ImageReadMode mode, const fs::path& path) {
  int w = 0, h = 0, ch = 0;
  std::vector<uint8_t> pixels;
  char err[JMSG_LENGTH_MAX]{};
  JpegDecompGuard guard;
  if (!DecodeJpegRaw(&guard, bytes.data(), bytes.size(), mode, &w, &h, &ch, &pixels, err))
    throw std::runtime_error("Cannot decode JPEG " + path.u8string() + ": " + err);
  Image out;
  out.width = w;
  out.height = h;
  out.channels = ch;
  out.type = PixelType::U8;
  out.bytes = std::move(pixels);
#ifndef JCS_EXTENSIONS
  if (ch == 3 && mode != ImageReadMode::ColorRgb && mode != ImageReadMode::ColorHalfRgb)
    SwapRedBlueInPlace(out);
#endif
  return out;
}

GEOSUN_NOINLINE bool EncodeJpegRaw(JpegCompGuard* guard, const uint8_t* pixels, int w, int h,
                                   int ch, int quality, char* err_buf) {
  guard->cinfo.err = jpeg_std_error(&guard->error.manager);
  guard->error.manager.error_exit = JpegErrorExit;
  if (setjmp(guard->error.jump)) {
    std::memcpy(err_buf, guard->error.message, JMSG_LENGTH_MAX);
    return false;
  }
  jpeg_create_compress(&guard->cinfo);
  guard->created = true;
  jpeg_mem_dest(&guard->cinfo, &guard->mem_buf, &guard->mem_size);
  guard->cinfo.image_width = JDIMENSION(w);
  guard->cinfo.image_height = JDIMENSION(h);
  guard->cinfo.input_components = ch;
  if (ch == 1) {
    guard->cinfo.in_color_space = JCS_GRAYSCALE;
  } else {
#ifdef JCS_EXTENSIONS
    guard->cinfo.in_color_space = JCS_EXT_BGR;
#else
    guard->cinfo.in_color_space = JCS_RGB;
#endif
  }
  jpeg_set_defaults(&guard->cinfo);
  jpeg_set_quality(&guard->cinfo, quality, TRUE);
  jpeg_start_compress(&guard->cinfo, TRUE);
  const size_t row_bytes = size_t(w) * size_t(ch);
  JSAMPROW row_ptrs[16]{};
  while (guard->cinfo.next_scanline < guard->cinfo.image_height) {
    const JDIMENSION batch =
        std::min<JDIMENSION>(16, guard->cinfo.image_height - guard->cinfo.next_scanline);
    for (JDIMENSION k = 0; k < batch; ++k)
      row_ptrs[k] = const_cast<uint8_t*>(pixels + size_t(guard->cinfo.next_scanline + k) * row_bytes);
    jpeg_write_scanlines(&guard->cinfo, row_ptrs, batch);
  }
  jpeg_finish_compress(&guard->cinfo);
  return true;
}

void PngReadCallback(png_structp png, png_bytep out, png_size_t length) {
  auto* state = static_cast<PngReaderState*>(png_get_io_ptr(png));
  if (!state || state->offset > state->size || length > state->size - state->offset) {
    png_error(png, "Truncated PNG data");
    return;
  }
  std::memcpy(out, state->data + state->offset, length);
  state->offset += length;
}

void PngWriteCallback(png_structp png, png_bytep in, png_size_t length) {
  auto* out = static_cast<std::vector<uint8_t>*>(png_get_io_ptr(png));
  try {
    out->insert(out->end(), in, in + length);
  } catch (...) {
    png_error(png, "Out of memory writing PNG");
  }
}

void PngFlushCallback(png_structp) {}

void PngErrorCallback(png_structp png, png_const_charp msg) {
  auto* err_buf = static_cast<char*>(png_get_error_ptr(png));
  if (err_buf)
    std::snprintf(err_buf, 256, "%s", msg ? msg : "libpng error");
  png_longjmp(png, 1);
}

void PngWarningCallback(png_structp, png_const_charp) {}

GEOSUN_NOINLINE bool DecodePngRaw(PngReadGuard* guard, const uint8_t* bytes, size_t size,
                                  ImageReadMode mode, int* out_w, int* out_h, int* out_ch,
                                  int* out_bits, std::vector<uint8_t>* out_pixels,
                                  std::vector<png_bytep>* row_ptrs, char* err_buf) {
  guard->png = png_create_read_struct(PNG_LIBPNG_VER_STRING, err_buf, PngErrorCallback,
                                      PngWarningCallback);
  if (!guard->png)
    return false;
  guard->info = png_create_info_struct(guard->png);
  if (!guard->info)
    return false;
  if (setjmp(png_jmpbuf(guard->png)))
    return false;
  guard->reader = PngReaderState{bytes, size, 0};
  png_set_read_fn(guard->png, &guard->reader, PngReadCallback);
  png_read_info(guard->png, guard->info);

  const int color_type = png_get_color_type(guard->png, guard->info);
  const int bit_depth = png_get_bit_depth(guard->png, guard->info);
  if (color_type == PNG_COLOR_TYPE_PALETTE)
    png_set_palette_to_rgb(guard->png);
  if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8)
    png_set_expand_gray_1_2_4_to_8(guard->png);
  const bool has_trns = png_get_valid(guard->png, guard->info, PNG_INFO_tRNS) != 0;
  if (has_trns)
    png_set_tRNS_to_alpha(guard->png);
  const bool has_alpha = ((color_type & PNG_COLOR_MASK_ALPHA) != 0) || has_trns;

  if (mode == ImageReadMode::Unchanged) {
    if (has_alpha)
      png_set_strip_alpha(guard->png);
    if (bit_depth == 16)
      png_set_swap(guard->png);
    if (color_type == PNG_COLOR_TYPE_RGB || color_type == PNG_COLOR_TYPE_RGB_ALPHA ||
        color_type == PNG_COLOR_TYPE_PALETTE)
      png_set_bgr(guard->png);
  } else {
    if (bit_depth == 16)
      png_set_strip_16(guard->png);
    if (has_alpha)
      png_set_strip_alpha(guard->png);
    if (mode == ImageReadMode::Gray) {
      if (color_type == PNG_COLOR_TYPE_RGB || color_type == PNG_COLOR_TYPE_RGB_ALPHA ||
          color_type == PNG_COLOR_TYPE_PALETTE)
        png_set_rgb_to_gray_fixed(guard->png, 1, -1, -1);
    } else {
      if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA)
        png_set_gray_to_rgb(guard->png);
      if (mode != ImageReadMode::ColorRgb && mode != ImageReadMode::ColorHalfRgb)
        png_set_bgr(guard->png);
    }
  }

  png_read_update_info(guard->png, guard->info);
  *out_w = int(png_get_image_width(guard->png, guard->info));
  *out_h = int(png_get_image_height(guard->png, guard->info));
  *out_ch = int(png_get_channels(guard->png, guard->info));
  *out_bits = int(png_get_bit_depth(guard->png, guard->info));
  const size_t row_bytes = png_get_rowbytes(guard->png, guard->info);
  out_pixels->resize(size_t(*out_h) * row_bytes);
  row_ptrs->resize(size_t(*out_h));
  for (int y = 0; y < *out_h; ++y)
    (*row_ptrs)[size_t(y)] = out_pixels->data() + size_t(y) * row_bytes;
  png_read_image(guard->png, row_ptrs->data());
  png_read_end(guard->png, nullptr);
  return true;
}

Image DecodePng(const std::vector<uint8_t>& bytes, ImageReadMode mode, const fs::path& path) {
  int w = 0, h = 0, ch = 0, bits = 8;
  std::vector<uint8_t> pixels;
  std::vector<png_bytep> row_ptrs;
  char err[256]{};
  PngReadGuard guard;
  if (!DecodePngRaw(&guard, bytes.data(), bytes.size(), mode, &w, &h, &ch, &bits, &pixels,
                    &row_ptrs, err))
    throw std::runtime_error("Cannot decode PNG " + path.u8string() + ": " + err);
  if (bits != 8 && bits != 16)
    throw std::runtime_error("Unsupported PNG bit depth in " + path.u8string());
  Image out;
  out.width = w;
  out.height = h;
  out.channels = ch;
  out.type = bits == 16 ? PixelType::U16 : PixelType::U8;
  out.bytes = std::move(pixels);
  if (mode == ImageReadMode::ColorHalf || mode == ImageReadMode::ColorHalfRgb)
    return Resize(out, std::max(1, w / 2), std::max(1, h / 2), ResizeMode::Area);
  if (mode == ImageReadMode::ColorQuarter)
    return Resize(out, std::max(1, w / 4), std::max(1, h / 4), ResizeMode::Area);
  return out;
}

constexpr char kGsmkMagic[8] = {'G', 'S', 'M', 'K', '\0', '\0', '\0', '\1'};
constexpr uint32_t kGsmkMaxDim = 65536u;
constexpr uint64_t kGsmkMaxPixels = 1ULL << 30;
}  // namespace

GsmkHeader ProbeGsmkHeader(const fs::path& path) {
  std::error_code ec;
  const uint64_t file_size = fs::file_size(path, ec);
  if (ec || file_size < 16 || ((file_size - 16) % 4) != 0)
    throw std::runtime_error("Corrupt GSMK mask: " + path.u8string());
  std::ifstream stream(path, std::ios::binary);
  std::array<uint8_t, 16> header{};
  stream.read(reinterpret_cast<char*>(header.data()), std::streamsize(header.size()));
  if (stream.gcount() != 16 || std::memcmp(header.data(), kGsmkMagic, 8) != 0)
    throw std::runtime_error("Invalid GSMK mask header: " + path.u8string());
  uint32_t w = 0, h = 0;
  std::memcpy(&w, header.data() + 8, 4);
  std::memcpy(&h, header.data() + 12, 4);
  if (w == 0 || h == 0 || w > kGsmkMaxDim || h > kGsmkMaxDim ||
      uint64_t(w) * uint64_t(h) > kGsmkMaxPixels)
    throw std::runtime_error("Invalid GSMK dimensions: " + path.u8string());
  return {w, h};
}

void EncodeGsmk(ImageView image, std::vector<uint8_t>& out_bytes, const fs::path& path) {
  if (image.channels != 1 || image.type != PixelType::U8 || image.width <= 0 || image.height <= 0 ||
      uint32_t(image.width) > kGsmkMaxDim || uint32_t(image.height) > kGsmkMaxDim ||
      uint64_t(image.width) * uint64_t(image.height) > kGsmkMaxPixels)
    throw std::runtime_error("GSMK mask requires 1-channel U8 image within limits: " +
                             path.u8string());
  const uint32_t w = uint32_t(image.width), h = uint32_t(image.height);
  const uint8_t* src = image.TypedData<uint8_t>();
  const size_t n = image.Pixels();
  std::vector<uint32_t> runs;
  runs.reserve(std::min<size_t>(n, 32768));
  constexpr size_t kMaxRun = 0x00FFFFFFu;
  size_t i = 0;
  while (i < n) {
    const uint8_t val = src[i];
    const size_t start = i;
    const size_t limit = std::min(n, start + kMaxRun);
    const uint64_t pat = uint64_t(val) * 0x0101010101010101ULL;
    ++i;
    while (i + 8 <= limit) {
      uint64_t word = 0;
      std::memcpy(&word, src + i, 8);
      if (word != pat)
        break;
      i += 8;
    }
    while (i < limit && src[i] == val)
      ++i;
    runs.push_back((uint32_t(i - start) << 8) | uint32_t(val));
  }
  out_bytes.resize(16 + runs.size() * sizeof(uint32_t));
  std::memcpy(out_bytes.data(), kGsmkMagic, 8);
  std::memcpy(out_bytes.data() + 8, &w, 4);
  std::memcpy(out_bytes.data() + 12, &h, 4);
  if (!runs.empty())
    std::memcpy(out_bytes.data() + 16, runs.data(), runs.size() * sizeof(uint32_t));
}

Image DecodeGsmk(const std::vector<uint8_t>& bytes, ImageReadMode mode, const fs::path& path) {
  if (bytes.size() < 16 || std::memcmp(bytes.data(), kGsmkMagic, 8) != 0 ||
      ((bytes.size() - 16) % 4) != 0)
    throw std::runtime_error("Corrupt GSMK mask: " + path.u8string());
  uint32_t w = 0, h = 0;
  std::memcpy(&w, bytes.data() + 8, 4);
  std::memcpy(&h, bytes.data() + 12, 4);
  if (w == 0 || h == 0 || w > kGsmkMaxDim || h > kGsmkMaxDim ||
      uint64_t(w) * uint64_t(h) > kGsmkMaxPixels)
    throw std::runtime_error("Invalid GSMK dimensions: " + path.u8string());
  Image gray = Image::Create(int(w), int(h), 1, PixelType::U8, false);
  const size_t total = gray.Pixels();
  uint8_t* dst = gray.bytes.data();
  const size_t n_runs = (bytes.size() - 16) / 4;
  size_t pos = 0;
  for (size_t r = 0; r < n_runs; ++r) {
    uint32_t rec = 0;
    std::memcpy(&rec, bytes.data() + 16 + r * 4, 4);
    const size_t run = size_t(rec >> 8);
    const uint8_t val = uint8_t(rec & 0xFFu);
    if (run == 0 || run > total - pos)
      throw std::runtime_error("Corrupt GSMK RLE stream: " + path.u8string());
    std::memset(dst + pos, val, run);
    pos += run;
  }
  if (pos != total)
    throw std::runtime_error("Truncated GSMK RLE stream: " + path.u8string());
  if (mode == ImageReadMode::Gray || mode == ImageReadMode::Unchanged)
    return gray;
  Image rgb = Image::Create(int(w), int(h), 3, PixelType::U8, false);
  uint8_t* out = rgb.bytes.data();
  for (size_t i = 0; i < total; ++i) {
    const uint8_t v = dst[i];
    out[3 * i + 0] = v;
    out[3 * i + 1] = v;
    out[3 * i + 2] = v;
  }
  if (mode == ImageReadMode::ColorHalf || mode == ImageReadMode::ColorHalfRgb)
    return Resize(rgb, std::max(1, int(w) / 2), std::max(1, int(h) / 2), ResizeMode::Area);
  if (mode == ImageReadMode::ColorQuarter)
    return Resize(rgb, std::max(1, int(w) / 4), std::max(1, int(h) / 4), ResizeMode::Area);
  return rgb;
}

namespace {

GEOSUN_NOINLINE bool EncodePngRaw(PngWriteGuard* guard, const ImageView& image, int png_compression,
                                  std::vector<uint8_t>* out_bytes, std::vector<png_bytep>* row_ptrs,
                                  char* err_buf) {
  out_bytes->reserve(std::max<size_t>(4096, image.ByteSize() / 3 + 1024));
  guard->png = png_create_write_struct(PNG_LIBPNG_VER_STRING, err_buf, PngErrorCallback,
                                       PngWarningCallback);
  if (!guard->png)
    return false;
  guard->info = png_create_info_struct(guard->png);
  if (!guard->info)
    return false;
  if (setjmp(png_jmpbuf(guard->png)))
    return false;
  png_set_write_fn(guard->png, out_bytes, PngWriteCallback, PngFlushCallback);
  if (png_compression >= 0)
    png_set_compression_level(guard->png, std::clamp(png_compression, 0, 9));

  const int color_type = image.channels == 1 ? PNG_COLOR_TYPE_GRAY : PNG_COLOR_TYPE_RGB;
  const int bit_depth = image.type == PixelType::U16 ? 16 : 8;
  png_set_IHDR(guard->png, guard->info, png_uint_32(image.width), png_uint_32(image.height),
               bit_depth, color_type, PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT,
               PNG_FILTER_TYPE_DEFAULT);
  if (png_compression >= 0 && png_compression <= 2) {
    if (image.channels == 1 && image.type == PixelType::U8)
      png_set_filter(guard->png, PNG_FILTER_TYPE_BASE, PNG_FILTER_NONE);
    else if ((image.channels == 1 && image.type == PixelType::U16) ||
             (image.channels == 3 && image.type == PixelType::U8))
      png_set_filter(guard->png, PNG_FILTER_TYPE_BASE, PNG_FILTER_SUB);
  }
  png_write_info(guard->png, guard->info);
  if (image.channels == 3)
    png_set_bgr(guard->png);
  if (bit_depth == 16)
    png_set_swap(guard->png);

  const size_t stride = image.RowBytes();
  auto* base = static_cast<png_bytep>(const_cast<void*>(image.data));
  row_ptrs->resize(size_t(image.height));
  for (int y = 0; y < image.height; ++y)
    (*row_ptrs)[size_t(y)] = base + size_t(y) * stride;
  png_write_image(guard->png, row_ptrs->data());
  png_write_end(guard->png, nullptr);
  return true;
}

std::string LowerExt(const fs::path& path) {
  std::string ext = path.extension().u8string();
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](unsigned char c) { return char(std::tolower(c)); });
  return ext;
}
struct ImageMetadata {
  int width = 0, height = 0, orientation = 1;
};
ImageMetadata ReadJpegMetadata(const fs::path& path) {
  std::ifstream stream(path, std::ios::binary);
  auto byte = [&]() {
    const int value = stream.get();
    if (value < 0)
      throw std::runtime_error("Truncated JPEG header: " + path.u8string());
    return value;
  };
  if (byte() != 0xff || byte() != 0xd8)
    throw std::runtime_error("Expected JPEG image: " + path.u8string());
  ImageMetadata result;
  for (;;) {
    if (byte() != 0xff)
      throw std::runtime_error("Invalid JPEG marker");
    int marker;
    do {
      marker = byte();
    } while (marker == 0xff);
    if (marker == 0xda || marker == 0xd9)
      break;
    if (marker == 0x01 || (marker >= 0xd0 && marker <= 0xd7))
      continue;
    const int length = (byte() << 8) + byte() - 2;
    if (length < 0)
      throw std::runtime_error("Invalid JPEG segment");
    std::vector<uint8_t> data(size_t(length), 0);
    if (!stream.read(reinterpret_cast<char*>(data.data()), length))
      throw std::runtime_error("Truncated JPEG segment");
    if (((marker >= 0xc0 && marker <= 0xc3) || (marker >= 0xc5 && marker <= 0xc7) ||
         (marker >= 0xc9 && marker <= 0xcb) || (marker >= 0xcd && marker <= 0xcf)) &&
        length >= 5) {
      result.height = (data[1] << 8) | data[2];
      result.width = (data[3] << 8) | data[4];
    }
    if (marker == 0xe1 && length >= 14 && !std::memcmp(data.data(), "Exif\0\0", 6)) {
      const size_t base = 6;
      const bool little = data[base] == 'I' && data[base + 1] == 'I';
      if (!little && !(data[base] == 'M' && data[base + 1] == 'M'))
        throw std::runtime_error("Invalid EXIF byte order");
      auto integer = [&](size_t offset, size_t bytes) {
        if (offset + bytes > data.size() - base)
          throw std::runtime_error("Truncated EXIF field");
        uint32_t value = 0;
        for (size_t i = 0; i < bytes; ++i)
          value |= uint32_t(data[base + offset + i]) << (8 * (little ? i : bytes - i - 1));
        return value;
      };
      if (integer(2, 2) != 42)
        throw std::runtime_error("Invalid EXIF TIFF header");
      const size_t table = integer(4, 4), count = integer(table, 2);
      for (size_t i = 0; i < count; ++i) {
        const size_t entry = table + 2 + i * 12;
        const auto tag = integer(entry, 2), type = integer(entry + 2, 2), n = integer(entry + 4, 4);
        if (tag == 274 && type == 3 && n == 1)
          result.orientation = int(integer(entry + 8, 2));
      }
    }
  }
  if (!result.width || !result.height)
    throw std::runtime_error("Missing JPEG dimensions");
  return result;
}
std::pair<int, double> TimeName(const std::string& name, int& frame, std::string& camera) {
  static const std::regex kPattern("(\\d+)-(\\d+)-(\\d+)_(\\d+)-([LRM])\\.JPG", std::regex::icase);
  std::smatch parts;
  if (!std::regex_match(name, parts, kPattern))
    throw std::runtime_error("Unrecognized image filename: " + name);
  frame = std::stoi(parts[4]);
  camera = parts[5];
  std::transform(camera.begin(), camera.end(), camera.begin(),
                 [](unsigned char c) { return std::toupper(c); });
  return {std::stoi(parts[1]), std::stod(parts[2]) + std::stod(parts[3]) / 1000};
}
}  // namespace
Json ImageHeader(const fs::path& path) {
  if (LowerExt(path) == ".gsmk") {
    const GsmkHeader gh = ProbeGsmkHeader(path);
    return {{"width", gh.width}, {"height", gh.height}, {"orientation", 1}, {"mode", "L"}};
  }
  std::ifstream stream(path, std::ios::binary);
  std::array<uint8_t, 29> header{};
  stream.read(reinterpret_cast<char*>(header.data()), header.size());
  const auto got = stream.gcount();
  if (got == std::streamsize(header.size()) &&
      !std::memcmp(header.data(), "\x89PNG\r\n\x1a\n", 8)) {
    if (std::memcmp(header.data() + 12, "IHDR", 4))
      throw std::runtime_error("Missing PNG image header");
    auto integer = [&](int start) {
      uint32_t v = 0;
      for (int i = 0; i < 4; ++i)
        v = (v << 8) | header[start + i];
      return v;
    };
    return {{"width", integer(16)},
            {"height", integer(20)},
            {"orientation", 1},
            {"mode", header[24] == 8 && header[25] == 0 ? "L" : "other"}};
  }
  const auto image = ReadJpegMetadata(path);
  return {{"width", image.width},
          {"height", image.height},
          {"orientation", image.orientation}};
}
Image ReadImage(const fs::path& path, ImageReadMode mode) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream)
    throw std::runtime_error("Cannot read image: " + path.u8string());
  std::vector<uint8_t> bytes(fs::file_size(path));
  stream.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(bytes.size()));
  if (!stream)
    throw std::runtime_error("Truncated image: " + path.u8string());
  if (bytes.size() >= 16 && !std::memcmp(bytes.data(), kGsmkMagic, 8))
    return DecodeGsmk(bytes, mode, path);
  if (bytes.size() >= 8 && !std::memcmp(bytes.data(), "\x89PNG\r\n\x1a\n", 8))
    return DecodePng(bytes, mode, path);
  if (bytes.size() >= 2 && bytes[0] == 0xff && bytes[1] == 0xd8)
    return DecodeJpeg(bytes, mode, path);
  throw std::runtime_error("Unsupported image format: " + path.u8string());
}
void WriteImage(const fs::path& path, ImageView image, int png_compression) {
  if (image.Empty())
    throw std::runtime_error("Cannot write empty image: " + path.u8string());
  if (image.channels != 1 && image.channels != 3)
    throw std::runtime_error("WriteImage requires 1 or 3 channels: " + path.u8string());
  if (image.type != PixelType::U8 && image.type != PixelType::U16)
    throw std::runtime_error("WriteImage requires U8 or U16 pixels: " + path.u8string());

  std::vector<uint8_t> bytes;
  const std::string ext = LowerExt(path);
  if (ext == ".gsmk") {
    EncodeGsmk(image, bytes, path);
  } else if (ext == ".png") {
    std::vector<png_bytep> row_ptrs;
    char err[256]{};
    PngWriteGuard guard;
    if (!EncodePngRaw(&guard, image, png_compression, &bytes, &row_ptrs, err))
      throw std::runtime_error("Cannot encode PNG " + path.u8string() + ": " + err);
  } else if (ext == ".jpg" || ext == ".jpeg") {
    if (image.type != PixelType::U8)
      throw std::runtime_error("JPEG output requires U8 image: " + path.u8string());
    char err[JMSG_LENGTH_MAX]{};
    std::vector<uint8_t> swapped;
    const uint8_t* ptr = static_cast<const uint8_t*>(image.data);
#ifndef JCS_EXTENSIONS
    if (image.channels == 3) {
      Image tmp = SwapRedBlue(image);
      swapped = std::move(tmp.bytes);
      ptr = swapped.data();
    }
#endif
    JpegCompGuard guard;
    if (!EncodeJpegRaw(&guard, ptr, image.width, image.height, image.channels, 95, err))
      throw std::runtime_error("Cannot encode JPEG " + path.u8string() + ": " + err);
    bytes.assign(guard.mem_buf, guard.mem_buf + guard.mem_size);
  } else {
    throw std::runtime_error("Unsupported image output extension: " + path.u8string());
  }

  std::ofstream stream(path, std::ios::binary);
  if (!stream && !path.parent_path().empty()) {
    fs::create_directories(path.parent_path());
    stream.open(path, std::ios::binary);
  }
  stream.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
  stream.close();
  if (!stream)
    throw std::runtime_error("Cannot write image: " + path.u8string());
}

Json Scene::ToJson() const {
  Json exposures = Json::array();
  for (const auto& e : images)
    exposures.push_back(
        {{"id", e.id},
         {"camera", e.camera},
         {"name", e.name},
         {"source", e.source.u8string()},
         {"frame", e.frame},
         {"week", e.week},
         {"seconds", e.seconds},
         {"pose_seconds", e.pose_seconds},
         {"navigation_raw", {e.navigation_raw.x(), e.navigation_raw.y(), e.navigation_raw.z()}},
         {"source_file", e.source_file}});
  return {{"inputs", SceneInputs::ToJson()},
          {"cameras", {cameras[0].ToJson(), cameras[1].ToJson()}},
          {"images", exposures},
          {"sources", sources}};
}
Json SceneInputs::ToJson() const {
  Json folders = Json::array();
  for (const auto& folder : photos)
    folders.push_back(folder.u8string());
  Json out = {{"project", project.u8string()},
              {"photos", folders},
              {"camera_positions", camera_positions.u8string()},
              {"navigation", navigation.u8string()},
              {"enh", enh.u8string()},
              {"las", las.u8string()}};
  if (!camera_calib.empty())
    out["camera_calib"] = camera_calib.u8string();
  return out;
}
SceneInputs SceneInputs::FromJson(const Json& v) {
  auto path = [&](const char* key) { return fs::u8path(v.at(key).get<std::string>()); };
  SceneInputs s;
  s.project = path("project");
  if (v.contains("camera_calib") && !v.at("camera_calib").is_null())
    s.camera_calib = fs::u8path(v.at("camera_calib").get<std::string>());
  s.camera_positions = path("camera_positions");
  s.navigation = path("navigation");
  s.enh = path("enh");
  s.las = path("las");
  for (const auto& folder : v.at("photos"))
    s.photos.push_back(fs::u8path(folder.get<std::string>()));
  return s;
}
Scene Scene::FromJson(const Json& v) {
  Scene s;
  static_cast<SceneInputs&>(s) = SceneInputs::FromJson(v.at("inputs"));
  s.sources = v.at("sources");
  for (int i = 0; i < 2; ++i)
    s.cameras[i] = Camera::FromJson(v.at("cameras")[i]);
  for (const auto& row : v.at("images")) {
    const auto n = row.at("navigation_raw").get<std::array<double, 3>>();
    s.images.push_back({row.at("id"), row.at("camera"), row.at("name"),
                        fs::u8path(row.at("source").get<std::string>()), row.at("frame"),
                        row.at("week"), row.at("seconds"), row.at("pose_seconds"),
                        Eigen::Vector3d(n[0], n[1], n[2]), row.at("source_file")});
  }
  return s;
}
namespace {
fs::path RequireFile(const fs::path& path, const char* what) {
  if (path.empty())
    throw std::runtime_error(std::string("Missing ") + what + " path");
  if (!fs::is_regular_file(path))
    throw std::runtime_error(std::string("Missing ") + what + ": " + path.u8string());
  return fs::weakly_canonical(path);
}
Camera BuildFisheyeCamera(const std::string& label, int width, int height, double pixel,
                              double focal, double principal_x, double principal_y, double k1,
                              double k2, double k3, double p3) {
  if (width <= 0 || height <= 0 || !std::isfinite(pixel) || pixel <= 0 || !std::isfinite(focal) ||
      focal <= 0 || !std::isfinite(principal_x) || !std::isfinite(principal_y) ||
      !std::isfinite(k1) || !std::isfinite(k2) || !std::isfinite(k3) || !std::isfinite(p3)) {
    throw std::runtime_error("Invalid physical camera calibration");
  }
  Camera c;
  c.label = label;
  c.width = width;
  c.height = height;
  c.principal_offset = {principal_x / pixel, principal_y / pixel};
  c.params = {focal / pixel,
              focal / pixel,
              c.width / 2. + c.principal_offset[0],
              c.height / 2. + c.principal_offset[1],
              k1,
              k2,
              k3,
              p3};
  c.Radius();
  return c;
}
}  // namespace
Scene ReadScene(const SceneInputs& inputs) {
  Scene s;
  const bool has_project = !inputs.project.empty();
  const bool has_calib = !inputs.camera_calib.empty();
  if (has_project == has_calib) {
    throw std::runtime_error(has_project ? "Specify either .pro project or camera_calib, not both"
                                         : "Missing .pro project or camera_calib path");
  }
  if (has_project) {
    s.project = RequireFile(inputs.project, ".pro project");
    if (!PathEqualIgnoreCase(s.project.extension(), ".pro"))
      throw std::runtime_error("Expected a .pro project: " + s.project.u8string());
  } else {
    s.camera_calib = RequireFile(inputs.camera_calib, "camera calibration JSON");
  }
  s.camera_positions = RequireFile(inputs.camera_positions, "CameraPos");
  s.navigation = RequireFile(inputs.navigation, "navigation (_pos.txt)");
  s.enh = RequireFile(inputs.enh, "ENH navigation (_pos_ENH.txt)");
  s.las = RequireFile(inputs.las, "LAS");
  if (inputs.photos.empty())
    throw std::runtime_error("Missing photo directory");
  for (const auto& folder : inputs.photos) {
    if (!fs::is_directory(folder))
      throw std::runtime_error("Missing photo directory: " + folder.u8string());
    s.photos.push_back(fs::weakly_canonical(folder));
  }
  if (has_project) {
    Log("PCC project: " + s.project.u8string());
    const auto pro = ReadJson(s.project);
    std::set<std::string> labels;
    for (const auto& device : pro.at("cameraDevices").at("devices")) {
      auto label = device.at("deviceId").get<std::string>();
      if (label.rfind("camera_", 0) == 0)
        label = label.substr(7);
      if (label != "L" && label != "R")
        continue;
      if (!labels.insert(label).second)
        throw std::runtime_error("Duplicate camera calibration");
      const auto& b = device.at("dataBasicParams");
      const auto& p = device.at("dataSensorParams");
      s.cameras[label == "L" ? 0 : 1] = BuildFisheyeCamera(
          label, b.at("photoWidth"), b.at("photoHeight"), b.at("pixelSize"), b.at("focalLength"),
          p.at("principalX"), p.at("principalY"), p.at("k1"), p.at("k2"), p.at("k3"), p.at("p3"));
    }
    if (labels.size() != 2)
      throw std::runtime_error("Missing L/R calibration");
  } else {
    Log("Camera calibration JSON: " + s.camera_calib.u8string());
    const auto calib = ReadJson(s.camera_calib);
    if (!calib.is_object() || !calib.contains("left") || !calib.contains("right") ||
        !calib.at("left").is_object() || !calib.at("right").is_object()) {
      throw std::runtime_error("Camera calibration JSON must contain left and right objects");
    }
    auto parse_side = [](const std::string& label, const Json& j) {
      if (!j.at("photo_width").is_number_integer() || !j.at("photo_height").is_number_integer())
        throw std::runtime_error("Camera calibration photo_width/photo_height must be integers");
      return BuildFisheyeCamera(label, j.at("photo_width").get<int>(),
                                j.at("photo_height").get<int>(), j.at("pixel_size").get<double>(),
                                j.at("focal_length").get<double>(),
                                j.at("principal_x").get<double>(),
                                j.at("principal_y").get<double>(), j.at("k1").get<double>(),
                                j.at("k2").get<double>(), j.at("k3").get<double>(),
                                j.at("p3").get<double>());
    };
    s.cameras[0] = parse_side("L", calib.at("left"));
    s.cameras[1] = parse_side("R", calib.at("right"));
  }
  const auto& pos = s.camera_positions;
  std::ifstream stream(pos);
  if (!stream)
    throw std::runtime_error("Cannot read camera positions: " + pos.u8string());
  struct Position {
    int week;
    double seconds;
    Eigen::Vector3d center;
  };
  std::map<std::string, Position> positions;
  std::string line;
  while (std::getline(stream, line)) {
    if (line.substr(0, 3) == "\xef\xbb\xbf")
      line.erase(0, 3);
    if (line.find_first_not_of(" \t\r") == std::string::npos)
      continue;
    std::istringstream fields(line);
    std::string name, extra;
    int raw, week;
    double sec, x, y, z;
    std::array<double, 4> q;
    if (!(fields >> name >> raw >> week >> sec >> x >> y >> z >> q[0] >> q[1] >> q[2] >> q[3]) ||
        (fields >> extra))
      throw std::runtime_error("Expected 11 CameraPos fields");
    double norm = 0;
    for (double a : q)
      norm += a * a;
    if (!std::isfinite(sec) || !Eigen::Vector3d(x, y, z).allFinite() || norm < .99 * .99 ||
        norm > 1.01 * 1.01)
      throw std::runtime_error("Invalid CameraPos record");
    if (!positions.emplace(name, Position{week, sec, {x, y, z}}).second)
      throw std::runtime_error("Duplicate camera position: " + name);
  }
  auto to_lower_ascii = [](std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return char(std::tolower(c)); });
    return s;
  };
  std::map<std::string, std::string> lower_to_canonical;
  for (const auto& [canonical, entry] : positions) {
    (void)entry;
    if (!lower_to_canonical.emplace(to_lower_ascii(canonical), canonical).second)
      throw std::runtime_error("Duplicate case-insensitive camera position: " + canonical);
  }
  // Pose-bound JPEGs by file name; the lens comes from the name, not from the folder. A photo
  // directory holding pose-bound JPEGs at its top level is read flat, which keeps derived
  // copies in its subfolders (enhanced/, Imageout/) out; otherwise its whole tree is read.
  auto pose_bound = [&](const fs::directory_entry& row, std::string& name) {
    if (!row.is_regular_file())
      return false;
    const auto ext = to_lower_ascii(row.path().extension().u8string());
    if (ext != ".jpg" && ext != ".jpeg")
      return false;
    const std::string raw_name = row.path().filename().u8string();
    auto it = positions.find(raw_name);
    if (it != positions.end()) {
      name = it->first;
    } else {
      const auto ci_it = lower_to_canonical.find(to_lower_ascii(raw_name));
      if (ci_it == lower_to_canonical.end())
        return false;
      name = ci_it->second;
    }
    int frame;
    std::string label;
    TimeName(name, frame, label);
    return label == "L" || label == "R";
  };
  std::map<std::string, fs::path> files;
  for (const auto& folder : s.photos) {
    std::vector<std::pair<std::string, fs::path>> found;
    std::string name;
    for (const auto& row : fs::directory_iterator(folder))
      if (pose_bound(row, name))
        found.emplace_back(name, row.path());
    const bool flat = !found.empty();
    if (!flat)
      for (const auto& row : fs::recursive_directory_iterator(folder))
        if (pose_bound(row, name))
          found.emplace_back(name, row.path());
    Log("Photos: " + std::to_string(found.size()) + (flat ? " flat in " : " under ") +
        folder.u8string());
    for (const auto& [file, path] : found)
      if (!files.emplace(file, path).second)
        throw std::runtime_error("Ambiguous exposure: " + path.u8string() + " and " +
                                 files.at(file).u8string());
  }
  std::set<std::pair<std::string, int>> frames;
  for (const auto& [name, position] : positions) {
    int frame;
    std::string label;
    const auto [week, seconds] = TimeName(name, frame, label);
    if (label != "L" && label != "R")
      continue;
    const auto found = files.find(name);
    if (found == files.end())
      throw std::runtime_error("Pose-bound image missing: " + name);
    const auto& path = found->second;
    if (!frames.emplace(label, frame).second)
      throw std::runtime_error("Ambiguous exposure: " + name);
    if (position.week != week)
      throw std::runtime_error("Image and CameraPos week differ");
    const uint32_t cid = label == "L" ? 0 : 1;
    const auto header = ReadJpegMetadata(path);
    const auto& c = s.cameras[cid];
    if (header.width != c.width || header.height != c.height || header.orientation != 1)
      throw std::runtime_error("Unexpected JPEG size/orientation: " + path.u8string());
    // Delivered names depend only on the lens, never on the caller's folder layout.
    s.images.push_back({0, cid, label + "/" + name, fs::absolute(path), frame, week, seconds,
                        position.seconds, position.center, FileMetadata(path)});
  }
  if (s.images.size() < 3)
    throw std::runtime_error("Too few eligible L/R exposures");
  std::sort(s.images.begin(), s.images.end(), [](const Exposure& a, const Exposure& b) {
    return std::tie(a.week, a.seconds, a.camera, a.name) <
           std::tie(b.week, b.seconds, b.camera, b.name);
  });
  for (uint32_t i = 0; i < s.images.size(); ++i)
    s.images[i].id = i;
  s.sources = {{has_project ? "project" : "camera_calib",
                FileMetadata(has_project ? s.project : s.camera_calib)},
               {"camera_positions", FileMetadata(s.camera_positions)},
               {"navigation", FileMetadata(s.navigation)},
               {"enh", FileMetadata(s.enh)},
               {"las", FileMetadata(s.las)}};
  return s;
}
namespace {
struct NavigationRow {
  int week;
  double time;
  Eigen::Vector3d point;
  bool has_attitude = false;
  Eigen::Quaterniond body_to_enh = Eigen::Quaterniond::Identity();
};
// Navigation rows and the fitted ECEF-to-LAS-frame conversion of their positions.
struct Navigation {
  std::vector<NavigationRow> rows;
  std::vector<Eigen::Vector3d> enh;
  Eigen::Vector3d center;
  Eigen::Vector3d enh_origin;
  Similarity conversion;
};
std::shared_ptr<const Navigation> ReadNavigation(const Scene& scene) {
  using Row = NavigationRow;
  struct CacheKey {
    fs::path nav_path;
    Json nav_meta;
    fs::path enh_path;
    Json enh_meta;
  };
  static std::mutex cache_mutex;
  static CacheKey cached_key;
  static std::shared_ptr<const Navigation> cached_nav;

  const Json nav_meta = FileMetadata(scene.navigation);
  const Json enh_meta = FileMetadata(scene.enh);
  std::shared_ptr<const Navigation> nav;
  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    if (cached_nav && cached_key.nav_path == scene.navigation &&
        cached_key.enh_path == scene.enh && cached_key.nav_meta == nav_meta &&
        cached_key.enh_meta == enh_meta) {
      nav = cached_nav;
    }
  }
  if (!nav) {
    auto read = [](const fs::path& file) {
      std::ifstream stream(file);
      if (!stream)
        throw std::runtime_error("Cannot read navigation: " + file.u8string());
      std::vector<Row> rows;
      std::string line;
      bool first_line = true;
      while (std::getline(stream, line)) {
        if (first_line) {
          first_line = false;
          if (line.size() >= 3 && line[0] == '\xef' && line[1] == '\xbb' && line[2] == '\xbf')
            line.erase(0, 3);
        }
        if (line.find_first_not_of(" \t\r") == std::string::npos)
          continue;
        std::istringstream fields(line);
        Row r;
        double x, y, z;
        if (!(fields >> r.week >> r.time >> x >> y >> z))
          throw std::runtime_error("Invalid navigation row");
        r.point = {x, y, z};
        if (!r.point.allFinite() || !std::isfinite(r.time))
          throw std::runtime_error("Nonfinite navigation row");
        const std::streampos after_xyz = fields.tellg();
        std::string extra_token;
        if (fields >> extra_token) {
          fields.clear();
          fields.seekg(after_xyz);
          double vx, vy, vz, pitch_deg, roll_deg, yaw_deg;
          if (!(fields >> vx >> vy >> vz >> pitch_deg >> roll_deg >> yaw_deg))
            throw std::runtime_error("Malformed navigation velocity/attitude columns");
          if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz) ||
              !std::isfinite(pitch_deg) || !std::isfinite(roll_deg) || !std::isfinite(yaw_deg))
            throw std::runtime_error("Nonfinite navigation velocity/attitude");
          const double rx = pitch_deg * Pi / 180.0;
          const double ry = roll_deg * Pi / 180.0;
          const double rz = yaw_deg * Pi / 180.0;
          const Eigen::Matrix3d rot =
              (Eigen::AngleAxisd(rz, Eigen::Vector3d::UnitZ()) *
               Eigen::AngleAxisd(rx, Eigen::Vector3d::UnitX()) *
               Eigen::AngleAxisd(ry, Eigen::Vector3d::UnitY()))
                  .toRotationMatrix();
          r.body_to_enh = Eigen::Quaterniond(rot).normalized();
          r.has_attitude = true;
        }
        rows.push_back(r);
      }
      return rows;
    };
    auto a = read(scene.navigation), b = read(scene.enh);
    if (a.size() != b.size() || a.size() < 3)
      throw std::runtime_error("Navigation row identities differ");
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    for (const auto& row : a)
      center += row.point;
    center /= double(a.size());
    std::vector<Eigen::Vector3d> source, target;
    double low = INFINITY, high = -INFINITY;
    Eigen::Matrix3d spread = Eigen::Matrix3d::Zero();
    for (size_t i = 0; i < a.size(); ++i) {
      if (a[i].week != b[i].week || a[i].week != a[0].week ||
          (i && (a[i].time <= a[i - 1].time || b[i].time <= b[i - 1].time)))
        throw std::runtime_error("Invalid navigation identity/time sequence");
      low = std::min(low, a[i].time - b[i].time);
      high = std::max(high, a[i].time - b[i].time);
      source.push_back(a[i].point - center);
      target.push_back(b[i].point - b[0].point);
      spread += source.back() * source.back().transpose();
    }
    if (high - low > .02)
      throw std::runtime_error("Navigation timestamps have inconsistent row offsets");
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(spread);
    if (eig.eigenvalues()[1] < eig.eigenvalues()[2] * 1e-8)
      throw std::runtime_error("Collinear navigation cannot establish the LAS frame");
    const auto conversion = FitSimilarity(source, target);
    if (std::abs(conversion.scale - 1) > .001)
      throw std::runtime_error("Navigation coordinate conversion scale differs from unity");
    for (size_t i = 0; i < source.size(); ++i)
      if ((conversion.Apply(source[i]) - target[i]).norm() > .02)
        throw std::runtime_error("Navigation frame conversion error exceeds 2 cm");
    const Eigen::Vector3d enh_origin = b[0].point;
    auto fresh = std::make_shared<Navigation>(
        Navigation{std::move(a), std::move(target), center, enh_origin, conversion});
    {
      std::lock_guard<std::mutex> lock(cache_mutex);
      cached_key = {scene.navigation, nav_meta, scene.enh, enh_meta};
      cached_nav = fresh;
    }
    nav = std::move(fresh);
  }
  for (const auto& image : scene.images)
    if (image.week != nav->rows[0].week)
      throw std::runtime_error("Camera and navigation GPS week differ");
  return nav;
}
template <class Accessor>
Eigen::Vector3d InterpolateNavigation(const std::vector<NavigationRow>& rows, Accessor point_at,
                                      double time) {
  if (time < rows.front().time || time > rows.back().time)
    throw std::runtime_error("Exposure time outside navigation trajectory");
  const auto next = std::upper_bound(rows.begin(), rows.end(), time,
                                     [](double t, const NavigationRow& r) { return t < r.time; });
  if (next == rows.end())
    return point_at(rows.size() - 1);
  const size_t hi = size_t(next - rows.begin()), lo = hi - 1;
  const double alpha = (time - rows[lo].time) / (rows[hi].time - rows[lo].time);
  return point_at(lo) + (point_at(hi) - point_at(lo)) * alpha;
}
Eigen::Quaterniond InterpolateAttitude(const std::vector<NavigationRow>& rows, double time) {
  if (time < rows.front().time || time > rows.back().time)
    throw std::runtime_error("Exposure time outside navigation trajectory");
  const auto next = std::upper_bound(rows.begin(), rows.end(), time,
                                     [](double t, const NavigationRow& r) { return t < r.time; });
  if (next == rows.end())
    return rows.back().body_to_enh;
  const size_t hi = size_t(next - rows.begin()), lo = hi - 1;
  const double alpha = (time - rows[lo].time) / (rows[hi].time - rows[lo].time);
  const Eigen::Quaterniond q0 = rows[lo].body_to_enh;
  Eigen::Quaterniond q1 = rows[hi].body_to_enh;
  if (q0.dot(q1) < 0)
    q1.coeffs() = -q1.coeffs();
  return q0.slerp(alpha, q1).normalized();
}
}  // namespace
std::vector<Eigen::Vector3d> NavigationPositions(const Scene& scene) {
  const auto navigation = ReadNavigation(scene);
  std::vector<Eigen::Vector3d> positions;
  for (const auto& image : scene.images)
    positions.push_back(navigation->conversion.Apply(image.navigation_raw - navigation->center));
  return positions;
}
LasHeader ReadSceneLas(const Scene& scene) {
  auto header = ReadLasHeader(scene.las);
  const Eigen::Vector3d margin = Eigen::Vector3d::Constant(2);
  auto contains = [&](const Eigen::Vector3d& p) {
    return ((p - (header.file_lower - margin)).array() >= 0).all() &&
           (((header.file_upper + margin) - p).array() >= 0).all();
  };
  // A LAS whose bounds hold most raw (ECEF) exposure positions is in ECEF; it takes the same
  // conversion as the navigation, into the frame a local LAS is already in.
  size_t ecef_inside = 0;
  for (const auto& image : scene.images)
    ecef_inside += contains(image.navigation_raw);
  const auto navigation = ReadNavigation(scene);
  if (2 * ecef_inside > scene.images.size()) {
    Similarity frame = navigation->conversion;
    frame.translation -= frame.scale * (frame.rotation * navigation->center);
    ConvertLasFrame(header, frame, "ecef_to_navigation_enh");
    header.metadata["frame_exposures_inside"] = ecef_inside;
    return header;
  }
  // A LAS whose bounds hold most absolute ENH exposure positions (and more than zeroed local ENH)
  // is shifted by -ENH[0] into the same local navigation ENH frame.
  size_t local_inside = 0, enh_inside = 0;
  for (const auto& image : scene.images) {
    const Eigen::Vector3d local =
        navigation->conversion.Apply(image.navigation_raw - navigation->center);
    local_inside += contains(local);
    enh_inside += contains(local + navigation->enh_origin);
  }
  if (2 * enh_inside > scene.images.size() && enh_inside > local_inside) {
    Similarity frame;
    frame.translation = -navigation->enh_origin;
    ConvertLasFrame(header, frame, "enh_to_navigation_enh");
    header.metadata["frame_exposures_inside"] = enh_inside;
    return header;
  }
  return header;
}
std::vector<Eigen::Vector3d> NavigationVelocities(const Scene& scene) {
  constexpr double half_window = .05;
  const auto navigation = ReadNavigation(scene);
  const auto& rows = navigation->rows;
  auto at = [&](double time) {
    return InterpolateNavigation(rows, [&](size_t idx) { return rows[idx].point; }, time);
  };
  std::vector<Eigen::Vector3d> velocities;
  for (const auto& image : scene.images) {
    const double low = std::max(rows.front().time, image.pose_seconds - half_window),
                 high = std::min(rows.back().time, image.pose_seconds + half_window);
    if (high - low < half_window)
      throw std::runtime_error("Navigation trajectory does not bracket exposure: " + image.name);
    velocities.push_back(navigation->conversion.scale *
                         (navigation->conversion.rotation * (at(high) - at(low))) / (high - low));
  }
  return velocities;
}
ExposureKinematics ReadExposureKinematics(const Scene& scene, double time_offset_s,
                                          std::array<double, 2> half_window_s,
                                          std::optional<double> omega_time_offset_s) {
  const auto navigation = ReadNavigation(scene);
  const auto& rows = navigation->rows;
  auto at = [&](double time) {
    return InterpolateNavigation(rows, [&](size_t idx) { return navigation->enh[idx]; }, time);
  };
  ExposureKinematics result;
  result.velocity.reserve(scene.images.size());
  result.lever_arm.reserve(scene.images.size());
  result.body_position.reserve(scene.images.size());
  result.has_attitude =
      std::all_of(rows.begin(), rows.end(), [](const NavigationRow& r) { return r.has_attitude; });
  if (result.has_attitude) {
    result.body_rotation.reserve(scene.images.size());
    result.omega_world.reserve(scene.images.size());
  }
  const double resolved_omega_offset = omega_time_offset_s.value_or(time_offset_s);
  for (const auto& image : scene.images) {
    const size_t cid = image.camera < 2 ? size_t(image.camera) : 0;
    const double hw = std::clamp(half_window_s[cid], 0.005, 0.025);
    const double t_pos = image.pose_seconds;
    const double t_eff = std::clamp(t_pos + time_offset_s, rows.front().time, rows.back().time);
    const double low = std::max(rows.front().time, t_eff - hw),
                 high = std::min(rows.back().time, t_eff + hw);
    if (high - low < 0.5 * hw)
      throw std::runtime_error("Navigation trajectory does not bracket exposure: " + image.name);
    const Eigen::Vector3d body_at_pos = at(t_pos);
    result.velocity.push_back((at(high) - at(low)) / (high - low));
    const Eigen::Vector3d lens =
        navigation->conversion.Apply(image.navigation_raw - navigation->center);
    result.lever_arm.push_back(lens - body_at_pos);
    result.body_position.push_back(at(t_eff));
    if (result.has_attitude) {
      result.body_rotation.push_back(InterpolateAttitude(rows, t_eff));
      const double t_omega =
          std::clamp(t_pos + resolved_omega_offset, rows.front().time, rows.back().time);
      const double low_w = std::max(rows.front().time, t_omega - hw),
                   high_w = std::min(rows.back().time, t_omega + hw);
      if (high_w - low_w < 0.5 * hw)
        throw std::runtime_error("Navigation trajectory does not bracket exposure: " + image.name);
      const Eigen::Quaterniond q_lo = InterpolateAttitude(rows, low_w);
      const Eigen::Quaterniond q_hi = InterpolateAttitude(rows, high_w);
      Eigen::Quaterniond q_rel = (q_lo * q_hi.conjugate()).normalized();
      if (q_rel.w() < 0)
        q_rel.coeffs() = -q_rel.coeffs();
      const Eigen::AngleAxisd aa(q_rel);
      result.omega_world.push_back(aa.angle() * aa.axis() / (high_w - low_w));
    }
  }
  return result;
}
ImuLensConsistency EvaluateLensImuConsistency(
    const Scene& scene, const Reconstruction& model,
    const std::vector<Eigen::Quaterniond>& body_rotation, uint32_t cid,
    bool always_compute_relative) {
  ImuLensConsistency out;
  if (cid >= 2 || body_rotation.size() != model.images.size() ||
      scene.images.size() != model.images.size())
    return out;
  std::vector<uint32_t> ids;
  std::vector<Eigen::Quaterniond> samples;
  for (uint32_t i = 0; i < model.images.size(); ++i) {
    if (model.images[i].registered && model.images[i].camera == cid &&
        body_rotation[i].coeffs().allFinite()) {
      ids.push_back(i);
      samples.push_back((model.images[i].pose.Rotation() * body_rotation[i]).normalized());
    }
  }
  if (samples.size() < 8)
    return out;
  out.sufficient = true;

  auto fit_markley = [&](double gate_deg, Eigen::Quaterniond& q_out) -> bool {
    std::vector<uint8_t> inlier(samples.size(), 1);
    q_out = Eigen::Quaterniond::Identity();
    for (int pass = 0; pass < 3; ++pass) {
      Eigen::Matrix4d sum = Eigen::Matrix4d::Zero();
      size_t count = 0;
      for (size_t k = 0; k < samples.size(); ++k)
        if (inlier[k]) {
          sum += samples[k].coeffs() * samples[k].coeffs().transpose();
          ++count;
        }
      if (count < 4)
        return false;
      const Eigen::Vector4d eig =
          Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d>(sum).eigenvectors().col(3);
      q_out = Eigen::Quaterniond(eig[3], eig[0], eig[1], eig[2]).normalized();
      for (size_t k = 0; k < samples.size(); ++k)
        inlier[k] = samples[k].angularDistance(q_out) <= gate_deg * Pi / 180.0;
    }
    return true;
  };

  Eigen::Quaterniond q_mean = Eigen::Quaterniond::Identity();
  if (!fit_markley(5.0, q_mean) && !fit_markley(12.0, q_mean))
    return out;

  std::vector<double> errors_deg;
  errors_deg.reserve(samples.size());
  for (const auto& q : samples)
    errors_deg.push_back(q.angularDistance(q_mean) * 180.0 / Pi);
  out.boresight = q_mean;
  out.global_median_deg = Quantile(errors_deg, .5);
  const bool global_ok = (out.global_median_deg <= 2.0);
  if (global_ok) {
    out.verified = true;
    if (!always_compute_relative)
      return out;
  }
  if (!always_compute_relative && out.global_median_deg > 8.0)
    return out;

  // Drift-invariant short-window relative check for globally bent SLAM trajectories:
  // Q(t) = R_cam(t) * R_body(t) varies slowly with world SLAM yaw bend, so consecutive same-lens
  // excited turns (dt <= 5 s, camera rotation >= 2 deg) still match within 1.0 deg and <= 25% of
  // camera rotation, whereas wrong-convention or static-identity IMUs fail decisively.
  std::sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) {
    const double ta = ExposureTime(scene.images[a]);
    const double tb = ExposureTime(scene.images[b]);
    return ta != tb ? ta < tb : a < b;
  });
  std::vector<double> rel_errs, cam_rots;
  rel_errs.reserve(ids.size());
  cam_rots.reserve(ids.size());
  for (size_t k = 1; k < ids.size(); ++k) {
    const uint32_t a = ids[k - 1], b = ids[k];
    const double dt = ExposureTime(scene.images[b]) - ExposureTime(scene.images[a]);
    if (!(dt > 0.0) || dt > 5.0)
      continue;
    const Eigen::Quaterniond ra = model.images[a].pose.Rotation();
    const Eigen::Quaterniond rb = model.images[b].pose.Rotation();
    const double cam_rot_deg = ra.angularDistance(rb) * 180.0 / Pi;
    if (cam_rot_deg < 2.0)
      continue;
    const Eigen::Quaterniond qa = (ra * body_rotation[a]).normalized();
    const Eigen::Quaterniond qb = (rb * body_rotation[b]).normalized();
    rel_errs.push_back(qa.angularDistance(qb) * 180.0 / Pi);
    cam_rots.push_back(cam_rot_deg);
  }
  if (rel_errs.size() >= 8) {
    out.relative_median_deg = Quantile(rel_errs, .5);
    const double cam_rot_med = Quantile(cam_rots, .5);
    if (!global_ok && out.global_median_deg <= 8.0 && out.relative_median_deg <= 1.0 &&
        out.relative_median_deg <= 0.25 * cam_rot_med) {
      out.verified = true;
      out.verified_via_relative = true;
    }
  }
  return out;
}

double EstimateImuTimeOffset(const Scene& scene, const Reconstruction& model, Json& report) {
  constexpr double MaxSearchOffset = 0.08, BoundaryMargin = 0.002, HalfWindow = 0.02;
  const auto navigation = ReadNavigation(scene);
  const auto& rows = navigation->rows;
  const bool has_attitude =
      std::all_of(rows.begin(), rows.end(), [](const NavigationRow& r) { return r.has_attitude; });
  if (!has_attitude) {
    report = {{"used", false}, {"offset_s", 0.0}, {"reason", "no_attitude"}};
    return 0.0;
  }
  double min_t = INFINITY, max_t = -INFINITY;
  size_t reg_count = 0;
  for (uint32_t i = 0; i < model.images.size(); ++i)
    if (model.images[i].registered) {
      min_t = std::min(min_t, scene.images[i].pose_seconds);
      max_t = std::max(max_t, scene.images[i].pose_seconds);
      ++reg_count;
    }
  if (reg_count < 8) {
    report = {{"used", false}, {"offset_s", 0.0}, {"reason", "too_few_registered_images"}};
    return 0.0;
  }
  const double min_dt = std::max(-MaxSearchOffset, rows.front().time + HalfWindow - min_t);
  const double max_dt = std::min(MaxSearchOffset, rows.back().time - HalfWindow - max_t);
  if (min_dt > 0.0 || max_dt < 0.0 || max_dt - min_dt < 0.01) {
    report = {{"used", false}, {"offset_s", 0.0}, {"reason", "insufficient_trajectory_margin"}};
    return 0.0;
  }
  struct EvalResult {
    bool global_ok = false;
    bool rel_ok = false;
    double global_combined = INFINITY;
    double rel_combined = INFINITY;
    std::array<double, 2> per_lens_global{-1.0, -1.0};
    std::array<double, 2> per_lens_rel{-1.0, -1.0};
  };
  auto evaluate = [&](double dt) -> EvalResult {
    EvalResult res;
    std::vector<Eigen::Quaterniond> body_rot(model.images.size(), Eigen::Quaterniond::Identity());
    for (uint32_t i = 0; i < model.images.size(); ++i)
      if (model.images[i].registered) {
        const double t =
            std::clamp(scene.images[i].pose_seconds + dt, rows.front().time, rows.back().time);
        body_rot[i] = InterpolateAttitude(rows, t);
      }
    std::array<ImuLensConsistency, 2> lens_res;
    size_t sufficient_lenses = 0;
    bool all_global_ok = true;
    bool all_rel_ok = true;
    std::vector<double> all_global_errors;
    std::vector<double> all_rel_scores;
    for (uint32_t cid = 0; cid < 2; ++cid) {
      lens_res[cid] = EvaluateLensImuConsistency(scene, model, body_rot, cid, true);
      if (!lens_res[cid].sufficient)
        continue;
      ++sufficient_lenses;
      res.per_lens_global[cid] = lens_res[cid].global_median_deg;
      res.per_lens_rel[cid] = lens_res[cid].relative_median_deg;
      if (!(lens_res[cid].global_median_deg >= 0.0 && lens_res[cid].global_median_deg <= 2.0))
        all_global_ok = false;
      if (!(lens_res[cid].verified && lens_res[cid].relative_median_deg >= 0.0))
        all_rel_ok = false;
      if (lens_res[cid].global_median_deg >= 0.0) {
        for (uint32_t i = 0; i < model.images.size(); ++i)
          if (model.images[i].registered && model.images[i].camera == cid) {
            const Eigen::Quaterniond q =
                (model.images[i].pose.Rotation() * body_rot[i]).normalized();
            all_global_errors.push_back(q.angularDistance(lens_res[cid].boresight) * 180.0 / Pi);
          }
      }
      if (lens_res[cid].relative_median_deg >= 0.0)
        all_rel_scores.push_back(lens_res[cid].relative_median_deg);
    }
    if (!all_global_errors.empty())
      res.global_combined = Quantile(all_global_errors, .5);
    if (all_rel_scores.size() == sufficient_lenses && sufficient_lenses > 0)
      res.rel_combined = Quantile(all_rel_scores, .5);
    res.global_ok = sufficient_lenses > 0 && all_global_ok && std::isfinite(res.global_combined);
    res.rel_ok = sufficient_lenses > 0 && all_rel_ok && std::isfinite(res.rel_combined);
    return res;
  };
  const EvalResult base = evaluate(0.0);
  double best_global_dt = 0.0;
  EvalResult best_global = base.global_ok ? base : EvalResult{};
  double best_rel_dt = 0.0;
  EvalResult best_rel = base.rel_ok ? base : EvalResult{};
  for (double dt = min_dt; dt <= max_dt + 1e-9; dt += 0.002) {
    const EvalResult r = evaluate(dt);
    if (r.global_ok && r.global_combined < best_global.global_combined) {
      best_global = r;
      best_global_dt = dt;
    }
    if (r.rel_ok && r.rel_combined < best_rel.rel_combined) {
      best_rel = r;
      best_rel_dt = dt;
    }
  }
  // Lock a single apples-to-apples scoring metric across all dt candidates (including dt = 0) so
  // crossing the 2.0 deg global boundary can never mix global scatter with smaller relative deltas.
  const bool use_relative = !(base.global_ok || best_global.global_ok);
  if (use_relative && !best_rel.rel_ok) {
    report = {{"used", false},
              {"offset_s", 0.0},
              {"per_lens_before_deg", base.per_lens_global},
              {"reason", "attitude_unverified"}};
    return 0.0;
  }
  auto is_ok = [&](const EvalResult& r) { return use_relative ? r.rel_ok : r.global_ok; };
  auto score_of = [&](const EvalResult& r) {
    return use_relative ? r.rel_combined : r.global_combined;
  };
  auto per_lens_of = [&](const EvalResult& r) {
    return use_relative ? r.per_lens_rel : r.per_lens_global;
  };

  double best_dt = use_relative ? best_rel_dt : best_global_dt;
  EvalResult best_res = use_relative ? best_rel : best_global;
  const double fine_lo = std::max(min_dt, best_dt - 0.003);
  const double fine_hi = std::min(max_dt, best_dt + 0.003);
  for (double dt = fine_lo; dt <= fine_hi + 1e-9; dt += 0.0005) {
    const EvalResult r = evaluate(dt);
    if (is_ok(r) && score_of(r) < score_of(best_res)) {
      best_res = r;
      best_dt = dt;
    }
  }
  const double base_score = score_of(base);
  const double best_score = score_of(best_res);
  const auto base_per_lens = per_lens_of(base);
  const auto best_per_lens = per_lens_of(best_res);
  const bool interior = best_dt > min_dt + BoundaryMargin && best_dt < max_dt - BoundaryMargin;
  const bool base_finite = std::isfinite(base_score);
  const double abs_gain = base_finite ? (base_score - best_score) : INFINITY;
  const double rel_gain = base_finite ? (abs_gain / std::max(base_score, 1e-9)) : INFINITY;
  const bool improved =
      !is_ok(base) || (abs_gain >= 0.015 && (rel_gain >= 0.05 || abs_gain >= 0.03));
  bool lens_ok = true;
  for (int cid = 0; cid < 2; ++cid)
    if (base_per_lens[cid] >= 0.0 &&
        (best_per_lens[cid] < 0.0 || best_per_lens[cid] > base_per_lens[cid] + 0.01))
      lens_ok = false;
  const bool used = is_ok(best_res) && interior && improved && lens_ok;
  const double accepted_dt = used ? best_dt : 0.0;
  const Json before_med = base_finite ? Json(base_score) : Json(nullptr);
  report = {{"used", used},
            {"scoring_mode", use_relative ? "relative" : "global"},
            {"offset_s", accepted_dt},
            {"offset_ms", accepted_dt * 1000.0},
            {"candidate_offset_ms", best_dt * 1000.0},
            {"before_median_deg", before_med},
            {"after_median_deg", used ? Json(best_score) : before_med},
            {"candidate_median_deg", best_score},
            {"per_lens_before_deg", base_per_lens},
            {"per_lens_after_deg", used ? best_per_lens : base_per_lens},
            {"per_lens_candidate_deg", best_per_lens},
            {"search_bounds_ms", {min_dt * 1000.0, max_dt * 1000.0}}};
  return accepted_dt;
}

double EstimateImuOmegaTimeOffset(const Scene& scene, const Reconstruction& model,
                                  const ShutterMotion& motion, double base_offset_s,
                                  std::array<double, 2> half_window_s, Json& report) {
  constexpr double SearchRadius = 0.020, BoundaryMargin = 0.002;
  const auto navigation = ReadNavigation(scene);
  const auto& rows = navigation->rows;
  const bool has_attitude =
      std::all_of(rows.begin(), rows.end(), [](const NavigationRow& r) { return r.has_attitude; });
  if (!has_attitude || motion.rotation.size() != model.images.size()) {
    report = {{"used", false}, {"offset_s", base_offset_s}, {"reason", "no_attitude"}};
    return base_offset_s;
  }
  double min_t = INFINITY, max_t = -INFINITY;
  size_t reg_count = 0;
  for (uint32_t i = 0; i < model.images.size(); ++i)
    if (model.images[i].registered) {
      min_t = std::min(min_t, scene.images[i].pose_seconds);
      max_t = std::max(max_t, scene.images[i].pose_seconds);
      ++reg_count;
    }
  const double max_hw = std::clamp(std::max(half_window_s[0], half_window_s[1]), 0.005, 0.025);
  const double min_dt = std::max(base_offset_s - SearchRadius, rows.front().time + max_hw - min_t);
  const double max_dt = std::min(base_offset_s + SearchRadius, rows.back().time - max_hw - max_t);
  if (reg_count < 20 || min_dt > base_offset_s || max_dt < base_offset_s || max_dt - min_dt < 0.01) {
    report = {{"used", false},
              {"offset_s", base_offset_s},
              {"reason", "insufficient_trajectory_margin"}};
    return base_offset_s;
  }
  struct EvalResult {
    bool ok = false;
    double combined_rms_deg = INFINITY;
    std::array<double, 2> per_lens_rms_deg{-1.0, -1.0};
    std::array<double, 2> per_lens_tau_fit{0.0, 0.0};
  };
  auto evaluate = [&](double dt) -> EvalResult {
    EvalResult res;
    double total_sq_rad = 0.0;
    size_t total_samples = 0;
    size_t valid_lenses = 0;
    for (uint32_t cid = 0; cid < 2; ++cid) {
      if (std::abs(motion.readout[cid]) <= 1e-4)
        continue;
      const double hw = std::clamp(half_window_s[cid], 0.005, 0.025);
      double wo = 0.0, oo = 0.0;
      std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>> pairs;
      for (uint32_t i = 0; i < model.images.size(); ++i) {
        if (!model.images[i].registered || model.images[i].camera != cid ||
            !motion.rotation[i].allFinite())
          continue;
        const double t_w =
            std::clamp(scene.images[i].pose_seconds + dt, rows.front().time, rows.back().time);
        const double low_w = std::max(rows.front().time, t_w - hw),
                     high_w = std::min(rows.back().time, t_w + hw);
        if (high_w - low_w < 0.5 * hw)
          continue;
        const Eigen::Quaterniond q_lo = InterpolateAttitude(rows, low_w);
        const Eigen::Quaterniond q_hi = InterpolateAttitude(rows, high_w);
        Eigen::Quaterniond q_rel = (q_lo * q_hi.conjugate()).normalized();
        if (q_rel.w() < 0)
          q_rel.coeffs() = -q_rel.coeffs();
        const Eigen::AngleAxisd aa(q_rel);
        const Eigen::Vector3d omega_world = aa.angle() * aa.axis() / (high_w - low_w);
        const Eigen::Vector3d omega_cam = model.images[i].pose.Rotation() * omega_world;
        const Eigen::Vector3d& w = motion.rotation[i];
        wo += w.dot(omega_cam);
        oo += omega_cam.squaredNorm();
        pairs.emplace_back(w, omega_cam);
      }
      if (pairs.size() < 20 || !(oo > 0.0))
        continue;
      const double tau_fit = wo / oo;
      if (!(tau_fit * motion.readout[cid] > 0.0))
        return {};
      double lens_sq_rad = 0.0;
      for (const auto& [w, omega_cam] : pairs)
        lens_sq_rad += (w - tau_fit * omega_cam).squaredNorm();
      res.per_lens_tau_fit[cid] = tau_fit;
      res.per_lens_rms_deg[cid] = std::sqrt(lens_sq_rad / double(pairs.size())) * 180.0 / Pi;
      total_sq_rad += lens_sq_rad;
      total_samples += pairs.size();
      ++valid_lenses;
    }
    if (!valid_lenses || total_samples == 0)
      return {};
    res.ok = true;
    res.combined_rms_deg = std::sqrt(total_sq_rad / double(total_samples)) * 180.0 / Pi;
    return res;
  };
  const EvalResult base = evaluate(base_offset_s);
  if (!base.ok) {
    report = {{"used", false},
              {"offset_s", base_offset_s},
              {"base_offset_ms", base_offset_s * 1000.0},
              {"reason", "insufficient_valid_samples"}};
    return base_offset_s;
  }
  double coarse_dt = base_offset_s;
  EvalResult coarse_best = base;
  for (double dt = min_dt; dt <= max_dt + 1e-9; dt += 0.002) {
    const EvalResult r = evaluate(dt);
    if (r.ok && r.combined_rms_deg < coarse_best.combined_rms_deg) {
      coarse_best = r;
      coarse_dt = dt;
    }
  }
  double best_dt = coarse_dt;
  EvalResult best_res = coarse_best;
  const double fine_lo = std::max(min_dt, coarse_dt - 0.003);
  const double fine_hi = std::min(max_dt, coarse_dt + 0.003);
  for (double dt = fine_lo; dt <= fine_hi + 1e-9; dt += 0.0005) {
    const EvalResult r = evaluate(dt);
    if (r.ok && r.combined_rms_deg < best_res.combined_rms_deg) {
      best_res = r;
      best_dt = dt;
    }
  }
  const bool interior = best_dt > min_dt + BoundaryMargin && best_dt < max_dt - BoundaryMargin;
  const double abs_gain = base.combined_rms_deg - best_res.combined_rms_deg;
  const bool improved =
      best_res.combined_rms_deg <= 0.85 * base.combined_rms_deg && abs_gain >= 0.02;
  bool lens_ok = true;
  for (int cid = 0; cid < 2; ++cid)
    if (base.per_lens_rms_deg[cid] >= 0.0 &&
        (best_res.per_lens_rms_deg[cid] < 0.0 ||
         best_res.per_lens_rms_deg[cid] > base.per_lens_rms_deg[cid] + 0.005))
      lens_ok = false;
  const bool used = best_res.ok && interior && improved && lens_ok;
  const double accepted_dt = used ? best_dt : base_offset_s;
  report = {{"used", used},
            {"offset_s", accepted_dt},
            {"offset_ms", accepted_dt * 1000.0},
            {"base_offset_ms", base_offset_s * 1000.0},
            {"candidate_offset_ms", best_dt * 1000.0},
            {"before_rms_deg", base.combined_rms_deg},
            {"after_rms_deg", used ? best_res.combined_rms_deg : base.combined_rms_deg},
            {"candidate_rms_deg", best_res.combined_rms_deg},
            {"per_lens_before_deg", base.per_lens_rms_deg},
            {"per_lens_after_deg", used ? best_res.per_lens_rms_deg : base.per_lens_rms_deg},
            {"per_lens_candidate_deg", best_res.per_lens_rms_deg},
            {"per_lens_tau_fit_s", used ? best_res.per_lens_tau_fit : base.per_lens_tau_fit},
            {"search_bounds_ms", {min_dt * 1000.0, max_dt * 1000.0}}};
  return accepted_dt;
}
Json ModelRegistration(const Reconstruction& model, const Scene& scene) {
  Json missing = Json::array();
  for (uint32_t id = 0; id < model.images.size(); ++id)
    if (!model.images[id].registered)
      missing.push_back({{"image_index", id},
                         {"name", scene.images[id].name},
                         {"camera", model.images[id].camera}});
  return {{"complete", missing.empty()},
          {"selected_images", model.images.size()},
          {"registered_images", model.Registered()},
          {"unregistered_images", missing}};
}
Json ModelQuality(const Reconstruction& model, const Scene& scene, double median_limit,
                  double p90_limit, const ShutterMotion* motion, int workers) {
  const int effective_workers = workers > 0 ? workers : ActiveHardwareProfile().AutoWorkers();
  Json rows = Json::array(), failures = Json::array();
  std::vector<double> errors;
  std::array<std::vector<double>, 2> by_camera;
  std::array<size_t, 2> camera_images{};
  std::array<std::array<std::vector<double>, 4>, 2> by_angle;
  uint64_t invalid = 0;
  size_t active = 0;
  std::vector<double> lengths;
  size_t long_tracks = 0, extended_tracks = 0;
  for (const auto& p : model.points)
    if (!p.track.empty()) {
      ++active;
      lengths.push_back(double(p.track.size()));
      long_tracks += p.track.size() >= 3;
      extended_tracks += p.track.size() >= 8;
    }
  struct ImageQualityItem {
    Json row;
    std::vector<double> errors;
    std::array<std::vector<double>, 4> by_angle;
    uint64_t invalid = 0;
    std::vector<std::string> failures;
    bool registered = false;
    uint32_t camera = 0;
  };
  std::vector<ImageQualityItem> items(model.images.size());
  auto eval_image = [&](size_t idx) {
    const uint32_t id = static_cast<uint32_t>(idx);
    auto& item = items[idx];
    const auto& image = model.images[id];
    item.registered = image.registered;
    item.camera = image.camera;
    if (!image.registered) {
      item.row = {{"image_index", id},
                  {"name", scene.images[id].name},
                  {"registered", false},
                  {"observations", 0},
                  {"occupied_cells", 0},
                  {"reprojection_px", Statistics(item.errors)}};
      return;
    }
    const auto& c = model.cameras[image.camera];
    std::set<int> cells;
    item.errors.reserve(image.points.size());
    for (size_t k = 0; k < image.points.size(); ++k)
      if (image.points[k] != NoPoint) {
        auto xyz = image.pose.Apply(model.points.at(image.points[k]).xyz);
        if (motion)
          xyz = motion->Apply(id, image.camera, motion->Fraction(c, image.pixels[k]), xyz);
        const double r = (c.Project(xyz) - image.pixels[k]).norm();
        if (!xyz.allFinite() || xyz.z() <= 0 || !std::isfinite(r)) {
          ++item.invalid;
          continue;
        }
        item.errors.push_back(r);
        const auto& xy = image.pixels[k];
        const double angle =
            std::acos(std::clamp(scene.cameras[image.camera].Ray(xy).z(), -1., 1.));
        const int bin = std::clamp(int(angle * 180 / Pi / 20), 0, 3);
        item.by_angle[bin].push_back(r);
        cells.insert(c.CoverageCell(xy));
      }
    item.row = {{"image_index", id},
                {"name", scene.images[id].name},
                {"registered", true},
                {"observations", item.errors.size()},
                {"occupied_cells", cells.size()},
                {"reprojection_px", Statistics(item.errors)}};
    if (item.errors.size() < MinimumImageObservations || cells.size() < MinimumImageCells)
      item.failures.push_back("Insufficient image coverage: " + scene.images[id].name);
    if (!item.errors.empty() && Quantile(item.errors, .9) > 2 * p90_limit)
      item.failures.push_back("Image reprojection error exceeds limit: " + scene.images[id].name);
  };
  if (model.images.size() >= 8 && effective_workers > 1) {
    ParallelFor(model.images.size(), effective_workers, 4, eval_image);
  } else {
    for (size_t idx = 0; idx < model.images.size(); ++idx)
      eval_image(idx);
  }
  for (auto& item : items) {
    rows.push_back(std::move(item.row));
    if (!item.registered)
      continue;
    ++camera_images[item.camera];
    invalid += item.invalid;
    errors.insert(errors.end(), item.errors.begin(), item.errors.end());
    by_camera[item.camera].insert(by_camera[item.camera].end(), item.errors.begin(),
                                  item.errors.end());
    for (int bin = 0; bin < 4; ++bin)
      by_angle[item.camera][bin].insert(by_angle[item.camera][bin].end(),
                                        item.by_angle[bin].begin(), item.by_angle[bin].end());
    for (auto& f : item.failures)
      failures.push_back(std::move(f));
  }
  if (invalid)
    failures.push_back("Nonpositive depth or nonfinite projection");
  if (errors.empty() || Quantile(errors, .5) > median_limit || Quantile(errors, .9) > p90_limit)
    failures.push_back("Global reprojection error exceeds limit");
  Json calibration = Json::object();
  for (int cid = 0; cid < 2; ++cid) {
    model.cameras[cid].Radius();
    const auto& base = scene.cameras[cid].params;
    Json bins = Json::array();
    for (int bin = 0; bin < 4; ++bin)
      bins.push_back({{"angle_degrees", {bin * 20, (bin + 1) * 20}},
                      {"reprojection_px", Statistics(by_angle[cid][bin])}});
    calibration[model.cameras[cid].label] = {
        {"registered_images", camera_images[cid]},
        {"initial_params", base},
        {"params", model.cameras[cid].params},
        {"principal_shift_px",
         {model.cameras[cid].params[2] - base[2], model.cameras[cid].params[3] - base[3]}},
        {"reprojection_by_angle", bins}};
    const auto bounds = scene.cameras[cid].CalibrationBounds();
    for (int j = 0; j < 8; ++j)
      if (std::abs(model.cameras[cid].params[j] - base[j]) >= bounds[j] * (1 - 1e-4))
        failures.push_back("Camera parameter reached calibration bound: " + model.cameras[cid].label +
                           "/" + std::to_string(j));
    if (camera_images[cid] &&
        (by_camera[cid].empty() || Quantile(by_camera[cid], .5) > median_limit ||
         Quantile(by_camera[cid], .9) > p90_limit))
      failures.push_back("Camera reprojection error exceeds limit: " + model.cameras[cid].label);
  }
  return {{"passed", failures.empty()},
          {"registration", ModelRegistration(model, scene)},
          {"calibration", calibration},
          {"failures", failures},
          {"registered_images", model.Registered()},
          {"expected_images", scene.images.size()},
          {"points", active},
          {"track_lengths", Statistics(lengths)},
          {"tracks_at_least_3", long_tracks},
          {"tracks_at_least_8", extended_tracks},
          {"observations", errors.size()},
          {"invalid_depth", invalid},
          {"reprojection_px", Statistics(errors)},
          {"cameras", {{"L", Statistics(by_camera[0])}, {"R", Statistics(by_camera[1])}}},
          {"images", rows},
          {"limits", {{"median_px", median_limit}, {"p90_px", p90_limit}}}};
}
}  // namespace geosun
