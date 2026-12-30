#include "test_common.h"
#include "io/init_shards.h"
#include <csetjmp>
#include <cstddef>
#include <cstring>
#include <thread>
extern "C" {
#include <jpeglib.h>
}
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#endif

namespace geosun {

void TestCoreImageCodecJpegPng16BitRoundtrip() {
  Image img = Image::Create(5, 4, 3, PixelType::U8, true);
  Require(!img.Empty(), "Image::Create should produce non-empty image");
  Require(img.RowBytes() == 15, "RowBytes mismatch");
  Require(img.ByteSize() == 60, "ByteSize mismatch");
  for (int y = 0; y < img.height; ++y)
    for (int x = 0; x < img.width; ++x)
      for (int c = 0; c < img.channels; ++c)
        img.At<uint8_t>(y, x, c) = uint8_t((y * 17 + x * 7 + c * 3) & 0xFF);

  const ImageView view = img;
  Require(!view.Empty() && view.ByteSize() == 60, "ImageView metadata mismatch");
  Require(view.Row<uint8_t>(2)[3 * 3 + 1] == img.At<uint8_t>(2, 3, 1),
          "ImageView::Row content mismatch");

  TempDirGuard tmp("codecs");

  // 1) Lossless 8-bit grayscale PNG roundtrip.
  Image png_u8 = Image::Create(13, 9, 1, PixelType::U8, false);
  for (int y = 0; y < png_u8.height; ++y)
    for (int x = 0; x < png_u8.width; ++x)
      png_u8.At<uint8_t>(y, x) = uint8_t((y * 29 + x * 11) & 0xFF);
  const fs::path png_u8_path = tmp.path / "u8_gray.png";
  WriteImage(png_u8_path, png_u8, 1);
  const Image png_u8_back = ReadImage(png_u8_path, ImageReadMode::Gray);
  Require(png_u8_back.width == 13 && png_u8_back.height == 9 && png_u8_back.channels == 1 &&
              png_u8_back.type == PixelType::U8 && png_u8_back.bytes == png_u8.bytes,
          "U8 grayscale PNG roundtrip mismatch");

  // 2) Lossless 8-bit BGR PNG roundtrip.
  const fs::path png_bgr_path = tmp.path / "u8_bgr.png";
  WriteImage(png_bgr_path, img, 1);
  const Image png_bgr_back = ReadImage(png_bgr_path, ImageReadMode::Color);
  Require(png_bgr_back.width == 5 && png_bgr_back.height == 4 && png_bgr_back.channels == 3 &&
              png_bgr_back.type == PixelType::U8 && png_bgr_back.bytes == img.bytes,
          "U8 BGR PNG roundtrip mismatch");

  // 3) Lossless 16-bit grayscale PNG roundtrip (high + low bytes).
  Image png_u16 = Image::Create(11, 7, 1, PixelType::U16, false);
  for (int y = 0; y < png_u16.height; ++y)
    for (int x = 0; x < png_u16.width; ++x)
      png_u16.At<uint16_t>(y, x) = uint16_t(1000 + y * 307 + x * 509);
  const fs::path png_u16_path = tmp.path / "u16_gray.png";
  WriteImage(png_u16_path, png_u16, 1);
  const Image png_u16_back = ReadImage(png_u16_path, ImageReadMode::Unchanged);
  Require(png_u16_back.width == 11 && png_u16_back.height == 7 && png_u16_back.channels == 1 &&
              png_u16_back.type == PixelType::U16 && png_u16_back.bytes == png_u16.bytes,
          "U16 grayscale PNG roundtrip mismatch");

  // 4) JPEG Color / Gray / ColorHalf / ColorQuarter roundtrip.
  Image jpg_src = Image::Create(64, 48, 3, PixelType::U8, false);
  for (int y = 0; y < jpg_src.height; ++y)
    for (int x = 0; x < jpg_src.width; ++x) {
      jpg_src.At<uint8_t>(y, x, 0) = uint8_t(30 + (x * 180) / jpg_src.width);
      jpg_src.At<uint8_t>(y, x, 1) = uint8_t(40 + (y * 170) / jpg_src.height);
      jpg_src.At<uint8_t>(y, x, 2) = uint8_t(200 - (x * 120) / jpg_src.width);
    }
  const fs::path jpg_path = tmp.path / "grad.jpg";
  WriteImage(jpg_path, jpg_src);
  const Image jpg_color = ReadImage(jpg_path, ImageReadMode::Color);
  Require(jpg_color.width == 64 && jpg_color.height == 48 && jpg_color.channels == 3,
          "JPEG Color decode dimensions mismatch");
  for (int c = 0; c < 3; ++c) {
    const int diff = std::abs(int(jpg_color.At<uint8_t>(24, 32, c)) -
                              int(jpg_src.At<uint8_t>(24, 32, c)));
    Require(diff <= 8, "JPEG Color decode intensity drifted too far on smooth gradient");
  }
  const Image jpg_gray = ReadImage(jpg_path, ImageReadMode::Gray);
  Require(jpg_gray.width == 64 && jpg_gray.height == 48 && jpg_gray.channels == 1,
          "JPEG Gray decode dimensions mismatch");
  const Image jpg_half = ReadImage(jpg_path, ImageReadMode::ColorHalf);
  Require(jpg_half.width == 32 && jpg_half.height == 24 && jpg_half.channels == 3,
          "JPEG ColorHalf decode dimensions mismatch");
  const Image jpg_quarter = ReadImage(jpg_path, ImageReadMode::ColorQuarter);
  Require(jpg_quarter.width == 16 && jpg_quarter.height == 12 && jpg_quarter.channels == 3,
          "JPEG ColorQuarter decode dimensions mismatch");
}


void TestCoreImageOpsResizeMorphCcBoxSobelDistance() {
  // Resize Nearest / Linear / Area
  Image ramp = Image::Create(8, 8, 1, PixelType::U8, false);
  for (int y = 0; y < 8; ++y)
    for (int x = 0; x < 8; ++x)
      ramp.At<uint8_t>(y, x) = uint8_t(x >= 4 ? 200 : 40);
  const Image r_area = Resize(ramp, 2, 2, ResizeMode::Area);
  Require(r_area.At<uint8_t>(0, 0) == 40 && r_area.At<uint8_t>(0, 1) == 200,
          "Resize Area block average mismatch");
  const Image r_near = Resize(r_area, 4, 4, ResizeMode::Nearest);
  Require(r_near.At<uint8_t>(0, 1) == 40 && r_near.At<uint8_t>(0, 2) == 200,
          "Resize Nearest upsample mismatch");
  Image pair = Image::Create(2, 1, 1, PixelType::F32, false);
  pair.At<float>(0, 0) = 0.0f;
  pair.At<float>(0, 1) = 4.0f;
  const Image pair_lin = Resize(pair, 4, 1, ResizeMode::Linear);
  RequireNearScalar(pair_lin.At<float>(0, 1), 1.0, 1e-5, "Resize Linear x=1");
  RequireNearScalar(pair_lin.At<float>(0, 2), 3.0, 1e-5, "Resize Linear x=2");

  // Erode / Dilate / MorphClose (Rect & Ellipse + Constant border)
  Image rect_src = Image::Create(7, 7, 1, PixelType::U8, true);
  for (int y = 2; y <= 4; ++y)
    for (int x = 2; x <= 4; ++x)
      rect_src.At<uint8_t>(y, x) = 255;
  rect_src.At<uint8_t>(3, 3) = 0;
  const Image closed = MorphClose(rect_src, 3, 3, MorphShape::Rect);
  Require(closed.At<uint8_t>(3, 3) == 255 && closed.At<uint8_t>(0, 0) == 0,
          "MorphClose Rect failed to fill single interior hole");
  const Image edge_one = Image::Create(3, 3, 1, PixelType::U8, false);
  Image ones = edge_one;
  std::fill(ones.bytes.begin(), ones.bytes.end(), uint8_t{255});
  const Image eroded_const = Erode(ones, 3, 3, MorphShape::Ellipse, BorderMode::Constant, 0.0);
  Require(eroded_const.At<uint8_t>(0, 0) == 0 && eroded_const.At<uint8_t>(1, 1) == 255,
          "Erode Ellipse Constant border mismatch");
  Image dot7 = Image::Create(7, 7, 1, PixelType::U8, true);
  dot7.At<uint8_t>(3, 3) = 255;
  const Image ell5 = Dilate(dot7, 5, 5, MorphShape::Ellipse);
  Require(CountNonZero(ell5) == 17 && ell5.At<uint8_t>(1, 3) == 255 && ell5.At<uint8_t>(2, 1) == 255 &&
              ell5.At<uint8_t>(1, 2) == 0,
          "Dilate 5x5 Ellipse shape must match 1-5-5-5-1 (17 pixels)");

  // ConnectedComponentsWithStats (4-conn vs 8-conn)
  Image diag = Image::Create(4, 4, 1, PixelType::U8, true);
  diag.At<uint8_t>(1, 1) = 255;
  diag.At<uint8_t>(2, 2) = 255;
  const ConnectedComponents cc8 = ConnectedComponentsWithStats(diag, 8);
  const ConnectedComponents cc4 = ConnectedComponentsWithStats(diag, 4);
  Require(cc8.count == 2 && cc8.stats[1].area == 2, "8-connected components mismatch");
  RequireNearScalar(cc8.stats[1].cx, 1.5, 1e-6, "8-conn centroid x");
  RequireNearScalar(cc8.stats[1].cy, 1.5, 1e-6, "8-conn centroid y");
  Require(cc4.count == 3 && cc4.stats[1].area == 1 && cc4.stats[2].area == 1,
          "4-connected components mismatch");

  // BoxFilterF32 / BoxFilterF64 / GaussianBlurF32
  Image c_f32 = Image::Create(7, 7, 1, PixelType::F32, false);
  std::fill(c_f32.Data<float>(), c_f32.Data<float>() + c_f32.Pixels(), 3.25f);
  const Image b_f32 = BoxFilterF32(c_f32, 3, 3, true, BorderMode::Reflect101);
  RequireNearScalar(b_f32.At<float>(3, 3), 3.25, 1e-5, "BoxFilterF32 constant preservation");
  const Image g_f32 = GaussianBlurF32(c_f32, 5, 5, 1.2);
  RequireNearScalar(g_f32.At<float>(2, 4), 3.25, 1e-5, "GaussianBlurF32 constant preservation");
  Image c_f64 = Image::Create(5, 5, 1, PixelType::F64, false);
  std::fill(c_f64.Data<double>(), c_f64.Data<double>() + c_f64.Pixels(), 2.0);
  const Image b_f64 = BoxFilterF64(c_f64, 3, 3, false, BorderMode::Reflect101);
  RequireNearScalar(b_f64.At<double>(2, 2), 18.0, 1e-9, "BoxFilterF64 unnormalized sum");

  // Sobel3x3F32 / MagnitudeF32
  Image plane = Image::Create(7, 7, 1, PixelType::F32, false);
  for (int y = 0; y < 7; ++y)
    for (int x = 0; x < 7; ++x)
      plane.At<float>(y, x) = float(x + 2 * y);
  Image gx, gy;
  Sobel3x3F32(plane, gx, gy);
  const Image mag = MagnitudeF32(gx, gy);
  RequireNearScalar(gx.At<float>(3, 3), 8.0, 1e-5, "Sobel3x3F32 dx mismatch");
  RequireNearScalar(gy.At<float>(3, 3), 16.0, 1e-5, "Sobel3x3F32 dy mismatch");
  RequireNearScalar(mag.At<float>(3, 3), std::hypot(8.0, 16.0), 1e-5, "MagnitudeF32 mismatch");

  // DistanceTransformL2
  Image mask = Image::Create(9, 9, 1, PixelType::U8, false);
  std::fill(mask.bytes.begin(), mask.bytes.end(), uint8_t{255});
  mask.At<uint8_t>(4, 4) = 0;
  const Image dt = DistanceTransformL2(mask);
  RequireNearScalar(dt.At<float>(4, 4), 0.0, 1e-6, "DistanceTransformL2 zero pixel");
  RequireNearScalar(dt.At<float>(1, 0), std::hypot(3.0, 4.0), 1e-4, "DistanceTransformL2 (3,4,5)");
}


void TestCorePlatformPathContainsAndSrgbToLin() {
  Require(PathContains("a/b", "a/b"), "PathContains identical path failed");
  Require(PathContains("a/b", "a/b/c/file.txt"), "PathContains child path failed");
  Require(!PathContains("a/b", "a/bc/file.txt"), "PathContains prefix trap failed");

  RequireNearScalar(SrgbToLin(-0.1f), 0.0, 1e-7, "SrgbToLin clamp low");
  RequireNearScalar(SrgbToLin(1.2f), 1.0, 1e-7, "SrgbToLin clamp high");
  RequireNearScalar(SrgbToLin(0.04045f), 0.04045 / 12.92, 1e-6, "SrgbToLin hinge value");
  RequireNearScalar(SrgbToLin(0.5f), std::pow((0.5 + 0.055) / 1.055, 2.4), 1e-6,
                    "SrgbToLin gamma branch");

  const fs::path lib = PlatformLibraryPath("rt_dir", "nvinfer_10.dll", "libnvinfer.so.10");
#ifdef _WIN32
  Require(lib.filename() == "nvinfer_10.dll", "PlatformLibraryPath Windows mismatch");
#else
  Require(lib.filename() == "libnvinfer.so.10", "PlatformLibraryPath POSIX mismatch");
#endif
}


void TestGpuDeviceBufferStreamCopyRoundtrip() {
  const Json info = GpuInfo();
  Require(info.contains("name") && !info.at("name").get<std::string>().empty(),
          "GpuInfo must report device name");
  const DeviceMemoryInfo mem = QueryDeviceMemory();
  Require(mem.total_bytes > 0 && mem.free_bytes <= mem.total_bytes,
          "QueryDeviceMemory returned invalid memory bounds");

  constexpr size_t kCount = 256;
  constexpr size_t kBytes = kCount * sizeof(uint32_t);
  HostBuffer h_in(kBytes);
  HostBuffer h_out(kBytes);
  DeviceBuffer d_a(kBytes);
  DeviceBuffer d_b(kBytes);
  auto* in_ptr = static_cast<uint32_t*>(h_in.data);
  auto* out_ptr = static_cast<uint32_t*>(h_out.data);
  for (size_t i = 0; i < kCount; ++i) {
    in_ptr[i] = uint32_t(i * 2654435761u ^ 0xA5A5A5A5u);
    out_ptr[i] = 0u;
  }

  ComputeStream stream;
  ComputeEvent done;
  MemsetDeviceAsync(d_b.data, 0, kBytes, stream.Handle());
  CopyH2DAsync(d_a.data, h_in.data, kBytes, stream.Handle());
  CopyD2DAsync(d_b.data, d_a.data, kBytes, stream.Handle());
  CopyD2HAsync(h_out.data, d_b.data, kBytes, stream.Handle());
  done.Record(stream.Handle());
  done.Synchronize();

  for (size_t i = 0; i < kCount; ++i)
    Require(out_ptr[i] == in_ptr[i], "GPU async H2D/D2D/D2H roundtrip mismatch");
}


void TestExportNormalizedJpegStripsExif() {
  TempDirGuard tmp("norm_jpeg_exif_strip");
  const fs::path raw_jpg = tmp.path / "raw.jpg";
  const fs::path exif_stub = tmp.path / "stub.jpg";
  const fs::path src_jpg = tmp.path / "src_with_exif.jpg";
  const fs::path dst_jpg = tmp.path / "dst_normalized.jpg";

  Image img = Image::Create(16, 16, 3, PixelType::U8, false);
  for (int y = 0; y < img.height; ++y)
    for (int x = 0; x < img.width; ++x) {
      img.At<uint8_t>(y, x, 0) = uint8_t(64 + x * 4);
      img.At<uint8_t>(y, x, 1) = uint8_t(80 + y * 4);
      img.At<uint8_t>(y, x, 2) = 128;
    }
  WriteImage(raw_jpg, img);
  WriteTestExifJpeg(exif_stub, 0.5);

  auto read_bytes = [](const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    Require(bool(in), "Failed to read temp JPEG");
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
  };
  const auto raw_bytes = read_bytes(raw_jpg);
  const auto stub_bytes = read_bytes(exif_stub);
  Require(raw_bytes.size() > 2 && raw_bytes[0] == 0xFF && raw_bytes[1] == 0xD8,
          "Invalid raw JPEG SOI");
  Require(stub_bytes.size() > 4 && stub_bytes[2] == 0xFF && stub_bytes[3] == 0xE1,
          "Invalid EXIF stub APP1");

  // Splice valid EXIF APP1 segment (from stub without trailing EOI) right after raw SOI.
  {
    std::ofstream out(src_jpg, std::ios::binary);
    Require(bool(out), "Failed to write EXIF-injected JPEG");
    out.write(reinterpret_cast<const char*>(raw_bytes.data()), 2);
    out.write(reinterpret_cast<const char*>(stub_bytes.data() + 2),
              static_cast<std::streamsize>(stub_bytes.size() - 4));
    out.write(reinterpret_cast<const char*>(raw_bytes.data() + 2),
              static_cast<std::streamsize>(raw_bytes.size() - 2));
  }
  Require(ReadJpegExifEv(src_jpg).has_value(),
          "Source JPEG for normalization test should carry EXIF exposure");

  PhotometricCorrection corr;
  corr.source_camera.width = 16;
  corr.source_camera.height = 16;
  corr.source_camera.params = {10.0, 10.0, 8.0, 8.0, 0.0, 0.0, 0.0, 0.0};
  corr.wb_gains = {1.0, 1.0, 1.0};
  corr.pixel_ev_shift = 0.1;
  ExportNormalizedJpeg(src_jpg, dst_jpg, std::nullopt, corr, 97, nullptr);

  const Json hdr = ImageHeader(dst_jpg);
  Require(hdr.at("width").get<int>() == 16 && hdr.at("height").get<int>() == 16 &&
              hdr.at("orientation").get<int>() == 1,
          "Normalized JPEG geometry/orientation mismatch");
  Require(!ReadJpegExifEv(dst_jpg).has_value(),
          "ExportNormalizedJpeg must strip EXIF exposure tags");
}


void TestExportNormalizedJpegHighlightSafeWb() {
  TempDirGuard tmp("norm_jpeg_highlight_wb");
  const fs::path src_jpg = tmp.path / "src.jpg";
  const fs::path dst_lut = tmp.path / "dst_lut.jpg";
  const fs::path dst_map = tmp.path / "dst_map.jpg";

  // 128x64 test chart:
  //   - Left-top quadrant [0..31, 0..31]: clipped pure white (255, 255, 255)
  //   - Mid-top quadrant  [0..31, 32..63]: midtone gray (140, 140, 140)
  //   - Right-top band    [0..31, 64..127]: bright blue sky (140, 190, 255)
  //   - Bottom half       [32..63, 0..127]: 64-step neutral highlight ramp (192..255, 2 px per step)
  Image src = Image::Create(128, 64, 3, PixelType::U8, false);
  for (int y = 0; y < 32; ++y) {
    for (int x = 0; x < 32; ++x) {
      src.At<uint8_t>(y, x, 0) = 255;
      src.At<uint8_t>(y, x, 1) = 255;
      src.At<uint8_t>(y, x, 2) = 255;
    }
    for (int x = 32; x < 64; ++x) {
      src.At<uint8_t>(y, x, 0) = 140;
      src.At<uint8_t>(y, x, 1) = 140;
      src.At<uint8_t>(y, x, 2) = 140;
    }
    for (int x = 64; x < 128; ++x) {
      // WriteImage expects BGR order: blue sky R=140, G=190, B=255 -> (B=255, G=190, R=140).
      src.At<uint8_t>(y, x, 0) = 255;
      src.At<uint8_t>(y, x, 1) = 190;
      src.At<uint8_t>(y, x, 2) = 140;
    }
  }
  for (int y = 32; y < 64; ++y) {
    for (int x = 0; x < 128; ++x) {
      const uint8_t v = uint8_t(192 + (x / 2));
      src.At<uint8_t>(y, x, 0) = v;
      src.At<uint8_t>(y, x, 1) = v;
      src.At<uint8_t>(y, x, 2) = v;
    }
  }
  WriteImage(src_jpg, src);

  PhotometricCorrection corr;
  corr.source_camera.width = 128;
  corr.source_camera.height = 64;
  corr.source_camera.params = {80.0, 80.0, 64.0, 32.0, 0.0, 0.0, 0.0, 0.0};
  corr.wb_gains = {1.224, 0.949, 0.849};
  corr.pixel_ev_shift = 0.0;

  const CropWindow win{0, 0, 128, 64};
  const VignettingLut lut = BuildVignettingLut(corr.source_camera, corr.vig_coeffs_rgb);
  const VignettingMap map =
      BuildVignettingMap(corr.source_camera, corr.vig_coeffs_rgb, win, &lut);
  ExportNormalizedJpeg(src_jpg, dst_lut, win, corr, 99, &lut, nullptr);
  ExportNormalizedJpeg(src_jpg, dst_map, win, corr, 99, &lut, &map);

  auto read_all = [](const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    Require(bool(in), "Cannot read highlight WB output JPEG");
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
  };
  Require(read_all(dst_lut) == read_all(dst_map),
          "Highlight-safe WB LUT and precomputed VignettingMap paths must be bit-identical");

  const Image out = ReadImage(dst_lut, ImageReadMode::ColorRgb);
  Require(out.width == 128 && out.height == 64 && out.channels == 3,
          "Highlight WB output shape mismatch");

  // 1. Clipped pure white center (16, 16) must remain neutral bright white (no B=237 yellow cast).
  const int wr = out.At<uint8_t>(16, 16, 0);
  const int wg = out.At<uint8_t>(16, 16, 1);
  const int wb = out.At<uint8_t>(16, 16, 2);
  Require(wr >= 250 && wg >= 250 && wb >= 250,
          "Clipped pure white must stay >= 250 across RGB, got (" + std::to_string(wr) + "," +
              std::to_string(wg) + "," + std::to_string(wb) + ")");
  Require(std::abs(wr - wb) <= 2 && std::abs(wr - wg) <= 2,
          "Clipped pure white must remain neutral without WB color cast, got (" +
              std::to_string(wr) + "," + std::to_string(wg) + "," + std::to_string(wb) + ")");

  // 2. Midtone gray center (16, 48) must still receive full WB correction (R > G > B).
  const int gr = out.At<uint8_t>(16, 48, 0);
  const int gg = out.At<uint8_t>(16, 48, 1);
  const int gb = out.At<uint8_t>(16, 48, 2);
  Require(gr >= gg + 12 && gg >= gb + 4,
          "Midtone gray must retain full WB shift, got (" + std::to_string(gr) + "," +
              std::to_string(gg) + "," + std::to_string(gb) + ")");

  // 3. Bright blue sky (16, 96) is single-channel saturated only (min_lin << 0.88), so WB stays intact.
  const int sr = out.At<uint8_t>(16, 96, 0);
  const int sb = out.At<uint8_t>(16, 96, 2);
  Require(sr >= 148 && sb <= 242,
          "Colored single-channel highlight (blue sky) must preserve WB gains, got R=" +
              std::to_string(sr) + " B=" + std::to_string(sb));

  // 4. Neutral ramp (y=48, x=0..126) must remain monotonic without highlight inversion (<=2 LSB JPEG tol).
  for (int c = 0; c < 3; ++c) {
    int running_max = 0;
    for (int step = 0; step < 64; ++step) {
      const int v = out.At<uint8_t>(48, step * 2 + 1, c);
      Require(v + 2 >= running_max,
              "Neutral highlight ramp inverted on channel " + std::to_string(c) + " at step " +
                  std::to_string(step) + " (val=" + std::to_string(v) +
                  ", prev_max=" + std::to_string(running_max) + ")");
      running_max = std::max(running_max, v);
    }
  }

  // 5. Darkened exposure shift (pixel_ev_shift=+0.5) + non-zero 3-channel vignetting:
  //    a) LUT vs precomputed VignettingMap remain bit-identical across non-trivial vignetting;
  //    b) Clipped white stays neutral;
  //    c) Neutral highlight ramp stays strictly monotonic on R (catches wb_sat=1.0 regression,
  //       which would cause a ~10-LSB R inversion when wb_r=1.224 > 1.0 under darkening).
  {
    PhotometricCorrection dark_corr = corr;
    dark_corr.pixel_ev_shift = 0.5;
    dark_corr.vig_coeffs_rgb = {{{-0.24, 0.06, -0.01}, {-0.20, 0.05, -0.01}, {-0.28, 0.08, -0.02}}};
    const VignettingLut dark_lut =
        BuildVignettingLut(dark_corr.source_camera, dark_corr.vig_coeffs_rgb);
    const VignettingMap dark_map =
        BuildVignettingMap(dark_corr.source_camera, dark_corr.vig_coeffs_rgb, win, &dark_lut);
    const fs::path dark_lut_jpg = tmp.path / "dark_lut.jpg";
    const fs::path dark_map_jpg = tmp.path / "dark_map.jpg";
    ExportNormalizedJpeg(src_jpg, dark_lut_jpg, win, dark_corr, 99, &dark_lut, nullptr);
    ExportNormalizedJpeg(src_jpg, dark_map_jpg, win, dark_corr, 99, &dark_lut, &dark_map);
    Require(read_all(dark_lut_jpg) == read_all(dark_map_jpg),
            "Highlight-safe WB LUT and VignettingMap must be bit-identical under non-zero vignetting");

    // Check monotonicity & clipped-white neutrality with zero vignetting under darkening.
    PhotometricCorrection dark_novig = corr;
    dark_novig.pixel_ev_shift = 0.5;
    const fs::path dark_novig_jpg = tmp.path / "dark_novig.jpg";
    ExportNormalizedJpeg(src_jpg, dark_novig_jpg, win, dark_novig, 99, nullptr, nullptr);
    const Image dout = ReadImage(dark_novig_jpg, ImageReadMode::ColorRgb);
    const int dwr = dout.At<uint8_t>(16, 16, 0);
    const int dwg = dout.At<uint8_t>(16, 16, 1);
    const int dwb = dout.At<uint8_t>(16, 16, 2);
    Require(std::abs(dwr - dwb) <= 2 && std::abs(dwr - dwg) <= 2,
            "Darkened clipped white must remain neutral, got (" + std::to_string(dwr) + "," +
                std::to_string(dwg) + "," + std::to_string(dwb) + ")");
    for (int c = 0; c < 3; ++c) {
      int running_max = 0;
      for (int step = 0; step < 64; ++step) {
        const int v = dout.At<uint8_t>(48, step * 2 + 1, c);
        Require(v + 2 >= running_max,
                "Darkened neutral highlight ramp inverted on channel " + std::to_string(c) +
                    " at step " + std::to_string(step) + " (val=" + std::to_string(v) +
                    ", prev_max=" + std::to_string(running_max) + ")");
        running_max = std::max(running_max, v);
      }
    }
  }

  // 6. Non-finite or negative WB/exposure gains must fail loudly instead of producing NaN LUT reads.
  {
    PhotometricCorrection bad_corr = corr;
    bad_corr.wb_gains = {std::numeric_limits<double>::infinity(), 1.0, 1.0};
    bool threw = false;
    try {
      ExportNormalizedJpeg(src_jpg, tmp.path / "bad.jpg", win, bad_corr, 97, nullptr, nullptr);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    Require(threw, "ExportNormalizedJpeg must reject non-finite wb_gains");
  }
}


void TestRecolorPlyDiffuseRejectsSkyCorner() {
  TempDirGuard tmp_guard("recolor_sky");
  const fs::path& tmp_dir = tmp_guard.path;
  struct Cleanup {
    fs::path dir;
    ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
  } cleanup{tmp_dir};

  Reconstruction model;
  for (int c = 0; c < 2; ++c) {
    Camera cam;
    cam.label = c == 0 ? "L" : "R";
    cam.width = 64;
    cam.height = 64;
    cam.params = {40.0, 40.0, 32.0, 32.0, 0.0, 0.0, 0.0, 0.0};
    cam.principal_offset = {0.0, 0.0};
    model.cameras[c] = cam;
  }

  std::array<PhotometricCamGrid, 2> grids{};
  for (int c = 0; c < 2; ++c) {
    grids[c].width = 32;
    grids[c].height = 32;
    grids[c].scale_x = 0.5;
    grids[c].scale_y = 0.5;
  }

  // Point X = (0, 0, 5). For a view with world-to-camera translation (x_c, 0, 0) and identity rotation,
  // camera X in cam0 is x_c, so px.x = 32 + 40*(x_c/5) = 32 + 8*x_c,
  // and grid u = px.x * 0.5 - 0.5 = 15.5 + 4*x_c.
  // Set up 4 views at x_c = 0.05 (u=15.7 -> corners x0=15,16):
  //   views 0..2: pure interior foreground (weight=255, green (20,160,40))
  //   view 3: same green except corner (16, 15) is masked sky (weight=0, white (255,255,255))
  // Plus a 4th pure interior view at x_c = -0.35 (u=14.3 -> corners 14,15, pure green)
  // so 4 total views exist and trimming can never be polluted by view 3.
  const std::array<double, 4> x_offsets{0.05, 0.15, -0.35, 0.05};
  std::vector<DiffuseViewRecord> records;
  model.images.resize(4);
  for (uint32_t i = 0; i < 4; ++i) {
    model.images[i].camera = 0;
    model.images[i].registered = true;
    model.images[i].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d(x_offsets[i], 0.0, 0.0));

    DiffuseViewRecord rec;
    rec.image_id = i;
    rec.camera_id = 0;
    rec.depth_mm = Image::Create(32, 32, 1, PixelType::U16, false);
    rec.diffuse_weight = Image::Create(32, 32, 1, PixelType::U8, false);
    rec.srgb_cal = Image::Create(32, 32, 3, PixelType::U8, false);
    for (int y = 0; y < 32; ++y) {
      for (int x = 0; x < 32; ++x) {
        rec.depth_mm.At<uint16_t>(y, x) = 5000u;
        rec.diffuse_weight.At<uint8_t>(y, x) = 255;
        uint8_t* rgb = &rec.srgb_cal.At<uint8_t>(y, x, 0);
        rgb[0] = 20;
        rgb[1] = 160;
        rgb[2] = 40;
      }
    }
    if (i == 3) {
      // Bright white sky cell at corner (x=16, y=15) right next to u=15.7, v=15.5.
      rec.diffuse_weight.At<uint8_t>(15, 16) = 0;
      uint8_t* sky = &rec.srgb_cal.At<uint8_t>(15, 16, 0);
      sky[0] = 255;
      sky[1] = 255;
      sky[2] = 255;
    }
    records.push_back(std::move(rec));
  }

  // Also add one view where all 4 views have sky corner (0) to verify rejection when <3 valid views remain:
  // First test 3 clean + 1 contaminated-corner view -> recolored_points == 1, color stays green (20,160,40).
  const fs::path views_path = tmp_dir / "diffuse_views.bin";
  WriteDiffuseViewsArchive(views_path, grids, records);

  const fs::path ply_path = tmp_dir / "points3D.ply";
  {
    std::ofstream out(ply_path, std::ios::binary);
    out << "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
           "property float x\nproperty float y\nproperty float z\n"
           "property float nx\nproperty float ny\nproperty float nz\n"
           "property uchar red\nproperty uchar green\nproperty uchar blue\n"
           "end_header\n";
    const float xyz_n[6]{0.0f, 0.0f, 5.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t init_rgb[3]{9, 9, 9};
    out.write(reinterpret_cast<const char*>(xyz_n), sizeof(xyz_n));
    out.write(reinterpret_cast<const char*>(init_rgb), sizeof(init_rgb));
  }

  const Json report = RecolorPlyDiffuse(ply_path, model, nullptr, views_path, 1);
  Require(report.at("recolored_points").get<uint64_t>() == 1,
          "Expected 3 clean interior views to recolor the point");

  // Verify the contaminated view 3 (which would raise R and B) was rejected.
  std::ifstream in(ply_path, std::ios::binary);
  std::string line;
  while (std::getline(in, line)) {
    if (line == "end_header")
      break;
  }
  in.seekg(24, std::ios::cur);
  uint8_t rgb_out[3]{};
  in.read(reinterpret_cast<char*>(rgb_out), 3);
  Require(std::abs(int(rgb_out[0]) - 20) <= 2 &&
              std::abs(int(rgb_out[1]) - 160) <= 2 &&
              std::abs(int(rgb_out[2]) - 40) <= 2,
          "Sky corner cell must not bleed into RecolorPlyDiffuse color");

  // Taint one more view so 2 clean agreeing views remain -> accepted cleanly without sky bleed.
  records[0].diffuse_weight.At<uint8_t>(15, 16) = 0;
  records[0].srgb_cal.At<uint8_t>(15, 16, 0) = 255;
  records[0].srgb_cal.At<uint8_t>(15, 16, 1) = 255;
  records[0].srgb_cal.At<uint8_t>(15, 16, 2) = 255;
  WriteDiffuseViewsArchive(views_path, grids, records);
  const Json report2 = RecolorPlyDiffuse(ply_path, model, nullptr, views_path, 1);
  Require(report2.at("recolored_points").get<uint64_t>() == 1 &&
              report2.at("recolored_two_view").get<uint64_t>() == 1,
          "2 clean photometrically agreeing views should recolor cleanly");
  {
    std::ifstream in2(ply_path, std::ios::binary);
    std::string l2;
    while (std::getline(in2, l2))
      if (l2 == "end_header")
        break;
    in2.seekg(24, std::ios::cur);
    uint8_t rgb2[3]{};
    in2.read(reinterpret_cast<char*>(rgb2), 3);
    Require(std::abs(int(rgb2[0]) - 20) <= 2 && std::abs(int(rgb2[1]) - 160) <= 2 &&
                std::abs(int(rgb2[2]) - 40) <= 2,
            "2-view recolor must not bleed sky corner");
  }

  // If the 2 clean views disagree strongly in brightness/color -> must reject and keep fallback.
  for (int y = 0; y < 32; ++y)
    for (int x = 0; x < 32; ++x) {
      uint8_t* rgb = &records[2].srgb_cal.At<uint8_t>(y, x, 0);
      rgb[0] = 220;
      rgb[1] = 30;
      rgb[2] = 30;
    }
  WriteDiffuseViewsArchive(views_path, grids, records);
  const Json report3 = RecolorPlyDiffuse(ply_path, model, nullptr, views_path, 1);
  Require(report3.at("recolored_points").get<uint64_t>() == 0,
          "Disagreeing 2-view observations must be rejected");

  // Only 1 clean view remaining -> must reject.
  records[1].diffuse_weight.At<uint8_t>(15, 16) = 0;
  WriteDiffuseViewsArchive(views_path, grids, records);
  const Json report4 = RecolorPlyDiffuse(ply_path, model, nullptr, views_path, 1);
  Require(report4.at("recolored_points").get<uint64_t>() == 0,
          "Single clean view must not be recolored");
}

void TestA5RecolorVisibilityFirstTier2AndDiffuseDepth() {
  TempDirGuard tmp_guard("a5_recolor_vis");
  const fs::path& tmp_dir = tmp_guard.path;

  // Part 1: BuildDiffuseDepth cleans 1-px poke-through without 5x5 halo bloat, preserves oblique
  // median (not d_min), and marks strongly bimodal edges.
  {
    Image d1024 = Image::Create(128, 128, 1, PixelType::F32, true);
    for (int y = 0; y < 128; ++y)
      for (int x = 0; x < 128; ++x)
        d1024.At<float>(y, x) = 4.0f + 0.01f * float(x);
    for (int y = 20; y < 80; ++y)
      d1024.At<float>(y, 30) = 1.5f;
    for (int y = 90; y <= 100; ++y)
      for (int x = 90; x <= 100; ++x)
        d1024.At<float>(y, x) = 2.0f;
    d1024.At<float>(95, 95) = 12.0f;  // 1-px poke-through leak

    Image depth_mm;
    static_masks_internal::BitMask2D bimodal;
    static_masks_internal::BuildDiffuseDepth(d1024, 64, 64, depth_mm, bimodal);
    Require(depth_mm.width == 64 && depth_mm.height == 64 && depth_mm.type == PixelType::U16,
            "BuildDiffuseDepth output shape/type mismatch");
    const uint16_t fg_mm = depth_mm.At<uint16_t>(47, 47);
    Require(fg_mm >= 1950u && fg_mm <= 2050u,
            "3x3 guard in BuildDiffuseDepth must remove 1-px background poke-through");
    const uint16_t near_stalk_mm = depth_mm.At<uint16_t>(25, 16);
    Require(near_stalk_mm >= 4250u && near_stalk_mm <= 4400u,
            "Background 2 px from 1-px stalk must survive 3x3 guard without 5x5 halo wipeout");
    const uint16_t obl_mm = depth_mm.At<uint16_t>(10, 32);
    Require(obl_mm >= 4640u && obl_mm <= 4655u && !bimodal.Get(10, 32),
            "Oblique continuous surface must preserve cell median and not flag bimodal");

    Image d_bm = Image::Create(16, 16, 1, PixelType::F32, true);
    for (int y = 0; y < 16; ++y)
      for (int x = 0; x < 16; ++x)
        d_bm.At<float>(y, x) = (x < 6) ? 2.0f : 6.0f;
    Image bm_mm;
    static_masks_internal::BitMask2D bm_flag;
    static_masks_internal::BuildDiffuseDepth(d_bm, 4, 4, bm_mm, bm_flag);
    Require(bm_flag.Get(2, 1), "Depth-discontinuity cell must be marked bimodal");
  }

  // Part 2: Visibility-first search recovers vertex occluded in nearest 30 views (+ Tier-2 35 m
  // recovery + depth-consistent bilinear RGB zero cross-depth bleed).
  Reconstruction model;
  for (int c = 0; c < 2; ++c) {
    Camera cam;
    cam.label = c == 0 ? "L" : "R";
    cam.width = 64;
    cam.height = 64;
    cam.params = {40.0, 40.0, 32.0, 32.0, 0.0, 0.0, 0.0, 0.0};
    cam.principal_offset = {0.0, 0.0};
    model.cameras[c] = cam;
  }
  std::array<PhotometricCamGrid, 2> grids{};
  for (int c = 0; c < 2; ++c) {
    grids[c].width = 32;
    grids[c].height = 32;
    grids[c].scale_x = 0.5;
    grids[c].scale_y = 0.5;
  }

  std::vector<DiffuseViewRecord> records;
  const uint32_t n_occ = 30;
  const uint32_t n_vis0 = 4;
  const uint32_t n_vis1 = 3;
  model.images.resize(n_occ + n_vis0 + n_vis1);
  auto make_rec = [&](uint32_t id, const Eigen::Vector3d& C, uint16_t d_mm,
                      std::array<uint8_t, 3> rgb, bool add_far_corner) {
    model.images[id].camera = 0;
    model.images[id].registered = true;
    model.images[id].pose.Set(Eigen::Quaterniond::Identity(), -C);
    DiffuseViewRecord rec;
    rec.image_id = id;
    rec.camera_id = 0;
    rec.depth_mm = Image::Create(32, 32, 1, PixelType::U16, false);
    rec.diffuse_weight = Image::Create(32, 32, 1, PixelType::U8, false);
    rec.srgb_cal = Image::Create(32, 32, 3, PixelType::U8, false);
    for (int y = 0; y < 32; ++y) {
      for (int x = 0; x < 32; ++x) {
        rec.depth_mm.At<uint16_t>(y, x) = d_mm;
        rec.diffuse_weight.At<uint8_t>(y, x) = 255;
        uint8_t* p = &rec.srgb_cal.At<uint8_t>(y, x, 0);
        p[0] = rgb[0];
        p[1] = rgb[1];
        p[2] = rgb[2];
      }
    }
    if (add_far_corner) {
      rec.depth_mm.At<uint16_t>(15, 16) = 12000u;
      uint8_t* p = &rec.srgb_cal.At<uint8_t>(15, 16, 0);
      p[0] = 10;
      p[1] = 20;
      p[2] = 250;
    }
    return rec;
  };

  for (uint32_t i = 0; i < n_occ; ++i) {
    const double x = -0.3 + 0.02 * double(i);
    const double z = 2.0 + 0.05 * double(i);
    records.push_back(make_rec(i, Eigen::Vector3d(x, 0.0, z), 1000u, {250, 10, 10}, false));
  }
  for (uint32_t i = 0; i < n_vis0; ++i) {
    const double z = -0.1 * double(i);
    const uint16_t d_mm = uint16_t(std::lround((5.0 - z) * 1000.0));
    records.push_back(
        make_rec(n_occ + i, Eigen::Vector3d(-0.05, 0.0, z), d_mm, {25, 185, 45}, true));
  }
  for (uint32_t i = 0; i < n_vis1; ++i) {
    const double x = -0.2 + 0.2 * double(i);
    records.push_back(make_rec(n_occ + n_vis0 + i, Eigen::Vector3d(x, 0.0, 5.0), 35000u,
                               {210, 110, 20}, false));
  }

  const fs::path views_path = tmp_dir / "diffuse_views.bin";
  WriteDiffuseViewsArchive(views_path, grids, records);
  const fs::path ply_path = tmp_dir / "points3D.ply";
  {
    std::ofstream out(ply_path, std::ios::binary);
    out << "ply\nformat binary_little_endian 1.0\nelement vertex 2\n"
           "property float x\nproperty float y\nproperty float z\n"
           "property float nx\nproperty float ny\nproperty float nz\n"
           "property uchar red\nproperty uchar green\nproperty uchar blue\n"
           "end_header\n";
    const float v0[6]{0.0f, 0.0f, 5.0f, 0.0f, 0.0f, 0.0f};
    const float v1[6]{0.0f, 0.0f, 40.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t init_rgb[3]{9, 9, 9};
    out.write(reinterpret_cast<const char*>(v0), sizeof(v0));
    out.write(reinterpret_cast<const char*>(init_rgb), sizeof(init_rgb));
    out.write(reinterpret_cast<const char*>(v1), sizeof(v1));
    out.write(reinterpret_cast<const char*>(init_rgb), sizeof(init_rgb));
  }

  const Json report = RecolorPlyDiffuse(ply_path, model, nullptr, views_path, 2);
  Require(report.at("recolored_points").get<uint64_t>() == 2,
          "Visibility-first + Tier-2 search must recolor both occluded-nearest and 35 m vertices");

  std::ifstream in(ply_path, std::ios::binary);
  std::string line;
  while (std::getline(in, line))
    if (line == "end_header")
      break;
  uint8_t rgb0[3]{}, rgb1[3]{};
  in.seekg(24, std::ios::cur);
  in.read(reinterpret_cast<char*>(rgb0), 3);
  in.seekg(24, std::ios::cur);
  in.read(reinterpret_cast<char*>(rgb1), 3);
  Require(std::abs(int(rgb0[0]) - 25) <= 3 && std::abs(int(rgb0[1]) - 185) <= 3 &&
              std::abs(int(rgb0[2]) - 45) <= 3,
          "Vertex 0 must recover pure green without bleed from 12 m blue corner");
  Require(std::abs(int(rgb1[0]) - 210) <= 3 && std::abs(int(rgb1[1]) - 110) <= 3 &&
              std::abs(int(rgb1[2]) - 20) <= 3,
          "Vertex 1 at 35 m must recover Tier-2 orange color");
}


void TestRecolorPlyDiffuseThinWallSingleSideHemisphere() {
  TempDirGuard tmp_guard("recolor_thinwall");
  const fs::path& tmp_dir = tmp_guard.path;
  struct Cleanup {
    fs::path dir;
    ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
  } cleanup{tmp_dir};

  Reconstruction model;
  for (int c = 0; c < 2; ++c) {
    Camera cam;
    cam.label = c == 0 ? "L" : "R";
    cam.width = 64;
    cam.height = 64;
    cam.params = {40.0, 40.0, 32.0, 32.0, 0.0, 0.0, 0.0, 0.0};
    cam.principal_offset = {0.0, 0.0};
    model.cameras[c] = cam;
  }
  std::array<PhotometricCamGrid, 2> grids{};
  for (int c = 0; c < 2; ++c) {
    grids[c].width = 32;
    grids[c].height = 32;
    grids[c].scale_x = 0.5;
    grids[c].scale_y = 0.5;
  }

  // 3 cm thin wall: front surface at z = +0.015 (white), back surface at z = -0.015 (dark blue).
  // 3 front cameras at (x_i, 0, +3.0) looking toward -Z; 3 back cameras at (x_i, 0, -3.0) looking toward +Z.
  std::vector<DiffuseViewRecord> records;
  model.images.resize(6);
  const std::array<double, 3> x_pos{-0.15, 0.0, 0.15};
  const Eigen::Quaterniond q_front(Eigen::AngleAxisd(Pi, Eigen::Vector3d::UnitX()));
  const Eigen::Quaterniond q_back = Eigen::Quaterniond::Identity();
  for (uint32_t i = 0; i < 6; ++i) {
    const bool is_front = (i < 3);
    const Eigen::Quaterniond q = is_front ? q_front : q_back;
    const Eigen::Vector3d C(x_pos[i % 3], 0.0, is_front ? 3.0 : -3.0);
    model.images[i].camera = 0;
    model.images[i].registered = true;
    model.images[i].pose.Set(q, -(q * C));

    DiffuseViewRecord rec;
    rec.image_id = i;
    rec.camera_id = 0;
    rec.depth_mm = Image::Create(32, 32, 1, PixelType::U16, false);
    rec.diffuse_weight = Image::Create(32, 32, 1, PixelType::U8, false);
    rec.srgb_cal = Image::Create(32, 32, 3, PixelType::U8, false);
    for (int y = 0; y < 32; ++y) {
      for (int x = 0; x < 32; ++x) {
        rec.depth_mm.At<uint16_t>(y, x) = 2985u;
        rec.diffuse_weight.At<uint8_t>(y, x) = 255;
        uint8_t* rgb = &rec.srgb_cal.At<uint8_t>(y, x, 0);
        if (is_front) {
          rgb[0] = 235;
          rgb[1] = 235;
          rgb[2] = 235;
        } else {
          rgb[0] = 20;
          rgb[1] = 60;
          rgb[2] = 220;
        }
      }
    }
    records.push_back(std::move(rec));
  }

  const fs::path views_path = tmp_dir / "diffuse_views.bin";
  WriteDiffuseViewsArchive(views_path, grids, records);

  const fs::path ply_path = tmp_dir / "points3D.ply";
  {
    std::ofstream out(ply_path, std::ios::binary);
    out << "ply\nformat binary_little_endian 1.0\nelement vertex 2\n"
           "property float x\nproperty float y\nproperty float z\n"
           "property float nx\nproperty float ny\nproperty float nz\n"
           "property uchar red\nproperty uchar green\nproperty uchar blue\n"
           "end_header\n";
    const float v0[6]{0.0f, 0.0f, 0.015f, 0.0f, 0.0f, 0.0f};
    const float v1[6]{0.0f, 0.0f, -0.015f, 0.0f, 0.0f, 0.0f};
    const uint8_t init_rgb[3]{100, 100, 100};
    out.write(reinterpret_cast<const char*>(v0), sizeof(v0));
    out.write(reinterpret_cast<const char*>(init_rgb), sizeof(init_rgb));
    out.write(reinterpret_cast<const char*>(v1), sizeof(v1));
    out.write(reinterpret_cast<const char*>(init_rgb), sizeof(init_rgb));
  }

  const Json report = RecolorPlyDiffuse(ply_path, model, nullptr, views_path, 1);
  Require(report.at("recolored_points").get<uint64_t>() == 2,
          "Expected both front and back thin-wall vertices to recolor");

  std::ifstream in(ply_path, std::ios::binary);
  std::string line;
  while (std::getline(in, line)) {
    if (line == "end_header")
      break;
  }
  uint8_t rgb0[3]{}, rgb1[3]{};
  in.seekg(24, std::ios::cur);
  in.read(reinterpret_cast<char*>(rgb0), 3);
  in.seekg(24, std::ios::cur);
  in.read(reinterpret_cast<char*>(rgb1), 3);
  Require(rgb0[0] > 220 && rgb0[1] > 220 && rgb0[2] > 220 && std::abs(int(rgb0[2]) - int(rgb0[0])) < 10,
          "Thin-wall front vertex must stay white without back-side blue bleed");
  Require(rgb1[0] < 35 && rgb1[2] > 200,
          "Thin-wall back vertex must stay blue without front-side white bleed");
}


void TestCameraCalibInputsAndValidation() {
  TempDirGuard tmp_guard("calib");
  const fs::path& tmp = tmp_guard.path;
  fs::create_directories(tmp / "photos");

  auto write_text = [](const fs::path& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary);
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
  };

  // Write minimal valid 32x32 JPEGs and matching navigation/camerapos/las-stub?
  // First verify SceneInputs JSON roundtrip and mutual-exclusion / validation in ReadScene.
  SceneInputs orig;
  orig.camera_calib = tmp / "calib.json";
  orig.photos = {tmp / "photos"};
  orig.camera_positions = tmp / "cam.txt";
  orig.navigation = tmp / "pos.txt";
  orig.enh = tmp / "enh.txt";
  orig.las = tmp / "cloud.las";
  const Json j = orig.ToJson();
  Require(j.contains("camera_calib") && j.at("project").get<std::string>().empty(),
          "SceneInputs::ToJson should record camera_calib");
  const SceneInputs back = SceneInputs::FromJson(j);
  Require(back.camera_calib == orig.camera_calib, "SceneInputs::FromJson camera_calib mismatch");

  // Legacy SceneInputs JSON without camera_calib must still parse cleanly.
  Json legacy = j;
  legacy.erase("camera_calib");
  legacy["project"] = (tmp / "test.pro").u8string();
  const SceneInputs legacy_back = SceneInputs::FromJson(legacy);
  Require(legacy_back.camera_calib.empty() && legacy_back.project == tmp / "test.pro",
          "Legacy SceneInputs::FromJson failed");

  // Verify ReadScene rejects specifying both project and camera_calib, or neither.
  bool threw_both = false;
  try {
    SceneInputs both = orig;
    both.project = tmp / "test.pro";
    (void)ReadScene(both);
  } catch (const std::runtime_error&) {
    threw_both = true;
  }
  Require(threw_both, "ReadScene should reject specifying both project and camera_calib");

  // Verify ReadScene builds identical cameras from .pro and camera_calib JSON up to CameraPos check.
  const fs::path pro_path = tmp / "scene.pro";
  const fs::path calib_path = tmp / "calib.json";
  const double px_size = 0.0024;
  const double focal = 2.7;
  const Json pro_json = {
      {"cameraDevices",
       {{"devices",
         {{{"deviceId", "camera_L"},
           {"dataBasicParams",
            {{"photoWidth", 64}, {"photoHeight", 64}, {"pixelSize", px_size}, {"focalLength", focal}}},
           {"dataSensorParams",
            {{"principalX", 0.012}, {"principalY", -0.024}, {"k1", 0.01}, {"k2", -0.002}, {"k3", 0.0003}, {"p3", -0.0001}}}},
          {{"deviceId", "camera_R"},
           {"dataBasicParams",
            {{"photoWidth", 64}, {"photoHeight", 64}, {"pixelSize", px_size}, {"focalLength", focal}}},
           {"dataSensorParams",
            {{"principalX", -0.01}, {"principalY", 0.015}, {"k1", 0.012}, {"k2", -0.003}, {"k3", 0.0004}, {"p3", -0.0002}}}}}}}}};
  const Json calib_json = {
      {"left",
       {{"photo_width", 64},
        {"photo_height", 64},
        {"pixel_size", px_size},
        {"focal_length", focal},
        {"principal_x", 0.012},
        {"principal_y", -0.024},
        {"k1", 0.01},
        {"k2", -0.002},
        {"k3", 0.0003},
        {"p3", -0.0001}}},
      {"right",
       {{"photo_width", 64},
        {"photo_height", 64},
        {"pixel_size", px_size},
        {"focal_length", focal},
        {"principal_x", -0.01},
        {"principal_y", 0.015},
        {"k1", 0.012},
        {"k2", -0.003},
        {"k3", 0.0004},
        {"p3", -0.0002}}}};
  WriteJson(pro_path, pro_json);
  WriteJson(calib_path, calib_json);

  Image img;
  img.width = 64;
  img.height = 64;
  img.channels = 3;
  img.type = PixelType::U8;
  img.bytes.assign(size_t(64) * 64 * 3, uint8_t(120));
  std::ostringstream cam_pos;
  for (int i = 0; i < 4; ++i) {
    const std::string side = (i % 2 == 0) ? "L" : "R";
    const std::string fname = "2300-100-00" + std::to_string(i) + "_000" + std::to_string(i) + "-" + side + ".JPG";
    WriteImage(tmp / "photos" / fname, img.View());
    cam_pos << fname << " 0 2300 " << (100.0 + i) << " " << i << " 0 0 1 0 0 0\n";
  }
  write_text(orig.camera_positions, cam_pos.str());
  write_text(orig.navigation, "2300 99.0 0 0 0\n2300 105.0 10 0 0\n");
  write_text(orig.enh, "2300 99.0 0 0 0\n2300 105.0 10 0 0\n");
  write_text(orig.las, "stub");

  SceneInputs pro_in = orig;
  pro_in.camera_calib.clear();
  pro_in.project = pro_path;
  const Scene s_pro = ReadScene(pro_in);
  const Scene s_calib = ReadScene(orig);
  for (int side = 0; side < 2; ++side) {
    Require(s_pro.cameras[side].width == s_calib.cameras[side].width, "Camera width mismatch");
    Require(s_pro.cameras[side].height == s_calib.cameras[side].height, "Camera height mismatch");
    for (int k = 0; k < 8; ++k) {
      RequireNearScalar(s_pro.cameras[side].params[k], s_calib.cameras[side].params[k], 1e-12,
                        "Camera param mismatch between .pro and camera_calib");
    }
  }
  Require(s_calib.project.empty() && s_calib.sources.contains("camera_calib"),
          "camera_calib ReadScene should record camera_calib source");

  std::error_code ec;
  fs::remove_all(tmp, ec);
}


void TestSceneBundleRoundtripAndBounds() {
  TempDirGuard tmp_guard("bundle");
  const fs::path& tmp = tmp_guard.path;

  const fs::path min_path = tmp / "min_scene.dat";
  SceneBundle empty_bundle;
  empty_bundle.geom_point_count = 1234567ULL;
  empty_bundle.flags = SceneBundle::kFlagHasSupervision | SceneBundle::kFlagHasPhotometricInfo |
                       SceneBundle::kFlagActiveLight;
  WriteSceneBundle(min_path, empty_bundle);
  Require(fs::file_size(min_path) == 124ULL, "Minimal SceneBundle should be 124 bytes");

  SceneBundle loaded;
  std::string err;
  Require(TryReadSceneBundle(min_path, loaded, err),
          "TryReadSceneBundle should accept minimal 124-byte bundle: " + err);
  Require(SceneBundle::kVersion == 3u && loaded.geom_point_count == 1234567ULL &&
              (loaded.flags & SceneBundle::kFlagHasSupervision) != 0u &&
              (loaded.flags & SceneBundle::kFlagHasPhotometricInfo) != 0u &&
              (loaded.flags & SceneBundle::kFlagActiveLight) != 0u && loaded.images.empty(),
          "Minimal v3 SceneBundle roundtrip mismatch");

  // v3 ImageRecord residual_ev roundtrip: finite values + NaN sentinel + Inf rejection.
  {
    SceneBundle res_bundle;
    res_bundle.flags = SceneBundle::kFlagHasPhotometricInfo;
    res_bundle.registered_images = 2;
    res_bundle.selected_images = 2;
    SceneBundle::ImageRecord r0;
    r0.name = "L/0001.JPG";
    r0.camera_id = 1;
    r0.image_id = 1;
    r0.residual_ev = 4.16f;
    SceneBundle::ImageRecord r1;
    r1.name = "R/0002.JPG";
    r1.camera_id = 2;
    r1.image_id = 2;
    Require(std::isnan(r1.residual_ev), "Default ImageRecord::residual_ev must be NaN, never 0");
    res_bundle.images = {r0, r1};
    const fs::path res_path = tmp / "res_scene.dat";
    WriteSceneBundle(res_path, res_bundle);
    SceneBundle res_loaded;
    Require(TryReadSceneBundle(res_path, res_loaded, err),
            "TryReadSceneBundle must accept v3 finite + NaN residual_ev: " + err);
    Require(res_loaded.images.size() == 2 &&
                std::abs(res_loaded.images[0].residual_ev - 4.16f) < 1e-6f &&
                std::isnan(res_loaded.images[1].residual_ev),
            "v3 residual_ev finite/NaN roundtrip mismatch");

    SceneBundle inf_bundle = res_bundle;
    inf_bundle.images[0].residual_ev = std::numeric_limits<float>::infinity();
    bool threw_inf = false;
    try {
      WriteSceneBundle(tmp / "inf_scene.dat", inf_bundle);
    } catch (const std::runtime_error&) {
      threw_inf = true;
    }
    Require(threw_inf, "WriteSceneBundle must reject infinite residual_ev");
  }

  // ComputeDiffuseViewEvScale: both passive-light and active-light use reference_ev - exposure_ev,
  // returning 1.0 when exposure_valid is false.
  {
    PhotometricCalibration passive;
    passive.calibrated = true;
    passive.active_light = false;
    passive.reference_ev = -0.93;
    passive.exposure_ev = {3.23, -0.90, 2.0};
    passive.exposure_valid = {1, 1, 0};
    passive.pixel_ev_shift = {0.0, 0.03, 0.0};
    RequireNearScalar(ComputeDiffuseViewEvScale(passive, 0), std::exp2(-0.93 - 3.23), 1e-12,
                      "Passive-light diffuse view EV scale must normalize into reference_ev space");
    RequireNearScalar(ComputeDiffuseViewEvScale(passive, 1), std::exp2(-0.93 - (-0.90)), 1e-12,
                      "Passive-light normal frame diffuse view EV scale mismatch");
    RequireNearScalar(ComputeDiffuseViewEvScale(passive, 2), 1.0, 1e-12,
                      "Invalid exposure frame must return 1.0 EV scale");

    PhotometricCalibration active = passive;
    active.active_light = true;
    RequireNearScalar(ComputeDiffuseViewEvScale(active, 0), std::exp2(-0.93 - 3.23), 1e-12,
                      "Active-light diffuse view EV scale must keep reference_ev - exposure_ev");
  }

  // ComputeBrightSideReferenceEv:
  // 1) Dark-heavy bimodal outdoor+indoor scene (70% at +2.6, 30% at -0.9) anchors on sunlit -0.9.
  // 2) Skewed shoulder scene (like 厦门室内: main peak +0.34, p10 = -0.80) caps at p10 + 0.60.
  // 3) Small noisy bright outlier tail (5% at -3.0, 95% at 0.0) stays anchored at 0.0.
  {
    std::vector<double> bimodal;
    for (int i = 0; i < 30; ++i)
      bimodal.push_back(-0.90 + 0.005 * double(i - 15));
    for (int i = 0; i < 70; ++i)
      bimodal.push_back(2.60 + 0.004 * double(i - 35));
    const double ref_bi = ComputeBrightSideReferenceEv(bimodal);
    Require(ref_bi < -0.70 && ref_bi > -1.10,
            "Dark-heavy bimodal scene must anchor reference_ev on sunlit bright mode");

    std::vector<double> skewed;
    for (int i = 0; i < 15; ++i)
      skewed.push_back(-1.10 + 0.04 * double(i));
    for (int i = 0; i < 85; ++i)
      skewed.push_back(0.34 + 0.003 * double(i - 42));
    const double ref_skew = ComputeBrightSideReferenceEv(skewed);
    Require(ref_skew <= -0.10,
            "Skewed bright-shoulder scene must cap reference_ev near p10 + 0.60 EV");

    std::vector<double> outlier;
    for (int i = 0; i < 5; ++i)
      outlier.push_back(-3.0);
    for (int i = 0; i < 95; ++i)
      outlier.push_back(0.0 + 0.002 * double(i - 47));
    const double ref_out = ComputeBrightSideReferenceEv(outlier);
    Require(std::abs(ref_out) < 0.10,
            "Tiny 5% bright outlier cluster must not hijack reference_ev away from main mode");

    // 4) Non-finite entries (NaN / +/-Inf) must be ignored instead of poisoning reference_ev.
    std::vector<double> with_nonfinite = bimodal;
    with_nonfinite.push_back(std::numeric_limits<double>::quiet_NaN());
    with_nonfinite.push_back(std::numeric_limits<double>::infinity());
    with_nonfinite.push_back(-std::numeric_limits<double>::infinity());
    const double ref_nf = ComputeBrightSideReferenceEv(with_nonfinite);
    Require(std::isfinite(ref_nf) && std::abs(ref_nf - ref_bi) < 1e-12,
            "ComputeBrightSideReferenceEv must ignore non-finite entries");
    RequireNearScalar(ComputeBrightSideReferenceEv(
                          {std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity()}),
                      0.0, 1e-12,
                      "ComputeBrightSideReferenceEv must return 0.0 when no finite values exist");
  }

  // Corrupt checksum byte and ensure rejection.
  {
    std::vector<uint8_t> bytes(124);
    std::ifstream in(min_path, std::ios::binary);
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    in.close();
    bytes[10] ^= 0xff;
    const fs::path bad_crc_path = tmp / "bad_crc.dat";
    std::ofstream out(bad_crc_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    out.close();
    Require(!TryReadSceneBundle(bad_crc_path, loaded, err), "Corrupt checksum must fail");
  }

  // Crafted valid-checksum bundle with oversized image_count must fail cleanly without OOM.
  {
    std::vector<uint8_t> bytes(124, 0);
    const uint32_t magic = SceneBundle::kMagic;
    const uint32_t ver = SceneBundle::kVersion;
    const uint32_t fake_img_count = 1000000u;
    std::memcpy(bytes.data() + 0, &magic, 4);
    std::memcpy(bytes.data() + 4, &ver, 4);
    std::memcpy(bytes.data() + 112, &fake_img_count, 4);
    const uint64_t hash = detail::SceneBundleFnv1a64(bytes.data(), 116);
    std::memcpy(bytes.data() + 116, &hash, 8);
    const fs::path crafted_path = tmp / "crafted.dat";
    std::ofstream out(crafted_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    out.close();
    Require(!TryReadSceneBundle(crafted_path, loaded, err),
            "Crafted oversized image_count must fail bounds check");
  }

  std::error_code ec;
  fs::remove_all(tmp, ec);
}


void TestLasReachCacheBitExactPlyParity() {
  TempDirGuard tmp_guard("las_reach_parity");
  const fs::path& tmp = tmp_guard.path;
  std::error_code ec;

  const Eigen::Vector3d origin(10.0, -5.0, 0.0);
  const Eigen::Vector3d scale(0.001, 0.001, 0.001);
  auto to_raw = [&](const Eigen::Vector3d& world) -> std::array<int32_t, 3> {
    return {static_cast<int32_t>(std::llround((world.x() - origin.x()) / scale.x())),
            static_cast<int32_t>(std::llround((world.y() - origin.y()) / scale.y())),
            static_cast<int32_t>(std::llround((world.z() - origin.z()) / scale.z()))};
  };

  std::vector<LasPoint> records;
  for (int i = 0; i < 40; ++i) {
    LasPoint p{};
    p.raw = to_raw(Eigen::Vector3d(-1.5 + 0.1 * (i % 8), -1.0 + 0.4 * (i / 8), 5.0 + 0.5 * i));
    p.classification = 2;
    p.rgb = {static_cast<uint16_t>(1000 + 300 * i), static_cast<uint16_t>(40000 - 200 * i),
             static_cast<uint16_t>(2500 + 150 * i)};
    records.push_back(p);
  }
  for (int i = 0; i < 10; ++i) {
    LasPoint noise{};
    noise.raw = to_raw(Eigen::Vector3d(0.2 * i, 0.0, 8.0));
    noise.classification = 7;
    noise.rgb = {65535, 0, 0};
    records.push_back(noise);

    LasPoint withheld{};
    withheld.raw = to_raw(Eigen::Vector3d(-0.2 * i, 0.3, 9.0));
    withheld.classification = 128;
    withheld.rgb = {0, 65535, 0};
    records.push_back(withheld);
  }
  // Behind camera (culled by frustum, inside reach_bounds)
  for (int i = 0; i < 10; ++i) {
    LasPoint behind{};
    behind.raw = to_raw(Eigen::Vector3d(0.1 * i, -0.2 * i, -25.0));
    behind.classification = 2;
    behind.rgb = {500, 600, 700};
    records.push_back(behind);
  }
  // Beyond MaxDepth + 2.5 m (out of reach)
  for (int i = 0; i < 15; ++i) {
    LasPoint far_pt{};
    far_pt.raw = to_raw(Eigen::Vector3d(0.3 * i, 0.1 * i, 150.0));
    far_pt.classification = 2;
    far_pt.rgb = {800, 900, 1000};
    records.push_back(far_pt);
  }

  const fs::path las_path = tmp / "parity.las";
  WriteSyntheticLas12Format2(las_path, origin, scale, records);
  const LasHeader header = ReadLasHeader(las_path);

  Reconstruction model;
  model.cameras[0] = MakeFisheyeCamera(0);
  model.cameras[1] = MakeFisheyeCamera(1);
  ModelImage img;
  img.camera = 0;
  img.registered = true;
  img.pose = Pose{};
  model.images.push_back(std::move(img));

  const fs::path ply_direct = tmp / "direct.ply";
  const Json report_direct = ExportLasPly(las_path, header, ply_direct, 0.25, &model);

  const fs::path coords_cache = tmp / "reach_coords.cache";
  const fs::path rgb_cache = tmp / "reach_rgb.cache";
  {
    auto reach = std::make_unique<LasReachData>();
    reach->coordinates_file = coords_cache;
    reach->rgb_file = rgb_cache;
    reach->source_metadata = FileMetadata(las_path);
    reach->total_records = header.count;
    reach->has_rgb = true;

    std::ofstream c_out(coords_cache, std::ios::binary);
    std::ofstream r_out(rgb_cache, std::ios::binary);
    const double reach_m = 68.035;
    for (const auto& p : records) {
      if (!KeepLasPoint(p)) {
        ++reach->excluded_count;
        continue;
      }
      const Eigen::Vector3d w = LasCoordinates(header, p);
      if (w.cwiseAbs().maxCoeff() > reach_m) {
        ++reach->out_of_reach_count;
        continue;
      }
      c_out.write(reinterpret_cast<const char*>(p.raw.data()),
                  static_cast<std::streamsize>(sizeof(p.raw)));
      r_out.write(reinterpret_cast<const char*>(p.rgb.data()),
                  static_cast<std::streamsize>(sizeof(p.rgb)));
      ++reach->kept_count;
    }
    c_out.close();
    r_out.close();
    Require(bool(c_out) && bool(r_out), "Failed to write reach cache fixture");

    const fs::path ply_cached = tmp / "cached.ply";
    const Json report_cached =
        ExportLasPly(las_path, header, ply_cached, 0.25, &model, {}, {}, reach.get());

    auto read_bytes = [](const fs::path& p) {
      std::ifstream in(p, std::ios::binary);
      return std::vector<char>(std::istreambuf_iterator<char>(in), {});
    };
    const auto b_direct = read_bytes(ply_direct);
    const auto b_cached = read_bytes(ply_cached);
    Require(!b_direct.empty() && b_direct == b_cached,
            "Cached ExportLasPly must produce byte-identical PLY to direct ScanLas");
    Require(report_direct.at("points") == report_cached.at("points") &&
                report_direct.at("accepted_records") == report_cached.at("accepted_records") &&
                report_direct.at("excluded_withheld_or_noise") ==
                    report_cached.at("excluded_withheld_or_noise") &&
                report_direct.at("culled_out_of_view") == report_cached.at("culled_out_of_view") &&
                report_direct.at("rgb_encoding") == report_cached.at("rgb_encoding"),
            "Cached ExportLasPly report counts must match direct ScanLas");
    Require(fs::exists(coords_cache) && fs::exists(rgb_cache),
            "Cache files should exist until LasReachData destructs");
  }
  Require(!fs::exists(coords_cache) && !fs::exists(rgb_cache),
          "~LasReachData must delete temporary cache files on destruction");

  fs::remove_all(tmp, ec);
}


void TestLasRecheckMatchesBruteForce() {
  TempDirGuard tmp_guard("las_recheck");
  const fs::path& tmp = tmp_guard.path;
  std::error_code ec;

  const Eigen::Vector3d las_origin(0.0, 0.0, 0.0);
  const Eigen::Vector3d las_scale(0.001, 0.001, 0.001);
  std::mt19937 rng(20261208);
  std::uniform_real_distribution<double> xy_dist(-6.0, 6.0);
  std::uniform_real_distribution<double> z_dist(-2.0, 4.0);

  std::vector<LasPoint> records;
  std::vector<Eigen::Vector3d> valid_world;
  for (int i = 0; i < 200; ++i) {
    LasPoint p{};
    const double x = xy_dist(rng), y = xy_dist(rng), z = z_dist(rng);
    p.raw = {static_cast<int32_t>(std::llround(x / las_scale.x())),
             static_cast<int32_t>(std::llround(y / las_scale.y())),
             static_cast<int32_t>(std::llround(z / las_scale.z()))};
    if (i % 10 == 0)
      p.classification = 7;
    else if (i % 15 == 0)
      p.classification = 128;
    else
      p.classification = 2;
    records.push_back(p);
    if (KeepLasPoint(p)) {
      valid_world.emplace_back(p.raw[0] * las_scale.x(), p.raw[1] * las_scale.y(),
                               p.raw[2] * las_scale.z());
    }
  }

  const fs::path las_path = tmp / "recheck.las";
  WriteSyntheticLas12Format2(las_path, las_origin, las_scale, records);
  const LasHeader header = ReadLasHeader(las_path);

  const Eigen::Vector3d query_origin(1.5, -0.5, 0.2);
  const double cell_size = 1.5;
  std::vector<Eigen::Vector3d> queries;
  std::vector<double> max_tol;
  // Mix near-point queries, mid-range queries, and far-away queries.
  for (size_t i = 0; i < 15; ++i) {
    const Eigen::Vector3d delta(0.12 * double(i % 5), -0.15 * double(i / 5), 0.1);
    queries.push_back((valid_world[i * 7] + delta) - query_origin);
    max_tol.push_back(i % 2 == 0 ? 0.8 : 0.05);
  }
  for (int i = 0; i < 5; ++i) {
    queries.emplace_back(2.0 + 0.5 * i, -2.0, 0.5);
    max_tol.push_back(1.2);
  }
  for (int i = 0; i < 5; ++i) {
    queries.emplace_back(80.0 + 10.0 * i, 40.0, -30.0);
    max_tol.push_back(1.0);
  }

  std::vector<double> best_dist;
  std::vector<uint8_t> resolved;
  RecheckLasSupportDistances(las_path, header, query_origin, queries, cell_size, max_tol, best_dist,
                             resolved);
  Require(best_dist.size() == queries.size() && resolved.size() == queries.size(),
          "Output vector sizes must match queries");

  for (size_t i = 0; i < queries.size(); ++i) {
    double bf = INFINITY;
    for (const auto& vw : valid_world)
      bf = std::min(bf, ((vw - query_origin) - queries[i]).norm());
    if (bf <= max_tol[i] - 1e-6) {
      Require(resolved[i] == 1, "Point within max_tol must be marked resolved");
      RequireNearScalar(best_dist[i], bf, 1e-9, "Resolved distance mismatch against brute force");
    } else if (bf > max_tol[i] + 1e-6) {
      Require(resolved[i] == 0, "Point beyond max_tol must stay unresolved");
      if (bf <= cell_size - 1e-6)
        RequireNearScalar(best_dist[i], bf, 1e-9, "Unresolved in-cell best_dist mismatch");
    }
  }

  fs::remove_all(tmp, ec);
}


void TestColmapIOBinaryRoundtrip() {
  TempDirGuard tmp_guard("colmap_io");
  const fs::path& tmp = tmp_guard.path;
  std::error_code ec;
  fs::create_directories(tmp / "sparse/0");

  Scene scene;
  scene.cameras[0] = MakeFisheyeCamera(0);
  scene.cameras[1] = MakeFisheyeCamera(1);
  scene.images.resize(2);
  scene.images[0].id = 0;
  scene.images[0].camera = 0;
  scene.images[0].name = "cam0/frame_0001.jpg";
  scene.images[1].id = 1;
  scene.images[1].camera = 1;
  scene.images[1].name = "cam1/frame_0001.jpg";

  Reconstruction model;
  model.cameras = scene.cameras;
  model.images.resize(2);
  model.images[0].camera = 0;
  model.images[0].registered = true;
  model.images[0].pose = Pose{};

  model.images[1].camera = 1;
  model.images[1].registered = true;
  const Eigen::Quaterniond q1(Eigen::AngleAxisd(0.18, Eigen::Vector3d(0.0, 1.0, 0.2).normalized()));
  const Eigen::Vector3d t1(-0.85, 0.05, 0.12);
  model.images[1].pose.params = {q1.x(), q1.y(), q1.z(), q1.w(), t1.x(), t1.y(), t1.z()};

  const std::vector<Eigen::Vector3d> pts = {
      {0.2, -0.3, 4.5},
      {-1.1, 0.7, 6.2},
      {0.8, 0.9, 5.1},
  };
  model.points.resize(pts.size());
  for (size_t pid = 0; pid < pts.size(); ++pid) {
    auto& pt = model.points[pid];
    pt.xyz = pts[pid];
    pt.color = {static_cast<uint8_t>(40 + 50 * pid), static_cast<uint8_t>(120 + 20 * pid), 210};
    double err_sum = 0.0;
    for (uint32_t img_id = 0; img_id < 2; ++img_id) {
      const Eigen::Vector3d local = model.images[img_id].pose.Apply(pt.xyz);
      const Eigen::Vector2d px = model.cameras[img_id].Project(local);
      const uint32_t feat = static_cast<uint32_t>(model.images[img_id].pixels.size());
      model.images[img_id].pixels.push_back(px);
      model.images[img_id].points.push_back(pid);
      pt.track.push_back({img_id, feat});
      err_sum += (model.cameras[img_id].Project(local) - px).norm();
    }
    pt.error = err_sum / double(pt.track.size());
  }

  WriteColmap(tmp / "sparse/0", scene, model);

  Scene scene_in;
  ShutterMotion unused_motion;
  const Reconstruction loaded = ReadColmap(tmp / "sparse/0", scene_in, nullptr, unused_motion);
  Require(loaded.cameras.size() == 2 && loaded.images.size() == 2 && loaded.points.size() == 3,
          "COLMAP roundtrip count mismatch");
  for (int c = 0; c < 2; ++c) {
    Require(loaded.cameras[c].width == model.cameras[c].width &&
                loaded.cameras[c].height == model.cameras[c].height,
            "COLMAP camera size mismatch");
    for (int k = 0; k < 8; ++k)
      RequireNearScalar(loaded.cameras[c].params[k], model.cameras[c].params[k], 1e-9,
                        "COLMAP camera param mismatch");
  }
  for (size_t i = 0; i < 2; ++i) {
    Require(scene_in.images[i].name == scene.images[i].name &&
                loaded.images[i].camera == model.images[i].camera &&
                loaded.images[i].pixels.size() == model.images[i].pixels.size(),
            "COLMAP image metadata mismatch");
    for (int j = 0; j < 7; ++j)
      RequireNearScalar(loaded.images[i].pose.params[j], model.images[i].pose.params[j], 1e-9,
                        "COLMAP pose param mismatch");
    for (size_t k = 0; k < model.images[i].pixels.size(); ++k) {
      RequireNear(loaded.images[i].pixels[k], model.images[i].pixels[k], 1e-9,
                  "COLMAP pixel coordinate mismatch");
    }
  }
  for (size_t p = 0; p < pts.size(); ++p) {
    RequireNear(loaded.points[p].xyz, model.points[p].xyz, 1e-9, "COLMAP 3D point mismatch");
    Require(loaded.points[p].track.size() == 2, "COLMAP track length mismatch");
  }

  ShutterMotion rs;
  rs.axis = true;
  rs.readout = {0.022, 0.021};
  rs.rotation = {Eigen::Vector3d(0.01, -0.02, 0.005), Eigen::Vector3d(-0.015, 0.01, 0.008)};
  rs.velocity = {Eigen::Vector3d(3.0, -0.5, 0.2), Eigen::Vector3d(2.8, 0.4, -0.1)};
  const Json rs_json = DeliveryShutterJson(scene, model, rs);
  const ShutterMotion rs_loaded = DeliveryShutterFromJson(rs_json, scene_in, loaded);
  Require(rs_loaded.axis == rs.axis, "DeliveryShutter axis mismatch");
  RequireNearScalar(rs_loaded.readout[0], rs.readout[0], 1e-9, "DeliveryShutter readout[0]");
  RequireNearScalar(rs_loaded.readout[1], rs.readout[1], 1e-9, "DeliveryShutter readout[1]");
  for (size_t i = 0; i < 2; ++i) {
    RequireNear(rs_loaded.rotation[i], rs.rotation[i], 1e-9, "DeliveryShutter rotation");
    RequireNear(rs_loaded.velocity[i], rs.velocity[i], 1e-9, "DeliveryShutter velocity");
  }

  fs::remove_all(tmp, ec);
}


void TestGpuSelectionAutoAndInvalidIndex() {
  const CudaDeviceSelection sel = SelectCudaDevice(std::nullopt, 0);
  Require(sel.device_count >= 1, "Expected at least one CUDA device");
  Require(sel.device_index >= 0 && sel.device_index < sel.device_count,
          "Auto-selected CUDA device index out of range");
  Require(ActiveCudaDevice() == sel.device_index,
          "ActiveCudaDevice did not match SelectCudaDevice result");

  const Json info = GpuInfo();
  Require(info.contains("device_index") && info.at("device_index").get<int>() == sel.device_index,
          "GpuInfo missing expected device_index");
  Require(info.contains("device_count") && info.at("device_count").get<int>() == sel.device_count,
          "GpuInfo missing expected device_count");

  bool threw_oob = false;
  try {
    (void)SelectCudaDevice(9999, 0);
  } catch (const std::exception&) {
    threw_oob = true;
  }
  Require(threw_oob, "Expected SelectCudaDevice(9999, 0) to throw");
  Require(ActiveCudaDevice() == sel.device_index,
          "Out-of-range SelectCudaDevice mutated ActiveCudaDevice");

  bool threw_neg = false;
  try {
    (void)SelectCudaDevice(-1, 0);
  } catch (const std::exception&) {
    threw_neg = true;
  }
  Require(threw_neg, "Expected SelectCudaDevice(-1, 0) to throw");
  Require(ActiveCudaDevice() == sel.device_index,
          "Negative SelectCudaDevice mutated ActiveCudaDevice");
}


void TestImageCodecColorRgbAndFastPngFilter() {
  TempDirGuard tmp("codec_rgb_fast_png");
  Image bgr = Image::Create(48, 32, 3, PixelType::U8, false);
  for (int y = 0; y < bgr.height; ++y) {
    for (int x = 0; x < bgr.width; ++x) {
      bgr.At<uint8_t>(y, x, 0) = uint8_t(20 + x * 4);
      bgr.At<uint8_t>(y, x, 1) = uint8_t(50 + y * 5);
      bgr.At<uint8_t>(y, x, 2) = uint8_t(210 - x * 3);
    }
  }
  const fs::path jpg_path = tmp.path / "test.jpg";
  WriteImage(jpg_path, bgr);
  const Image dec_bgr = ReadImage(jpg_path, ImageReadMode::Color);
  const Image dec_rgb = ReadImage(jpg_path, ImageReadMode::ColorRgb);
  Require(dec_bgr.width == 48 && dec_bgr.height == 32 && dec_bgr.channels == 3,
          "Color decode shape mismatch");
  Require(dec_rgb.width == 48 && dec_rgb.height == 32 && dec_rgb.channels == 3,
          "ColorRgb decode shape mismatch");
  for (int y = 0; y < dec_bgr.height; ++y) {
    for (int x = 0; x < dec_bgr.width; ++x) {
      Require(dec_rgb.At<uint8_t>(y, x, 0) == dec_bgr.At<uint8_t>(y, x, 2) &&
                  dec_rgb.At<uint8_t>(y, x, 1) == dec_bgr.At<uint8_t>(y, x, 1) &&
                  dec_rgb.At<uint8_t>(y, x, 2) == dec_bgr.At<uint8_t>(y, x, 0),
              "ColorRgb must match exact channel-swapped Color decode");
    }
  }

  Image u8_gray = Image::Create(37, 23, 1, PixelType::U8, false);
  Image u16_gray = Image::Create(29, 19, 1, PixelType::U16, false);
  for (int y = 0; y < u8_gray.height; ++y)
    for (int x = 0; x < u8_gray.width; ++x)
      u8_gray.At<uint8_t>(y, x) = uint8_t((y * 19 + x * 31) & 0xFF);
  for (int y = 0; y < u16_gray.height; ++y)
    for (int x = 0; x < u16_gray.width; ++x)
      u16_gray.At<uint16_t>(y, x) = uint16_t((y * 1307 + x * 733) & 0xFFFF);

  for (int level : {1, 6}) {
    const fs::path p_gray = tmp.path / ("g_" + std::to_string(level) + ".png");
    const fs::path p_bgr = tmp.path / ("c_" + std::to_string(level) + ".png");
    const fs::path p_u16 = tmp.path / ("d_" + std::to_string(level) + ".png");
    WriteImage(p_gray, u8_gray, level);
    WriteImage(p_bgr, bgr, level);
    WriteImage(p_u16, u16_gray, level);
    Require(ReadImage(p_gray, ImageReadMode::Gray).bytes == u8_gray.bytes,
            "U8 gray PNG lossless roundtrip mismatch");
    Require(ReadImage(p_bgr, ImageReadMode::Color).bytes == bgr.bytes,
            "U8 BGR PNG lossless roundtrip mismatch");
    Require(ReadImage(p_u16, ImageReadMode::Unchanged).bytes == u16_gray.bytes,
            "U16 gray PNG lossless roundtrip mismatch");
  }
}


void TestCropJpegMcuHeaderMatchesLibjpeg() {
  TempDirGuard tmp("jpeg_mcu");
  Image color = Image::Create(64, 48, 3, PixelType::U8, false);
  Image gray = Image::Create(64, 48, 1, PixelType::U8, false);
  for (int y = 0; y < 48; ++y) {
    for (int x = 0; x < 64; ++x) {
      color.At<uint8_t>(y, x, 0) = uint8_t(x * 3);
      color.At<uint8_t>(y, x, 1) = uint8_t(y * 4);
      color.At<uint8_t>(y, x, 2) = 120;
      gray.At<uint8_t>(y, x) = uint8_t(x + y);
    }
  }
  const fs::path c_path = tmp.path / "color.jpg";
  const fs::path g_path = tmp.path / "gray.jpg";
  WriteImage(c_path, color);
  WriteImage(g_path, gray);
  Require(JpegMcuSize(c_path) == 16, "Expected 4:2:0 color JPEG MCU size == 16");
  Require(JpegMcuSize(g_path) == 8, "Expected 1ch grayscale JPEG MCU size == 8");
}


void TestCropVignettingMapMatchesLut() {
  TempDirGuard tmp("vig_map");
  Image src = Image::Create(64, 64, 3, PixelType::U8, false);
  for (int y = 0; y < 64; ++y) {
    for (int x = 0; x < 64; ++x) {
      src.At<uint8_t>(y, x, 0) = uint8_t(60 + (x * 120) / 64);
      src.At<uint8_t>(y, x, 1) = uint8_t(70 + (y * 120) / 64);
      src.At<uint8_t>(y, x, 2) = uint8_t(150 - (x * 60) / 64);
    }
  }
  const fs::path src_path = tmp.path / "src.jpg";
  WriteImage(src_path, src);

  PhotometricCorrection corr;
  corr.source_camera.width = 64;
  corr.source_camera.height = 64;
  corr.source_camera.params = {40.0, 40.0, 32.0, 32.0, 0.02, -0.005, 0.0, 0.0};
  corr.vig_coeffs_rgb = {{{-0.25, 0.08, -0.02}, {-0.22, 0.07, -0.01}, {-0.28, 0.09, -0.02}}};
  corr.wb_gains = {1.08, 1.0, 0.94};
  corr.pixel_ev_shift = 0.25;

  const CropWindow win{8, 12, 48, 36};
  const VignettingLut lut = BuildVignettingLut(corr.source_camera, corr.vig_coeffs_rgb);
  const VignettingMap map =
      BuildVignettingMap(corr.source_camera, corr.vig_coeffs_rgb, win, &lut);
  Require(map.width == win.width && map.height == win.height &&
              map.inv_vig_rgb.size() == static_cast<size_t>(win.width * win.height * 3),
          "VignettingMap shape mismatch");

  const fs::path out_lut = tmp.path / "out_lut.jpg";
  const fs::path out_map = tmp.path / "out_map.jpg";
  ExportNormalizedJpeg(src_path, out_lut, win, corr, 95, &lut, nullptr);
  ExportNormalizedJpeg(src_path, out_map, win, corr, 95, &lut, &map);

  auto read_all = [](const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    Require(bool(in), "Cannot read normalized output JPEG");
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
  };
  Require(read_all(out_lut) == read_all(out_map),
          "VignettingMap normalized JPEG must be bit-identical to VignettingLut output");
}


void TestLasPlyParallelAndInMemoryRecolorParity() {
  TempDirGuard tmp("las_ply_recolor_parity");
  const Eigen::Vector3d origin(10.0, -5.0, 0.0);
  const Eigen::Vector3d scale(0.001, 0.001, 0.001);
  auto to_raw = [&](const Eigen::Vector3d& world) -> std::array<int32_t, 3> {
    return {static_cast<int32_t>(std::llround((world.x() - origin.x()) / scale.x())),
            static_cast<int32_t>(std::llround((world.y() - origin.y()) / scale.y())),
            static_cast<int32_t>(std::llround((world.z() - origin.z()) / scale.z()))};
  };

  std::vector<LasPoint> records;
  records.reserve(2000);
  for (int i = 0; i < 1800; ++i) {
    LasPoint p{};
    const double wx = -1.2 + 0.08 * (i % 30);
    const double wy = -0.9 + 0.09 * ((i / 30) % 20);
    const double wz = 4.5 + 0.5 * (i % 11);
    p.raw = to_raw(Eigen::Vector3d(wx, wy, wz));
    p.classification = 2;
    p.rgb = {static_cast<uint16_t>((1000 + i * 37) & 0xFFFF),
             static_cast<uint16_t>((40000 - i * 19) & 0xFFFF),
             static_cast<uint16_t>((5000 + i * 29) & 0xFFFF)};
    records.push_back(p);
  }
  for (int i = 0; i < 200; ++i) {
    LasPoint noise{};
    noise.raw = to_raw(Eigen::Vector3d(0.05 * i, 0.0, 6.0));
    noise.classification = (i % 2 == 0) ? 7 : 128;
    noise.rgb = {65535, 0, 0};
    records.push_back(noise);
  }

  const fs::path las_path = tmp.path / "scene.las";
  WriteSyntheticLas12Format2(las_path, origin, scale, records);
  const LasHeader header = ReadLasHeader(las_path);

  Reconstruction model;
  model.cameras[0] = MakeFisheyeCamera(0);
  model.cameras[1] = MakeFisheyeCamera(1);
  model.images.resize(4);
  const std::array<double, 4> x_offsets{-0.15, -0.05, 0.05, 0.15};
  for (uint32_t i = 0; i < 4; ++i) {
    model.images[i].camera = 0;
    model.images[i].registered = true;
    model.images[i].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d(x_offsets[i], 0.0, 0.0));
  }

  const fs::path ply_seq = tmp.path / "seq.ply";
  const fs::path ply_par = tmp.path / "par.ply";
  const fs::path ply_par_mem = tmp.path / "par_mem.ply";
  const fs::path ply_buf_out = tmp.path / "buf.ply";
  const Json rep_seq =
      ExportLasPly(las_path, header, ply_seq, 0.25, &model, {}, {}, nullptr, 1, nullptr);
  const Json rep_par =
      ExportLasPly(las_path, header, ply_par, 0.25, &model, {}, {}, nullptr, 4, nullptr);
  std::vector<uint8_t> mem_buf;
  const Json rep_mem =
      ExportLasPly(las_path, header, ply_par_mem, 0.25, &model, {}, {}, nullptr, 4, &mem_buf);
  const uint64_t n_seq = rep_seq.at("points").get<uint64_t>();
  const uint64_t n_par = rep_par.at("points").get<uint64_t>();
  const uint64_t n_mem = rep_mem.at("points").get<uint64_t>();
  Require(n_seq > 0 && n_seq == n_par && n_seq == n_mem,
          "Sequential vs parallel ExportLasPly vertex count mismatch");
  Require(!fs::exists(ply_par_mem),
          "ExportLasPly with out_vertices_buf must skip redundant intermediate disk write");
  Require(mem_buf.size() == static_cast<size_t>(n_mem) * 27u,
          "ExportLasPly in-memory vertex buffer size mismatch");

  auto read_ply_payload = [](const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    Require(bool(in), "Cannot read PLY output");
    std::string line;
    while (std::getline(in, line)) {
      if (!line.empty() && line.back() == '\r')
        line.pop_back();
      if (line == "end_header")
        break;
    }
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
  };
  const std::vector<uint8_t> seq_bytes = read_ply_payload(ply_seq);
  const std::vector<uint8_t> par_bytes = read_ply_payload(ply_par);
  Require(seq_bytes == par_bytes && seq_bytes == mem_buf,
          "Parallel ExportLasPly / mem_buf payload must be bit-identical to sequential output");

  std::array<PhotometricCamGrid, 2> grids{};
  for (int c = 0; c < 2; ++c) {
    grids[c].width = 32;
    grids[c].height = 32;
    grids[c].scale_x = double(grids[c].width) / double(model.cameras[c].width);
    grids[c].scale_y = double(grids[c].height) / double(model.cameras[c].height);
  }
  std::vector<DiffuseViewRecord> views;
  for (uint32_t i = 0; i < 4; ++i) {
    DiffuseViewRecord rec;
    rec.image_id = i;
    rec.camera_id = 0;
    rec.depth_mm = Image::Create(32, 32, 1, PixelType::U16, false);
    rec.diffuse_weight = Image::Create(32, 32, 1, PixelType::U8, false);
    rec.srgb_cal = Image::Create(32, 32, 3, PixelType::U8, false);
    for (int y = 0; y < 32; ++y) {
      for (int x = 0; x < 32; ++x) {
        rec.depth_mm.At<uint16_t>(y, x) = 5000u;
        rec.diffuse_weight.At<uint8_t>(y, x) = 255;
        uint8_t* rgb = &rec.srgb_cal.At<uint8_t>(y, x, 0);
        rgb[0] = 35;
        rgb[1] = 175;
        rgb[2] = 65;
      }
    }
    views.push_back(std::move(rec));
  }
  const fs::path views_path = tmp.path / "diffuse_views.bin";
  WriteDiffuseViewsArchive(views_path, grids, views);

  const Json rec_file = RecolorPlyDiffuse(ply_seq, model, nullptr, views_path, 2);
  const Json rec_mem =
      RecolorPlyDiffuseBuffer(mem_buf, n_par, ply_buf_out, model, nullptr, views_path, 2);
  Require(rec_file.at("recolored_points").get<uint64_t>() > 0 &&
              rec_file.at("recolored_points").get<uint64_t>() ==
                  rec_mem.at("recolored_points").get<uint64_t>(),
          "In-memory RecolorPlyDiffuseBuffer count mismatch against file path");
  Require(read_ply_payload(ply_seq) == read_ply_payload(ply_buf_out),
          "RecolorPlyDiffuseBuffer output PLY must match RecolorPlyDiffuse byte-for-byte");
}


void TestCacheReadFeatureRetrievalParityAndErrors() {
  TempDirGuard tmp_guard("read_feature_retrieval");
  const fs::path& tmp_dir = tmp_guard.path;
  std::error_code ec;

  auto make_features = [](uint32_t img_id, size_t n) {
    FeatureSet fs_out;
    fs_out.image = img_id;
    fs_out.dimension = 256;
    fs_out.pixels.resize(n);
    fs_out.normalized.resize(n);
    fs_out.scores.resize(n);
    fs_out.descriptors.resize(n * 256);
    fs_out.colors.resize(n);
    for (size_t i = 0; i < n; ++i) {
      fs_out.pixels[i] = {float(i) * 1.25f + 10.f, float(i) * 0.75f + 20.f};
      fs_out.normalized[i] = {float(i) / float(n) - 0.5f, 0.5f - float(i) / float(n)};
      fs_out.scores[i] = 0.01f * float(i + 1);
      fs_out.colors[i] = {uint8_t(i & 255), uint8_t((i * 3) & 255), uint8_t((i * 7) & 255)};
      for (size_t d = 0; d < 256; ++d)
        fs_out.descriptors[i * 256 + d] = std::sin(float(i * 13 + d * 7 + img_id));
    }
    for (size_t d = 0; d < 256; ++d)
      fs_out.retrieval[d] = std::cos(float(d * 11 + img_id * 5)) * 0.0625f;
    return fs_out;
  };

  // Edge case: minimum N=32 and normal N=257
  for (const auto [img_id, n] : std::vector<std::pair<uint32_t, size_t>>{{0u, 32u}, {7u, 257u}}) {
    const fs::path p = tmp_dir / ("feat_" + std::to_string(img_id) + ".bin");
    const FeatureSet expected = make_features(img_id, n);
    WriteFeatures(p, expected);
    const FeatureSet full = ReadFeatures(p);
    const std::array<float, 256> fast = ReadFeatureRetrieval(p);
    Require(full.retrieval == expected.retrieval, "ReadFeatures retrieval mismatch");
    Require(std::memcmp(fast.data(), full.retrieval.data(), sizeof(fast)) == 0,
            "ReadFeatureRetrieval bit-parity mismatch for N=" + std::to_string(n));
  }

  // Error path 1: truncated file
  {
    const fs::path p = tmp_dir / "truncated.bin";
    WriteFeatures(p, make_features(1, 32));
    const auto sz = fs::file_size(p);
    fs::resize_file(p, sz - 4);
    bool threw = false;
    try {
      (void)ReadFeatureRetrieval(p);
    } catch (const std::exception&) {
      threw = true;
    }
    Require(threw, "ReadFeatureRetrieval should throw on truncated feature file");
  }

  // Error path 2: trailing extra byte
  {
    const fs::path p = tmp_dir / "trailing.bin";
    WriteFeatures(p, make_features(2, 32));
    {
      std::ofstream out(p, std::ios::binary | std::ios::app);
      const char extra = 0x42;
      out.write(&extra, 1);
    }
    bool threw = false;
    try {
      (void)ReadFeatureRetrieval(p);
    } catch (const std::exception&) {
      threw = true;
    }
    Require(threw, "ReadFeatureRetrieval should throw on trailing extra bytes");
  }

  // Error path 3: bad magic header
  {
    const fs::path p = tmp_dir / "bad_magic.bin";
    WriteFeatures(p, make_features(3, 32));
    {
      std::fstream io(p, std::ios::binary | std::ios::in | std::ios::out);
      io.seekp(8);
      const char bad = 'X';
      io.write(&bad, 1);
    }
    bool threw = false;
    try {
      (void)ReadFeatureRetrieval(p);
    } catch (const std::exception&) {
      threw = true;
    }
    Require(threw, "ReadFeatureRetrieval should throw on bad magic header");
  }

  // Error path 4: missing file
  {
    bool threw = false;
    try {
      (void)ReadFeatureRetrieval(tmp_dir / "does_not_exist.bin");
    } catch (const std::exception&) {
      threw = true;
    }
    Require(threw, "ReadFeatureRetrieval should throw on missing file");
  }

  fs::remove_all(tmp_dir, ec);
}


void TestCoreImageOpsBoxFilterReferenceParityAndEdgeCases() {
  auto map_idx = [](int i, int n, BorderMode mode) -> int {
    if (i >= 0 && i < n)
      return i;
    if (mode == BorderMode::Constant)
      return -1;
    if (mode == BorderMode::Replicate)
      return std::clamp(i, 0, n - 1);
    if (n <= 1)
      return 0;
    const int p = 2 * (n - 1);
    i %= p;
    if (i < 0)
      i += p;
    return i < n ? i : p - i;
  };
  auto ref_box = [&](ImageView src, int kw, int kh, bool normalize, BorderMode mode) {
    std::vector<double> out(size_t(src.width) * size_t(src.height), 0.0);
    const int rx = kw / 2, ry = kh / 2;
    const double inv = normalize ? 1.0 / (double(kw) * double(kh)) : 1.0;
    auto read_px = [&](int y, int x) -> double {
      if (y < 0 || x < 0)
        return 0.0;
      if (src.type == PixelType::U8)
        return double(src.Row<uint8_t>(y)[x]);
      if (src.type == PixelType::F32)
        return double(src.Row<float>(y)[x]);
      return src.Row<double>(y)[x];
    };
    for (int y = 0; y < src.height; ++y) {
      for (int x = 0; x < src.width; ++x) {
        double sum = 0.0;
        for (int dy = -ry; dy <= ry; ++dy) {
          const int sy = map_idx(y + dy, src.height, mode);
          for (int dx = -rx; dx <= rx; ++dx) {
            const int sx = map_idx(x + dx, src.width, mode);
            sum += read_px(sy, sx);
          }
        }
        out[size_t(y) * size_t(src.width) + size_t(x)] = sum * inv;
      }
    }
    return out;
  };

  std::mt19937 rng(20261214);
  std::uniform_real_distribution<double> u01(-5.0, 17.0);
  const std::vector<std::tuple<int, int, int, int>> shapes = {
      {1, 1, 1, 1},
      {1, 1, 5, 5},      // kw > w and kh > h
      {3, 5, 9, 11},     // kw > w and kh > h
      {17, 19, 3, 5},    // small odd
      {17, 19, 17, 19},  // kw == w, kh == h
      {73, 41, 15, 21},  // wide interior + borders
      {64, 37, 33, 1},   // 1D horizontal
      {37, 64, 1, 33},   // 1D vertical
  };
  const std::vector<BorderMode> modes = {
      BorderMode::Reflect101, BorderMode::Constant, BorderMode::Replicate};

  for (const auto& [w, h, kw, kh] : shapes) {
    Image img_u8 = Image::Create(w, h, 1, PixelType::U8);
    Image img_f32 = Image::Create(w, h, 1, PixelType::F32);
    Image img_f64 = Image::Create(w, h, 1, PixelType::F64);
    for (int y = 0; y < h; ++y) {
      uint8_t* ru = img_u8.Row<uint8_t>(y);
      float* rf = img_f32.Row<float>(y);
      double* rd = img_f64.Row<double>(y);
      for (int x = 0; x < w; ++x) {
        ru[x] = uint8_t((x * 37 + y * 91 + 13) & 255);
        const double v = u01(rng);
        rf[x] = float(v);
        rd[x] = v;
      }
    }
    for (const BorderMode mode : modes) {
      for (const bool norm : {true, false}) {
        const auto check_f32 = [&](ImageView src, const char* tag) {
          const Image got = BoxFilterF32(src, kw, kh, norm, mode);
          const auto exp = ref_box(src, kw, kh, norm, mode);
          for (int y = 0; y < h; ++y) {
            const float* row = got.Row<float>(y);
            for (int x = 0; x < w; ++x) {
              const double e = exp[size_t(y) * size_t(w) + size_t(x)];
              const double tol = 1e-4 * std::max(1.0, std::abs(e));
              RequireNearScalar(double(row[x]), e, tol,
                                std::string("BoxFilterF32 parity mismatch ") + tag);
            }
          }
        };
        check_f32(img_u8.View(), "U8");
        check_f32(img_f32.View(), "F32");
        check_f32(img_f64.View(), "F64");

        const Image got64 = BoxFilterF64(img_f64.View(), kw, kh, norm, mode);
        const auto exp64 = ref_box(img_f64.View(), kw, kh, norm, mode);
        for (int y = 0; y < h; ++y) {
          const double* row = got64.Row<double>(y);
          for (int x = 0; x < w; ++x) {
            const double e = exp64[size_t(y) * size_t(w) + size_t(x)];
            const double tol = 1e-11 * std::max(1.0, std::abs(e));
            RequireNearScalar(row[x], e, tol, "BoxFilterF64 parity mismatch");
          }
        }
      }
    }
  }
}


void TestLasExportLasPlyHashReduceParity() {
  TempDirGuard tmp_guard("las_hash_reduce");
  const fs::path& tmp = tmp_guard.path;
  std::error_code ec;
  const Eigen::Vector3d origin(0.0, 0.0, 0.0);
  const Eigen::Vector3d scale(0.001, 0.001, 0.001);
  auto to_raw = [&](const Eigen::Vector3d& w) -> std::array<int32_t, 3> {
    return {int32_t(std::llround((w.x() - origin.x()) / scale.x())),
            int32_t(std::llround((w.y() - origin.y()) / scale.y())),
            int32_t(std::llround((w.z() - origin.z()) / scale.z()))};
  };
  // > 4096 points so multi-slice LocalAggTable path runs, with many duplicate voxel keys across
  // slices and distance tiers, plus double-buffered reach_cache vs direct ScanLas parity.
  std::vector<LasPoint> records;
  records.reserve(20000);
  for (int i = 0; i < 20000; ++i) {
    LasPoint p{};
    const int cluster = i % 750;
    const double wx = -3.0 + 0.15 * (cluster % 40) + 0.002 * (i % 7);
    const double wy = -2.0 + 0.15 * ((cluster / 40) % 20) + 0.002 * (i % 5);
    const double wz = 3.0 + 0.6 * (cluster % 15);
    p.raw = to_raw(Eigen::Vector3d(wx, wy, wz));
    p.classification = 2;
    p.rgb = {static_cast<uint16_t>((500 + i * 17) & 0xFFFF),
             static_cast<uint16_t>((20000 + i * 31) & 0xFFFF),
             static_cast<uint16_t>((40000 - i * 23) & 0xFFFF)};
    records.push_back(p);
  }
  const fs::path las_path = tmp / "multi.las";
  WriteSyntheticLas12Format2(las_path, origin, scale, records);
  const LasHeader header = ReadLasHeader(las_path);

  Reconstruction model;
  model.cameras[0] = MakeFisheyeCamera(0);
  model.cameras[1] = MakeFisheyeCamera(1);
  model.images.resize(2);
  model.images[0].camera = 0;
  model.images[0].registered = true;
  model.images[0].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d(-0.1, 0.0, 0.0));
  model.images[1].camera = 1;
  model.images[1].registered = true;
  model.images[1].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d(0.1, 0.0, 0.0));

  const fs::path ply_seq = tmp / "seq.ply";
  const fs::path ply_par = tmp / "par.ply";
  const fs::path ply_reach = tmp / "reach.ply";
  const Json rep_seq = ExportLasPly(las_path, header, ply_seq, 0.25, &model, {}, {}, nullptr, 1);
  const Json rep_par = ExportLasPly(las_path, header, ply_par, 0.25, &model, {}, {}, nullptr, 4);

  LasReachData reach;
  reach.coordinates_file = tmp / "coords.cache";
  reach.rgb_file = tmp / "rgb.cache";
  reach.source_metadata = FileMetadata(las_path);
  reach.total_records = header.count;
  reach.kept_count = records.size();
  reach.has_rgb = true;
  {
    std::ofstream c_out(reach.coordinates_file, std::ios::binary);
    std::ofstream r_out(reach.rgb_file, std::ios::binary);
    for (const auto& p : records) {
      c_out.write(reinterpret_cast<const char*>(p.raw.data()), sizeof(p.raw));
      r_out.write(reinterpret_cast<const char*>(p.rgb.data()), sizeof(p.rgb));
    }
  }
  const Json rep_reach =
      ExportLasPly(las_path, header, ply_reach, 0.25, &model, {}, {}, &reach, 4);
  Require(rep_seq.at("points") == rep_par.at("points") &&
              rep_seq.at("points") == rep_reach.at("points") &&
              rep_seq.at("voxel_points_before_cap") == rep_par.at("voxel_points_before_cap") &&
              rep_seq.at("voxel_points_before_cap") == rep_reach.at("voxel_points_before_cap"),
          "Hash-reduced ExportLasPly counts differ from sequential / reach_cache baseline");

  auto read_file_bytes = [](const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    Require(bool(in), "Cannot read PLY file: " + p.string());
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
  };
  const auto b_seq = read_file_bytes(ply_seq);
  const auto b_par = read_file_bytes(ply_par);
  const auto b_reach = read_file_bytes(ply_reach);
  Require(b_seq == b_par && b_seq == b_reach,
          "Hash-reduced multi-worker / reach_cache PLY output is not byte-identical");

  // Verify ExportLasPly honors custom cap_resolver below 100k without silent clamping.
  const fs::path ply_low_cap = tmp / "low_cap.ply";
  const Json rep_low_cap = ExportLasPly(
      las_path, header, ply_low_cap, 0.25, &model,
      [](uint64_t) -> uint64_t { return 250ULL; }, {}, nullptr, 2);
  Require(rep_low_cap.at("points").get<uint64_t>() == 250ULL,
          "ExportLasPly must honor custom cap_resolver below 100000");

  // Verify ExportLasPly honors custom cap_resolver above MaxPlyPoints without clamping cap_limit.
  const fs::path ply_hi_cap = tmp / "hi_cap.ply";
  const Json rep_hi_cap = ExportLasPly(
      las_path, header, ply_hi_cap, 0.25, &model,
      [](uint64_t) -> uint64_t { return 5000000ULL; }, {}, nullptr, 2);
  Require(rep_hi_cap.at("max_points").get<uint64_t>() == 5000000ULL,
          "ExportLasPly must honor custom cap_resolver above MaxPlyPoints");

  fs::remove_all(tmp, ec);
}


void TestExportLasPlyCullsIsolatedStrayPoints() {
  TempDirGuard tmp("las_ply_stray_cull");
  const Eigen::Vector3d origin(10.0, -5.0, 0.0);
  const Eigen::Vector3d scale(0.001, 0.001, 0.001);
  auto to_raw = [&](const Eigen::Vector3d& world) -> std::array<int32_t, 3> {
    return {static_cast<int32_t>(std::llround((world.x() - origin.x()) / scale.x())),
            static_cast<int32_t>(std::llround((world.y() - origin.y()) / scale.y())),
            static_cast<int32_t>(std::llround((world.z() - origin.z()) / scale.z()))};
  };

  std::vector<LasPoint> records;
  // Dense wall at z = 5.0 m: 12x12 points spaced 8 cm apart.
  for (int iy = 0; iy < 12; ++iy) {
    for (int ix = 0; ix < 12; ++ix) {
      LasPoint p{};
      p.raw = to_raw({-0.44 + 0.08 * ix, -0.44 + 0.08 * iy, 5.0});
      p.classification = 2;
      p.rgb = {20000, 30000, 40000};
      records.push_back(p);
    }
  }
  // 1 isolated floating stray point at z = 2.0 m.
  {
    LasPoint p{};
    p.raw = to_raw({0.0, 0.0, 2.0});
    p.classification = 2;
    p.rgb = {60000, 1000, 1000};
    records.push_back(p);
  }
  // 2 floating dust points 2 cm apart at z = 2.5 m.
  for (double dx : {0.0, 0.02}) {
    LasPoint p{};
    p.raw = to_raw({0.5 + dx, 0.5, 2.5});
    p.classification = 2;
    p.rgb = {1000, 60000, 1000};
    records.push_back(p);
  }

  const fs::path las_path = tmp.path / "scene.las";
  WriteSyntheticLas12Format2(las_path, origin, scale, records);
  const LasHeader header = ReadLasHeader(las_path);

  Reconstruction model;
  model.cameras[0] = MakeFisheyeCamera(0);
  model.cameras[1] = MakeFisheyeCamera(1);
  model.images.resize(2);
  for (uint32_t i = 0; i < 2; ++i) {
    model.images[i].camera = 0;
    model.images[i].registered = true;
    model.images[i].pose.Set(Eigen::Quaterniond::Identity(),
                             Eigen::Vector3d(i == 0 ? -0.1 : 0.1, 0.0, 0.0));
  }

  std::vector<uint8_t> mem_buf;
  const fs::path ply_mem = tmp.path / "mem.ply";
  const Json rep_mem =
      ExportLasPly(las_path, header, ply_mem, 0.25, &model, {}, {}, nullptr, 2, &mem_buf);
  Require(rep_mem.contains("stray_points_culled"),
          "ExportLasPly report must include stray_points_culled");
  const uint64_t culled = rep_mem.at("stray_points_culled").get<uint64_t>();
  Require(culled >= 2, "Expected at least 2 culled stray vertices, got " + std::to_string(culled));
  const uint64_t n_pts = rep_mem.at("points").get<uint64_t>();
  Require(n_pts >= 60 && mem_buf.size() == size_t(n_pts) * 27u,
          "Wall vertices must be preserved after stray culling, got " + std::to_string(n_pts));
  for (uint64_t k = 0; k < n_pts; ++k) {
    float xyz[3];
    std::memcpy(xyz, mem_buf.data() + size_t(k) * 27u, sizeof(xyz));
    Require(xyz[2] > 4.5f,
            "All stray floating points (z=2.0/2.5) must be culled, found z=" +
                std::to_string(xyz[2]));
  }
  Require(rep_mem.at("bounds_min").at(2).get<double>() > 4.9,
          "bounds_min must be recomputed after stray culling");

  const fs::path ply_disk = tmp.path / "disk.ply";
  const Json rep_disk =
      ExportLasPly(las_path, header, ply_disk, 0.25, &model, {}, {}, nullptr, 2, nullptr);
  Require(rep_disk.at("points") == rep_mem.at("points") &&
              rep_disk.at("stray_points_culled") == rep_mem.at("stray_points_culled"),
          "Disk ExportLasPly must match in-memory stray culling results");
  VerifyInitializationPly(ply_disk, rep_disk.at("points").get<uint64_t>());
}


void TestLasDriftWarpHalfSpaceSeparationAndGates() {
  using Anchor = LasDriftWarp::FrameAnchor;

  // 1. Clean scene with <= 12 mm smooth drift must not trigger.
  {
    std::vector<Anchor> clean_frames;
    for (int i = 0; i < 24; ++i) {
      Anchor a;
      a.week_sec = a.full_gps = a.sort_time = double(i);
      a.nav_center = Eigen::Vector3d(double(i) * 0.5, 2.0, 1.5);
      a.drift = Eigen::Vector3d(0.005, 0.010, 0.002);
      clean_frames.push_back(a);
    }
    const auto warp = LasDriftWarp::BuildFromAnchors(clean_frames, nullptr, nullptr, nullptr);
    Require(!warp.Active() && warp.Stats().reason == "below_drift_threshold",
            "Clean scene drift < 35 mm must remain inactive, got " + warp.Stats().reason);
  }

  // 2. Two rooms separated by a 20 cm opaque partition wall (y = +0.10 vs y = -0.10):
  // Room A (y > 0) LAS bent by -0.12 m in Y (so drift = +0.12 m to reach true SfM);
  // Room B (y < 0) LAS bent by +0.02 m in Y (so drift = -0.02 m to reach true SfM).
  std::vector<Anchor> frames;
  for (int i = 0; i < 15; ++i) {
    Anchor a;
    a.week_sec = a.full_gps = a.sort_time = 100.0 + double(i);
    a.nav_center = Eigen::Vector3d(-4.0 + 0.6 * double(i), 2.0, 1.5);
    a.drift = Eigen::Vector3d(0.0, 0.12, 0.0);
    frames.push_back(a);
  }
  for (int i = 0; i < 15; ++i) {
    Anchor a;
    a.week_sec = a.full_gps = a.sort_time = 200.0 + double(i);
    a.nav_center = Eigen::Vector3d(-4.0 + 0.6 * double(i), -2.0, 1.5);
    a.drift = Eigen::Vector3d(0.0, -0.02, 0.0);
    frames.push_back(a);
  }

  std::vector<Eigen::Vector3d> las_bent, las_already_aligned, sfm_pts;
  std::vector<double> las_times;
  // Dense 4 cm wall grids on both faces of the 20 cm partition (x in [-3, 3], z in [0.5, 2.5]),
  // each point stamped at the time the scanner passed in front of that x position.
  for (int ix = -75; ix <= 75; ++ix) {
    const double x = double(ix) * 0.04;
    const double local_dt = std::clamp((x + 4.0) / 0.6, 0.0, 14.0);
    for (int iz = 12; iz <= 62; ++iz) {
      const double z = double(iz) * 0.04;
      // Room A face (scanned as robot walks past y = +2.0)
      las_bent.emplace_back(x, 0.10, z);
      las_already_aligned.emplace_back(x, 0.22, z);
      las_times.push_back(100.0 + local_dt);
      // Room B face (scanned as robot walks past y = -2.0)
      las_bent.emplace_back(x, -0.10, z);
      las_already_aligned.emplace_back(x, -0.12, z);
      las_times.push_back(200.0 + local_dt);
    }
  }
  // True SfM sparse points on both unbent faces.
  for (int ix = -15; ix <= 15; ++ix) {
    for (int iz = 2; iz <= 5; ++iz) {
      const double x = double(ix) * 0.15;
      const double z = 0.6 + double(iz) * 0.35;
      sfm_pts.emplace_back(x, 0.22, z);
      sfm_pts.emplace_back(x, -0.12, z);
    }
  }

  const auto warp = LasDriftWarp::BuildFromAnchors(frames, &las_bent, &las_times, &sfm_pts);
  Require(warp.Active() && warp.Stats().reason == "active",
          "Bent two-room LAS must activate LasDriftWarp, got reason=" + warp.Stats().reason);
  Require(warp.Stats().p2p_p90_before_m > 0.10 && warp.Stats().p2p_p90_after_m < 0.01,
          "Warp must collapse p2p P90 from >100 mm to <10 mm, got " +
              std::to_string(warp.Stats().p2p_p90_before_m * 1e3) + " -> " +
              std::to_string(warp.Stats().p2p_p90_after_m * 1e3) + " mm");
  Require(warp.Stats().planar_valid_after * 10 >= warp.Stats().planar_valid_before * 9,
          "Half-space warp must preserve >= 90% planar validity");

  // Opposite faces of the 20 cm wall must receive completely independent room shifts (no bleed).
  const Eigen::Vector3d d_room_a = warp.Displacement(Eigen::Vector3d(0.0, 0.10, 1.5), 107.0);
  const Eigen::Vector3d d_room_b = warp.Displacement(Eigen::Vector3d(0.0, -0.10, 1.5), 207.0);
  Require(std::abs(d_room_a.y() - 0.12) < 0.005,
          "Room A face must shift +120 mm without Room B bleed, got " +
              std::to_string(d_room_a.y() * 1e3) + " mm");
  Require(std::abs(d_room_b.y() - (-0.02)) < 0.005,
          "Room B face must shift -20 mm without Room A bleed, got " +
              std::to_string(d_room_b.y() * 1e3) + " mm");

  // Verify WarpChunkToRaw round-trip precision on a converted (rotated + translated) LAS header.
  LasHeader hdr;
  hdr.format = 3;
  hdr.scale = Eigen::Vector3d(0.001, 0.001, 0.001);
  hdr.origin = Eigen::Vector3d(100.0, -50.0, 10.0);
  hdr.converted = true;
  hdr.frame.scale = 1.0;
  hdr.frame.rotation = Eigen::Quaterniond(Eigen::AngleAxisd(0.35, Eigen::Vector3d::UnitZ()));
  hdr.frame.translation = Eigen::Vector3d(-12.5, 4.2, -1.8);
  std::vector<LasPoint> chunk(2);
  const std::array<Eigen::Vector3d, 2> test_world = {Eigen::Vector3d(0.0, 0.10, 1.5),
                                                     Eigen::Vector3d(0.0, -0.10, 1.5)};
  const std::array<double, 2> test_t = {107.0, 207.0};
  for (size_t i = 0; i < 2; ++i) {
    const Eigen::Vector3d file_p =
        hdr.frame.rotation.conjugate() * (test_world[i] - hdr.frame.translation);
    for (int k = 0; k < 3; ++k)
      chunk[i].raw[k] = int32_t(std::llround((file_p[k] - hdr.origin[k]) / hdr.scale[k]));
    chunk[i].gps_time = test_t[i];
  }
  warp.WarpChunkToRaw(hdr, chunk, 2);
  const Eigen::Vector3d w0 = LasCoordinates(hdr, chunk[0]);
  const Eigen::Vector3d w1 = LasCoordinates(hdr, chunk[1]);
  Require((w0 - Eigen::Vector3d(0.0, 0.22, 1.5)).norm() < 0.005,
          "WarpChunkToRaw converted Room A round-trip error too large");
  Require((w1 - Eigen::Vector3d(0.0, -0.12, 1.5)).norm() < 0.005,
          "WarpChunkToRaw converted Room B round-trip error too large");

  // 3. Bad POS guard: if LAS is already aligned with SfM despite large nav drift, gate must reject.
  const auto rejected =
      LasDriftWarp::BuildFromAnchors(frames, &las_already_aligned, &las_times, &sfm_pts);
  Require(!rejected.Active(),
          "Acceptance gate must reject warp when nav drifted but LAS already matches SfM");
}

void TestLasDriftWarpLocalSe3AndChordBoresight() {
  using Anchor = LasDriftWarp::FrameAnchor;

  // 1. Bent 3D street with smooth 4.0 deg yaw + 2.5 deg roll SLAM rotation bend along a 30 m walk
  //    and building facades 6.0 m to the left/right of the scanner:
  //    Translation-only leaves >250 mm lever-arm error on the facades; SE(3) collapses p2p_p90
  //    and nn_p90 to millimeter accuracy and preserves >= 90% planar validity.
  {
    auto bend_at = [](double s) -> Eigen::Matrix3d {
      // s in [0, 1]: smooth rotation from 0 up to (roll=2.5 deg, pitch=1.0 deg, yaw=4.0 deg).
      const Eigen::Vector3d w =
          s * Eigen::Vector3d(2.5 * Pi / 180.0, 1.0 * Pi / 180.0, 4.0 * Pi / 180.0);
      return RodriguesMatrix(w);
    };
    std::vector<Anchor> frames;
    constexpr int kN = 36;
    for (int i = 0; i < kN; ++i) {
      const double s = double(i) / double(kN - 1);
      const double x_sfm = 30.0 * s;
      const Eigen::Vector3d c_sfm(x_sfm, 0.0, 1.5);
      const Eigen::Matrix3d dR = bend_at(s);  // LAS/SLAM -> SfM
      // Simulate smooth translational + rotational SLAM drift along the street.
      const Eigen::Vector3d drift(0.05 * s, 0.25 * s * s, 0.08 * s);
      Anchor a;
      a.week_sec = a.full_gps = a.sort_time = 100.0 + double(i) * 0.8;
      a.nav_center = c_sfm - drift;
      a.drift = drift;
      a.delta_rot = dR;
      a.has_rot = true;
      frames.push_back(a);
    }

    std::vector<Eigen::Vector3d> las_bent, las_aligned, sfm_pts;
    std::vector<double> las_times;
    for (int side : {-1, 1}) {
      const double y_sfm = 6.0 * double(side);
      for (int ix = 0; ix <= 300; ++ix) {
        const double x_sfm = 0.10 * double(ix);
        const double s = x_sfm / 30.0;
        const Eigen::Vector3d c_sfm(x_sfm, 0.0, 1.5);
        const Eigen::Vector3d drift(0.05 * s, 0.25 * s * s, 0.08 * s);
        const Eigen::Vector3d c_nav = c_sfm - drift;
        const Eigen::Matrix3d dR = bend_at(s);
        const double t = 100.0 + s * double(kN - 1) * 0.8;
        for (int iz = 0; iz <= 30; ++iz) {
          const double z_sfm = 0.5 + 0.10 * double(iz);
          const Eigen::Vector3d p_sfm(x_sfm, y_sfm, z_sfm);
          const Eigen::Vector3d p_nav = c_nav + dR.transpose() * (p_sfm - c_sfm);
          las_bent.push_back(p_nav);
          las_aligned.push_back(p_sfm);
          las_times.push_back(t);
        }
      }
      for (int ix = 4; ix <= 26; ++ix) {
        for (int iz = 1; iz <= 5; ++iz)
          sfm_pts.emplace_back(double(ix), y_sfm, 0.7 + 0.45 * double(iz));
      }
    }
    // Add road/ground strip (y in [-5.5, 5.5], z = 0) so roll bend around X also creates >200 mm normal error.
    for (int ix = 0; ix <= 300; ++ix) {
      const double x_sfm = 0.10 * double(ix);
      const double s = x_sfm / 30.0;
      const Eigen::Vector3d c_sfm(x_sfm, 0.0, 1.5);
      const Eigen::Vector3d drift(0.05 * s, 0.25 * s * s, 0.08 * s);
      const Eigen::Vector3d c_nav = c_sfm - drift;
      const Eigen::Matrix3d dR = bend_at(s);
      const double t = 100.0 + s * double(kN - 1) * 0.8;
      for (int iy = -22; iy <= 22; ++iy) {
        const double y_sfm = 0.25 * double(iy);
        const Eigen::Vector3d p_sfm(x_sfm, y_sfm, 0.0);
        const Eigen::Vector3d p_nav = c_nav + dR.transpose() * (p_sfm - c_sfm);
        las_bent.push_back(p_nav);
        las_aligned.push_back(p_sfm);
        las_times.push_back(t);
      }
    }
    for (int ix = 4; ix <= 26; ++ix) {
      for (int iy = -4; iy <= 4; ++iy)
        sfm_pts.emplace_back(double(ix), 1.2 * double(iy), 0.0);
    }

    const auto warp = LasDriftWarp::BuildFromAnchors(frames, &las_bent, &las_times, &sfm_pts);
    Require(warp.Active() && warp.Stats().mode == "se3",
            "Bent 3D street must activate SE(3) warp, got active=" +
                std::to_string(warp.Active()) + " mode=" + warp.Stats().mode +
                " reason=" + warp.Stats().reason);
    Require(warp.Stats().p2p_p90_before_m > 0.12 && warp.Stats().p2p_p90_after_m < 0.020,
            "SE(3) warp must collapse bent-street p2p P90 from >120 mm to <20 mm, got " +
                std::to_string(warp.Stats().p2p_p90_before_m * 1e3) + " -> " +
                std::to_string(warp.Stats().p2p_p90_after_m * 1e3) + " mm");
    Require(warp.Stats().se3_candidate_evaluated &&
                warp.Stats().se3_p2p_p90_after_m < warp.Stats().trans_p2p_p90_after_m * 0.25,
            "SE(3) must beat translation-only by >4x on rotated facades");
    Require(warp.MaxDisplacementBoundM(20.0) > warp.Stats().smooth_drift_max_m + 1.0,
            "MaxDisplacementBoundM must include SE(3) rotational lever-arm padding");

    // Bad POS-only drift guard: if LAS already matches SfM, SE(3) must strictly reject.
    const auto rejected =
        LasDriftWarp::BuildFromAnchors(frames, &las_aligned, &las_times, &sfm_pts);
    Require(!rejected.Active() && rejected.Stats().mode == "none",
            "SE(3) warp must reject POS-only drift when LAS already matches SfM");
  }

  // 2. Motion-chord 3-DOF body-frame boresight refinement eliminates asymmetric-bend Markley bias
  //    even with 10% outlier chords, while leaving unbiased chords untouched.
  {
    const Eigen::Vector3d true_bias_rad(0.45 * Pi / 180.0, -0.55 * Pi / 180.0, 0.48 * Pi / 180.0);
    const Eigen::Matrix3d r_bias = RodriguesMatrix(true_bias_rad);
    std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>> biased_chords, clean_chords;
    for (int i = 0; i < 90; ++i) {
      const double a = double(i) * 0.23;
      const double el = 0.25 * std::sin(double(i) * 0.17);
      const Eigen::Vector3d u =
          Eigen::Vector3d(std::cos(a) * std::cos(el), std::sin(a) * std::cos(el), std::sin(el))
              .normalized();
      Eigen::Vector3d v = (r_bias * u).normalized();
      if (i % 10 == 0)
        v = (RodriguesMatrix(Eigen::Vector3d(0.15, -0.10, 0.08)) * v).normalized();  // outlier
      biased_chords.emplace_back(u, v);
      clean_chords.emplace_back(u, u);
    }
    double refine_deg = 0.0, before_deg = 0.0, after_deg = 0.0;
    const Eigen::Matrix3d est = LasDriftWarp::RefineSharedBoresightFromChords(
        biased_chords, &refine_deg, &before_deg, &after_deg);
    const double err_deg =
        Eigen::AngleAxisd(est.transpose() * r_bias).angle() * 180.0 / Pi;
    Require(refine_deg > 0.70 && refine_deg < 1.00 && err_deg < 0.06,
            "Chord boresight refinement failed to recover 0.85 deg bias (refine=" +
                std::to_string(refine_deg) + ", err=" + std::to_string(err_deg) + " deg)");
    Require(after_deg < 0.08 && before_deg > 0.50,
            "Chord median error did not collapse after boresight refinement");

    double clean_refine = -1.0;
    const Eigen::Matrix3d est_clean =
        LasDriftWarp::RefineSharedBoresightFromChords(clean_chords, &clean_refine);
    Require(clean_refine == 0.0 && (est_clean - Eigen::Matrix3d::Identity()).norm() < 1e-12,
            "Unbiased chords must return exact Identity");
  }
}


void TestExportLasPlyCoverageFirstAndOrientationInvariance() {
  TempDirGuard tmp("las_ply_coverage_first");
  const Eigen::Vector3d origin(0.0, 0.0, 0.0);
  const Eigen::Vector3d scale(0.001, 0.001, 0.001);
  auto to_raw = [&](const Eigen::Vector3d& w) -> std::array<int32_t, 3> {
    return {int32_t(std::llround((w.x() - origin.x()) / scale.x())),
            int32_t(std::llround((w.y() - origin.y()) / scale.y())),
            int32_t(std::llround((w.z() - origin.z()) / scale.z()))};
  };

  // Build two disjoint <=5 m corridor slabs of 10x10 parent (0.20 m) voxels = 400 fine (0.10 m)
  // voxels each: a horizontal Z=3.0 m slab (dz_world = 0) and a vertical X=1.6 m slab (dz_world > 0).
  auto build_las = [&](const fs::path& path, bool textured_wall) {
    std::vector<LasPoint> records;
    records.reserve(2400);
    // Horizontal slab: x in [-1.0, 1.0), y in [-1.0, 1.0), z = 3.0 m (10x10 parents, 20x20 fine).
    for (int fy = 0; fy < 20; ++fy) {
      for (int fx = 0; fx < 20; ++fx) {
        const double cx = -1.0 + (fx + 0.5) * 0.10;
        const double cy = -1.0 + (fy + 0.5) * 0.10;
        for (int s = 0; s < 3; ++s) {
          LasPoint p{};
          p.raw = to_raw(Eigen::Vector3d(cx + 0.01 * (s - 1), cy + 0.01 * (s - 1), 3.0));
          p.classification = 2;
          p.rgb = {32000, 32000, 32000};
          records.push_back(p);
        }
      }
    }
    // Vertical slab: x = 1.6 m, y in [-1.0, 1.0), z in [1.6, 3.6) (10x10 parents, 20x20 fine).
    for (int fz = 0; fz < 20; ++fz) {
      for (int fy = 0; fy < 20; ++fy) {
        const double cy = -1.0 + (fy + 0.5) * 0.10;
        const double cz = 1.6 + (fz + 0.5) * 0.10;
        for (int s = 0; s < 3; ++s) {
          LasPoint p{};
          p.raw = to_raw(Eigen::Vector3d(1.6, cy + 0.01 * (s - 1), cz + 0.03 * (s - 1)));
          p.classification = 2;
          if (textured_wall) {
            const uint16_t v = (s == 0) ? 4000 : ((s == 1) ? 32000 : 60000);
            p.rgb = {v, v, v};
          } else {
            p.rgb = {32000, 32000, 32000};
          }
          records.push_back(p);
        }
      }
    }
    WriteSyntheticLas12Format2(path, origin, scale, records);
  };

  Reconstruction model;
  model.cameras[0] = MakeFisheyeCamera(0);
  model.cameras[1] = MakeFisheyeCamera(1);
  model.images.resize(1);
  model.images[0].camera = 0;
  model.images[0].registered = true;
  model.images[0].pose = Pose{};

  auto count_parent_cells = [](const std::vector<uint8_t>& buf, size_t& horiz_parents,
                               size_t& vert_parents, size_t& horiz_pts, size_t& vert_pts) {
    std::set<std::array<int, 3>> hp, vp;
    horiz_pts = vert_pts = 0;
    const size_t n = buf.size() / 27u;
    for (size_t i = 0; i < n; ++i) {
      float xyz[3];
      std::memcpy(xyz, buf.data() + i * 27u, sizeof(xyz));
      const std::array<int, 3> cell{int(std::floor(xyz[0] / 0.20f)),
                                    int(std::floor(xyz[1] / 0.20f)),
                                    int(std::floor(xyz[2] / 0.20f))};
      if (xyz[0] < 1.2f) {
        hp.insert(cell);
        ++horiz_pts;
      } else {
        vp.insert(cell);
        ++vert_pts;
      }
    }
    horiz_parents = hp.size();
    vert_parents = vp.size();
  };

  // 1. Coverage-first refinement (ref=200 < cap=350 < fine=800) with high-contrast vertical wall
  //    vs flat horizontal floor: every 0.20 m parent on BOTH slabs must be 100% covered.
  const fs::path las_textured = tmp.path / "textured.las";
  build_las(las_textured, true);
  const LasHeader hdr_tex = ReadLasHeader(las_textured);
  std::vector<uint8_t> buf_seq, buf_par;
  const Json rep_cov_seq = ExportLasPly(
      las_textured, hdr_tex, tmp.path / "cov_seq.ply", 0.20, &model,
      [](uint64_t) -> uint64_t { return 350ULL; }, {}, nullptr, 1, &buf_seq);
  const Json rep_cov_par = ExportLasPly(
      las_textured, hdr_tex, tmp.path / "cov_par.ply", 0.20, &model,
      [](uint64_t) -> uint64_t { return 350ULL; }, {}, nullptr, 4, &buf_par);
  Require(rep_cov_seq.at("voxel_points_before_cap").get<uint64_t>() == 200ULL &&
              rep_cov_seq.at("fine_voxel_points").get<uint64_t>() == 800ULL,
          "Unexpected base/fine voxel counts in coverage-first fixture");
  Require(rep_cov_seq.at("points").get<uint64_t>() == 350ULL &&
              rep_cov_seq.at("subsampling_mode").get<std::string>() ==
                  "adaptive_near_fine_coverage" &&
              std::abs(rep_cov_seq.at("near_voxel_size_m").get<double>() - 0.10) < 1e-9,
          "Expected adaptive_near_fine_coverage mode at 0.10 m near voxel");
  Require(buf_seq == buf_par, "Coverage-first fine sampling must be bit-identical across workers");
  size_t hp = 0, vp = 0, hpts = 0, vpts = 0;
  count_parent_cells(buf_seq, hp, vp, hpts, vpts);
  Require(hp == 100 && vp == 100,
          "Coverage-first refinement must cover 100% of parent voxels on both floor and wall, got " +
              std::to_string(hp) + "/" + std::to_string(vp));
  Require(hpts > 100 && vpts > hpts,
          "Surplus refinement budget should refine both slabs while favoring textured wall, got " +
              std::to_string(hpts) + " vs " + std::to_string(vpts));

  // 2. Cap equal to base coarse count (cap=200 == ref=200): stays at 0.20 m with 100% coverage.
  std::vector<uint8_t> buf_exact;
  const Json rep_exact = ExportLasPly(
      las_textured, hdr_tex, tmp.path / "exact.ply", 0.20, &model,
      [](uint64_t) -> uint64_t { return 200ULL; }, {}, nullptr, 2, &buf_exact);
  Require(rep_exact.at("points").get<uint64_t>() == 200ULL &&
              rep_exact.at("subsampling_mode").get<std::string>() == "all" &&
              std::abs(rep_exact.at("near_voxel_size_m").get<double>() - 0.20) < 1e-9,
          "Cap == ref_voxel_vertices must keep base coarse voxel coverage without splitting");
  count_parent_cells(buf_exact, hp, vp, hpts, vpts);
  Require(hp == 100 && vp == 100, "Base coarse mode must preserve 100% of floor and wall parents");

  // 3. Cap below base coarse count (cap=120 < ref=200) on uniform-RGB horizontal vs vertical slabs:
  //    survival must be orientation-invariant (no dz_world bias starving horizontal floors).
  const fs::path las_uniform = tmp.path / "uniform.las";
  build_las(las_uniform, false);
  const LasHeader hdr_uni = ReadLasHeader(las_uniform);
  std::vector<uint8_t> buf_uni_seq, buf_uni_par;
  const Json rep_uni_seq = ExportLasPly(
      las_uniform, hdr_uni, tmp.path / "uni_seq.ply", 0.20, &model,
      [](uint64_t) -> uint64_t { return 120ULL; }, {}, nullptr, 1, &buf_uni_seq);
  const Json rep_uni_par = ExportLasPly(
      las_uniform, hdr_uni, tmp.path / "uni_par.ply", 0.20, &model,
      [](uint64_t) -> uint64_t { return 120ULL; }, {}, nullptr, 4, &buf_uni_par);
  Require(rep_uni_seq.at("points").get<uint64_t>() == 120ULL &&
              rep_uni_seq.at("subsampling_mode").get<std::string>() == "importance_tiered" &&
              std::abs(rep_uni_seq.at("near_voxel_size_m").get<double>() - 0.20) < 1e-9,
          "Cap < ref_voxel_vertices must use coarse importance_tiered mode");
  Require(buf_uni_seq == buf_uni_par,
          "Coarse importance_tiered sampling must be bit-identical across workers");
  count_parent_cells(buf_uni_seq, hp, vp, hpts, vpts);
  Require(hpts >= 52 && hpts <= 68 && vpts >= 52 && vpts <= 68,
          "Horizontal floor and vertical wall must survive equally without Z-axis bias, got " +
              std::to_string(hpts) + " vs " + std::to_string(vpts));
}


void TestEstimateImuTimeOffsetRecoversLargeOffset() {
  TempDirGuard tmp("imu_time_offset_large");
  const fs::path pos_path = tmp.path / "pos.txt";
  const fs::path enh_path = tmp.path / "pos_enh.txt";

  // 200 Hz synthetic trajectory over [100.0, 108.0] s with sinusoidal yaw (up to 140 deg/s).
  // A 45 ms clock offset causes > 2.5 deg boresight scatter at dt = 0, which previously aborted
  // EstimateImuTimeOffset with "attitude_unverified_at_zero" before searching [-80, +80] ms.
  auto body_rot_at = [](double t) {
    const double u = t - 100.0;
    const double yaw_deg = 70.0 * std::sin(2.0 * u);
    const double pitch_deg = 12.0 * std::cos(1.3 * u);
    const double roll_deg = 8.0 * std::sin(1.7 * u);
    const Eigen::Matrix3d rot =
        (Eigen::AngleAxisd(yaw_deg * Pi / 180.0, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(pitch_deg * Pi / 180.0, Eigen::Vector3d::UnitX()) *
         Eigen::AngleAxisd(roll_deg * Pi / 180.0, Eigen::Vector3d::UnitY()))
            .toRotationMatrix();
    return std::tuple<Eigen::Quaterniond, double, double, double>(
        Eigen::Quaterniond(rot).normalized(), pitch_deg, roll_deg, yaw_deg);
  };
  {
    std::ofstream f_pos(pos_path), f_enh(enh_path);
    Require(bool(f_pos) && bool(f_enh), "Failed to open synthetic POS files");
    f_pos.precision(9);
    f_enh.precision(9);
    for (int k = 0; k <= 1600; ++k) {
      const double t = 100.0 + 0.005 * k;
      const double u = t - 100.0;
      const double x = 10.0 * std::cos(0.2 * u);
      const double y = 10.0 * std::sin(0.2 * u);
      const double z = 0.2 * std::sin(u);
      const auto [q, pitch_deg, roll_deg, yaw_deg] = body_rot_at(t);
      (void)q;
      f_pos << "2400 " << std::fixed << t << " " << x << " " << y << " " << z
            << " 0 0 0 " << pitch_deg << " " << roll_deg << " " << yaw_deg << "\n";
      f_enh << "2400 " << std::fixed << t << " " << x << " " << y << " " << z
            << " 0 0 0 " << pitch_deg << " " << roll_deg << " " << yaw_deg << "\n";
    }
  }

  Scene scene;
  scene.navigation = pos_path;
  scene.enh = enh_path;
  scene.cameras = {MakeFisheyeCamera(0), MakeFisheyeCamera(1)};
  Reconstruction model;
  model.cameras = scene.cameras;

  constexpr double kTrueOffsetS = 0.045;
  const std::array<Eigen::Quaterniond, 2> boresights = {
      Eigen::Quaterniond(Eigen::AngleAxisd(0.7, Eigen::Vector3d(0.3, 0.8, -0.5).normalized())),
      Eigen::Quaterniond(Eigen::AngleAxisd(-1.1, Eigen::Vector3d(-0.6, 0.5, 0.6).normalized()))};
  for (int i = 0; i < 20; ++i) {
    const double t_true = 101.0 + 0.3 * i;
    const auto [q_b2w, p_d, r_d, y_d] = body_rot_at(t_true);
    (void)p_d;
    (void)r_d;
    (void)y_d;
    for (uint32_t cid = 0; cid < 2; ++cid) {
      Exposure exp;
      exp.id = uint32_t(scene.images.size());
      exp.camera = cid;
      exp.frame = i;
      exp.week = 2400;
      exp.seconds = t_true - kTrueOffsetS;
      exp.pose_seconds = t_true - kTrueOffsetS;
      scene.images.push_back(exp);

      ModelImage im;
      im.camera = cid;
      im.registered = true;
      // pose.Rotation() = R_b2c * R_w2b(t_true) so pose.Rotation() * q_b2w(t_pos + dt) == R_b2c at dt = kTrueOffsetS.
      im.pose.Set((boresights[cid] * q_b2w.conjugate()).normalized(), Eigen::Vector3d::Zero());
      model.images.push_back(im);
    }
  }

  Json report;
  const double est_dt = EstimateImuTimeOffset(scene, model, report);
  Require(report.at("used").get<bool>(),
          "EstimateImuTimeOffset must recover large offset even when dt=0 exceeds 2 deg, report=" +
              report.dump());
  Require(report.at("scoring_mode").get<std::string>() == "global",
          "Recoverable offset must lock global scoring mode");
  RequireNearScalar(est_dt, kTrueOffsetS, 0.001, "Estimated IMU time offset mismatch");
  Require(report.at("after_median_deg").get<double>() < 0.2,
          "Post-offset boresight median should drop near zero");

  // Also test the asymmetric case where lens 0 fails quaternion convergence at dt=0 while lens 1
  // happens to have a tiny median (finite base.combined_median, !base.ok): EstimateImuTimeOffset
  // must still adopt kTrueOffsetS once both lenses pass.
  Scene asym_scene;
  asym_scene.navigation = pos_path;
  asym_scene.enh = enh_path;
  asym_scene.cameras = scene.cameras;
  Reconstruction asym_model;
  asym_model.cameras = scene.cameras;
  for (int i = 0; i < 20; ++i) {
    // Lens 0 sampled during fast rotation (large scatter at dt=0 -> !ok); lens 1 sampled near
    // stationary turning points (small scatter at dt=0, finite base.combined_median).
    const double t_fast = 101.0 + 0.3 * i;
    const double t_slow = 100.0 + (Pi / 4.0) + 0.002 * (i - 10);
    for (uint32_t cid = 0; cid < 2; ++cid) {
      const double t_true = (cid == 0) ? t_fast : t_slow;
      const auto [q_b2w, p_d, r_d, y_d] = body_rot_at(t_true);
      (void)p_d;
      (void)r_d;
      (void)y_d;
      Exposure exp;
      exp.id = uint32_t(asym_scene.images.size());
      exp.camera = cid;
      exp.frame = i;
      exp.week = 2400;
      exp.seconds = t_true - kTrueOffsetS;
      exp.pose_seconds = t_true - kTrueOffsetS;
      asym_scene.images.push_back(exp);

      ModelImage im;
      im.camera = cid;
      im.registered = true;
      im.pose.Set((boresights[cid] * q_b2w.conjugate()).normalized(), Eigen::Vector3d::Zero());
      asym_model.images.push_back(im);
    }
  }
  Json asym_report;
  const double asym_dt = EstimateImuTimeOffset(asym_scene, asym_model, asym_report);
  Require(asym_report.at("used").get<bool>(),
          "EstimateImuTimeOffset must accept valid offset when !base.ok even with finite single-lens "
          "base median, report=" +
              asym_report.dump());
  RequireNearScalar(asym_dt, kTrueOffsetS, 0.001, "Asymmetric IMU time offset mismatch");

  // Bent-SLAM relative IMU consistency check: a 6 deg global yaw bend pushes global boresight
  // scatter to ~3 deg (> 2 deg cliff), yet consecutive excited frames remain < 0.3 deg consistent;
  // meanwhile a static-identity or sign-inverted IMU must still be strictly rejected.
  {
    Scene b_scene;
    b_scene.cameras = scene.cameras;
    Reconstruction b_model;
    b_model.cameras = scene.cameras;
    std::vector<Eigen::Quaterniond> body_bent, body_static, body_wrong;
    constexpr int kFrames = 30;
    for (int i = 0; i < kFrames; ++i) {
      const double t = 100.0 + 0.5 * i;
      const double yaw_true = 0.25 * i;
      const double pitch_true = 0.12 * std::sin(0.5 * i);
      const Eigen::Quaterniond q_true(
          Eigen::AngleAxisd(yaw_true, Eigen::Vector3d::UnitZ()) *
          Eigen::AngleAxisd(pitch_true, Eigen::Vector3d::UnitX()));
      // Smooth world-frame SLAM heading bend spanning [-4.5, +4.5] deg (~2.5 deg median scatter).
      const double bend_rad = (-4.5 + 9.0 * double(i) / double(kFrames - 1)) * Pi / 180.0;
      const Eigen::Quaterniond q_bend(Eigen::AngleAxisd(bend_rad, Eigen::Vector3d::UnitZ()));
      Exposure exp;
      exp.id = uint32_t(i);
      exp.camera = 0;
      exp.frame = i;
      exp.week = 2400;
      exp.seconds = t;
      exp.pose_seconds = t;
      b_scene.images.push_back(exp);
      ModelImage im;
      im.camera = 0;
      im.registered = true;
      im.pose.Set((boresights[0] * q_true.conjugate()).normalized(), Eigen::Vector3d::Zero());
      b_model.images.push_back(im);
      body_bent.push_back((q_bend * q_true).normalized());
      body_static.push_back(Eigen::Quaterniond::Identity());
      body_wrong.push_back(q_true.conjugate().normalized());
    }
    const auto r_bent = EvaluateLensImuConsistency(b_scene, b_model, body_bent, 0);
    Require(r_bent.global_median_deg > 2.0 && r_bent.verified && r_bent.verified_via_relative &&
                r_bent.relative_median_deg < 0.6,
            "Bent-SLAM trajectory must verify via drift-invariant relative consistency");
    const auto r_static = EvaluateLensImuConsistency(b_scene, b_model, body_static, 0);
    Require(!r_static.verified, "Static-identity IMU must be rejected");
    const auto r_wrong = EvaluateLensImuConsistency(b_scene, b_model, body_wrong, 0);
    Require(!r_wrong.verified, "Sign-inverted/wrong-convention IMU must be rejected");

    // Review Important #1: RefreshFromNavigationModel must NOT overwrite a verified drift-free
    // relative hand-eye boresight with a globally bent Markley mean when verified_via_relative.
    ImuPriorContext ctx;
    ctx.available = true;
    ctx.body_rotation = body_bent;
    ctx.boresight[0] = boresights[0].toRotationMatrix();
    ctx.verified[0] = true;
    ctx.boresight_median_deg[0] = 0.2;
    ctx.source[0] = "hand_eye";
    ctx.RefreshFromNavigationModel(b_scene, b_model);
    Require(ctx.source[0] == "hand_eye",
            "Bent SLAM refresh must keep drift-free hand_eye boresight source, got " +
                ctx.source[0]);
    Require((ctx.boresight[0] - boresights[0].toRotationMatrix()).norm() < 1e-12,
            "Bent SLAM refresh must not contaminate exact hand_eye boresight matrix");
  }

  // Review Critical #2: EstimateImuTimeOffset must lock a single scoring mode across all dt
  // candidates so crossing the 2.0 deg global threshold cannot jump to a smaller relative score
  // and adopt a wrong clock offset. Here dt=0 has ~1.80 deg global bend (<= 2.0 deg), while any
  // non-zero dt increases global scatter > 2.0 deg (with small relative delta).
  {
    Scene cliff_scene;
    cliff_scene.navigation = pos_path;
    cliff_scene.enh = enh_path;
    cliff_scene.cameras = scene.cameras;
    Reconstruction cliff_model;
    cliff_model.cameras = scene.cameras;
    constexpr int kN = 24;
    for (int i = 0; i < kN; ++i) {
      // Sample 2 exact periods of yaw(u) = 70*sin(2u) (period = Pi): halves i=0..11 (-1.80 deg)
      // and i=12..23 (+1.80 deg) have identical yaw-rate distributions, so dt = 0 is the exact
      // global minimum (1.80 deg <= 2.0 deg) while any large |dt| crosses the 2.0 deg cliff.
      const double t_true = 100.5 + (Pi / 12.0) * i;
      const auto [q_b2w, p_d, r_d, y_d] = body_rot_at(t_true);
      (void)p_d;
      (void)r_d;
      (void)y_d;
      const double bend_rad = (i < kN / 2 ? -1.80 : 1.80) * Pi / 180.0;
      const Eigen::Quaterniond q_bend(Eigen::AngleAxisd(bend_rad, Eigen::Vector3d::UnitZ()));
      for (uint32_t cid = 0; cid < 2; ++cid) {
        Exposure exp;
        exp.id = uint32_t(cliff_scene.images.size());
        exp.camera = cid;
        exp.frame = i;
        exp.week = 2400;
        exp.seconds = t_true;
        exp.pose_seconds = t_true;
        cliff_scene.images.push_back(exp);
        ModelImage im;
        im.camera = cid;
        im.registered = true;
        im.pose.Set((boresights[cid] * (q_bend * q_b2w).conjugate()).normalized(),
                    Eigen::Vector3d::Zero());
        cliff_model.images.push_back(im);
      }
    }
    Json cliff_report;
    const double cliff_dt = EstimateImuTimeOffset(cliff_scene, cliff_model, cliff_report);
    Require(cliff_report.at("scoring_mode").get<std::string>() == "global",
            "Near-2deg scene must lock global scoring mode, got " + cliff_report.dump());
    Require(std::abs(cliff_dt) < 0.005,
            "Near-2deg scene must NOT jump across 2 deg cliff to bogus offset, got " +
                std::to_string(cliff_dt));
  }
}


void TestLasPlyPreservesWarpedBoundsBeyondHeader() {
  TempDirGuard tmp("las_ply_warped_bounds");
  const Eigen::Vector3d origin(0.0, 0.0, 0.0), scale(0.001, 0.001, 0.001);

  // Raw LAS header spans X in [-1, 1], Y in [-1, 1], Z in [3, 4].
  std::vector<LasPoint> raw_records;
  for (int ix = -4; ix <= 4; ++ix)
    for (int iy = -4; iy <= 4; ++iy) {
      LasPoint p;
      p.raw = {ix * 250, iy * 250, 3500};
      p.rgb = {30000, 30000, 30000};
      raw_records.push_back(p);
    }
  const fs::path las_path = tmp.path / "raw.las";
  WriteSyntheticLas12Format2(las_path, origin, scale, raw_records);
  const LasHeader hdr = ReadLasHeader(las_path);

  // Simulate LasDriftWarp displacing points by +0.60 m along +X (pushing outer points to X = 1.60 m,
  // well beyond raw hdr.upper.x = 1.00 m).
  LasReachData reach;
  reach.coordinates_file = tmp.path / "coords.cache";
  reach.rgb_file = tmp.path / "rgb.cache";
  reach.source_metadata = FileMetadata(las_path);
  reach.total_records = hdr.count;
  reach.kept_count = raw_records.size();
  reach.has_rgb = true;
  Eigen::Vector3d lo = Eigen::Vector3d::Constant(INFINITY);
  Eigen::Vector3d hi = Eigen::Vector3d::Constant(-INFINITY);
  {
    std::ofstream c_out(reach.coordinates_file, std::ios::binary);
    std::ofstream r_out(reach.rgb_file, std::ios::binary);
    for (const auto& r : raw_records) {
      LasPoint warped = r;
      warped.raw[0] += 600;  // +0.60 m shift
      const Eigen::Vector3d w = LasCoordinates(hdr, warped);
      lo = lo.cwiseMin(w);
      hi = hi.cwiseMax(w);
      c_out.write(reinterpret_cast<const char*>(warped.raw.data()), 3 * sizeof(int32_t));
      r_out.write(reinterpret_cast<const char*>(warped.rgb.data()), 3 * sizeof(uint16_t));
    }
  }
  reach.bounds_lower = lo;
  reach.bounds_upper = hi;
  reach.has_bounds = true;

  Reconstruction model;
  model.cameras = {MakeFisheyeCamera(0), MakeFisheyeCamera(1)};
  model.images.resize(1);
  model.images[0].camera = 0;
  model.images[0].registered = true;
  model.images[0].pose.Set(Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero());

  std::vector<uint8_t> buf;
  const Json rep = ExportLasPly(las_path, hdr, tmp.path / "warped.ply", 0.25, &model, {}, {},
                                &reach, 2, &buf);
  Require(rep.at("points").get<uint64_t>() == raw_records.size(),
          "Warped points pushed beyond unwarped LAS header AABB must not be silently clipped, got " +
              std::to_string(rep.at("points").get<uint64_t>()) + "/" +
              std::to_string(raw_records.size()));
  // Verify at least one exported PLY vertex sits at X > 1.5 m (outside hdr.upper.x = 1.0 m).
  float max_x = -1e9f;
  for (size_t i = 0; i < buf.size(); i += 27) {
    float x = 0.f;
    std::memcpy(&x, buf.data() + i, sizeof(float));
    max_x = std::max(max_x, x);
  }
  Require(max_x > 1.5f, "Exported PLY must preserve warped vertices past original header max_x=1.0");
}


void TestCorePrepareSquareModelInput() {
  // 1) Near-square dual-fisheye crop (aspect 1.0099 <= 1.05): direct Area resize, zero padding.
  {
    Image near_sq = Image::Create(1024, 1014, 3, PixelType::U8, false);
    for (int y = 0; y < near_sq.height; ++y) {
      uint8_t* row = near_sq.Row<uint8_t>(y);
      for (int x = 0; x < near_sq.width; ++x) {
        row[3 * x] = 40;
        row[3 * x + 1] = 120;
        row[3 * x + 2] = 200;
      }
    }
    SquareInputTransform t;
    const Image out = PrepareSquareModelInput(near_sq, 1008, t);
    Require(out.width == 1008 && out.height == 1008 && out.channels == 3 && out.type == PixelType::U8,
            "Direct square input must be 1008x1008 U8 RGB");
    Require(!t.letterboxed && t.size == 1008 && t.pad_x == 0 && t.pad_y == 0 &&
                t.content_w == 1008 && t.content_h == 1008,
            "Near-square input <= 1.05 aspect must not letterbox");
    const uint8_t* p = &out.At<uint8_t>(500, 500, 0);
    Require(p[0] == 40 && p[1] == 120 && p[2] == 200, "Direct resize pixel value mismatch");
  }
  // 2) Wide aspect 2:1 (> 1.05): neutral-gray (128,128,128) vertical letterbox.
  {
    Image wide = Image::Create(160, 80, 3, PixelType::U8, false);
    for (int y = 0; y < wide.height; ++y) {
      uint8_t* row = wide.Row<uint8_t>(y);
      for (int x = 0; x < wide.width; ++x) {
        row[3 * x] = 200;
        row[3 * x + 1] = 50;
        row[3 * x + 2] = 10;
      }
    }
    SquareInputTransform t;
    const Image out = PrepareSquareModelInput(wide, 64, t);
    Require(out.width == 64 && out.height == 64 && out.channels == 3 && out.type == PixelType::U8,
            "Letterboxed wide output must be 64x64 U8 RGB");
    Require(t.letterboxed && t.size == 64 && t.content_w == 64 && t.content_h == 32 &&
                t.pad_x == 0 && t.pad_y == 16,
            "Wide 2:1 letterbox transform must center 64x32 inside 64x64");
    for (int y : {0, 15, 48, 63}) {
      const uint8_t* p = &out.At<uint8_t>(y, 32, 0);
      Require(p[0] == 128 && p[1] == 128 && p[2] == 128,
              "Wide letterbox padding must be neutral gray (128,128,128)");
    }
    for (int y : {16, 32, 47}) {
      const uint8_t* p = &out.At<uint8_t>(y, 32, 0);
      Require(p[0] == 200 && p[1] == 50 && p[2] == 10,
              "Wide letterbox content region must preserve resized RGB");
    }
  }
  // 3) Tall aspect 1:2 (> 1.05): neutral-gray horizontal pillarbox.
  {
    Image tall = Image::Create(80, 160, 3, PixelType::U8, false);
    std::memset(tall.bytes.data(), 20, tall.bytes.size());
    SquareInputTransform t;
    const Image out = PrepareSquareModelInput(tall, 64, t);
    Require(t.letterboxed && t.content_w == 32 && t.content_h == 64 &&
                t.pad_x == 16 && t.pad_y == 0,
            "Tall 1:2 letterbox transform must center 32x64 inside 64x64");
    for (int x : {0, 15, 48, 63}) {
      const uint8_t* p = &out.At<uint8_t>(32, x, 0);
      Require(p[0] == 128 && p[1] == 128 && p[2] == 128,
              "Tall pillarbox padding must be neutral gray (128,128,128)");
    }
    const uint8_t* c = &out.At<uint8_t>(32, 32, 0);
    Require(c[0] == 20 && c[1] == 20 && c[2] == 20, "Tall content region mismatch");
  }
  // 4) PlanSquareInputTransform boundary parity & invalid argument guards.
  {
    const SquareInputTransform at_limit = PlanSquareInputTransform(2121, 2020, 1008);
    Require(!at_limit.letterboxed && at_limit.content_w == 1008 && at_limit.content_h == 1008,
            "Exact 1.05 aspect must map directly without letterbox");
    const SquareInputTransform over_limit = PlanSquareInputTransform(1061, 1010, 1008);
    Require(over_limit.letterboxed && over_limit.content_w == 1008 && over_limit.content_h < 1008,
            "Aspect > 1.05 must letterbox");
    SquareInputTransform t;
    Image gray = Image::Create(32, 32, 1, PixelType::U8, true);
    Image rgb = Image::Create(32, 32, 3, PixelType::U8, true);
    bool threw = false;
    try { (void)PrepareSquareModelInput(ImageView{}, 64, t); } catch (const std::runtime_error&) { threw = true; }
    Require(threw, "Empty image must throw");
    threw = false;
    try { (void)PrepareSquareModelInput(gray, 64, t); } catch (const std::runtime_error&) { threw = true; }
    Require(threw, "1-channel image must throw");
    threw = false;
    try { (void)PrepareSquareModelInput(rgb, 0, t); } catch (const std::runtime_error&) { threw = true; }
    Require(threw, "Non-positive target_size must throw");
    threw = false;
    try { (void)PrepareSquareModelInput(rgb, 64, t, 0.9); } catch (const std::runtime_error&) { threw = true; }
    Require(threw, "max_direct_aspect < 1.0 must throw");
  }
}

void TestB3GsmkMaskCodecAndPrecomputedSupervisionPhotos() {
  TempDirGuard tmp("b3_gsmk_and_photo_sink");

  // 1) GSMK lossless RLE roundtrip on odd dimensions with 5-level semantics, single-pixel runs,
  //    long runs, ImageHeader validation, and strict corruption guards.
  {
    constexpr int W = 317, H = 211;
    Image src = Image::Create(W, H, 1, PixelType::U8, false);
    const std::array<uint8_t, 5> vals{0, 64, 96, 128, 255};
    for (int y = 0; y < H; ++y) {
      uint8_t* row = src.Row<uint8_t>(y);
      for (int x = 0; x < W; ++x) {
        if (y < 60)
          row[x] = 255;
        else if (y == 60)
          row[x] = vals[size_t(x) % vals.size()];  // alternating 1-px runs
        else if (y < 140)
          row[x] = (x < 100) ? 0 : ((x < 200) ? 64 : 128);
        else
          row[x] = (x % 17 == 0) ? 96 : 255;
      }
    }
    const fs::path p = MaskCacheFile(tmp.path, 7);
    WriteImage(p, src);
    const GsmkHeader gh = ProbeGsmkHeader(p);
    Require(gh.width == uint32_t(W) && gh.height == uint32_t(H),
            "ProbeGsmkHeader dimensions mismatch");
    const Json hdr = ImageHeader(p);
    Require(hdr.at("width") == W && hdr.at("height") == H && hdr.at("orientation") == 1 &&
                hdr.at("mode") == "L",
            "ImageHeader must parse .gsmk metadata");
    const Image dec = ReadImage(p, ImageReadMode::Gray);
    Require(dec.width == W && dec.height == H && dec.channels == 1 && dec.bytes == src.bytes,
            "GSMK decode must match input bit-for-bit");

    // Public EncodeGsmk / DecodeGsmk memory roundtrip.
    std::vector<uint8_t> encoded;
    EncodeGsmk(src, encoded, p);
    const Image mem_dec = DecodeGsmk(encoded, ImageReadMode::Gray, p);
    Require(mem_dec.width == W && mem_dec.height == H && mem_dec.bytes == src.bytes,
            "DecodeGsmk memory roundtrip mismatch");

    // Non-multiple-of-4 payload size must be rejected by ProbeGsmkHeader / ImageHeader.
    const fs::path unaligned = tmp.path / "unaligned.gsmk";
    {
      std::ofstream out(unaligned, std::ios::binary);
      out.write(reinterpret_cast<const char*>(encoded.data()),
                std::streamsize(encoded.size() - 1));
    }
    bool threw = false;
    try { (void)ImageHeader(unaligned); } catch (const std::runtime_error&) { threw = true; }
    Require(threw, "Unaligned GSMK payload must be rejected by ImageHeader");

    // Oversized width (> 65536) must be rejected by ProbeGsmkHeader / ImageHeader.
    const fs::path oversized = tmp.path / "oversized.gsmk";
    {
      std::vector<uint8_t> raw = encoded;
      const uint32_t bad_w = 70000u;
      std::memcpy(raw.data() + 8, &bad_w, 4);
      std::ofstream out(oversized, std::ios::binary);
      out.write(reinterpret_cast<const char*>(raw.data()), std::streamsize(raw.size()));
    }
    threw = false;
    try { (void)ProbeGsmkHeader(oversized); } catch (const std::runtime_error&) { threw = true; }
    Require(threw, "Oversized GSMK header (> 65536) must be rejected by ProbeGsmkHeader");

    // Corrupt truncation must throw cleanly.
    const fs::path bad = tmp.path / "bad.gsmk";
    {
      std::ifstream in(p, std::ios::binary);
      std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)), {});
      raw.resize(raw.size() - 4);
      std::ofstream out(bad, std::ios::binary);
      out.write(reinterpret_cast<const char*>(raw.data()), std::streamsize(raw.size()));
    }
    threw = false;
    try { (void)ReadImage(bad, ImageReadMode::Gray); } catch (const std::runtime_error&) { threw = true; }
    Require(threw, "Truncated GSMK file must throw");

    // A .gsmk payload renamed to .png must NOT pass ImageHeader as a delivered PNG.
    const fs::path masquerade = tmp.path / "fake.png";
    fs::copy_file(p, masquerade);
    threw = false;
    try { (void)ImageHeader(masquerade); } catch (const std::runtime_error&) { threw = true; }
    Require(threw, "GSMK payload under .png extension must be rejected by ImageHeader");
  }

  // 2) ExportNormalizedJpeg source-matched subsampling + on_normalized_rgb callback + ColorHalfRgb.
  {
    constexpr int W = 256, H = 192;
    Image bgr = Image::Create(W, H, 3, PixelType::U8, false);
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x) {
        uint8_t* px = bgr.Row<uint8_t>(y) + 3 * x;
        px[0] = uint8_t((x * 255) / (W - 1));
        px[1] = uint8_t((y * 255) / (H - 1));
        px[2] = uint8_t(((x + y) * 127) / (W + H - 2));
      }
    const fs::path src_jpg = tmp.path / "src_420.jpg";
    const fs::path dst_jpg = tmp.path / "dst_420.jpg";
    WriteImage(src_jpg, bgr);
    Require(JpegMcuSize(src_jpg) == 16, "Source WriteImage JPEG should be 4:2:0 (MCU=16)");

    PhotometricCorrection corr;
    corr.source_camera.width = W;
    corr.source_camera.height = H;
    corr.source_camera.params = {120.0, 120.0, 128.0, 96.0, 0.0, 0.0, 0.0, 0.0};
    corr.wb_gains = {1.0, 1.0, 1.0};
    corr.pixel_ev_shift = 0.0;

    Image captured_rgb;
    ExportNormalizedJpeg(src_jpg, dst_jpg, std::nullopt, corr, 95, nullptr, nullptr,
                         [&](ImageView rgb) {
                           captured_rgb = Image::Create(rgb.width, rgb.height, 3, PixelType::U8, false);
                           std::memcpy(captured_rgb.bytes.data(), rgb.data, rgb.ByteSize());
                         });
    Require(JpegMcuSize(dst_jpg) == 16,
            "ExportNormalizedJpeg must preserve source 4:2:0 subsampling (MCU=16)");
    Require(!captured_rgb.Empty() && captured_rgb.width == W && captured_rgb.height == H,
            "on_normalized_rgb callback must receive full normalized RGB view");
    const Image half_rgb = ReadImage(dst_jpg, ImageReadMode::ColorHalfRgb);
    Require(half_rgb.width == W / 2 && half_rgb.height == H / 2 && half_rgb.channels == 3,
            "ColorHalfRgb must decode JPEG at half resolution in RGB order");

    // 3) SupervisionPhotoSink + RAII cleanup.
    const fs::path scratch_dir = tmp.path / ".las_scratch";
    const fs::path sink_file = scratch_dir / "sup_photos.bin";
    std::array<Camera, 2> sup_cams;
    sup_cams[0].width = 128;
    sup_cams[0].height = 96;
    sup_cams[1] = sup_cams[0];
    {
      SupervisionPhotoSink sink(sink_file, 128, sup_cams, 2);
      sink.RecordNormalizedRgb(0, 0, captured_rgb.View());
      SupervisionPrecomputedPhotos precomp = sink.Finish();
      Require(fs::is_regular_file(sink_file) && precomp.records[0].valid &&
                  !precomp.records[1].valid && precomp.records[0].prepared_bytes == 128 * 128 * 3 &&
                  precomp.records[0].blind_bytes == (128 * 96 + 7) / 8,
              "SupervisionPhotoSink must record prepared RGB and bit-packed blind mask");
    }
    Require(!fs::exists(sink_file) && !fs::exists(scratch_dir),
            "SupervisionPrecomputedPhotos RAII must remove scratch file and empty directory");
  }

  // 4) ResizeDualAreaRgbU8 bit-exact parity vs two Resize(Area) calls on odd non-square dims.
  {
    constexpr int W = 313, H = 229;
    Image src = Image::Create(W, H, 3, PixelType::U8, false);
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x) {
        uint8_t* p = src.Row<uint8_t>(y) + 3 * x;
        p[0] = uint8_t((x * 7 + y * 3) & 255);
        p[1] = uint8_t((x * 11 + y * 5 + 41) & 255);
        p[2] = uint8_t((x * 13 + y * 17 + 97) & 255);
      }
    Image d1, d2;
    ResizeDualAreaRgbU8(src, 100, 73, 128, 96, d1, d2);
    const Image r1 = Resize(src, 100, 73, ResizeMode::Area);
    const Image r2 = Resize(src, 128, 96, ResizeMode::Area);
    Require(d1.width == 100 && d1.height == 73 && d1.bytes == r1.bytes,
            "ResizeDualAreaRgbU8 target 1 must match Resize(Area) bit-for-bit");
    Require(d2.width == 128 && d2.height == 96 && d2.bytes == r2.bytes,
            "ResizeDualAreaRgbU8 target 2 must match Resize(Area) bit-for-bit");
  }

  // 5) Row-major MorphRectImpl (fast path <=9 and van Herk >9) bit-exact vs brute force.
  {
    constexpr int W = 37, H = 31;
    Image u8 = Image::Create(W, H, 1, PixelType::U8, false);
    Image f32 = Image::Create(W, H, 1, PixelType::F32, false);
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x) {
        const uint8_t v = uint8_t(((x * 29 + y * 47) ^ (x * y)) & 255);
        u8.At<uint8_t>(y, x) = v;
        f32.At<float>(y, x) = float(v) * 0.25f - 10.f;
      }
    auto map_idx = [](int i, int n, BorderMode bm) -> int {
      if (i >= 0 && i < n)
        return i;
      if (bm == BorderMode::Constant)
        return -1;
      if (bm == BorderMode::Replicate)
        return std::clamp(i, 0, n - 1);
      while (i < 0 || i >= n) {
        if (i < 0)
          i = -i;
        if (i >= n)
          i = 2 * (n - 1) - i;
      }
      return i;
    };
    const std::array<int, 7> ks{1, 3, 5, 7, 9, 11, 15};
    const std::array<BorderMode, 3> bms{BorderMode::Constant, BorderMode::Replicate,
                                        BorderMode::Reflect101};
    for (BorderMode bm : bms) {
      for (int k : ks) {
        const int left = k / 2, right = k - 1 - left;
        const Image eu = Erode(u8, k, k, MorphShape::Rect, bm, 200.0);
        const Image du = Dilate(u8, k, k, MorphShape::Rect, bm, 40.0);
        const Image ef = Erode(f32, k, k, MorphShape::Rect, bm, 100.0);
        const Image df = Dilate(f32, k, k, MorphShape::Rect, bm, -50.0);
        for (int y = 0; y < H; ++y) {
          for (int x = 0; x < W; ++x) {
            uint8_t ref_eu = 255, ref_du = 0;
            float ref_ef = 1e9f, ref_df = -1e9f;
            for (int dy = -left; dy <= right; ++dy) {
              const int sy = map_idx(y + dy, H, bm);
              for (int dx = -left; dx <= right; ++dx) {
                const int sx = map_idx(x + dx, W, bm);
                const bool oob = (sy < 0 || sx < 0);
                const uint8_t vu_e = oob ? uint8_t(200) : u8.At<uint8_t>(sy, sx);
                const uint8_t vu_d = oob ? uint8_t(40) : u8.At<uint8_t>(sy, sx);
                const float vf_e = oob ? 100.f : f32.At<float>(sy, sx);
                const float vf_d = oob ? -50.f : f32.At<float>(sy, sx);
                ref_eu = std::min(ref_eu, vu_e);
                ref_du = std::max(ref_du, vu_d);
                ref_ef = std::min(ref_ef, vf_e);
                ref_df = std::max(ref_df, vf_d);
              }
            }
            Require(eu.At<uint8_t>(y, x) == ref_eu, "Erode U8 Rect mismatch");
            Require(du.At<uint8_t>(y, x) == ref_du, "Dilate U8 Rect mismatch");
            Require(ef.At<float>(y, x) == ref_ef, "Erode F32 Rect mismatch");
            Require(df.At<float>(y, x) == ref_df, "Dilate F32 Rect mismatch");
          }
        }
      }
    }
  }

  // 6) BuildFullResSkyRimMask multi-band active-row parity against brute force.
  {
    constexpr int W = 41, H = 53, R = 3;
    Image mask = Image::Create(W, H, 1, PixelType::U8, true);
    mask.At<uint8_t>(2, 5) = 128;
    mask.At<uint8_t>(4, 20) = 128;
    mask.At<uint8_t>(28, 12) = 128;  // Separated by > 2*R gap from top band
    mask.At<uint8_t>(50, 39) = 128;
    const Image rim = BuildFullResSkyRimMask(mask, R);
    Require(rim.width == W && rim.height == H, "Sky rim dimensions mismatch");
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        bool near_sky = false;
        for (int yy = std::max(0, y - R); yy <= std::min(H - 1, y + R) && !near_sky; ++yy)
          for (int xx = std::max(0, x - R); xx <= std::min(W - 1, x + R); ++xx)
            if (mask.At<uint8_t>(yy, xx) == 128)
              near_sky = true;
        Require((rim.At<uint8_t>(y, x) != 0) == near_sky,
                "BuildFullResSkyRimMask active-band output mismatch");
      }
    }
  }
}

void TestB4RecheckLasFeaturesAndTracksParity() {
  TempDirGuard tmp("b4_parity");

  // 1) ReadFeaturePixelsAndColors bit-exact parity vs ReadFeatures + corruption guards.
  {
    FeatureSet expected;
    expected.image = 42;
    expected.dimension = 256;
    const size_t n = 137;
    expected.pixels.resize(n);
    expected.normalized.resize(n);
    expected.scores.resize(n);
    expected.descriptors.resize(n * 256);
    expected.colors.resize(n);
    for (size_t i = 0; i < n; ++i) {
      expected.pixels[i] = {float(i) * 2.5f + 13.25f, float(i) * 1.75f + 7.5f};
      expected.normalized[i] = {float(i) / float(n) - 0.5f, 0.5f - float(i) / float(n)};
      expected.scores[i] = 0.005f * float(i + 1);
      expected.colors[i] = {uint8_t((i * 17) & 255), uint8_t((i * 31) & 255),
                            uint8_t((i * 53) & 255)};
      for (size_t d = 0; d < 256; ++d)
        expected.descriptors[i * 256 + d] = std::sin(float(i * 7 + d * 11));
    }
    for (size_t d = 0; d < 256; ++d)
      expected.retrieval[d] = std::cos(float(d * 3));
    const fs::path fpath = tmp.path / "feat42.bin";
    WriteFeatures(fpath, expected);
    const FeatureSet full = ReadFeatures(fpath);
    const FeaturePixelsAndColors fast = ReadFeaturePixelsAndColors(fpath);
    Require(fast.image == full.image && fast.pixels.size() == full.pixels.size() &&
                fast.colors == full.colors,
            "ReadFeaturePixelsAndColors header/colors mismatch");
    for (size_t i = 0; i < n; ++i) {
      Require(fast.pixels[i].x() == double(full.pixels[i][0]) &&
                  fast.pixels[i].y() == double(full.pixels[i][1]),
              "ReadFeaturePixelsAndColors pixel coordinate mismatch");
    }

    // Truncated file must throw.
    const fs::path trunc = tmp.path / "feat42_trunc.bin";
    fs::copy_file(fpath, trunc);
    fs::resize_file(trunc, fs::file_size(trunc) - 3);
    bool threw = false;
    try {
      (void)ReadFeaturePixelsAndColors(trunc);
    } catch (const std::exception&) {
      threw = true;
    }
    Require(threw, "ReadFeaturePixelsAndColors must throw on truncated file");
  }

  // 2) RecheckLasSupportDistances on converted (rotated + translated) LAS with noise/withheld,
  //    exact distance parity vs brute force, and early-exit when all queries resolve.
  {
    const Eigen::Vector3d las_origin(100.0, -50.0, 20.0);
    const Eigen::Vector3d las_scale(0.001, 0.001, 0.001);
    std::vector<LasPoint> records;
    records.reserve(800);
    for (int i = 0; i < 800; ++i) {
      LasPoint p{};
      const double x = -4.0 + 0.35 * double(i % 25);
      const double y = -3.0 + 0.40 * double((i / 25) % 16);
      const double z = -1.0 + 0.60 * double(i / 400);
      p.raw = {static_cast<int32_t>(std::llround(x / las_scale.x())),
               static_cast<int32_t>(std::llround(y / las_scale.y())),
               static_cast<int32_t>(std::llround(z / las_scale.z()))};
      if (i % 9 == 0)
        p.classification = 7;  // noise
      else if (i % 13 == 0)
        p.classification = 128;  // withheld
      else
        p.classification = 2;
      records.push_back(p);
    }
    const fs::path las_path = tmp.path / "converted_recheck.las";
    WriteSyntheticLas12Format2(las_path, las_origin, las_scale, records);
    LasHeader header = ReadLasHeader(las_path);
    Similarity frame;
    frame.scale = 1.0002;
    frame.rotation = Eigen::Quaterniond(
        Eigen::AngleAxisd(0.65, Eigen::Vector3d(0.2, -0.3, 0.93).normalized()));
    frame.translation = Eigen::Vector3d(-12.5, 44.25, -8.75);
    ConvertLasFrame(header, frame, "test_converted");

    std::vector<Eigen::Vector3d> valid_world;
    for (const auto& r : records)
      if (KeepLasPoint(r))
        valid_world.push_back(LasCoordinates(header, r));

    const Eigen::Vector3d query_origin = frame.Apply(las_origin) + Eigen::Vector3d(0.3, -0.4, 0.1);
    const double cell_size = 1.25;
    std::vector<Eigen::Vector3d> queries;
    std::vector<double> max_tol;
    for (size_t i = 0; i < 12; ++i) {
      const Eigen::Vector3d delta(0.08 * double(i % 4), -0.09 * double(i / 4), 0.05);
      queries.push_back((valid_world[i * 19] + delta) - query_origin);
      max_tol.push_back(i % 2 == 0 ? 0.5 : 0.03);
    }
    // Far out-of-range query -> stays unresolved with INFINITY.
    queries.emplace_back(250.0, -180.0, 90.0);
    max_tol.push_back(0.5);

    std::vector<double> best_dist;
    std::vector<uint8_t> resolved;
    RecheckLasSupportDistances(las_path, header, query_origin, queries, cell_size, max_tol,
                               best_dist, resolved);
    for (size_t i = 0; i < queries.size(); ++i) {
      double bf = INFINITY;
      for (const auto& vw : valid_world)
        bf = std::min(bf, ((vw - query_origin) - queries[i]).norm());
      if (bf <= max_tol[i] - 1e-6) {
        Require(resolved[i] == 1, "Converted LAS query within max_tol must resolve");
        RequireNearScalar(best_dist[i], bf, 1e-8, "Converted LAS resolved distance mismatch");
      } else if (bf > max_tol[i] + 1e-6) {
        Require(resolved[i] == 0, "Converted LAS query beyond max_tol must stay unresolved");
        if (bf <= cell_size - 1e-6)
          RequireNearScalar(best_dist[i], bf, 1e-8, "Converted LAS unresolved distance mismatch");
        else if (bf > 10.0 * cell_size)
          Require(!std::isfinite(best_dist[i]), "Far out-of-range query must stay INFINITY");
      }
    }

    // All-resolved early-exit path.
    std::vector<Eigen::Vector3d> easy_q = {valid_world[0] - query_origin,
                                           valid_world[50] - query_origin};
    std::vector<double> easy_tol = {0.1, 0.1};
    RecheckLasSupportDistances(las_path, header, query_origin, easy_q, cell_size, easy_tol,
                               best_dist, resolved);
    Require(resolved[0] == 1 && resolved[1] == 1 && best_dist[0] <= 1e-8 && best_dist[1] <= 1e-8,
            "All-resolved early-exit RecheckLasSupportDistances failed");
  }

  // 3) Flat Tracks union-find: multi-component merge, same-image conflict rejection, singleton drop.
  {
    Reconstruction model;
    model.images.resize(4);
    for (uint32_t im = 0; im < 4; ++im)
      model.images[im].pixels.assign(3, Eigen::Vector2d(double(im), 0.0));

    // Component 1: (0,0)-(1,0)-(2,0), plus (3,0) merged via (2,0)-(3,0) -> 4-view track.
    // Conflict test: (1,1)-(3,0) must NOT merge into Component 1 because img 1 already in comp 1!
    // Separate component 2: (1,1)-(2,1) -> 2-view track.
    // Singleton: (0,2) unmatched -> must not create a track.
    std::vector<Pair> pairs;
    pairs.push_back({0, 1, Pose{}, {{0, 0, 1.f}}, 10.0});
    pairs.push_back({1, 2, Pose{}, {{0, 0, 1.f}, {1, 1, 1.f}}, 10.0});
    pairs.push_back({2, 3, Pose{}, {{0, 0, 1.f}}, 10.0});
    pairs.push_back({1, 3, Pose{}, {{1, 0, 1.f}}, 10.0});  // conflicts on image 1 and image 2!

    const Tracks tr(model, pairs);
    Require(tr.tracks.size() == 2, "Expected exactly 2 tracks after conflict rejection");
    Require(tr.lookup[0][2] == UINT32_MAX, "Unmatched singleton must stay UINT32_MAX");
    const uint32_t t0 = tr.lookup[0][0];
    const uint32_t t1 = tr.lookup[1][1];
    Require(t0 != UINT32_MAX && t1 != UINT32_MAX && t0 != t1,
            "Conflicting component must remain distinct from main track");
    Require(tr.tracks[t0].size() == 4 && tr.tracks[t1].size() == 2,
            "Unexpected track sizes after union-find merge and conflict rejection");
    Require(tr.lookup[1][0] == t0 && tr.lookup[2][0] == t0 && tr.lookup[3][0] == t0 &&
                tr.lookup[2][1] == t1,
            "Track lookup membership mismatch");
  }
}

void TestSupervisionMapGsdGsnCodecAndChecks() {
  TempDirGuard tmp("supervision_map_codec");

  // 1) Oct16 exact cardinal axes, sentinel handling, and full-sphere precision.
  {
    const std::array<Eigen::Vector3f, 6> axes{{
        {0.0f, 0.0f, -1.0f},
        {0.0f, 0.0f, 1.0f},
        {1.0f, 0.0f, 0.0f},
        {-1.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f},
        {0.0f, -1.0f, 0.0f},
    }};
    for (const auto& a : axes) {
      uint8_t u = 0, v = 0;
      EncodeNormalOct16(a.x(), a.y(), a.z(), u, v);
      Require(u <= kNormalOct16MaxValid && v <= kNormalOct16MaxValid,
              "Encoded Oct16 cardinal axis must lie in [0, 254]");
      float dx = 0, dy = 0, dz = 0;
      DecodeNormalOct16(u, v, dx, dy, dz);
      RequireNearScalar(dx, a.x(), 1e-5, "Oct16 cardinal axis X exactness");
      RequireNearScalar(dy, a.y(), 1e-5, "Oct16 cardinal axis Y exactness");
      RequireNearScalar(dz, a.z(), 1e-5, "Oct16 cardinal axis Z exactness");
    }
    uint8_t cu = 0, cv = 0;
    EncodeNormalOct16(0.0f, 0.0f, -1.0f, cu, cv);
    Require(cu == 127 && cv == 127, "OpenCV front-facing (0,0,-1) must map to center (127,127)");

    float ix = 1, iy = 1, iz = 1;
    DecodeNormalOct16(kNormalOct16Invalid, kNormalOct16Invalid, ix, iy, iz);
    Require(ix == 0.0f && iy == 0.0f && iz == 0.0f, "Oct16 sentinel must decode to zero vector");

    // Zero, NaN, and Inf inputs must encode to invalid sentinel (255, 255) without UB.
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const std::array<std::array<float, 3>, 4> bad_normals{{
        {0.0f, 0.0f, 0.0f},
        {qnan, 0.0f, -1.0f},
        {inf, 0.0f, 0.0f},
        {0.0f, -inf, -1.0f},
    }};
    for (const auto& bn : bad_normals) {
      uint8_t bu = 0, bv = 0;
      EncodeNormalOct16(bn[0], bn[1], bn[2], bu, bv);
      Require(bu == kNormalOct16Invalid && bv == kNormalOct16Invalid,
              "Non-finite or zero normal must encode to Oct16 invalid sentinel");
    }

    std::mt19937 rng(20261227u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    double sum_deg = 0.0, max_deg = 0.0;
    constexpr int kSamples = 20000;
    for (int i = 0; i < kSamples; ++i) {
      Eigen::Vector3f n(nd(rng), nd(rng), nd(rng));
      if (n.squaredNorm() < 1e-6f)
        n = Eigen::Vector3f(0.0f, 0.0f, -1.0f);
      n.normalize();
      uint8_t u = 0, v = 0;
      EncodeNormalOct16(n.x(), n.y(), n.z(), u, v);
      float dx = 0, dy = 0, dz = 0;
      DecodeNormalOct16(u, v, dx, dy, dz);
      const Eigen::Vector3f dec(dx, dy, dz);
      RequireNearScalar(dec.norm(), 1.0, 1e-5, "Oct16 decoded vector must be unit length");
      const double deg = std::acos(std::clamp(double(n.dot(dec)), -1.0, 1.0)) * 180.0 / Pi;
      sum_deg += deg;
      max_deg = std::max(max_deg, deg);
    }
    Require(sum_deg / kSamples < 0.40 && max_deg < 1.05,
            "Oct16 full-sphere quantization error exceeded expected bounds");
  }

  // 2) GSD DepthU16 roundtrip (non-multiple of 64 dimensions, sparse, dense, and all-zero).
  {
    const int w = 73, h = 51;
    Image depth_sparse = Image::Create(w, h, 1, PixelType::U16, true);
    uint32_t expected_valid = 0;
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        if (((x * 3 + y * 5) % 7) != 0 && !(y >= 20 && y < 30)) {
          depth_sparse.At<uint16_t>(y, x) = uint16_t(1311 + ((x * 41 + y * 97) % 64000));
          ++expected_valid;
        }
      }
    }
    const fs::path dp = tmp.path / "sparse.gsd";
    WriteSupervisionDepthGsd(dp, depth_sparse);
    const SupervisionMapHeader probed = ProbeSupervisionMap(dp);
    Require(probed.width == uint32_t(w) && probed.height == uint32_t(h) &&
                probed.valid_pixels == expected_valid &&
                probed.format == SupervisionMapFormat::DepthU16,
            "GSD probe header mismatch");
    SupervisionMapHeader hdr;
    const Image back = ReadSupervisionDepthGsd(dp, &hdr);
    Require(back.width == w && back.height == h && back.type == PixelType::U16 &&
                back.channels == 1 && back.bytes == depth_sparse.bytes &&
                hdr.valid_pixels == expected_valid,
            "GSD sparse depth roundtrip mismatch");

    // All-zero frame (allowed by honest frame gate).
    Image depth_zero = Image::Create(w, h, 1, PixelType::U16, true);
    const fs::path zp = tmp.path / "zero.gsd";
    WriteSupervisionDepthGsd(zp, depth_zero);
    const Image zero_back = ReadSupervisionDepthGsd(zp, &hdr);
    Require(hdr.valid_pixels == 0 && zero_back.bytes == depth_zero.bytes,
            "GSD all-zero depth roundtrip mismatch");

    // Dense 100%-valid frame (exercises full ~0ULL word fast path).
    Image depth_dense = Image::Create(128, 64, 1, PixelType::U16, false);
    for (size_t i = 0; i < depth_dense.Pixels(); ++i)
      depth_dense.Data<uint16_t>()[i] = uint16_t(2000 + (i % 60000));
    const auto dense_bytes = EncodeSupervisionDepthGsd(depth_dense);
    const Image dense_back = DecodeSupervisionDepthGsd(dense_bytes.data(), dense_bytes.size(), &hdr);
    Require(hdr.valid_pixels == depth_dense.Pixels() && dense_back.bytes == depth_dense.bytes,
            "GSD dense depth roundtrip mismatch");
  }

  // 3) GSN NormalOct16 roundtrip + tamper/corruption rejection.
  {
    const int w = 73, h = 51;
    Image norm = Image::Create(w, h, 2, PixelType::U8, false);
    std::memset(norm.bytes.data(), kNormalOct16Invalid, norm.bytes.size());
    uint32_t expected_valid = 0;
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        if ((x + y) % 3 != 0) {
          uint8_t* uv = &norm.At<uint8_t>(y, x, 0);
          uv[0] = uint8_t((x * 13 + y * 7) % 255);
          uv[1] = uint8_t((x * 5 + y * 19) % 255);
          ++expected_valid;
        }
      }
    }
    const fs::path np = tmp.path / "norm.gsn";
    WriteSupervisionNormalGsn(np, norm);
    SupervisionMapHeader hdr;
    const Image back = ReadSupervisionNormalGsn(np, &hdr);
    Require(back.width == w && back.height == h && back.channels == 2 &&
                back.type == PixelType::U8 && hdr.valid_pixels == expected_valid &&
                back.bytes == norm.bytes,
            "GSN normal roundtrip mismatch");

    // Cross-format rejection (reading GSN as GSD must throw).
    bool threw_cross = false;
    try {
      (void)ReadSupervisionDepthGsd(np);
    } catch (const std::runtime_error&) {
      threw_cross = true;
    }
    Require(threw_cross, "DecodeSupervisionDepthGsd must reject NormalOct16 GSN file");

    // Payload tamper rejection (Zstd content checksum must catch flipped byte).
    auto bytes = EncodeSupervisionNormalGsn(norm);
    bytes.back() ^= 0x5Au;
    bool threw_tamper = false;
    try {
      (void)DecodeSupervisionNormalGsn(bytes.data(), bytes.size());
    } catch (const std::runtime_error&) {
      threw_tamper = true;
    }
    Require(threw_tamper, "Corrupted ZSTD payload must throw via checksum/frame check");

    // Truncated header rejection.
    bool threw_trunc = false;
    try {
      (void)DecodeSupervisionNormalGsn(bytes.data(), 12);
    } catch (const std::runtime_error&) {
      threw_trunc = true;
    }
    Require(threw_trunc, "Truncated GSSUP01 buffer must throw");

    // Half-invalid Oct16 pixel must throw on encode.
    Image bad_half = norm;
    bad_half.At<uint8_t>(0, 0, 0) = kNormalOct16Invalid;
    bad_half.At<uint8_t>(0, 0, 1) = 127;
    bool threw_half = false;
    try {
      (void)EncodeSupervisionNormalGsn(bad_half);
    } catch (const std::runtime_error&) {
      threw_half = true;
    }
    Require(threw_half, "EncodeSupervisionNormalGsn must reject half-invalid Oct16 pixel");

    // All-invalid GSN (valid_pixels == 0) and 100%-valid GSN (~0ULL fast path).
    Image norm_empty = Image::Create(w, h, 2, PixelType::U8, false);
    std::memset(norm_empty.bytes.data(), kNormalOct16Invalid, norm_empty.bytes.size());
    const auto empty_bytes = EncodeSupervisionNormalGsn(norm_empty);
    const Image empty_back = DecodeSupervisionNormalGsn(empty_bytes.data(), empty_bytes.size(), &hdr);
    Require(hdr.valid_pixels == 0 && empty_back.bytes == norm_empty.bytes,
            "GSN all-invalid normal roundtrip mismatch");

    Image norm_full = Image::Create(128, 64, 2, PixelType::U8, false);
    for (size_t i = 0; i < norm_full.Pixels(); ++i) {
      norm_full.Data<uint8_t>()[2u * i] = uint8_t(i % 255u);
      norm_full.Data<uint8_t>()[2u * i + 1u] = uint8_t((i * 7u) % 255u);
    }
    const auto full_bytes = EncodeSupervisionNormalGsn(norm_full);
    const Image full_back = DecodeSupervisionNormalGsn(full_bytes.data(), full_bytes.size(), &hdr);
    Require(hdr.valid_pixels == norm_full.Pixels() && full_back.bytes == norm_full.bytes,
            "GSN 100%-valid normal roundtrip mismatch");
  }
}

void TestInitShardsExportVerifyAndCorruptionChecks() {
  TempDirGuard tmp("init_shards");
  const Eigen::Vector3d origin(0.0, 0.0, 0.0);
  const Eigen::Vector3d scale(0.001, 0.001, 0.001);
  auto to_raw = [&](const Eigen::Vector3d& w) -> std::array<int32_t, 3> {
    return {int32_t(std::llround((w.x() - origin.x()) / scale.x())),
            int32_t(std::llround((w.y() - origin.y()) / scale.y())),
            int32_t(std::llround((w.z() - origin.z()) / scale.z()))};
  };

  // Create points spanning 4 distinct 2.0 m XY tiles ([-2, 2) x [-2, 2)) at Z=3.0 m.
  std::vector<LasPoint> records;
  for (int iy = -10; iy < 10; ++iy) {
    for (int ix = -10; ix < 10; ++ix) {
      const double x = (ix + 0.5) * 0.20;
      const double y = (iy + 0.5) * 0.20;
      for (int s = 0; s < 3; ++s) {
        LasPoint p{};
        p.raw = to_raw(Eigen::Vector3d(x + 0.01 * (s - 1), y + 0.01 * (s - 1), 3.0 + 0.05 * (ix & 3)));
        p.classification = 2;
        p.rgb = {uint16_t(10000 + (ix + 10) * 1000), uint16_t(20000 + (iy + 10) * 1000), 40000};
        records.push_back(p);
      }
    }
  }
  const fs::path las_path = tmp.path / "scene.las";
  WriteSyntheticLas12Format2(las_path, origin, scale, records);
  const LasHeader hdr = ReadLasHeader(las_path);

  Reconstruction model;
  model.cameras[0] = MakeFisheyeCamera(0);
  model.cameras[1] = MakeFisheyeCamera(1);
  model.images.resize(1);
  model.images[0].camera = 0;
  model.images[0].registered = true;
  model.images[0].pose = Pose{};

  // Cap PLY to 150 points (< 400 reference voxels) so init_shards auto-triggers with ALL 400 voxels.
  const fs::path ply_path = tmp.path / "points3D.ply";
  const fs::path shards_dir = tmp.path / "init_shards";
  const Json rep = ExportLasPly(
      las_path, hdr, ply_path, 0.20, &model,
      [](uint64_t) -> uint64_t { return 150ULL; }, {}, nullptr, 2, nullptr, {},
      shards_dir, 2.0, false);

  Require(rep.at("points").get<uint64_t>() == 150ULL,
          "Capped PLY must obey global cap");
  const uint64_t ref_voxels = rep.at("voxel_points_before_cap").get<uint64_t>();
  Require(ref_voxels == 400ULL, "Expected 400 reference coarse voxels");
  Require(rep.contains("init_shards") && rep.at("init_shards").is_object(),
          "ExportLasPly must emit init_shards when ref_voxel_vertices > cap");
  Require(rep.at("init_shards").at("points").get<uint64_t>() == ref_voxels,
          "init_shards must preserve all reference coarse voxels");
  Require(rep.at("init_shards").at("tiles").get<size_t>() == 4u,
          "Expected 4 spatial tiles for [-2,2)x[-2,2) at 2.0m tile size");

  const InitShardIndex verified = VerifyInitShards(shards_dir);
  Require(verified.total_points == ref_voxels && verified.tiles.size() == 4u &&
              std::abs(verified.tile_size_m - 2.0) < 1e-9,
          "VerifyInitShards metadata mismatch");
  for (const auto& t : verified.tiles) {
    Require(t.point_count == 100ULL && t.z_max >= t.z_min,
            "Each 2.0m quadrant tile should contain 100 voxels with valid Z bounds");
  }

  // Tamper checksum in index.bin -> must fail verification.
  const fs::path index_path = shards_dir / "index.bin";
  std::vector<uint8_t> raw;
  {
    std::ifstream in(index_path, std::ios::binary);
    raw.assign(std::istreambuf_iterator<char>(in), {});
  }
  auto tampered = raw;
  tampered[12] ^= 0xFFu;
  {
    std::ofstream out(index_path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(tampered.data()),
              static_cast<std::streamsize>(tampered.size()));
  }
  InitShardIndex bad_idx;
  std::string err;
  Require(!TryReadInitShardIndex(index_path, bad_idx, err),
          "Corrupted init_shards index checksum must be rejected");
  // Restore index and truncate one tile -> VerifyInitShards must throw.
  {
    std::ofstream out(index_path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(raw.data()),
              static_cast<std::streamsize>(raw.size()));
  }
  const fs::path tile0 =
      shards_dir / InitShardTileFilename(verified.tiles[0].gx, verified.tiles[0].gy);
  fs::resize_file(tile0, fs::file_size(tile0) - 5u);
  bool threw_trunc = false;
  try {
    (void)VerifyInitShards(shards_dir);
  } catch (const std::runtime_error&) {
    threw_trunc = true;
  }
  Require(threw_trunc, "Truncated init_shard tile must throw in VerifyInitShards");

  // Truncated index.bin (< 92 bytes) must be rejected cleanly.
  const fs::path short_index = tmp.path / "short_index.bin";
  {
    std::ofstream out(short_index, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(raw.data()), 91);
  }
  Require(!TryReadInitShardIndex(short_index, bad_idx, err),
          "Index shorter than 92 bytes must be rejected");

  // Duplicate (gx, gy) tile entries in index.bin must be rejected (even with valid checksum).
  {
    std::vector<uint8_t> dup_buf;
    dup_buf.insert(dup_buf.end(), InitShardIndex::kMagic.begin(), InitShardIndex::kMagic.end());
    const uint32_t ver = InitShardIndex::kVersion;
    const uint32_t flags = 0u;
    const double ts = 2.0;
    const std::array<double, 3> wmin{0.0, 0.0, 0.0};
    const std::array<double, 3> wmax{2.0, 2.0, 3.0};
    const uint64_t tot = 20u;
    const uint32_t cnt = 2u;
    detail::AppendPodLe(dup_buf, ver);
    detail::AppendPodLe(dup_buf, flags);
    detail::AppendPodLe(dup_buf, ts);
    for (double v : wmin) detail::AppendPodLe(dup_buf, v);
    for (double v : wmax) detail::AppendPodLe(dup_buf, v);
    detail::AppendPodLe(dup_buf, tot);
    detail::AppendPodLe(dup_buf, cnt);
    for (int k = 0; k < 2; ++k) {
      const int32_t gx = 1, gy = -2;
      const float z0 = 0.0f, z1 = 3.0f;
      const uint64_t pts = 10u;
      detail::AppendPodLe(dup_buf, gx);
      detail::AppendPodLe(dup_buf, gy);
      detail::AppendPodLe(dup_buf, z0);
      detail::AppendPodLe(dup_buf, z1);
      detail::AppendPodLe(dup_buf, pts);
    }
    const uint64_t h = detail::SceneBundleFnv1a64(dup_buf.data(), dup_buf.size());
    detail::AppendPodLe(dup_buf, h);
    const fs::path dup_index = tmp.path / "dup_index.bin";
    {
      std::ofstream out(dup_index, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(dup_buf.data()),
                static_cast<std::streamsize>(dup_buf.size()));
    }
    Require(!TryReadInitShardIndex(dup_index, bad_idx, err),
            "Duplicate (gx, gy) tile entries in init_shards index must be rejected");
  }
}

void TestDiffuseRecolorGpuCpuRollingShutterAndPagedParity() {
  TempDirGuard tmp("diffuse_gpu_parity");
  Reconstruction model;
  model.cameras[0] = MakeFisheyeCamera(0);
  model.cameras[1] = MakeFisheyeCamera(1);

  // Three spatially disjoint clusters across 50 m tiles (22 total views):
  // - Cluster A (x~0, z=4): 12 front views (including near-collinear clusters) + 4 back views
  //   -> exercises Phase 1 (top-8), Phase 2 (20x20 octahedral DirMask), Phase 3 (seen_mask fill),
  //      and Phase 5 opposing-hemisphere split + world normal filtering.
  // - Cluster B (x~65, z=5): 2 consistent views -> exercises two-view blend & LRU paging.
  // - Cluster C (x~140, z=32): 4 Tier-2 views at 32 m -> exercises Phase 4 Tier-2 & t2_slots.
  constexpr uint32_t kNumViews = 22u;
  model.images.resize(kNumViews);
  ShutterMotion motion;
  motion.axis = 1;
  motion.readout = {0.025, 0.025};
  motion.rotation.assign(kNumViews, Eigen::Vector3d::Zero());
  motion.velocity.assign(kNumViews, Eigen::Vector3d::Zero());

  auto set_cam = [&](uint32_t id, uint32_t cam_id, const Eigen::Vector3d& center,
                     const Eigen::Matrix3d& rot, const Eigen::Vector3d& w_rot,
                     const Eigen::Vector3d& vel) {
    model.images[id].camera = cam_id;
    model.images[id].registered = true;
    const Eigen::Quaterniond q(rot);
    model.images[id].pose.Set(q, -(rot * center));
    motion.rotation[id] = w_rot;
    motion.velocity[id] = vel;
  };

  const Eigen::Matrix3d rot_front = Eigen::Matrix3d::Identity();
  // 12 front cameras (ids 0..11): 6 close + 6 slightly farther / collinear so Phase 2 skips some
  // and Phase 3 fills remaining slots up to 12.
  for (uint32_t i = 0; i < 12u; ++i) {
    const double ox = -0.8 + 0.25 * double(i % 6);
    const double oy = (i < 6u) ? -0.15 : 0.15;
    const double oz = (i < 6u) ? 0.0 : -0.35;
    set_cam(i, i % 2u, Eigen::Vector3d(ox, oy, oz), rot_front,
            Eigen::Vector3d(0.012 * (double(i % 5) - 2.0), -0.008, 0.006),
            Eigen::Vector3d(0.6, -0.25, 0.15));
  }
  // 4 back cameras (ids 12..15) looking -Z from z=8.0 at the same thin wall z=4.0.
  Eigen::Matrix3d rot_back;
  rot_back << -1, 0, 0, 0, 1, 0, 0, 0, -1;
  for (uint32_t i = 0; i < 4u; ++i) {
    const double ox = -0.45 + 0.30 * double(i);
    set_cam(12u + i, i % 2u, Eigen::Vector3d(ox, 0.05, 8.0), rot_back,
            Eigen::Vector3d(-0.01, 0.012, 0.005), Eigen::Vector3d(-0.5, 0.2, 0.1));
  }
  // 2 Cluster B cameras (ids 16..17) near x=65.0 looking +Z at wall z=5.0.
  set_cam(16u, 0u, Eigen::Vector3d(64.8, 0.0, 0.0), rot_front, Eigen::Vector3d(0.01, 0.0, 0.0),
          Eigen::Vector3d(0.4, 0.0, 0.0));
  set_cam(17u, 1u, Eigen::Vector3d(65.2, 0.0, 0.0), rot_front, Eigen::Vector3d(-0.01, 0.0, 0.0),
          Eigen::Vector3d(0.4, 0.0, 0.0));
  // 4 Cluster C Tier-2 cameras (ids 18..21) near x=140.0, z=0.0 looking +Z at wall z=32.0 (32 m).
  for (uint32_t i = 0; i < 4u; ++i) {
    const double ox = 138.5 + 1.0 * double(i);
    const double oy = (i % 2 == 0) ? -0.5 : 0.5;
    set_cam(18u + i, i % 2u, Eigen::Vector3d(ox, oy, 0.0), rot_front,
            Eigen::Vector3d(0.005, -0.005, 0.0), Eigen::Vector3d(0.3, 0.1, 0.0));
  }

  // Heterogeneous lens grid sizes to verify packed pixel_offset and slot_stride_px_ paging.
  std::array<PhotometricCamGrid, 2> grids{};
  grids[0].width = 64;
  grids[0].height = 64;
  grids[1].width = 56;
  grids[1].height = 48;
  for (int c = 0; c < 2; ++c) {
    grids[c].scale_x = double(grids[c].width) / double(model.cameras[c].width);
    grids[c].scale_y = double(grids[c].height) / double(model.cameras[c].height);
  }

  auto build_views = [&](const ShutterMotion& mot, const fs::path& out_path) {
    std::vector<DiffuseViewRecord> views;
    views.reserve(kNumViews);
    for (uint32_t id = 0; id < kNumViews; ++id) {
      const uint32_t cid = model.images[id].camera;
      const Camera& cam = model.cameras[cid];
      const int gw = grids[cid].width;
      const int gh = grids[cid].height;
      const auto& pose = model.images[id].pose;
      const Eigen::Matrix3d rot = pose.Rotation().toRotationMatrix();
      const Eigen::Vector3d center = pose.Center();

      DiffuseViewRecord rec;
      rec.image_id = id;
      rec.camera_id = cid;
      rec.depth_mm = Image::Create(gw, gh, 1, PixelType::U16, false);
      rec.diffuse_weight = Image::Create(gw, gh, 1, PixelType::U8, false);
      rec.srgb_cal = Image::Create(gw, gh, 3, PixelType::U8, false);

      const double plane_z = (id < 16u) ? 4.0 : (id < 18u ? 5.0 : 32.0);
      const std::array<uint8_t, 3> color =
          (id < 12u) ? std::array<uint8_t, 3>{uint8_t(42 + (id % 3) * 2), uint8_t(162 + (id % 3)),
                                              76}
          : (id < 16u) ? std::array<uint8_t, 3>{220, 40, 40}
          : (id < 18u) ? std::array<uint8_t, 3>{uint8_t(90 + (id - 16u) * 2), 120, 210}
                       : std::array<uint8_t, 3>{uint8_t(180 + (id - 18u)), 145, 60};

      for (int y = 0; y < gh; ++y) {
        const double py = (double(y) + 0.5) / grids[cid].scale_y;
        for (int x = 0; x < gw; ++x) {
          const double px = (double(x) + 0.5) / grids[cid].scale_x;
          rec.depth_mm.At<uint16_t>(y, x) = 0u;
          rec.diffuse_weight.At<uint8_t>(y, x) = 0u;
          uint8_t* rgb = &rec.srgb_cal.At<uint8_t>(y, x, 0);
          rgb[0] = color[0];
          rgb[1] = color[1];
          rgb[2] = color[2];

          Eigen::Vector3d ray_cam;
          try {
            ray_cam = cam.Ray({px, py});
          } catch (...) {
            continue;
          }
          if (!ray_cam.allFinite() || ray_cam.z() <= 0.1)
            continue;
          const double s = mot.Fraction(cam, {px, py});
          const Eigen::Matrix3d r_rs = RodriguesMatrix(-s * mot.rotation[id]);
          const Eigen::Vector3d ray_ref = r_rs * ray_cam;
          const Eigen::Vector3d ray_world = rot.transpose() * ray_ref;
          const Eigen::Vector3d origin_world =
              center + rot.transpose() * (s * mot.readout[cid] * mot.velocity[id]);
          if (std::abs(ray_world.z()) < 1e-6)
            continue;
          const double t = (plane_z - origin_world.z()) / ray_world.z();
          if (t <= 0.3 || t >= 60.0)
            continue;
          rec.depth_mm.At<uint16_t>(y, x) =
              static_cast<uint16_t>(std::clamp(int(std::lround(t * 1000.0)), 1, 65535));
          rec.diffuse_weight.At<uint8_t>(y, x) = 255u;
        }
      }
      views.push_back(std::move(rec));
    }
    WriteDiffuseViewsArchive(out_path, grids, views);
  };

  const fs::path views_path = tmp.path / "diffuse_views.bin";
  build_views(motion, views_path);

  struct TestPt {
    float x, y, z;
    uint8_t r, g, b;
  };
  std::vector<TestPt> pts;
  for (int iy = -4; iy <= 4; ++iy) {
    for (int ix = -4; ix <= 4; ++ix) {
      pts.push_back({0.16f * float(ix), 0.16f * float(iy), 4.0f, 11, 22, 33});
      pts.push_back({65.0f + 0.16f * float(ix), 0.16f * float(iy), 5.0f, 44, 55, 66});
      pts.push_back({140.0f + 0.50f * float(ix), 0.50f * float(iy), 32.0f, 77, 66, 55});
    }
  }
  const size_t idx_far = pts.size();
  pts.push_back({300.0f, 300.0f, 10.0f, 99, 88, 77});
  const size_t idx_huge = pts.size();
  pts.push_back({1e20f, -1e20f, 0.0f, 21, 43, 65});

  auto make_ply_buf = [&]() {
    std::vector<uint8_t> buf(pts.size() * 27u, 0u);
    for (size_t i = 0; i < pts.size(); ++i) {
      const float xyz[3] = {pts[i].x, pts[i].y, pts[i].z};
      std::memcpy(buf.data() + i * 27u, xyz, 12u);
      buf[i * 27u + 24u] = pts[i].r;
      buf[i * 27u + 25u] = pts[i].g;
      buf[i * 27u + 26u] = pts[i].b;
    }
    return buf;
  };

  auto write_raw_ply = [&](const fs::path& p, const std::vector<uint8_t>& buf) {
    const std::string header =
        "ply\nformat binary_little_endian 1.0\nelement vertex " + std::to_string(pts.size()) +
        "\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty "
        "float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\nproperty uchar "
        "blue\nend_header\n";
    std::ofstream out(p, std::ios::binary);
    out.write(header.data(), std::streamsize(header.size()));
    out.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
    Require(bool(out), "Failed writing raw synthetic PLY");
  };

  auto make_shards = [&](const fs::path& dir) {
    fs::create_directories(dir);
    InitShardIndex idx;
    idx.tile_size_m = 50.0;
    // Shards only store bounded finite coordinates (exclude idx_huge for clean tile index).
    std::map<std::pair<int32_t, int32_t>, std::vector<TestPt>> buckets;
    uint64_t finite_total = 0;
    for (size_t i = 0; i < idx_huge; ++i) {
      const auto& p = pts[i];
      const int32_t gx = int32_t(std::floor(double(p.x) / 50.0));
      const int32_t gy = int32_t(std::floor(double(p.y) / 50.0));
      buckets[{gx, gy}].push_back(p);
      ++finite_total;
    }
    idx.total_points = finite_total;
    idx.world_min = {-1.0, -1.0, 4.0};
    idx.world_max = {300.0, 300.0, 32.0};
    for (const auto& [coord, vec] : buckets) {
      InitShardTileMeta tm{};
      tm.gx = coord.first;
      tm.gy = coord.second;
      tm.z_min = 1e9f;
      tm.z_max = -1e9f;
      tm.point_count = vec.size();
      std::ofstream out(dir / InitShardTileFilename(tm.gx, tm.gy), std::ios::binary);
      for (const auto& p : vec) {
        tm.z_min = std::min(tm.z_min, p.z);
        tm.z_max = std::max(tm.z_max, p.z);
        uint8_t rec[15]{};
        const float xyz[3] = {p.x, p.y, p.z};
        std::memcpy(rec, xyz, 12u);
        rec[12] = p.r;
        rec[13] = p.g;
        rec[14] = p.b;
        out.write(reinterpret_cast<const char*>(rec), 15);
      }
      idx.tiles.push_back(tm);
    }
    WriteInitShardIndex(dir / "index.bin", idx);
  };

  auto read_shard_rgb = [](const fs::path& dir) {
    const InitShardIndex idx = VerifyInitShards(dir);
    Require((idx.flags & InitShardIndex::kFlagDiffuseRecolored) != 0u,
            "InitShardIndex kFlagDiffuseRecolored must be set after recoloring");
    std::vector<uint8_t> rgb;
    for (const auto& t : idx.tiles) {
      std::ifstream in(dir / InitShardTileFilename(t.gx, t.gy), std::ios::binary);
      std::vector<uint8_t> raw(size_t(t.point_count) * 15u);
      in.read(reinterpret_cast<char*>(raw.data()), std::streamsize(raw.size()));
      Require(bool(in), "Failed reading recolored shard tile");
      for (uint64_t i = 0; i < t.point_count; ++i) {
        rgb.push_back(raw[size_t(i) * 15u + 12u]);
        rgb.push_back(raw[size_t(i) * 15u + 13u]);
        rgb.push_back(raw[size_t(i) * 15u + 14u]);
      }
    }
    return rgb;
  };

  // 1) CPU reference run
  std::vector<uint8_t> cpu_buf = make_ply_buf();
  const fs::path cpu_shards = tmp.path / "shards_cpu";
  make_shards(cpu_shards);
  DiffuseRecolorer cpu_rec(model, &motion, views_path, 4, 0, /*force_cpu=*/true);
  const Json cpu_ply_rep = cpu_rec.RecolorPlyBuffer(cpu_buf, pts.size(), tmp.path / "cpu.ply");
  const Json cpu_sh_rep = cpu_rec.RecolorInitShards(cpu_shards);
  const std::vector<uint8_t> cpu_sh_rgb = read_shard_rgb(cpu_shards);

  // Expect Cluster A (81 pts) + Cluster B (81 pts, two-view) + Cluster C (81 pts, Tier-2) = 243 recolored.
  Require(cpu_ply_rep.at("recolored_points").get<uint64_t>() == 243u,
          "Expected all 3 clusters (Tier-1, two-view, Tier-2) to recolor");
  Require(cpu_ply_rep.at("recolored_two_view").get<uint64_t>() == 81u,
          "Expected Cluster B to exercise consistent two-view recoloring");
  Require(cpu_ply_rep.at("fallback_points").get<uint64_t>() == 2u,
          "Expected far and extreme-coord vertices to fall back");
  // Cluster A front (G~162) vs red back (R=220), Cluster C Tier-2 (R~181, G=145, B=60).
  Require(cpu_buf[24u] < 80u && cpu_buf[25u] > 140u,
          "Expected Cluster A opposing-hemisphere split to select front-facing surface color");
  Require(cpu_buf[2u * 27u + 24u] > 160u && cpu_buf[2u * 27u + 26u] < 90u,
          "Expected Cluster C to recolor via Phase 4 Tier-2 (25..50 m) views");

  auto check_fallbacks_preserved = [&](const std::vector<uint8_t>& buf, const char* tag) {
    auto eq = [&](size_t idx, uint8_t r, uint8_t g, uint8_t b) {
      return buf[idx * 27u + 24u] == r && buf[idx * 27u + 25u] == g && buf[idx * 27u + 26u] == b;
    };
    Require(eq(idx_far, 99, 88, 77), std::string("Far fallback RGB altered in ") + tag);
    Require(eq(idx_huge, 21, 43, 65), std::string("Extreme-coord vertex RGB altered in ") + tag);
  };
  check_fallbacks_preserved(cpu_buf, "cpu");

  // Verify NaN vertices neither crash nor get overwritten, and VerifyInitializationPly cleans up
  // the temporary .recolor.pending file on rejection.
  for (const bool nan_cpu : {true, false}) {
    std::vector<uint8_t> nan_buf(2u * 27u, 0u);
    const float good_xyz[3] = {0.0f, 0.0f, 4.0f};
    const float nan_xyz[3] = {std::numeric_limits<float>::quiet_NaN(), 1.0f, 4.0f};
    std::memcpy(nan_buf.data(), good_xyz, 12u);
    nan_buf[24u] = 11;
    nan_buf[25u] = 22;
    nan_buf[26u] = 33;
    std::memcpy(nan_buf.data() + 27u, nan_xyz, 12u);
    nan_buf[27u + 24u] = 12;
    nan_buf[27u + 25u] = 34;
    nan_buf[27u + 26u] = 56;
    const fs::path nan_ply = tmp.path / (nan_cpu ? "nan_cpu.ply" : "nan_gpu.ply");
    fs::path nan_pending = nan_ply;
    nan_pending += ".recolor.pending";
    bool threw = false;
    try {
      DiffuseRecolorer(model, &motion, views_path, 4, 0, nan_cpu)
          .RecolorPlyBuffer(nan_buf, 2u, nan_ply);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    Require(threw, "NaN vertex PLY must be rejected by VerifyInitializationPly");
    Require(!fs::exists(nan_ply) && !fs::exists(nan_pending),
            "Rejected NaN PLY must clean up temporary .recolor.pending file");
    Require(nan_buf[27u + 24u] == 12 && nan_buf[27u + 25u] == 34 && nan_buf[27u + 26u] == 56,
            "NaN vertex RGB must remain untouched during recoloring");
    Require(nan_buf[24u] < 80u && nan_buf[25u] > 140u,
            "Valid sibling vertex alongside NaN must still recolor normally");
  }

  // 2) GPU full-resident (22 views + host RAM release),
  // 3) GPU LRU paged (16 slots < 22 views -> cross-tile eviction while all 3 clusters run on GPU),
  // 4) GPU sub-cell overflow -> aggregated CPU fallback for Cluster A (6 slots < 16 views) + GPU for B & C.
  const std::array<std::pair<const char*, uint32_t>, 3> modes = {
      {{"gpu_full", 0u}, {"gpu_paged_16", 16u}, {"gpu_fallback_6", 6u}}};
  for (const auto& [tag, max_slots] : modes) {
    std::vector<uint8_t> buf = make_ply_buf();
    const fs::path sh_dir = tmp.path / (std::string("shards_") + tag);
    make_shards(sh_dir);
    DiffuseRecolorer rec(model, &motion, views_path, 4, max_slots, /*force_cpu=*/false);
    const fs::path out_ply = tmp.path / (std::string(tag) + ".ply");
    const Json ply_rep = rec.RecolorPlyBuffer(buf, pts.size(), out_ply);
    const Json sh_rep = rec.RecolorInitShards(sh_dir);
    const std::vector<uint8_t> sh_rgb = read_shard_rgb(sh_dir);

    check_fallbacks_preserved(buf, tag);
    Require(ply_rep.at("recolored_points") == cpu_ply_rep.at("recolored_points") &&
                ply_rep.at("recolored_two_view") == cpu_ply_rep.at("recolored_two_view") &&
                ply_rep.at("fallback_points") == cpu_ply_rep.at("fallback_points"),
            std::string("PLY summary mismatch vs CPU reference for mode ") + tag);
    Require(sh_rep.at("recolored_points") == cpu_sh_rep.at("recolored_points") &&
                sh_rep.at("recolored_two_view") == cpu_sh_rep.at("recolored_two_view"),
            std::string("InitShards summary mismatch vs CPU reference for mode ") + tag);

    int max_ply_diff = 0;
    for (size_t i = 0; i < pts.size(); ++i) {
      for (size_t c = 0; c < 3u; ++c) {
        max_ply_diff = std::max(
            max_ply_diff,
            std::abs(int(buf[i * 27u + 24u + c]) - int(cpu_buf[i * 27u + 24u + c])));
      }
    }
    Require(max_ply_diff <= 2,
            std::string("PLY RGB diff vs CPU exceeded 2 LSB for mode ") + tag + ": " +
                std::to_string(max_ply_diff));

    int max_sh_diff = 0;
    Require(sh_rgb.size() == cpu_sh_rgb.size(), "Shard RGB byte count mismatch");
    for (size_t i = 0; i < sh_rgb.size(); ++i)
      max_sh_diff = std::max(max_sh_diff, std::abs(int(sh_rgb[i]) - int(cpu_sh_rgb[i])));
    Require(max_sh_diff <= 2,
            std::string("InitShards RGB diff vs CPU exceeded 2 LSB for mode ") + tag + ": " +
                std::to_string(max_sh_diff));

    // Also verify RecolorPlyFile matches RecolorPlyBuffer byte-for-byte on full-resident mode.
    if (max_slots == 0u) {
      const fs::path file_ply = tmp.path / "gpu_file.ply";
      write_raw_ply(file_ply, make_ply_buf());
      const Json file_rep = rec.RecolorPlyFile(file_ply);
      Require(file_rep.at("recolored_points") == ply_rep.at("recolored_points"),
              "RecolorPlyFile recolored count mismatch vs RecolorPlyBuffer");
      std::ifstream in_a(out_ply, std::ios::binary), in_b(file_ply, std::ios::binary);
      std::vector<uint8_t> ba((std::istreambuf_iterator<char>(in_a)), {});
      std::vector<uint8_t> bb((std::istreambuf_iterator<char>(in_b)), {});
      Require(ba == bb, "RecolorPlyFile output must match RecolorPlyBuffer byte-for-byte");
    }
  }

  // 5) Column rolling-shutter axis (rs_axis == 0) parity check.
  ShutterMotion col_motion = motion;
  col_motion.axis = 0;
  const fs::path col_views_path = tmp.path / "diffuse_views_col.bin";
  build_views(col_motion, col_views_path);
  std::vector<uint8_t> col_cpu = make_ply_buf();
  std::vector<uint8_t> col_gpu = make_ply_buf();
  DiffuseRecolorer(model, &col_motion, col_views_path, 4, 0, true)
      .RecolorPlyBuffer(col_cpu, pts.size(), tmp.path / "col_cpu.ply");
  DiffuseRecolorer(model, &col_motion, col_views_path, 4, 0, false)
      .RecolorPlyBuffer(col_gpu, pts.size(), tmp.path / "col_gpu.ply");
  int max_col_diff = 0;
  for (size_t i = 0; i < pts.size(); ++i)
    for (size_t c = 0; c < 3u; ++c)
      max_col_diff = std::max(
          max_col_diff, std::abs(int(col_gpu[i * 27u + 24u + c]) - int(col_cpu[i * 27u + 24u + c])));
  Require(max_col_diff <= 2,
          "Column rolling-shutter GPU vs CPU RGB diff exceeded 2 LSB: " +
              std::to_string(max_col_diff));
}

void TestHardwareProfileAdaptiveBudgetsAndResolution() {
  // 1) Synthetic low-spec host: 8 logical / 4 physical, 16 GiB / 10 GiB RAM, 8 GiB / 6 GiB VRAM, 30 SMs.
  {
    HardwareProfile low;
    low.logical_cores = 8;
    low.physical_cores = 4;
    low.total_ram_bytes = 16ULL << 30;
    low.avail_ram_bytes = 10ULL << 30;
    low.gpu_index = 0;
    low.gpu_sm_count = 30;
    low.gpu_sm_arch = 86;
    low.gpu_total_vram_bytes = 8ULL << 30;
    low.gpu_free_vram_bytes = 6ULL << 30;

    Require(low.AutoWorkers() == 8, "Low-spec AutoWorkers expected 8");
    Require(low.AutoBaWorkers() == 4, "Low-spec AutoBaWorkers expected 4");
    Require(low.AutoIoWorkers() == 8, "Low-spec AutoIoWorkers expected 8");
    Require(low.NvJpegStreams() >= 2 && low.NvJpegStreams() <= 4,
            "Low-spec NvJpegStreams expected in [2, 4]");
    Require(low.SkyRefineStreams() >= 2 && low.SkyRefineStreams() <= 4,
            "Low-spec SkyRefineStreams expected in [2, 4]");
    Require(low.PinnedBudgetBytes() == (512ULL << 20),
            "Low-spec (<=32 GiB) PinnedBudgetBytes must cap at 512 MiB");
    Require(low.HostCacheBudgetBytes() >= (2ULL << 30),
            "Low-spec HostCacheBudgetBytes expected >= 2 GiB");
    Require(low.GpuCacheBudgetBytes(1ULL << 30) == uint64_t((5ULL << 30) * 3 / 4),
            "Low-spec GpuCacheBudgetBytes(1 GiB) mismatch");
  }

  // 2) 32 GiB boundary vs 48 GiB intermediate RAM scaling for WDDM pinned budget.
  {
    HardwareProfile ram32;
    ram32.total_ram_bytes = 32ULL << 30;
    Require(ram32.PinnedBudgetBytes() == (512ULL << 20),
            "32 GiB host PinnedBudgetBytes must be 512 MiB");

    HardwareProfile ram48;
    ram48.total_ram_bytes = 48ULL << 30;
    const uint64_t pinned48 = ram48.PinnedBudgetBytes();
    Require(pinned48 > (512ULL << 20) && pinned48 < (2ULL << 30),
            "48 GiB host PinnedBudgetBytes should scale between 512 MiB and 2 GiB");
  }

  // 3) Synthetic high-spec host: 64 logical / 32 physical, 128 GiB / 96 GiB RAM, 32 GiB / 28 GiB VRAM, 170 SMs.
  {
    HardwareProfile high;
    high.logical_cores = 64;
    high.physical_cores = 32;
    high.total_ram_bytes = 128ULL << 30;
    high.avail_ram_bytes = 96ULL << 30;
    high.gpu_index = 0;
    high.gpu_sm_count = 170;
    high.gpu_sm_arch = 120;
    high.gpu_total_vram_bytes = 32ULL << 30;
    high.gpu_free_vram_bytes = 28ULL << 30;

    Require(high.AutoWorkers() == 64, "High-spec AutoWorkers expected 64");
    Require(high.AutoBaWorkers() == 32, "High-spec AutoBaWorkers expected 32");
    Require(high.AutoIoWorkers() == 48, "High-spec AutoIoWorkers expected 48");
    Require(high.NvJpegStreams() >= 8 && high.NvJpegStreams() <= 12,
            "High-spec NvJpegStreams expected in [8, 12]");
    Require(high.SkyRefineStreams() >= 6 && high.SkyRefineStreams() <= 10,
            "High-spec SkyRefineStreams expected in [6, 10]");
    Require(high.PinnedBudgetBytes() == (2ULL << 30),
            "High-spec PinnedBudgetBytes must strictly cap at 2 GiB");
    Require(high.HostCacheBudgetBytes() >= (48ULL << 30),
            "High-spec HostCacheBudgetBytes expected >= 48 GiB");
    Require(high.GpuCacheBudgetBytes(1ULL << 30) == uint64_t((27ULL << 30) * 3 / 4),
            "High-spec GpuCacheBudgetBytes(1 GiB) mismatch");

    Require(ResolveWorkers(0, high) == high.AutoWorkers(),
            "ResolveWorkers(0) must return AutoWorkers()");
    Require(ResolveWorkers(6, high) == 6,
            "ResolveWorkers(6) must preserve explicit positive count");
    Require(ResolveWorkers(200, high) == 128,
            "ResolveWorkers(200) must clamp to 128");
    Require(ResolveBaWorkers(0, high) == high.AutoBaWorkers(),
            "ResolveBaWorkers(0) must return AutoBaWorkers()");
    Require(ResolveBaWorkers(12, high) == 12,
            "ResolveBaWorkers(12) must preserve explicit positive count");
    Require(ResolveBaWorkers(200, high) == 128,
            "ResolveBaWorkers(200) must clamp to 128");
  }

  // 4) Extreme edge inputs: zero cores, zero RAM, reserve_bytes > gpu_free_vram_bytes.
  {
    HardwareProfile zero;
    zero.logical_cores = 0;
    zero.physical_cores = 0;
    zero.total_ram_bytes = 0;
    zero.avail_ram_bytes = 0;
    zero.gpu_sm_count = 0;
    zero.gpu_total_vram_bytes = 0;
    zero.gpu_free_vram_bytes = 0;

    Require(zero.AutoWorkers() >= 1, "Zero-core AutoWorkers must stay >= 1");
    Require(zero.AutoBaWorkers() >= 1, "Zero-core AutoBaWorkers must stay >= 1");
    Require(zero.AutoIoWorkers() >= 1, "Zero-core AutoIoWorkers must stay >= 1");
    Require(zero.NvJpegStreams() >= 2, "Zero-GPU NvJpegStreams must stay >= 2");
    Require(zero.SkyRefineStreams() >= 2, "Zero-GPU SkyRefineStreams must stay >= 2");
    Require(zero.PinnedBudgetBytes() == (512ULL << 20),
            "Zero-RAM PinnedBudgetBytes must stay 512 MiB");
    Require(zero.HostCacheBudgetBytes() == (2ULL << 30),
            "Zero-RAM HostCacheBudgetBytes must enforce 2 GiB floor");
    Require(zero.GpuCacheBudgetBytes(1ULL << 30) == 0,
            "GpuCacheBudgetBytes must return 0 without underflow when reserve > free");
    Require(ResolveWorkers(0, zero) >= 1 && ResolveBaWorkers(0, zero) >= 1,
            "ResolveWorkers/ResolveBaWorkers must never return < 1");
  }

  // 5) Real host probe and JSON serialization.
  {
    const HardwareProfile real = RefreshHardwareProfile();
    Require(real.logical_cores >= 1, "Real host logical_cores must be >= 1");
    Require(real.physical_cores >= 1 && real.physical_cores <= real.logical_cores,
            "Real host physical_cores must be in [1, logical_cores]");
    Require(real.total_ram_bytes > 0, "Real host total_ram_bytes must be > 0");
    Require(real.avail_ram_bytes > 0 && real.avail_ram_bytes <= real.total_ram_bytes,
            "Real host avail_ram_bytes must be in (0, total_ram_bytes]");
    Require(real.gpu_sm_count >= 1 && real.gpu_total_vram_bytes > 0,
            "Real host GPU compute/memory probe failed");

    const unsigned hw_conc = std::thread::hardware_concurrency();
    if (hw_conc > 0) {
      Require(real.logical_cores == static_cast<int>(hw_conc),
              "Real host logical_cores (" + std::to_string(real.logical_cores) +
                  ") must match hardware_concurrency (" + std::to_string(hw_conc) + ")");
    }

    const HardwareProfile active = ActiveHardwareProfile();
    Require(active.total_ram_bytes == real.total_ram_bytes &&
                active.logical_cores == real.logical_cores &&
                active.physical_cores == real.physical_cores,
            "ActiveHardwareProfile must reflect RefreshHardwareProfile");

#ifdef _WIN32
    // Regression test for packed RelationProcessorCore records (48 B vs 80 B union size).
    {
      constexpr size_t kHeaderSize = offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor);
      constexpr size_t kGroupMaskOffset = offsetof(PROCESSOR_RELATIONSHIP, GroupMask);
      constexpr size_t kCoreRecordSize = kHeaderSize + kGroupMaskOffset + sizeof(GROUP_AFFINITY);
      static_assert(kCoreRecordSize < sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX),
                    "Packed core record must be smaller than union sizeof");
      std::vector<uint8_t> buf(16 * kCoreRecordSize, 0u);
      for (int i = 0; i < 16; ++i) {
        auto* rec = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(
            buf.data() + size_t(i) * kCoreRecordSize);
        rec->Relationship = RelationProcessorCore;
        rec->Size = static_cast<DWORD>(kCoreRecordSize);
        rec->Processor.GroupCount = 1;
        rec->Processor.GroupMask[0].Group = 0;
        if (i < 8)
          rec->Processor.GroupMask[0].Mask = KAFFINITY(0x3ULL << (2 * i));
        else
          rec->Processor.GroupMask[0].Mask = KAFFINITY(1ULL << (16 + (i - 8)));
      }
      int parsed_log = 0;
      int parsed_phys = 0;
      Require(ParseWin32ProcessorCoreBuffer(buf.data(), static_cast<uint32_t>(buf.size()),
                                            parsed_log, parsed_phys),
              "ParseWin32ProcessorCoreBuffer failed on valid 16C/24T packed buffer");
      Require(parsed_phys == 16 && parsed_log == 24,
              "Expected 16C/24T from packed buffer, got " + std::to_string(parsed_phys) + "C/" +
                  std::to_string(parsed_log) + "T");
      // Truncated tail record must stop cleanly without reading past len.
      int trunc_log = 0;
      int trunc_phys = 0;
      Require(ParseWin32ProcessorCoreBuffer(
                  buf.data(), static_cast<uint32_t>(buf.size() - 8), trunc_log, trunc_phys),
              "ParseWin32ProcessorCoreBuffer failed on truncated tail buffer");
      Require(trunc_phys == 15 && trunc_log == 23,
              "Truncated tail should yield 15C/23T, got " + std::to_string(trunc_phys) + "C/" +
                  std::to_string(trunc_log) + "T");
    }
#endif

    const Json j = real.ToJson();
    for (const char* key : {"logical_cores", "physical_cores", "total_ram_bytes", "avail_ram_bytes",
                            "gpu_index", "gpu_sm_count", "gpu_sm_arch", "gpu_total_vram_bytes",
                            "gpu_free_vram_bytes", "auto_workers", "auto_ba_workers",
                            "auto_io_workers", "nvjpeg_streams", "sky_refine_streams",
                            "host_cache_budget_bytes", "pinned_budget_bytes"}) {
      Require(j.contains(key), std::string("HardwareProfile::ToJson missing key: ") + key);
    }
  }
}

void TestCoreIoFeatureCacheV2Fp16RoundTripAndV1Reject() {
  TempDirGuard tmp("feature_cache_v2_fp16");

  // 0) Direct Float32ToFloat16 / Float16ToFloat32 edge cases including non-multiple-of-8 tail.
  {
    const std::vector<float> vals = {
        0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.125f, 1e-4f, -1e-4f, 65504.0f, -65504.0f, 0.123456f};
    std::vector<uint16_t> fp16(vals.size(), 0);
    std::vector<float> rt(vals.size(), 0.0f);
    Float32ToFloat16(vals.data(), fp16.data(), vals.size());
    Float16ToFloat32(fp16.data(), rt.data(), fp16.size());
    for (size_t i = 0; i < vals.size(); ++i) {
      Require(std::isfinite(rt[i]), "Float16ToFloat32 output must be finite");
      if (std::abs(vals[i]) >= 1.0f) {
        Require(std::abs(rt[i] - vals[i]) <= std::abs(vals[i]) * 1e-3f + 1e-6f,
                "Float32<->Float16 relative error exceeded 1e-3");
      } else {
        Require(std::abs(rt[i] - vals[i]) < 1e-3f,
                "Float32<->Float16 small-value abs error exceeded 1e-3");
      }
    }
    Require((fp16[1] & 0x8000u) != 0u, "-0.0f must preserve sign bit in FP16");
    Require(fp16[8] == 0x7BFFu && fp16[9] == 0xFBFFu, "65504/-65504 FP16 bit patterns mismatch");
  }

  // 1) Round-trip WriteFeatures -> ReadFeatures & ReadFeaturesCompactFp16 on normalized 256-D descriptors (n = 512).
  constexpr size_t kN = 512;
  FeatureSet expected;
  expected.image = 19;
  expected.dimension = 256;
  expected.pixels.resize(kN);
  expected.normalized.resize(kN);
  expected.scores.resize(kN);
  expected.descriptors.resize(kN * 256);
  expected.colors.resize(kN);
  for (size_t i = 0; i < kN; ++i) {
    expected.pixels[i] = {float(i) * 3.25f + 100.5f, float(i) * 2.5f + 50.25f};
    expected.normalized[i] = {float(i) / float(kN) * 2.0f - 1.0f,
                              1.0f - float(i) / float(kN) * 2.0f};
    expected.scores[i] = 0.002f * float(i + 1);
    expected.colors[i] = {uint8_t((i * 11) & 255), uint8_t((i * 29) & 255),
                          uint8_t((i * 47) & 255)};
    double norm_sq = 0.0;
    for (size_t d = 0; d < 256; ++d) {
      const double v = std::sin(double(i * 17 + d * 13 + 3)) + 0.5 * std::cos(double(d * 7 - i));
      expected.descriptors[i * 256 + d] = static_cast<float>(v);
      norm_sq += v * v;
    }
    const float inv_norm = static_cast<float>(1.0 / std::sqrt(norm_sq));
    for (size_t d = 0; d < 256; ++d)
      expected.descriptors[i * 256 + d] *= inv_norm;
  }
  for (size_t d = 0; d < 256; ++d)
    expected.retrieval[d] = std::cos(float(d * 5 + 1)) * 0.0625f;

  const fs::path v2_path = tmp.path / "feat_v2.bin";
  WriteFeatures(v2_path, expected);

  constexpr uint64_t kHeaderBytes = 43;
  const uint64_t expected_v2_bytes =
      kHeaderBytes + kN * 20ULL + kN * 256ULL * 2ULL + 256ULL * 4ULL + kN * 3ULL;
  const uint64_t v1_bytes =
      kHeaderBytes + kN * 20ULL + kN * 256ULL * 4ULL + 256ULL * 4ULL + kN * 3ULL;
  const uint64_t actual_bytes = fs::file_size(v2_path);
  Require(actual_bytes == expected_v2_bytes, "v2 feature cache file size mismatch");
  Require(actual_bytes * 100ULL < v1_bytes * 52ULL,
          "v2 feature cache must be ~50% of v1 size");

  const FeatureSet actual = ReadFeatures(v2_path);
  Require(actual.image == expected.image && actual.dimension == expected.dimension,
          "v2 ReadFeatures header mismatch");
  Require(actual.pixels == expected.pixels && actual.normalized == expected.normalized &&
              actual.scores == expected.scores && actual.colors == expected.colors &&
              actual.retrieval == expected.retrieval,
          "v2 ReadFeatures non-descriptor payload mismatch");
  for (size_t i = 0; i < kN; ++i) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t d = 0; d < 256; ++d) {
      const float a = expected.descriptors[i * 256 + d];
      const float b = actual.descriptors[i * 256 + d];
      Require(std::abs(a - b) < 1e-3f, "v2 FP16 descriptor max abs error >= 1e-3");
      dot += double(a) * double(b);
      na += double(a) * double(a);
      nb += double(b) * double(b);
    }
    const double cos_sim = dot / std::sqrt(na * nb);
    Require(cos_sim > 0.99999, "v2 FP16 descriptor cosine similarity <= 0.99999");
  }

  const FeatureCompactFp16 compact = ReadFeaturesCompactFp16(v2_path);
  Require(compact.image == expected.image && compact.dimension == expected.dimension &&
              compact.normalized == expected.normalized &&
              compact.descriptors_fp16.size() == kN * 256,
          "ReadFeaturesCompactFp16 payload mismatch");
  std::vector<float> unpacked(kN * 256);
  Float16ToFloat32(compact.descriptors_fp16.data(), unpacked.data(), unpacked.size());
  Require(unpacked == actual.descriptors,
          "ReadFeaturesCompactFp16 + Float16ToFloat32 must match ReadFeatures descriptors");

  // 2) ReadFeaturePixelsAndColors reads exact pixels & colors on v2 and rejects truncated v2 file.
  {
    const FeaturePixelsAndColors pac = ReadFeaturePixelsAndColors(v2_path);
    Require(pac.image == expected.image && pac.pixels.size() == kN && pac.colors == expected.colors,
            "ReadFeaturePixelsAndColors v2 header/colors mismatch");
    for (size_t i = 0; i < kN; ++i) {
      Require(pac.pixels[i].x() == double(expected.pixels[i][0]) &&
                  pac.pixels[i].y() == double(expected.pixels[i][1]),
              "ReadFeaturePixelsAndColors v2 pixel mismatch");
    }

    const fs::path trunc_path = tmp.path / "feat_v2_trunc.bin";
    fs::copy_file(v2_path, trunc_path);
    fs::resize_file(trunc_path, fs::file_size(trunc_path) - 5);
    bool threw = false;
    try {
      (void)ReadFeaturePixelsAndColors(trunc_path);
    } catch (const std::exception&) {
      threw = true;
    }
    Require(threw, "ReadFeaturePixelsAndColors must reject truncated v2 file");
  }

  // 3) Synthetic v1 file (version = 1 with FP32 descriptors) must throw explicit version error on all readers.
  {
    const fs::path v1_path = tmp.path / "feat_v1.bin";
    {
      BinaryWriter out(v1_path);
      out.String("GEOSUN_FEATURES");
      out.Value(uint32_t(1));
      out.Value(expected.image);
      out.Value(expected.dimension);
      out.Value(uint64_t(kN));
      for (size_t i = 0; i < kN; ++i) {
        out.Value(expected.pixels[i]);
        out.Value(expected.normalized[i]);
        out.Value(expected.scores[i]);
      }
      out.Bytes(expected.descriptors.data(), expected.descriptors.size() * sizeof(float));
      out.Value(expected.retrieval);
      out.Bytes(expected.colors.data(), expected.colors.size() * sizeof(expected.colors[0]));
      out.Commit();
    }
    auto check_v1_reject = [&](auto&& fn, const char* label) {
      bool threw = false;
      std::string msg;
      try {
        fn();
      } catch (const std::exception& e) {
        threw = true;
        msg = e.what();
      }
      Require(threw, std::string(label) + " must reject v1 feature cache");
      Require(msg.find("Unsupported feature cache") != std::string::npos &&
                  msg.find("version") != std::string::npos,
              std::string(label) + " must throw explicit version error, got: " + msg);
    };
    check_v1_reject([&] { (void)ReadFeatures(v1_path); }, "ReadFeatures");
    check_v1_reject([&] { (void)ReadFeaturesCompactFp16(v1_path); }, "ReadFeaturesCompactFp16");
    check_v1_reject([&] { (void)ReadFeaturePixelsAndColors(v1_path); },
                    "ReadFeaturePixelsAndColors");
    check_v1_reject([&] { (void)ReadFeatureRetrieval(v1_path); }, "ReadFeatureRetrieval");
  }

  // 4) Non-finite / FP16-overflow descriptors throw on WriteFeatures; corrupt FP16 NaN/Inf patterns throw on ReadFeatures.
  {
    const std::vector<float> bad_inputs = {
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        65505.0f,
        -65505.0f,
    };
    for (size_t idx = 0; idx < bad_inputs.size(); ++idx) {
      FeatureSet bad = expected;
      bad.descriptors[17] = bad_inputs[idx];
      bool threw = false;
      try {
        WriteFeatures(tmp.path / ("bad_write_" + std::to_string(idx) + ".bin"), bad);
      } catch (const std::exception&) {
        threw = true;
      }
      Require(threw, "WriteFeatures must reject NaN/Inf/overflow descriptor");
    }

    const uint64_t desc_offset = kHeaderBytes + kN * 20ULL;
    for (const uint16_t bad_fp16 : {uint16_t(0x7C00u), uint16_t(0x7E00u), uint16_t(0xFC00u),
                                    uint16_t(0xFE00u)}) {
      const fs::path corrupt_path = tmp.path / ("corrupt_" + std::to_string(bad_fp16) + ".bin");
      fs::copy_file(v2_path, corrupt_path, fs::copy_options::overwrite_existing);
      {
        std::fstream io(corrupt_path, std::ios::binary | std::ios::in | std::ios::out);
        io.seekp(std::streamoff(desc_offset + 19 * sizeof(uint16_t)));
        io.write(reinterpret_cast<const char*>(&bad_fp16), sizeof(bad_fp16));
      }
      bool threw_read = false;
      try {
        (void)ReadFeatures(corrupt_path);
      } catch (const std::exception&) {
        threw_read = true;
      }
      Require(threw_read, "ReadFeatures must reject FP16 NaN/Inf bit pattern");

      bool threw_compact = false;
      try {
        (void)ReadFeaturesCompactFp16(corrupt_path);
      } catch (const std::exception&) {
        threw_compact = true;
      }
      Require(threw_compact, "ReadFeaturesCompactFp16 must reject FP16 NaN/Inf bit pattern");
    }
  }
}

namespace {

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
struct UtJpegErr {
  jpeg_error_mgr mgr;
  std::jmp_buf jmp;
  char msg[JMSG_LENGTH_MAX];
};
#ifdef _MSC_VER
#pragma warning(pop)
#endif

void UtJpegErrExit(j_common_ptr info) {
  auto* e = reinterpret_cast<UtJpegErr*>(info->err);
  (*info->err->format_message)(info, e->msg);
  std::longjmp(e->jmp, 1);
}

struct UtJpegCompState {
  UtJpegErr err{};
  jpeg_compress_struct cinfo{};
  bool created = false;
  unsigned char* buf = nullptr;
  unsigned long buf_size = 0;
  ~UtJpegCompState() {
    if (created)
      jpeg_destroy_compress(&cinfo);
    if (buf)
      std::free(buf);
  }
};

struct UtJpegDecompState {
  UtJpegErr err{};
  jpeg_decompress_struct cinfo{};
  bool created = false;
  ~UtJpegDecompState() {
    if (created)
      jpeg_destroy_decompress(&cinfo);
  }
};

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4611)
#endif
__declspec(noinline) bool UtEncodeJpeg(UtJpegCompState* st, const uint8_t* pixels, int w, int h,
                                       int comps, int quality, const std::array<int, 3>& hs,
                                       const std::array<int, 3>& vs,
                                       const std::vector<JpegAppMarker>& markers) {
  st->cinfo.err = jpeg_std_error(&st->err.mgr);
  st->err.mgr.error_exit = UtJpegErrExit;
  if (setjmp(st->err.jmp))
    return false;
  jpeg_create_compress(&st->cinfo);
  st->created = true;
  jpeg_mem_dest(&st->cinfo, &st->buf, &st->buf_size);
  st->cinfo.image_width = JDIMENSION(w);
  st->cinfo.image_height = JDIMENSION(h);
  st->cinfo.input_components = comps;
  st->cinfo.in_color_space = (comps == 1) ? JCS_GRAYSCALE : JCS_RGB;
  jpeg_set_defaults(&st->cinfo);
  jpeg_set_quality(&st->cinfo, quality, TRUE);
  if (comps == 3 && st->cinfo.comp_info) {
    for (int ci = 0; ci < 3; ++ci) {
      st->cinfo.comp_info[ci].h_samp_factor = hs[size_t(ci)];
      st->cinfo.comp_info[ci].v_samp_factor = vs[size_t(ci)];
    }
  }
  jpeg_start_compress(&st->cinfo, TRUE);
  for (const auto& m : markers) {
    jpeg_write_marker(&st->cinfo, m.marker, m.data.data(), static_cast<unsigned int>(m.data.size()));
  }
  const size_t row_bytes = size_t(w) * size_t(comps);
  while (st->cinfo.next_scanline < st->cinfo.image_height) {
    JSAMPROW row = const_cast<uint8_t*>(pixels + size_t(st->cinfo.next_scanline) * row_bytes);
    jpeg_write_scanlines(&st->cinfo, &row, 1);
  }
  jpeg_finish_compress(&st->cinfo);
  return true;
}

__declspec(noinline) bool UtDecodeJpegRgb(UtJpegDecompState* st, const uint8_t* data, size_t size,
                                          int* out_w, int* out_h, std::vector<uint8_t>* out_rgb) {
  st->cinfo.err = jpeg_std_error(&st->err.mgr);
  st->err.mgr.error_exit = UtJpegErrExit;
  if (setjmp(st->err.jmp))
    return false;
  jpeg_create_decompress(&st->cinfo);
  st->created = true;
  jpeg_mem_src(&st->cinfo, data, static_cast<unsigned long>(size));
  if (jpeg_read_header(&st->cinfo, TRUE) != JPEG_HEADER_OK)
    return false;
  st->cinfo.out_color_space = JCS_RGB;
  jpeg_start_decompress(&st->cinfo);
  *out_w = int(st->cinfo.output_width);
  *out_h = int(st->cinfo.output_height);
  out_rgb->resize(size_t(*out_w) * size_t(*out_h) * 3);
  const size_t row_bytes = size_t(*out_w) * 3;
  while (st->cinfo.output_scanline < st->cinfo.output_height) {
    JSAMPROW row = out_rgb->data() + size_t(st->cinfo.output_scanline) * row_bytes;
    jpeg_read_scanlines(&st->cinfo, &row, 1);
  }
  jpeg_finish_decompress(&st->cinfo);
  return true;
}
#ifdef _MSC_VER
#pragma warning(pop)
#endif

JpegAppMarker MakeExifApp1TestMarker() {
  // ExposureTime = 1/100, FNumber = 28/10 (2.8), ISO = 200.
  std::vector<uint8_t> app1(106, 0);
  std::memcpy(app1.data(), "Exif\0\0", 6);
  uint8_t* t = app1.data() + 6;
  t[0] = 'I';
  t[1] = 'I';
  auto put_u16 = [&](size_t off, uint16_t v) {
    t[off] = uint8_t(v & 0xFFu);
    t[off + 1] = uint8_t((v >> 8) & 0xFFu);
  };
  auto put_u32 = [&](size_t off, uint32_t v) {
    t[off] = uint8_t(v & 0xFFu);
    t[off + 1] = uint8_t((v >> 8) & 0xFFu);
    t[off + 2] = uint8_t((v >> 16) & 0xFFu);
    t[off + 3] = uint8_t((v >> 24) & 0xFFu);
  };
  auto put_entry = [&](size_t off, uint16_t tag, uint16_t type, uint32_t count, uint32_t val) {
    put_u16(off, tag);
    put_u16(off + 2, type);
    put_u32(off + 4, count);
    put_u32(off + 8, val);
  };
  put_u16(2, 42);
  put_u32(4, 8);
  put_u16(8, 2);
  put_entry(10, 0x0112, 3, 1, 1);
  put_entry(22, 0x8769, 4, 1, 38);
  put_u32(34, 0);
  put_u16(38, 3);
  put_entry(40, 0x829A, 5, 1, 80);   // ExposureTime
  put_entry(52, 0x829D, 5, 1, 88);   // FNumber
  put_entry(64, 0x8827, 3, 1, 200);  // ISO = 200
  put_u32(76, 0);
  put_u32(80, 1);
  put_u32(84, 100);
  put_u32(88, 28);
  put_u32(92, 10);
  return JpegAppMarker{0xE1, std::move(app1)};
}

std::pair<double, double> ComputePsnrAndMae(const std::vector<uint8_t>& a,
                                            const std::vector<uint8_t>& b) {
  Require(a.size() == b.size() && !a.empty(), "Image size mismatch for PSNR");
  double mse = 0.0;
  double mae = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = std::abs(double(a[i]) - double(b[i]));
    mae += d;
    mse += d * d;
  }
  mae /= double(a.size());
  mse /= double(a.size());
  const double psnr = (mse <= 1e-12) ? 99.0 : 10.0 * std::log10((255.0 * 255.0) / mse);
  return {psnr, mae};
}

int CountJfifApp0(const std::vector<uint8_t>& jpeg) {
  Require(jpeg.size() >= 4 && jpeg[0] == 0xFF && jpeg[1] == 0xD8, "Invalid JPEG SOI");
  int count = 0;
  size_t pos = 2;
  while (pos < jpeg.size()) {
    Require(jpeg[pos] == 0xFF, "Invalid marker prefix");
    while (pos < jpeg.size() && jpeg[pos] == 0xFF)
      ++pos;
    if (pos >= jpeg.size())
      break;
    const uint8_t m = jpeg[pos++];
    if (m == 0xDA || m == 0xD9)
      break;
    if (m == 0x01 || (m >= 0xD0 && m <= 0xD7))
      continue;
    Require(pos + 2 <= jpeg.size(), "Truncated segment length");
    const size_t seg_len = (size_t(jpeg[pos]) << 8) | size_t(jpeg[pos + 1]);
    Require(seg_len >= 2 && pos + seg_len <= jpeg.size(), "Truncated segment payload");
    if (m == 0xE0 && seg_len >= 7 && std::memcmp(jpeg.data() + pos + 2, "JFIF\0", 5) == 0)
      ++count;
    pos += seg_len;
  }
  return count;
}

std::vector<JpegAppMarker> CollectAllAppAndCom(const std::vector<uint8_t>& jpeg) {
  std::vector<JpegAppMarker> out;
  size_t pos = 2;
  while (pos < jpeg.size()) {
    if (jpeg[pos] != 0xFF)
      break;
    while (pos < jpeg.size() && jpeg[pos] == 0xFF)
      ++pos;
    if (pos >= jpeg.size())
      break;
    const uint8_t m = jpeg[pos++];
    if (m == 0xDA || m == 0xD9)
      break;
    if (m == 0x01 || (m >= 0xD0 && m <= 0xD7))
      continue;
    const size_t seg_len = (size_t(jpeg[pos]) << 8) | size_t(jpeg[pos + 1]);
    const size_t payload_len = seg_len - 2;
    if ((m >= 0xE0 && m <= 0xEF) || m == 0xFE) {
      JpegAppMarker am;
      am.marker = m;
      am.data.assign(jpeg.data() + pos + 2, jpeg.data() + pos + 2 + payload_len);
      out.push_back(std::move(am));
    }
    pos += seg_len;
  }
  return out;
}

void WriteRawBytes(const fs::path& p, const std::vector<uint8_t>& bytes) {
  std::ofstream out(p, std::ios::binary);
  Require(bool(out), "Failed to open output file");
  out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  out.close();
  Require(bool(out), "Failed to write output file");
}

}  // namespace

void TestGpuNvJpegDecodeEncodeFallbackAndMarkerHygiene() {
  TempDirGuard tmp("nvjpeg_codec");
  constexpr int kW = 640;
  constexpr int kH = 480;
  std::vector<uint8_t> src_rgb(size_t(kW) * size_t(kH) * 3);
  for (int y = 0; y < kH; ++y) {
    for (int x = 0; x < kW; ++x) {
      const double u = double(x) / double(kW - 1);
      const double v = double(y) / double(kH - 1);
      const double wave = 0.5 + 0.5 * std::sin(u * 18.0) * std::cos(v * 14.0);
      const size_t off = (size_t(y) * size_t(kW) + size_t(x)) * 3;
      src_rgb[off + 0] = static_cast<uint8_t>(std::clamp(std::lround(30.0 + 185.0 * u + 20.0 * wave), 0L, 255L));
      src_rgb[off + 1] = static_cast<uint8_t>(std::clamp(std::lround(25.0 + 175.0 * v + 30.0 * wave), 0L, 255L));
      src_rgb[off + 2] = static_cast<uint8_t>(std::clamp(std::lround(215.0 - 150.0 * u + 25.0 * (1.0 - wave)), 0L, 255L));
    }
  }

  const JpegAppMarker exif_marker = MakeExifApp1TestMarker();
  JpegAppMarker icc_marker;
  icc_marker.marker = 0xE2;  // APP2 ICC_PROFILE
  {
    const char tag[] = "ICC_PROFILE\0";
    icc_marker.data.insert(icc_marker.data.end(), tag, tag + sizeof(tag) - 1);
    icc_marker.data.push_back(1);
    icc_marker.data.push_back(1);
    for (int i = 0; i < 32; ++i)
      icc_marker.data.push_back(uint8_t((i * 13 + 7) & 0xFF));
  }
  JpegAppMarker com_marker;
  com_marker.marker = 0xFE;  // COM
  {
    const char txt[] = "SyntheticColorMarker-v1";
    com_marker.data.assign(txt, txt + sizeof(txt) - 1);
  }
  const std::vector<JpegAppMarker> all_markers = {exif_marker, icc_marker, com_marker};

  auto make_jpeg_sz = [&](int w, int h, const std::array<int, 3>& hs, const std::array<int, 3>& vs,
                          int comps, const uint8_t* px, int q,
                          const std::vector<JpegAppMarker>& markers) {
    UtJpegCompState st;
    Require(UtEncodeJpeg(&st, px, w, h, comps, q, hs, vs, markers),
            "Synthetic libjpeg-turbo encode failed");
    return std::vector<uint8_t>(st.buf, st.buf + st.buf_size);
  };
  auto make_jpeg = [&](const std::array<int, 3>& hs, const std::array<int, 3>& vs, int comps,
                       const uint8_t* px, int q, const std::vector<JpegAppMarker>& markers) {
    return make_jpeg_sz(kW, kH, hs, vs, comps, px, q, markers);
  };

  // 1) Synthetic 640x480 4:2:0, 4:4:4, and 4:2:2 baseline JPEGs carrying EXIF + APP2 + COM.
  const auto jpg_420 = make_jpeg({2, 1, 1}, {2, 1, 1}, 3, src_rgb.data(), 95, all_markers);
  const auto jpg_444 = make_jpeg({1, 1, 1}, {1, 1, 1}, 3, src_rgb.data(), 95, all_markers);
  const auto jpg_422 = make_jpeg({2, 1, 1}, {1, 1, 1}, 3, src_rgb.data(), 95, all_markers);
  const fs::path src_420_path = tmp.path / "src_420.jpg";
  WriteRawBytes(src_420_path, jpg_420);
  const auto ev_src = ReadJpegExifEv(src_420_path);
  Require(ev_src.has_value(), "Synthetic 4:2:0 source must carry readable EXIF EV");
  const double expected_ev = std::log2((0.01 / (2.8 * 2.8)) * 200.0);
  RequireNearScalar(*ev_src, expected_ev, 1e-4, "Synthetic EXIF EV mismatch");

  // 2) ScanJpegHeaderAndMarkers extracts exact dimensions, sampling, APP2/COM, and strips EXIF.
  auto verify_scan = [&](const std::vector<uint8_t>& bytes, const std::array<int, 3>& exp_h,
                         const std::array<int, 3>& exp_v, const char* label) {
    const JpegHeaderScan scan = ScanJpegHeaderAndMarkers(bytes.data(), bytes.size());
    Require(scan.width == kW && scan.height == kH && scan.components == 3,
            std::string(label) + ": scanned dimensions/components mismatch");
    Require(scan.h_samp == exp_h && scan.v_samp == exp_v,
            std::string(label) + ": scanned sampling factors mismatch");
    Require(scan.supported_by_nvjpeg_encode,
            std::string(label) + ": expected supported_by_nvjpeg_encode == true");
    bool saw_icc = false, saw_com = false;
    for (const auto& m : scan.non_exif_markers) {
      Require(!(m.marker == 0xE1 && m.data.size() >= 6 &&
                std::memcmp(m.data.data(), "Exif\0\0", 6) == 0),
              std::string(label) + ": EXIF APP1 must be stripped by ScanJpegHeaderAndMarkers");
      if (m.marker == icc_marker.marker && m.data == icc_marker.data)
        saw_icc = true;
      if (m.marker == com_marker.marker && m.data == com_marker.data)
        saw_com = true;
    }
    Require(saw_icc && saw_com, std::string(label) + ": APP2 ICC and COM markers must be preserved");
    return scan;
  };
  const JpegHeaderScan scan_420 = verify_scan(jpg_420, {2, 1, 1}, {2, 1, 1}, "4:2:0");
  const JpegHeaderScan scan_444 = verify_scan(jpg_444, {1, 1, 1}, {1, 1, 1}, "4:4:4");
  const JpegHeaderScan scan_422 = verify_scan(jpg_422, {2, 1, 1}, {1, 1, 1}, "4:2:2");

  // 3) NvJpegPool decode + encode parity & marker hygiene.
  NvJpegPool pool(2);
  Require(pool.GpuAvailable(), "Expected nvJPEG GPU codec available in test environment");
  Require(pool.SlotCount() == 2, "Expected requested 2 pool slots");

  auto run_color_case = [&](const std::vector<uint8_t>& jpg_in, const JpegHeaderScan& scan,
                            const std::array<int, 3>& exp_h, const std::array<int, 3>& exp_v,
                            const char* label) {
    int ref_w = 0, ref_h = 0;
    std::vector<uint8_t> ref_rgb;
    {
      UtJpegDecompState ds;
      Require(UtDecodeJpegRgb(&ds, jpg_in.data(), jpg_in.size(), &ref_w, &ref_h, &ref_rgb),
              std::string(label) + ": libjpeg-turbo reference decode failed");
    }

    auto guard = pool.AcquireSlot();
    int dec_w = 0, dec_h = 0;
    uint8_t* d_rgb = nullptr;
    const bool used_gpu_dec =
        pool.DecodeToDeviceRgb(*guard, jpg_in.data(), jpg_in.size(), dec_w, dec_h, d_rgb);
    Require(used_gpu_dec && d_rgb != nullptr && dec_w == kW && dec_h == kH,
            std::string(label) + ": expected GPU decode with exact dimensions");
    std::vector<uint8_t> gpu_rgb(size_t(dec_w) * size_t(dec_h) * 3);
    CopyD2HAsync(gpu_rgb.data(), d_rgb, gpu_rgb.size(), guard.Stream());
    SynchronizeStream(guard.Stream());

    const auto [dec_psnr, dec_mae] = ComputePsnrAndMae(gpu_rgb, ref_rgb);
    std::array<double, 3> dec_bias{0.0, 0.0, 0.0};
    for (size_t i = 0; i < gpu_rgb.size(); ++i)
      dec_bias[i % 3] += double(gpu_rgb[i]) - double(ref_rgb[i]);
    const double npx = double(dec_w) * double(dec_h);
    for (double& b : dec_bias)
      b /= npx;
    Require(dec_psnr > 48.0 && dec_mae < 0.5,
            std::string(label) + ": nvJPEG decode drift (PSNR=" + std::to_string(dec_psnr) +
                ", MAE=" + std::to_string(dec_mae) + ")");
    Require(std::abs(dec_bias[0]) < 0.05 && std::abs(dec_bias[1]) < 0.05 &&
                std::abs(dec_bias[2]) < 0.05,
            std::string(label) + ": nvJPEG decode channel bias too large");

    // Encode back from device RGB via nvJPEG + marker splicing.
    std::vector<uint8_t> out_jpeg;
    const bool used_gpu_enc =
        pool.EncodeFromDeviceRgb(*guard, d_rgb, dec_w, dec_h, 95, scan, out_jpeg);
    Require(used_gpu_enc && !out_jpeg.empty(),
            std::string(label) + ": expected GPU encode success");

    const fs::path out_path = tmp.path / (std::string("out_") + label + ".jpg");
    WriteRawBytes(out_path, out_jpeg);
    Require(!ReadJpegExifEv(out_path).has_value(),
            std::string(label) + ": output JPEG must have EXIF stripped");
    Require(CountJfifApp0(out_jpeg) <= 1,
            std::string(label) + ": output JPEG must not duplicate JFIF APP0");

    const JpegHeaderScan out_scan = ScanJpegHeaderAndMarkers(out_jpeg.data(), out_jpeg.size());
    Require(out_scan.width == kW && out_scan.height == kH && out_scan.components == 3 &&
                out_scan.h_samp == exp_h && out_scan.v_samp == exp_v,
            std::string(label) + ": encoded chroma subsampling or dimensions mismatch");
    bool out_icc = false, out_com = false;
    for (const auto& m : CollectAllAppAndCom(out_jpeg)) {
      Require(!(m.marker == 0xE1 && m.data.size() >= 6 &&
                std::memcmp(m.data.data(), "Exif\0\0", 6) == 0),
              std::string(label) + ": raw output JPEG must not contain EXIF APP1");
      if (m.marker == icc_marker.marker && m.data == icc_marker.data)
        out_icc = true;
      if (m.marker == com_marker.marker && m.data == com_marker.data)
        out_com = true;
    }
    Require(out_icc && out_com,
            std::string(label) + ": APP2 ICC and COM markers must survive encode splice");

    // Re-encode the same reference pixels with libjpeg-turbo and compare PSNR vs source pixels.
    const auto cpu_enc = make_jpeg(exp_h, exp_v, 3, ref_rgb.data(), 95, scan.non_exif_markers);
    int w_gpu_rt = 0, h_gpu_rt = 0, w_cpu_rt = 0, h_cpu_rt = 0;
    std::vector<uint8_t> gpu_rt_rgb, cpu_rt_rgb;
    {
      UtJpegDecompState ds1, ds2;
      Require(UtDecodeJpegRgb(&ds1, out_jpeg.data(), out_jpeg.size(), &w_gpu_rt, &h_gpu_rt, &gpu_rt_rgb),
              std::string(label) + ": output JPEG failed libjpeg-turbo roundtrip decode");
      Require(UtDecodeJpegRgb(&ds2, cpu_enc.data(), cpu_enc.size(), &w_cpu_rt, &h_cpu_rt, &cpu_rt_rgb),
              std::string(label) + ": CPU ref JPEG failed libjpeg-turbo roundtrip decode");
    }
    const auto [psnr_gpu, mae_gpu] = ComputePsnrAndMae(gpu_rt_rgb, src_rgb);
    const auto [psnr_cpu, mae_cpu] = ComputePsnrAndMae(cpu_rt_rgb, src_rgb);
    std::array<double, 3> enc_bias{0.0, 0.0, 0.0};
    for (size_t i = 0; i < gpu_rt_rgb.size(); ++i)
      enc_bias[i % 3] += double(gpu_rt_rgb[i]) - double(src_rgb[i]);
    for (double& b : enc_bias)
      b /= npx;
    Require(std::abs(psnr_gpu - psnr_cpu) < 0.05,
            std::string(label) + ": encoded PSNR differs >= 0.05 dB (gpu=" + std::to_string(psnr_gpu) +
                ", cpu=" + std::to_string(psnr_cpu) + ", mae_gpu=" + std::to_string(mae_gpu) +
                ", mae_cpu=" + std::to_string(mae_cpu) + ")");
    Require(std::abs(enc_bias[0]) < 0.05 && std::abs(enc_bias[1]) < 0.05 &&
                std::abs(enc_bias[2]) < 0.05,
            std::string(label) + ": encoded roundtrip channel bias too large");
  };

  run_color_case(jpg_420, scan_420, {2, 1, 1}, {2, 1, 1}, "420");
  run_color_case(jpg_444, scan_444, {1, 1, 1}, {1, 1, 1}, "444");
  run_color_case(jpg_422, scan_422, {2, 1, 1}, {1, 1, 1}, "422");
  Require(pool.GpuDecoded() >= 2 && pool.GpuEncoded() >= 2,
          "Expected GpuDecoded() >= 2 and GpuEncoded() >= 2");

  // 4) Direct SpliceNonExifMarkersIntoJpeg defense-in-depth: strips forged EXIF and avoids duplicate JFIF/Adobe.
  {
    const auto clean_base = make_jpeg({2, 1, 1}, {2, 1, 1}, 3, src_rgb.data(), 95, {});
    JpegAppMarker forged_jfif{0xE0, {'J', 'F', 'I', 'F', '\0', 1, 1, 0, 0, 1, 0, 1, 0, 0}};
    JpegAppMarker forged_adobe{0xEE, {'A', 'd', 'o', 'b', 'e', 0, 100, 0, 0, 0, 0, 1}};
    std::vector<uint8_t> base_with_adobe;
    SpliceNonExifMarkersIntoJpeg(clean_base, {forged_adobe}, base_with_adobe);
    std::vector<uint8_t> spliced;
    SpliceNonExifMarkersIntoJpeg(base_with_adobe,
                                 {forged_jfif, forged_adobe, exif_marker, icc_marker, com_marker},
                                 spliced);
    Require(CountJfifApp0(spliced) == 1, "Splice must not duplicate JFIF APP0");
    int adobe_count = 0;
    bool got_icc = false, got_com = false;
    for (const auto& m : CollectAllAppAndCom(spliced)) {
      Require(!(m.marker == 0xE1 && m.data.size() >= 6 &&
                std::memcmp(m.data.data(), "Exif\0\0", 6) == 0),
              "Splice must strictly strip forged EXIF APP1");
      if (m.marker == 0xEE && m.data.size() >= 5 && std::memcmp(m.data.data(), "Adobe", 5) == 0)
        ++adobe_count;
      if (m.marker == icc_marker.marker && m.data == icc_marker.data)
        got_icc = true;
      if (m.marker == com_marker.marker && m.data == com_marker.data)
        got_com = true;
    }
    Require(adobe_count == 1 && got_icc && got_com,
            "Splice must deduplicate Adobe APP14 and preserve APP2/COM");
  }

  // 5) Grayscale JPEG cleanly falls back to libjpeg-turbo decode with valid pixels.
  std::vector<uint8_t> gray_src(size_t(kW) * size_t(kH));
  for (int y = 0; y < kH; ++y)
    for (int x = 0; x < kW; ++x)
      gray_src[size_t(y) * size_t(kW) + size_t(x)] = uint8_t((x * 255) / (kW - 1));
  const auto jpg_gray = make_jpeg({1, 1, 1}, {1, 1, 1}, 1, gray_src.data(), 92, {com_marker});
  const JpegHeaderScan scan_gray = ScanJpegHeaderAndMarkers(jpg_gray.data(), jpg_gray.size());
  Require(scan_gray.width == kW && scan_gray.height == kH && scan_gray.components == 1 &&
              !scan_gray.supported_by_nvjpeg_encode,
          "Grayscale scan metadata mismatch");
  {
    auto guard = pool.AcquireSlot();
    int gw = 0, gh = 0;
    uint8_t* d_gray_rgb = nullptr;
    const bool used_gpu =
        pool.DecodeToDeviceRgb(*guard, jpg_gray.data(), jpg_gray.size(), gw, gh, d_gray_rgb);
    Require(!used_gpu && pool.CpuFallbackDecoded() >= 1 && gw == kW && gh == kH && d_gray_rgb,
            "Grayscale JPEG must fall back to CPU decoder");
    std::vector<uint8_t> out_rgb(size_t(gw) * size_t(gh) * 3);
    CopyD2HAsync(out_rgb.data(), d_gray_rgb, out_rgb.size(), guard.Stream());
    SynchronizeStream(guard.Stream());
    const uint8_t left = out_rgb[size_t(kH / 2) * size_t(kW) * 3];
    const uint8_t right = out_rgb[(size_t(kH / 2) * size_t(kW) + size_t(kW - 1)) * 3];
    Require(left < 16 && right > 235, "Grayscale fallback pixels invalid");

    // Unsupported encode fallback (grayscale header scan) also succeeds cleanly via CPU.
    std::vector<uint8_t> fb_enc;
    const bool used_gpu_enc =
        pool.EncodeFromDeviceRgb(*guard, d_gray_rgb, gw, gh, 92, scan_gray, fb_enc);
    Require(!used_gpu_enc && pool.CpuFallbackEncoded() >= 1 && !fb_enc.empty(),
            "Unsupported subsampling encode must fall back to CPU encoder");
  }

  // 6) Truncated (header and mid-scan past SOS) / corrupt bytes throw immediately.
  {
    auto guard = pool.AcquireSlot();
    std::vector<uint8_t> truncated(jpg_420.begin(), jpg_420.begin() + 64);
    int w = 0, h = 0;
    uint8_t* d_ptr = nullptr;
    bool threw_trunc = false;
    try {
      (void)pool.DecodeToDeviceRgb(*guard, truncated.data(), truncated.size(), w, h, d_ptr);
    } catch (const std::exception&) {
      threw_trunc = true;
    }
    Require(threw_trunc, "Header-truncated JPEG must throw immediately");

    // Mid-scan truncation (past SOS): must throw explicitly, never silently pad with gray.
    for (const size_t cut_size : {jpg_420.size() / 2, (jpg_420.size() * 3) / 4}) {
      std::vector<uint8_t> mid_trunc(jpg_420.begin(), jpg_420.begin() + std::ptrdiff_t(cut_size));
      bool threw_mid = false;
      bool mid_used_gpu = false;
      try {
        mid_used_gpu = pool.DecodeToDeviceRgb(*guard, mid_trunc.data(), mid_trunc.size(), w, h, d_ptr);
      } catch (const std::exception&) {
        threw_mid = true;
      }
      Require(threw_mid, std::string("Mid-scan truncated JPEG (size=") + std::to_string(cut_size) +
                             ") must throw explicitly (used_gpu=" +
                             (mid_used_gpu ? "true" : "false") + ")");
    }

    const std::vector<uint8_t> garbage = {0x00, 0x11, 0x22, 0x33, 0x44, 0x55};
    bool threw_garbage = false;
    try {
      (void)pool.DecodeToDeviceRgb(*guard, garbage.data(), garbage.size(), w, h, d_ptr);
    } catch (const std::exception&) {
      threw_garbage = true;
    }
    Require(threw_garbage, "Corrupt JPEG garbage must throw immediately");

    // 6b) Trailing-EOF (>80% scanlines intact) and missing-EOI (minus trailing FF D9) fall back
    //     to libjpeg-turbo CPU decode with exact pixel parity.
    Require(jpg_420.size() > 64 && jpg_420[jpg_420.size() - 2] == 0xFF && jpg_420.back() == 0xD9,
            "Expected synthetic 4:2:0 JPEG to terminate with EOI FF D9");
    const std::array<std::pair<size_t, const char*>, 2> tail_cases = {{
        {jpg_420.size() - 2, "missing_eoi"},
        {(jpg_420.size() * 92) / 100, "trailing_92pct"},
    }};
    for (const auto& [cut_size, case_label] : tail_cases) {
      std::vector<uint8_t> tail_jpg(jpg_420.begin(), jpg_420.begin() + std::ptrdiff_t(cut_size));
      int ref_w = 0, ref_h = 0;
      std::vector<uint8_t> ref_rgb;
      {
        UtJpegDecompState ds;
        Require(UtDecodeJpegRgb(&ds, tail_jpg.data(), tail_jpg.size(), &ref_w, &ref_h, &ref_rgb),
                std::string(case_label) + ": libjpeg-turbo reference decode failed");
      }
      const uint64_t fb_before = pool.CpuFallbackDecoded();
      int tw = 0, th = 0;
      uint8_t* d_tail = nullptr;
      const bool used_gpu =
          pool.DecodeToDeviceRgb(*guard, tail_jpg.data(), tail_jpg.size(), tw, th, d_tail);
      Require(!used_gpu && pool.CpuFallbackDecoded() == fb_before + 1 && tw == kW && th == kH &&
                  d_tail != nullptr,
              std::string(case_label) + ": expected logged CPU fallback decode");
      std::vector<uint8_t> out_rgb(size_t(tw) * size_t(th) * 3);
      CopyD2HAsync(out_rgb.data(), d_tail, out_rgb.size(), guard.Stream());
      SynchronizeStream(guard.Stream());
      Require(out_rgb.size() == ref_rgb.size() &&
                  std::memcmp(out_rgb.data(), ref_rgb.data(), out_rgb.size()) == 0,
              std::string(case_label) + ": CPU fallback pixels must match libjpeg-turbo exactly");
    }
  }

  // 7) Unusual subsampling (4:1:1) cleanly falls back to libjpeg-turbo with exact pixel parity.
  {
    const auto jpg_411 = make_jpeg({4, 1, 1}, {1, 1, 1}, 3, src_rgb.data(), 95, {com_marker});
    const JpegHeaderScan scan_411 = ScanJpegHeaderAndMarkers(jpg_411.data(), jpg_411.size());
    Require(scan_411.width == kW && scan_411.height == kH && scan_411.components == 3 &&
                scan_411.h_samp == std::array<int, 3>{4, 1, 1} &&
                scan_411.v_samp == std::array<int, 3>{1, 1, 1} &&
                !scan_411.supported_by_nvjpeg_encode,
            "4:1:1 scan metadata mismatch");
    int ref_w = 0, ref_h = 0;
    std::vector<uint8_t> ref_411;
    {
      UtJpegDecompState ds;
      Require(UtDecodeJpegRgb(&ds, jpg_411.data(), jpg_411.size(), &ref_w, &ref_h, &ref_411),
              "4:1:1 libjpeg-turbo reference decode failed");
    }
    const uint64_t dec_fb_before = pool.CpuFallbackDecoded();
    const uint64_t enc_fb_before = pool.CpuFallbackEncoded();
    auto guard = pool.AcquireSlot();
    int w = 0, h = 0;
    uint8_t* d_rgb = nullptr;
    const bool used_gpu_dec =
        pool.DecodeToDeviceRgb(*guard, jpg_411.data(), jpg_411.size(), w, h, d_rgb);
    Require(!used_gpu_dec && pool.CpuFallbackDecoded() == dec_fb_before + 1 && w == kW && h == kH,
            "4:1:1 JPEG must fall back to CPU decoder");
    std::vector<uint8_t> out_411(size_t(w) * size_t(h) * 3);
    CopyD2HAsync(out_411.data(), d_rgb, out_411.size(), guard.Stream());
    SynchronizeStream(guard.Stream());
    Require(out_411 == ref_411, "4:1:1 CPU fallback pixels must match libjpeg-turbo exactly");

    std::vector<uint8_t> enc_411;
    const bool used_gpu_enc =
        pool.EncodeFromDeviceRgb(*guard, d_rgb, w, h, 95, scan_411, enc_411);
    Require(!used_gpu_enc && pool.CpuFallbackEncoded() == enc_fb_before + 1 && !enc_411.empty(),
            "4:1:1 JPEG encode must fall back to CPU encoder");
    const JpegHeaderScan enc_411_scan = ScanJpegHeaderAndMarkers(enc_411.data(), enc_411.size());
    Require(enc_411_scan.h_samp == std::array<int, 3>{4, 1, 1} &&
                enc_411_scan.v_samp == std::array<int, 3>{1, 1, 1},
            "4:1:1 CPU fallback encode must preserve source subsampling");

    // Pre-EOF corrupt EOI marker injected at 92% on CPU-fallback path must still throw.
    std::vector<uint8_t> corrupt_411 = jpg_411;
    const size_t pos = (corrupt_411.size() * 92) / 100;
    corrupt_411[pos] = 0x00;
    corrupt_411[pos + 1] = 0xFF;
    corrupt_411[pos + 2] = 0xD9;
    bool threw_marker = false;
    try {
      (void)pool.DecodeToDeviceRgb(*guard, corrupt_411.data(), corrupt_411.size(), w, h, d_rgb);
    } catch (const std::exception&) {
      threw_marker = true;
    }
    Require(threw_marker, "Pre-EOF corrupt EOI marker at 92% offset on CPU path must throw");
  }

  // 8) Odd dimensions (641x481) across 4:2:0, 4:2:2, and 4:4:4 decode+encode on GPU.
  {
    constexpr int kOddW = 641;
    constexpr int kOddH = 481;
    std::vector<uint8_t> odd_src(size_t(kOddW) * size_t(kOddH) * 3);
    for (int y = 0; y < kOddH; ++y) {
      for (int x = 0; x < kOddW; ++x) {
        const double u = double(x) / double(kOddW - 1);
        const double v = double(y) / double(kOddH - 1);
        const double wave = 0.5 + 0.5 * std::sin(u * 17.0) * std::cos(v * 13.0);
        const size_t off = (size_t(y) * size_t(kOddW) + size_t(x)) * 3;
        odd_src[off + 0] = static_cast<uint8_t>(std::clamp(std::lround(25.0 + 190.0 * u + 20.0 * wave), 0L, 255L));
        odd_src[off + 1] = static_cast<uint8_t>(std::clamp(std::lround(30.0 + 170.0 * v + 25.0 * wave), 0L, 255L));
        odd_src[off + 2] = static_cast<uint8_t>(std::clamp(std::lround(210.0 - 145.0 * u + 25.0 * (1.0 - wave)), 0L, 255L));
      }
    }
    struct OddCase {
      std::array<int, 3> hs;
      std::array<int, 3> vs;
      const char* label;
    };
    const std::array<OddCase, 3> odd_cases = {{{{2, 1, 1}, {2, 1, 1}, "odd_420"},
                                               {{2, 1, 1}, {1, 1, 1}, "odd_422"},
                                               {{1, 1, 1}, {1, 1, 1}, "odd_444"}}};
    for (const auto& oc : odd_cases) {
      const auto jpg_odd = make_jpeg_sz(kOddW, kOddH, oc.hs, oc.vs, 3, odd_src.data(), 95, all_markers);
      const JpegHeaderScan scan_odd = ScanJpegHeaderAndMarkers(jpg_odd.data(), jpg_odd.size());
      Require(scan_odd.width == kOddW && scan_odd.height == kOddH &&
                  scan_odd.supported_by_nvjpeg_encode,
              std::string(oc.label) + ": scan mismatch");
      int rw = 0, rh = 0;
      std::vector<uint8_t> ref_odd;
      {
        UtJpegDecompState ds;
        Require(UtDecodeJpegRgb(&ds, jpg_odd.data(), jpg_odd.size(), &rw, &rh, &ref_odd),
                std::string(oc.label) + ": reference decode failed");
      }
      auto guard = pool.AcquireSlot();
      int dw = 0, dh = 0;
      uint8_t* d_odd = nullptr;
      Require(pool.DecodeToDeviceRgb(*guard, jpg_odd.data(), jpg_odd.size(), dw, dh, d_odd) &&
                  dw == kOddW && dh == kOddH && d_odd != nullptr,
              std::string(oc.label) + ": expected GPU decode");
      std::vector<uint8_t> gpu_odd(size_t(dw) * size_t(dh) * 3);
      CopyD2HAsync(gpu_odd.data(), d_odd, gpu_odd.size(), guard.Stream());
      SynchronizeStream(guard.Stream());
      const auto [dec_psnr, dec_mae] = ComputePsnrAndMae(gpu_odd, ref_odd);
      Require(dec_psnr > 48.0 && dec_mae < 0.5,
              std::string(oc.label) + ": decode drift (PSNR=" + std::to_string(dec_psnr) +
                  ", MAE=" + std::to_string(dec_mae) + ")");

      std::vector<uint8_t> out_odd_jpg;
      Require(pool.EncodeFromDeviceRgb(*guard, d_odd, dw, dh, 95, scan_odd, out_odd_jpg) &&
                  !out_odd_jpg.empty(),
              std::string(oc.label) + ": expected GPU encode");
      const auto cpu_odd_jpg =
          make_jpeg_sz(kOddW, kOddH, oc.hs, oc.vs, 3, ref_odd.data(), 95, scan_odd.non_exif_markers);
      int wg = 0, hg = 0, wc = 0, hc = 0;
      std::vector<uint8_t> rt_gpu, rt_cpu;
      {
        UtJpegDecompState ds1, ds2;
        Require(UtDecodeJpegRgb(&ds1, out_odd_jpg.data(), out_odd_jpg.size(), &wg, &hg, &rt_gpu) &&
                    UtDecodeJpegRgb(&ds2, cpu_odd_jpg.data(), cpu_odd_jpg.size(), &wc, &hc, &rt_cpu),
                std::string(oc.label) + ": roundtrip decode failed");
      }
      Require(wg == kOddW && hg == kOddH, std::string(oc.label) + ": roundtrip dimensions mismatch");
      const auto [psnr_g, mae_g] = ComputePsnrAndMae(rt_gpu, odd_src);
      const auto [psnr_c, mae_c] = ComputePsnrAndMae(rt_cpu, odd_src);
      Require(std::abs(psnr_g - psnr_c) < 0.05,
              std::string(oc.label) + ": encoded PSNR differs >= 0.05 dB (gpu=" +
                  std::to_string(psnr_g) + ", cpu=" + std::to_string(psnr_c) +
                  ", mae_g=" + std::to_string(mae_g) + ", mae_c=" + std::to_string(mae_c) + ")");
      const fs::path odd_path = tmp.path / (std::string(oc.label) + ".jpg");
      WriteRawBytes(odd_path, out_odd_jpg);
      Require(!ReadJpegExifEv(odd_path).has_value() && CountJfifApp0(out_odd_jpg) <= 1,
              std::string(oc.label) + ": marker hygiene failed");
    }
  }

  // 9) Multi-threaded concurrent AcquireSlot() stress: verifies event fencing, save_stream=1
  //    bitstream lifetime safety, zero races, and pixel parity across contended pool slots.
  {
    NvJpegPool stress_pool(3);
    Require(stress_pool.GpuAvailable() && stress_pool.SlotCount() == 3,
            "Stress pool initialization failed");
    const std::array<const std::vector<uint8_t>*, 3> jpgs = {&jpg_420, &jpg_444, &jpg_422};
    const std::array<const JpegHeaderScan*, 3> scans = {&scan_420, &scan_444, &scan_422};
    std::array<std::vector<uint8_t>, 3> refs;
    for (size_t i = 0; i < 3; ++i) {
      int rw = 0, rh = 0;
      UtJpegDecompState ds;
      Require(UtDecodeJpegRgb(&ds, jpgs[i]->data(), jpgs[i]->size(), &rw, &rh, &refs[i]),
              "Stress reference decode failed");
    }

    constexpr int kThreads = 6;
    constexpr int kIters = 12;
    std::atomic<int> failures{0};
    std::mutex err_mu;
    std::string first_err;
    auto record_err = [&](const std::string& msg) {
      failures.fetch_add(1, std::memory_order_relaxed);
      std::lock_guard<std::mutex> lock(err_mu);
      if (first_err.empty())
        first_err = msg;
    };

    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
      threads.emplace_back([&, t]() {
        try {
          for (int it = 0; it < kIters; ++it) {
            const size_t ci = size_t((t + it) % 3);
            // Copy into a transient buffer freed immediately after DecodeToDeviceRgb returns
            // to validate save_stream=1 lifetime safety.
            std::vector<uint8_t> transient_bytes = *jpgs[ci];
            auto guard = stress_pool.AcquireSlot();
            int dw = 0, dh = 0;
            uint8_t* d_rgb = nullptr;
            const bool used_dec = stress_pool.DecodeToDeviceRgb(
                *guard, transient_bytes.data(), transient_bytes.size(), dw, dh, d_rgb);
            transient_bytes.assign(transient_bytes.size(), 0xAA);
            transient_bytes.clear();
            transient_bytes.shrink_to_fit();
            if (!used_dec || dw != kW || dh != kH || !d_rgb) {
              record_err("Stress decode failed or fell back unexpectedly");
              return;
            }
            if ((it % 3) == 0) {
              // Deliberately release slot without syncing to exercise ready_event fencing.
              continue;
            }
            std::vector<uint8_t> gpu_rgb(size_t(dw) * size_t(dh) * 3);
            CopyD2HAsync(gpu_rgb.data(), d_rgb, gpu_rgb.size(), guard.Stream());
            SynchronizeStream(guard.Stream());
            const auto [psnr, mae] = ComputePsnrAndMae(gpu_rgb, refs[ci]);
            if (!(psnr > 48.0 && mae < 0.5)) {
              record_err("Stress decode parity drift");
              return;
            }
            std::vector<uint8_t> enc_out;
            if (!stress_pool.EncodeFromDeviceRgb(*guard, d_rgb, dw, dh, 95, *scans[ci], enc_out) ||
                enc_out.empty() || CountJfifApp0(enc_out) > 1) {
              record_err("Stress encode failed");
              return;
            }
          }
        } catch (const std::exception& e) {
          record_err(e.what());
        }
      });
    }
    for (auto& th : threads)
      th.join();
    Require(failures.load() == 0, "Multi-threaded nvJPEG stress failed: " + first_err);
    constexpr uint64_t kExpectedDec = uint64_t(kThreads) * uint64_t(kIters);
    constexpr uint64_t kExpectedEnc = uint64_t(kThreads) * uint64_t((kIters * 2) / 3);
    Require(stress_pool.GpuDecoded() == kExpectedDec &&
                stress_pool.CpuFallbackDecoded() == 0 &&
                stress_pool.GpuEncoded() == kExpectedEnc &&
                stress_pool.CpuFallbackEncoded() == 0,
            "Stress pool counters mismatch");
  }
}

}  // namespace geosun
