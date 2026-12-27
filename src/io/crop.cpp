#include "io/crop.h"
#include "core/image_ops.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <csetjmp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
extern "C" {
#include <jpeglib.h>
}

namespace geosun {
namespace {
struct JpegError {
  jpeg_error_mgr manager;
  std::jmp_buf jump;
  char message[JMSG_LENGTH_MAX];
};
void JpegExit(j_common_ptr info) {
  auto* error = reinterpret_cast<JpegError*>(info->err);
  (*info->err->format_message)(info, error->message);
  std::longjmp(error->jump, 1);
}
std::vector<uint8_t> ReadBytes(const fs::path& path) {
  std::ifstream stream(path, std::ios::binary);
  std::vector<uint8_t> bytes(fs::file_size(path));
  if (!stream.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(bytes.size())))
    throw std::runtime_error("Cannot read: " + path.u8string());
  return bytes;
}
void WriteBytes(const fs::path& path, const uint8_t* data, size_t size) {
  fs::create_directories(path.parent_path());
  std::ofstream stream(path, std::ios::binary);
  stream.write(reinterpret_cast<const char*>(data), std::streamsize(size));
  stream.close();
  if (!stream)
    throw std::runtime_error("Cannot write: " + path.u8string());
}
// Inclusive extent [begin, end) of the non-zero pixels of all masks of one lens.
struct Extent {
  int x0 = INT_MAX, y0 = INT_MAX, x1 = 0, y1 = 0;
};
bool IsExifApp1(const uint8_t* data, size_t size) {
  return size >= 6 && !std::memcmp(data, "Exif\0\0", 6);
}
std::optional<double> ParseTiffExifEv(const uint8_t* tiff, size_t size) {
  if (size < 8)
    return std::nullopt;
  const bool little = tiff[0] == 'I' && tiff[1] == 'I';
  const bool big = tiff[0] == 'M' && tiff[1] == 'M';
  if (!little && !big)
    return std::nullopt;
  auto fits = [&](size_t off, size_t n) { return off <= size && n <= size - off; };
  auto u16 = [&](size_t off) -> std::optional<uint16_t> {
    if (!fits(off, 2))
      return std::nullopt;
    return little ? uint16_t(tiff[off] | (uint16_t(tiff[off + 1]) << 8))
                  : uint16_t((uint16_t(tiff[off]) << 8) | tiff[off + 1]);
  };
  auto u32 = [&](size_t off) -> std::optional<uint32_t> {
    if (!fits(off, 4))
      return std::nullopt;
    if (little)
      return uint32_t(tiff[off]) | (uint32_t(tiff[off + 1]) << 8) |
             (uint32_t(tiff[off + 2]) << 16) | (uint32_t(tiff[off + 3]) << 24);
    return (uint32_t(tiff[off]) << 24) | (uint32_t(tiff[off + 1]) << 16) |
           (uint32_t(tiff[off + 2]) << 8) | uint32_t(tiff[off + 3]);
  };
  const auto magic = u16(2);
  const auto ifd0 = u32(4);
  if (!magic || *magic != 42 || !ifd0)
    return std::nullopt;

  std::optional<double> exposure_time, f_number, iso, iso_sos, iso_rei, iso_speed, shutter_apex,
      aperture_apex;
  std::optional<uint32_t> exif_ifd;

  auto read_unsigned = [&](uint16_t type, uint32_t count, size_t entry_off,
                           uint32_t val_off) -> std::optional<double> {
    size_t elem = 0;
    if (type == 3)
      elem = 2;
    else if (type == 4)
      elem = 4;
    else if (type == 5)
      elem = 8;
    if (elem == 0 || count == 0)
      return std::nullopt;
    const size_t data_off = elem * size_t(count) <= 4 ? entry_off + 8 : size_t(val_off);
    if (type == 3) {
      const auto v = u16(data_off);
      return v ? std::optional<double>(double(*v)) : std::nullopt;
    }
    if (type == 4) {
      const auto v = u32(data_off);
      return v ? std::optional<double>(double(*v)) : std::nullopt;
    }
    const auto num = u32(data_off), den = u32(data_off + 4);
    if (!num || !den || *den == 0)
      return std::nullopt;
    return double(*num) / double(*den);
  };
  auto read_signed = [&](uint16_t type, uint32_t count, size_t entry_off,
                         uint32_t val_off) -> std::optional<double> {
    if (type == 3 || type == 4 || type == 5)
      return read_unsigned(type, count, entry_off, val_off);
    size_t elem = 0;
    if (type == 9)
      elem = 4;
    else if (type == 10)
      elem = 8;
    if (elem == 0 || count == 0)
      return std::nullopt;
    const size_t data_off = elem * size_t(count) <= 4 ? entry_off + 8 : size_t(val_off);
    if (type == 9) {
      const auto v = u32(data_off);
      return v ? std::optional<double>(double(int32_t(*v))) : std::nullopt;
    }
    const auto num = u32(data_off), den = u32(data_off + 4);
    if (!num || !den || *den == 0)
      return std::nullopt;
    return double(int32_t(*num)) / double(int32_t(*den));
  };

  auto parse_ifd = [&](uint32_t offset) -> bool {
    const auto count = u16(offset);
    if (!count || *count > 256 || !fits(size_t(offset) + 2, size_t(*count) * 12))
      return false;
    for (uint16_t i = 0; i < *count; ++i) {
      const size_t eoff = size_t(offset) + 2 + size_t(i) * 12;
      const auto tag = u16(eoff), type = u16(eoff + 2);
      const auto cnt = u32(eoff + 4), val = u32(eoff + 8);
      if (!tag || !type || !cnt || !val)
        return false;
      switch (*tag) {
      case 0x8769: {
        const auto v = read_unsigned(*type, *cnt, eoff, *val);
        if (v && *v >= 0.0 && *v <= double(UINT32_MAX))
          exif_ifd = uint32_t(*v);
        break;
      }
      case 0x829A:
        exposure_time = read_unsigned(*type, *cnt, eoff, *val);
        break;
      case 0x829D:
        f_number = read_unsigned(*type, *cnt, eoff, *val);
        break;
      case 0x8827:
        iso = read_unsigned(*type, *cnt, eoff, *val);
        break;
      case 0x8831:
        iso_sos = read_unsigned(*type, *cnt, eoff, *val);
        break;
      case 0x8832:
        iso_rei = read_unsigned(*type, *cnt, eoff, *val);
        break;
      case 0x8833:
        iso_speed = read_unsigned(*type, *cnt, eoff, *val);
        break;
      case 0x9201:
        shutter_apex = read_signed(*type, *cnt, eoff, *val);
        break;
      case 0x9202:
        aperture_apex = read_unsigned(*type, *cnt, eoff, *val);
        break;
      default:
        break;
      }
    }
    return true;
  };
  if (!parse_ifd(*ifd0))
    return std::nullopt;
  if (exif_ifd && !parse_ifd(*exif_ifd))
    return std::nullopt;

  auto pos_opt = [](std::optional<double> v) -> std::optional<double> {
    return v && std::isfinite(*v) && *v > 0.0 ? v : std::nullopt;
  };
  std::optional<double> t = pos_opt(exposure_time);
  if (!t && shutter_apex && std::isfinite(*shutter_apex))
    t = pos_opt(std::exp2(-*shutter_apex));
  std::optional<double> fno = pos_opt(f_number);
  if (!fno && aperture_apex && std::isfinite(*aperture_apex))
    fno = pos_opt(std::exp2(*aperture_apex * 0.5));
  std::optional<double> spd;
  for (const auto& c : {iso, iso_sos, iso_rei, iso_speed}) {
    if (auto ok = pos_opt(c)) {
      spd = ok;
      break;
    }
  }
  if (!t && !fno && !spd)
    return std::nullopt;
  const double ev = std::log2(t.value_or(1.0) / (fno.value_or(1.0) * fno.value_or(1.0)) *
                              spd.value_or(1.0));
  return std::isfinite(ev) ? std::optional<double>(ev) : std::nullopt;
}
}  // namespace
std::array<CropWindow, 2> ValidDomainCrop(const Scene& scene, const Reconstruction& model,
                                          const fs::path& masks, int readout_axis, int mcu,
                                          int workers, const Json* static_summary) {
  std::array<Extent, 2> extents;
  bool used_summary = false;
  if (static_summary && static_summary->contains("camera_nonzero_extents") &&
      static_summary->at("camera_nonzero_extents").is_array() &&
      static_summary->at("camera_nonzero_extents").size() == 2) {
    bool valid = true;
    for (int c = 0; c < 2; ++c) {
      const auto& row = static_summary->at("camera_nonzero_extents")[c];
      if (!row.is_array() || row.size() != 4) {
        valid = false;
        break;
      }
      const int x0 = row[0].get<int>(), y0 = row[1].get<int>(), x1 = row[2].get<int>(),
                y1 = row[3].get<int>();
      const auto& camera = model.cameras[c];
      if (x0 < 0 || y0 < 0 || x1 <= x0 || y1 <= y0 || x1 > camera.width || y1 > camera.height) {
        valid = false;
        break;
      }
      extents[c] = {x0, y0, x1, y1};
    }
    used_summary = valid;
  }
  if (!used_summary) {
    std::vector<const Exposure*> registered;
    for (const auto& e : scene.images)
      if (model.images[e.id].registered)
        registered.push_back(&e);
    // Each mask's own extent; the row and column maxima bound its non-zero pixels.
    std::vector<Extent> boxes(registered.size());
    ParallelFor(registered.size(), workers, 1, [&](size_t i) {
      const auto& e = *registered[i];
      const Image mask = ReadImage(MaskCacheFile(masks, e.id), ImageReadMode::Gray);
      const auto& camera = model.cameras[e.camera];
      if (mask.width != camera.width || mask.height != camera.height)
        throw std::runtime_error("Static mask size differs from its camera: " + e.name);
      const auto columns = ReduceMaxCols(mask);
      const auto rows = ReduceMaxRows(mask);
      auto& box = boxes[i];
      for (int x = 0; x < mask.width; ++x)
        if (columns[size_t(x)]) {
          box.x0 = std::min(box.x0, x);
          box.x1 = x + 1;
        }
      for (int y = 0; y < mask.height; ++y)
        if (rows[size_t(y)]) {
          box.y0 = std::min(box.y0, y);
          box.y1 = y + 1;
        }
    });
    for (size_t i = 0; i < registered.size(); ++i) {
      const auto& box = boxes[i];
      if (box.x1 <= box.x0)
        continue;
      auto& extent = extents[registered[i]->camera];
      extent.x0 = std::min(extent.x0, box.x0);
      extent.y0 = std::min(extent.y0, box.y0);
      extent.x1 = std::max(extent.x1, box.x1);
      extent.y1 = std::max(extent.y1, box.y1);
    }
  }
  for (int c = 0; c < 2; ++c) {
    if (extents[c].x1 <= extents[c].x0 || extents[c].y1 <= extents[c].y0)
      throw std::runtime_error("Camera " + model.cameras[c].label +
                               " has no valid mask pixels to crop to");
  }
  // Ensure every feature pixel written to COLMAP on registered frames stays inside the crop window
  // even if static_masks removed an edge occluder that originally had detected keypoints.
  for (const auto& image : model.images) {
    if (!image.registered || image.camera >= 2)
      continue;
    const auto& camera = model.cameras[image.camera];
    auto& extent = extents[image.camera];
    for (const auto& p : image.pixels) {
      if (!p.allFinite())
        continue;
      const int px0 = std::clamp(int(std::floor(p.x())), 0, std::max(0, camera.width - 1));
      const int py0 = std::clamp(int(std::floor(p.y())), 0, std::max(0, camera.height - 1));
      const int px1 = std::clamp(int(std::ceil(p.x())), 1, camera.width);
      const int py1 = std::clamp(int(std::ceil(p.y())), 1, camera.height);
      extent.x0 = std::min(extent.x0, px0);
      extent.y0 = std::min(extent.y0, py0);
      extent.x1 = std::max(extent.x1, px1);
      extent.y1 = std::max(extent.y1, py1);
    }
  }
  // Observations of the original rolling-shutter photos may sit a few pixels off the masks.
  constexpr int Margin = 16;
  std::array<CropWindow, 2> windows;
  for (int c = 0; c < 2; ++c) {
    const auto& camera = model.cameras[c];
    const auto& extent = extents[c];
    // Start on the MCU grid along both axes; along the readout axis also cut the far side by the
    // same amount so the window stays centred.
    const std::array<int, 2> size{camera.width, camera.height};
    std::array<int, 2> begin{std::max(0, extent.x0 - Margin) / mcu * mcu,
                             std::max(0, extent.y0 - Margin) / mcu * mcu};
    const std::array<int, 2> end{std::min(size[0], extent.x1 + Margin),
                                 std::min(size[1], extent.y1 + Margin)};
    const int a = readout_axis;
    begin[a] = std::min(begin[a], (size[a] - end[a]) / mcu * mcu);
    std::array<int, 2> extent_size{end[0] - begin[0], end[1] - begin[1]};
    extent_size[a] = size[a] - 2 * begin[a];
    // Downstream trainers divide sizes by small resize factors; round the free axis up to the MCU
    // edge when the image has room.
    const int b = 1 - a;
    extent_size[b] = std::min((extent_size[b] + mcu - 1) / mcu * mcu, size[b] - begin[b]);
    auto& w = windows[c];
    w.x = begin[0];
    w.y = begin[1];
    w.width = extent_size[0];
    w.height = extent_size[1];
    if (w.width <= 0 || w.height <= 0 || w.x + w.width > size[0] || w.y + w.height > size[1])
      throw std::runtime_error("Invalid crop window for camera " + camera.label);
  }
  return windows;
}
namespace {
void CropCameras(std::array<Camera, 2>& cameras, const std::array<CropWindow, 2>& windows) {
  for (int c = 0; c < 2; ++c) {
    auto& camera = cameras[c];
    camera.width = windows[c].width;
    camera.height = windows[c].height;
    camera.params[2] -= windows[c].x;
    camera.params[3] -= windows[c].y;
  }
}
}  // namespace
Scene CropScene(const Scene& scene, const std::array<CropWindow, 2>& windows) {
  auto cropped = scene;
  CropCameras(cropped.cameras, windows);
  return cropped;
}
Reconstruction CropModel(const Reconstruction& model, const std::array<CropWindow, 2>& windows,
                         const ShutterMotion* motion) {
  auto cropped = model;
  CropCameras(cropped.cameras, windows);
  for (auto& image : cropped.images) {
    if (!image.registered)
      continue;
    const Eigen::Vector2d offset(windows[image.camera].x, windows[image.camera].y);
    for (auto& pixel : image.pixels) {
      pixel -= offset;
      const auto& camera = cropped.cameras[image.camera];
      if (pixel.x() < 0 || pixel.y() < 0 || pixel.x() > camera.width || pixel.y() > camera.height)
        throw std::runtime_error("Observation lies outside the crop window");
    }
  }
  for (auto& point : cropped.points)
    point.error = motion ? ShutterPointError(cropped, *motion, point) : cropped.PointError(point);
  return cropped;
}
ShutterMotion CropMotion(const ShutterMotion& motion, const Reconstruction& uncropped,
                         const std::array<CropWindow, 2>& windows) {
  auto cropped = motion;
  std::array<double, 2> scale{};
  for (int c = 0; c < 2; ++c) {
    const auto& camera = uncropped.cameras[c];
    scale[c] = motion.axis ? double(windows[c].height) / camera.height
                           : double(windows[c].width) / camera.width;
    cropped.readout[c] *= scale[c];
  }
  for (size_t i = 0; i < uncropped.images.size(); ++i)
    cropped.rotation[i] *= scale[uncropped.images[i].camera];
  return cropped;
}
namespace {
struct JpegDecompGuard {
  JpegError error{};
  jpeg_decompress_struct info{};
  bool created = false;
  ~JpegDecompGuard() {
    if (created)
      jpeg_destroy_decompress(&info);
  }
};
#ifdef _MSC_VER
#define GEOSUN_NOINLINE __declspec(noinline)
#else
#define GEOSUN_NOINLINE __attribute__((noinline))
#endif

GEOSUN_NOINLINE bool ReadJpegMcuRaw(const uint8_t* bytes, size_t size, JpegDecompGuard* guard,
                                    int* out_mcu, char* err_buf) {
  guard->info.err = jpeg_std_error(&guard->error.manager);
  guard->error.manager.error_exit = JpegExit;
  if (setjmp(guard->error.jump)) {
    std::memcpy(err_buf, guard->error.message, JMSG_LENGTH_MAX);
    return false;
  }
  jpeg_create_decompress(&guard->info);
  guard->created = true;
  jpeg_mem_src(&guard->info, bytes, static_cast<unsigned long>(size));
  jpeg_read_header(&guard->info, TRUE);
  *out_mcu = std::max(guard->info.max_h_samp_factor, guard->info.max_v_samp_factor) * DCTSIZE;
  return true;
}

struct CropJpegState {
  JpegError error{};
  jpeg_decompress_struct in{};
  jpeg_compress_struct out{};
  bool in_created = false;
  bool out_created = false;
  unsigned char* buffer = nullptr;
  unsigned long buffer_size = 0;
  std::vector<jvirt_barray_ptr> arrays;
  std::vector<JDIMENSION> width_blocks;
  std::vector<JDIMENSION> height_blocks;
  ~CropJpegState() {
    if (out_created)
      jpeg_destroy_compress(&out);
    if (in_created)
      jpeg_destroy_decompress(&in);
    if (buffer)
      std::free(buffer);
  }
};

GEOSUN_NOINLINE bool CropJpegRaw(const uint8_t* bytes, size_t size, const CropWindow& window,
                                 CropJpegState* st, char* err_buf, bool* bad_window) {
  // Both objects share one error manager, so a single jump target covers them.
  st->in.err = st->out.err = jpeg_std_error(&st->error.manager);
  st->error.manager.error_exit = JpegExit;
  if (setjmp(st->error.jump)) {
    std::memcpy(err_buf, st->error.message, JMSG_LENGTH_MAX);
    return false;
  }
  jpeg_create_decompress(&st->in);
  st->in_created = true;
  jpeg_create_compress(&st->out);
  st->out_created = true;
  jpeg_mem_src(&st->in, bytes, static_cast<unsigned long>(size));
  jpeg_save_markers(&st->in, JPEG_COM, 0xffff);
  for (int m = 0; m < 16; ++m)
    jpeg_save_markers(&st->in, JPEG_APP0 + m, 0xffff);
  jpeg_read_header(&st->in, TRUE);
  const int mcu_w = st->in.max_h_samp_factor * DCTSIZE;
  const int mcu_h = st->in.max_v_samp_factor * DCTSIZE;
  if (window.x < 0 || window.y < 0 || window.width <= 0 || window.height <= 0 ||
      window.x % mcu_w || window.y % mcu_h ||
      window.width > int(st->in.image_width) || window.height > int(st->in.image_height) ||
      window.x > int(st->in.image_width) - window.width ||
      window.y > int(st->in.image_height) - window.height) {
    *bad_window = true;
    return false;
  }
  // Destination coefficient arrays must be requested before the source realizes its own.
  st->arrays.resize(st->in.num_components);
  st->width_blocks.resize(st->in.num_components);
  st->height_blocks.resize(st->in.num_components);
  for (int ci = 0; ci < st->in.num_components; ++ci) {
    const auto& comp = st->in.comp_info[ci];
    st->width_blocks[ci] = static_cast<JDIMENSION>(
        (long(window.width) * comp.h_samp_factor + mcu_w - 1) / mcu_w);
    st->height_blocks[ci] = static_cast<JDIMENSION>(
        (long(window.height) * comp.v_samp_factor + mcu_h - 1) / mcu_h);
    const auto rounded_w = (st->width_blocks[ci] + comp.h_samp_factor - 1) / comp.h_samp_factor *
                           comp.h_samp_factor;
    const auto rounded_h = (st->height_blocks[ci] + comp.v_samp_factor - 1) / comp.v_samp_factor *
                           comp.v_samp_factor;
    st->arrays[ci] = (*st->in.mem->request_virt_barray)(
        reinterpret_cast<j_common_ptr>(&st->in), JPOOL_IMAGE, TRUE, rounded_w, rounded_h,
        comp.v_samp_factor);
  }
  jvirt_barray_ptr* source_arrays = jpeg_read_coefficients(&st->in);
  for (int ci = 0; ci < st->in.num_components; ++ci) {
    const auto& comp = st->in.comp_info[ci];
    const JDIMENSION x_blocks = window.x / mcu_w * comp.h_samp_factor;
    const JDIMENSION y_blocks = window.y / mcu_h * comp.v_samp_factor;
    const JDIMENSION rows = (st->height_blocks[ci] + comp.v_samp_factor - 1) / comp.v_samp_factor *
                            comp.v_samp_factor;
    const JDIMENSION cols = (st->width_blocks[ci] + comp.h_samp_factor - 1) / comp.h_samp_factor *
                            comp.h_samp_factor;
    for (JDIMENSION row = 0; row < rows; row += comp.v_samp_factor) {
      JBLOCKARRAY destination_rows = (*st->in.mem->access_virt_barray)(
          reinterpret_cast<j_common_ptr>(&st->in), st->arrays[ci], row, comp.v_samp_factor, TRUE);
      for (int k = 0; k < comp.v_samp_factor; ++k) {
        // Rows past the source's last block row repeat it; they lie outside the image.
        const JDIMENSION source_row =
            std::min<JDIMENSION>(row + k + y_blocks, comp.height_in_blocks - 1);
        JBLOCKARRAY source_rows = (*st->in.mem->access_virt_barray)(
            reinterpret_cast<j_common_ptr>(&st->in), source_arrays[ci], source_row, 1, FALSE);
        for (JDIMENSION col = 0; col < cols; ++col) {
          const JDIMENSION source_col =
              std::min<JDIMENSION>(col + x_blocks, comp.width_in_blocks - 1);
          std::memcpy(destination_rows[k][col], source_rows[0][source_col], sizeof(JBLOCK));
        }
      }
    }
  }
  jpeg_mem_dest(&st->out, &st->buffer, &st->buffer_size);
  jpeg_copy_critical_parameters(&st->in, &st->out);
  st->out.image_width = window.width;
  st->out.image_height = window.height;
  jpeg_write_coefficients(&st->out, st->arrays.data());
  for (auto* marker = st->in.marker_list; marker; marker = marker->next) {
    // The compressor already wrote JFIF and Adobe headers matching the copied parameters.
    if (st->out.write_JFIF_header && marker->marker == JPEG_APP0 && marker->data_length >= 5 &&
        !std::memcmp(marker->data, "JFIF", 5))
      continue;
    if (st->out.write_Adobe_marker && marker->marker == JPEG_APP0 + 14 &&
        marker->data_length >= 5 && !std::memcmp(marker->data, "Adobe", 5))
      continue;
    jpeg_write_marker(&st->out, marker->marker, marker->data, marker->data_length);
  }
  jpeg_finish_compress(&st->out);
  jpeg_finish_decompress(&st->in);
  return true;
}
}  // namespace

int JpegMcuSize(const fs::path& path) {
  {
    std::ifstream stream(path, std::ios::binary);
    if (stream) {
      auto next_byte = [&]() -> int { return stream.get(); };
      if (next_byte() == 0xff && next_byte() == 0xd8) {
        for (;;) {
          int b = next_byte();
          if (b != 0xff)
            break;
          int marker;
          do {
            marker = next_byte();
          } while (marker == 0xff);
          if (marker < 0 || marker == 0xda || marker == 0xd9)
            break;
          if (marker == 0x01 || (marker >= 0xd0 && marker <= 0xd7))
            continue;
          const int hi = next_byte();
          const int lo = next_byte();
          if (hi < 0 || lo < 0)
            break;
          const int seg_len = (hi << 8) | lo;
          if (seg_len < 2)
            break;
          const bool is_sof =
              (marker >= 0xc0 && marker <= 0xc3) || (marker >= 0xc5 && marker <= 0xc7) ||
              (marker >= 0xc9 && marker <= 0xcb) || (marker >= 0xcd && marker <= 0xcf);
          if (is_sof && seg_len >= 8) {
            uint8_t header[6]{};
            if (!stream.read(reinterpret_cast<char*>(header), 6))
              break;
            const int num_comp = int(header[5]);
            if (num_comp > 0 && seg_len >= 8 + 3 * num_comp) {
              std::vector<uint8_t> comp(size_t(3 * num_comp));
              if (stream.read(reinterpret_cast<char*>(comp.data()), std::streamsize(comp.size()))) {
                int max_h = 1, max_v = 1;
                bool valid = true;
                for (int c = 0; c < num_comp; ++c) {
                  const uint8_t hv = comp[size_t(3 * c + 1)];
                  const int h = int(hv >> 4);
                  const int v = int(hv & 0x0f);
                  if (h <= 0 || h > 4 || v <= 0 || v > 4) {
                    valid = false;
                    break;
                  }
                  max_h = std::max(max_h, h);
                  max_v = std::max(max_v, v);
                }
                if (valid)
                  return std::max(max_h, max_v) * DCTSIZE;
              }
            }
            break;
          }
          stream.seekg(std::streamoff(seg_len - 2), std::ios::cur);
          if (!stream)
            break;
        }
      }
    }
  }
  const auto bytes = ReadBytes(path);
  JpegDecompGuard guard;
  int mcu = 0;
  char err[JMSG_LENGTH_MAX]{};
  if (!ReadJpegMcuRaw(bytes.data(), bytes.size(), &guard, &mcu, err))
    throw std::runtime_error(std::string("Cannot read JPEG header: ") + err);
  return mcu;
}
void CropJpeg(const fs::path& source, const fs::path& destination, const CropWindow& window) {
  const auto bytes = ReadBytes(source);
  CropJpegState st;
  char err[JMSG_LENGTH_MAX]{};
  bool bad_window = false;
  if (!CropJpegRaw(bytes.data(), bytes.size(), window, &st, err, &bad_window)) {
    if (bad_window)
      throw std::runtime_error("Crop window is off the JPEG MCU grid or outside " +
                               source.u8string());
    throw std::runtime_error("Cannot crop JPEG " + source.u8string() + ": " + err);
  }
  WriteBytes(destination, st.buffer, st.buffer_size);
}
std::optional<double> ReadJpegExifEv(const fs::path& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream)
    return std::nullopt;
  std::vector<uint8_t> bytes(65536);
  stream.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(bytes.size()));
  bytes.resize(size_t(stream.gcount()));
  if (bytes.size() < 4 || bytes[0] != 0xff || bytes[1] != 0xd8)
    return std::nullopt;
  size_t pos = 2;
  while (pos < bytes.size()) {
    if (bytes[pos] != 0xff)
      return std::nullopt;
    while (pos < bytes.size() && bytes[pos] == 0xff)
      ++pos;
    if (pos >= bytes.size())
      return std::nullopt;
    const uint8_t marker = bytes[pos++];
    if (marker == 0xda || marker == 0xd9)
      return std::nullopt;
    if (marker == 0x01 || (marker >= 0xd0 && marker <= 0xd7))
      continue;
    if (pos + 2 > bytes.size())
      return std::nullopt;
    const size_t seg_len = (size_t(bytes[pos]) << 8) | size_t(bytes[pos + 1]);
    if (seg_len < 2 || pos + seg_len > bytes.size())
      return std::nullopt;
    const size_t payload_off = pos + 2;
    const size_t payload_len = seg_len - 2;
    if (marker == 0xe1 && IsExifApp1(bytes.data() + payload_off, payload_len))
      return ParseTiffExifEv(bytes.data() + payload_off + 6, payload_len - 6);
    pos += seg_len;
  }
  return std::nullopt;
}
void CropMask(const fs::path& source, const fs::path& destination, const CropWindow& window) {
  const Image mask = ReadImage(source, ImageReadMode::Gray);
  if (window.x + window.width > mask.width || window.y + window.height > mask.height)
    throw std::runtime_error("Crop window lies outside mask " + source.u8string());
  const Image cropped = Crop(mask, Rect{window.x, window.y, window.width, window.height});
  WriteImage(destination, cropped, 1);
}
VignettingLut BuildVignettingLut(const Camera& cam,
                                  const std::array<std::array<double, 3>, 3>& vig_coeffs_rgb) {
  const double fx = cam.params[0], fy = cam.params[1], cx = cam.params[2], cy = cam.params[3];
  const double k1 = cam.params[4], k2 = cam.params[5], k3 = cam.params[6], k4 = cam.params[7];
  if (fx <= 0.0 || fy <= 0.0)
    throw std::runtime_error("Invalid camera focal length for photometric export");
  double rd_max_sq = 0.0;
  for (const double px : {0.0, double(cam.width)}) {
    for (const double py : {0.0, double(cam.height)}) {
      const double rx = (px - cx) / fx, ry = (py - cy) / fy;
      rd_max_sq = std::max(rd_max_sq, rx * rx + ry * ry);
    }
  }
  rd_max_sq = std::max(rd_max_sq, 1e-12);
  constexpr double kMaxThetaRad = 80.0 * Pi / 180.0;
  VignettingLut lut;
  lut.rd_max_sq = rd_max_sq;
  lut.rd_sq_scale = double(VignettingLut::kSize) / rd_max_sq;
  for (int ch = 0; ch < 3; ++ch)
    lut.inv_vig[size_t(ch)].assign(VignettingLut::kSize + 1, 1.0f);
  for (int i = 0; i <= VignettingLut::kSize; ++i) {
    const double rd = std::sqrt(rd_max_sq * (double(i) / double(VignettingLut::kSize)));
    double theta = rd;
    if (rd > 1e-12) {
      for (int it = 0; it < 30; ++it) {
        const double t2 = theta * theta;
        const double f = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - rd;
        const double df =
            1.0 + t2 * (3.0 * k1 + t2 * (5.0 * k2 + t2 * (7.0 * k3 + t2 * 9.0 * k4)));
        if (df <= 1e-6) {
          theta = kMaxThetaRad;
          break;
        }
        const double delta = f / df;
        theta -= delta;
        if (theta >= kMaxThetaRad) {
          theta = kMaxThetaRad;
          break;
        }
        if (std::abs(delta) < 1e-10)
          break;
      }
    }
    const double rho = std::clamp(theta / kMaxThetaRad, 0.0, 1.0);
    const double r2 = rho * rho;
    for (int ch = 0; ch < 3; ++ch) {
      const auto& vc = vig_coeffs_rgb[size_t(ch)];
      const double vig =
          std::clamp(std::exp2(vc[0] * r2 + vc[1] * r2 * r2 + vc[2] * r2 * r2 * r2), 0.40, 1.05);
      lut.inv_vig[size_t(ch)][size_t(i)] = float(1.0 / vig);
    }
  }
  return lut;
}
VignettingMap BuildVignettingMap(const Camera& cam,
                                  const std::array<std::array<double, 3>, 3>& vig_coeffs_rgb,
                                  const std::optional<CropWindow>& window,
                                  const VignettingLut* precomputed_lut) {
  std::optional<VignettingLut> local_lut;
  const VignettingLut* lut = precomputed_lut;
  if (!lut) {
    local_lut = BuildVignettingLut(cam, vig_coeffs_rgb);
    lut = &*local_lut;
  }
  const int wx = window ? window->x : 0;
  const int wy = window ? window->y : 0;
  const int out_w = window ? window->width : cam.width;
  const int out_h = window ? window->height : cam.height;
  if (wx < 0 || wy < 0 || out_w <= 0 || out_h <= 0 || wx + out_w > cam.width ||
      wy + out_h > cam.height)
    throw std::runtime_error("Vignetting map window lies outside camera bounds");
  const double fx = cam.params[0], fy = cam.params[1], cx = cam.params[2], cy = cam.params[3];
  const double rd_sq_scale = lut->rd_sq_scale;
  VignettingMap map;
  map.width = out_w;
  map.height = out_h;
  map.inv_vig_rgb.resize(size_t(out_w) * size_t(out_h) * 3);
  for (int y = 0; y < out_h; ++y) {
    float* dst = map.inv_vig_rgb.data() + size_t(y) * size_t(out_w) * 3;
    const double dy = (double(wy + y) + 0.5 - cy) / fy;
    const double dy2 = dy * dy;
    for (int x = 0; x < out_w; ++x) {
      const double dx = (double(wx + x) + 0.5 - cx) / fx;
      const double rd2 = dx * dx + dy2;
      const double fidx = std::min(rd2 * rd_sq_scale, double(VignettingLut::kSize));
      const int idx0 = std::min(int(fidx), VignettingLut::kSize - 1);
      const float frac = float(fidx - double(idx0));
      dst[size_t(x) * 3 + 0] = lut->inv_vig[0][size_t(idx0)] * (1.0f - frac) +
                               lut->inv_vig[0][size_t(idx0 + 1)] * frac;
      dst[size_t(x) * 3 + 1] = lut->inv_vig[1][size_t(idx0)] * (1.0f - frac) +
                               lut->inv_vig[1][size_t(idx0 + 1)] * frac;
      dst[size_t(x) * 3 + 2] = lut->inv_vig[2][size_t(idx0)] * (1.0f - frac) +
                               lut->inv_vig[2][size_t(idx0 + 1)] * frac;
    }
  }
  return map;
}
void ExportNormalizedJpeg(const fs::path& source, const fs::path& destination,
                          const std::optional<CropWindow>& window,
                          const PhotometricCorrection& correction, int jpeg_quality,
                          const VignettingLut* precomputed_lut,
                          const VignettingMap* precomputed_map,
                          const std::function<void(ImageView)>& on_normalized_rgb) {
  static const std::array<float, 256> kSrgbToLin = [] {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) {
      const double c = double(i) / 255.0;
      t[size_t(i)] = float(c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4));
    }
    return t;
  }();
  static constexpr int kLinLutSize = 16384;
  static const std::vector<uint8_t> kLinToSrgb = []() {
    std::vector<uint8_t> t(kLinLutSize + 1);
    for (int i = 0; i <= kLinLutSize; ++i) {
      const double x = double(i) / double(kLinLutSize);
      const double s = x <= 0.0031308 ? 12.92 * x : 1.055 * std::pow(x, 1.0 / 2.4) - 0.055;
      t[size_t(i)] = static_cast<uint8_t>(std::clamp(std::lround(s * 255.0), 0L, 255L));
    }
    return t;
  }();

  const auto& cam = correction.source_camera;
  const double fx = cam.params[0], fy = cam.params[1], cx = cam.params[2], cy = cam.params[3];

  struct SavedMarker {
    uint8_t marker = 0;
    std::vector<uint8_t> data;
  };
  struct DecodeNormState {
    JpegError error{};
    jpeg_decompress_struct in{};
    bool created = false;
    int src_w = 0;
    int src_h = 0;
    int components = 0;
    std::array<int, 3> h_samp{2, 1, 1};
    std::array<int, 3> v_samp{2, 1, 1};
    std::vector<uint8_t> decoded_rgb;
    std::vector<SavedMarker> markers;
    ~DecodeNormState() {
      if (created)
        jpeg_destroy_decompress(&in);
    }
  };
  struct DecodeNormHelper {
    static GEOSUN_NOINLINE bool Run(const uint8_t* bytes, size_t size, int expect_w, int expect_h,
                                    DecodeNormState* st, char* err_buf, bool* bad_geom) {
      st->in.err = jpeg_std_error(&st->error.manager);
      st->error.manager.error_exit = JpegExit;
      if (setjmp(st->error.jump)) {
        std::memcpy(err_buf, st->error.message, JMSG_LENGTH_MAX);
        return false;
      }
      jpeg_create_decompress(&st->in);
      st->created = true;
      jpeg_mem_src(&st->in, bytes, static_cast<unsigned long>(size));
      jpeg_save_markers(&st->in, JPEG_COM, 0xffff);
      for (int m = 0; m < 16; ++m)
        jpeg_save_markers(&st->in, JPEG_APP0 + m, 0xffff);
      jpeg_read_header(&st->in, TRUE);
      if (st->in.num_components == 3 && st->in.jpeg_color_space == JCS_YCbCr && st->in.comp_info) {
        for (int ci = 0; ci < 3; ++ci) {
          st->h_samp[size_t(ci)] = std::clamp(st->in.comp_info[ci].h_samp_factor, 1, 2);
          st->v_samp[size_t(ci)] = std::clamp(st->in.comp_info[ci].v_samp_factor, 1, 2);
        }
      }
      st->in.out_color_space = JCS_RGB;
      jpeg_start_decompress(&st->in);
      st->src_w = int(st->in.output_width);
      st->src_h = int(st->in.output_height);
      st->components = int(st->in.output_components);
      if (st->components != 3 || st->src_w != expect_w || st->src_h != expect_h) {
        *bad_geom = true;
        return false;
      }
      st->decoded_rgb.resize(size_t(st->src_w) * size_t(st->src_h) * 3);
      const size_t src_row_bytes = size_t(st->src_w) * 3;
      JSAMPROW row_ptrs[16]{};
      while (st->in.output_scanline < st->in.output_height) {
        const JDIMENSION batch =
            std::min<JDIMENSION>(16, st->in.output_height - st->in.output_scanline);
        for (JDIMENSION k = 0; k < batch; ++k)
          row_ptrs[k] = st->decoded_rgb.data() + size_t(st->in.output_scanline + k) * src_row_bytes;
        jpeg_read_scanlines(&st->in, row_ptrs, batch);
      }
      jpeg_finish_decompress(&st->in);
      return true;
    }
  };

  const auto bytes = ReadBytes(source);
  DecodeNormState dec;
  char err[JMSG_LENGTH_MAX]{};
  bool bad_geom = false;
  if (!DecodeNormHelper::Run(bytes.data(), bytes.size(), cam.width, cam.height, &dec, err,
                             &bad_geom)) {
    if (bad_geom)
      throw std::runtime_error("Unexpected image geometry/channels in " + source.u8string());
    throw std::runtime_error("Cannot normalize JPEG " + source.u8string() + ": " + err);
  }
  for (auto* marker = dec.in.marker_list; marker; marker = marker->next) {
    if (marker->marker == JPEG_APP0 + 1 && IsExifApp1(marker->data, marker->data_length))
      continue;
    SavedMarker saved;
    saved.marker = marker->marker;
    saved.data.assign(marker->data, marker->data + marker->data_length);
    dec.markers.push_back(std::move(saved));
  }
  const int src_w = dec.src_w, src_h = dec.src_h;
  const auto& decoded_rgb = dec.decoded_rgb;
  const int wx = window ? window->x : 0;
  const int wy = window ? window->y : 0;
  const int out_w = window ? window->width : src_w;
  const int out_h = window ? window->height : src_h;
  if (wx < 0 || wy < 0 || out_w <= 0 || out_h <= 0 || wx + out_w > src_w || wy + out_h > src_h)
    throw std::runtime_error("Crop window lies outside " + source.u8string());

  if (!std::isfinite(correction.pixel_ev_shift) ||
      !std::isfinite(correction.wb_gains[0]) || !std::isfinite(correction.wb_gains[1]) ||
      !std::isfinite(correction.wb_gains[2]) || correction.wb_gains[0] < 0.0 ||
      correction.wb_gains[1] < 0.0 || correction.wb_gains[2] < 0.0)
    throw std::runtime_error("Invalid photometric correction gains for " + source.u8string());
  const float exp_gain = float(std::exp2(-correction.pixel_ev_shift));
  if (!std::isfinite(exp_gain) || exp_gain < 0.0f)
    throw std::runtime_error("Invalid exposure gain for " + source.u8string());
  std::vector<uint8_t> out_rgb(size_t(out_w) * size_t(out_h) * 3);
  const float wb_r = float(correction.wb_gains[0]);
  const float wb_g = float(correction.wb_gains[1]);
  const float wb_b = float(correction.wb_gains[2]);
  const bool highlight_wb_enabled = (wb_r > 0.0f && wb_g > 0.0f && wb_b > 0.0f);
  const float wb_sat = std::max({1.0f, wb_r, wb_g, wb_b});
  auto soft_knee = [](float v) -> float {
    constexpr float kKnee = 0.92f;
    constexpr float kHeadroom = 1.0f - kKnee;
    if (!(v > 0.0f))
      return 0.0f;
    if (v <= kKnee)
      return v;
    if (!std::isfinite(v))
      return 1.0f;
    const float over = v - kKnee;
    return std::clamp(kKnee + kHeadroom * (over / (over + kHeadroom)), 0.0f, 1.0f);
  };
  // Smoothly blend per-channel WB gains toward wb_sat = max(1, wb_r, wb_g, wb_b) only when all 3
  // channels are near sensor full-well (min_lin > 0.88, ~sRGB 241..253). Because wb_sat >= wb_c
  // for every channel, per-channel output stays strictly monotonic (no highlight inversion) while
  // clipped white pixels stay neutral instead of acquiring a downward-scaled WB color cast.
  auto write_normalized_pixel = [&](uint8_t r_u8, uint8_t g_u8, uint8_t b_u8,
                                    float iv_r, float iv_g, float iv_b, uint8_t* dst) {
    constexpr float kSatLoLin = 0.88f;
    constexpr float kSatHiLin = 0.985f;
    constexpr float kInvSatSpan = 1.0f / (kSatHiLin - kSatLoLin);
    const float sr = kSrgbToLin[r_u8];
    const float sg = kSrgbToLin[g_u8];
    const float sb = kSrgbToLin[b_u8];
    const float min_lin = std::min({sr, sg, sb});
    float er = wb_r, eg = wb_g, eb = wb_b;
    if (highlight_wb_enabled && min_lin > kSatLoLin) {
      const float u = std::min(1.0f, (min_lin - kSatLoLin) * kInvSatSpan);
      const float t = u * u * (3.0f - 2.0f * u);
      er += t * (wb_sat - wb_r);
      eg += t * (wb_sat - wb_g);
      eb += t * (wb_sat - wb_b);
    }
    const float lr = soft_knee(sr * exp_gain * er * iv_r);
    const float lg = soft_knee(sg * exp_gain * eg * iv_g);
    const float lb = soft_knee(sb * exp_gain * eb * iv_b);
    dst[0] = kLinToSrgb[size_t(lr * float(kLinLutSize) + 0.5f)];
    dst[1] = kLinToSrgb[size_t(lg * float(kLinLutSize) + 0.5f)];
    dst[2] = kLinToSrgb[size_t(lb * float(kLinLutSize) + 0.5f)];
  };

  const bool use_map = precomputed_map && precomputed_map->width == out_w &&
                        precomputed_map->height == out_h &&
                        precomputed_map->inv_vig_rgb.size() == size_t(out_w) * size_t(out_h) * 3;
  if (use_map) {
    for (int y = 0; y < out_h; ++y) {
      const uint8_t* src_row = decoded_rgb.data() + (size_t(wy + y) * size_t(src_w) + size_t(wx)) * 3;
      const float* iv_row = precomputed_map->inv_vig_rgb.data() + size_t(y) * size_t(out_w) * 3;
      uint8_t* dst_row = out_rgb.data() + size_t(y) * size_t(out_w) * 3;
      for (int x = 0; x < out_w; ++x) {
        const size_t px_off = size_t(x) * 3;
        write_normalized_pixel(src_row[px_off + 0], src_row[px_off + 1], src_row[px_off + 2],
                               iv_row[px_off + 0], iv_row[px_off + 1], iv_row[px_off + 2],
                               dst_row + px_off);
      }
    }
  } else {
    std::optional<VignettingLut> local_lut;
    const VignettingLut* lut = precomputed_lut;
    if (!lut) {
      local_lut = BuildVignettingLut(cam, correction.vig_coeffs_rgb);
      lut = &*local_lut;
    }
    const double rd_sq_scale = lut->rd_sq_scale;
    for (int y = 0; y < out_h; ++y) {
      const uint8_t* src_row =
          decoded_rgb.data() + (size_t(wy + y) * size_t(src_w) + size_t(wx)) * 3;
      uint8_t* dst_row = out_rgb.data() + size_t(y) * size_t(out_w) * 3;
      const double dy = (double(wy + y) + 0.5 - cy) / fy;
      const double dy2 = dy * dy;
      for (int x = 0; x < out_w; ++x) {
        const double dx = (double(wx + x) + 0.5 - cx) / fx;
        const double rd2 = dx * dx + dy2;
        const double fidx = std::min(rd2 * rd_sq_scale, double(VignettingLut::kSize));
        const int idx0 = std::min(int(fidx), VignettingLut::kSize - 1);
        const float frac = float(fidx - double(idx0));
        const float iv_r = lut->inv_vig[0][size_t(idx0)] * (1.0f - frac) +
                           lut->inv_vig[0][size_t(idx0 + 1)] * frac;
        const float iv_g = lut->inv_vig[1][size_t(idx0)] * (1.0f - frac) +
                           lut->inv_vig[1][size_t(idx0 + 1)] * frac;
        const float iv_b = lut->inv_vig[2][size_t(idx0)] * (1.0f - frac) +
                           lut->inv_vig[2][size_t(idx0 + 1)] * frac;

        const size_t px_off = size_t(x) * 3;
        write_normalized_pixel(src_row[px_off + 0], src_row[px_off + 1], src_row[px_off + 2],
                               iv_r, iv_g, iv_b, dst_row + px_off);
      }
    }
  }

  if (on_normalized_rgb)
    on_normalized_rgb(ImageView{out_rgb.data(), out_w, out_h, 3, PixelType::U8});

  struct EncodeNormState {
    JpegError error{};
    jpeg_compress_struct out{};
    bool created = false;
    unsigned char* buffer = nullptr;
    unsigned long buffer_size = 0;
    ~EncodeNormState() {
      if (created)
        jpeg_destroy_compress(&out);
      if (buffer)
        std::free(buffer);
    }
  };
  struct EncodeNormHelper {
    static GEOSUN_NOINLINE bool Run(const uint8_t* rgb_ptr, int w, int h, int quality,
                                    const std::array<int, 3>& h_samp,
                                    const std::array<int, 3>& v_samp,
                                    const std::vector<SavedMarker>* markers, EncodeNormState* st,
                                    char* err_buf) {
      st->out.err = jpeg_std_error(&st->error.manager);
      st->error.manager.error_exit = JpegExit;
      if (setjmp(st->error.jump)) {
        std::memcpy(err_buf, st->error.message, JMSG_LENGTH_MAX);
        return false;
      }
      jpeg_create_compress(&st->out);
      st->created = true;
      jpeg_mem_dest(&st->out, &st->buffer, &st->buffer_size);
      st->out.image_width = JDIMENSION(w);
      st->out.image_height = JDIMENSION(h);
      st->out.input_components = 3;
      st->out.in_color_space = JCS_RGB;
      jpeg_set_defaults(&st->out);
      jpeg_set_quality(&st->out, std::clamp(quality, 1, 100), TRUE);
      if (st->out.num_components == 3 && st->out.comp_info) {
        for (int ci = 0; ci < 3; ++ci) {
          st->out.comp_info[ci].h_samp_factor = h_samp[size_t(ci)];
          st->out.comp_info[ci].v_samp_factor = v_samp[size_t(ci)];
        }
      }
      jpeg_start_compress(&st->out, TRUE);
      for (const auto& marker : *markers) {
        if (st->out.write_JFIF_header && marker.marker == JPEG_APP0 && marker.data.size() >= 5 &&
            !std::memcmp(marker.data.data(), "JFIF", 5))
          continue;
        if (st->out.write_Adobe_marker && marker.marker == JPEG_APP0 + 14 &&
            marker.data.size() >= 5 && !std::memcmp(marker.data.data(), "Adobe", 5))
          continue;
        jpeg_write_marker(&st->out, marker.marker, marker.data.data(),
                          static_cast<unsigned int>(marker.data.size()));
      }
      const size_t out_row_bytes = size_t(w) * 3;
      JSAMPROW row_ptrs[16]{};
      while (st->out.next_scanline < st->out.image_height) {
        const JDIMENSION batch =
            std::min<JDIMENSION>(16, st->out.image_height - st->out.next_scanline);
        for (JDIMENSION k = 0; k < batch; ++k)
          row_ptrs[k] =
              const_cast<uint8_t*>(rgb_ptr + size_t(st->out.next_scanline + k) * out_row_bytes);
        jpeg_write_scanlines(&st->out, row_ptrs, batch);
      }
      jpeg_finish_compress(&st->out);
      return true;
    }
  };

  EncodeNormState enc;
  if (!EncodeNormHelper::Run(out_rgb.data(), out_w, out_h, jpeg_quality, dec.h_samp, dec.v_samp,
                             &dec.markers, &enc, err))
    throw std::runtime_error("Cannot normalize JPEG " + source.u8string() + ": " + err);
  WriteBytes(destination, enc.buffer, enc.buffer_size);
}
}  // namespace geosun
