#include "gpu/nvjpeg_codec.h"
#include "core/hardware_profile.h"
#include "gpu/device_cuda.h"
#include <algorithm>
#include <csetjmp>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <nvjpeg.h>
#include <stdexcept>
#include <string>
extern "C" {
#include <jpeglib.h>
#include <jerror.h>
}

#ifdef _MSC_VER
#define GEOSUN_NVJPEG_NOINLINE __declspec(noinline)
#else
#define GEOSUN_NVJPEG_NOINLINE __attribute__((noinline))
#endif

namespace geosun {
namespace nvjpeg_cuda {
void LaunchYuvToRgbi(const uint8_t* y_plane, int y_pitch, const uint8_t* cb_plane, int cb_w,
                     int cb_h, const uint8_t* cr_plane, int cr_w, int cr_h, uint8_t* dst_rgb,
                     int w, int h, int h_ratio, int v_ratio, cudaStream_t stream);
void LaunchRgbiToYuv(const uint8_t* rgb, uint8_t* y_out, uint8_t* cb_out, uint8_t* cr_out, int w,
                     int h, int cw, int ch, int h_step, int v_step, cudaStream_t stream);
}  // namespace nvjpeg_cuda

namespace {

bool IsExifApp1Payload(const uint8_t* data, size_t size) noexcept {
  return size >= 6 && std::memcmp(data, "Exif\0\0", 6) == 0;
}

bool IsJfifApp0Payload(const uint8_t* data, size_t size) noexcept {
  return size >= 5 && std::memcmp(data, "JFIF\0", 5) == 0;
}

bool IsAdobeApp14Payload(const uint8_t* data, size_t size) noexcept {
  return size >= 5 && std::memcmp(data, "Adobe", 5) == 0;
}

bool IsSofMarker(uint8_t marker) noexcept {
  return (marker >= 0xC0 && marker <= 0xC3) || (marker >= 0xC5 && marker <= 0xC7) ||
         (marker >= 0xC9 && marker <= 0xCB) || (marker >= 0xCD && marker <= 0xCF);
}

bool IsAppOrComMarker(uint8_t marker) noexcept {
  return (marker >= 0xE0 && marker <= 0xEF) || marker == 0xFE;
}

uint16_t ReadBe16(const uint8_t* p) noexcept {
  return uint16_t((uint16_t(p[0]) << 8) | uint16_t(p[1]));
}

void AppendBe16(std::vector<uint8_t>& out, uint16_t v) {
  out.push_back(uint8_t((v >> 8) & 0xFFu));
  out.push_back(uint8_t(v & 0xFFu));
}

bool TryMapNvJpegSubsampling(const JpegHeaderScan& hdr, nvjpegChromaSubsampling_t& out_css) noexcept {
  if (hdr.components != 3)
    return false;
  if (hdr.h_samp == std::array<int, 3>{1, 1, 1} && hdr.v_samp == std::array<int, 3>{1, 1, 1}) {
    out_css = NVJPEG_CSS_444;
    return true;
  }
  if (hdr.h_samp == std::array<int, 3>{2, 1, 1} && hdr.v_samp == std::array<int, 3>{1, 1, 1}) {
    out_css = NVJPEG_CSS_422;
    return true;
  }
  if (hdr.h_samp == std::array<int, 3>{2, 1, 1} && hdr.v_samp == std::array<int, 3>{2, 1, 1}) {
    out_css = NVJPEG_CSS_420;
    return true;
  }
  return false;
}

const char* NvJpegStatusString(nvjpegStatus_t status) noexcept {
  switch (status) {
    case NVJPEG_STATUS_SUCCESS:
      return "NVJPEG_STATUS_SUCCESS";
    case NVJPEG_STATUS_NOT_INITIALIZED:
      return "NVJPEG_STATUS_NOT_INITIALIZED";
    case NVJPEG_STATUS_INVALID_PARAMETER:
      return "NVJPEG_STATUS_INVALID_PARAMETER";
    case NVJPEG_STATUS_BAD_JPEG:
      return "NVJPEG_STATUS_BAD_JPEG";
    case NVJPEG_STATUS_JPEG_NOT_SUPPORTED:
      return "NVJPEG_STATUS_JPEG_NOT_SUPPORTED";
    case NVJPEG_STATUS_ALLOCATOR_FAILURE:
      return "NVJPEG_STATUS_ALLOCATOR_FAILURE";
    case NVJPEG_STATUS_EXECUTION_FAILED:
      return "NVJPEG_STATUS_EXECUTION_FAILED";
    case NVJPEG_STATUS_ARCH_MISMATCH:
      return "NVJPEG_STATUS_ARCH_MISMATCH";
    case NVJPEG_STATUS_INTERNAL_ERROR:
      return "NVJPEG_STATUS_INTERNAL_ERROR";
    case NVJPEG_STATUS_IMPLEMENTATION_NOT_SUPPORTED:
      return "NVJPEG_STATUS_IMPLEMENTATION_NOT_SUPPORTED";
    case NVJPEG_STATUS_INCOMPLETE_BITSTREAM:
      return "NVJPEG_STATUS_INCOMPLETE_BITSTREAM";
    default:
      return "NVJPEG_STATUS_UNKNOWN";
  }
}

bool IsDecodeFallbackStatus(nvjpegStatus_t status) noexcept {
  return status == NVJPEG_STATUS_JPEG_NOT_SUPPORTED ||
         status == NVJPEG_STATUS_IMPLEMENTATION_NOT_SUPPORTED ||
         status == NVJPEG_STATUS_BAD_JPEG || status == NVJPEG_STATUS_INCOMPLETE_BITSTREAM;
}

bool IsEncodeFallbackStatus(nvjpegStatus_t status) noexcept {
  return status == NVJPEG_STATUS_JPEG_NOT_SUPPORTED ||
         status == NVJPEG_STATUS_IMPLEMENTATION_NOT_SUPPORTED;
}

bool IsFatalCudaError(cudaError_t err) noexcept {
  switch (err) {
    case cudaErrorIllegalAddress:
    case cudaErrorLaunchFailure:
    case cudaErrorIllegalInstruction:
    case cudaErrorMisalignedAddress:
    case cudaErrorAssert:
    case cudaErrorHardwareStackError:
    case cudaErrorUnknown:
    case cudaErrorDeviceUninitialized:
    case cudaErrorContextIsDestroyed:
      return true;
    default:
      return false;
  }
}

void ThrowIfFatalCuda() {
  const cudaError_t err = cudaPeekAtLastError();
  if (IsFatalCudaError(err))
    throw std::runtime_error(std::string("Fatal CUDA error: ") + cudaGetErrorString(err));
}

class ScopedCudaDevice {
 public:
  explicit ScopedCudaDevice(int target_device) : prev_device_(target_device) {
    const cudaError_t prior = cudaPeekAtLastError();
    if (IsFatalCudaError(prior))
      throw std::runtime_error(std::string("Fatal CUDA error: ") + cudaGetErrorString(prior));
    int cur = -1;
    const cudaError_t get_err = cudaGetDevice(&cur);
    if (get_err == cudaSuccess) {
      prev_device_ = cur;
      if (cur != target_device) {
        CudaCheck(cudaSetDevice(target_device));
        restore_ = true;
      }
    } else {
      if (IsFatalCudaError(get_err))
        throw std::runtime_error(std::string("Fatal CUDA error: ") + cudaGetErrorString(get_err));
      (void)cudaGetLastError();
      CudaCheck(cudaSetDevice(target_device));
    }
  }
  ~ScopedCudaDevice() {
    if (restore_ && !IsFatalCudaError(cudaPeekAtLastError()))
      (void)cudaSetDevice(prev_device_);
  }
  ScopedCudaDevice(const ScopedCudaDevice&) = delete;
  ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;

 private:
  int prev_device_ = 0;
  bool restore_ = false;
};

size_t CheckedRgbBytes(int w, int h) {
  if (w <= 0 || h <= 0)
    throw std::runtime_error("Invalid RGB image dimensions");
  const size_t uw = size_t(w);
  const size_t uh = size_t(h);
  if (uw > std::numeric_limits<size_t>::max() / 3 ||
      uh > std::numeric_limits<size_t>::max() / (uw * 3))
    throw std::overflow_error("RGB buffer size overflow");
  return uw * uh * 3;
}

// Fast header pre-check before nvJPEG decode to avoid color-space misinterpretation on
// Adobe RGB/YCCK, RGB component IDs, or non-8-bit frames.
bool HasUnsupportedNvJpegDecodeHeader(const uint8_t* bytes, size_t size) noexcept {
  if (!bytes || size < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8)
    return false;
  bool has_adobe = false;
  uint8_t adobe_transform = 0;
  bool is_rgb_ids = false;
  int precision = 0;
  int comps = 0;
  size_t pos = 2;
  while (pos < size) {
    if (bytes[pos] != 0xFF)
      return false;
    while (pos < size && bytes[pos] == 0xFF)
      ++pos;
    if (pos >= size)
      return false;
    const uint8_t marker = bytes[pos++];
    if (marker == 0xDA || marker == 0xD9)
      break;
    if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7))
      continue;
    if (pos + 2 > size)
      return false;
    const size_t seg_len = ReadBe16(bytes + pos);
    if (seg_len < 2 || pos + seg_len > size)
      return false;
    const uint8_t* payload = bytes + pos + 2;
    const size_t payload_len = seg_len - 2;
    if (marker == 0xEE && IsAdobeApp14Payload(payload, payload_len) && payload_len >= 12) {
      has_adobe = true;
      adobe_transform = payload[11];
    } else if (IsSofMarker(marker) && payload_len >= 6) {
      precision = payload[0];
      comps = payload[5];
      if (comps == 3 && payload_len >= 6 + 9) {
        const uint8_t c0 = payload[6];
        const uint8_t c1 = payload[9];
        const uint8_t c2 = payload[12];
        is_rgb_ids = (c0 == 'R' && c1 == 'G' && c2 == 'B');
      }
    }
    pos += seg_len;
  }
  if (comps != 3 || precision != 8)
    return true;
  if (is_rgb_ids)
    return true;
  if (has_adobe && adobe_transform != 1)
    return true;
  return false;
}

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
struct CpuJpegError {
  jpeg_error_mgr mgr;
  std::jmp_buf jmp;
  char message[JMSG_LENGTH_MAX];
  char warn_message[JMSG_LENGTH_MAX];
  bool fatal_warning = false;
  bool saw_eof = false;
  JDIMENSION first_eof_scanline = 0;
};
#ifdef _MSC_VER
#pragma warning(pop)
#endif

void CpuJpegErrorExit(j_common_ptr info) {
  auto* err = reinterpret_cast<CpuJpegError*>(info->err);
  (*info->err->format_message)(info, err->message);
  std::longjmp(err->jmp, 1);
}

void CpuJpegOutputMessageNoOp(j_common_ptr) {}

void CpuJpegEmitMessage(j_common_ptr info, int msg_level) {
  if (msg_level >= 0)
    return;
  auto* err = reinterpret_cast<CpuJpegError*>(info->err);
  const int code = info->err->msg_code;
  // fill_mem_input_buffer appends a synthetic 0xFF 0xD9 (JPEG_EOI) immediately after emitting
  // JWRN_JPEG_EOF, which causes jdhuff/jdmarker to emit JWRN_HIT_MARKER / JWRN_MUST_RESYNC with
  // unread_marker == JPEG_EOI; treat only pre-EOF or non-EOI marker warnings as fatal.
  const bool synthetic_eof_eoi =
      err->saw_eof && info->is_decompressor &&
      reinterpret_cast<j_decompress_ptr>(info)->unread_marker == JPEG_EOI;
  if (code == JWRN_HUFF_BAD_CODE || code == JWRN_ARITH_BAD_CODE ||
      ((code == JWRN_HIT_MARKER || code == JWRN_MUST_RESYNC) && !synthetic_eof_eoi)) {
    if (!err->fatal_warning) {
      err->fatal_warning = true;
      (*info->err->format_message)(info, err->warn_message);
    }
  } else if (code == JWRN_JPEG_EOF) {
    if (!err->saw_eof) {
      err->saw_eof = true;
      err->first_eof_scanline =
          info->is_decompressor ? reinterpret_cast<j_decompress_ptr>(info)->output_scanline : 0;
      if (!err->fatal_warning)
        (*info->err->format_message)(info, err->warn_message);
    }
  }
}

struct CpuDecompGuard {
  CpuJpegError err{};
  jpeg_decompress_struct cinfo{};
  bool created = false;
  ~CpuDecompGuard() {
    if (created)
      jpeg_destroy_decompress(&cinfo);
  }
};

struct CpuCompGuard {
  CpuJpegError err{};
  jpeg_compress_struct cinfo{};
  bool created = false;
  unsigned char* mem_buf = nullptr;
  unsigned long mem_size = 0;
  ~CpuCompGuard() {
    if (created)
      jpeg_destroy_compress(&cinfo);
    if (mem_buf)
      std::free(mem_buf);
  }
};

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4611)
#endif
GEOSUN_NVJPEG_NOINLINE bool CpuDecodeRgbRaw(CpuDecompGuard* guard, const uint8_t* bytes,
                                            size_t size, int* out_w, int* out_h,
                                            std::vector<uint8_t>* out_rgb, char* err_buf) {
  if (size > std::numeric_limits<unsigned long>::max()) {
    std::snprintf(err_buf, JMSG_LENGTH_MAX, "JPEG buffer exceeds libjpeg limit");
    return false;
  }
  guard->err.fatal_warning = false;
  guard->err.saw_eof = false;
  guard->err.first_eof_scanline = 0;
  guard->err.warn_message[0] = '\0';
  guard->cinfo.err = jpeg_std_error(&guard->err.mgr);
  guard->err.mgr.error_exit = CpuJpegErrorExit;
  guard->err.mgr.output_message = CpuJpegOutputMessageNoOp;
  guard->err.mgr.emit_message = CpuJpegEmitMessage;
  if (setjmp(guard->err.jmp)) {
    std::memcpy(err_buf, guard->err.message, JMSG_LENGTH_MAX);
    return false;
  }
  jpeg_create_decompress(&guard->cinfo);
  guard->created = true;
  jpeg_mem_src(&guard->cinfo, bytes, static_cast<unsigned long>(size));
  if (jpeg_read_header(&guard->cinfo, TRUE) != JPEG_HEADER_OK) {
    std::snprintf(err_buf, JMSG_LENGTH_MAX, "Invalid JPEG header");
    return false;
  }
  guard->cinfo.out_color_space = JCS_RGB;
  jpeg_start_decompress(&guard->cinfo);
  if (guard->cinfo.output_components != 3 || guard->cinfo.output_width == 0 ||
      guard->cinfo.output_height == 0) {
    std::snprintf(err_buf, JMSG_LENGTH_MAX, "Unsupported JPEG output components or dimensions");
    return false;
  }
  const int w = int(guard->cinfo.output_width);
  const int h = int(guard->cinfo.output_height);
  *out_w = w;
  *out_h = h;
  const size_t row_bytes = size_t(w) * 3;
  out_rgb->resize(row_bytes * size_t(h));
  const uint64_t min_intact_scanline = (uint64_t(guard->cinfo.output_height) * 4u) / 5u;
  auto has_rejected_warning = [&]() -> bool {
    if (guard->err.fatal_warning) {
      std::memcpy(err_buf, guard->err.warn_message, JMSG_LENGTH_MAX);
      return true;
    }
    if (guard->err.saw_eof && uint64_t(guard->err.first_eof_scanline) <= min_intact_scanline) {
      std::snprintf(err_buf, JMSG_LENGTH_MAX, "%.160s (scanline %u/%u)", guard->err.warn_message,
                    static_cast<unsigned>(guard->err.first_eof_scanline),
                    static_cast<unsigned>(guard->cinfo.output_height));
      return true;
    }
    return false;
  };
  if (has_rejected_warning())
    return false;
  JSAMPROW rows[16]{};
  while (guard->cinfo.output_scanline < guard->cinfo.output_height) {
    const JDIMENSION batch =
        std::min<JDIMENSION>(16, guard->cinfo.output_height - guard->cinfo.output_scanline);
    for (JDIMENSION k = 0; k < batch; ++k)
      rows[k] = out_rgb->data() + size_t(guard->cinfo.output_scanline + k) * row_bytes;
    jpeg_read_scanlines(&guard->cinfo, rows, batch);
    if (has_rejected_warning())
      return false;
  }
  jpeg_finish_decompress(&guard->cinfo);
  if (has_rejected_warning())
    return false;
  if (guard->err.saw_eof) {
    DeliveryLog("WARNING: JPEG trailing EOF at scanline " +
                std::to_string(guard->err.first_eof_scanline) + "/" +
                std::to_string(guard->cinfo.output_height) +
                " (>80% intact); decoded via CPU fallback");
  }
  return true;
}

GEOSUN_NVJPEG_NOINLINE bool CpuEncodeRgbRaw(CpuCompGuard* guard, const uint8_t* rgb, int w, int h,
                                            int quality, const std::array<int, 3>& h_samp,
                                            const std::array<int, 3>& v_samp, bool custom_samp,
                                            char* err_buf) {
  guard->err.fatal_warning = false;
  guard->err.saw_eof = false;
  guard->err.first_eof_scanline = 0;
  guard->err.warn_message[0] = '\0';
  guard->cinfo.err = jpeg_std_error(&guard->err.mgr);
  guard->err.mgr.error_exit = CpuJpegErrorExit;
  guard->err.mgr.output_message = CpuJpegOutputMessageNoOp;
  guard->err.mgr.emit_message = CpuJpegEmitMessage;
  if (setjmp(guard->err.jmp)) {
    std::memcpy(err_buf, guard->err.message, JMSG_LENGTH_MAX);
    return false;
  }
  jpeg_create_compress(&guard->cinfo);
  guard->created = true;
  jpeg_mem_dest(&guard->cinfo, &guard->mem_buf, &guard->mem_size);
  guard->cinfo.image_width = JDIMENSION(w);
  guard->cinfo.image_height = JDIMENSION(h);
  guard->cinfo.input_components = 3;
  guard->cinfo.in_color_space = JCS_RGB;
  jpeg_set_defaults(&guard->cinfo);
  jpeg_set_quality(&guard->cinfo, quality, TRUE);
  if (custom_samp && guard->cinfo.num_components == 3 && guard->cinfo.comp_info) {
    for (int ci = 0; ci < 3; ++ci) {
      guard->cinfo.comp_info[ci].h_samp_factor = std::clamp(h_samp[size_t(ci)], 1, 4);
      guard->cinfo.comp_info[ci].v_samp_factor = std::clamp(v_samp[size_t(ci)], 1, 4);
    }
  }
  jpeg_start_compress(&guard->cinfo, TRUE);
  const size_t row_bytes = size_t(w) * 3;
  JSAMPROW rows[16]{};
  while (guard->cinfo.next_scanline < guard->cinfo.image_height) {
    const JDIMENSION batch =
        std::min<JDIMENSION>(16, guard->cinfo.image_height - guard->cinfo.next_scanline);
    for (JDIMENSION k = 0; k < batch; ++k)
      rows[k] = const_cast<uint8_t*>(rgb + size_t(guard->cinfo.next_scanline + k) * row_bytes);
    jpeg_write_scanlines(&guard->cinfo, rows, batch);
  }
  jpeg_finish_compress(&guard->cinfo);
  return true;
}
#ifdef _MSC_VER
#pragma warning(pop)
#endif

std::vector<uint8_t> BuildProbeJpeg16x16() {
  constexpr int kDim = 16;
  std::vector<uint8_t> rgb(size_t(kDim) * size_t(kDim) * 3);
  for (int y = 0; y < kDim; ++y) {
    for (int x = 0; x < kDim; ++x) {
      const size_t off = (size_t(y) * size_t(kDim) + size_t(x)) * 3;
      rgb[off + 0] = uint8_t(32 + x * 12);
      rgb[off + 1] = uint8_t(48 + y * 10);
      rgb[off + 2] = uint8_t(192 - x * 8);
    }
  }
  CpuCompGuard guard;
  char err[JMSG_LENGTH_MAX]{};
  if (!CpuEncodeRgbRaw(&guard, rgb.data(), kDim, kDim, 90, {2, 1, 1}, {2, 1, 1}, true, err))
    throw std::runtime_error(std::string("Cannot build JPEG probe image: ") + err);
  return std::vector<uint8_t>(guard.mem_buf, guard.mem_buf + guard.mem_size);
}

}  // namespace

JpegHeaderScan ScanJpegHeaderAndMarkers(const uint8_t* bytes, size_t size) {
  if (!bytes || size < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8)
    throw std::runtime_error("Invalid JPEG header: missing SOI");

  JpegHeaderScan scan;
  int precision = 0;
  bool has_adobe = false;
  uint8_t adobe_transform = 0;
  bool is_rgb_ids = false;
  bool saw_sof = false;

  size_t pos = 2;
  while (pos < size) {
    if (bytes[pos] != 0xFF)
      throw std::runtime_error("Invalid JPEG marker prefix");
    while (pos < size && bytes[pos] == 0xFF)
      ++pos;
    if (pos >= size)
      throw std::runtime_error("Truncated JPEG marker");
    const uint8_t marker = bytes[pos++];
    if (marker == 0xDA || marker == 0xD9)
      break;
    if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7))
      continue;
    if (pos + 2 > size)
      throw std::runtime_error("Truncated JPEG segment length");
    const size_t seg_len = ReadBe16(bytes + pos);
    if (seg_len < 2 || pos + seg_len > size)
      throw std::runtime_error("Truncated JPEG segment payload");
    const uint8_t* payload = bytes + pos + 2;
    const size_t payload_len = seg_len - 2;

    if (IsSofMarker(marker)) {
      if (payload_len < 6)
        throw std::runtime_error("Truncated JPEG SOF segment");
      precision = payload[0];
      scan.height = int(ReadBe16(payload + 1));
      scan.width = int(ReadBe16(payload + 3));
      scan.components = payload[5];
      if (scan.components <= 0 || payload_len < size_t(6) + size_t(scan.components) * 3)
        throw std::runtime_error("Invalid JPEG SOF component table");
      const int n_store = std::min(scan.components, 3);
      for (int ci = 0; ci < n_store; ++ci) {
        const uint8_t hv = payload[6 + size_t(ci) * 3 + 1];
        scan.h_samp[size_t(ci)] = (hv >> 4) & 0x0F;
        scan.v_samp[size_t(ci)] = hv & 0x0F;
      }
      if (scan.components == 1) {
        scan.h_samp[1] = scan.h_samp[2] = 1;
        scan.v_samp[1] = scan.v_samp[2] = 1;
      } else if (scan.components == 3) {
        is_rgb_ids =
            (payload[6] == 'R' && payload[9] == 'G' && payload[12] == 'B');
      }
      saw_sof = true;
    } else if (IsAppOrComMarker(marker)) {
      if (marker == 0xEE && IsAdobeApp14Payload(payload, payload_len)) {
        if (payload_len >= 12) {
          has_adobe = true;
          adobe_transform = payload[11];
        }
        pos += seg_len;
        continue;
      }
      if (marker == 0xE0 && IsJfifApp0Payload(payload, payload_len)) {
        pos += seg_len;
        continue;
      }
      if (marker == 0xE1 && IsExifApp1Payload(payload, payload_len)) {
        pos += seg_len;
        continue;
      }
      JpegAppMarker saved;
      saved.marker = marker;
      saved.data.assign(payload, payload + payload_len);
      scan.non_exif_markers.push_back(std::move(saved));
    }
    pos += seg_len;
  }

  if (!saw_sof || scan.width <= 0 || scan.height <= 0 || scan.components <= 0)
    throw std::runtime_error("Missing JPEG frame header");

  nvjpegChromaSubsampling_t css = NVJPEG_CSS_UNKNOWN;
  const bool valid_ycbcr = (scan.components == 3 && precision == 8 && !is_rgb_ids &&
                            (!has_adobe || adobe_transform == 1));
  scan.supported_by_nvjpeg_encode = valid_ycbcr && TryMapNvJpegSubsampling(scan, css);
  return scan;
}

void SpliceNonExifMarkersIntoJpeg(const std::vector<uint8_t>& raw_jpeg,
                                  const std::vector<JpegAppMarker>& markers,
                                  std::vector<uint8_t>& out_jpeg) {
  if (raw_jpeg.size() < 4 || raw_jpeg[0] != 0xFF || raw_jpeg[1] != 0xD8)
    throw std::runtime_error("Invalid JPEG buffer for marker splicing");

  bool has_jfif = false;
  bool has_adobe = false;
  size_t insert_pos = 2;
  bool first_segment = true;

  size_t pos = 2;
  while (pos < raw_jpeg.size()) {
    if (raw_jpeg[pos] != 0xFF)
      throw std::runtime_error("Invalid JPEG marker prefix during splice");
    while (pos < raw_jpeg.size() && raw_jpeg[pos] == 0xFF)
      ++pos;
    if (pos >= raw_jpeg.size())
      throw std::runtime_error("Truncated JPEG marker during splice");
    const uint8_t marker = raw_jpeg[pos++];
    if (marker == 0xDA || marker == 0xD9)
      break;
    if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7))
      continue;
    if (pos + 2 > raw_jpeg.size())
      throw std::runtime_error("Truncated JPEG segment length during splice");
    const size_t seg_len = ReadBe16(raw_jpeg.data() + pos);
    if (seg_len < 2 || pos + seg_len > raw_jpeg.size())
      throw std::runtime_error("Truncated JPEG segment payload during splice");
    const uint8_t* payload = raw_jpeg.data() + pos + 2;
    const size_t payload_len = seg_len - 2;
    if (marker == 0xE0 && IsJfifApp0Payload(payload, payload_len)) {
      has_jfif = true;
      if (first_segment)
        insert_pos = pos + seg_len;
    } else if (marker == 0xEE && IsAdobeApp14Payload(payload, payload_len)) {
      has_adobe = true;
    }
    first_segment = false;
    pos += seg_len;
  }

  size_t extra_bytes = 0;
  for (const auto& m : markers) {
    if (!IsAppOrComMarker(m.marker) || m.data.size() > 65533)
      throw std::runtime_error("Invalid JPEG APP/COM marker for splicing");
    if (m.marker == 0xE1 && IsExifApp1Payload(m.data.data(), m.data.size()))
      continue;
    if (m.marker == 0xE0 && IsJfifApp0Payload(m.data.data(), m.data.size()) && has_jfif)
      continue;
    if (m.marker == 0xEE && IsAdobeApp14Payload(m.data.data(), m.data.size()) && has_adobe)
      continue;
    extra_bytes += 4 + m.data.size();
  }

  std::vector<uint8_t> spliced;
  const bool alias = (&raw_jpeg == &out_jpeg);
  std::vector<uint8_t>& dst = alias ? spliced : out_jpeg;
  dst.clear();
  dst.reserve(raw_jpeg.size() + extra_bytes);
  dst.insert(dst.end(), raw_jpeg.begin(), raw_jpeg.begin() + std::ptrdiff_t(insert_pos));

  bool emitted_jfif = has_jfif;
  bool emitted_adobe = has_adobe;
  for (const auto& m : markers) {
    if (m.marker == 0xE1 && IsExifApp1Payload(m.data.data(), m.data.size()))
      continue;
    if (m.marker == 0xE0 && IsJfifApp0Payload(m.data.data(), m.data.size())) {
      if (emitted_jfif)
        continue;
      emitted_jfif = true;
    }
    if (m.marker == 0xEE && IsAdobeApp14Payload(m.data.data(), m.data.size())) {
      if (emitted_adobe)
        continue;
      emitted_adobe = true;
    }
    dst.push_back(0xFF);
    dst.push_back(m.marker);
    AppendBe16(dst, uint16_t(m.data.size() + 2));
    dst.insert(dst.end(), m.data.begin(), m.data.end());
  }

  dst.insert(dst.end(), raw_jpeg.begin() + std::ptrdiff_t(insert_pos), raw_jpeg.end());
  if (alias)
    out_jpeg.swap(spliced);
}

struct NvJpegPool::Slot::Impl {
  int device_index = 0;
  cudaStream_t stream = nullptr;
  cudaEvent_t ready_event = nullptr;
  bool event_pending = false;
  nvjpegHandle_t handle = nullptr;
  nvjpegJpegDecoder_t dec_hybrid = nullptr;
  nvjpegJpegDecoder_t dec_gpu = nullptr;
  nvjpegJpegState_t state_hybrid = nullptr;
  nvjpegJpegState_t state_gpu = nullptr;
  nvjpegJpegStream_t jpeg_stream = nullptr;
  nvjpegBufferPinned_t pinned_buf = nullptr;
  nvjpegBufferDevice_t device_buf = nullptr;
  nvjpegDecodeParams_t decode_params = nullptr;
  nvjpegEncoderState_t enc_state = nullptr;
  nvjpegEncoderParams_t enc_params = nullptr;
  uint8_t* d_rgb = nullptr;
  size_t d_rgb_cap = 0;
  uint8_t* d_yuv = nullptr;
  size_t d_yuv_cap = 0;
  std::vector<uint8_t> h_rgb_scratch;
  std::vector<uint8_t> raw_jpeg_scratch;

  void WaitReady() {
    if (event_pending && ready_event) {
      CudaCheck(cudaEventSynchronize(ready_event));
      event_pending = false;
    }
  }

  void RecordReady() {
    if (ready_event && stream) {
      CudaCheck(cudaEventRecord(ready_event, stream));
      event_pending = true;
    }
  }

  void RecordReadyNoThrow() noexcept {
    if (!ready_event || !stream || IsFatalCudaError(cudaPeekAtLastError()))
      return;
    if (cudaEventRecord(ready_event, stream) == cudaSuccess)
      event_pending = true;
  }

  void EnsureDeviceRgb(size_t needed) {
    if (needed <= d_rgb_cap && d_rgb != nullptr)
      return;
    if (d_rgb) {
      if (stream) {
        CudaCheck(cudaStreamSynchronize(stream));
        event_pending = false;
      }
      (void)cudaFree(d_rgb);
      d_rgb = nullptr;
      d_rgb_cap = 0;
    }
    CudaCheck(cudaMalloc(reinterpret_cast<void**>(&d_rgb), needed));
    d_rgb_cap = needed;
  }

  void EnsureDeviceYuv(size_t needed) {
    if (needed <= d_yuv_cap && d_yuv != nullptr)
      return;
    if (d_yuv) {
      if (stream) {
        CudaCheck(cudaStreamSynchronize(stream));
        event_pending = false;
      }
      (void)cudaFree(d_yuv);
      d_yuv = nullptr;
      d_yuv_cap = 0;
    }
    CudaCheck(cudaMalloc(reinterpret_cast<void**>(&d_yuv), needed));
    d_yuv_cap = needed;
  }

  void ClearNvJpegPointers() noexcept {
    enc_params = nullptr;
    enc_state = nullptr;
    decode_params = nullptr;
    state_gpu = nullptr;
    state_hybrid = nullptr;
    dec_gpu = nullptr;
    dec_hybrid = nullptr;
    jpeg_stream = nullptr;
    device_buf = nullptr;
    pinned_buf = nullptr;
    handle = nullptr;
  }

  void DestroyNvJpeg() noexcept {
    if (IsFatalCudaError(cudaPeekAtLastError())) {
      ClearNvJpegPointers();
      event_pending = false;
      return;
    }
    if (stream) {
      (void)cudaStreamSynchronize(stream);
      event_pending = false;
    }
    if (enc_params) {
      (void)nvjpegEncoderParamsDestroy(enc_params);
      enc_params = nullptr;
    }
    if (enc_state) {
      (void)nvjpegEncoderStateDestroy(enc_state);
      enc_state = nullptr;
    }
    if (decode_params) {
      (void)nvjpegDecodeParamsDestroy(decode_params);
      decode_params = nullptr;
    }
    if (state_gpu) {
      (void)nvjpegJpegStateDestroy(state_gpu);
      state_gpu = nullptr;
    }
    if (state_hybrid) {
      (void)nvjpegJpegStateDestroy(state_hybrid);
      state_hybrid = nullptr;
    }
    if (dec_gpu) {
      (void)nvjpegDecoderDestroy(dec_gpu);
      dec_gpu = nullptr;
    }
    if (dec_hybrid) {
      (void)nvjpegDecoderDestroy(dec_hybrid);
      dec_hybrid = nullptr;
    }
    if (jpeg_stream) {
      (void)nvjpegJpegStreamDestroy(jpeg_stream);
      jpeg_stream = nullptr;
    }
    if (device_buf) {
      (void)nvjpegBufferDeviceDestroy(device_buf);
      device_buf = nullptr;
    }
    if (pinned_buf) {
      (void)nvjpegBufferPinnedDestroy(pinned_buf);
      pinned_buf = nullptr;
    }
    if (handle) {
      (void)nvjpegDestroy(handle);
      handle = nullptr;
    }
  }

  void DestroyAll() noexcept {
    if (IsFatalCudaError(cudaPeekAtLastError())) {
      ClearNvJpegPointers();
      d_rgb = nullptr;
      d_rgb_cap = 0;
      d_yuv = nullptr;
      d_yuv_cap = 0;
      ready_event = nullptr;
      event_pending = false;
      stream = nullptr;
      return;
    }
    int prev = device_index;
    bool restore = false;
    const cudaError_t get_err = cudaGetDevice(&prev);
    if (get_err == cudaSuccess && prev != device_index) {
      if (cudaSetDevice(device_index) == cudaSuccess)
        restore = true;
    } else if (get_err != cudaSuccess) {
      if (IsFatalCudaError(get_err)) {
        ClearNvJpegPointers();
        d_rgb = nullptr;
        d_rgb_cap = 0;
        d_yuv = nullptr;
        d_yuv_cap = 0;
        ready_event = nullptr;
        event_pending = false;
        stream = nullptr;
        return;
      }
      (void)cudaGetLastError();
    }
    DestroyNvJpeg();
    if (d_rgb) {
      (void)cudaFree(d_rgb);
      d_rgb = nullptr;
      d_rgb_cap = 0;
    }
    if (d_yuv) {
      (void)cudaFree(d_yuv);
      d_yuv = nullptr;
      d_yuv_cap = 0;
    }
    if (ready_event) {
      (void)cudaEventDestroy(ready_event);
      ready_event = nullptr;
      event_pending = false;
    }
    if (stream) {
      (void)cudaStreamDestroy(stream);
      stream = nullptr;
    }
    if (restore && !IsFatalCudaError(cudaPeekAtLastError()))
      (void)cudaSetDevice(prev);
  }

  void InitStreamOnly(int dev_idx) {
    device_index = dev_idx;
    if (!stream)
      CudaCheck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (!ready_event)
      CudaCheck(cudaEventCreateWithFlags(&ready_event, cudaEventDisableTiming));
  }

  nvjpegStatus_t InitNvJpeg() {
    nvjpegStatus_t st =
        nvjpegCreateEx(NVJPEG_BACKEND_DEFAULT, nullptr, nullptr, NVJPEG_FLAGS_BITSTREAM_STRICT, &handle);
    if (st != NVJPEG_STATUS_SUCCESS)
      return st;
    st = nvjpegDecoderCreate(handle, NVJPEG_BACKEND_HYBRID, &dec_hybrid);
    if (st != NVJPEG_STATUS_SUCCESS)
      return st;
    st = nvjpegDecoderStateCreate(handle, dec_hybrid, &state_hybrid);
    if (st != NVJPEG_STATUS_SUCCESS)
      return st;
    st = nvjpegDecoderCreate(handle, NVJPEG_BACKEND_GPU_HYBRID, &dec_gpu);
    if (st == NVJPEG_STATUS_SUCCESS) {
      const nvjpegStatus_t gs = nvjpegDecoderStateCreate(handle, dec_gpu, &state_gpu);
      if (gs != NVJPEG_STATUS_SUCCESS) {
        (void)nvjpegDecoderDestroy(dec_gpu);
        dec_gpu = nullptr;
      }
    } else {
      dec_gpu = nullptr;
    }
    st = nvjpegJpegStreamCreate(handle, &jpeg_stream);
    if (st != NVJPEG_STATUS_SUCCESS)
      return st;
    st = nvjpegBufferPinnedCreate(handle, nullptr, &pinned_buf);
    if (st != NVJPEG_STATUS_SUCCESS)
      return st;
    st = nvjpegBufferDeviceCreate(handle, nullptr, &device_buf);
    if (st != NVJPEG_STATUS_SUCCESS)
      return st;
    st = nvjpegStateAttachPinnedBuffer(state_hybrid, pinned_buf);
    if (st != NVJPEG_STATUS_SUCCESS)
      return st;
    st = nvjpegStateAttachDeviceBuffer(state_hybrid, device_buf);
    if (st != NVJPEG_STATUS_SUCCESS)
      return st;
    if (state_gpu) {
      st = nvjpegStateAttachPinnedBuffer(state_gpu, pinned_buf);
      if (st != NVJPEG_STATUS_SUCCESS)
        return st;
      st = nvjpegStateAttachDeviceBuffer(state_gpu, device_buf);
      if (st != NVJPEG_STATUS_SUCCESS)
        return st;
    }
    st = nvjpegDecodeParamsCreate(handle, &decode_params);
    if (st != NVJPEG_STATUS_SUCCESS)
      return st;
    st = nvjpegDecodeParamsSetOutputFormat(decode_params, NVJPEG_OUTPUT_YUV);
    if (st != NVJPEG_STATUS_SUCCESS)
      return st;
    st = nvjpegDecodeParamsSetAllowCMYK(decode_params, 0);
    if (st != NVJPEG_STATUS_SUCCESS)
      return st;
    st = nvjpegEncoderStateCreate(handle, &enc_state, stream);
    if (st != NVJPEG_STATUS_SUCCESS)
      return st;
    st = nvjpegEncoderParamsCreate(handle, &enc_params, stream);
    if (st != NVJPEG_STATUS_SUCCESS)
      return st;
    return NVJPEG_STATUS_SUCCESS;
  }

  ~Impl() { DestroyAll(); }
};

NvJpegPool::Slot::Slot() : impl(std::make_unique<Impl>()) {}
NvJpegPool::Slot::~Slot() = default;
NvJpegPool::Slot::Slot(Slot&&) noexcept = default;
NvJpegPool::Slot& NvJpegPool::Slot::operator=(Slot&&) noexcept = default;
StreamHandle NvJpegPool::Slot::Stream() const noexcept {
  return impl ? FromCudaStream(impl->stream) : StreamHandle{};
}

NvJpegPool::SlotGuard::~SlotGuard() {
  if (pool_)
    pool_->ReleaseSlot(index_);
}

NvJpegPool::SlotGuard& NvJpegPool::SlotGuard::operator=(SlotGuard&& other) noexcept {
  if (this != &other) {
    if (pool_)
      pool_->ReleaseSlot(index_);
    pool_ = other.pool_;
    index_ = other.index_;
    other.pool_ = nullptr;
    other.index_ = 0;
  }
  return *this;
}

NvJpegPool::NvJpegPool(size_t stream_count) {
  EnsureCudaDeviceOnCurrentThread();
  device_index_ = ActiveCudaDevice();
  ScopedCudaDevice scoped(device_index_);

  const size_t count = stream_count > 0
                           ? stream_count
                           : size_t(std::max(1, ActiveHardwareProfile().NvJpegStreams()));
  slots_.resize(count);
  free_slots_.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    slots_[i].impl->InitStreamOnly(device_index_);
    free_slots_.push_back(i);
  }

  // Probe GPU JPEG decode + encode on slot 0 using a tiny 16x16 baseline JPEG.
  std::string fallback_reason;
  nvjpegStatus_t init_st = slots_[0].impl->InitNvJpeg();
  ThrowIfFatalCuda();
  if (init_st != NVJPEG_STATUS_SUCCESS) {
    fallback_reason = std::string("init returned ") + NvJpegStatusString(init_st);
    slots_[0].impl->DestroyNvJpeg();
  } else {
    try {
      const std::vector<uint8_t> probe_jpg = BuildProbeJpeg16x16();
      const JpegHeaderScan probe_hdr =
          ScanJpegHeaderAndMarkers(probe_jpg.data(), probe_jpg.size());
      int pw = 0, ph = 0;
      uint8_t* d_probe = nullptr;
      gpu_available_ = true;
      const bool dec_ok = DecodeToDeviceRgb(slots_[0], probe_jpg.data(), probe_jpg.size(), pw, ph,
                                            d_probe);
      if (!dec_ok || pw != 16 || ph != 16 || !d_probe) {
        fallback_reason = "decode probe did not run on GPU";
        gpu_available_ = false;
      } else {
        std::vector<uint8_t> probe_out;
        const bool enc_ok =
            EncodeFromDeviceRgb(slots_[0], d_probe, pw, ph, 90, probe_hdr, probe_out);
        if (!enc_ok || probe_out.empty()) {
          fallback_reason = "encode probe did not run on GPU";
          gpu_available_ = false;
        }
      }
      CudaCheck(cudaStreamSynchronize(slots_[0].impl->stream));
      ThrowIfFatalCuda();
    } catch (const std::exception& e) {
      ThrowIfFatalCuda();
      const cudaError_t last = cudaPeekAtLastError();
      if (IsFatalCudaError(last))
        throw;
      fallback_reason = e.what();
      gpu_available_ = false;
    }
    if (!gpu_available_) {
      slots_[0].impl->DestroyNvJpeg();
    } else {
      for (size_t i = 1; i < count; ++i) {
        const nvjpegStatus_t st = slots_[i].impl->InitNvJpeg();
        ThrowIfFatalCuda();
        if (st != NVJPEG_STATUS_SUCCESS) {
          fallback_reason = std::string("slot init returned ") + NvJpegStatusString(st);
          gpu_available_ = false;
          for (size_t j = 0; j <= i; ++j)
            slots_[j].impl->DestroyNvJpeg();
          break;
        }
      }
    }
  }

  // Reset counters so probe calls do not pollute caller statistics.
  gpu_decoded_.store(0, std::memory_order_relaxed);
  cpu_fallback_decoded_.store(0, std::memory_order_relaxed);
  gpu_encoded_.store(0, std::memory_order_relaxed);
  cpu_fallback_encoded_.store(0, std::memory_order_relaxed);

  if (!gpu_available_) {
    DeliveryLog("WARNING: GPU JPEG codec unavailable; falling back to CPU codec (" +
                fallback_reason + ")");
  }
}

NvJpegPool::~NvJpegPool() = default;

NvJpegPool::SlotGuard NvJpegPool::AcquireSlot() {
  std::unique_lock<std::mutex> lock(mutex_);
  cv_.wait(lock, [&] { return !free_slots_.empty(); });
  const size_t idx = free_slots_.back();
  free_slots_.pop_back();
  return SlotGuard(this, idx);
}

void NvJpegPool::ReleaseSlot(size_t index) noexcept {
  slots_[index].impl->RecordReadyNoThrow();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    free_slots_.push_back(index);
  }
  cv_.notify_one();
}

bool NvJpegPool::DecodeToDeviceRgb(Slot& slot, const uint8_t* bytes, size_t size, int& out_w,
                                   int& out_h, uint8_t*& d_rgb_out) {
  if (!bytes || size == 0)
    throw std::runtime_error("Cannot decode empty JPEG buffer");
  ScopedCudaDevice scoped(device_index_);
  auto& s = *slot.impl;

  auto run_cpu_fallback = [&]() -> bool {
    CpuDecompGuard guard;
    char err[JMSG_LENGTH_MAX]{};
    int w = 0, h = 0;
    if (!CpuDecodeRgbRaw(&guard, bytes, size, &w, &h, &s.h_rgb_scratch, err))
      throw std::runtime_error(std::string("Cannot decode JPEG: ") + err);
    const size_t rgb_bytes = CheckedRgbBytes(w, h);
    s.WaitReady();
    s.EnsureDeviceRgb(rgb_bytes);
    CudaCheck(cudaMemcpyAsync(s.d_rgb, s.h_rgb_scratch.data(), rgb_bytes, cudaMemcpyHostToDevice,
                              s.stream));
    CudaCheck(cudaStreamSynchronize(s.stream));
    s.event_pending = false;
    out_w = w;
    out_h = h;
    d_rgb_out = s.d_rgb;
    cpu_fallback_decoded_.fetch_add(1, std::memory_order_relaxed);
    return false;
  };

  if (!gpu_available_ || !s.handle || HasUnsupportedNvJpegDecodeHeader(bytes, size))
    return run_cpu_fallback();

  // save_stream = 1 copies the compressed bitstream into s.jpeg_stream so callers may safely
  // free or reuse `bytes` immediately after DecodeToDeviceRgb returns.
  const nvjpegStatus_t parse_st =
      nvjpegJpegStreamParse(s.handle, bytes, size, 0, 1, s.jpeg_stream);
  ThrowIfFatalCuda();
  if (parse_st != NVJPEG_STATUS_SUCCESS) {
    if (IsDecodeFallbackStatus(parse_st))
      return run_cpu_fallback();
    throw std::runtime_error(std::string("GPU JPEG parse failed: ") + NvJpegStatusString(parse_st));
  }

  unsigned int comps = 0, precision = 0, fw = 0, fh = 0;
  nvjpegChromaSubsampling_t css = NVJPEG_CSS_UNKNOWN;
  nvjpegJpegEncoding_t enc = NVJPEG_ENCODING_UNKNOWN;
  if (nvjpegJpegStreamGetComponentsNum(s.jpeg_stream, &comps) != NVJPEG_STATUS_SUCCESS ||
      nvjpegJpegStreamGetSamplePrecision(s.jpeg_stream, &precision) != NVJPEG_STATUS_SUCCESS ||
      nvjpegJpegStreamGetChromaSubsampling(s.jpeg_stream, &css) != NVJPEG_STATUS_SUCCESS ||
      nvjpegJpegStreamGetJpegEncoding(s.jpeg_stream, &enc) != NVJPEG_STATUS_SUCCESS ||
      nvjpegJpegStreamGetFrameDimensions(s.jpeg_stream, &fw, &fh) != NVJPEG_STATUS_SUCCESS) {
    ThrowIfFatalCuda();
    return run_cpu_fallback();
  }
  const bool supported_css = (css == NVJPEG_CSS_444 || css == NVJPEG_CSS_422 ||
                              css == NVJPEG_CSS_420 || css == NVJPEG_CSS_440);
  if (comps != 3 || precision != 8 || !supported_css || enc == NVJPEG_ENCODING_UNKNOWN ||
      enc == NVJPEG_ENCODING_LOSSLESS_HUFFMAN || fw == 0 || fh == 0) {
    return run_cpu_fallback();
  }

  auto try_backend = [&](nvjpegJpegDecoder_t decoder, nvjpegJpegState_t state,
                         bool& unsupported) -> bool {
    unsupported = false;
    if (!decoder || !state) {
      unsupported = true;
      return false;
    }
    int not_supported = 1;
    const nvjpegStatus_t sup_st =
        nvjpegDecoderJpegSupported(decoder, s.jpeg_stream, s.decode_params, &not_supported);
    ThrowIfFatalCuda();
    if (sup_st != NVJPEG_STATUS_SUCCESS) {
      if (IsDecodeFallbackStatus(sup_st)) {
        unsupported = true;
        return false;
      }
      throw std::runtime_error(std::string("GPU JPEG support query failed: ") +
                               NvJpegStatusString(sup_st));
    }
    if (not_supported != 0) {
      unsupported = true;
      return false;
    }

    const size_t rgb_bytes = CheckedRgbBytes(int(fw), int(fh));
    unsigned int cw[3] = {fw, 0, 0}, ch[3] = {fh, 0, 0};
    if (nvjpegJpegStreamGetComponentDimensions(s.jpeg_stream, 0, &cw[0], &ch[0]) !=
            NVJPEG_STATUS_SUCCESS ||
        nvjpegJpegStreamGetComponentDimensions(s.jpeg_stream, 1, &cw[1], &ch[1]) !=
            NVJPEG_STATUS_SUCCESS ||
        nvjpegJpegStreamGetComponentDimensions(s.jpeg_stream, 2, &cw[2], &ch[2]) !=
            NVJPEG_STATUS_SUCCESS ||
        cw[0] != fw || ch[0] != fh || cw[1] == 0 || ch[1] == 0 || cw[1] != cw[2] ||
        ch[1] != ch[2]) {
      unsupported = true;
      return false;
    }
    const int h_ratio = (cw[1] == fw) ? 1 : (cw[1] == (fw + 1) / 2 ? 2 : 0);
    const int v_ratio = (ch[1] == fh) ? 1 : (ch[1] == (fh + 1) / 2 ? 2 : 0);
    if (h_ratio == 0 || v_ratio == 0) {
      unsupported = true;
      return false;
    }
    const size_t y_bytes = size_t(fw) * size_t(fh);
    const size_t c_bytes = size_t(cw[1]) * size_t(ch[1]);
    // Fence prior async stream work before nvjpegDecodeJpegHost overwrites shared pinned/device buffers.
    s.WaitReady();
    s.EnsureDeviceRgb(rgb_bytes);
    s.EnsureDeviceYuv(y_bytes + 2 * c_bytes);

    nvjpegStatus_t st =
        nvjpegDecodeJpegHost(s.handle, decoder, state, s.decode_params, s.jpeg_stream);
    ThrowIfFatalCuda();
    if (st != NVJPEG_STATUS_SUCCESS) {
      if (IsDecodeFallbackStatus(st)) {
        unsupported = true;
        return false;
      }
      throw std::runtime_error(std::string("GPU JPEG host decode failed: ") +
                               NvJpegStatusString(st));
    }

    bool submitted_gpu = true;
    auto drain_after_submit = [&]() {
      if (submitted_gpu) {
        CudaCheck(cudaStreamSynchronize(s.stream));
        s.event_pending = false;
        submitted_gpu = false;
      }
    };

    st = nvjpegDecodeJpegTransferToDevice(s.handle, decoder, state, s.jpeg_stream, s.stream);
    ThrowIfFatalCuda();
    if (st != NVJPEG_STATUS_SUCCESS) {
      if (IsDecodeFallbackStatus(st)) {
        drain_after_submit();
        unsupported = true;
        return false;
      }
      drain_after_submit();
      throw std::runtime_error(std::string("GPU JPEG transfer failed: ") + NvJpegStatusString(st));
    }

    uint8_t* y_ptr = s.d_yuv;
    uint8_t* cb_ptr = y_ptr + y_bytes;
    uint8_t* cr_ptr = cb_ptr + c_bytes;
    nvjpegImage_t dst{};
    dst.channel[0] = y_ptr;
    dst.pitch[0] = size_t(fw);
    dst.channel[1] = cb_ptr;
    dst.pitch[1] = size_t(cw[1]);
    dst.channel[2] = cr_ptr;
    dst.pitch[2] = size_t(cw[1]);
    st = nvjpegDecodeJpegDevice(s.handle, decoder, state, &dst, s.stream);
    ThrowIfFatalCuda();
    if (st != NVJPEG_STATUS_SUCCESS) {
      if (IsDecodeFallbackStatus(st)) {
        drain_after_submit();
        unsupported = true;
        return false;
      }
      drain_after_submit();
      throw std::runtime_error(std::string("GPU JPEG device decode failed: ") +
                               NvJpegStatusString(st));
    }
    // Use properly rounded BT.601 YCbCr->RGB and fancy chroma upsampling instead of nvJPEG's
    // internal truncating RGBI conversion (which introduces a -0.5 LSB systematic bias).
    nvjpeg_cuda::LaunchYuvToRgbi(y_ptr, int(fw), cb_ptr, int(cw[1]), int(ch[1]), cr_ptr, int(cw[1]),
                                 int(ch[1]), s.d_rgb, int(fw), int(fh), h_ratio, v_ratio, s.stream);
    s.RecordReady();
    return true;
  };

  bool unsupported = false;
  if (try_backend(s.dec_gpu, s.state_gpu, unsupported) ||
      (unsupported && try_backend(s.dec_hybrid, s.state_hybrid, unsupported))) {
    out_w = int(fw);
    out_h = int(fh);
    d_rgb_out = s.d_rgb;
    gpu_decoded_.fetch_add(1, std::memory_order_relaxed);
    return true;
  }
  return run_cpu_fallback();
}

bool NvJpegPool::EncodeFromDeviceRgb(Slot& slot, const uint8_t* d_rgb, int w, int h, int quality,
                                     const JpegHeaderScan& hdr, std::vector<uint8_t>& out_jpeg) {
  if (!d_rgb)
    throw std::runtime_error("Cannot encode null device RGB buffer");
  const size_t rgb_bytes = CheckedRgbBytes(w, h);
  const int clamped_q = std::clamp(quality, 1, 100);
  ScopedCudaDevice scoped(device_index_);
  auto& s = *slot.impl;

  auto run_cpu_fallback = [&]() -> bool {
    s.h_rgb_scratch.resize(rgb_bytes);
    CudaCheck(
        cudaMemcpyAsync(s.h_rgb_scratch.data(), d_rgb, rgb_bytes, cudaMemcpyDeviceToHost, s.stream));
    CudaCheck(cudaStreamSynchronize(s.stream));
    s.event_pending = false;
    CpuCompGuard guard;
    char err[JMSG_LENGTH_MAX]{};
    const bool custom_samp = (hdr.components == 3 && hdr.h_samp[0] > 0 && hdr.v_samp[0] > 0);
    if (!CpuEncodeRgbRaw(&guard, s.h_rgb_scratch.data(), w, h, clamped_q, hdr.h_samp, hdr.v_samp,
                         custom_samp, err))
      throw std::runtime_error(std::string("Cannot encode JPEG: ") + err);
    s.raw_jpeg_scratch.assign(guard.mem_buf, guard.mem_buf + guard.mem_size);
    SpliceNonExifMarkersIntoJpeg(s.raw_jpeg_scratch, hdr.non_exif_markers, out_jpeg);
    cpu_fallback_encoded_.fetch_add(1, std::memory_order_relaxed);
    return false;
  };

  nvjpegChromaSubsampling_t css = NVJPEG_CSS_420;
  if (!gpu_available_ || !s.handle || !hdr.supported_by_nvjpeg_encode ||
      !TryMapNvJpegSubsampling(hdr, css))
    return run_cpu_fallback();

  auto check_enc = [&](nvjpegStatus_t st, const char* step, bool& fallback) -> bool {
    ThrowIfFatalCuda();
    if (st == NVJPEG_STATUS_SUCCESS)
      return true;
    if (IsEncodeFallbackStatus(st)) {
      fallback = true;
      return false;
    }
    throw std::runtime_error(std::string("GPU JPEG ") + step + " failed: " + NvJpegStatusString(st));
  };

  bool fallback = false;
  if (!check_enc(nvjpegEncoderParamsSetQuality(s.enc_params, clamped_q, s.stream), "quality",
                 fallback) ||
      !check_enc(nvjpegEncoderParamsSetSamplingFactors(s.enc_params, css, s.stream), "sampling",
                 fallback) ||
      !check_enc(nvjpegEncoderParamsSetOptimizedHuffman(s.enc_params, 1, s.stream), "huffman",
                 fallback)) {
    return fallback ? run_cpu_fallback() : false;
  }

  // Convert RGBI->YCbCr with exact rounded BT.601 math and unbiased chroma averaging so
  // nvjpegEncodeYUV avoids nvJPEG's truncating RGBI conversion (-1.2..-1.8 LSB R/B cast).
  const int h_step = (css == NVJPEG_CSS_444) ? 1 : 2;
  const int v_step = (css == NVJPEG_CSS_420) ? 2 : 1;
  const int cw = (w + h_step - 1) / h_step;
  const int ch = (h + v_step - 1) / v_step;
  const size_t y_bytes = size_t(w) * size_t(h);
  const size_t c_bytes = size_t(cw) * size_t(ch);
  s.EnsureDeviceYuv(y_bytes + 2 * c_bytes);
  uint8_t* y_ptr = s.d_yuv;
  uint8_t* cb_ptr = y_ptr + y_bytes;
  uint8_t* cr_ptr = cb_ptr + c_bytes;
  nvjpeg_cuda::LaunchRgbiToYuv(d_rgb, y_ptr, cb_ptr, cr_ptr, w, h, cw, ch, h_step, v_step,
                               s.stream);

  nvjpegImage_t src{};
  src.channel[0] = y_ptr;
  src.pitch[0] = size_t(w);
  src.channel[1] = cb_ptr;
  src.pitch[1] = size_t(cw);
  src.channel[2] = cr_ptr;
  src.pitch[2] = size_t(cw);
  if (!check_enc(nvjpegEncodeYUV(s.handle, s.enc_state, s.enc_params, &src, css, w, h, s.stream),
                 "encode", fallback)) {
    return fallback ? run_cpu_fallback() : false;
  }

  size_t bs_size = 0;
  if (!check_enc(nvjpegEncodeRetrieveBitstream(s.handle, s.enc_state, nullptr, &bs_size, s.stream),
                 "retrieve size", fallback)) {
    return fallback ? run_cpu_fallback() : false;
  }
  s.raw_jpeg_scratch.resize(bs_size);
  if (!check_enc(nvjpegEncodeRetrieveBitstream(s.handle, s.enc_state, s.raw_jpeg_scratch.data(),
                                               &bs_size, s.stream),
                 "retrieve bitstream", fallback)) {
    return fallback ? run_cpu_fallback() : false;
  }
  s.raw_jpeg_scratch.resize(bs_size);
  s.RecordReady();
  SpliceNonExifMarkersIntoJpeg(s.raw_jpeg_scratch, hdr.non_exif_markers, out_jpeg);
  gpu_encoded_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

}  // namespace geosun
