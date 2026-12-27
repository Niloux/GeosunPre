#include "io/supervision_map.h"
#include <zstd.h>

#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace geosun {
namespace {

constexpr uint8_t kCodecZstd = 1;
constexpr uint8_t kTransformSparseWord64Delta1DPlanar = 1;
constexpr uint32_t kMaxDimension = 65536u;
constexpr uint64_t kMaxPixels = 1ULL << 28;  // 268M px (~512 MB uncompressed max)
constexpr size_t kScratchCapBytes = size_t{16} << 20;

inline uint32_t PopCount64(uint64_t v) noexcept {
#ifdef _MSC_VER
  return static_cast<uint32_t>(__popcnt64(v));
#else
  return static_cast<uint32_t>(__builtin_popcountll(v));
#endif
}

inline unsigned Ctz64(uint64_t v) noexcept {
#ifdef _MSC_VER
  unsigned long bit = 0;
  _BitScanForward64(&bit, v);
  return static_cast<unsigned>(bit);
#else
  return static_cast<unsigned>(__builtin_ctzll(v));
#endif
}

inline uint16_t ZigZag16(int16_t d) noexcept {
  const uint16_t u = static_cast<uint16_t>(d);
  return static_cast<uint16_t>((u << 1) ^ (d < 0 ? uint16_t{0xFFFFu} : uint16_t{0u}));
}

inline int16_t UnZigZag16(uint16_t z) noexcept {
  return static_cast<int16_t>((z >> 1) ^ static_cast<uint16_t>(0u - (z & 1u)));
}

inline uint8_t ZigZag8(int8_t d) noexcept {
  const uint8_t u = static_cast<uint8_t>(d);
  return static_cast<uint8_t>((u << 1) ^ (d < 0 ? uint8_t{0xFFu} : uint8_t{0u}));
}

inline int8_t UnZigZag8(uint8_t z) noexcept {
  return static_cast<int8_t>((z >> 1) ^ static_cast<uint8_t>(0u - (z & 1u)));
}

inline uint32_t ReadU32Le(const uint8_t* p) noexcept {
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline void WriteU32Le(uint8_t* p, uint32_t v) noexcept { std::memcpy(p, &v, sizeof(v)); }

inline uint64_t ReadU64Le(const uint8_t* p) noexcept {
  uint64_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline void WriteU64Le(uint8_t* p, uint64_t v) noexcept { std::memcpy(p, &v, sizeof(v)); }

struct ScratchCapGuard {
  std::vector<uint8_t>& buf;
  ~ScratchCapGuard() {
    if (buf.capacity() > kScratchCapBytes)
      std::vector<uint8_t>().swap(buf);
  }
};

struct ThreadZstdContext {
  ZSTD_CCtx* cctx = nullptr;
  ZSTD_DCtx* dctx = nullptr;
  std::vector<uint8_t> scratch;

  ~ThreadZstdContext() {
    if (cctx)
      ZSTD_freeCCtx(cctx);
    if (dctx)
      ZSTD_freeDCtx(dctx);
  }

  ZSTD_CCtx* CompressCtx() {
    if (!cctx) {
      cctx = ZSTD_createCCtx();
      if (!cctx)
        throw std::runtime_error("Cannot allocate ZSTD compression context");
    }
    return cctx;
  }

  ZSTD_DCtx* DecompressCtx() {
    if (!dctx) {
      dctx = ZSTD_createDCtx();
      if (!dctx)
        throw std::runtime_error("Cannot allocate ZSTD decompression context");
    }
    return dctx;
  }
};

ThreadZstdContext& GetThreadZstd() {
  thread_local ThreadZstdContext ctx;
  return ctx;
}

std::vector<uint8_t> CompressPacket(SupervisionMapFormat fmt, uint32_t width, uint32_t height,
                                    uint32_t valid_pixels, const uint8_t* staged,
                                    size_t staged_bytes, int zstd_level) {
  if (staged_bytes > std::numeric_limits<uint32_t>::max())
    throw std::runtime_error("Supervision map exceeds 32-bit uncompressed size limit");
  auto& tl = GetThreadZstd();
  ZSTD_CCtx* cctx = tl.CompressCtx();
  const size_t rc_lvl = ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, zstd_level);
  if (ZSTD_isError(rc_lvl))
    throw std::runtime_error(std::string("ZSTD level error: ") + ZSTD_getErrorName(rc_lvl));
  const size_t rc_chk = ZSTD_CCtx_setParameter(cctx, ZSTD_c_checksumFlag, 1);
  if (ZSTD_isError(rc_chk))
    throw std::runtime_error(std::string("ZSTD checksum flag error: ") + ZSTD_getErrorName(rc_chk));

  const size_t bound = ZSTD_compressBound(staged_bytes);
  std::vector<uint8_t> out(kSupervisionMapHeaderBytes + bound);
  const size_t got = ZSTD_compress2(cctx, out.data() + kSupervisionMapHeaderBytes, bound, staged,
                                    staged_bytes);
  if (ZSTD_isError(got))
    throw std::runtime_error(std::string("ZSTD compress failed: ") + ZSTD_getErrorName(got));
  if (got > std::numeric_limits<uint32_t>::max())
    throw std::runtime_error("Compressed supervision map exceeds 32-bit payload limit");

  out.resize(kSupervisionMapHeaderBytes + got);
  std::memcpy(out.data(), kSupervisionMapMagic.data(), kSupervisionMapMagic.size());
  WriteU32Le(out.data() + 8, width);
  WriteU32Le(out.data() + 12, height);
  WriteU32Le(out.data() + 16, valid_pixels);
  out[20] = static_cast<uint8_t>(fmt);
  out[21] = kCodecZstd;
  out[22] = kTransformSparseWord64Delta1DPlanar;
  out[23] = 0;
  WriteU32Le(out.data() + 24, static_cast<uint32_t>(staged_bytes));
  WriteU32Le(out.data() + 28, static_cast<uint32_t>(got));
  return out;
}

void DecompressPayload(const uint8_t* data, size_t size, const SupervisionMapHeader& hdr,
                       std::vector<uint8_t>& out_staged) {
  if (size != kSupervisionMapHeaderBytes + size_t(hdr.payload_bytes))
    throw std::runtime_error("Supervision map file size differs from header payload_bytes");
  out_staged.resize(hdr.uncompressed_bytes);
  auto& tl = GetThreadZstd();
  const size_t got = ZSTD_decompressDCtx(tl.DecompressCtx(), out_staged.data(), out_staged.size(),
                                         data + kSupervisionMapHeaderBytes, hdr.payload_bytes);
  if (ZSTD_isError(got) || got != hdr.uncompressed_bytes)
    throw std::runtime_error(std::string("Corrupt ZSTD supervision map payload: ") +
                             (ZSTD_isError(got) ? ZSTD_getErrorName(got) : "size mismatch"));
}

void ValidateBitmapWords(const uint8_t* bm_bytes, size_t words, uint64_t total_px,
                         uint32_t expected_valid) {
  if (words == 0)
    return;
  const unsigned rem = static_cast<unsigned>(total_px & 63ULL);
  if (rem != 0) {
    const uint64_t tail_mask = ~((1ULL << rem) - 1ULL);
    if ((ReadU64Le(bm_bytes + (words - 1) * 8u) & tail_mask) != 0)
      throw std::runtime_error("Corrupt supervision map bitmap trailing bits");
  }
  uint64_t count = 0;
  for (size_t wi = 0; wi < words; ++wi)
    count += PopCount64(ReadU64Le(bm_bytes + wi * 8u));
  if (count != expected_valid)
    throw std::runtime_error("Supervision map bitmap popcount differs from header valid_pixels");
}

void WriteBytesFile(const std::filesystem::path& path, const std::vector<uint8_t>& bytes) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  if (!stream && !path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path());
    stream.open(path, std::ios::binary | std::ios::trunc);
  }
  if (!stream)
    throw std::runtime_error("Cannot open supervision map for writing: " + path.u8string());
  if (!bytes.empty())
    stream.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
  stream.close();
  if (!stream)
    throw std::runtime_error("Incomplete supervision map write: " + path.u8string());
}

std::vector<uint8_t> ReadBytesFile(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream)
    throw std::runtime_error("Cannot open supervision map: " + path.u8string());
  const auto end = stream.tellg();
  if (end < std::streamoff(kSupervisionMapHeaderBytes))
    throw std::runtime_error("Truncated supervision map: " + path.u8string());
  stream.seekg(0, std::ios::beg);
  std::vector<uint8_t> bytes(static_cast<size_t>(end));
  if (!stream.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(bytes.size())))
    throw std::runtime_error("Cannot read supervision map: " + path.u8string());
  return bytes;
}

}  // namespace

SupervisionMapHeader ParseSupervisionMapHeader(const uint8_t* data, size_t size) {
  if (!data || size < kSupervisionMapHeaderBytes)
    throw std::runtime_error("Truncated supervision map header");
  if (std::memcmp(data, kSupervisionMapMagic.data(), kSupervisionMapMagic.size()) != 0)
    throw std::runtime_error("Invalid supervision map magic");
  const uint32_t w = ReadU32Le(data + 8);
  const uint32_t h = ReadU32Le(data + 12);
  const uint32_t valid_pixels = ReadU32Le(data + 16);
  const uint8_t fmt_raw = data[20];
  const uint8_t codec = data[21];
  const uint8_t transform = data[22];
  const uint8_t reserved = data[23];
  const uint32_t uncompressed_bytes = ReadU32Le(data + 24);
  const uint32_t payload_bytes = ReadU32Le(data + 28);

  if (w == 0 || h == 0 || w > kMaxDimension || h > kMaxDimension)
    throw std::runtime_error("Invalid supervision map dimensions");
  const uint64_t total_px = uint64_t(w) * uint64_t(h);
  if (total_px > kMaxPixels || valid_pixels > total_px)
    throw std::runtime_error("Supervision map pixel count out of range");
  if (fmt_raw != static_cast<uint8_t>(SupervisionMapFormat::DepthU16) &&
      fmt_raw != static_cast<uint8_t>(SupervisionMapFormat::NormalOct16))
    throw std::runtime_error("Unsupported supervision map pixel format");
  if (codec != kCodecZstd || transform != kTransformSparseWord64Delta1DPlanar || reserved != 0)
    throw std::runtime_error("Unsupported supervision map codec or transform");

  const uint64_t bm_bytes = ((total_px + 63ULL) / 64ULL) * 8ULL;
  const uint64_t expected_uncompressed = bm_bytes + uint64_t(valid_pixels) * 2ULL;
  if (expected_uncompressed != uint64_t(uncompressed_bytes) || payload_bytes == 0)
    throw std::runtime_error("Corrupt supervision map header sizes");

  return SupervisionMapHeader{w,
                              h,
                              valid_pixels,
                              uncompressed_bytes,
                              payload_bytes,
                              static_cast<SupervisionMapFormat>(fmt_raw)};
}

SupervisionMapHeader ProbeSupervisionMap(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream)
    throw std::runtime_error("Cannot open supervision map: " + path.u8string());
  std::array<uint8_t, kSupervisionMapHeaderBytes> hdr{};
  if (!stream.read(reinterpret_cast<char*>(hdr.data()), std::streamsize(hdr.size())))
    throw std::runtime_error("Truncated supervision map header: " + path.u8string());
  return ParseSupervisionMapHeader(hdr.data(), hdr.size());
}

std::vector<uint8_t> EncodeSupervisionDepthGsd(ImageView depth_u16, int zstd_level) {
  if (depth_u16.Empty() || depth_u16.type != PixelType::U16 || depth_u16.channels != 1)
    throw std::runtime_error("EncodeSupervisionDepthGsd requires 1-channel U16 image");
  const uint32_t w = static_cast<uint32_t>(depth_u16.width);
  const uint32_t h = static_cast<uint32_t>(depth_u16.height);
  const size_t n = depth_u16.Pixels();
  if (w == 0 || h == 0 || w > kMaxDimension || h > kMaxDimension || n > kMaxPixels)
    throw std::runtime_error("Invalid depth image dimensions for GSD encoding");

  const size_t words = (n + 63u) / 64u;
  const size_t bm_bytes = words * 8u;
  auto& staged = GetThreadZstd().scratch;
  ScratchCapGuard cap_guard{staged};
  staged.resize(bm_bytes + n * 2u);

  const auto* src = depth_u16.TypedData<uint16_t>();
  uint8_t* bm = staged.data();
  uint32_t nv = 0;
  for (size_t wi = 0; wi < words; ++wi) {
    const size_t base = wi * 64u;
    const size_t lim = std::min<size_t>(64u, n - base);
    uint64_t mask = 0;
    for (size_t b = 0; b < lim; ++b)
      mask |= uint64_t(src[base + b] != 0u) << b;
    WriteU64Le(bm + wi * 8u, mask);
    nv += PopCount64(mask);
  }

  uint8_t* hi = staged.data() + bm_bytes;
  uint8_t* lo = hi + nv;
  uint32_t k = 0;
  uint16_t prev = 0;
  for (size_t wi = 0; wi < words; ++wi) {
    uint64_t mask = ReadU64Le(bm + wi * 8u);
    const size_t base = wi * 64u;
    if (mask == ~0ULL && base + 64u <= n) {
      const uint16_t* p = src + base;
      for (size_t b = 0; b < 64u; ++b) {
        const uint16_t v = p[b];
        const uint16_t zz = ZigZag16(static_cast<int16_t>(v - prev));
        hi[k] = static_cast<uint8_t>(zz >> 8);
        lo[k] = static_cast<uint8_t>(zz & 0xFFu);
        prev = v;
        ++k;
      }
    } else {
      while (mask) {
        const unsigned bit = Ctz64(mask);
        mask &= mask - 1ULL;
        const uint16_t v = src[base + bit];
        const uint16_t zz = ZigZag16(static_cast<int16_t>(v - prev));
        hi[k] = static_cast<uint8_t>(zz >> 8);
        lo[k] = static_cast<uint8_t>(zz & 0xFFu);
        prev = v;
        ++k;
      }
    }
  }

  const size_t staged_bytes = bm_bytes + size_t(nv) * 2u;
  return CompressPacket(SupervisionMapFormat::DepthU16, w, h, nv, staged.data(), staged_bytes,
                        zstd_level);
}

std::vector<uint8_t> EncodeSupervisionNormalGsn(ImageView normal_oct16, int zstd_level) {
  if (normal_oct16.Empty() || normal_oct16.type != PixelType::U8 || normal_oct16.channels != 2)
    throw std::runtime_error("EncodeSupervisionNormalGsn requires 2-channel U8 Oct16 image");
  const uint32_t w = static_cast<uint32_t>(normal_oct16.width);
  const uint32_t h = static_cast<uint32_t>(normal_oct16.height);
  const size_t n = normal_oct16.Pixels();
  if (w == 0 || h == 0 || w > kMaxDimension || h > kMaxDimension || n > kMaxPixels)
    throw std::runtime_error("Invalid normal image dimensions for GSN encoding");

  const size_t words = (n + 63u) / 64u;
  const size_t bm_bytes = words * 8u;
  auto& staged = GetThreadZstd().scratch;
  ScratchCapGuard cap_guard{staged};
  staged.resize(bm_bytes + n * 2u);

  const auto* src = normal_oct16.TypedData<uint8_t>();
  uint8_t* bm = staged.data();
  uint32_t nv = 0;
  for (size_t wi = 0; wi < words; ++wi) {
    const size_t base = wi * 64u;
    const size_t lim = std::min<size_t>(64u, n - base);
    uint64_t mask = 0;
    for (size_t b = 0; b < lim; ++b) {
      const uint8_t u = src[2u * (base + b)];
      const uint8_t v = src[2u * (base + b) + 1u];
      const bool u_inv = (u == kNormalOct16Invalid);
      const bool v_inv = (v == kNormalOct16Invalid);
      if (u_inv != v_inv)
        throw std::runtime_error("Corrupt half-invalid Oct16 normal sample");
      if (!u_inv)
        mask |= (1ULL << b);
    }
    WriteU64Le(bm + wi * 8u, mask);
    nv += PopCount64(mask);
  }

  uint8_t* pu = staged.data() + bm_bytes;
  uint8_t* pv = pu + nv;
  uint32_t k = 0;
  uint8_t prev_u = 127u;
  uint8_t prev_v = 127u;
  for (size_t wi = 0; wi < words; ++wi) {
    uint64_t mask = ReadU64Le(bm + wi * 8u);
    const size_t base = wi * 64u;
    if (mask == ~0ULL && base + 64u <= n) {
      const uint8_t* p = src + 2u * base;
      for (size_t b = 0; b < 64u; ++b) {
        const uint8_t u = p[2u * b];
        const uint8_t v = p[2u * b + 1u];
        pu[k] = ZigZag8(static_cast<int8_t>(u - prev_u));
        pv[k] = ZigZag8(static_cast<int8_t>(v - prev_v));
        prev_u = u;
        prev_v = v;
        ++k;
      }
    } else {
      while (mask) {
        const unsigned bit = Ctz64(mask);
        mask &= mask - 1ULL;
        const size_t idx = base + bit;
        const uint8_t u = src[2u * idx];
        const uint8_t v = src[2u * idx + 1u];
        pu[k] = ZigZag8(static_cast<int8_t>(u - prev_u));
        pv[k] = ZigZag8(static_cast<int8_t>(v - prev_v));
        prev_u = u;
        prev_v = v;
        ++k;
      }
    }
  }

  const size_t staged_bytes = bm_bytes + size_t(nv) * 2u;
  return CompressPacket(SupervisionMapFormat::NormalOct16, w, h, nv, staged.data(), staged_bytes,
                        zstd_level);
}

Image DecodeSupervisionDepthGsd(const uint8_t* data, size_t size,
                                SupervisionMapHeader* out_header) {
  const SupervisionMapHeader hdr = ParseSupervisionMapHeader(data, size);
  if (hdr.format != SupervisionMapFormat::DepthU16)
    throw std::runtime_error("Expected DepthU16 GSD supervision map");
  auto& staged = GetThreadZstd().scratch;
  ScratchCapGuard cap_guard{staged};
  DecompressPayload(data, size, hdr, staged);

  const size_t n = size_t(hdr.width) * size_t(hdr.height);
  const size_t words = (n + 63u) / 64u;
  const size_t bm_bytes = words * 8u;
  const uint8_t* bm = staged.data();
  ValidateBitmapWords(bm, words, n, hdr.valid_pixels);

  const uint8_t* hi = staged.data() + bm_bytes;
  const uint8_t* lo = hi + hdr.valid_pixels;

  Image out = Image::Create(int(hdr.width), int(hdr.height), 1, PixelType::U16, false);
  auto* dst = out.Data<uint16_t>();
  uint32_t k = 0;
  uint16_t prev = 0;
  for (size_t wi = 0; wi < words; ++wi) {
    uint64_t mask = ReadU64Le(bm + wi * 8u);
    const size_t base = wi * 64u;
    const size_t lim = std::min<size_t>(64u, n - base);
    uint16_t* dp = dst + base;
    if (mask == 0) {
      std::memset(dp, 0, lim * sizeof(uint16_t));
    } else if (mask == ~0ULL && lim == 64u) {
      for (size_t b = 0; b < 64u; ++b) {
        const uint16_t zz = (uint16_t(hi[k]) << 8) | uint16_t(lo[k]);
        prev = static_cast<uint16_t>(prev + UnZigZag16(zz));
        if (prev == 0u)
          throw std::runtime_error("Corrupt GSD depth stream decoded zero at valid bit");
        dp[b] = prev;
        ++k;
      }
    } else {
      std::memset(dp, 0, lim * sizeof(uint16_t));
      while (mask) {
        const unsigned bit = Ctz64(mask);
        mask &= mask - 1ULL;
        const uint16_t zz = (uint16_t(hi[k]) << 8) | uint16_t(lo[k]);
        prev = static_cast<uint16_t>(prev + UnZigZag16(zz));
        if (prev == 0u)
          throw std::runtime_error("Corrupt GSD depth stream decoded zero at valid bit");
        dp[bit] = prev;
        ++k;
      }
    }
  }
  if (out_header)
    *out_header = hdr;
  return out;
}

Image DecodeSupervisionNormalGsn(const uint8_t* data, size_t size,
                                 SupervisionMapHeader* out_header) {
  const SupervisionMapHeader hdr = ParseSupervisionMapHeader(data, size);
  if (hdr.format != SupervisionMapFormat::NormalOct16)
    throw std::runtime_error("Expected NormalOct16 GSN supervision map");
  auto& staged = GetThreadZstd().scratch;
  ScratchCapGuard cap_guard{staged};
  DecompressPayload(data, size, hdr, staged);

  const size_t n = size_t(hdr.width) * size_t(hdr.height);
  const size_t words = (n + 63u) / 64u;
  const size_t bm_bytes = words * 8u;
  const uint8_t* bm = staged.data();
  ValidateBitmapWords(bm, words, n, hdr.valid_pixels);

  const uint8_t* pu = staged.data() + bm_bytes;
  const uint8_t* pv = pu + hdr.valid_pixels;

  Image out = Image::Create(int(hdr.width), int(hdr.height), 2, PixelType::U8, false);
  auto* dst = out.Data<uint8_t>();
  uint32_t k = 0;
  uint8_t prev_u = 127u;
  uint8_t prev_v = 127u;
  for (size_t wi = 0; wi < words; ++wi) {
    uint64_t mask = ReadU64Le(bm + wi * 8u);
    const size_t base = wi * 64u;
    const size_t lim = std::min<size_t>(64u, n - base);
    uint8_t* dp = dst + 2u * base;
    if (mask == 0) {
      std::memset(dp, kNormalOct16Invalid, lim * 2u);
    } else if (mask == ~0ULL && lim == 64u) {
      for (size_t b = 0; b < 64u; ++b) {
        prev_u = static_cast<uint8_t>(prev_u + UnZigZag8(pu[k]));
        prev_v = static_cast<uint8_t>(prev_v + UnZigZag8(pv[k]));
        if (prev_u > kNormalOct16MaxValid || prev_v > kNormalOct16MaxValid)
          throw std::runtime_error("Corrupt GSN normal stream decoded sentinel at valid bit");
        dp[2u * b] = prev_u;
        dp[2u * b + 1u] = prev_v;
        ++k;
      }
    } else {
      std::memset(dp, kNormalOct16Invalid, lim * 2u);
      while (mask) {
        const unsigned bit = Ctz64(mask);
        mask &= mask - 1ULL;
        prev_u = static_cast<uint8_t>(prev_u + UnZigZag8(pu[k]));
        prev_v = static_cast<uint8_t>(prev_v + UnZigZag8(pv[k]));
        if (prev_u > kNormalOct16MaxValid || prev_v > kNormalOct16MaxValid)
          throw std::runtime_error("Corrupt GSN normal stream decoded sentinel at valid bit");
        dp[2u * bit] = prev_u;
        dp[2u * bit + 1u] = prev_v;
        ++k;
      }
    }
  }
  if (out_header)
    *out_header = hdr;
  return out;
}

void WriteSupervisionDepthGsd(const std::filesystem::path& path, ImageView depth_u16,
                              int zstd_level) {
  WriteBytesFile(path, EncodeSupervisionDepthGsd(depth_u16, zstd_level));
}

void WriteSupervisionNormalGsn(const std::filesystem::path& path, ImageView normal_oct16,
                               int zstd_level) {
  WriteBytesFile(path, EncodeSupervisionNormalGsn(normal_oct16, zstd_level));
}

Image ReadSupervisionDepthGsd(const std::filesystem::path& path, SupervisionMapHeader* out_header) {
  const auto bytes = ReadBytesFile(path);
  return DecodeSupervisionDepthGsd(bytes.data(), bytes.size(), out_header);
}

Image ReadSupervisionNormalGsn(const std::filesystem::path& path,
                               SupervisionMapHeader* out_header) {
  const auto bytes = ReadBytesFile(path);
  return DecodeSupervisionNormalGsn(bytes.data(), bytes.size(), out_header);
}

}  // namespace geosun
