#include "io/cache.h"
#include <cmath>
#include <cstring>
#include <stdexcept>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace geosun {
fs::path SelectedModelPath(const fs::path& work, const Json& result) {
  const auto selected = result.value("selected_model", std::string("aligned"));
  if (selected != "aligned" && selected != "shutter" && selected != "cleaned")
    throw std::runtime_error("Unknown selected reconstruction cache: " + selected);
  return work / "cache" / (selected + ".bin");
}
BinaryWriter::BinaryWriter(const fs::path& path) : path_(path), temporary_(path) {
  fs::create_directories(path.parent_path());
  temporary_ += ".writing";
  stream_.open(temporary_, std::ios::binary);
  if (!stream_)
    throw std::runtime_error("Cannot write: " + path.u8string());
}
void BinaryWriter::Flush() {
  if (!buffer_.empty())
    stream_.write(buffer_.data(), std::streamsize(buffer_.size()));
  buffer_.clear();
  if (!stream_)
    throw std::runtime_error("Incomplete binary write: " + path_.u8string());
}
void BinaryWriter::Bytes(const void* data, size_t count) {
  constexpr size_t capacity = 1 << 20;
  const auto* bytes = static_cast<const char*>(data);
  if (count >= capacity) {
    Flush();
    stream_.write(bytes, std::streamsize(count));
    if (!stream_)
      throw std::runtime_error("Incomplete binary write: " + path_.u8string());
    return;
  }
  if (buffer_.size() + count > capacity)
    Flush();
  buffer_.insert(buffer_.end(), bytes, bytes + count);
}
void BinaryWriter::String(const std::string& v) {
  Value(uint64_t(v.size()));
  Bytes(v.data(), v.size());
}
void BinaryWriter::Commit() {
  Flush();
  stream_.close();
  if (!stream_)
    throw std::runtime_error("Cannot close binary output");
  PublishFile(temporary_, path_);
}
BinaryReader::BinaryReader(const fs::path& path)
    : stream_(path, std::ios::binary), remaining_(fs::file_size(path)) {
  if (!stream_)
    throw std::runtime_error("Cannot read: " + path.u8string());
}
void BinaryReader::Bytes(void* data, size_t count) {
  if (count > remaining_)
    throw std::runtime_error("Truncated binary data");
  if (count && !stream_.read(static_cast<char*>(data), count))
    throw std::runtime_error("Cannot read binary data");
  remaining_ -= count;
}
std::string BinaryReader::String() {
  const auto n = Value<uint64_t>();
  if (n > remaining_)
    throw std::runtime_error("Invalid string length");
  std::string v(size_t(n), '\0');
  Bytes(v.data(), v.size());
  return v;
}
void BinaryReader::End() {
  if (remaining_)
    throw std::runtime_error("Unexpected binary payload");
}
fs::path FeaturePath(const fs::path& work, uint32_t id) {
  return work / "cache/features" / (std::to_string(id) + ".bin");
}
fs::path MatchesPath(const fs::path& work) {
  return work / "cache/matches.bin";
}
namespace {
constexpr uint32_t FeatureCacheVersion = 2;
constexpr uint32_t ModelCacheVersion = 1;
constexpr size_t kFeatureCacheHeaderBytes = 43;
constexpr size_t kFeatureKeypointEntryBytes = sizeof(std::array<float, 2>) * 2 + sizeof(float);

uint16_t Float32ToHalfScalar(float x) {
  if (!std::isfinite(x) || std::fabs(x) > 65504.0f)
    throw std::runtime_error("Nonfinite or out-of-range float32 value for FP16 encoding");
  uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const uint32_t exp = (bits >> 23) & 0xFFu;
  const uint32_t mant = bits & 0x7FFFFFu;
  if (exp == 0)
    return static_cast<uint16_t>(sign);
  const int e = static_cast<int>(exp) - 127;
  if (e < -25)
    return static_cast<uint16_t>(sign);
  if (e <= -15) {
    const uint32_t full_mant = 0x800000u | mant;
    const uint32_t shift = static_cast<uint32_t>(-1 - e);
    uint32_t sub = full_mant >> shift;
    const uint32_t rem = full_mant & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (sub & 1u) != 0u))
      ++sub;
    return static_cast<uint16_t>(sign | sub);
  }
  uint32_t f16_exp = static_cast<uint32_t>(e + 15);
  uint32_t f16_mant = mant >> 13;
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (f16_mant & 1u) != 0u)) {
    ++f16_mant;
    if (f16_mant == 0x400u) {
      f16_mant = 0;
      ++f16_exp;
    }
  }
  return static_cast<uint16_t>(sign | (f16_exp << 10) | f16_mant);
}

float HalfToFloat32Scalar(uint16_t h) {
  if ((h & 0x7C00u) == 0x7C00u)
    throw std::runtime_error("Nonfinite FP16 value during decode");
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      uint32_t e = 127 - 14;
      while ((mant & 0x400u) == 0u) {
        mant <<= 1;
        --e;
      }
      mant &= 0x3FFu;
      bits = sign | (e << 23) | (mant << 13);
    }
  } else {
    bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

void ValidateFiniteFp16(const uint16_t* src, size_t count) {
  size_t i = 0;
#ifdef __AVX2__
  const __m128i exp_mask = _mm_set1_epi16(0x7C00);
  for (; i + 8 <= count; i += 8) {
    const __m128i hv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    const __m128i is_nan_inf = _mm_cmpeq_epi16(_mm_and_si128(hv, exp_mask), exp_mask);
    if (_mm_movemask_epi8(is_nan_inf) != 0)
      throw std::runtime_error("Nonfinite FP16 value during decode");
  }
#endif
  for (; i < count; ++i) {
    if ((src[i] & 0x7C00u) == 0x7C00u)
      throw std::runtime_error("Nonfinite FP16 value during decode");
  }
}

struct FeatureCacheHeaderInfo {
  uint32_t image = 0;
  uint32_t dimension = 0;
  uint64_t n = 0;
  uint64_t kp_bytes = 0;
  uint64_t desc_bytes = 0;
  uint64_t retrieval_bytes = 0;
  uint64_t color_bytes = 0;
};

FeatureCacheHeaderInfo OpenFeatureCacheStream(const fs::path& path, std::ifstream& stream) {
  stream.open(path, std::ios::binary);
  if (!stream)
    throw std::runtime_error("Cannot read: " + path.u8string());
  const uint64_t file_size = fs::file_size(path);
  char header[kFeatureCacheHeaderBytes]{};
  if (file_size < sizeof(header) || !stream.read(header, sizeof(header)))
    throw std::runtime_error("Truncated feature cache header: " + path.u8string());
  uint64_t magic_len = 0;
  std::memcpy(&magic_len, header, 8);
  uint32_t version = 0;
  std::memcpy(&version, header + 23, 4);
  if (magic_len != 15 || std::memcmp(header + 8, "GEOSUN_FEATURES", 15) != 0)
    throw std::runtime_error("Unsupported feature cache");
  if (version != FeatureCacheVersion)
    throw std::runtime_error(
        "Unsupported feature cache version (expected v2); use a new work directory");
  FeatureCacheHeaderInfo info;
  std::memcpy(&info.image, header + 27, 4);
  std::memcpy(&info.dimension, header + 31, 4);
  std::memcpy(&info.n, header + 35, 8);
  if (info.dimension != 256 || info.n < 32 || info.n > 3072)
    throw std::runtime_error("Invalid feature dimensions");
  info.kp_bytes = info.n * kFeatureKeypointEntryBytes;
  info.desc_bytes = info.n * uint64_t(info.dimension) * sizeof(uint16_t);
  info.retrieval_bytes = sizeof(std::array<float, 256>);
  info.color_bytes = info.n * sizeof(std::array<uint8_t, 3>);
  const uint64_t expected_size =
      sizeof(header) + info.kp_bytes + info.desc_bytes + info.retrieval_bytes + info.color_bytes;
  if (file_size != expected_size)
    throw std::runtime_error("Unexpected feature cache size");
  return info;
}
}  // namespace

void Float32ToFloat16(const float* src, uint16_t* dst, size_t count) {
  if (count == 0)
    return;
  if (!src || !dst)
    throw std::invalid_argument("Null pointer in Float32ToFloat16");
  size_t i = 0;
#ifdef __AVX2__
  const __m256 sign_clear = _mm256_set1_ps(-0.0f);
  const __m256 max_val = _mm256_set1_ps(65504.0f);
  for (; i + 8 <= count; i += 8) {
    const __m256 v = _mm256_loadu_ps(src + i);
    const __m256 abs_v = _mm256_andnot_ps(sign_clear, v);
    const __m256 ok = _mm256_cmp_ps(abs_v, max_val, _CMP_LE_OQ);
    if (_mm256_movemask_ps(ok) != 0xFF)
      throw std::runtime_error("Nonfinite or out-of-range float32 value for FP16 encoding");
    const __m128i hv = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), hv);
  }
#endif
  for (; i < count; ++i)
    dst[i] = Float32ToHalfScalar(src[i]);
}

void Float16ToFloat32(const uint16_t* src, float* dst, size_t count) {
  if (count == 0)
    return;
  if (!src || !dst)
    throw std::invalid_argument("Null pointer in Float16ToFloat32");
  size_t i = 0;
#ifdef __AVX2__
  const __m128i exp_mask = _mm_set1_epi16(0x7C00);
  for (; i + 8 <= count; i += 8) {
    const __m128i hv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    const __m128i is_nan_inf = _mm_cmpeq_epi16(_mm_and_si128(hv, exp_mask), exp_mask);
    if (_mm_movemask_epi8(is_nan_inf) != 0)
      throw std::runtime_error("Nonfinite FP16 value during decode");
    const __m256 fv = _mm256_cvtph_ps(hv);
    _mm256_storeu_ps(dst + i, fv);
  }
#endif
  for (; i < count; ++i)
    dst[i] = HalfToFloat32Scalar(src[i]);
}

void WriteFeatures(const fs::path& path, const FeatureSet& f) {
  if (f.dimension != 256 || f.pixels.size() != f.normalized.size() ||
      f.pixels.size() != f.scores.size() || f.pixels.size() != f.colors.size() ||
      f.descriptors.size() != f.pixels.size() * f.dimension)
    throw std::runtime_error("Invalid feature set dimensions");
  std::vector<uint16_t> desc_fp16(f.descriptors.size());
  Float32ToFloat16(f.descriptors.data(), desc_fp16.data(), f.descriptors.size());
  BinaryWriter out(path);
  out.String("GEOSUN_FEATURES");
  out.Value(FeatureCacheVersion);
  out.Value(f.image);
  out.Value(f.dimension);
  out.Value(uint64_t(f.pixels.size()));
  for (size_t i = 0; i < f.pixels.size(); ++i) {
    out.Value(f.pixels[i]);
    out.Value(f.normalized[i]);
    out.Value(f.scores[i]);
  }
  out.Bytes(desc_fp16.data(), desc_fp16.size() * sizeof(uint16_t));
  out.Value(f.retrieval);
  out.Bytes(f.colors.data(), f.colors.size() * sizeof(f.colors[0]));
  out.Commit();
}
FeatureSet ReadFeatures(const fs::path& path) {
  BinaryReader in(path);
  if (in.String() != "GEOSUN_FEATURES")
    throw std::runtime_error("Unsupported feature cache");
  if (in.Value<uint32_t>() != FeatureCacheVersion)
    throw std::runtime_error(
        "Unsupported feature cache version (expected v2); use a new work directory");
  FeatureSet f;
  f.image = in.Value<uint32_t>();
  f.dimension = in.Value<uint32_t>();
  const auto n = in.Value<uint64_t>();
  if (f.dimension != 256 || n < 32 || n > 3072)
    throw std::runtime_error("Invalid feature dimensions");
  f.pixels.resize(n);
  f.normalized.resize(n);
  f.scores.resize(n);
  std::vector<uint16_t> desc_fp16(n * f.dimension);
  f.descriptors.resize(n * f.dimension);
  for (size_t i = 0; i < n; ++i) {
    f.pixels[i] = in.Value<std::array<float, 2>>();
    f.normalized[i] = in.Value<std::array<float, 2>>();
    f.scores[i] = in.Value<float>();
  }
  in.Bytes(desc_fp16.data(), desc_fp16.size() * sizeof(uint16_t));
  f.retrieval = in.Value<std::array<float, 256>>();
  f.colors.resize(n);
  in.Bytes(f.colors.data(), f.colors.size() * sizeof(f.colors[0]));
  in.End();
  Float16ToFloat32(desc_fp16.data(), f.descriptors.data(), desc_fp16.size());
  for (size_t i = 0; i < n; ++i)
    if (!std::isfinite(f.pixels[i][0]) || !std::isfinite(f.pixels[i][1]) ||
        !std::isfinite(f.normalized[i][0]) || !std::isfinite(f.normalized[i][1]) ||
        !std::isfinite(f.scores[i]))
      throw std::runtime_error("Nonfinite cached feature");
  for (float x : f.retrieval)
    if (!std::isfinite(x))
      throw std::runtime_error("Nonfinite cached feature retrieval");
  return f;
}
FeatureCompactFp16 ReadFeaturesCompactFp16(const fs::path& path) {
  std::ifstream stream;
  const FeatureCacheHeaderInfo info = OpenFeatureCacheStream(path, stream);
  std::vector<uint8_t> kp_buf(static_cast<size_t>(info.kp_bytes));
  if (!stream.read(reinterpret_cast<char*>(kp_buf.data()), std::streamsize(info.kp_bytes)))
    throw std::runtime_error("Cannot read cached feature keypoints");
  FeatureCompactFp16 out;
  out.image = info.image;
  out.dimension = info.dimension;
  out.normalized.resize(size_t(info.n));
  for (size_t i = 0; i < size_t(info.n); ++i) {
    float vals[5]{};
    std::memcpy(vals, kp_buf.data() + i * kFeatureKeypointEntryBytes, kFeatureKeypointEntryBytes);
    if (!std::isfinite(vals[0]) || !std::isfinite(vals[1]) || !std::isfinite(vals[2]) ||
        !std::isfinite(vals[3]) || !std::isfinite(vals[4]))
      throw std::runtime_error("Nonfinite cached feature");
    out.normalized[i] = {vals[2], vals[3]};
  }
  out.descriptors_fp16.resize(size_t(info.n) * size_t(info.dimension));
  if (!stream.read(reinterpret_cast<char*>(out.descriptors_fp16.data()),
                   std::streamsize(info.desc_bytes)))
    throw std::runtime_error("Cannot read cached feature descriptors");
  ValidateFiniteFp16(out.descriptors_fp16.data(), out.descriptors_fp16.size());
  return out;
}
FeaturePixelsAndColors ReadFeaturePixelsAndColors(const fs::path& path) {
  std::ifstream stream;
  const FeatureCacheHeaderInfo info = OpenFeatureCacheStream(path, stream);
  std::vector<uint8_t> kp_buf(static_cast<size_t>(info.kp_bytes));
  if (!stream.read(reinterpret_cast<char*>(kp_buf.data()), std::streamsize(info.kp_bytes)))
    throw std::runtime_error("Cannot read cached feature keypoints");
  stream.seekg(std::streamoff(kFeatureCacheHeaderBytes + info.kp_bytes + info.desc_bytes +
                              info.retrieval_bytes),
               std::ios::beg);
  FeaturePixelsAndColors out;
  out.image = info.image;
  out.pixels.resize(size_t(info.n));
  out.colors.resize(size_t(info.n));
  if (!stream.read(reinterpret_cast<char*>(out.colors.data()), std::streamsize(info.color_bytes)))
    throw std::runtime_error("Cannot read cached feature colors");
  for (size_t i = 0; i < size_t(info.n); ++i) {
    float vals[5]{};
    std::memcpy(vals, kp_buf.data() + i * kFeatureKeypointEntryBytes, kFeatureKeypointEntryBytes);
    if (!std::isfinite(vals[0]) || !std::isfinite(vals[1]) || !std::isfinite(vals[2]) ||
        !std::isfinite(vals[3]) || !std::isfinite(vals[4]))
      throw std::runtime_error("Nonfinite cached feature");
    out.pixels[i] = {double(vals[0]), double(vals[1])};
  }
  return out;
}
std::array<float, 256> ReadFeatureRetrieval(const fs::path& path) {
  std::ifstream stream;
  const FeatureCacheHeaderInfo info = OpenFeatureCacheStream(path, stream);
  const uint64_t retrieval_offset = kFeatureCacheHeaderBytes + info.kp_bytes + info.desc_bytes;
  stream.seekg(std::streamoff(retrieval_offset), std::ios::beg);
  std::array<float, 256> retrieval{};
  if (!stream.read(reinterpret_cast<char*>(retrieval.data()), sizeof(retrieval)))
    throw std::runtime_error("Cannot read cached feature retrieval");
  for (float x : retrieval)
    if (!std::isfinite(x))
      throw std::runtime_error("Nonfinite cached feature retrieval");
  return retrieval;
}
namespace {
constexpr char MatchArchiveMagic[8] = {'G', 'S', 'M', 'A', 'T', 'C', 'H', '1'};
constexpr uint32_t MatchArchiveEndTag = 0x4D454E44u;
constexpr size_t MatchArchiveBufferBytes = 1 << 20;
void ValidateMatch(const Match& p) {
  if (p.a >= 3072 || p.b >= 3072 || !std::isfinite(p.score))
    throw std::runtime_error("Invalid cached match");
}
}  // namespace
MatchArchiveWriter::MatchArchiveWriter(const fs::path& path) : path_(path) {
  fs::create_directories(path.parent_path());
  buffer_.reserve(MatchArchiveBufferBytes);
  if (fs::exists(path)) {
    const uint64_t size = fs::file_size(path);
    if (size < sizeof(MatchArchiveMagic))
      throw std::runtime_error("Truncated match archive header: " + path.u8string());
    stream_.open(path, std::ios::binary | std::ios::in | std::ios::out);
    if (!stream_)
      throw std::runtime_error("Cannot open match archive for append: " + path.u8string());
    char magic[8]{};
    if (!stream_.read(magic, sizeof(magic)) ||
        std::memcmp(magic, MatchArchiveMagic, sizeof(magic)) != 0)
      throw std::runtime_error("Unsupported match archive: " + path.u8string());
    stream_.seekp(0, std::ios::end);
  } else {
    stream_.open(path, std::ios::binary | std::ios::out | std::ios::trunc);
    if (!stream_)
      throw std::runtime_error("Cannot create match archive: " + path.u8string());
    stream_.write(MatchArchiveMagic, sizeof(MatchArchiveMagic));
    stream_.flush();
    if (!stream_)
      throw std::runtime_error("Cannot write match archive header: " + path.u8string());
  }
}
MatchArchiveWriter::~MatchArchiveWriter() = default;
void MatchArchiveWriter::Append(const MatchSet& m) {
  if (m.a >= m.b || m.matches.size() > 3072)
    throw std::runtime_error("Invalid match record");
  for (const auto& p : m.matches)
    ValidateMatch(p);
  const uint32_t count = uint32_t(m.matches.size());
  const size_t record_bytes = 12 + size_t(count) * sizeof(Match) + 4;
  if (buffer_.size() + record_bytes > MatchArchiveBufferBytes)
    Flush();
  const size_t offset = buffer_.size();
  buffer_.resize(offset + record_bytes);
  char* dst = buffer_.data() + offset;
  std::memcpy(dst, &m.a, 4);
  std::memcpy(dst + 4, &m.b, 4);
  std::memcpy(dst + 8, &count, 4);
  if (count)
    std::memcpy(dst + 12, m.matches.data(), size_t(count) * sizeof(Match));
  std::memcpy(dst + 12 + size_t(count) * sizeof(Match), &MatchArchiveEndTag, 4);
}
void MatchArchiveWriter::Flush() {
  if (!buffer_.empty()) {
    stream_.write(buffer_.data(), std::streamsize(buffer_.size()));
    buffer_.clear();
  }
  stream_.flush();
  if (!stream_)
    throw std::runtime_error("Incomplete match archive write: " + path_.u8string());
}
MatchArchiveIndex IndexMatchArchive(const fs::path& path, bool truncate_incomplete) {
  MatchArchiveIndex index;
  if (!fs::exists(path))
    return index;
  const uint64_t file_size = fs::file_size(path);
  if (file_size < sizeof(MatchArchiveMagic)) {
    if (!truncate_incomplete)
      throw std::runtime_error("Truncated match archive: " + path.u8string());
    if (file_size > 0) {
      std::ifstream in(path, std::ios::binary);
      char magic[8]{};
      in.read(magic, std::streamsize(file_size));
      if (!in || std::memcmp(magic, MatchArchiveMagic, size_t(file_size)) != 0)
        throw std::runtime_error("Unsupported match archive: " + path.u8string());
    }
    fs::remove(path);
    return index;
  }
  std::vector<char> io_buffer(MatchArchiveBufferBytes);
  std::ifstream in;
  in.rdbuf()->pubsetbuf(io_buffer.data(), std::streamsize(io_buffer.size()));
  in.open(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("Cannot read match archive: " + path.u8string());
  char magic[8]{};
  if (!in.read(magic, sizeof(magic)) ||
      std::memcmp(magic, MatchArchiveMagic, sizeof(magic)) != 0)
    throw std::runtime_error("Unsupported match archive: " + path.u8string());
  uint64_t offset = sizeof(MatchArchiveMagic), last_valid = offset;
  bool truncated = false;
  std::vector<Match> matches(3072);
  while (offset < file_size) {
    if (file_size - offset < 12) {
      truncated = true;
      break;
    }
    uint32_t header[3]{};
    if (!in.read(reinterpret_cast<char*>(header), sizeof(header)))
      throw std::runtime_error("Cannot read match archive record");
    const uint32_t a = header[0], b = header[1], count = header[2];
    if (a >= b || count > 3072)
      throw std::runtime_error("Invalid match archive record");
    const uint64_t record_bytes = 12 + uint64_t(count) * sizeof(Match) + 4;
    if (file_size - offset < record_bytes) {
      truncated = true;
      break;
    }
    if (count && !in.read(reinterpret_cast<char*>(matches.data()),
                          std::streamsize(size_t(count) * sizeof(Match))))
      throw std::runtime_error("Cannot read match archive payload");
    for (uint32_t i = 0; i < count; ++i)
      ValidateMatch(matches[i]);
    uint32_t end_tag = 0;
    if (!in.read(reinterpret_cast<char*>(&end_tag), sizeof(end_tag)))
      throw std::runtime_error("Cannot read match archive end tag");
    if (end_tag != MatchArchiveEndTag)
      throw std::runtime_error("Corrupted match archive end tag");
    index.emplace(std::make_pair(a, b), offset);
    offset += record_bytes;
    last_valid = offset;
  }
  if (truncated) {
    if (!truncate_incomplete)
      throw std::runtime_error("Truncated match archive: " + path.u8string());
    in.close();
    fs::resize_file(path, last_valid);
  }
  return index;
}
MatchSet ReadMatchRecord(std::ifstream& stream, uint64_t offset, uint32_t expected_a,
                         uint32_t expected_b) {
  stream.seekg(std::streamoff(offset), std::ios::beg);
  uint32_t header[3]{};
  if (!stream.read(reinterpret_cast<char*>(header), sizeof(header)))
    throw std::runtime_error("Cannot read match archive record");
  const uint32_t a = header[0], b = header[1], count = header[2];
  if (a != expected_a || b != expected_b || a >= b || count > 3072)
    throw std::runtime_error("Invalid match cache");
  MatchSet m{a, b, {}};
  m.matches.resize(count);
  if (count && !stream.read(reinterpret_cast<char*>(m.matches.data()),
                            std::streamsize(size_t(count) * sizeof(Match))))
    throw std::runtime_error("Truncated match cache payload");
  uint32_t end_tag = 0;
  if (!stream.read(reinterpret_cast<char*>(&end_tag), sizeof(end_tag)) ||
      end_tag != MatchArchiveEndTag)
    throw std::runtime_error("Corrupted match cache record");
  for (const auto& p : m.matches)
    ValidateMatch(p);
  return m;
}
void WriteModel(const fs::path& path, const Reconstruction& model) {
  BinaryWriter out(path);
  out.String("GEOSUN_RECONSTRUCTION");
  out.Value(ModelCacheVersion);
  out.String(Json({model.cameras[0].ToJson(), model.cameras[1].ToJson()}).dump());
  out.Value(model.gauge_image);
  out.Value(model.scale_image);
  out.Value(model.gauge_baseline);
  out.Value(uint64_t(model.images.size()));
  out.Value(uint64_t(model.points.size()));
  for (const auto& image : model.images) {
    out.Value(image.camera);
    out.Value(uint8_t(image.registered));
    out.Value(image.pose.params);
    out.Value(uint64_t(image.pixels.size()));
    for (const auto& xy : image.pixels) {
      out.Value(xy.x());
      out.Value(xy.y());
    }
  }
  for (const auto& p : model.points) {
    for (int i = 0; i < 3; ++i)
      out.Value(p.xyz[i]);
    out.Value(p.color);
    out.Value(p.error);
    out.Value(uint64_t(p.track.size()));
    for (const auto& o : p.track) {
      out.Value(o.image);
      out.Value(o.feature);
    }
  }
  out.Commit();
}
Reconstruction ReadModel(const fs::path& path) {
  BinaryReader in(path);
  if (in.String() != "GEOSUN_RECONSTRUCTION" || in.Value<uint32_t>() != ModelCacheVersion)
    throw std::runtime_error("Unsupported reconstruction cache");
  Reconstruction m;
  const auto c = Json::parse(in.String());
  for (int i = 0; i < 2; ++i)
    m.cameras[i] = Camera::FromJson(c[i]);
  m.gauge_image = in.Value<uint32_t>();
  m.scale_image = in.Value<uint32_t>();
  m.gauge_baseline = in.Value<double>();
  if (!std::isfinite(m.gauge_baseline) || m.gauge_baseline <= 0.0)
    throw std::runtime_error("Invalid reconstruction gauge baseline");
  const auto ni = in.Value<uint64_t>(), np = in.Value<uint64_t>();
  if (ni > 1000000 || np > fs::file_size(path) / 43)
    throw std::runtime_error("Invalid reconstruction counts");
  m.images.resize(ni);
  m.points.resize(np);
  for (auto& image : m.images) {
    image.camera = in.Value<uint32_t>();
    image.registered = in.Value<uint8_t>() != 0;
    image.pose.params = in.Value<std::array<double, 7>>();
    const auto n = in.Value<uint64_t>();
    if (image.camera >= 2 || n > 12288)
      throw std::runtime_error("Invalid reconstruction image");
    for (double v : image.pose.params)
      if (!std::isfinite(v))
        throw std::runtime_error("Nonfinite reconstruction pose");
    if (image.registered) {
      const double qn = image.pose.params[0] * image.pose.params[0] +
                        image.pose.params[1] * image.pose.params[1] +
                        image.pose.params[2] * image.pose.params[2] +
                        image.pose.params[3] * image.pose.params[3];
      if (qn < 0.95 * 0.95 || qn > 1.05 * 1.05)
        throw std::runtime_error("Invalid reconstruction pose quaternion norm");
    }
    image.pixels.resize(n);
    for (auto& xy : image.pixels) {
      const double x = in.Value<double>(), y = in.Value<double>();
      if (!std::isfinite(x) || !std::isfinite(y))
        throw std::runtime_error("Nonfinite reconstruction pixel");
      xy = {x, y};
    }
  }
  for (auto& p : m.points) {
    for (int i = 0; i < 3; ++i)
      p.xyz[i] = in.Value<double>();
    p.color = in.Value<std::array<uint8_t, 3>>();
    p.error = in.Value<double>();
    const auto n = in.Value<uint64_t>();
    if (n > ni || !p.xyz.allFinite() || !std::isfinite(p.error))
      throw std::runtime_error("Invalid reconstruction point");
    p.track.resize(n);
    for (auto& o : p.track) {
      o.image = in.Value<uint32_t>();
      o.feature = in.Value<uint32_t>();
      if (o.image >= ni || o.feature >= m.images[o.image].pixels.size())
        throw std::runtime_error("Out-of-range reconstruction track observation");
    }
  }
  in.End();
  m.RebuildReferences();
  return m;
}
}  // namespace geosun
