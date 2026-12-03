#include "nn/weight_file.h"
#include "gpu/device_cuda.h"
#include "nn/ops.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace geosun::nn {
namespace {

constexpr uint64_t kAlign64 = 64;
constexpr char kMagic[4] = {'G', 'S', 'W', '1'};

uint64_t AlignUp64(uint64_t n) {
  return (n + (kAlign64 - 1)) & ~(kAlign64 - 1);
}

uint64_t CheckedEntryNumel(const std::vector<int64_t>& shape) {
  if (shape.empty())
    return 0;
  uint64_t total = 1;
  for (int64_t d : shape) {
    if (d < 0)
      throw std::runtime_error("Negative shape dimension in .gsw weight file");
    const uint64_t ud = static_cast<uint64_t>(d);
    if (ud != 0 && total > std::numeric_limits<uint64_t>::max() / ud)
      throw std::runtime_error("Shape element count overflow in .gsw weight file");
    total *= ud;
  }
  return total;
}

class MappedReadOnlyFile {
 public:
  MappedReadOnlyFile() = default;
  ~MappedReadOnlyFile() { Close(); }
  MappedReadOnlyFile(const MappedReadOnlyFile&) = delete;
  MappedReadOnlyFile& operator=(const MappedReadOnlyFile&) = delete;

  void Open(const fs::path& path) {
    Close();
#ifdef _WIN32
    file_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                        FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file_ == INVALID_HANDLE_VALUE)
      throw std::runtime_error("Cannot open weight file: " + path.u8string());
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(file_, &sz) || sz.QuadPart <= 0) {
      Close();
      throw std::runtime_error("Weight file is empty or unreadable: " + path.u8string());
    }
    size_ = static_cast<size_t>(sz.QuadPart);
    mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mapping_) {
      Close();
      throw std::runtime_error("Cannot create file mapping for: " + path.u8string());
    }
    data_ = static_cast<const uint8_t*>(MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0));
    if (!data_) {
      Close();
      throw std::runtime_error("Cannot map view of weight file: " + path.u8string());
    }
#else
    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ < 0)
      throw std::runtime_error("Cannot open weight file: " + path.u8string());
    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size <= 0) {
      Close();
      throw std::runtime_error("Weight file is empty or unreadable: " + path.u8string());
    }
    size_ = static_cast<size_t>(st.st_size);
    void* mapped = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped == MAP_FAILED) {
      Close();
      throw std::runtime_error("Cannot mmap weight file: " + path.u8string());
    }
    data_ = static_cast<const uint8_t*>(mapped);
#endif
  }

  void Close() noexcept {
#ifdef _WIN32
    if (data_) {
      UnmapViewOfFile(data_);
      data_ = nullptr;
    }
    if (mapping_) {
      CloseHandle(mapping_);
      mapping_ = nullptr;
    }
    if (file_ != INVALID_HANDLE_VALUE) {
      CloseHandle(file_);
      file_ = INVALID_HANDLE_VALUE;
    }
#else
    if (data_) {
      munmap(const_cast<uint8_t*>(data_), size_);
      data_ = nullptr;
    }
    if (fd_ >= 0) {
      close(fd_);
      fd_ = -1;
    }
#endif
    size_ = 0;
  }

  const uint8_t* Data() const { return data_; }
  size_t Size() const { return size_; }

 private:
#ifdef _WIN32
  HANDLE file_ = INVALID_HANDLE_VALUE;
  HANDLE mapping_ = nullptr;
#else
  int fd_ = -1;
#endif
  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
};

}  // namespace

struct WeightFile::Implementation {
  MappedReadOnlyFile mapped;
  std::string model_name;
  Json meta = Json::object();
  uint64_t payload_offset = 0;
  std::map<std::string, WeightTensorInfo> tensors;
};

WeightFile::~WeightFile() = default;
WeightFile::WeightFile(WeightFile&&) noexcept = default;
WeightFile& WeightFile::operator=(WeightFile&&) noexcept = default;

WeightFile WeightFile::Open(const fs::path& path) {
  auto impl = std::make_unique<Implementation>();
  impl->mapped.Open(path);

  const uint8_t* base = impl->mapped.Data();
  const size_t file_size = impl->mapped.Size();
  if (file_size < 8)
    throw std::runtime_error("Invalid .gsw file (smaller than 8-byte header)");
  if (std::memcmp(base, kMagic, 4) != 0)
    throw std::runtime_error("Invalid .gsw magic header");

  uint32_t json_len = 0;
  std::memcpy(&json_len, base + 4, sizeof(json_len));
  if (json_len == 0 || static_cast<uint64_t>(json_len) > file_size - 8)
    throw std::runtime_error("Invalid .gsw JSON header length");

  const uint64_t payload_offset = AlignUp64(8ULL + static_cast<uint64_t>(json_len));
  if (payload_offset > file_size)
    throw std::runtime_error("Truncated .gsw padding before payload");
  impl->payload_offset = payload_offset;

  const Json header =
      Json::parse(reinterpret_cast<const char*>(base + 8),
                  reinterpret_cast<const char*>(base + 8 + json_len));
  if (!header.is_object())
    throw std::runtime_error(".gsw header must be a JSON object");
  if (!header.contains("format") || header.at("format") != "gsw")
    throw std::runtime_error("Unexpected .gsw format field");
  if (!header.contains("version") || header.at("version") != 1)
    throw std::runtime_error("Unsupported .gsw version");
  if (!header.contains("model") || !header.at("model").is_string())
    throw std::runtime_error("Missing .gsw model field");
  if (!header.contains("meta") || !header.at("meta").is_object())
    throw std::runtime_error("Missing .gsw meta object");
  if (!header.contains("tensors") || !header.at("tensors").is_object())
    throw std::runtime_error("Missing .gsw tensors object");

  impl->model_name = header.at("model").get<std::string>();
  impl->meta = header.at("meta");

  const uint64_t payload_bytes = static_cast<uint64_t>(file_size) - payload_offset;
  for (const auto& [name, entry] : header.at("tensors").items()) {
    if (!entry.is_object())
      throw std::runtime_error("Invalid tensor entry in .gsw: " + name);
    WeightTensorInfo info;
    info.name = name;
    info.dtype = ParseDType(entry.at("dtype").get<std::string>());
    info.shape = entry.at("shape").get<std::vector<int64_t>>();
    info.offset = entry.at("offset").get<uint64_t>();
    info.length = entry.at("length").get<uint64_t>();

    if (info.offset % kAlign64 != 0)
      throw std::runtime_error("Tensor payload offset not 64-byte aligned: " + name);
    const uint64_t expected_bytes = CheckedEntryNumel(info.shape) * DTypeBytes(info.dtype);
    if (info.length != expected_bytes)
      throw std::runtime_error("Tensor byte length does not match shape/dtype: " + name);
    if (info.offset > payload_bytes || info.length > payload_bytes - info.offset)
      throw std::runtime_error("Tensor payload out of file bounds: " + name);
    impl->tensors.emplace(name, std::move(info));
  }

  WeightFile wf;
  wf.impl_ = std::move(impl);
  return wf;
}

const std::string& WeightFile::ModelName() const {
  if (!impl_)
    throw std::runtime_error("WeightFile is not open");
  return impl_->model_name;
}

const Json& WeightFile::Meta() const {
  if (!impl_)
    throw std::runtime_error("WeightFile is not open");
  return impl_->meta;
}

bool WeightFile::Contains(const std::string& name) const {
  return impl_ && impl_->tensors.find(name) != impl_->tensors.end();
}

std::vector<std::string> WeightFile::Names() const {
  if (!impl_)
    return {};
  std::vector<std::string> out;
  out.reserve(impl_->tensors.size());
  for (const auto& [k, _] : impl_->tensors)
    out.push_back(k);
  return out;
}

const WeightTensorInfo& WeightFile::Info(const std::string& name) const {
  if (!impl_)
    throw std::runtime_error("WeightFile is not open");
  const auto it = impl_->tensors.find(name);
  if (it == impl_->tensors.end())
    throw std::runtime_error("Missing tensor in .gsw: " + name);
  return it->second;
}

const uint8_t* WeightFile::RawData(const std::string& name) const {
  const auto& info = Info(name);
  return impl_->mapped.Data() + impl_->payload_offset + info.offset;
}

OwnedTensor WeightFile::Load(const std::string& name, StreamHandle stream,
                             std::optional<DType> cast) const {
  const auto& info = Info(name);
  const uint8_t* raw = impl_->mapped.Data() + impl_->payload_offset + info.offset;
  if (!cast.has_value() || *cast == info.dtype) {
    return OwnedTensor::FromHostRaw(info.shape, info.dtype, raw, static_cast<size_t>(info.length),
                                    stream);
  }
  OwnedTensor tmp = OwnedTensor::FromHostRaw(info.shape, info.dtype, raw,
                                             static_cast<size_t>(info.length), stream);
  OwnedTensor out = OwnedTensor::Allocate(info.shape, *cast);
  CastInto(stream, tmp.Tensor(), out.Tensor());
  SynchronizeStream(stream);
  return out;
}

void WriteWeightFile(const fs::path& path, const std::string& model_name, const Json& meta,
                     const std::vector<WeightWriteEntry>& entries) {
  if (!meta.is_object())
    throw std::runtime_error("WriteWeightFile requires meta to be a JSON object");

  Json tensors_json = Json::object();
  uint64_t running_offset = 0;
  for (const auto& e : entries) {
    const uint64_t expected_bytes = CheckedEntryNumel(e.shape) * DTypeBytes(e.dtype);
    if (e.bytes != expected_bytes)
      throw std::runtime_error("WriteWeightFile byte size mismatch for tensor: " + e.name);
    if (e.bytes > 0 && e.data == nullptr)
      throw std::runtime_error("WriteWeightFile null data pointer for tensor: " + e.name);
    if (tensors_json.contains(e.name))
      throw std::runtime_error("Duplicate tensor name in WriteWeightFile: " + e.name);
    running_offset = AlignUp64(running_offset);
    tensors_json[e.name] = {{"dtype", DTypeName(e.dtype)},
                            {"shape", e.shape},
                            {"offset", running_offset},
                            {"length", static_cast<uint64_t>(e.bytes)}};
    running_offset += static_cast<uint64_t>(e.bytes);
  }

  const Json header = {{"format", "gsw"},
                       {"version", 1},
                       {"model", model_name},
                       {"meta", meta},
                       {"tensors", std::move(tensors_json)}};
  const std::string json_str = header.dump();
  if (json_str.size() > std::numeric_limits<uint32_t>::max())
    throw std::runtime_error("WeightFile JSON header exceeds 4 GiB");

  const uint32_t json_len = static_cast<uint32_t>(json_str.size());
  const uint64_t header_end = 8ULL + static_cast<uint64_t>(json_len);
  const uint64_t payload_offset = AlignUp64(header_end);
  const size_t header_pad = static_cast<size_t>(payload_offset - header_end);

  if (path.has_parent_path())
    fs::create_directories(path.parent_path());

  fs::path temp = path;
  temp += ".writing";
  {
    std::ofstream out(temp, std::ios::binary | std::ios::trunc);
    if (!out)
      throw std::runtime_error("Cannot open temp weight file for writing: " + temp.u8string());

    out.write(kMagic, 4);
    out.write(reinterpret_cast<const char*>(&json_len), sizeof(json_len));
    out.write(json_str.data(), static_cast<std::streamsize>(json_str.size()));

    static const char zeros[64] = {};
    if (header_pad > 0)
      out.write(zeros, static_cast<std::streamsize>(header_pad));

    uint64_t written_payload = 0;
    for (const auto& e : entries) {
      const uint64_t aligned = AlignUp64(written_payload);
      if (aligned > written_payload) {
        out.write(zeros, static_cast<std::streamsize>(aligned - written_payload));
        written_payload = aligned;
      }
      if (e.bytes > 0) {
        out.write(static_cast<const char*>(e.data), static_cast<std::streamsize>(e.bytes));
        written_payload += static_cast<uint64_t>(e.bytes);
      }
    }
    out.flush();
    if (!out)
      throw std::runtime_error("Failed writing .gsw weight file: " + temp.u8string());
  }
  PublishFile(temp, path);
}

}  // namespace geosun::nn
