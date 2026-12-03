#pragma once

#include "core/runtime.h"
#include "nn/tensor.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace geosun::nn {

struct WeightTensorInfo {
  std::string name;
  DType dtype = DType::F32;
  std::vector<int64_t> shape;
  uint64_t offset = 0;
  uint64_t length = 0;
};

struct WeightWriteEntry {
  std::string name;
  DType dtype = DType::F32;
  std::vector<int64_t> shape;
  const void* data = nullptr;
  size_t bytes = 0;
};

/// Memory-mapped reader for 64-byte aligned `.gsw` ("GSW1") weight archives.
class WeightFile {
 public:
  WeightFile() = default;
  ~WeightFile();
  WeightFile(WeightFile&&) noexcept;
  WeightFile& operator=(WeightFile&&) noexcept;
  WeightFile(const WeightFile&) = delete;
  WeightFile& operator=(const WeightFile&) = delete;

  static WeightFile Open(const fs::path& path);

  const std::string& ModelName() const;
  const Json& Meta() const;
  bool Contains(const std::string& name) const;
  std::vector<std::string> Names() const;
  const WeightTensorInfo& Info(const std::string& name) const;
  const uint8_t* RawData(const std::string& name) const;

  OwnedTensor Load(const std::string& name, StreamHandle stream = {},
                   std::optional<DType> cast = std::nullopt) const;

 private:
  struct Implementation;
  std::unique_ptr<Implementation> impl_;
};

/// Atomically writes a 64-byte aligned `.gsw` ("GSW1") weight archive.
void WriteWeightFile(const fs::path& path, const std::string& model_name, const Json& meta,
                     const std::vector<WeightWriteEntry>& entries);

}  // namespace geosun::nn
