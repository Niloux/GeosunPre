#pragma once

#include "gpu/device.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace geosun::nn {

enum class DType : uint8_t {
  F32 = 0,
  F16 = 1,
  I32 = 2,
  I64 = 3,
};

size_t DTypeBytes(DType dt);
const char* DTypeName(DType dt);
DType ParseDType(const std::string& name);

/// Converts an IEEE-754 float32 value to binary16 bits (round-to-nearest-even).
uint16_t FloatToHalfBits(float value);
/// Converts IEEE-754 binary16 bits to float32.
float HalfBitsToFloat(uint16_t bits);

/// Non-owning view of a contiguous row-major device tensor.
struct NnTensor {
  void* data = nullptr;
  std::vector<int64_t> shape;
  DType dtype = DType::F32;

  bool Empty() const { return data == nullptr || Numel() == 0; }
  int Rank() const { return static_cast<int>(shape.size()); }
  int64_t Dim(int index) const;
  size_t Numel() const;
  size_t Bytes() const;

  NnTensor View(std::vector<int64_t> new_shape) const;
  NnTensor Slice0(int64_t start, int64_t count) const;

  template <class T>
  T* Ptr() const {
    return static_cast<T*>(data);
  }
};

/// Reference-counted owning wrapper over a DeviceBuffer.
class OwnedTensor {
 public:
  std::shared_ptr<DeviceBuffer> buffer;
  std::vector<int64_t> shape;
  DType dtype = DType::F32;

  NnTensor Tensor() const;

  static OwnedTensor Allocate(std::vector<int64_t> shape, DType dtype);
  static OwnedTensor FromHostRaw(std::vector<int64_t> shape, DType dtype, const void* data,
                                 size_t bytes, StreamHandle stream = {});
  static OwnedTensor FromHostF32(std::vector<int64_t> shape, const float* data,
                                 StreamHandle stream = {});
  static OwnedTensor FromHostI32(std::vector<int64_t> shape, const int32_t* data,
                                 StreamHandle stream = {});

  std::vector<float> ToHostF32(StreamHandle stream = {}) const;
  std::vector<int32_t> ToHostI32(StreamHandle stream = {}) const;
};

/// Grow-only slab bump allocator for intermediate GPU activations.
/// Existing device pointers remain valid across slab growth.
class ActivationArena {
 public:
  static constexpr size_t kAlignment = 256;

  struct Mark {
    size_t slab_index = 0;
    size_t offset = 0;
  };

  explicit ActivationArena(size_t min_slab_bytes = 64ull << 20);
  ~ActivationArena();

  ActivationArena(const ActivationArena&) = delete;
  ActivationArena& operator=(const ActivationArena&) = delete;

  Mark Save() const;
  void ResetTo(Mark mark);
  NnTensor Allocate(std::vector<int64_t> shape, DType dtype);
  void Release();

  size_t AllocatedBytes() const;
  size_t PeakBytes() const { return peak_bytes_; }

 private:
  struct Slab {
    std::unique_ptr<DeviceBuffer> buffer;
    size_t offset = 0;
  };

  size_t min_slab_bytes_ = 64ull << 20;
  std::vector<Slab> slabs_;
  size_t active_slab_ = 0;
  size_t peak_bytes_ = 0;

  size_t CurrentUsedBytes() const;
};

/// RAII scope that restores an ActivationArena cursor on destruction.
class ArenaScope {
 public:
  explicit ArenaScope(ActivationArena& arena) : arena_(arena), mark_(arena.Save()) {}
  ~ArenaScope() { arena_.ResetTo(mark_); }

  ArenaScope(const ArenaScope&) = delete;
  ArenaScope& operator=(const ArenaScope&) = delete;

 private:
  ActivationArena& arena_;
  ActivationArena::Mark mark_;
};

}  // namespace geosun::nn
