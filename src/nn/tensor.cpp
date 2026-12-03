#include "nn/tensor.h"
#include "gpu/device_cuda.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace geosun::nn {
namespace {

size_t AlignUp256(size_t n) {
  return (n + (ActivationArena::kAlignment - 1)) & ~(ActivationArena::kAlignment - 1);
}

size_t CheckedNumel(const std::vector<int64_t>& shape) {
  if (shape.empty())
    return 0;
  size_t total = 1;
  for (int64_t d : shape) {
    if (d < 0)
      throw std::runtime_error("Negative tensor dimension is not supported");
    const size_t ud = static_cast<size_t>(d);
    if (ud != 0 && total > std::numeric_limits<size_t>::max() / ud)
      throw std::runtime_error("Tensor element count overflows size_t");
    total *= ud;
  }
  return total;
}

}  // namespace

size_t DTypeBytes(DType dt) {
  switch (dt) {
    case DType::F32:
      return 4;
    case DType::F16:
      return 2;
    case DType::I32:
      return 4;
    case DType::I64:
      return 8;
  }
  throw std::runtime_error("Unknown DType");
}

const char* DTypeName(DType dt) {
  switch (dt) {
    case DType::F32:
      return "f32";
    case DType::F16:
      return "f16";
    case DType::I32:
      return "i32";
    case DType::I64:
      return "i64";
  }
  throw std::runtime_error("Unknown DType");
}

DType ParseDType(const std::string& name) {
  if (name == "f32" || name == "float32")
    return DType::F32;
  if (name == "f16" || name == "float16")
    return DType::F16;
  if (name == "i32" || name == "int32")
    return DType::I32;
  if (name == "i64" || name == "int64")
    return DType::I64;
  throw std::runtime_error("Unknown dtype: " + name);
}

uint16_t FloatToHalfBits(float value) {
  uint32_t f = 0;
  std::memcpy(&f, &value, sizeof(f));
  const uint32_t sign = (f >> 16) & 0x8000u;
  const uint32_t exp = (f >> 23) & 0xFFu;
  const uint32_t mant = f & 0x007FFFFFu;

  if (exp == 0xFFu) {
    if (mant == 0)
      return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
  }

  const int32_t unbiased = static_cast<int32_t>(exp) - 127;
  if (unbiased > 15)
    return static_cast<uint16_t>(sign | 0x7C00u);

  if (unbiased < -14) {
    if (unbiased < -24)
      return static_cast<uint16_t>(sign);
    const uint32_t full_mant = mant | 0x00800000u;
    const int shift = -14 - unbiased + 13;
    const uint32_t half_mant = full_mant >> shift;
    const uint32_t rem = full_mant & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1);
    uint32_t rounded = half_mant;
    if (rem > halfway || (rem == halfway && (half_mant & 1u) != 0))
      ++rounded;
    return static_cast<uint16_t>(sign | rounded);
  }

  const uint32_t half_exp = static_cast<uint32_t>(unbiased + 15) << 10;
  const uint32_t rem = mant & 0x1FFFu;
  uint32_t half_mant = mant >> 13;
  if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u) != 0)) {
    ++half_mant;
    if (half_mant == 0x0400u)
      return static_cast<uint16_t>(sign | (half_exp + 0x0400u));
  }
  return static_cast<uint16_t>(sign | half_exp | half_mant);
}

float HalfBitsToFloat(uint16_t bits) {
  const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
  const uint32_t exp = (bits >> 10) & 0x1Fu;
  const uint32_t mant = bits & 0x03FFu;
  uint32_t f = 0;
  if (exp == 0) {
    if (mant == 0) {
      f = sign;
    } else {
      uint32_t m = mant;
      uint32_t e = 127 - 14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      f = sign | (e << 23) | (m << 13);
    }
  } else if (exp == 0x1Fu) {
    f = sign | 0x7F800000u | (mant << 13);
  } else {
    const uint32_t e = exp + (127 - 15);
    f = sign | (e << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}

int64_t NnTensor::Dim(int index) const {
  const int r = Rank();
  const int resolved = index < 0 ? r + index : index;
  if (resolved < 0 || resolved >= r)
    throw std::runtime_error("Tensor dimension index out of range");
  return shape[static_cast<size_t>(resolved)];
}

size_t NnTensor::Numel() const {
  return CheckedNumel(shape);
}

size_t NnTensor::Bytes() const {
  return Numel() * DTypeBytes(dtype);
}

NnTensor NnTensor::View(std::vector<int64_t> new_shape) const {
  const size_t target = CheckedNumel(new_shape);
  if (target != Numel())
    throw std::runtime_error("NnTensor::View element count mismatch");
  return NnTensor{data, std::move(new_shape), dtype};
}

NnTensor NnTensor::Slice0(int64_t start, int64_t count) const {
  if (shape.empty())
    throw std::runtime_error("Cannot slice rank-0 tensor");
  if (start < 0 || count < 0 || start + count > shape[0])
    throw std::runtime_error("NnTensor::Slice0 out of range");
  size_t stride0 = 1;
  for (size_t i = 1; i < shape.size(); ++i)
    stride0 *= static_cast<size_t>(shape[i]);
  std::vector<int64_t> out_shape = shape;
  out_shape[0] = count;
  const size_t byte_offset = static_cast<size_t>(start) * stride0 * DTypeBytes(dtype);
  auto* base = static_cast<uint8_t*>(data);
  return NnTensor{count == 0 ? nullptr : static_cast<void*>(base + byte_offset),
                  std::move(out_shape), dtype};
}

NnTensor OwnedTensor::Tensor() const {
  return NnTensor{buffer ? buffer->data : nullptr, shape, dtype};
}

OwnedTensor OwnedTensor::Allocate(std::vector<int64_t> shape, DType dtype) {
  const size_t bytes = CheckedNumel(shape) * DTypeBytes(dtype);
  OwnedTensor out;
  out.shape = std::move(shape);
  out.dtype = dtype;
  out.buffer = std::make_shared<DeviceBuffer>(bytes);
  return out;
}

OwnedTensor OwnedTensor::FromHostRaw(std::vector<int64_t> shape, DType dtype, const void* data,
                                     size_t bytes, StreamHandle stream) {
  const size_t expected = CheckedNumel(shape) * DTypeBytes(dtype);
  if (bytes != expected)
    throw std::runtime_error("OwnedTensor::FromHostRaw byte size mismatch");
  OwnedTensor out = Allocate(std::move(shape), dtype);
  if (bytes > 0) {
    if (stream) {
      CopyH2DAsync(out.buffer->data, data, bytes, stream);
      SynchronizeStream(stream);
    } else {
      CopyH2D(out.buffer->data, data, bytes);
    }
  }
  return out;
}

OwnedTensor OwnedTensor::FromHostF32(std::vector<int64_t> shape, const float* data,
                                     StreamHandle stream) {
  const size_t bytes = CheckedNumel(shape) * sizeof(float);
  return FromHostRaw(std::move(shape), DType::F32, data, bytes, stream);
}

OwnedTensor OwnedTensor::FromHostI32(std::vector<int64_t> shape, const int32_t* data,
                                     StreamHandle stream) {
  const size_t bytes = CheckedNumel(shape) * sizeof(int32_t);
  return FromHostRaw(std::move(shape), DType::I32, data, bytes, stream);
}

std::vector<float> OwnedTensor::ToHostF32(StreamHandle stream) const {
  const size_t n = CheckedNumel(shape);
  if (dtype != DType::F32 && dtype != DType::F16)
    throw std::runtime_error("ToHostF32 requires F32 or F16 tensor");
  if (n == 0)
    return {};
  if (dtype == DType::F32) {
    std::vector<float> host(n);
    CopyD2HAsync(host.data(), buffer->data, n * sizeof(float), stream);
    SynchronizeStream(stream);
    return host;
  }
  std::vector<uint16_t> raw(n);
  CopyD2HAsync(raw.data(), buffer->data, n * sizeof(uint16_t), stream);
  SynchronizeStream(stream);
  std::vector<float> host(n);
  for (size_t i = 0; i < n; ++i)
    host[i] = HalfBitsToFloat(raw[i]);
  return host;
}

std::vector<int32_t> OwnedTensor::ToHostI32(StreamHandle stream) const {
  const size_t n = CheckedNumel(shape);
  if (dtype != DType::I32)
    throw std::runtime_error("ToHostI32 requires I32 tensor");
  if (n == 0)
    return {};
  std::vector<int32_t> host(n);
  CopyD2HAsync(host.data(), buffer->data, n * sizeof(int32_t), stream);
  SynchronizeStream(stream);
  return host;
}

ActivationArena::ActivationArena(size_t min_slab_bytes)
    : min_slab_bytes_(std::max<size_t>(min_slab_bytes, kAlignment)) {}

ActivationArena::~ActivationArena() = default;

ActivationArena::Mark ActivationArena::Save() const {
  if (slabs_.empty())
    return Mark{0, 0};
  return Mark{active_slab_, slabs_[active_slab_].offset};
}

void ActivationArena::ResetTo(Mark mark) {
  if (slabs_.empty()) {
    active_slab_ = 0;
    return;
  }
  if (mark.slab_index >= slabs_.size() || mark.offset > slabs_[mark.slab_index].buffer->bytes)
    throw std::runtime_error("Invalid ActivationArena mark");
  active_slab_ = mark.slab_index;
  slabs_[active_slab_].offset = mark.offset;
  for (size_t i = active_slab_ + 1; i < slabs_.size(); ++i)
    slabs_[i].offset = 0;
}

NnTensor ActivationArena::Allocate(std::vector<int64_t> shape, DType dtype) {
  const size_t n = CheckedNumel(shape);
  const size_t raw_bytes = n * DTypeBytes(dtype);
  if (raw_bytes == 0)
    return NnTensor{nullptr, std::move(shape), dtype};

  const size_t aligned_bytes = AlignUp256(raw_bytes);
  if (slabs_.empty()) {
    const size_t cap = std::max(min_slab_bytes_, aligned_bytes);
    slabs_.push_back(Slab{std::make_unique<DeviceBuffer>(cap), 0});
    active_slab_ = 0;
  }

  // Try current slab first, then subsequent already-allocated slabs before allocating a new slab.
  size_t idx = active_slab_;
  while (idx < slabs_.size()) {
    const size_t aligned_off = AlignUp256(slabs_[idx].offset);
    if (aligned_off + aligned_bytes <= slabs_[idx].buffer->bytes) {
      slabs_[idx].offset = aligned_off + aligned_bytes;
      active_slab_ = idx;
      peak_bytes_ = std::max(peak_bytes_, CurrentUsedBytes());
      auto* ptr = static_cast<uint8_t*>(slabs_[idx].buffer->data) + aligned_off;
      return NnTensor{ptr, std::move(shape), dtype};
    }
    ++idx;
  }

  const size_t cap = std::max(min_slab_bytes_, aligned_bytes);
  slabs_.push_back(Slab{std::make_unique<DeviceBuffer>(cap), aligned_bytes});
  active_slab_ = slabs_.size() - 1;
  peak_bytes_ = std::max(peak_bytes_, CurrentUsedBytes());
  return NnTensor{slabs_.back().buffer->data, std::move(shape), dtype};
}

void ActivationArena::Release() {
  slabs_.clear();
  active_slab_ = 0;
}

size_t ActivationArena::AllocatedBytes() const {
  size_t total = 0;
  for (const auto& slab : slabs_)
    total += slab.buffer->bytes;
  return total;
}

size_t ActivationArena::CurrentUsedBytes() const {
  size_t total = 0;
  for (size_t i = 0; i <= active_slab_ && i < slabs_.size(); ++i)
    total += slabs_[i].offset;
  return total;
}

}  // namespace geosun::nn
