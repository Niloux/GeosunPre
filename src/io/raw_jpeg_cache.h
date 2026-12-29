#pragma once
#include "core/runtime.h"
#include <atomic>
#include <cstdint>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace geosun {

// Thread-safe bounded pageable-RAM cache for raw compressed JPEG bytes during a full Run().
// When no cache scope is active (e.g. standalone --stage invocations), ReadImageBytesCached* reads
// straight from disk with zero locking or memory overhead.
class RawJpegMemoryCache {
 public:
  explicit RawJpegMemoryCache(uint64_t budget_bytes) : budget_bytes_(budget_bytes) {}

  uint64_t BudgetBytes() const noexcept { return budget_bytes_; }
  uint64_t UsedBytes() const noexcept { return used_bytes_.load(std::memory_order_relaxed); }
  uint64_t Hits() const noexcept { return hits_.load(std::memory_order_relaxed); }
  uint64_t Misses() const noexcept { return misses_.load(std::memory_order_relaxed); }

  size_t EntryCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return entries_.size();
  }

  void Clear() {
    std::unordered_map<std::string, std::shared_ptr<const std::vector<uint8_t>>> dropped;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      dropped.swap(entries_);
      used_bytes_.store(0, std::memory_order_relaxed);
    }
  }

  std::shared_ptr<const std::vector<uint8_t>> ReadShared(const fs::path& path) {
    const std::string key = NormalizeKey(path);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const auto it = entries_.find(key);
      if (it != entries_.end()) {
        hits_.fetch_add(1, std::memory_order_relaxed);
        return it->second;
      }
    }
    misses_.fetch_add(1, std::memory_order_relaxed);
    auto data = std::make_shared<std::vector<uint8_t>>(ReadDiskBytes(path));
    const uint64_t sz = static_cast<uint64_t>(data->size());
    if (budget_bytes_ > 0 && sz <= budget_bytes_) {
      std::lock_guard<std::mutex> lock(mutex_);
      const auto it = entries_.find(key);
      if (it != entries_.end())
        return it->second;
      const uint64_t cur = used_bytes_.load(std::memory_order_relaxed);
      if (cur <= budget_bytes_ - sz) {
        entries_.emplace(key, data);
        used_bytes_.store(cur + sz, std::memory_order_relaxed);
      }
    }
    return data;
  }

  static std::vector<uint8_t> ReadDiskBytes(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
      throw std::runtime_error("Cannot open image file: " + path.u8string());
    const uintmax_t size = fs::file_size(path);
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    if (size > 0 &&
        !stream.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size)))
      throw std::runtime_error("Cannot read image file: " + path.u8string());
    return bytes;
  }

 private:
  static std::string NormalizeKey(const fs::path& path) {
    std::string key = path.lexically_normal().generic_u8string();
#ifdef _WIN32
    for (char& ch : key) {
      if (ch >= 'A' && ch <= 'Z')
        ch = char(ch - 'A' + 'a');
    }
#endif
    return key;
  }

  uint64_t budget_bytes_ = 0;
  mutable std::mutex mutex_;
  std::unordered_map<std::string, std::shared_ptr<const std::vector<uint8_t>>> entries_;
  std::atomic<uint64_t> used_bytes_{0};
  std::atomic<uint64_t> hits_{0};
  std::atomic<uint64_t> misses_{0};
};

namespace raw_jpeg_cache_detail {
inline std::atomic<RawJpegMemoryCache*>& ActiveCacheSlot() noexcept {
  static std::atomic<RawJpegMemoryCache*> slot{nullptr};
  return slot;
}
}  // namespace raw_jpeg_cache_detail

class ScopedRawJpegCache {
 public:
  explicit ScopedRawJpegCache(uint64_t budget_bytes)
      : cache_(budget_bytes),
        prev_(raw_jpeg_cache_detail::ActiveCacheSlot().exchange(&cache_, std::memory_order_acq_rel)) {}
  ~ScopedRawJpegCache() {
    raw_jpeg_cache_detail::ActiveCacheSlot().store(prev_, std::memory_order_release);
    cache_.Clear();
  }
  ScopedRawJpegCache(const ScopedRawJpegCache&) = delete;
  ScopedRawJpegCache& operator=(const ScopedRawJpegCache&) = delete;

  RawJpegMemoryCache& Cache() noexcept { return cache_; }
  const RawJpegMemoryCache& Cache() const noexcept { return cache_; }

 private:
  RawJpegMemoryCache cache_;
  RawJpegMemoryCache* prev_ = nullptr;
};

inline void ClearActiveRawJpegCache() {
  if (auto* active = raw_jpeg_cache_detail::ActiveCacheSlot().load(std::memory_order_acquire))
    active->Clear();
}

inline RawJpegMemoryCache* ActiveRawJpegCache() noexcept {
  return raw_jpeg_cache_detail::ActiveCacheSlot().load(std::memory_order_acquire);
}

inline std::shared_ptr<const std::vector<uint8_t>> ReadImageBytesCachedShared(const fs::path& path) {
  if (auto* active = raw_jpeg_cache_detail::ActiveCacheSlot().load(std::memory_order_acquire))
    return active->ReadShared(path);
  return std::make_shared<std::vector<uint8_t>>(RawJpegMemoryCache::ReadDiskBytes(path));
}

inline std::vector<uint8_t> ReadImageBytesCached(const fs::path& path) {
  if (auto* active = raw_jpeg_cache_detail::ActiveCacheSlot().load(std::memory_order_acquire)) {
    const auto shared = active->ReadShared(path);
    return *shared;
  }
  return RawJpegMemoryCache::ReadDiskBytes(path);
}

}  // namespace geosun
