#pragma once
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cwchar>
#include <filesystem>
#include <future>
#include <initializer_list>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace geosun {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

fs::path ExecutablePath();
fs::path DefaultModels();
Json BuildInfo();
double Seconds(Clock::time_point start);
Json ReadJson(const fs::path& path);
void WriteJson(const fs::path& path, const Json& value);
Json FileMetadata(const fs::path& path);
Json Resources();
void PublishFile(const fs::path& temporary, const fs::path& path);
void PublishDirectory(const fs::path& pending, const fs::path& target);
void RemoveAll(const fs::path& path);
// Keeps a .pending directory left by an interrupted run under a timestamped name.
void ArchiveInterrupted(const fs::path& pending);
bool PathContains(const fs::path& parent, const fs::path& child);
fs::path PlatformLibraryPath(const fs::path& dir, const char* windows_name, const char* posix_name);
void DeliveryLog(const std::string& message);
#ifdef GEOSUN_DELIVERY_MODE
#define Log(...) ((void)0)
#else
void Log(const std::string& message);
#endif

// IEC 61966-2-1 sRGB to linear transfer for normalized [0, 1] channel values.
inline float SrgbToLin(float c) {
  const float x = std::clamp(c, 0.0f, 1.0f);
  return x <= 0.04045f ? x / 12.92f : std::pow((x + 0.055f) / 1.055f, 2.4f);
}

// Cross-platform RAII loader for dynamically loaded runtime libraries (e.g. TensorRT).
class DynamicLibrary {
  void* handle_ = nullptr;

 public:
  DynamicLibrary() = default;
  explicit DynamicLibrary(const fs::path& path);
  ~DynamicLibrary();
  DynamicLibrary(const DynamicLibrary&) = delete;
  DynamicLibrary& operator=(const DynamicLibrary&) = delete;
  DynamicLibrary(DynamicLibrary&& other) noexcept : handle_(other.handle_) {
    other.handle_ = nullptr;
  }
  DynamicLibrary& operator=(DynamicLibrary&& other) noexcept;

  explicit operator bool() const { return handle_ != nullptr; }
  void* Symbol(const char* name) const;
};

// Cross-platform advisory/exclusive directory lock via <work>/.lock.
class WorkLock {
  struct Implementation;
  std::unique_ptr<Implementation> impl_;

 public:
  explicit WorkLock(const fs::path& work);
  ~WorkLock();
  WorkLock(const WorkLock&) = delete;
  WorkLock& operator=(const WorkLock&) = delete;
};

// Cross-platform case-insensitive path/filename equality (exact ASCII tolower on non-Windows).
inline bool PathEqualIgnoreCase(const fs::path& a, const fs::path& b) {
#ifdef _WIN32
  return _wcsicmp(a.c_str(), b.c_str()) == 0;
#else
  const std::string sa = a.u8string(), sb = b.u8string();
  if (sa.size() != sb.size())
    return false;
  for (size_t i = 0; i < sa.size(); ++i)
    if (std::tolower(static_cast<unsigned char>(sa[i])) !=
        std::tolower(static_cast<unsigned char>(sb[i])))
      return false;
  return true;
#endif
}

// Calls function(i) for every i < count on workers threads, handing out chunk indices at a time.
// A worker exception is rethrown once every worker has finished.
template <class Function>
void ParallelFor(size_t count, int workers, size_t chunk, Function function) {
  if (count == 0)
    return;
  if (chunk == 0)
    throw std::invalid_argument("ParallelFor chunk must be positive");
  const size_t clamped = std::min<size_t>(count, size_t(std::max(1, workers)));
  if (clamped <= 1) {
    for (size_t i = 0; i < count; ++i)
      function(i);
    return;
  }
  std::atomic<size_t> next{0};
  std::vector<std::future<void>> jobs;
  jobs.reserve(clamped);
  for (size_t i = 0; i < clamped; ++i)
    jobs.push_back(std::async(std::launch::async, [&] {
      for (;;) {
        const size_t start = next.fetch_add(chunk);
        if (start >= count)
          break;
        for (size_t j = start; j < std::min(count, start + chunk); ++j)
          function(j);
      }
    }));
  for (auto& job : jobs)
    job.get();
}

struct Arguments {
  std::string command;
  std::map<std::string, std::string> values;
  std::map<std::string, std::vector<std::string>> lists;  // repeatable options
  explicit Arguments(const std::vector<std::string>& args);
  std::string Get(const std::string& name, const std::string& fallback = "") const;
  fs::path Path(const std::string& name) const;
  std::vector<fs::path> Paths(const std::string& name) const;
  int Integer(const std::string& name, int fallback) const;
  double Number(const std::string& name, double fallback) const;
  void Validate(const std::vector<std::string>& options) const;
};

#ifdef _WIN32
std::vector<std::string> Utf8Arguments(int argc, wchar_t** argv);
#else
std::vector<std::string> Utf8Arguments(int argc, char** argv);
#endif
}  // namespace geosun
