#include "core/runtime.h"
#include "core/build_info.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <system_error>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <psapi.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace geosun {
namespace {
#ifdef _WIN32
bool IsTransientLockError(DWORD code) {
  return code == ERROR_ACCESS_DENIED || code == ERROR_SHARING_VIOLATION ||
         code == ERROR_LOCK_VIOLATION;
}
void MoveFileRetry(const fs::path& temporary, const fs::path& path, const char* label) {
  DWORD last_error = ERROR_SUCCESS;
  for (int attempt = 0; attempt < 50; ++attempt) {
    if (MoveFileExW(temporary.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING))
      return;
    last_error = GetLastError();
    if (!IsTransientLockError(last_error))
      break;
    Sleep(100);
  }
  throw std::system_error(static_cast<int>(last_error), std::system_category(),
                          std::string(label) + ": " + path.u8string());
}
#endif
}  // namespace

DynamicLibrary::DynamicLibrary(const fs::path& path) {
#ifdef _WIN32
  handle_ = static_cast<void*>(LoadLibraryExW(
      path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS));
#else
  handle_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
}

DynamicLibrary::~DynamicLibrary() {
  if (!handle_)
    return;
#ifdef _WIN32
  FreeLibrary(static_cast<HMODULE>(handle_));
#else
  dlclose(handle_);
#endif
  handle_ = nullptr;
}

DynamicLibrary& DynamicLibrary::operator=(DynamicLibrary&& other) noexcept {
  if (this != &other) {
    if (handle_) {
#ifdef _WIN32
      FreeLibrary(static_cast<HMODULE>(handle_));
#else
      dlclose(handle_);
#endif
    }
    handle_ = other.handle_;
    other.handle_ = nullptr;
  }
  return *this;
}

void* DynamicLibrary::Symbol(const char* name) const {
  if (!handle_)
    return nullptr;
#ifdef _WIN32
  return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle_), name));
#else
  return dlsym(handle_, name);
#endif
}

struct WorkLock::Implementation {
#ifdef _WIN32
  HANDLE handle = INVALID_HANDLE_VALUE;
  explicit Implementation(const fs::path& work)
      : handle(CreateFileW((work / ".lock").c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                           OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr)) {
    if (handle == INVALID_HANDLE_VALUE)
      throw std::runtime_error("Work directory is in use or cannot be locked");
  }
  ~Implementation() {
    if (handle != INVALID_HANDLE_VALUE)
      CloseHandle(handle);
  }
#else
  int fd = -1;
  explicit Implementation(const fs::path& work)
      : fd(open((work / ".lock").c_str(), O_CREAT | O_RDWR, 0644)) {
    if (fd < 0 || flock(fd, LOCK_EX | LOCK_NB) != 0) {
      if (fd >= 0)
        close(fd);
      throw std::runtime_error("Work directory is in use or cannot be locked");
    }
  }
  ~Implementation() {
    if (fd >= 0) {
      flock(fd, LOCK_UN);
      close(fd);
    }
  }
#endif
};

WorkLock::WorkLock(const fs::path& work) : impl_(std::make_unique<Implementation>(work)) {}
WorkLock::~WorkLock() = default;

bool PathContains(const fs::path& parent, const fs::path& child) {
  const auto p = fs::weakly_canonical(parent), c = fs::weakly_canonical(child);
  auto a = p.begin(), b = c.begin();
  for (; a != p.end() && !a->empty(); ++a, ++b) {
    if (b == c.end())
      return false;
#ifdef _WIN32
    if (_wcsicmp(a->c_str(), b->c_str()))
      return false;
#else
    if (*a != *b)
      return false;
#endif
  }
  return true;
}

fs::path PlatformLibraryPath(const fs::path& dir, const char* windows_name, const char* posix_name) {
#ifdef _WIN32
  (void)posix_name;
  return dir / windows_name;
#else
  (void)windows_name;
  return dir / posix_name;
#endif
}

fs::path ExecutablePath() {
#ifdef _WIN32
  std::wstring path(32768, L'\0');
  const auto size = GetModuleFileNameW(nullptr, path.data(), DWORD(path.size()));
  if (!size || size >= path.size())
    throw std::runtime_error("Cannot locate executable");
  path.resize(size);
  return fs::path(path);
#else
  return fs::read_symlink("/proc/self/exe");
#endif
}

fs::path DefaultModels() {
#ifndef GEOSUN_DELIVERY_MODE
#ifdef _WIN32
  std::wstring configured(32768, L'\0');
  const auto length =
      GetEnvironmentVariableW(L"GEOSUNPRE_MODELS", configured.data(), DWORD(configured.size()));
  if (length >= configured.size())
    throw std::runtime_error("GEOSUNPRE_MODELS path is too long");
  if (length) {
    configured.resize(length);
    return fs::absolute(fs::path(configured));
  }
#else
  const auto* configured = std::getenv("GEOSUNPRE_MODELS");
  if (configured && *configured)
    return fs::absolute(fs::u8path(configured));
#endif
#endif
  return ExecutablePath().parent_path() / "models";
}

Json BuildInfo() {
  return {{"version", std::string(BuildVersion)},
          {"revision", std::string(BuildRevision)},
          {"built_utc", std::string(BuildTime)},
          {"executable", ExecutablePath().u8string()}};
}

double Seconds(Clock::time_point started) {
  return std::chrono::duration<double>(Clock::now() - started).count();
}

Arguments::Arguments(const std::vector<std::string>& args) {
  if (args.size() < 2) {
    command = "help";
    return;
  }
  command = args[1];
  if (std::find(args.begin() + 2, args.end(), "--help") != args.end()) {
    command = "help";
    return;
  }
  for (size_t i = 2; i < args.size(); ++i) {
    const auto& name = args[i];
    if (name == "--no-ply" || name == "--no-las-supervision" ||
        name == "--debug" || name == "--no-crop-valid-domain" || name == "--no-static-masks") {
      if (!values.emplace(name, "true").second)
        throw std::invalid_argument("Repeated option: " + name);
    } else {
      if (name.rfind("--", 0) != 0 || i + 1 == args.size())
        throw std::invalid_argument("Expected --option value: " + name);
      // --images may name several photo directories.
      if (name == "--images") {
        lists[name].push_back(args[++i]);
        values[name] = "list";
      } else if (!values.emplace(name, args[++i]).second)
        throw std::invalid_argument("Repeated option: " + name);
    }
  }
}

std::vector<fs::path> Arguments::Paths(const std::string& name) const {
  std::vector<fs::path> paths;
  const auto it = lists.find(name);
  if (it != lists.end())
    for (const auto& value : it->second) {
      if (value.empty())
        throw std::invalid_argument("Empty " + name);
      paths.push_back(fs::absolute(fs::u8path(value)));
    }
  return paths;
}

std::string Arguments::Get(const std::string& name, const std::string& fallback) const {
  const auto it = values.find(name);
  return it == values.end() ? fallback : it->second;
}

fs::path Arguments::Path(const std::string& name) const {
  const auto value = Get(name);
  if (value.empty())
    throw std::invalid_argument("Missing " + name);
  return fs::absolute(fs::u8path(value));
}

int Arguments::Integer(const std::string& name, int fallback) const {
  const auto value = Get(name);
  if (value.empty())
    return fallback;
  size_t used = 0;
  long long number = 0;
  try {
    number = std::stoll(value, &used);
  } catch (const std::exception&) {
    throw std::invalid_argument("Expected positive integer in [1, " +
                                std::to_string(std::numeric_limits<int>::max()) + "]: " + name);
  }
  if (used != value.size() || number < 1 || number > std::numeric_limits<int>::max())
    throw std::invalid_argument("Expected positive integer in [1, " +
                                std::to_string(std::numeric_limits<int>::max()) + "]: " + name);
  return static_cast<int>(number);
}

double Arguments::Number(const std::string& name, double fallback) const {
  const auto value = Get(name);
  if (value.empty())
    return fallback;
  size_t used = 0;
  double number = 0.0;
  try {
    number = std::stod(value, &used);
  } catch (const std::exception&) {
    throw std::invalid_argument("Expected positive finite number: " + name);
  }
  if (used != value.size() || !std::isfinite(number) || number <= 0)
    throw std::invalid_argument("Expected positive finite number: " + name);
  return number;
}

void Arguments::Validate(const std::vector<std::string>& options) const {
  for (const auto& [name, value] : values)
    if (std::find(options.begin(), options.end(), name) == options.end())
      throw std::invalid_argument("Unknown option: " + name);
}

Json ReadJson(const fs::path& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream)
    throw std::runtime_error("Cannot read " + path.u8string());
  std::string content((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
  if (content.size() >= 3 && static_cast<unsigned char>(content[0]) == 0xEF &&
      static_cast<unsigned char>(content[1]) == 0xBB &&
      static_cast<unsigned char>(content[2]) == 0xBF) {
    content.erase(0, 3);
  }
  return Json::parse(content);
}

void WriteJson(const fs::path& path, const Json& value) {
  auto temporary = path;
  temporary += ".writing";
  std::ofstream stream(temporary);
  if (!stream)
    throw std::runtime_error("Cannot write " + path.u8string());
  stream << value.dump(2) << '\n';
  stream.close();
  if (!stream)
    throw std::runtime_error("Incomplete write: " + path.u8string());
#ifdef _WIN32
  MoveFileRetry(temporary, path, "Cannot publish JSON");
#else
  fs::rename(temporary, path);
#endif
}

Json FileMetadata(const fs::path& path) {
#ifdef _WIN32
  WIN32_FILE_ATTRIBUTE_DATA data;
  if (!GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &data))
    throw std::runtime_error("Cannot stat " + path.u8string());
  ULARGE_INTEGER ticks;
  ticks.LowPart = data.ftLastWriteTime.dwLowDateTime;
  ticks.HighPart = data.ftLastWriteTime.dwHighDateTime;
  return {{"size_bytes", (uint64_t(data.nFileSizeHigh) << 32) | data.nFileSizeLow},
          {"mtime_ns", (ticks.QuadPart - 116444736000000000ULL) * 100}};
#else
  struct stat data{};
  if (stat(path.c_str(), &data))
    throw std::runtime_error("Cannot stat " + path.u8string());
  return {{"size_bytes", data.st_size},
          {"mtime_ns", int64_t(data.st_mtim.tv_sec) * 1000000000 + data.st_mtim.tv_nsec}};
#endif
}

Json Resources() {
#ifdef _WIN32
  FILETIME created, exited, kernel, user;
  PROCESS_MEMORY_COUNTERS memory{};
  if (!GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user) ||
      !GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory)))
    throw std::runtime_error("Cannot read native process resources");
  auto seconds = [](const FILETIME& value) {
    ULARGE_INTEGER ticks;
    ticks.LowPart = value.dwLowDateTime;
    ticks.HighPart = value.dwHighDateTime;
    return ticks.QuadPart / 1e7;
  };
  return {{"cpu_seconds", seconds(kernel) + seconds(user)},
          {"rss_peak_bytes", memory.PeakWorkingSetSize}};
#else
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0)
    throw std::runtime_error("Cannot read native process resources");
  return {{"cpu_seconds", usage.ru_utime.tv_sec + usage.ru_stime.tv_sec +
                              (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1e6},
          {"rss_peak_bytes", usage.ru_maxrss * 1024}};
#endif
}

#ifdef _WIN32
std::vector<std::string> Utf8Arguments(int argc, wchar_t** argv) {
  std::vector<std::string> utf8;
  for (int i = 0; i < argc; ++i) {
    const int size = WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, nullptr, 0, nullptr, nullptr);
    std::string value(size, '\0');
    WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, value.data(), size, nullptr, nullptr);
    value.pop_back();
    utf8.push_back(std::move(value));
  }
  return utf8;
}
#else
std::vector<std::string> Utf8Arguments(int argc, char** argv) { return {argv, argv + argc}; }
#endif

void PublishFile(const fs::path& temporary, const fs::path& path) {
#ifdef _WIN32
  MoveFileRetry(temporary, path, "Cannot publish");
#else
  fs::rename(temporary, path);
#endif
}

void PublishDirectory(const fs::path& pending, const fs::path& target) {
#ifdef _WIN32
  std::error_code ec;
  for (int attempt = 0; attempt < 50; ++attempt) {
    fs::rename(pending, target, ec);
    if (!ec)
      return;
    if (!IsTransientLockError(static_cast<DWORD>(ec.value())))
      break;
    Sleep(100);
  }
  throw fs::filesystem_error("Cannot publish directory", pending, target, ec);
#else
  fs::rename(pending, target);
#endif
}

void RemoveAll(const fs::path& path) {
#ifdef _WIN32
  std::error_code ec;
  for (int attempt = 0; attempt < 50; ++attempt) {
    fs::remove_all(path, ec);
    if (!ec)
      return;
    const auto code = static_cast<DWORD>(ec.value());
    if (!IsTransientLockError(code) && code != ERROR_DIR_NOT_EMPTY)
      break;
    Sleep(100);
  }
  throw fs::filesystem_error("Cannot remove directory", path, ec);
#else
  fs::remove_all(path);
#endif
}

void ArchiveInterrupted(const fs::path& pending) {
  if (!fs::exists(pending))
    return;
  auto archived = pending;
  archived += ".interrupted-" +
              std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
  PublishDirectory(pending, archived);
  Log("Interrupted run kept as " + archived.u8string() + "; delete it when no longer needed");
}

void DeliveryLog(const std::string& message) {
  // Concurrent stages log whole lines.
  static std::mutex mutex;
  const std::lock_guard<std::mutex> lock(mutex);
  std::cerr << message << std::endl;
}

#ifndef GEOSUN_DELIVERY_MODE
void Log(const std::string& message) {
  DeliveryLog(message);
}
#endif
}  // namespace geosun
