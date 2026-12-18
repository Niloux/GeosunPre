#pragma once

#include "geosun_sdk.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace geosun::sdk {

inline std::string PathToUtf8(const std::filesystem::path& path) {
  const auto u8 = path.u8string();
  return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

inline std::filesystem::path Utf8ToPath(const char* s) {
  if (!s || *s == '\0')
    return {};
#if defined(__cpp_char8_t)
  return std::filesystem::path(reinterpret_cast<const char8_t*>(s));
#else
  return std::filesystem::u8path(s);
#endif
}

struct CameraCalibration {
  int32_t photo_width = 0;
  int32_t photo_height = 0;
  double pixel_size = 0.0;
  double focal_length = 0.0;
  double principal_x = 0.0;
  double principal_y = 0.0;
  double k1 = 0.0;
  double k2 = 0.0;
  double k3 = 0.0;
  double p3 = 0.0;

  GeosunCameraCalibration ToC() const noexcept {
    GeosunCameraCalibration c{};
    c.photo_width = photo_width;
    c.photo_height = photo_height;
    c.pixel_size = pixel_size;
    c.focal_length = focal_length;
    c.principal_x = principal_x;
    c.principal_y = principal_y;
    c.k1 = k1;
    c.k2 = k2;
    c.k3 = k3;
    c.p3 = p3;
    return c;
  }
};

struct PreprocessInput {
  CameraCalibration left_camera;
  CameraCalibration right_camera;
  std::vector<std::filesystem::path> image_dirs;
  std::filesystem::path camera_pos_path;
  std::filesystem::path pos_path;
  std::filesystem::path pos_enh_path;
  std::filesystem::path las_path;
};

struct TrainOptions {
  uint32_t iterations = 0;
  uint32_t cap_max = 0;
  GeosunExportFormat export_format = GEOSUN_EXPORT_PLY;

  GeosunTrainOptions ToC() const noexcept {
    GeosunTrainOptions c{};
    c.struct_size = sizeof(GeosunTrainOptions);
    c.iterations = iterations;
    c.cap_max = cap_max;
    c.export_format = static_cast<int32_t>(export_format);
    return c;
  }
};

struct MeshOptions {
  float texel_size = 0.0f;
  uint32_t texture_size = 0;
  uint32_t lod_levels = 0;
  float texture_sharpen = 0.5f;

  GeosunMeshOptions ToC() const noexcept {
    GeosunMeshOptions c{};
    c.struct_size = sizeof(GeosunMeshOptions);
    c.texel_size = texel_size;
    c.texture_size = texture_size;
    c.lod_levels = lod_levels;
    c.texture_sharpen = texture_sharpen;
    return c;
  }
};

struct OsgbResult {
  std::filesystem::path osgb_dir;
  uint64_t mesh_vertices = 0;
  uint64_t mesh_faces = 0;
  uint32_t tiles = 0;
  uint32_t level_files = 0;
  uint32_t views = 0;
};

struct TaskStatus {
  GeosunTaskState state = GEOSUN_STATE_IDLE;
  GeosunTaskStage stage = GEOSUN_STAGE_NONE;
  uint32_t stage_index = 0;
  uint32_t stage_count = 0;
  uint32_t current_iteration = 0;
  uint32_t total_iterations = 0;
  std::string stage_name;
  std::string message;
};

struct TaskResult {
  GeosunTaskState state = GEOSUN_STATE_IDLE;
  GeosunErrorCode error_code = GEOSUN_OK;
  GeosunTaskStage failed_stage = GEOSUN_STAGE_NONE;
  std::string failed_stage_name;
  std::string error_message;
  std::filesystem::path log_dir;
  std::filesystem::path sdk_log_path;
  std::filesystem::path preprocess_log_path;
  std::filesystem::path train_log_path;
  std::filesystem::path dataset_dir;
  uint32_t completed_iterations = 0;
  bool has_background = false;
  std::filesystem::path foreground_ply_path;
  uint64_t foreground_ply_gaussians = 0;
  std::filesystem::path background_ply_path;
  uint64_t background_ply_gaussians = 0;
  std::filesystem::path foreground_sog_path;
  uint64_t foreground_sog_gaussians = 0;
  std::filesystem::path background_sog_path;
  uint64_t background_sog_gaussians = 0;
};

class Client {
 public:
  Client() = default;
  ~Client() { Reset(); }

  Client(const Client&) = delete;
  Client& operator=(const Client&) = delete;

  Client(Client&& other) noexcept : handle_(other.handle_) { other.handle_ = nullptr; }
  Client& operator=(Client&& other) noexcept {
    if (this != &other) {
      Reset();
      handle_ = other.handle_;
      other.handle_ = nullptr;
    }
    return *this;
  }

  static GeosunErrorCode Create(Client& out, const std::filesystem::path& runtime_root = {},
                                std::optional<int32_t> gpu_device = std::nullopt) {
    out.Reset();
    const std::string root_utf8 = runtime_root.empty() ? std::string() : PathToUtf8(runtime_root);
    GeosunSdkConfig cfg{};
    cfg.struct_size = sizeof(GeosunSdkConfig);
    cfg.runtime_root_utf8 = root_utf8.empty() ? nullptr : root_utf8.c_str();
    if (gpu_device) {
      cfg.flags = GEOSUN_SDK_FLAG_EXPLICIT_GPU;
      cfg.gpu_device_index = *gpu_device;
    }
    const bool use_cfg = !root_utf8.empty() || gpu_device.has_value();
    GeosunSdkInstance* raw = nullptr;
    const auto rc = static_cast<GeosunErrorCode>(
        geosun_sdk_create(use_cfg ? &cfg : nullptr, &raw));
    if (rc == GEOSUN_OK)
      out.handle_ = raw;
    return rc;
  }

  void Reset() noexcept {
    if (handle_) {
      geosun_sdk_destroy(handle_);
      handle_ = nullptr;
    }
  }

  bool Valid() const noexcept { return handle_ != nullptr; }

  GeosunErrorCode StartPipeline(const PreprocessInput& input,
                                const std::filesystem::path& output_dir,
                                const std::optional<TrainOptions>& train_options = std::nullopt) {
    return StartPreprocessImpl(true, false, input, output_dir, train_options, std::nullopt);
  }

  GeosunErrorCode StartPreprocess(const PreprocessInput& input,
                                  const std::filesystem::path& output_dir) {
    return StartPreprocessImpl(false, false, input, output_dir, std::nullopt, std::nullopt);
  }

  GeosunErrorCode StartTraining(const std::filesystem::path& dataset_dir,
                                const std::filesystem::path& output_dir,
                                const std::optional<TrainOptions>& train_options = std::nullopt) {
    if (!handle_)
      return GEOSUN_ERR_INVALID_ARGUMENT;
    const std::string ds = PathToUtf8(dataset_dir);
    const std::string out = PathToUtf8(output_dir);
    GeosunTrainOptions c_opt{};
    if (train_options)
      c_opt = train_options->ToC();
    return static_cast<GeosunErrorCode>(geosun_sdk_start_training(
        handle_, ds.c_str(), out.c_str(), train_options ? &c_opt : nullptr));
  }

  GeosunErrorCode StartPipelineWithMesh(
      const PreprocessInput& input, const std::filesystem::path& output_dir,
      const std::optional<TrainOptions>& train_options = std::nullopt,
      const std::optional<MeshOptions>& mesh_options = std::nullopt) {
    return StartPreprocessImpl(true, true, input, output_dir, train_options, mesh_options);
  }

  GeosunErrorCode StartMesh(const std::filesystem::path& model_path,
                            const std::filesystem::path& dataset_dir,
                            const std::filesystem::path& output_dir,
                            const std::optional<MeshOptions>& mesh_options = std::nullopt) {
    if (!handle_)
      return GEOSUN_ERR_INVALID_ARGUMENT;
    const std::string model = PathToUtf8(model_path);
    const std::string ds = PathToUtf8(dataset_dir);
    const std::string out = PathToUtf8(output_dir);
    GeosunMeshOptions c_opt{};
    if (mesh_options)
      c_opt = mesh_options->ToC();
    return static_cast<GeosunErrorCode>(geosun_sdk_start_mesh(
        handle_, model.c_str(), ds.c_str(), out.c_str(), mesh_options ? &c_opt : nullptr));
  }

  GeosunErrorCode GetStatus(TaskStatus& out) const {
    if (!handle_)
      return GEOSUN_ERR_INVALID_ARGUMENT;
    GeosunTaskStatus c{};
    c.struct_size = sizeof(GeosunTaskStatus);
    const auto rc = static_cast<GeosunErrorCode>(geosun_sdk_get_status(handle_, &c));
    if (rc != GEOSUN_OK)
      return rc;
    out.state = static_cast<GeosunTaskState>(c.state);
    out.stage = static_cast<GeosunTaskStage>(c.stage);
    out.stage_index = c.stage_index;
    out.stage_count = c.stage_count;
    out.current_iteration = c.current_iteration;
    out.total_iterations = c.total_iterations;
    out.stage_name = c.stage_name;
    out.message = c.message;
    return GEOSUN_OK;
  }

  GeosunErrorCode Cancel() {
    if (!handle_)
      return GEOSUN_ERR_INVALID_ARGUMENT;
    return static_cast<GeosunErrorCode>(geosun_sdk_cancel(handle_));
  }

  GeosunErrorCode GetResult(TaskResult& out) const {
    if (!handle_)
      return GEOSUN_ERR_INVALID_ARGUMENT;
    GeosunTaskResult c{};
    c.struct_size = sizeof(GeosunTaskResult);
    const auto rc = static_cast<GeosunErrorCode>(geosun_sdk_get_result(handle_, &c));
    if (rc != GEOSUN_OK)
      return rc;
    out.state = static_cast<GeosunTaskState>(c.state);
    out.error_code = static_cast<GeosunErrorCode>(c.error_code);
    out.failed_stage = static_cast<GeosunTaskStage>(c.failed_stage);
    out.failed_stage_name = c.failed_stage_name;
    out.error_message = c.error_message;
    out.log_dir = Utf8ToPath(c.log_dir);
    out.sdk_log_path = Utf8ToPath(c.sdk_log_path);
    out.preprocess_log_path = Utf8ToPath(c.preprocess_log_path);
    out.train_log_path = Utf8ToPath(c.train_log_path);
    out.dataset_dir = Utf8ToPath(c.dataset_dir);
    out.completed_iterations = c.completed_iterations;
    out.has_background = c.has_background != 0;
    out.foreground_ply_path = Utf8ToPath(c.foreground_ply_path);
    out.foreground_ply_gaussians = c.foreground_ply_gaussians;
    out.background_ply_path = Utf8ToPath(c.background_ply_path);
    out.background_ply_gaussians = c.background_ply_gaussians;
    out.foreground_sog_path = Utf8ToPath(c.foreground_sog_path);
    out.foreground_sog_gaussians = c.foreground_sog_gaussians;
    out.background_sog_path = Utf8ToPath(c.background_sog_path);
    out.background_sog_gaussians = c.background_sog_gaussians;
    return GEOSUN_OK;
  }

  GeosunErrorCode GetOsgbResult(OsgbResult& out) const {
    if (!handle_)
      return GEOSUN_ERR_INVALID_ARGUMENT;
    GeosunOsgbResult c{};
    c.struct_size = sizeof(GeosunOsgbResult);
    const auto rc = static_cast<GeosunErrorCode>(geosun_sdk_get_osgb_result(handle_, &c));
    if (rc != GEOSUN_OK)
      return rc;
    out.osgb_dir = Utf8ToPath(c.osgb_dir);
    out.mesh_vertices = c.mesh_vertices;
    out.mesh_faces = c.mesh_faces;
    out.tiles = c.tiles;
    out.level_files = c.level_files;
    out.views = c.views;
    return GEOSUN_OK;
  }

 private:
  GeosunErrorCode StartPreprocessImpl(bool full_pipeline, bool with_mesh,
                                      const PreprocessInput& input,
                                      const std::filesystem::path& output_dir,
                                      const std::optional<TrainOptions>& train_options,
                                      const std::optional<MeshOptions>& mesh_options) {
    if (!handle_)
      return GEOSUN_ERR_INVALID_ARGUMENT;
    std::vector<std::string> dir_strings;
    std::vector<const char*> dir_ptrs;
    dir_strings.reserve(input.image_dirs.size());
    dir_ptrs.reserve(input.image_dirs.size());
    for (const auto& dir : input.image_dirs) {
      dir_strings.push_back(PathToUtf8(dir));
      dir_ptrs.push_back(dir_strings.back().c_str());
    }
    const std::string cam_pos = PathToUtf8(input.camera_pos_path);
    const std::string pos = PathToUtf8(input.pos_path);
    const std::string pos_enh = PathToUtf8(input.pos_enh_path);
    const std::string las = PathToUtf8(input.las_path);
    const std::string out = PathToUtf8(output_dir);

    GeosunPreprocessInput c_in{};
    c_in.struct_size = sizeof(GeosunPreprocessInput);
    c_in.left_camera = input.left_camera.ToC();
    c_in.right_camera = input.right_camera.ToC();
    c_in.image_dirs_utf8 = dir_ptrs.empty() ? nullptr : dir_ptrs.data();
    c_in.image_dir_count = static_cast<uint32_t>(dir_ptrs.size());
    c_in.camera_pos_path_utf8 = cam_pos.c_str();
    c_in.pos_path_utf8 = pos.c_str();
    c_in.pos_enh_path_utf8 = pos_enh.c_str();
    c_in.las_path_utf8 = las.c_str();

    if (full_pipeline) {
      GeosunTrainOptions c_opt{};
      if (train_options)
        c_opt = train_options->ToC();
      if (with_mesh) {
        GeosunMeshOptions c_mesh = MeshOptions{}.ToC();
        if (mesh_options)
          c_mesh = mesh_options->ToC();
        return static_cast<GeosunErrorCode>(geosun_sdk_start_pipeline_with_mesh(
            handle_, &c_in, out.c_str(), train_options ? &c_opt : nullptr, &c_mesh));
      }
      return static_cast<GeosunErrorCode>(
          geosun_sdk_start_pipeline(handle_, &c_in, out.c_str(), train_options ? &c_opt : nullptr));
    }
    return static_cast<GeosunErrorCode>(geosun_sdk_start_preprocess(handle_, &c_in, out.c_str()));
  }

  GeosunSdkInstance* handle_ = nullptr;
};

}  // namespace geosun::sdk
