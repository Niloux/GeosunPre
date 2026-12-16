#pragma once

#include <stdint.h>

#if defined(_WIN32)
#if defined(GEOSUN_SDK_STATIC)
#define GEOSUN_SDK_API
#elif defined(GEOSUN_SDK_EXPORTS)
#define GEOSUN_SDK_API __declspec(dllexport)
#else
#define GEOSUN_SDK_API __declspec(dllimport)
#endif
#else
#define GEOSUN_SDK_API
#endif

#define GEOSUN_SDK_ABI_VERSION 2u

#ifdef __cplusplus
extern "C" {
#endif

typedef enum GeosunErrorCode {
  GEOSUN_OK = 0,
  GEOSUN_ERR_INVALID_ARGUMENT = 1,
  GEOSUN_ERR_BUSY = 2,
  GEOSUN_ERR_NOT_FOUND = 3,
  GEOSUN_ERR_OUTPUT_EXISTS = 4,
  GEOSUN_ERR_INVALID_DATASET = 5,
  GEOSUN_ERR_INSUFFICIENT_DISK_SPACE = 6,
  GEOSUN_ERR_PREPROCESS_FAILED = 7,
  GEOSUN_ERR_TRAIN_FAILED = 8,
  GEOSUN_ERR_EXPORT_FAILED = 9,
  GEOSUN_ERR_CANCELLED = 10,
  GEOSUN_ERR_IO = 11,
  GEOSUN_ERR_INTERNAL = 12,
  GEOSUN_ERR_INSUFFICIENT_MEMORY = 13
} GeosunErrorCode;

typedef enum GeosunTaskState {
  GEOSUN_STATE_IDLE = 0,
  GEOSUN_STATE_RUNNING = 1,
  GEOSUN_STATE_SUCCEEDED = 2,
  GEOSUN_STATE_FAILED = 3,
  GEOSUN_STATE_CANCELLED = 4
} GeosunTaskState;

typedef enum GeosunTaskStage {
  GEOSUN_STAGE_NONE = 0,
  GEOSUN_STAGE_PREPROCESS = 1,
  GEOSUN_STAGE_TRAIN_LOADING = 2,
  GEOSUN_STAGE_TRAIN_TRAINING = 3,
  GEOSUN_STAGE_TRAIN_EXPORTING = 4,
  GEOSUN_STAGE_PUBLISH = 5,
  GEOSUN_STAGE_MESH = 6
} GeosunTaskStage;

typedef enum GeosunExportFormat {
  GEOSUN_EXPORT_PLY = 0,
  GEOSUN_EXPORT_SOG = 1,
  GEOSUN_EXPORT_PLY_AND_SOG = 2
} GeosunExportFormat;

#define GEOSUN_SDK_FLAG_EXPLICIT_GPU 1u

typedef struct GeosunSdkConfig {
  uint32_t struct_size;
  const char* runtime_root_utf8; /* Optional; NULL or empty resolves ../runtime beside geosun_sdk.dll */
  uint32_t flags;                /* Bitmask of GEOSUN_SDK_FLAG_* (optional; 0 for auto) */
  int32_t gpu_device_index;      /* CUDA device index when GEOSUN_SDK_FLAG_EXPLICIT_GPU is set */
} GeosunSdkConfig;

typedef struct GeosunCameraCalibration {
  int32_t photo_width;
  int32_t photo_height;
  double pixel_size;
  double focal_length;
  double principal_x;
  double principal_y;
  double k1;
  double k2;
  double k3;
  double p3;
} GeosunCameraCalibration;

typedef struct GeosunPreprocessInput {
  uint32_t struct_size;
  GeosunCameraCalibration left_camera;
  GeosunCameraCalibration right_camera;
  const char* const* image_dirs_utf8;
  uint32_t image_dir_count;
  const char* camera_pos_path_utf8;
  const char* pos_path_utf8;
  const char* pos_enh_path_utf8;
  const char* las_path_utf8;
} GeosunPreprocessInput;

typedef struct GeosunTrainOptions {
  uint32_t struct_size;
  uint32_t iterations;   /* 0 uses the dataset/default trainer config */
  uint32_t cap_max;      /* 0 uses the dataset/default max_cap */
  int32_t export_format; /* GeosunExportFormat */
} GeosunTrainOptions;

typedef struct GeosunMeshOptions {
  uint32_t struct_size;
  float texel_size;      /* Surface texel size; 0 derives it from the mesh voxel size */
  uint32_t texture_size; /* Texture page side in pixels; 0 uses 4096 */
  uint32_t lod_levels;   /* Levels of detail per OSGB tile, clamped to 1..8; 0 uses 6 */
  float texture_sharpen; /* Unsharp mask amount on the baked pages; 0 disables it */
} GeosunMeshOptions;

typedef struct GeosunOsgbResult {
  uint32_t struct_size;
  char osgb_dir[512];
  uint64_t mesh_vertices;
  uint64_t mesh_faces;
  uint32_t tiles;
  uint32_t level_files;
  uint32_t views;
} GeosunOsgbResult;

typedef struct GeosunTaskStatus {
  uint32_t struct_size;
  int32_t state;              /* GeosunTaskState */
  int32_t stage;              /* GeosunTaskStage */
  uint32_t stage_index;       /* 1-based during preprocess */
  uint32_t stage_count;       /* total preprocess stages */
  uint32_t current_iteration; /* training iteration */
  uint32_t total_iterations;  /* total training iterations */
  char stage_name[64];
  char message[512];
} GeosunTaskStatus;

typedef struct GeosunTaskResult {
  uint32_t struct_size;
  int32_t state;        /* GeosunTaskState */
  int32_t error_code;   /* GeosunErrorCode */
  int32_t failed_stage; /* GeosunTaskStage */
  char failed_stage_name[64];
  char error_message[1024];
  char log_dir[512];
  char sdk_log_path[512];
  char preprocess_log_path[512];
  char train_log_path[512];
  char dataset_dir[512];
  uint32_t completed_iterations;
  uint8_t has_background;
  char foreground_ply_path[512];
  uint64_t foreground_ply_gaussians;
  char background_ply_path[512];
  uint64_t background_ply_gaussians;
  char foreground_sog_path[512];
  uint64_t foreground_sog_gaussians;
  char background_sog_path[512];
  uint64_t background_sog_gaussians;
} GeosunTaskResult;

typedef struct GeosunSdkInstance GeosunSdkInstance;

GEOSUN_SDK_API uint32_t geosun_sdk_abi_version(void);
GEOSUN_SDK_API const char* geosun_sdk_version(void);

GEOSUN_SDK_API int32_t geosun_sdk_create(const GeosunSdkConfig* config,
                                         GeosunSdkInstance** out_instance);
GEOSUN_SDK_API void geosun_sdk_destroy(GeosunSdkInstance* instance);

GEOSUN_SDK_API int32_t geosun_sdk_start_pipeline(GeosunSdkInstance* instance,
                                                 const GeosunPreprocessInput* input,
                                                 const char* output_dir_utf8,
                                                 const GeosunTrainOptions* train_options);

GEOSUN_SDK_API int32_t geosun_sdk_start_preprocess(GeosunSdkInstance* instance,
                                                   const GeosunPreprocessInput* input,
                                                   const char* output_dir_utf8);

GEOSUN_SDK_API int32_t geosun_sdk_start_training(GeosunSdkInstance* instance,
                                                 const char* dataset_dir_utf8,
                                                 const char* output_dir_utf8,
                                                 const GeosunTrainOptions* train_options);

GEOSUN_SDK_API int32_t geosun_sdk_start_pipeline_with_mesh(GeosunSdkInstance* instance,
                                                          const GeosunPreprocessInput* input,
                                                          const char* output_dir_utf8,
                                                          const GeosunTrainOptions* train_options,
                                                          const GeosunMeshOptions* mesh_options);

GEOSUN_SDK_API int32_t geosun_sdk_get_status(GeosunSdkInstance* instance,
                                             GeosunTaskStatus* out_status);

GEOSUN_SDK_API int32_t geosun_sdk_start_mesh(GeosunSdkInstance* instance,
                                             const char* model_path_utf8,
                                             const char* dataset_dir_utf8,
                                             const char* output_dir_utf8,
                                             const GeosunMeshOptions* options);

GEOSUN_SDK_API int32_t geosun_sdk_get_osgb_result(GeosunSdkInstance* instance,
                                                  GeosunOsgbResult* out_result);

GEOSUN_SDK_API int32_t geosun_sdk_cancel(GeosunSdkInstance* instance);

GEOSUN_SDK_API int32_t geosun_sdk_get_result(GeosunSdkInstance* instance,
                                             GeosunTaskResult* out_result);

#ifdef __cplusplus
}
#endif
