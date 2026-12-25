#pragma once
#include <cstddef>
#include <cstdint>

namespace geosun {

struct GpuBaImageDesc {
  uint32_t orig_image_id = 0;
  int f_blk = -1;
  int tangent_pos = -1;
  int tangent_dim = 0;
  uint8_t pose_var = 0;
  uint8_t w_var = 0;
  uint8_t v_var = 0;
  uint8_t cam_id = 0;
};

struct GpuBaCamDesc {
  int f_blk = -1;
  int tangent_pos = -1;
  int tangent_dim = 0;
  int8_t ambient_to_tangent[9] = {-1, -1, -1, -1, -1, -1, -1, -1, -1};
};

struct GpuBaTrackMeta {
  uint64_t orig_point_id = 0;
  int obs_begin = 0;
  int obs_count = 0;
  int plane_begin = 0;
  int plane_count = 0;
  uint8_t is_fixed = 0;
  uint8_t bucket = 0;  // 0: <=8, 1: 9..32, 2: >32
};

struct GpuBaObs {
  int img_idx = 0;     // dense index into packed.images
  int img_f_blk = -1;  // cached f_blk for sorting & upper-triangle ordering
  double px = 0.0;
  double py = 0.0;
  double s = 0.0;
  double depth_min = 0.0;
  double depth_gain = 0.0;
};

struct GpuBaPlane {
  double ux = 0.0, uy = 0.0, uz = 0.0;
  double cx = 0.0, cy = 0.0, cz = 0.0;
  double weight = 0.0;
};

struct GpuBaFBlockInfo {
  enum Kind : uint8_t { Image = 0, Camera = 1, Rig = 2 };
  Kind kind = Image;
  int local_idx = 0;  // dense img_idx, cam_id (0..1), or 0 for rig
  int pos = 0;
  int size = 0;
};

struct GpuBaPriorHessianBlock {
  int rb = 0;
  int cb = 0;
  int r_size = 0;
  int c_size = 0;
  int data_offset = 0;
};

struct GpuBaCudaInitDesc {
  bool shutter = false;
  int num_tracks = 0;
  int bucket_offsets[3] = {0, 0, 0};
  int bucket_counts[3] = {0, 0, 0};
  int bucket2_obs_total = 0;
  const int* bucket2_scratch_offsets = nullptr;
  const GpuBaTrackMeta* tracks = nullptr;
  const GpuBaObs* obs = nullptr;
  int num_obs = 0;
  const GpuBaPlane* planes = nullptr;
  int num_planes = 0;
  const GpuBaImageDesc* images = nullptr;
  int num_images = 0;
  GpuBaCamDesc cameras[2]{};
  const int* f_blk_pos = nullptr;
  const int* f_blk_size = nullptr;
  int num_f_blocks = 0;
  int total_f_tangent_dim = 0;
  const double* init_points = nullptr;
  const double* init_img_params = nullptr;
  const double* init_cam_params = nullptr;
  const int* prior_pairs_rb = nullptr;
  const int* prior_pairs_cb = nullptr;
  int num_prior_pairs = 0;
  double plane_gate_over_sigma = 0.0;
};

struct GpuBaUpperCsrHost {
  int num_f_blocks = 0;
  int num_upper_blocks = 0;
  int64_t s_nnz_upper = 0;
  int* row_ptr = nullptr;      // allocated/owned by caller or filled via callbacks
  int* col_blk = nullptr;
  int64_t* val_offset = nullptr;
};

struct GpuBaCudaState;

bool GpuBaCudaRuntimeReady();

GpuBaCudaState* GpuBaCreateState();
void GpuBaDestroyState(GpuBaCudaState* st);

// Uploads static problem data, builds GPU upper-triangular Block-CSR S_upper, and allocates
// working GPU buffers. Returns false ONLY if S_upper + working buffers exceed free VRAM (+512 MiB);
// throws std::runtime_error on any CUDA API or kernel error.
bool GpuBaInitStaticAndBuildUpperCsr(GpuBaCudaState* st, const GpuBaCudaInitDesc& desc,
                                     int* out_num_upper_blocks, int64_t* out_s_nnz_upper);

void GpuBaCopyUpperCsrMetaToHost(const GpuBaCudaState* st, int* out_row_ptr, int* out_col_blk,
                                 int64_t* out_val_offset);

void GpuBaUploadState(GpuBaCudaState* st, const double* points, const double* img_params,
                      const double* cam_params);

// Evaluates unscaled observation+depth+plane cost, gradient, and J^T J diagonal.
// When init_jacobi_scaling is true, also writes d_s_pt = 1/(1+sqrt(diag_y)) and
// d_s_f = 1/(1+sqrt(diag_z + prior_diag_z)), copying s_f to out_s_f.
// Returns false if any observation fails depth positivity (v.z <= 1e-6).
bool GpuBaEvalCostGradDiag(GpuBaCudaState* st, const double* prior_diag_z_unscaled,
                           bool init_jacobi_scaling, double* out_obs_cost,
                           double* out_g_z_unscaled, double* out_diag_z_unscaled,
                           double* out_s_f);

// Runs 3-bucket pure-FP64 fused linearization + 3x3 Schur elimination, scatters CPU prior
// blocks/gradient/diagonal, and adds D_z^2 = clamp(diag_FtF, 1e-6, 1e32) / radius to S_upper.
// Returns false if any observation fails depth positivity (v.z <= 1e-6).
bool GpuBaLinearizeAndEliminate(GpuBaCudaState* st, double radius, bool reuse_diagonal,
                                const int64_t* prior_s_offsets, const int* prior_r_sizes,
                                const int* prior_c_sizes, const int* prior_val_offsets,
                                int num_prior_blocks, const double* prior_vals,
                                int total_prior_vals, const double* prior_grad_scaled,
                                const double* prior_diag_scaled, double* out_obs_cost);

void GpuBaDownloadDebugState(const GpuBaCudaState* st, double* out_s_vals, double* out_g_z,
                             double* out_g_red, double* out_diag_ftf);

}  // namespace geosun
