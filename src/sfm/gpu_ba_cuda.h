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

enum class GpuBaLinearStatus : int {
  Success = 0,
  NoConvergence = 1,
  NumericalFailure = 2,
};

struct GpuBaLinearResult {
  GpuBaLinearStatus status = GpuBaLinearStatus::NumericalFailure;
  int iterations = 0;
};

enum class GpuBaPcgFaultKind : int {
  None = 0,
  PqZero = 1,
  RhoNegative = 2,
  RhoNaN = 3,
};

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

// Asynchronous 2-stage version allowing CPU PriorSubproblem linearization to overlap GPU
// 3-bucket track elimination before scattering priors and adding diagonal damping.
void GpuBaLaunchTrackEliminateAsync(GpuBaCudaState* st, double radius, bool reuse_diagonal);

bool GpuBaFinishEliminateWithPriors(GpuBaCudaState* st, double radius, bool reuse_diagonal,
                                    const int64_t* prior_s_offsets, const int* prior_r_sizes,
                                    const int* prior_c_sizes, const int* prior_val_offsets,
                                    int num_prior_blocks, const double* prior_vals,
                                    int total_prior_vals, const double* prior_grad_scaled,
                                    const double* prior_diag_scaled, double* out_obs_cost);

// Runs 3-bucket pure-FP64 fused linearization + 3x3 Schur elimination, scatters CPU prior
// blocks/gradient/diagonal, and adds D_z^2 = clamp(diag_FtF, 1e-6, 1e32) / radius to S_upper.
// Returns false if any observation fails depth positivity (v.z <= 1e-6).
bool GpuBaLinearizeAndEliminate(GpuBaCudaState* st, double radius, bool reuse_diagonal,
                                const int64_t* prior_s_offsets, const int* prior_r_sizes,
                                const int* prior_c_sizes, const int* prior_val_offsets,
                                int num_prior_blocks, const double* prior_vals,
                                int total_prior_vals, const double* prior_grad_scaled,
                                const double* prior_diag_scaled, double* out_obs_cost);

// Computes FP64 Frobenius norms of all upper-triangle blocks in S_upper for BCJ clustering.
void GpuBaComputeBlockFrobeniusNorms(GpuBaCudaState* st, double* out_norms);

// Host-facing Symmetric Block-CSR SpMV (y = S * x) for unit testing.
void GpuBaSymmetricBlockCsrSpMvHost(GpuBaCudaState* st, const double* h_x, double* h_y);

// Path 1: Unpacks S_upper to column-major upper NxN buffer and solves S*dz = -g_red in FP64
// via cusolverDnDpotrf/potrs. Returns NumericalFailure cleanly if S is not SPD (devInfo > 0).
GpuBaLinearResult GpuBaSolveDenseCholeskyFp64(GpuBaCudaState* st);

// Releases Path 1 dense Cholesky GPU buffers (called before Path 1 -> Path 2 fallback).
void GpuBaReleaseDenseBuffers(GpuBaCudaState* st);

// Path 2 BCJ setup: uploads fixed block gather indices and BCJ CSR sparsity structure.
void GpuBaInitBcjGpu(GpuBaCudaState* st, const int64_t* gather_s_offsets,
                     const int* gather_dst_offsets, const int* gather_lengths, int num_gather,
                     int total_gather_doubles, const int* csr_rows, const int* csr_cols,
                     int csr_nnz, int global_dim);

// Gathers the BCJ-required subset of S_upper blocks into a contiguous host buffer (~15-20 MB).
void GpuBaGatherBcjBlocks(GpuBaCudaState* st, double* out_gather_buf);

// Uploads updated CPU BCJ CSR values and column-major N x g border factor V to GPU.
void GpuBaUploadBcjValues(GpuBaCudaState* st, const double* csr_values, const double* border_V);

// Initializes optional 2-level SPD Additive Schwarz coarse space (6-DOF rigid cluster modes +
// exact global blocks). Must be called after GpuBaInitBcjGpu. max_coarse_dim is clamped to 3072.
void GpuBaInitCoarseSpace(GpuBaCudaState* st, const int* block_cluster_ids,
                          int num_coarse_clusters, const int* global_coarse_offsets,
                          int global_dim, int max_coarse_dim);

// Assembles S_coarse = Z^T S Z on GPU and factors it with FP64 cusolverDnDpotrf.
// Returns true iff the Cholesky factorization succeeded and the coarse preconditioner is active.
bool GpuBaUpdateCoarseFactor(GpuBaCudaState* st);

// Path 2: Pure-FP64 GPU Preconditioned CG on S_upper using SymmetricBlockCsrSpMv + BCJ.
// Populates d_dz and exact d_S_dz = S * d_dz even on NoConvergence.
GpuBaLinearResult GpuBaSolveBcjPcgFp64(GpuBaCudaState* st, int max_iters, double q_tolerance,
                                       double r_tolerance);

// Test-only hook: injects a synthetic rho or pq breakdown inside PCG at inject_iter
// (spanning the check stride & residual reset) and reports whether cuBLAS pointer mode
// was restored to HOST before return.
GpuBaLinearResult GpuBaSolveBcjPcgWithBreakdownForTest(GpuBaCudaState* st, int max_iters,
                                                       double q_tolerance, double r_tolerance,
                                                       int inject_iter, GpuBaPcgFaultKind fault,
                                                       bool* out_host_mode_restored = nullptr);

// Zero-Jacobian-storage GPU BackSubstitute: recomputes E^T F dz across observations, solves
// dy = -inv_ED * (g_y + E^T F dz), and computes exact algebraic model_cost_change (and optionally
// pt_g_dot_dy = g_y_scaled . dy = g_y_unscaled . delta_y for Armijo directional derivative).
bool GpuBaBackSubstituteAndModelCostChange(GpuBaCudaState* st, double radius,
                                           double* out_model_cost_change,
                                           double* out_pt_g_dot_dy = nullptr);

void GpuBaDownloadLinearStep(const GpuBaCudaState* st, double* out_dz, double* out_s_dz,
                             double* out_dy);

// Computes max_i |g_y_unscaled[i]| over all variable tracks on GPU.
double GpuBaComputeUnscaledPtGradInf(GpuBaCudaState* st, bool from_scaled_gy);

void GpuBaDownloadScaledGz(const GpuBaCudaState* st, double* out_g_z_scaled);

// Updates d_cand_points = d_points + alpha * s_pt * dy, uploads cand_img/cand_cam, and launches
// cost-only obs+depth+plane evaluation asynchronously on st->stream.
void GpuBaLaunchCandidateCostAsync(GpuBaCudaState* st, double alpha, const double* cand_img_params,
                                   const double* cand_cam_params);

// Synchronizes st->stream and retrieves candidate obs+depth+plane cost. Returns false if any
// observation failed depth positivity (v.z <= 1e-6) or produced a non-finite cost.
bool GpuBaFinishCandidateCost(GpuBaCudaState* st, double* out_obs_cost);

// O(1) GPU device pointer swap promoting candidate (points, images, cameras) to current state.
void GpuBaAcceptCandidateState(GpuBaCudaState* st);

void GpuBaDownloadPoints(const GpuBaCudaState* st, double* out_points);

// Test-only helper: adds delta to scalar (0,0) of block 0 diagonal in d_S_vals to induce non-SPD.
void GpuBaPerturbFirstDiagForTest(GpuBaCudaState* st, double delta);

void GpuBaDownloadDebugState(const GpuBaCudaState* st, double* out_s_vals, double* out_g_z,
                             double* out_g_red, double* out_diag_ftf);

}  // namespace geosun
