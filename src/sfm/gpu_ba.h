#pragma once
#include "sfm/gpu_ba_cuda.h"
#include "sfm/optimization.h"
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace geosun {

struct GpuBaPackedProblem {
  bool shutter = false;
  bool metric = false;
  bool prob_velocity_requested = false;
  bool has_variable_points = false;
  bool is_constrained = false;
  bool fixed_rig_and_readout = false;
  bool have_rig = false;
  size_t rig_frames = 0;
  size_t variable_image_count = 0;
  size_t variable_velocity_count = 0;
  size_t observations = 0;
  std::string stage;

  std::set<uint32_t> used_images;
  std::set<uint32_t> used_cameras;
  std::vector<size_t> image_obs_counts;  // indexed by original image id
  std::vector<int> orig_to_dense_img;    // -1 if unused

  std::vector<GpuBaImageDesc> images;  // dense, sorted by orig_image_id
  std::array<GpuBaCamDesc, 2> cameras{};
  int rig_f_blk = -1;
  int rig_tangent_pos = -1;
  Pose initial_rig;

  std::vector<GpuBaFBlockInfo> f_blocks;
  int total_f_tangent_dim = 0;

  // Initial ambient states (dense).
  std::vector<double> init_img_params;  // images.size() * (shutter ? 13 : 7)
  std::array<double, 18> init_cam_params{};  // 2 * (shutter ? 9 : 8)
  std::vector<double> init_points;      // tracks.size() * 3

  // Box bounds on ambient image/camera arrays (-inf / +inf where unbounded).
  std::vector<double> img_lb;
  std::vector<double> img_ub;
  std::array<double, 18> cam_lb{};
  std::array<double, 18> cam_ub{};

  // Tracks sorted by bucket (0, then 1, then 2) so each bucket is a contiguous range.
  std::vector<GpuBaTrackMeta> tracks;
  std::array<int, 3> bucket_offsets{0, 0, 0};
  std::array<int, 3> bucket_counts{0, 0, 0};
  int bucket2_obs_total = 0;
  std::vector<int> bucket2_scratch_offsets;  // per track in bucket 2 (in obs units)
  std::vector<GpuBaObs> obs;
  std::vector<GpuBaPlane> planes;
};

struct GpuBaPriorHessianBlocks {
  std::vector<GpuBaPriorHessianBlock> blocks;
  std::vector<double> values;
};

// Lightweight CPU Ceres subproblem owning ONLY the 12 camera-only priors (zero 3D points).
class GpuBaPriorSubproblem {
 public:
  GpuBaPriorSubproblem(const GpuBaPackedProblem& packed, const Reconstruction& m,
                       const std::array<Camera, 2>& initial, const std::string& stage,
                       const OptimizationOptions& opt);
  ~GpuBaPriorSubproblem();
  GpuBaPriorSubproblem(const GpuBaPriorSubproblem&) = delete;
  GpuBaPriorSubproblem& operator=(const GpuBaPriorSubproblem&) = delete;

  // Updates internal host parameter buffers from dense ambient arrays before Evaluate*.
  void SetState(const std::vector<double>& img_params, const std::array<double, 18>& cam_params,
                const Pose& rig);

  bool EvaluateCost(double* out_cost);
  // Evaluates cost, Jacobi-scaled tangent gradient, Jacobi-scaled diagonal of J_p^T J_p,
  // and Jacobi-scaled upper-triangle Hessian blocks J_p^T J_p.
  bool EvaluateLinearized(const std::vector<double>& s_f, double* out_cost,
                          std::vector<double>* out_grad, std::vector<double>* out_diag,
                          GpuBaPriorHessianBlocks* out_blocks);

  const std::vector<std::pair<int, int>>& BlockPairs() const;
  size_t RelativePositionCount() const;
  size_t BodyRelativePositionCount() const;
  size_t ShutterVelocityPriorCount() const;
  size_t KinematicPairCount() const;
  size_t RelativeRotationCount() const;
  size_t RigFrames() const;
  bool HasResiduals() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

GpuBaPackedProblem PackGpuBaProblem(const Reconstruction& m, const std::array<Camera, 2>& initial,
                                    const std::string& stage, const OptimizationOptions& opt);

// Upfront VRAM capacity check against free device memory (with 512 MiB safety margin).
bool CanUseGpuBa(const GpuBaPackedProblem& packed);

struct GpuBaTestHooks {
  int force_dense_max_cols = -1;
  bool force_dense_cholesky_failure = false;
  int override_max_cg_iters = -1;
  bool disable_dynamic_forcing = false;
};

// Pure-FP64 GPU fused Schur Bundle Adjustment entry point.
// Returns std::nullopt ONLY if problem doesn't meet dispatch criteria (when hooks == nullptr) or
// exceeds free VRAM (+512 MiB), leaving `m` and `opt.shutter` completely untouched.
// Throws std::runtime_error on any CUDA API/kernel error, non-finite initial state, or
// unrecoverable solver failure.
std::optional<Json> TryOptimizeGpuSchur(Reconstruction& m, const std::array<Camera, 2>& initial,
                                        const std::string& stage, const OptimizationOptions& opt,
                                        const GpuBaTestHooks* hooks = nullptr);

struct GpuBaDebugSnapshot {
  bool eval_ok = false;
  int f_dim = 0;
  double cost = 0.0;
  Eigen::VectorXd g_z;
  Eigen::VectorXd g_red;
  Eigen::VectorXd diag_FtF;
  Eigen::MatrixXd S;
};

// Differential-test helpers comparing GPU fused Schur assembly directly against Ceres CPU.
GpuBaDebugSnapshot InspectGpuBaNormalEquationsForTest(
    const Reconstruction& m, const std::array<Camera, 2>& initial, const std::string& stage,
    const OptimizationOptions& opt, double radius,
    const std::vector<Eigen::Vector3d>* shifted_points = nullptr);

GpuBaDebugSnapshot InspectCeresNormalEquationsForTest(
    const Reconstruction& m, const std::array<Camera, 2>& initial, const std::string& stage,
    const OptimizationOptions& opt, double radius,
    const std::vector<Eigen::Vector3d>* shifted_points = nullptr);

struct GpuBaSolverTestReport {
  bool ok = false;
  Eigen::MatrixXd S;
  Eigen::VectorXd g_z;
  Eigen::VectorXd g_red;
  Eigen::VectorXd spmv_x;
  Eigen::VectorXd spmv_y;
  GpuBaLinearStatus dense_status = GpuBaLinearStatus::NumericalFailure;
  Eigen::VectorXd dz_dense;
  Eigen::VectorXd dy_dense;
  double dm_dense = 0.0;
  GpuBaLinearStatus pcg_status = GpuBaLinearStatus::NumericalFailure;
  int pcg_iters = 0;
  Eigen::VectorXd dz_pcg;
  Eigen::VectorXd s_dz_pcg;
  GpuBaLinearStatus pcg_inexact_status = GpuBaLinearStatus::NumericalFailure;
  int pcg_inexact_iters = 0;
  Eigen::VectorXd dz_inexact;
  Eigen::VectorXd s_dz_inexact;
  Eigen::VectorXd dy_inexact;
  double dm_inexact = 0.0;
  GpuBaLinearStatus non_spd_dense_status = GpuBaLinearStatus::Success;
};

struct CeresBackSubReference {
  bool ok = false;
  Eigen::VectorXd dy;
  double model_cost_change = 0.0;
};

GpuBaSolverTestReport InspectGpuBaSolversForTest(
    const Reconstruction& m, const std::array<Camera, 2>& initial, const std::string& stage,
    const OptimizationOptions& opt, double radius, int pcg_max_iters, double pcg_r_tol,
    int inexact_max_iters, bool test_non_spd = false);

CeresBackSubReference ComputeCeresBackSubReferenceForTest(
    const Reconstruction& m, const std::array<Camera, 2>& initial, const std::string& stage,
    const OptimizationOptions& opt, double radius, const Eigen::VectorXd& dz_scaled);

struct GpuBaPcgBreakdownReport {
  bool ok = false;
  Eigen::VectorXd dz_ref_iter10;
  GpuBaLinearStatus pq_zero_status = GpuBaLinearStatus::Success;
  int pq_zero_iters = 0;
  Eigen::VectorXd dz_pq_zero;
  Eigen::VectorXd s_dz_pq_zero;
  bool pq_zero_host_mode_restored = false;
  GpuBaLinearStatus rho_neg_status = GpuBaLinearStatus::Success;
  int rho_neg_iters = 0;
  Eigen::VectorXd dz_rho_neg;
  bool rho_neg_host_mode_restored = false;
  GpuBaLinearStatus rho_nan_status = GpuBaLinearStatus::Success;
  int rho_nan_iters = 0;
  Eigen::VectorXd dz_rho_nan;
  bool rho_nan_host_mode_restored = false;
  GpuBaLinearStatus first_iter_nan_status = GpuBaLinearStatus::Success;
  int first_iter_nan_iters = 0;
  Eigen::VectorXd dz_first_iter_nan;
  bool first_iter_nan_host_mode_restored = false;
};

GpuBaPcgBreakdownReport InspectGpuBaPcgBreakdownForTest(
    const Reconstruction& m, const std::array<Camera, 2>& initial, const std::string& stage,
    const OptimizationOptions& opt, double radius);

struct GpuBaCoarsePlan {
  int cluster_dim = 96;
  int coarse_clusters = 0;
  int global_dim = 0;
  int coarse_dim = 0;
  int max_coarse_dim = 2048;
  bool use_coarse = false;
};

int ResolveGpuBaMaxCoarseDim(size_t free_vram_bytes);

// Selects the smallest max_cluster_dim in {96, 192, 288, 384} whose coarse dimension
// (coarse_clusters * 6 + global_dim) fits within ResolveGpuBaMaxCoarseDim(free_vram_bytes).
// If even 384 exceeds the cap, falls back to cluster_dim = 192 with use_coarse = false so
// 1-level BCJ never regresses below baseline 192.
GpuBaCoarsePlan SelectAdaptiveBcjCoarsePlan(
    size_t free_vram_bytes,
    const std::function<std::pair<int, int>(int cluster_dim)>& build_and_measure);

Json OptimizeCeresReferenceForTest(Reconstruction& m, const std::array<Camera, 2>& initial,
                                   const std::string& stage, const OptimizationOptions& opt);

}  // namespace geosun
