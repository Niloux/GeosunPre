#include "sfm/global_sfm.h"
#include "gpu/device.h"
#include <ceres/ceres.h>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <queue>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace geosun {
namespace {

Eigen::Vector3d LogSO3(const Eigen::Matrix3d& R) {
  const double cos_theta = std::clamp(0.5 * (R.trace() - 1.0), -1.0, 1.0);
  const double theta = std::acos(cos_theta);
  if (theta < 1e-6) {
    return 0.5 * Eigen::Vector3d(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
  }
  const Eigen::AngleAxisd aa(R);
  if (!std::isfinite(aa.angle()) || !aa.axis().allFinite())
    return Eigen::Vector3d::Zero();
  return aa.angle() * aa.axis();
}

Eigen::Matrix3d OrthonormalizeSO3(const Eigen::Matrix3d& R) {
  Eigen::Quaterniond q(R);
  q.normalize();
  return q.toRotationMatrix();
}

// Robust Markley quaternion mean with tight (1.5 deg) consensus seed fallback (5 deg).
std::optional<Eigen::Matrix3d> RobustMeanRotation(const std::vector<Eigen::Quaterniond>& samples) {
  if (samples.size() < 4)
    return std::nullopt;
  auto find_consensus = [&](double tol_rad, std::vector<uint8_t>& mask) -> size_t {
    size_t best_support = 0;
    size_t best_idx = 0;
    for (size_t i = 0; i < samples.size(); ++i) {
      size_t support = 0;
      for (size_t j = 0; j < samples.size(); ++j)
        if (samples[j].angularDistance(samples[i]) <= tol_rad)
          ++support;
      if (support > best_support) {
        best_support = support;
        best_idx = i;
      }
    }
    mask.assign(samples.size(), 0);
    if (best_support >= 4) {
      for (size_t i = 0; i < samples.size(); ++i)
        mask[i] = samples[i].angularDistance(samples[best_idx]) <= tol_rad ? 1 : 0;
    }
    return best_support;
  };
  std::vector<uint8_t> inlier;
  if (find_consensus(1.5 * Pi / 180.0, inlier) < 4) {
    if (find_consensus(5.0 * Pi / 180.0, inlier) < 4)
      inlier.assign(samples.size(), 1);
  }
  Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
  for (int pass = 0; pass < 3; ++pass) {
    Eigen::Matrix4d sum = Eigen::Matrix4d::Zero();
    size_t count = 0;
    for (size_t i = 0; i < samples.size(); ++i) {
      if (!inlier[i])
        continue;
      sum += samples[i].coeffs() * samples[i].coeffs().transpose();
      ++count;
    }
    if (count < 4)
      return std::nullopt;
    const Eigen::Vector4d eig =
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d>(sum).eigenvectors().col(3);
    q = Eigen::Quaterniond(eig[3], eig[0], eig[1], eig[2]).normalized();
    const double gate_rad = (pass == 0 ? 5.0 : 2.0) * Pi / 180.0;
    for (size_t i = 0; i < samples.size(); ++i)
      inlier[i] = samples[i].angularDistance(q) <= gate_rad ? 1 : 0;
  }
  return q.toRotationMatrix();
}

enum class RotEdgeKind : uint8_t { Visual = 0, Imu = 1, Rig = 2 };

struct RotEdge {
  uint32_t a = 0;
  uint32_t b = 0;
  // Constraint: R_b ≈ R_rel * R_a * delta
  Eigen::Matrix3d R_rel = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d delta = Eigen::Matrix3d::Identity();
  double base_weight = 1.0;
  int inliers = 0;
  int triplet_score = 0;
  bool imu_consistent = false;
  RotEdgeKind kind = RotEdgeKind::Visual;
};

struct Dsu {
  std::vector<int> parent;
  explicit Dsu(size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), 0); }
  int Find(int x) {
    int r = x;
    while (parent[size_t(r)] != r)
      r = parent[size_t(r)];
    while (parent[size_t(x)] != r) {
      const int nxt = parent[size_t(x)];
      parent[size_t(x)] = r;
      x = nxt;
    }
    return r;
  }
  bool Unite(int a, int b) {
    const int ra = Find(a), rb = Find(b);
    if (ra == rb)
      return false;
    if (ra < rb)
      parent[size_t(rb)] = ra;
    else
      parent[size_t(ra)] = rb;
    return true;
  }
};

struct RotSolvePassOut {
  std::vector<Eigen::Matrix3d> rotations;
  std::vector<uint8_t> in_component;
  uint32_t root_image = 0;
  bool in_enh_rot_frame = false;
  size_t component_size = 0;
  int l1_iters = 0;
  int gm_iters = 0;
  double max_step_deg = 0.0;
};

RotSolvePassOut RunRotationAveragingPass(const Scene& scene, size_t n_images,
                                         const std::vector<uint8_t>& core,
                                         const std::vector<RotEdge>& edges,
                                         const ImuPriorContext& imu) {
  RotSolvePassOut out;
  out.rotations.assign(n_images, Eigen::Matrix3d::Identity());
  out.in_component.assign(n_images, 0);

  // 1. Largest connected component over core nodes.
  Dsu dsu(n_images);
  for (const auto& e : edges) {
    if (core[e.a] && core[e.b])
      dsu.Unite(int(e.a), int(e.b));
  }
  std::vector<size_t> comp_counts(n_images, 0);
  int best_root = -1;
  size_t best_size = 0;
  for (uint32_t i = 0; i < n_images; ++i) {
    if (!core[i])
      continue;
    const int r = dsu.Find(int(i));
    const size_t sz = ++comp_counts[size_t(r)];
    if (sz > best_size || (sz == best_size && (best_root < 0 || r < best_root))) {
      best_size = sz;
      best_root = r;
    }
  }
  if (best_root < 0 || best_size == 0)
    return out;

  std::vector<uint32_t> comp_nodes;
  comp_nodes.reserve(best_size);
  for (uint32_t i = 0; i < n_images; ++i) {
    if (core[i] && dsu.Find(int(i)) == best_root) {
      out.in_component[i] = 1;
      comp_nodes.push_back(i);
    }
  }
  out.component_size = comp_nodes.size();

  // 2. 3-state root gauge selection.
  uint32_t root = comp_nodes.front();
  Eigen::Matrix3d R_root = Eigen::Matrix3d::Identity();
  bool in_enh = false;
  if (imu.available && (imu.verified[0] || imu.verified[1]) &&
      imu.body_rotation.size() == n_images) {
    for (uint32_t id : comp_nodes) {
      const uint32_t cid = scene.images[id].camera;
      if (cid < 2 && imu.verified[cid] && imu.body_rotation[id].coeffs().allFinite()) {
        root = id;
        R_root = OrthonormalizeSO3(imu.boresight[cid] *
                                   imu.body_rotation[id].toRotationMatrix().transpose());
        in_enh = true;
        break;
      }
    }
  }
  out.root_image = root;
  out.in_enh_rot_frame = in_enh;

  // Filter edges strictly inside component.
  std::vector<size_t> active_edges;
  active_edges.reserve(edges.size());
  for (size_t i = 0; i < edges.size(); ++i)
    if (out.in_component[edges[i].a] && out.in_component[edges[i].b])
      active_edges.push_back(i);

  // 3. Outlier-resistant MST initialization (consistent-triangle visual edges first, then IMU/Rig,
  //    then remaining visual edges).
  std::vector<size_t> mst_order = active_edges;
  const bool dual_imu = imu.available && imu.verified[0] && imu.verified[1];
  auto edge_tier = [&](const RotEdge& e) -> int {
    if (e.kind == RotEdgeKind::Visual) {
      if (e.triplet_score > 0 && (!dual_imu || e.imu_consistent))
        return 0;
      if (e.imu_consistent)
        return 2;
      return 3;
    }
    return 1;  // IMU and Rig bridges (outlier-free)
  };
  std::sort(mst_order.begin(), mst_order.end(), [&](size_t ia, size_t ib) {
    const auto& a = edges[ia];
    const auto& b = edges[ib];
    const int ta = edge_tier(a), tb = edge_tier(b);
    if (ta != tb)
      return ta < tb;
    if (a.kind == RotEdgeKind::Visual && b.kind == RotEdgeKind::Visual) {
      if (a.triplet_score != b.triplet_score)
        return a.triplet_score > b.triplet_score;
      if (a.inliers != b.inliers)
        return a.inliers > b.inliers;
    } else if (a.kind != b.kind) {
      return int(a.kind) < int(b.kind);  // IMU before Rig
    }
    return std::tie(a.a, a.b) < std::tie(b.a, b.b);
  });

  Dsu mst_dsu(n_images);
  std::vector<std::vector<std::pair<uint32_t, size_t>>> tree_adj(n_images);
  for (size_t idx : mst_order) {
    const auto& e = edges[idx];
    if (mst_dsu.Unite(int(e.a), int(e.b))) {
      tree_adj[e.a].emplace_back(e.b, idx);
      tree_adj[e.b].emplace_back(e.a, idx);
    }
  }

  std::vector<uint8_t> visited(n_images, 0);
  std::queue<uint32_t> q;
  out.rotations[root] = R_root;
  visited[root] = 1;
  q.push(root);
  while (!q.empty()) {
    const uint32_t u = q.front();
    q.pop();
    for (const auto& [v, idx] : tree_adj[u]) {
      if (visited[v])
        continue;
      const auto& e = edges[idx];
      if (u == e.a) {
        out.rotations[v] = OrthonormalizeSO3(e.R_rel * out.rotations[u] * e.delta);
      } else {
        out.rotations[v] =
            OrthonormalizeSO3(e.R_rel.transpose() * out.rotations[u] * e.delta.transpose());
      }
      visited[v] = 1;
      q.push(v);
    }
  }

  if (comp_nodes.size() <= 1)
    return out;

  // 4. Two-stage Chatterjee-Govindu SO(3) IRLS via sparse SimplicialLDLT (symbolic pattern reused).
  std::vector<int> var_idx(n_images, -1);
  int num_vars = 0;
  for (uint32_t id : comp_nodes)
    if (id != root)
      var_idx[id] = num_vars++;
  const int dim = 3 * num_vars;

  // Pre-build symbolic sparsity structure once for SimplicialLDLT analyzePattern().
  std::vector<Eigen::Triplet<double>> pattern_triplets;
  pattern_triplets.reserve(size_t(num_vars) * 3 + active_edges.size() * 18);
  for (int v = 0; v < num_vars; ++v) {
    for (int d = 0; d < 3; ++d)
      pattern_triplets.emplace_back(3 * v + d, 3 * v + d, 1.0);
  }
  for (size_t idx : active_edges) {
    const int ia = var_idx[edges[idx].a];
    const int ib = var_idx[edges[idx].b];
    if (ia >= 0 && ib >= 0) {
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) {
          pattern_triplets.emplace_back(3 * ia + r, 3 * ib + c, 1.0);
          pattern_triplets.emplace_back(3 * ib + r, 3 * ia + c, 1.0);
        }
    }
  }
  Eigen::SparseMatrix<double> pattern(dim, dim);
  pattern.setFromTriplets(pattern_triplets.begin(), pattern_triplets.end());
  Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
  solver.analyzePattern(pattern);

  std::vector<Eigen::Triplet<double>> triplets;
  triplets.reserve(pattern_triplets.size());

  constexpr int kL1Iters = 15;
  constexpr int kGmIters = 15;
  constexpr double kL1FloorRad = 0.5 * Pi / 180.0;
  constexpr double kDamping = 1e-6;
  constexpr double kMaxStepRad = 0.5;

  auto run_irls_step = [&](bool gm_phase, double sigma_rad) -> double {
    triplets.clear();
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(dim);
    std::vector<double> diag_w(size_t(num_vars), kDamping);

    for (size_t idx : active_edges) {
      const auto& e = edges[idx];
      const Eigen::Matrix3d R_pred = e.R_rel * out.rotations[e.a] * e.delta;
      const Eigen::Vector3d err = LogSO3(out.rotations[e.b] * R_pred.transpose());
      const double err_norm = err.norm();
      double w = 0.0;
      if (!gm_phase) {
        w = e.base_weight / std::max(err_norm, kL1FloorRad);
      } else {
        const double r = err_norm / sigma_rad;
        const double denom = 1.0 + r * r;
        w = (e.kind == RotEdgeKind::Visual) ? (e.base_weight / (denom * denom))
                                            : (e.base_weight / denom);
      }
      if (!(w > 1e-12) || !std::isfinite(w))
        continue;
      const int ia = var_idx[e.a];
      const int ib = var_idx[e.b];
      if (ia >= 0) {
        diag_w[size_t(ia)] += w;
        rhs.segment<3>(3 * ia).noalias() += w * (e.R_rel.transpose() * err);
      }
      if (ib >= 0) {
        diag_w[size_t(ib)] += w;
        rhs.segment<3>(3 * ib).noalias() -= w * err;
      }
      if (ia >= 0 && ib >= 0) {
        const Eigen::Matrix3d H_ab = (-w) * e.R_rel.transpose();
        for (int r = 0; r < 3; ++r)
          for (int c = 0; c < 3; ++c) {
            triplets.emplace_back(3 * ia + r, 3 * ib + c, H_ab(r, c));
            triplets.emplace_back(3 * ib + c, 3 * ia + r, H_ab(r, c));
          }
      }
    }
    for (int v = 0; v < num_vars; ++v) {
      const double d = diag_w[size_t(v)];
      for (int k = 0; k < 3; ++k)
        triplets.emplace_back(3 * v + k, 3 * v + k, d);
    }
    Eigen::SparseMatrix<double> H(dim, dim);
    H.setFromTriplets(triplets.begin(), triplets.end());
    solver.factorize(H);
    if (solver.info() != Eigen::Success)
      return 0.0;
    const Eigen::VectorXd dw = solver.solve(rhs);
    if (solver.info() != Eigen::Success || !dw.allFinite())
      return 0.0;
    double max_step = 0.0;
    for (uint32_t id : comp_nodes) {
      const int v = var_idx[id];
      if (v < 0)
        continue;
      Eigen::Vector3d step = dw.segment<3>(3 * v);
      const double sn = step.norm();
      if (sn > kMaxStepRad)
        step *= (kMaxStepRad / sn);
      max_step = std::max(max_step, sn);
      out.rotations[id] = OrthonormalizeSO3(RodriguesMatrix(step) * out.rotations[id]);
    }
    return max_step;
  };

  double max_step = 0.0;
  for (int it = 0; it < kL1Iters; ++it) {
    max_step = run_irls_step(false, kL1FloorRad);
    out.l1_iters = it + 1;
    if (it >= 4 && max_step < 1e-4)
      break;
  }
  for (int it = 0; it < kGmIters; ++it) {
    const double t = std::min(1.0, double(it) / 7.0);
    const double sigma_deg = 2.0 - 1.0 * t;  // 2.0 deg -> 1.0 deg
    max_step = run_irls_step(true, sigma_deg * Pi / 180.0);
    out.gm_iters = it + 1;
    if (it >= 7 && max_step < 1e-5)
      break;
  }
  out.max_step_deg = max_step * 180.0 / Pi;
  return out;
}

}  // namespace

GlobalRotationResult SolveGlobalRotations(const Scene& scene, const std::vector<Pair>& pairs,
                                          const ImuPriorContext& imu,
                                          const std::vector<RigFrame>& rig_frames) {
  const auto started = Clock::now();
  const size_t n_images = scene.images.size();
  GlobalRotationResult result;
  result.rotations.assign(n_images, Eigen::Matrix3d::Identity());
  result.in_component.assign(n_images, 0);
  result.clean_pair_mask.assign(pairs.size(), 0);
  if (n_images == 0 || pairs.empty()) {
    result.report = {{"seconds", Seconds(started)}, {"component_images", 0}};
    return result;
  }

  // 1. Core node set: images with >= 1 verified pair having >= 15 inliers.
  constexpr size_t kMinPairInliers = 15;
  std::vector<uint8_t> core(n_images, 0);
  std::vector<RotEdge> base_edges;
  base_edges.reserve(pairs.size() + n_images * 2);
  std::vector<std::vector<std::pair<uint32_t, size_t>>> vis_adj(n_images);
  size_t visual_edge_count = 0;

  for (const auto& p : pairs) {
    if (p.inliers.size() < kMinPairInliers || p.a >= n_images || p.b >= n_images || p.a == p.b)
      continue;
    core[p.a] = 1;
    core[p.b] = 1;
    RotEdge e;
    e.a = p.a;
    e.b = p.b;
    e.R_rel = p.relative.Rotation().toRotationMatrix();
    e.delta = Eigen::Matrix3d::Identity();
    e.base_weight = std::min(std::sqrt(double(p.inliers.size())), 15.0);
    e.inliers = int(p.inliers.size());
    e.kind = RotEdgeKind::Visual;
    Eigen::Matrix3d R_imu;
    if (imu.RelativeRotation(scene, p.a, p.b, R_imu))
      e.imu_consistent = (RotationAngleDeg(e.R_rel * R_imu.transpose()) <= 5.0);
    const size_t idx = base_edges.size();
    base_edges.push_back(e);
    vis_adj[p.a].emplace_back(p.b, idx);
    vis_adj[p.b].emplace_back(p.a, idx);
    ++visual_edge_count;
  }
  if (visual_edge_count == 0) {
    result.report = {{"seconds", Seconds(started)}, {"component_images", 0}};
    return result;
  }

  // Compute triplet consistency score on visual edges to make MST immune to gross outliers.
  for (auto& adj : vis_adj) {
    std::sort(adj.begin(), adj.end(), [](const auto& x, const auto& y) {
      return x.first < y.first;
    });
  }
  auto edge_R_uv = [&](size_t eidx, uint32_t u, uint32_t v) -> Eigen::Matrix3d {
    const auto& e = base_edges[eidx];
    return (e.a == u && e.b == v) ? e.R_rel : e.R_rel.transpose();
  };
  for (size_t eidx = 0; eidx < visual_edge_count; ++eidx) {
    const uint32_t a = base_edges[eidx].a;
    const uint32_t b = base_edges[eidx].b;
    const Eigen::Matrix3d& R_ba = base_edges[eidx].R_rel;
    const auto& adj_a = vis_adj[a];
    const auto& adj_b = vis_adj[b];
    size_t ia = 0, ib = 0;
    int checked = 0;
    int good_triplets = 0;
    while (ia < adj_a.size() && ib < adj_b.size() && checked < 64) {
      const uint32_t na = adj_a[ia].first;
      const uint32_t nb = adj_b[ib].first;
      if (na < nb) {
        ++ia;
      } else if (nb < na) {
        ++ib;
      } else {
        const uint32_t c = na;
        const Eigen::Matrix3d R_ca = edge_R_uv(adj_a[ia].second, a, c);
        const Eigen::Matrix3d R_bc = edge_R_uv(adj_b[ib].second, c, b);
        if (RotationAngleDeg(R_bc * R_ca * R_ba.transpose()) <= 5.0)
          ++good_triplets;
        ++checked;
        ++ia;
        ++ib;
      }
    }
    base_edges[eidx].triplet_score = good_triplets;
  }

  // Add IMU relative rotation edges on verified lenses between core nodes.
  size_t imu_edge_count = 0;
  const auto imu_priors = imu.BuildRelativeRotationPriors(scene);
  for (const auto& pr : imu_priors) {
    if (pr.a >= n_images || pr.b >= n_images || !core[pr.a] || !core[pr.b])
      continue;
    RotEdge e;
    e.a = pr.a;
    e.b = pr.b;
    e.R_rel = pr.relative.toRotationMatrix();
    e.delta = Eigen::Matrix3d::Identity();
    e.base_weight = 8.0;
    e.kind = RotEdgeKind::Imu;
    base_edges.push_back(e);
    ++imu_edge_count;
  }

  auto append_rig_edges = [&](std::vector<RotEdge>& target, const Eigen::Matrix3d& R_ext) -> size_t {
    size_t added = 0;
    for (const auto& rf : rig_frames) {
      if (rf.left >= n_images || rf.right >= n_images || !core[rf.left] || !core[rf.right])
        continue;
      RotEdge e;
      e.a = rf.left;
      e.b = rf.right;
      e.R_rel = R_ext;
      e.delta = rf.delta_rotation.normalized().toRotationMatrix();
      e.base_weight = 6.0;
      e.kind = RotEdgeKind::Rig;
      target.push_back(e);
      ++added;
    }
    return added;
  };

  auto estimate_rig_rotation = [&](const RotSolvePassOut& pass) -> std::optional<Eigen::Matrix3d> {
    std::vector<Eigen::Quaterniond> samples;
    samples.reserve(rig_frames.size());
    for (const auto& rf : rig_frames) {
      if (rf.left >= n_images || rf.right >= n_images || !pass.in_component[rf.left] ||
          !pass.in_component[rf.right])
        continue;
      const Eigen::Matrix3d R_l_tilde =
          pass.rotations[rf.left] * rf.delta_rotation.normalized().toRotationMatrix();
      const Eigen::Matrix3d R_cand = pass.rotations[rf.right] * R_l_tilde.transpose();
      samples.push_back(Eigen::Quaterniond(R_cand).normalized());
    }
    return RobustMeanRotation(samples);
  };

  // Pass 1: if both lenses have verified IMU boresight, seed R_ext directly; otherwise solve
  // visual (+ single-lens IMU) first and recover R_ext for Pass 2.
  const bool have_dual_imu_rig =
      !rig_frames.empty() && imu.available && imu.verified[0] && imu.verified[1];
  std::vector<RotEdge> pass1_edges = base_edges;
  size_t rig_edge_count = 0;
  std::optional<Eigen::Matrix3d> R_ext;
  if (have_dual_imu_rig) {
    R_ext = OrthonormalizeSO3(imu.boresight[1] * imu.boresight[0].transpose());
    rig_edge_count = append_rig_edges(pass1_edges, *R_ext);
  }

  RotSolvePassOut pass = RunRotationAveragingPass(scene, n_images, core, pass1_edges, imu);
  int passes_run = 1;

  if (!rig_frames.empty()) {
    const auto est_R_ext = estimate_rig_rotation(pass);
    if (!have_dual_imu_rig && est_R_ext.has_value()) {
      // Pass 2: connect any zero-LR-covisibility frames via estimated visual Rig rotation.
      R_ext = est_R_ext;
      std::vector<RotEdge> pass2_edges = base_edges;
      rig_edge_count = append_rig_edges(pass2_edges, *R_ext);
      pass = RunRotationAveragingPass(scene, n_images, core, pass2_edges, imu);
      passes_run = 2;
    } else if (have_dual_imu_rig && est_R_ext.has_value() && R_ext.has_value()) {
      const double delta_deg = RotationAngleDeg((*est_R_ext) * R_ext->transpose());
      if (delta_deg <= 3.0) {
        R_ext = est_R_ext;
        if (delta_deg > 0.15) {
          std::vector<RotEdge> pass2_edges = base_edges;
          rig_edge_count = append_rig_edges(pass2_edges, *R_ext);
          pass = RunRotationAveragingPass(scene, n_images, core, pass2_edges, imu);
          passes_run = 2;
        }
      }
    }
  }

  result.rotations = std::move(pass.rotations);
  result.in_component = std::move(pass.in_component);
  result.root_image = pass.root_image;
  result.in_enh_rot_frame = pass.in_enh_rot_frame;
  result.rig_rotation = R_ext;

  // 5. Prune rotation-outlier visual pairs (> 10 deg, or < 30 inliers and > 5 deg).
  size_t kept_pairs = 0, pruned_pairs = 0;
  std::vector<double> kept_errors_deg;
  kept_errors_deg.reserve(pairs.size());
  for (size_t i = 0; i < pairs.size(); ++i) {
    const auto& p = pairs[i];
    if (p.inliers.size() < kMinPairInliers || p.a >= n_images || p.b >= n_images ||
        !result.in_component[p.a] || !result.in_component[p.b])
      continue;
    const Eigen::Matrix3d R_ba = p.relative.Rotation().toRotationMatrix();
    const double err_deg =
        RotationAngleDeg(result.rotations[p.b] * (R_ba * result.rotations[p.a]).transpose());
    const bool ok = (err_deg <= 10.0) && !(p.inliers.size() < 30 && err_deg > 5.0);
    if (ok) {
      result.clean_pair_mask[i] = 1;
      kept_errors_deg.push_back(err_deg);
      ++kept_pairs;
    } else {
      ++pruned_pairs;
    }
  }

  size_t core_count = 0;
  for (uint8_t c : core)
    core_count += c;
  result.report = {{"seconds", Seconds(started)},
                   {"core_images", core_count},
                   {"component_images", pass.component_size},
                   {"root_image", result.root_image},
                   {"in_enh_rot_frame", result.in_enh_rot_frame},
                   {"passes", passes_run},
                   {"visual_edges", visual_edge_count},
                   {"imu_edges", imu_edge_count},
                   {"rig_edges", rig_edge_count},
                   {"l1_iters", pass.l1_iters},
                   {"gm_iters", pass.gm_iters},
                   {"max_step_deg", pass.max_step_deg},
                   {"kept_pairs", kept_pairs},
                   {"pruned_pairs", pruned_pairs},
                   {"median_pair_err_deg",
                    kept_errors_deg.empty() ? 0.0 : Quantile(kept_errors_deg, 0.5)},
                   {"p90_pair_err_deg",
                    kept_errors_deg.empty() ? 0.0 : Quantile(kept_errors_deg, 0.9)}};
  Log("Global rotation averaging: " + std::to_string(pass.component_size) + "/" +
      std::to_string(n_images) + " images (enh=" + (result.in_enh_rot_frame ? "true" : "false") +
      "), kept " + std::to_string(kept_pairs) + ", pruned " + std::to_string(pruned_pairs) +
      " pairs, median " +
      std::to_string(kept_errors_deg.empty() ? 0.0 : Quantile(kept_errors_deg, 0.5)) + " deg in " +
      std::to_string(Seconds(started)) + " s");
  return result;
}

namespace {

// Analytical GLOMAP normalized bearing-ray residual:
//   r(C_i, X_k) = w * ( (X_k - C_i) / sqrt(||X_k - C_i||^2 + eps^2) - u_ik )
struct GlobalRayCost final : ceres::SizedCostFunction<3, 3, 3> {
  Eigen::Vector3d u;
  double weight;
  static constexpr double kEps2 = 1e-6;  // eps = 1e-3 m

  GlobalRayCost(const Eigen::Vector3d& world_ray, double w) : u(world_ray), weight(w) {}

  bool Evaluate(double const* const* parameters, double* residuals,
                double** jacobians) const override {
    const Eigen::Map<const Eigen::Vector3d> C(parameters[0]);
    const Eigen::Map<const Eigen::Vector3d> X(parameters[1]);
    const Eigen::Vector3d d = X - C;
    const double n2 = d.squaredNorm() + kEps2;
    const double inv_n = 1.0 / std::sqrt(n2);
    const Eigen::Vector3d d_hat = d * inv_n;
    Eigen::Map<Eigen::Vector3d> r(residuals);
    r = weight * (d_hat - u);
    if (jacobians) {
      const Eigen::Matrix3d J =
          (weight * inv_n) * (Eigen::Matrix3d::Identity() - d_hat * d_hat.transpose());
      if (jacobians[0]) {
        Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> jc(jacobians[0]);
        jc = -J;
      }
      if (jacobians[1]) {
        Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> jx(jacobians[1]);
        jx = J;
      }
    }
    return true;
  }
};

// Analytical 3D vector displacement prior: r = (C_b - C_a - delta) / sigma.
struct GlobalDispCost final : ceres::SizedCostFunction<3, 3, 3> {
  Eigen::Vector3d delta;
  double inv_sigma;
  GlobalDispCost(const Eigen::Vector3d& d, double sigma) : delta(d), inv_sigma(1.0 / sigma) {}

  bool Evaluate(double const* const* parameters, double* residuals,
                double** jacobians) const override {
    const Eigen::Map<const Eigen::Vector3d> Ca(parameters[0]);
    const Eigen::Map<const Eigen::Vector3d> Cb(parameters[1]);
    Eigen::Map<Eigen::Vector3d> r(residuals);
    r = ((Cb - Ca) - delta) * inv_sigma;
    if (jacobians) {
      if (jacobians[0]) {
        Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> ja(jacobians[0]);
        ja = -inv_sigma * Eigen::Matrix3d::Identity();
      }
      if (jacobians[1]) {
        Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> jb(jacobians[1]);
        jb = inv_sigma * Eigen::Matrix3d::Identity();
      }
    }
    return true;
  }
};

// Rotation-invariant scalar step-length prior: r = (||C_b - C_a|| - step) / sigma.
struct GlobalStepLenCost final : ceres::SizedCostFunction<1, 3, 3> {
  double step;
  double inv_sigma;
  GlobalStepLenCost(double s, double sigma) : step(s), inv_sigma(1.0 / sigma) {}

  bool Evaluate(double const* const* parameters, double* residuals,
                double** jacobians) const override {
    const Eigen::Map<const Eigen::Vector3d> Ca(parameters[0]);
    const Eigen::Map<const Eigen::Vector3d> Cb(parameters[1]);
    const Eigen::Vector3d d = Cb - Ca;
    const double len = std::sqrt(d.squaredNorm() + 1e-12);
    residuals[0] = (len - step) * inv_sigma;
    if (jacobians) {
      const Eigen::RowVector3d g = (d.transpose() / len) * inv_sigma;
      if (jacobians[0]) {
        Eigen::Map<Eigen::RowVector3d> ja(jacobians[0]);
        ja = -g;
      }
      if (jacobians[1]) {
        Eigen::Map<Eigen::RowVector3d> jb(jacobians[1]);
        jb = g;
      }
    }
    return true;
  }
};

// Analytical soft stereo Rig position prior: r = (R_r * (C_l - dt_true - C_r) - t_ext) / sigma.
struct GlobalRigPosCost final : ceres::SizedCostFunction<3, 3, 3, 3> {
  Eigen::Matrix3d R_r;
  Eigen::Vector3d dt_true;
  double inv_sigma;
  GlobalRigPosCost(const Eigen::Matrix3d& Rr, const Eigen::Vector3d& dt, double sigma)
      : R_r(Rr), dt_true(dt), inv_sigma(1.0 / sigma) {}

  bool Evaluate(double const* const* parameters, double* residuals,
                double** jacobians) const override {
    const Eigen::Map<const Eigen::Vector3d> Cl(parameters[0]);
    const Eigen::Map<const Eigen::Vector3d> Cr(parameters[1]);
    const Eigen::Map<const Eigen::Vector3d> text(parameters[2]);
    Eigen::Map<Eigen::Vector3d> r(residuals);
    r = (R_r * (Cl - dt_true - Cr) - text) * inv_sigma;
    if (jacobians) {
      if (jacobians[0]) {
        Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> jl(jacobians[0]);
        jl = R_r * inv_sigma;
      }
      if (jacobians[1]) {
        Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> jr(jacobians[1]);
        jr = -R_r * inv_sigma;
      }
      if (jacobians[2]) {
        Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> jt(jacobians[2]);
        jt = -inv_sigma * Eigen::Matrix3d::Identity();
      }
    }
    return true;
  }
};

// Linear factor for Step 2a IRLS: A_i * x_i + A_j * x_j + A_k * x_k = rhs (up to 3 3D blocks).
struct LinFactor3 {
  int vars[3] = {-1, -1, -1};
  Eigen::Matrix3d A[3];
  Eigen::Vector3d rhs = Eigen::Vector3d::Zero();
  double base_w = 1.0;  // weight^2 multiplier
  double huber_delta = 0.25;
  int n_vars = 0;
};

void SolveLinearIrls3D(int num_vars, const std::vector<LinFactor3>& factors, Eigen::VectorXd& x,
                       int irls_rounds) {
  if (num_vars <= 0 || factors.empty())
    return;
  const int dim = 3 * num_vars;
  if (x.size() != dim)
    x = Eigen::VectorXd::Zero(dim);

  // Build symbolic pattern once.
  std::vector<Eigen::Triplet<double>> pat;
  pat.reserve(size_t(num_vars) * 3 + factors.size() * 27);
  for (int v = 0; v < num_vars; ++v)
    for (int d = 0; d < 3; ++d)
      pat.emplace_back(3 * v + d, 3 * v + d, 1.0);
  for (const auto& f : factors) {
    for (int a = 0; a < f.n_vars; ++a) {
      if (f.vars[a] < 0)
        continue;
      for (int b = a; b < f.n_vars; ++b) {
        if (f.vars[b] < 0)
          continue;
        const int va = f.vars[a], vb = f.vars[b];
        for (int r = 0; r < 3; ++r)
          for (int c = 0; c < 3; ++c) {
            pat.emplace_back(3 * va + r, 3 * vb + c, 1.0);
            if (va != vb)
              pat.emplace_back(3 * vb + c, 3 * va + r, 1.0);
          }
      }
    }
  }
  Eigen::SparseMatrix<double> pattern(dim, dim);
  pattern.setFromTriplets(pat.begin(), pat.end());
  Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
  solver.analyzePattern(pattern);

  std::vector<Eigen::Triplet<double>> triplets;
  triplets.reserve(pat.size());
  for (int round = 0; round < irls_rounds; ++round) {
    triplets.clear();
    Eigen::VectorXd g = Eigen::VectorXd::Zero(dim);
    for (int v = 0; v < num_vars; ++v)
      for (int d = 0; d < 3; ++d)
        triplets.emplace_back(3 * v + d, 3 * v + d, 1e-6);
    for (const auto& f : factors) {
      double w = f.base_w;
      if (round > 0 && f.huber_delta > 0.0) {
        Eigen::Vector3d res = -f.rhs;
        for (int a = 0; a < f.n_vars; ++a)
          if (f.vars[a] >= 0)
            res.noalias() += f.A[a] * x.segment<3>(3 * f.vars[a]);
        const double rn = res.norm();
        if (rn > f.huber_delta)
          w *= (f.huber_delta / rn);
      }
      if (!(w > 1e-12))
        continue;
      for (int a = 0; a < f.n_vars; ++a) {
        const int va = f.vars[a];
        if (va < 0)
          continue;
        g.segment<3>(3 * va).noalias() += w * (f.A[a].transpose() * f.rhs);
        for (int b = a; b < f.n_vars; ++b) {
          const int vb = f.vars[b];
          if (vb < 0)
            continue;
          const Eigen::Matrix3d H_ab = w * (f.A[a].transpose() * f.A[b]);
          for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) {
              triplets.emplace_back(3 * va + r, 3 * vb + c, H_ab(r, c));
              if (va != vb)
                triplets.emplace_back(3 * vb + c, 3 * va + r, H_ab(r, c));
            }
        }
      }
    }
    Eigen::SparseMatrix<double> H(dim, dim);
    H.setFromTriplets(triplets.begin(), triplets.end());
    solver.factorize(H);
    if (solver.info() != Eigen::Success)
      break;
    const Eigen::VectorXd sol = solver.solve(g);
    if (solver.info() != Eigen::Success || !sol.allFinite())
      break;
    x = sol;
  }
}

bool FitRobustAlignment(const std::vector<Eigen::Vector3d>& src,
                        const std::vector<Eigen::Vector3d>& dst, bool allow_scale,
                        bool already_in_enh_rot, Eigen::Matrix3d& R_out, double& s_out,
                        Eigen::Vector3d& t_out) {
  const size_t n = src.size();
  if (n < 2 || dst.size() != n)
    return false;
  R_out = Eigen::Matrix3d::Identity();
  s_out = 1.0;
  t_out = Eigen::Vector3d::Zero();

  // Check if source points are nearly collinear when rotation is already anchored in ENH.
  if (already_in_enh_rot && !allow_scale) {
    Eigen::Vector3d mu = Eigen::Vector3d::Zero();
    for (const auto& p : src)
      mu += p;
    mu /= double(n);
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (const auto& p : src) {
      const Eigen::Vector3d d = p - mu;
      cov.noalias() += d * d.transpose();
    }
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(cov);
    const auto sv = svd.singularValues();
    if (sv[0] < 1e-6 || sv[1] < 0.05 * sv[0]) {
      for (int k = 0; k < 3; ++k) {
        std::vector<double> diff;
        diff.reserve(n);
        for (size_t i = 0; i < n; ++i)
          diff.push_back(dst[i][k] - src[i][k]);
        t_out[k] = Quantile(diff, 0.5);
      }
      return true;
    }
  }

  std::vector<double> weights(n, 1.0);
  for (int round = 0; round < 5; ++round) {
    double wsum = 0.0;
    Eigen::Vector3d mu_s = Eigen::Vector3d::Zero();
    Eigen::Vector3d mu_d = Eigen::Vector3d::Zero();
    for (size_t i = 0; i < n; ++i) {
      wsum += weights[i];
      mu_s += weights[i] * src[i];
      mu_d += weights[i] * dst[i];
    }
    if (!(wsum > 1e-12))
      return false;
    mu_s /= wsum;
    mu_d /= wsum;
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    double var_s = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const Eigen::Vector3d ds = src[i] - mu_s;
      const Eigen::Vector3d dd = dst[i] - mu_d;
      cov.noalias() += weights[i] * (dd * ds.transpose());
      var_s += weights[i] * ds.squaredNorm();
    }
    if (!(var_s > 1e-12))
      return false;
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(cov, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d U = svd.matrixU();
    const Eigen::Matrix3d& V = svd.matrixV();
    Eigen::Vector3d S_diag = Eigen::Vector3d::Ones();
    if ((U * V.transpose()).determinant() < 0.0) {
      U.col(2) = -U.col(2);
      S_diag[2] = -1.0;
    }
    R_out = U * V.transpose();
    if (allow_scale) {
      const double num = svd.singularValues().dot(S_diag);
      s_out = std::max(1e-6, num / var_s);
    } else {
      s_out = 1.0;
    }
    t_out = mu_d - s_out * (R_out * mu_s);

    std::vector<double> errs(n);
    for (size_t i = 0; i < n; ++i)
      errs[i] = (s_out * (R_out * src[i]) + t_out - dst[i]).norm();
    const double delta = std::max(0.20, 1.5 * Quantile(errs, 0.5));
    for (size_t i = 0; i < n; ++i)
      weights[i] = (errs[i] <= delta) ? 1.0 : (delta / errs[i]);
  }
  return R_out.allFinite() && std::isfinite(s_out) && t_out.allFinite();
}

}  // namespace

GlobalPositionResult SolveGlobalPositions(const Scene& scene, const Reconstruction& model,
                                          const std::vector<Pair>& clean_pairs, const Tracks& graph,
                                          const std::vector<Eigen::Vector3d>& navigation,
                                          const ImuPriorContext& imu,
                                          const std::vector<RigFrame>& rig_frames,
                                          GlobalRotationResult& rot, int workers) {
  const auto started = Clock::now();
  const size_t n_images = scene.images.size();
  GlobalPositionResult result;
  result.centers.assign(n_images, Eigen::Vector3d::Zero());
  result.valid.assign(n_images, 0);

  std::vector<uint32_t> comp_nodes;
  comp_nodes.reserve(n_images);
  for (uint32_t i = 0; i < n_images; ++i)
    if (i < rot.in_component.size() && rot.in_component[i])
      comp_nodes.push_back(i);
  if (comp_nodes.size() < 2) {
    for (uint32_t id : comp_nodes)
      result.valid[id] = 1;
    result.report = {{"seconds", Seconds(started)}, {"component_images", comp_nodes.size()}};
    return result;
  }

  size_t nav_valid_count = 0;
  if (navigation.size() == n_images) {
    for (uint32_t id : comp_nodes)
      if (navigation[id].allFinite())
        ++nav_valid_count;
  }
  const bool has_nav = (nav_valid_count >= 2);
  const std::array<bool, 2> lens_imu = {
      imu.available && imu.verified[0] && imu.body_rotation.size() == n_images,
      imu.available && imu.verified[1] && imu.body_rotation.size() == n_images};

  // Variable indexing: root_image is fixed at 0; other component nodes occupy 0..num_cam_vars-1;
  // optional t_ext occupies var_idx = num_cam_vars when >= 4 RigFrames lie inside component.
  const uint32_t root = rot.root_image;
  std::vector<int> cam_var(n_images, -1);
  int num_cam_vars = 0;
  for (uint32_t id : comp_nodes)
    if (id != root)
      cam_var[id] = num_cam_vars++;

  struct ActiveRig {
    uint32_t l, r;
    Eigen::Vector3d dt_true;  // in Stage-1 frame
  };
  std::vector<ActiveRig> active_rigs;
  for (const auto& rf : rig_frames) {
    if (rf.left >= n_images || rf.right >= n_images || !rot.in_component[rf.left] ||
        !rot.in_component[rf.right])
      continue;
    Eigen::Vector3d dt_true = Eigen::Vector3d::Zero();
    if (!rf.synchronous) {
      if (!rot.in_enh_rot_frame || !lens_imu[0] || !imu.body_rotation[rf.left].coeffs().allFinite())
        continue;
      const Eigen::Vector3d dt_cam_l =
          imu.boresight[0] * (imu.body_rotation[rf.left].conjugate() * rf.delta_translation);
      dt_true = rot.rotations[rf.left].transpose() * dt_cam_l;
    }
    if (dt_true.allFinite())
      active_rigs.push_back({rf.left, rf.right, dt_true});
  }
  const bool use_rig = (active_rigs.size() >= 4);
  const int rig_var = use_rig ? num_cam_vars : -1;
  const int total_lin_vars = num_cam_vars + (use_rig ? 1 : 0);

  // Build per-lens consecutive metric edges (drift-free body vector for verified IMU lenses;
  // rotation-invariant scalar step / stationary zero-disp for unverified lenses).
  struct BodyDispEdge {
    uint32_t a, b;
    Eigen::Vector3d delta_true;  // C_b - C_a in Stage-1 ENH frame
  };
  struct StepEdge {
    uint32_t a, b;
    double step_m;
  };
  std::vector<BodyDispEdge> body_disp_edges;
  std::vector<StepEdge> scalar_step_edges;
  std::vector<std::pair<uint32_t, uint32_t>> stationary_edges;
  std::vector<std::pair<uint32_t, uint32_t>> unverified_consec;

  if (has_nav) {
    std::array<std::vector<std::pair<double, uint32_t>>, 2> by_lens;
    for (uint32_t id : comp_nodes) {
      const uint32_t cid = scene.images[id].camera;
      if (cid < 2 && navigation[id].allFinite())
        by_lens[cid].emplace_back(ExposureTime(scene.images[id]), id);
    }
    for (uint32_t cid = 0; cid < 2; ++cid) {
      auto& seq = by_lens[cid];
      std::sort(seq.begin(), seq.end());
      for (size_t i = 1; i < seq.size(); ++i) {
        const double dt = seq[i].first - seq[i - 1].first;
        if (!(dt > 0.0) || dt > 5.0)
          continue;
        const uint32_t a = seq[i - 1].second, b = seq[i].second;
        const Eigen::Vector3d d_nav = navigation[b] - navigation[a];
        const double step = d_nav.norm();
        if (!d_nav.allFinite() || step > 8.0)
          continue;
        if (rot.in_enh_rot_frame && lens_imu[cid] && imu.body_rotation[a].coeffs().allFinite()) {
          const Eigen::Vector3d d_cam = imu.boresight[cid] * (imu.body_rotation[a].conjugate() * d_nav);
          const Eigen::Vector3d d_true = rot.rotations[a].transpose() * d_cam;
          if (d_true.allFinite())
            body_disp_edges.push_back({a, b, d_true});
        } else {
          unverified_consec.emplace_back(a, b);
          if (step >= 0.05)
            scalar_step_edges.push_back({a, b, step});
          else if (step < 0.02)
            stationary_edges.emplace_back(a, b);
        }
      }
    }
  }

  // Helper: unit baseline direction d_ab = (-R_b^T * t_ba).normalized() in Stage-1 frame.
  auto pair_dir_ab = [&](const Pair& p, Eigen::Vector3d& d_ab) -> bool {
    const Eigen::Vector3d t_ba = p.relative.Translation();
    const double n = t_ba.norm();
    if (!(n > 1e-9) || !t_ba.allFinite())
      return false;
    d_ab = -(rot.rotations[p.b].transpose() * (t_ba / n));
    const double dn = d_ab.norm();
    if (!(dn > 1e-9) || !d_ab.allFinite())
      return false;
    d_ab /= dn;
    return true;
  };

  // --- Step 2a: Coordinate-frame-consistent 3-path linear/IRLS pre-initialization ---
  std::string init_path = "path3_visual";
  std::vector<Eigen::Vector3d> C_init(n_images, Eigen::Vector3d::Zero());
  Eigen::Vector3d t_ext_init = Eigen::Vector3d::Zero();
  uint32_t scale_pair_a = root;
  uint32_t scale_pair_b = (comp_nodes[0] == root ? comp_nodes[1] : comp_nodes[0]);
  {
    // Pick best-parallax high-inlier clean pair for non-metric scale gauge if needed.
    size_t best_inliers = 0;
    double best_angle = 0.0;
    for (const auto& p : clean_pairs) {
      if (p.a >= n_images || p.b >= n_images || !rot.in_component[p.a] || !rot.in_component[p.b])
        continue;
      if (p.angle >= 3.0 && p.inliers.size() > best_inliers) {
        best_inliers = p.inliers.size();
        best_angle = p.angle;
        scale_pair_a = p.a;
        scale_pair_b = p.b;
      } else if (best_inliers == 0 && p.angle > best_angle) {
        best_angle = p.angle;
        scale_pair_a = p.a;
        scale_pair_b = p.b;
      }
    }
  }

  auto run_path3_visual = [&](bool scale_to_nav) {
    C_init.assign(n_images, Eigen::Vector3d::Zero());
    t_ext_init.setZero();
    std::vector<size_t> pair_order;
    pair_order.reserve(clean_pairs.size());
    for (size_t i = 0; i < clean_pairs.size(); ++i) {
      const auto& p = clean_pairs[i];
      if (p.a < n_images && p.b < n_images && rot.in_component[p.a] && rot.in_component[p.b])
        pair_order.push_back(i);
    }
    std::sort(pair_order.begin(), pair_order.end(), [&](size_t ia, size_t ib) {
      const auto& a = clean_pairs[ia];
      const auto& b = clean_pairs[ib];
      const bool ga = a.angle >= 1.5, gb = b.angle >= 1.5;
      if (ga != gb)
        return ga > gb;
      if (a.inliers.size() != b.inliers.size())
        return a.inliers.size() > b.inliers.size();
      return ia < ib;
    });
    Dsu dsu(n_images);
    std::vector<std::vector<std::pair<uint32_t, Eigen::Vector3d>>> tree(n_images);
    for (size_t idx : pair_order) {
      const auto& p = clean_pairs[idx];
      if (!dsu.Unite(int(p.a), int(p.b)))
        continue;
      Eigen::Vector3d d_ab = Eigen::Vector3d::Zero();
      if (p.angle >= 0.5)
        pair_dir_ab(p, d_ab);
      tree[p.a].emplace_back(p.b, d_ab);
      tree[p.b].emplace_back(p.a, -d_ab);
    }
    if (use_rig) {
      for (const auto& ar : active_rigs) {
        if (dsu.Unite(int(ar.l), int(ar.r))) {
          tree[ar.l].emplace_back(ar.r, Eigen::Vector3d::Zero());
          tree[ar.r].emplace_back(ar.l, Eigen::Vector3d::Zero());
        }
      }
    }
    std::vector<uint8_t> vis(n_images, 0);
    std::queue<uint32_t> q;
    vis[root] = 1;
    q.push(root);
    while (!q.empty()) {
      const uint32_t u = q.front();
      q.pop();
      for (const auto& [v, step_dir] : tree[u]) {
        if (vis[v])
          continue;
        C_init[v] = C_init[u] + step_dir;
        vis[v] = 1;
        q.push(v);
      }
    }
    // 2 rounds of direction-projected smoothing (preserves forward progression while closing loops).
    const Eigen::Matrix3d I3 = Eigen::Matrix3d::Identity();
    for (int round = 0; round < 2; ++round) {
      std::vector<LinFactor3> factors;
      factors.reserve(clean_pairs.size() * 2 + active_rigs.size());
      for (const auto& p : clean_pairs) {
        if (p.a >= n_images || p.b >= n_images || !rot.in_component[p.a] || !rot.in_component[p.b])
          continue;
        Eigen::Vector3d d_ab;
        if (!pair_dir_ab(p, d_ab) || p.angle < 1.0)
          continue;
        const double proj = std::clamp((C_init[p.b] - C_init[p.a]).dot(d_ab), 0.15, 5.0);
        LinFactor3 f;
        f.vars[0] = cam_var[p.a];
        f.A[0] = -I3;
        f.vars[1] = cam_var[p.b];
        f.A[1] = I3;
        f.rhs = proj * d_ab;
        const double w = std::min(std::sqrt(double(p.inliers.size())), 15.0) * 0.2;
        f.base_w = w * w;
        f.huber_delta = 0.5;
        f.n_vars = 2;
        factors.push_back(f);
      }
      if (use_rig) {
        for (const auto& ar : active_rigs) {
          LinFactor3 f;
          f.vars[0] = cam_var[ar.l];
          f.A[0] = rot.rotations[ar.r];
          f.vars[1] = cam_var[ar.r];
          f.A[1] = -rot.rotations[ar.r];
          f.vars[2] = rig_var;
          f.A[2] = -I3;
          f.rhs = Eigen::Vector3d::Zero();
          f.base_w = 100.0;
          f.huber_delta = 0.2;
          f.n_vars = 3;
          factors.push_back(f);
        }
      }
      Eigen::VectorXd x = Eigen::VectorXd::Zero(3 * total_lin_vars);
      for (uint32_t id : comp_nodes)
        if (cam_var[id] >= 0)
          x.segment<3>(3 * cam_var[id]) = C_init[id];
      if (use_rig)
        x.segment<3>(3 * rig_var) = t_ext_init;
      SolveLinearIrls3D(total_lin_vars, factors, x, 2);
      for (uint32_t id : comp_nodes)
        if (cam_var[id] >= 0)
          C_init[id] = x.segment<3>(3 * cam_var[id]);
      if (use_rig)
        t_ext_init = x.segment<3>(3 * rig_var);
    }
    const double base_len = (C_init[scale_pair_b] - C_init[scale_pair_a]).norm();
    double target_len = 1.0;
    if (scale_to_nav && navigation[scale_pair_a].allFinite() &&
        navigation[scale_pair_b].allFinite()) {
      const double nav_bl = (navigation[scale_pair_b] - navigation[scale_pair_a]).norm();
      if (nav_bl >= 0.05)
        target_len = nav_bl;
    }
    if (base_len > 1e-6) {
      const double s = target_len / base_len;
      for (uint32_t id : comp_nodes)
        C_init[id] *= s;
      t_ext_init *= s;
    }
  };

  if (has_nav) {
    init_path = rot.in_enh_rot_frame ? "path1_enh_metric" : "path2_visual_metric";
    std::vector<LinFactor3> factors;
    factors.reserve(body_disp_edges.size() + clean_pairs.size() * 2 + active_rigs.size() +
                    stationary_edges.size());
    const Eigen::Matrix3d I3 = Eigen::Matrix3d::Identity();

    auto add_disp_factor = [&](uint32_t a, uint32_t b, const Eigen::Vector3d& delta, double sigma,
                               double huber) {
      LinFactor3 f;
      f.vars[0] = cam_var[a];
      f.A[0] = -I3;
      f.vars[1] = cam_var[b];
      f.A[1] = I3;
      f.rhs = delta;
      f.base_w = 1.0 / (sigma * sigma);
      f.huber_delta = huber;
      f.n_vars = 2;
      factors.push_back(f);
    };

    size_t nonzero_scale_edges = 0;

    // 1. Drift-free verified IMU vector displacements (Path 1).
    for (const auto& e : body_disp_edges) {
      add_disp_factor(e.a, e.b, e.delta_true, 0.03, 0.10);
      if (e.delta_true.norm() >= 0.05)
        ++nonzero_scale_edges;
    }

    // 2. Rotation-invariant stationary zero-displacement edges (Path 1 unverified + Path 2).
    for (const auto& [a, b] : stationary_edges)
      add_disp_factor(a, b, Eigen::Vector3d::Zero(), 0.02, 0.10);

    // 3. Soft Rig edges: R_r * C_l - R_r * C_r - t_ext = R_r * dt_true (linear in C, t_ext!).
    if (use_rig) {
      for (const auto& ar : active_rigs) {
        LinFactor3 f;
        f.vars[0] = cam_var[ar.l];
        f.A[0] = rot.rotations[ar.r];
        f.vars[1] = cam_var[ar.r];
        f.A[1] = -rot.rotations[ar.r];
        f.vars[2] = rig_var;
        f.A[2] = -I3;
        f.rhs = rot.rotations[ar.r] * ar.dt_true;
        f.base_w = 1.0 / (0.03 * 0.03);
        f.huber_delta = 0.10;
        f.n_vars = 3;
        factors.push_back(f);
      }
    }

    // 4. Nav-scaled visual direction edges (strictly in Stage-1 frame!) + loop orth-projection.
    for (const auto& p : clean_pairs) {
      if (p.a >= n_images || p.b >= n_images || !rot.in_component[p.a] || !rot.in_component[p.b])
        continue;
      Eigen::Vector3d d_ab;
      if (!pair_dir_ab(p, d_ab))
        continue;
      const bool need_scaled =
          !rot.in_enh_rot_frame || !lens_imu[scene.images[p.a].camera] ||
          !lens_imu[scene.images[p.b].camera];
      if (need_scaled && navigation[p.a].allFinite() && navigation[p.b].allFinite()) {
        const double dt = std::abs(ExposureTime(scene.images[p.b]) - ExposureTime(scene.images[p.a]));
        const double s_ab = (navigation[p.b] - navigation[p.a]).norm();
        if (dt <= 5.0 && s_ab >= 0.05 && s_ab <= 8.0) {
          if (p.angle >= 1.5) {
            add_disp_factor(p.a, p.b, s_ab * d_ab, 0.06, 0.25);
            ++nonzero_scale_edges;
          } else if (p.angle >= 0.3) {
            add_disp_factor(p.a, p.b, s_ab * d_ab, 0.25, 0.50);
            ++nonzero_scale_edges;
          }
        }
      }
      if (p.angle >= 1.5 && p.inliers.size() >= 20) {
        const double dt_pair =
            std::abs(ExposureTime(scene.images[p.b]) - ExposureTime(scene.images[p.a]));
        const bool same_lens = (scene.images[p.a].camera == scene.images[p.b].camera);
        // In Path 1, consecutive same-lens pairs already have exact drift-free metric vector
        // displacements; adding dense homogeneous P_orth = I - d*d^T across 20+ neighbors per
        // camera shrinks scale toward 0. Restrict P_orth in Path 1 to loop closures (dt > 5 s)
        // and cross-lens links with bounded weight so true metric scale is strictly preserved.
        if (!rot.in_enh_rot_frame || !same_lens || dt_pair > 5.0) {
          const Eigen::Matrix3d P_orth = I3 - d_ab * d_ab.transpose();
          LinFactor3 f;
          f.vars[0] = cam_var[p.a];
          f.A[0] = -P_orth;
          f.vars[1] = cam_var[p.b];
          f.A[1] = P_orth;
          f.rhs = Eigen::Vector3d::Zero();
          const double w_vis = std::min(std::sqrt(double(p.inliers.size())), 10.0) * 0.2;
          f.base_w = w_vis * w_vis;
          f.huber_delta = 0.25;
          f.n_vars = 2;
          factors.push_back(f);
        }
      }
    }

    // 5. Weak continuity safeguard on unverified consecutive frames (handles pure-rotation
    //    turns or low-parallax transitions without distorting metric scale).
    for (const auto& [a, b] : unverified_consec) {
      const double step = (navigation[b] - navigation[a]).norm();
      const double weak_sigma = std::max(0.5, 2.0 * step);
      add_disp_factor(a, b, Eigen::Vector3d::Zero(), weak_sigma, 0.0);
    }

    bool collapsed = (nonzero_scale_edges == 0);
    if (!collapsed) {
      Eigen::VectorXd x = Eigen::VectorXd::Zero(3 * total_lin_vars);
      SolveLinearIrls3D(total_lin_vars, factors, x, 3);
      double max_dist = 0.0;
      for (uint32_t id : comp_nodes)
        if (cam_var[id] >= 0) {
          C_init[id] = x.segment<3>(3 * cam_var[id]);
          max_dist = std::max(max_dist, C_init[id].norm());
        }
      if (use_rig)
        t_ext_init = x.segment<3>(3 * rig_var);
      if (!(max_dist > 1e-3))
        collapsed = true;
    }
    if (collapsed) {
      // Degenerate low-step/no-IMU regime: fall back to visual MST + direction propagation so
      // Step 2b starts with a non-collapsed camera constellation rather than all zeros.
      init_path = "path3_visual_fallback";
      run_path3_visual(true);
    }
  } else {
    run_path3_visual(false);
  }

  // --- Step 2b: Deduplicate tracks, coverage-first subsample, triangulate, joint Ceres solve ---
  struct SampledObs {
    uint32_t image;
    Eigen::Vector3d cam_ray;
    Eigen::Vector3d world_ray;
  };
  struct SampledTrack {
    std::vector<SampledObs> obs;
    Eigen::Vector3d xyz = Eigen::Vector3d::Zero();
    bool valid = false;
  };

  // Deduplicate same-image observations in every track and filter to component images.
  struct TrackCand {
    size_t orig_idx;
    int score;
    std::vector<Observation> obs;
  };
  std::vector<TrackCand> cands;
  cands.reserve(graph.tracks.size());
  for (size_t ti = 0; ti < graph.tracks.size(); ++ti) {
    const auto& tr = graph.tracks[ti];
    if (tr.size() < 2)
      continue;
    std::vector<Observation> dedup;
    dedup.reserve(tr.size());
    uint32_t min_im = UINT32_MAX, max_im = 0;
    for (const auto& o : tr) {
      if (o.image >= n_images || !rot.in_component[o.image])
        continue;
      if (o.feature >= model.images[o.image].pixels.size())
        continue;
      bool seen = false;
      for (const auto& prev : dedup)
        if (prev.image == o.image) {
          seen = true;
          break;
        }
      if (seen)
        continue;
      dedup.push_back(o);
      min_im = std::min(min_im, o.image);
      max_im = std::max(max_im, o.image);
    }
    if (dedup.size() < 2)
      continue;
    const int len = int(dedup.size());
    const int span = int(max_im - min_im);
    // Prefer multi-view tracks of moderate-to-strong length (3..16) with wide frame span; very
    // long tracks (>20) are often distant skyline points and saturate per-image coverage counters.
    const int eff_len = (len <= 16) ? len : std::max(4, 24 - len / 4);
    const int score =
        (len >= 3 ? 1000000 : 0) + eff_len * 10000 + std::min(span, 10000);
    cands.push_back({ti, score, std::move(dedup)});
  }
  std::sort(cands.begin(), cands.end(), [](const TrackCand& a, const TrackCand& b) {
    return a.score != b.score ? a.score > b.score : a.orig_idx < b.orig_idx;
  });

  constexpr int kMaxTracksPerImg = 180;
  constexpr int kMinCoverPerImg = 48;
  constexpr size_t kMaxTotalTracks = 80000;
  std::vector<int> img_cov(n_images, 0);
  std::vector<uint8_t> picked_mask(cands.size(), 0);
  std::vector<size_t> picked_cands;
  picked_cands.reserve(std::min(cands.size(), kMaxTotalTracks));
  // 3-tier coverage-first subsampling:
  //   Pass 0: multi-view tracks guaranteeing >= 48 coverage floor across all sparse regions first.
  //   Pass 1: 2-view tracks filling any image still below the 48 coverage floor.
  //   Pass 2: remaining multi-view tracks densifying images up to 180 within the 80k track budget.
  for (int pass = 0; pass < 3; ++pass) {
    const bool want_multi = (pass != 1);
    const int limit = (pass == 2) ? kMaxTracksPerImg : kMinCoverPerImg;
    for (size_t ci = 0; ci < cands.size() && picked_cands.size() < kMaxTotalTracks; ++ci) {
      if (picked_mask[ci])
        continue;
      const auto& tr = cands[ci].obs;
      const bool is_multi = (tr.size() >= 3);
      if (is_multi != want_multi)
        continue;
      bool needed = false;
      for (const auto& o : tr)
        if (img_cov[o.image] < limit) {
          needed = true;
          break;
        }
      if (!needed)
        continue;
      picked_mask[ci] = 1;
      picked_cands.push_back(ci);
      for (const auto& o : tr)
        ++img_cov[o.image];
    }
  }

  // Prepare temporary Pose array from (R_i, C_init[i]) and triangulate sampled tracks in parallel.
  std::vector<Pose> init_poses(n_images);
  for (uint32_t id : comp_nodes)
    init_poses[id].Set(Eigen::Quaterniond(rot.rotations[id]).normalized(),
                       -(rot.rotations[id] * C_init[id]));

  std::vector<SampledTrack> sampled(picked_cands.size());
  const double cos_min_parallax = std::cos(0.5 * Pi / 180.0);
  const double cos_init_gate = std::cos(20.0 * Pi / 180.0);
  ParallelFor(picked_cands.size(), workers, 64, [&](size_t idx) {
    const auto& tr = cands[picked_cands[idx]].obs;
    auto& st = sampled[idx];
    st.obs.reserve(tr.size());
    for (const auto& o : tr) {
      const auto& im = model.images[o.image];
      const Eigen::Vector3d ra = model.cameras[im.camera].Ray(im.pixels[o.feature]).normalized();
      const Eigen::Vector3d uw = (rot.rotations[o.image].transpose() * ra).normalized();
      if (ra.allFinite() && uw.allFinite())
        st.obs.push_back({o.image, ra, uw});
    }
    if (st.obs.size() < 2)
      return;
    // Choose best-parallax pair (subsampling indices if track is huge).
    const size_t step = std::max<size_t>(1, st.obs.size() / 16);
    double best_cos = 1.0;
    size_t bi = 0, bj = 0;
    double max_bl = 0.0;
    for (size_t i = 0; i < st.obs.size(); i += step) {
      for (size_t j = i + step; j < st.obs.size(); j += step) {
        const double bl = (C_init[st.obs[i].image] - C_init[st.obs[j].image]).norm();
        if (bl <= 1e-4)
          continue;
        max_bl = std::max(max_bl, bl);
        const double c = st.obs[i].world_ray.dot(st.obs[j].world_ray);
        if (c < best_cos) {
          best_cos = c;
          bi = i;
          bj = j;
        }
      }
    }
    if (best_cos > cos_min_parallax)
      return;
    Eigen::Vector3d X;
    if (!Triangulate(init_poses[st.obs[bi].image], init_poses[st.obs[bj].image],
                     st.obs[bi].cam_ray, st.obs[bj].cam_ray, X))
      return;
    const double max_dist = std::max(500.0, 200.0 * max_bl);
    int good_obs = 0;
    for (const auto& o : st.obs) {
      const Eigen::Vector3d d = X - C_init[o.image];
      const double dist = d.norm();
      if (dist > 1e-3 && dist < max_dist && (d / dist).dot(o.world_ray) >= cos_init_gate)
        ++good_obs;
    }
    if (good_obs >= 2) {
      st.xyz = X;
      st.valid = true;
    }
  });

  // Compact valid triangulated tracks.
  std::vector<SampledTrack> active_tracks;
  active_tracks.reserve(sampled.size());
  for (auto& st : sampled)
    if (st.valid)
      active_tracks.push_back(std::move(st));

  std::vector<Eigen::Vector3d> C_opt = C_init;
  Eigen::Vector3d t_ext_opt = t_ext_init;
  size_t metric_priors_active = 0;
  int pass1_iters = 0, pass2_iters = 0;

  if (!active_tracks.empty()) {
    constexpr double kRaySigma = 0.005;  // ~0.29 deg physical ray noise scale
    constexpr double kRayWeight = 1.0 / kRaySigma;

    auto run_ceres_positioning = [&](bool pass2) -> int {
      ceres::Problem problem;
      auto ordering = std::make_shared<ceres::ParameterBlockOrdering>();
      for (uint32_t id : comp_nodes) {
        problem.AddParameterBlock(C_opt[id].data(), 3);
        ordering->AddElementToGroup(C_opt[id].data(), 1);
      }
      problem.SetParameterBlockConstant(C_opt[root].data());
      if (use_rig) {
        problem.AddParameterBlock(t_ext_opt.data(), 3);
        ordering->AddElementToGroup(t_ext_opt.data(), 1);
      }

      ceres::LossFunction* ray_loss = nullptr;
      size_t added_rays = 0;
      for (auto& st : active_tracks) {
        if (st.obs.size() < 2)
          continue;
        if (!ray_loss) {
          ray_loss = pass2 ? static_cast<ceres::LossFunction*>(new ceres::CauchyLoss(0.03 / kRaySigma))
                           : static_cast<ceres::LossFunction*>(new ceres::HuberLoss(0.10 / kRaySigma));
        }
        problem.AddParameterBlock(st.xyz.data(), 3);
        ordering->AddElementToGroup(st.xyz.data(), 0);
        for (const auto& o : st.obs) {
          problem.AddResidualBlock(new GlobalRayCost(o.world_ray, kRayWeight), ray_loss,
                                   C_opt[o.image].data(), st.xyz.data());
          ++added_rays;
        }
      }
      if (added_rays == 0)
        return 0;

      // Metric priors (when nav non-empty) or unit baseline gauge (pure visual).
      // Pass 1 uses HuberLoss so large initial deviations still pull back to metric scale cleanly;
      // Pass 2 uses redescending CauchyLoss so isolated 20-60 cm POS glitches drop cleanly out.
      size_t m_count = 0;
      if (has_nav) {
        ceres::LossFunction* body_loss =
            pass2 ? static_cast<ceres::LossFunction*>(new ceres::CauchyLoss(4.0))
                  : static_cast<ceres::LossFunction*>(new ceres::HuberLoss(4.0));
        ceres::LossFunction* step_loss =
            pass2 ? static_cast<ceres::LossFunction*>(new ceres::CauchyLoss(3.3))
                  : static_cast<ceres::LossFunction*>(new ceres::HuberLoss(3.3));
        ceres::LossFunction* stat_loss = new ceres::HuberLoss(2.5);
        for (const auto& e : body_disp_edges) {
          problem.AddResidualBlock(new GlobalDispCost(e.delta_true, 0.02), body_loss,
                                   C_opt[e.a].data(), C_opt[e.b].data());
          ++m_count;
        }
        for (const auto& e : scalar_step_edges) {
          problem.AddResidualBlock(new GlobalStepLenCost(e.step_m, 0.03), step_loss,
                                   C_opt[e.a].data(), C_opt[e.b].data());
          ++m_count;
        }
        for (const auto& [a, b] : stationary_edges) {
          problem.AddResidualBlock(new GlobalDispCost(Eigen::Vector3d::Zero(), 0.015), stat_loss,
                                   C_opt[a].data(), C_opt[b].data());
        }
        if (body_disp_edges.empty())
          delete body_loss;
        if (scalar_step_edges.empty())
          delete step_loss;
        if (stationary_edges.empty())
          delete stat_loss;
      }
      // Whenever no metric displacement/step priors were added (pure visual OR degenerate low-step
      // nav without verified IMU), lock a baseline scale gauge so GlobalRayCost + stationary edges
      // cannot collapse all cameras toward the pinned root.
      if (m_count == 0) {
        double gauge_len = 1.0;
        if (has_nav && navigation[scale_pair_a].allFinite() &&
            navigation[scale_pair_b].allFinite()) {
          const double nav_bl = (navigation[scale_pair_b] - navigation[scale_pair_a]).norm();
          if (nav_bl >= 0.05)
            gauge_len = nav_bl;
        }
        problem.AddResidualBlock(new GlobalStepLenCost(gauge_len, 1e-3), nullptr,
                                 C_opt[scale_pair_a].data(), C_opt[scale_pair_b].data());
      }
      if (use_rig) {
        for (const auto& ar : active_rigs) {
          problem.AddResidualBlock(new GlobalRigPosCost(rot.rotations[ar.r], ar.dt_true, 0.02),
                                   new ceres::HuberLoss(2.5), C_opt[ar.l].data(),
                                   C_opt[ar.r].data(), t_ext_opt.data());
        }
      }
      metric_priors_active = m_count;

      ceres::Solver::Options opt;
      opt.num_threads =
          std::clamp(workers, 1, std::max(1, int(std::thread::hardware_concurrency())));
      opt.max_num_iterations = pass2 ? 50 : 30;
      opt.function_tolerance = pass2 ? 1e-5 : 1e-4;
      opt.parameter_tolerance = 0.0;
      opt.logging_type = ceres::SILENT;
      opt.linear_solver_ordering = ordering;
      opt.sparse_linear_algebra_library_type = ceres::EIGEN_SPARSE;

      const size_t schur_cols = comp_nodes.size() * 3 + (use_rig ? 3 : 0);
      bool use_cuda_dense = false;
      if (comp_nodes.size() >= 64 && schur_cols <= 12000) {
        DeviceMemoryInfo mem;
        const size_t dense_bytes = size_t(12) * schur_cols * schur_cols;
        if (TryQueryDeviceMemory(mem) && mem.free_bytes >= 2 * dense_bytes + (size_t(512) << 20))
          use_cuda_dense = true;
      }
      if (use_cuda_dense) {
        opt.linear_solver_type = ceres::DENSE_SCHUR;
        opt.dense_linear_algebra_library_type = ceres::CUDA;
        opt.use_mixed_precision_solves = (schur_cols > 6000);
      } else if (comp_nodes.size() >= 64) {
        opt.linear_solver_type = ceres::ITERATIVE_SCHUR;
        opt.preconditioner_type = ceres::SCHUR_JACOBI;
        opt.use_explicit_schur_complement = true;
        opt.max_linear_solver_iterations = std::clamp(int(comp_nodes.size() / 2), 500, 1500);
      } else {
        opt.linear_solver_type = ceres::DENSE_SCHUR;
      }

      ceres::Solver::Summary summary;
      ceres::Solve(opt, &problem, &summary);
      if (!summary.IsSolutionUsable() && use_cuda_dense) {
        opt.linear_solver_type = ceres::ITERATIVE_SCHUR;
        opt.preconditioner_type = ceres::SCHUR_JACOBI;
        opt.use_explicit_schur_complement = true;
        opt.use_mixed_precision_solves = false;
        ceres::Solve(opt, &problem, &summary);
      }
      return int(summary.iterations.size());
    };

    pass1_iters = run_ceres_positioning(false);

    // Prune ray observations > 10 deg before Pass 2 sharpening.
    const double cos_prune = std::cos(10.0 * Pi / 180.0);
    for (auto& st : active_tracks) {
      std::vector<SampledObs> kept;
      kept.reserve(st.obs.size());
      for (const auto& o : st.obs) {
        const Eigen::Vector3d d = st.xyz - C_opt[o.image];
        const double dn = d.norm();
        if (dn > 1e-4 && (d / dn).dot(o.world_ray) >= cos_prune)
          kept.push_back(o);
      }
      st.obs = std::move(kept);
    }

    pass2_iters = run_ceres_positioning(true);
  }

  for (uint32_t id : comp_nodes) {
    result.centers[id] = C_opt[id];
    result.valid[id] = C_opt[id].allFinite() ? 1 : 0;
  }
  result.rig_translation = t_ext_opt;

  // --- Step 2c: Robust SE(3) (or Sim(3) if zero metric priors) alignment to ENH navigation ---
  double align_scale = 1.0;
  double align_median_m = 0.0;
  if (has_nav) {
    std::vector<Eigen::Vector3d> src, dst;
    src.reserve(comp_nodes.size());
    dst.reserve(comp_nodes.size());
    for (uint32_t id : comp_nodes) {
      if (result.valid[id] && navigation[id].allFinite()) {
        src.push_back(result.centers[id]);
        dst.push_back(navigation[id]);
      }
    }
    Eigen::Matrix3d R_align = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_align = Eigen::Vector3d::Zero();
    const bool allow_scale = (metric_priors_active == 0);
    if (FitRobustAlignment(src, dst, allow_scale, rot.in_enh_rot_frame, R_align, align_scale,
                           t_align)) {
      for (uint32_t id : comp_nodes) {
        result.centers[id] = align_scale * (R_align * result.centers[id]) + t_align;
        rot.rotations[id] = OrthonormalizeSO3(rot.rotations[id] * R_align.transpose());
      }
      result.rig_translation *= align_scale;
      result.aligned_to_nav = true;
      rot.in_enh_rot_frame = true;
      std::vector<double> errs;
      errs.reserve(src.size());
      for (size_t i = 0; i < src.size(); ++i)
        errs.push_back((align_scale * (R_align * src[i]) + t_align - dst[i]).norm());
      align_median_m = errs.empty() ? 0.0 : Quantile(errs, 0.5);
    }
  }

  result.report = {{"seconds", Seconds(started)},
                   {"init_path", init_path},
                   {"component_images", comp_nodes.size()},
                   {"sampled_tracks", picked_cands.size()},
                   {"triangulated_tracks", active_tracks.size()},
                   {"body_disp_edges", body_disp_edges.size()},
                   {"scalar_step_edges", scalar_step_edges.size()},
                   {"stationary_edges", stationary_edges.size()},
                   {"rig_edges", use_rig ? active_rigs.size() : 0},
                   {"pass1_iters", pass1_iters},
                   {"pass2_iters", pass2_iters},
                   {"aligned_to_nav", result.aligned_to_nav},
                   {"align_scale", align_scale},
                   {"align_median_m", align_median_m}};
  Log("Global positioning (" + init_path + "): " + std::to_string(comp_nodes.size()) +
      " images, " + std::to_string(active_tracks.size()) + " tracks, iters " +
      std::to_string(pass1_iters) + "+" + std::to_string(pass2_iters) +
      (result.aligned_to_nav ? (", align median " + std::to_string(align_median_m) + " m") : "") +
      " in " + std::to_string(Seconds(started)) + " s");
  return result;
}

Json GlobalTriangulateTracks(Reconstruction& model, const Tracks& graph,
                             std::vector<uint64_t>& points, int workers, double min_range) {
  const auto started = Clock::now();
  const size_t n_tracks = graph.tracks.size();
  const size_t n_images = model.images.size();
  points.assign(n_tracks, NoPoint);
  if (n_tracks == 0 || n_images == 0)
    return {{"tracks", n_tracks},
            {"triangulated_points", 0},
            {"triangulated_observations", 0},
            {"seconds", Seconds(started)}};

  std::vector<Eigen::Vector3d> centers(n_images, Eigen::Vector3d::Zero());
  std::vector<Eigen::Matrix3d> rots(n_images, Eigen::Matrix3d::Identity());
  for (size_t i = 0; i < n_images; ++i) {
    if (model.images[i].registered) {
      centers[i] = model.images[i].pose.Center();
      rots[i] = model.images[i].pose.Rotation().toRotationMatrix();
    }
  }

  struct TriOut {
    bool valid = false;
    Eigen::Vector3d xyz = Eigen::Vector3d::Zero();
    std::vector<Observation> track;
  };
  std::vector<TriOut> results(n_tracks);
  const double cos_min_angle = std::cos(0.5 * Pi / 180.0);
  const double cos_mod_angle = std::cos(2.0 * Pi / 180.0);
  constexpr double kTriReprojMaxSq = 4.5 * 4.5;  // Matches AddPoint's 4.5 px attachment gate.

  ParallelFor(n_tracks, workers, 64, [&](size_t ti) {
    const auto& raw = graph.tracks[ti];
    if (raw.size() < 2)
      return;
    // Keep all registered unassigned features (do not blindly discard duplicate-image observations
    // from merged multi-landmark DSU components; per-image best selection happens per hypothesis).
    std::vector<Observation> obs;
    obs.reserve(raw.size());
    for (const auto& o : raw) {
      if (o.image >= n_images)
        continue;
      const auto& im = model.images[o.image];
      if (!im.registered || o.feature >= im.pixels.size() || im.points[o.feature] != NoPoint)
        continue;
      obs.push_back(o);
    }
    if (obs.size() < 2)
      return;

    const size_t m = obs.size();
    std::vector<Eigen::Vector3d> cam_rays(m), world_rays(m);
    for (size_t k = 0; k < m; ++k) {
      const auto& im = model.images[obs[k].image];
      cam_rays[k] = model.cameras[im.camera].Ray(im.pixels[obs[k].feature]);
      world_rays[k] = (rots[obs[k].image].transpose() * cam_rays[k]).normalized();
    }

    // Select up to 16 evenly-spaced candidate indices so long tracks stay bounded O(1).
    std::vector<size_t> cand_idx;
    if (m <= 16) {
      cand_idx.resize(m);
      std::iota(cand_idx.begin(), cand_idx.end(), 0);
    } else {
      cand_idx.reserve(16);
      for (size_t k = 0; k < 16; ++k)
        cand_idx.push_back(k * (m - 1) / 15);
    }

    // Collect top-3 widest-parallax pairs + up to 3 moderate-parallax pairs across diverse views
    // so a single outlier endpoint in a merged DSU track cannot poison all seed hypotheses.
    struct PairCand {
      double dot;
      size_t i, j;
    };
    std::vector<PairCand> widest_pairs;
    std::vector<PairCand> moderate_pairs;
    widest_pairs.reserve(4);
    moderate_pairs.reserve(4);
    for (size_t a = 0; a < cand_idx.size(); ++a) {
      const size_t i = cand_idx[a];
      for (size_t b = a + 1; b < cand_idx.size(); ++b) {
        const size_t j = cand_idx[b];
        if (obs[i].image == obs[j].image)
          continue;
        if ((centers[obs[i].image] - centers[obs[j].image]).squaredNorm() <= 1e-10)
          continue;
        const double d = world_rays[i].dot(world_rays[j]);
        if (d > cos_min_angle)
          continue;
        auto pair_cand_less = [](const PairCand& x, const PairCand& y) {
          if (x.dot != y.dot)
            return x.dot < y.dot;
          return x.i != y.i ? x.i < y.i : x.j < y.j;
        };
        if (widest_pairs.size() < 3 || d < widest_pairs.back().dot) {
          widest_pairs.push_back({d, i, j});
          std::sort(widest_pairs.begin(), widest_pairs.end(), pair_cand_less);
          if (widest_pairs.size() > 3)
            widest_pairs.pop_back();
        }
        // Moderate parallax (~2..25 deg) resists extreme rim distortion and cross-landmark jumps.
        if (d <= cos_mod_angle && d >= 0.90) {
          const double score = std::abs(d - 0.97);  // Prefer ~14 deg sweet spot
          if (moderate_pairs.size() < 3 || score < moderate_pairs.back().dot) {
            moderate_pairs.push_back({score, i, j});
            std::sort(moderate_pairs.begin(), moderate_pairs.end(), pair_cand_less);
            if (moderate_pairs.size() > 3)
              moderate_pairs.pop_back();
          }
        }
      }
    }
    std::vector<PairCand> best_pairs = widest_pairs;
    for (const auto& mp : moderate_pairs) {
      bool dup = false;
      for (const auto& wp : best_pairs)
        if ((wp.i == mp.i && wp.j == mp.j) || (wp.i == mp.j && wp.j == mp.i)) {
          dup = true;
          break;
        }
      if (!dup)
        best_pairs.push_back(mp);
    }
    if (best_pairs.empty())
      return;

    Eigen::Vector3d best_pt = Eigen::Vector3d::Zero();
    std::vector<Observation> best_good;
    double best_err_sq = INFINITY;

    for (const auto& pc : best_pairs) {
      Eigen::Vector3d pt;
      if (!Triangulate(model.images[obs[pc.i].image].pose, model.images[obs[pc.j].image].pose,
                       cam_rays[pc.i], cam_rays[pc.j], pt))
        continue;
      // Pick at most one best-reprojecting observation per image within 4.5 px.
      std::vector<std::pair<Observation, double>> good_with_err;
      good_with_err.reserve(m);
      for (size_t k = 0; k < m; ++k) {
        const auto& im = model.images[obs[k].image];
        const Eigen::Vector3d v = im.pose.Apply(pt);
        if (v.z() <= 1e-4)
          continue;
        const double range = v.norm();
        if (min_range > 0.0 && range < min_range)
          continue;
        const double e2 = (model.cameras[im.camera].Project(v) - im.pixels[obs[k].feature])
                              .squaredNorm();
        if (e2 > kTriReprojMaxSq)
          continue;
        bool replaced = false;
        for (auto& existing : good_with_err) {
          if (existing.first.image == obs[k].image) {
            if (e2 < existing.second)
              existing = {obs[k], e2};
            replaced = true;
            break;
          }
        }
        if (!replaced)
          good_with_err.emplace_back(obs[k], e2);
      }
      if (good_with_err.size() < 2)
        continue;
      double err_sq = 0.0;
      for (const auto& ge : good_with_err)
        err_sq += ge.second;
      if (good_with_err.size() > best_good.size() ||
          (good_with_err.size() == best_good.size() && err_sq < best_err_sq)) {
        best_pt = pt;
        best_good.clear();
        best_good.reserve(good_with_err.size());
        for (const auto& ge : good_with_err)
          best_good.push_back(ge.first);
        best_err_sq = err_sq;
      }
    }
    if (best_good.size() < 2)
      return;

    try {
      RefinePoint(model, best_good, best_pt);
    } catch (const std::runtime_error&) {
      return;
    }
    if (!best_pt.allFinite())
      return;

    double max_bl = 0.0;
    for (size_t i = 0; i < best_good.size(); ++i) {
      const Eigen::Vector3d& ci = centers[best_good[i].image];
      for (size_t j = i + 1; j < best_good.size(); ++j)
        max_bl = std::max(max_bl, (ci - centers[best_good[j].image]).norm());
    }
    const double max_dist = std::max(2000.0, 500.0 * max_bl);
    std::vector<Observation> final_good;
    final_good.reserve(best_good.size());
    std::vector<Eigen::Vector3d> final_dirs;
    final_dirs.reserve(best_good.size());
    for (const auto& o : best_good) {
      const auto& im = model.images[o.image];
      const Eigen::Vector3d v = im.pose.Apply(best_pt);
      const double range = v.norm();
      if (v.z() <= 1e-4 || (min_range > 0.0 && range < min_range) || range > max_dist)
        continue;
      if ((model.cameras[im.camera].Project(v) - im.pixels[o.feature]).squaredNorm() >
          kTriReprojMaxSq)
        continue;
      final_good.push_back(o);
      final_dirs.push_back((best_pt - centers[o.image]).normalized());
    }
    if (final_good.size() < 2)
      return;
    bool parallax_ok = false;
    for (size_t i = 0; i < final_dirs.size() && !parallax_ok; ++i)
      for (size_t j = i + 1; j < final_dirs.size(); ++j)
        if (final_dirs[i].dot(final_dirs[j]) <= cos_min_angle) {
          parallax_ok = true;
          break;
        }
    if (!parallax_ok)
      return;
    results[ti].valid = true;
    results[ti].xyz = best_pt;
    results[ti].track = std::move(final_good);
  });

  size_t added_points = 0, added_obs = 0;
  for (size_t ti = 0; ti < n_tracks; ++ti) {
    if (!results[ti].valid)
      continue;
    std::vector<Observation> clean;
    clean.reserve(results[ti].track.size());
    for (const auto& o : results[ti].track)
      if (model.images[o.image].points[o.feature] == NoPoint)
        clean.push_back(o);
    if (clean.size() < 2)
      continue;
    const uint64_t pid = model.points.size();
    model.points.push_back({results[ti].xyz, {127, 127, 127}, 0.0, std::move(clean)});
    points[ti] = pid;
    for (const auto& o : model.points[pid].track)
      model.images[o.image].points[o.feature] = pid;
    ++added_points;
    added_obs += model.points[pid].track.size();
  }
  const double sec = Seconds(started);
  Log("Global triangulation: " + std::to_string(added_points) + "/" + std::to_string(n_tracks) +
      " tracks (" + std::to_string(added_obs) + " obs) in " + std::to_string(sec) + " s");
  return {{"tracks", n_tracks},
          {"triangulated_points", added_points},
          {"triangulated_observations", added_obs},
          {"seconds", sec}};
}

}  // namespace geosun
