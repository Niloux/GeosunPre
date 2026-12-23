#include "sfm/global_sfm.h"
#include <Eigen/Eigenvalues>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <queue>
#include <tuple>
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

}  // namespace geosun
