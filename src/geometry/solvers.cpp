#include "geometry/solvers.h"
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>

namespace geosun {
namespace {

double Det3(const Eigen::Matrix3d& M) {
  return M.determinant();
}

// Adjugate of a 3x3 matrix: tr(adj(A) * B) is the linear term in det(A + gamma * B).
Eigen::Matrix3d Adjugate3(const Eigen::Matrix3d& A) {
  Eigen::Matrix3d adj;
  adj(0, 0) = A(1, 1) * A(2, 2) - A(1, 2) * A(2, 1);
  adj(0, 1) = A(0, 2) * A(2, 1) - A(0, 1) * A(2, 2);
  adj(0, 2) = A(0, 1) * A(1, 2) - A(0, 2) * A(1, 1);
  adj(1, 0) = A(1, 2) * A(2, 0) - A(1, 0) * A(2, 2);
  adj(1, 1) = A(0, 0) * A(2, 2) - A(0, 2) * A(2, 0);
  adj(1, 2) = A(0, 2) * A(1, 0) - A(0, 0) * A(1, 2);
  adj(2, 0) = A(1, 0) * A(2, 1) - A(1, 1) * A(2, 0);
  adj(2, 1) = A(0, 1) * A(2, 0) - A(0, 0) * A(2, 1);
  adj(2, 2) = A(0, 0) * A(1, 1) - A(0, 1) * A(1, 0);
  return adj;
}

std::vector<double> SolveRealCubic(double c3, double c2, double c1, double c0) {
  std::vector<double> roots;
  const double scale = std::max({std::abs(c3), std::abs(c2), std::abs(c1), std::abs(c0), 1e-30});
  c3 /= scale;
  c2 /= scale;
  c1 /= scale;
  c0 /= scale;

  if (std::abs(c3) < 1e-12) {
    if (std::abs(c2) < 1e-12) {
      if (std::abs(c1) >= 1e-12)
        roots.push_back(-c0 / c1);
      return roots;
    }
    const double disc = c1 * c1 - 4.0 * c2 * c0;
    if (disc >= 0.0) {
      const double s = std::sqrt(disc);
      roots.push_back((-c1 + s) / (2.0 * c2));
      if (s > 0.0)
        roots.push_back((-c1 - s) / (2.0 * c2));
    }
    return roots;
  }

  const double b = c2 / c3, c = c1 / c3, d = c0 / c3;
  const double p = c - (b * b) / 3.0;
  const double q = (2.0 * b * b * b) / 27.0 - (b * c) / 3.0 + d;
  const double disc = (q * q) / 4.0 + (p * p * p) / 27.0;

  if (std::abs(p) < 1e-15 && std::abs(q) < 1e-15) {
    roots.push_back(-b / 3.0);
  } else if (disc > 0.0 || p >= 0.0) {
    const double s = std::sqrt(std::max(0.0, disc));
    const double t = std::cbrt(-0.5 * q + s) + std::cbrt(-0.5 * q - s);
    roots.push_back(t - b / 3.0);
    if (p < 0.0 && disc <= 1e-12 * std::max(1.0, q * q))
      roots.push_back(-std::cbrt(0.5 * q) - b / 3.0);
  } else {
    const double r = std::sqrt(-p / 3.0);
    const double r3 = r * r * r;
    const double arg = (r3 > 0.0) ? std::clamp(-0.5 * q / r3, -1.0, 1.0) : 0.0;
    const double phi = std::acos(arg) / 3.0;
    constexpr double TwoPiOver3 = 2.0943951023931954923;
    roots.push_back(2.0 * r * std::cos(phi) - b / 3.0);
    roots.push_back(2.0 * r * std::cos(phi + TwoPiOver3) - b / 3.0);
    roots.push_back(2.0 * r * std::cos(phi - TwoPiOver3) - b / 3.0);
  }

  for (double& x : roots) {
    for (int it = 0; it < 4; ++it) {
      const double fx = ((x + b) * x + c) * x + d;
      const double dfx = (3.0 * x + 2.0 * b) * x + c;
      if (std::abs(dfx) < 1e-18)
        break;
      x -= fx / dfx;
    }
  }
  return roots;
}

bool FactorRank2Symmetric(const Eigen::Matrix3d& D0, Eigen::Vector3d& tau_a, Eigen::Vector3d& tau_b) {
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(0.5 * (D0 + D0.transpose()));
  if (eig.info() != Eigen::Success)
    return false;
  const Eigen::Vector3d evals = eig.eigenvalues();
  const Eigen::Matrix3d& V = eig.eigenvectors();
  int zero_idx = 0;
  for (int i = 1; i < 3; ++i)
    if (std::abs(evals[i]) < std::abs(evals[zero_idx]))
      zero_idx = i;
  const int i1 = (zero_idx + 1) % 3;
  const int i2 = (zero_idx + 2) % 3;
  const double max_eval = std::max({std::abs(evals[i1]), std::abs(evals[i2]), 1e-30});
  if (std::abs(evals[zero_idx]) > 1e-6 * max_eval)
    return false;

  int pos_idx = i1, neg_idx = i2;
  if (evals[pos_idx] < evals[neg_idx])
    std::swap(pos_idx, neg_idx);
  const double d_pos = evals[pos_idx];
  const double d_neg = evals[neg_idx];
  if (d_pos < -1e-9 * max_eval || d_neg > 1e-9 * max_eval)
    return false;

  const double sp = std::sqrt(std::max(0.0, d_pos));
  const double sn = std::sqrt(std::max(0.0, -d_neg));
  tau_a = sp * V.col(pos_idx) + sn * V.col(neg_idx);
  tau_b = sp * V.col(pos_idx) - sn * V.col(neg_idx);
  return tau_a.norm() > 1e-15 && tau_b.norm() > 1e-15;
}

bool SolveQuadricPair(const Eigen::Matrix3d& D, const Eigen::Vector3d& tau,
                      std::vector<Eigen::Vector3d>& dirs) {
  // Express tau . lambda = 0 by eliminating the largest-magnitude coordinate k in {0,1,2}.
  int k = 0;
  if (std::abs(tau[1]) > std::abs(tau[k]))
    k = 1;
  if (std::abs(tau[2]) > std::abs(tau[k]))
    k = 2;
  if (std::abs(tau[k]) < 1e-15)
    return false;
  const int p = (k + 1) % 3;
  const int q = (k + 2) % 3;
  Eigen::Vector3d e_s = Eigen::Vector3d::Zero(), e_t = Eigen::Vector3d::Zero();
  e_s[p] = 1.0;
  e_s[k] = -tau[p] / tau[k];
  e_t[q] = 1.0;
  e_t[k] = -tau[q] / tau[k];

  auto push_dir = [&](double s, double t) {
    Eigen::Vector3d lam = s * e_s + t * e_t;
    if (lam.cwiseAbs().maxCoeff() < 1e-15)
      return;
    if (lam[0] < 0.0 && lam[1] < 0.0 && lam[2] < 0.0)
      lam = -lam;
    if (lam[0] > 0.0 && lam[1] > 0.0 && lam[2] > 0.0)
      dirs.push_back(lam.normalized());
  };

  const double A = e_s.dot(D * e_s);
  const double B = 2.0 * e_s.dot(D * e_t);
  const double C = e_t.dot(D * e_t);
  const double quad_scale = std::max({std::abs(A), std::abs(B), std::abs(C), 1e-30});
  if (std::abs(A) < 1e-12 * quad_scale) {
    // Projective root at t = 0: lambda = e_s.
    push_dir(1.0, 0.0);
    if (std::abs(B) >= 1e-12 * quad_scale)
      push_dir(-C, B);
    return true;
  }
  double disc = B * B - 4.0 * A * C;
  if (disc < -1e-10 * quad_scale * quad_scale)
    return true;
  disc = std::max(0.0, disc);
  const double sq = std::sqrt(disc);
  const double q_root = -0.5 * (B + std::copysign(sq, B));
  if (std::abs(q_root) > 1e-15 * quad_scale) {
    push_dir(q_root, A);
    if (sq > 1e-14 * quad_scale)
      push_dir(C, q_root);
  } else {
    push_dir(0.0, 1.0);
  }
  return true;
}

}  // namespace

std::vector<Pose> SolveP3P(const std::array<Eigen::Vector3d, 3>& world_pts,
                           const std::array<Eigen::Vector3d, 3>& unit_rays) {
  std::vector<Pose> poses;
  const Eigen::Vector3d d12 = world_pts[0] - world_pts[1];
  const Eigen::Vector3d d13 = world_pts[0] - world_pts[2];
  const Eigen::Vector3d d23 = world_pts[1] - world_pts[2];
  const double a12 = d12.squaredNorm();
  const double a13 = d13.squaredNorm();
  const double a23 = d23.squaredNorm();
  if (a12 < 1e-18 || a13 < 1e-18 || a23 < 1e-18)
    return poses;

  const Eigen::Vector3d y1 = unit_rays[0].normalized();
  const Eigen::Vector3d y2 = unit_rays[1].normalized();
  const Eigen::Vector3d y3 = unit_rays[2].normalized();
  const double b12 = y1.dot(y2);
  const double b13 = y1.dot(y3);
  const double b23 = y2.dot(y3);

  Eigen::Matrix3d M12 = Eigen::Matrix3d::Zero();
  M12(0, 0) = 1.0;
  M12(1, 1) = 1.0;
  M12(0, 1) = M12(1, 0) = -b12;

  Eigen::Matrix3d M13 = Eigen::Matrix3d::Zero();
  M13(0, 0) = 1.0;
  M13(2, 2) = 1.0;
  M13(0, 2) = M13(2, 0) = -b13;

  Eigen::Matrix3d M23 = Eigen::Matrix3d::Zero();
  M23(1, 1) = 1.0;
  M23(2, 2) = 1.0;
  M23(1, 2) = M23(2, 1) = -b23;

  const double a_scale = std::max({a12, a13, a23});
  const double na12 = a12 / a_scale;
  const double na13 = a13 / a_scale;
  const double na23 = a23 / a_scale;
  const Eigen::Matrix3d D1 = na23 * M12 - na12 * M23;
  const Eigen::Matrix3d D2 = na23 * M13 - na13 * M23;
  const double n1 = D1.norm();
  const double n2 = D2.norm();

  const double c0 = Det3(D1);
  const double c1 = (Adjugate3(D1) * D2).trace();
  const double c2 = (D1 * Adjugate3(D2)).trace();
  const double c3 = Det3(D2);

  std::vector<Eigen::Vector3d> cand_dirs;
  for (double gamma : SolveRealCubic(c3, c2, c1, c0)) {
    const Eigen::Matrix3d D0 = D1 + gamma * D2;
    Eigen::Vector3d tau_a, tau_b;
    if (!FactorRank2Symmetric(D0, tau_a, tau_b))
      continue;
    // Choose the quadric most linearly independent from D0 = D1 + gamma * D2.
    const Eigen::Matrix3d& ref = (std::abs(gamma) * n2 > n1) ? D1 : D2;
    SolveQuadricPair(ref, tau_a, cand_dirs);
    SolveQuadricPair(ref, tau_b, cand_dirs);
  }

  const Eigen::Vector3d x_bar = (world_pts[0] + world_pts[1] + world_pts[2]) / 3.0;
  const std::array<Eigen::Vector3d, 3> x_centered = {
      world_pts[0] - x_bar, world_pts[1] - x_bar, world_pts[2] - x_bar};
  auto cosine_res = [&](const Eigen::Vector3d& l) {
    return Eigen::Vector3d(
        l[0] * l[0] + l[1] * l[1] - 2.0 * b12 * l[0] * l[1] - a12,
        l[0] * l[0] + l[2] * l[2] - 2.0 * b13 * l[0] * l[2] - a13,
        l[1] * l[1] + l[2] * l[2] - 2.0 * b23 * l[1] * l[2] - a23);
  };

  for (Eigen::Vector3d lam : cand_dirs) {
    const double q_sum =
        lam.dot(M12 * lam) + lam.dot(M13 * lam) + lam.dot(M23 * lam);
    if (!(q_sum > 1e-18))
      continue;
    lam *= std::sqrt((a12 + a13 + a23) / q_sum);

    // Up to 3 monotonic Gauss-Newton polish iterations on the 3 cosine-law equations; keep the
    // best positive iterate rather than discarding an accurate pre-polish pose near degeneracies.
    Eigen::Vector3d r = cosine_res(lam);
    double r_norm = r.norm();
    for (int it = 0; it < 3; ++it) {
      if (r.cwiseAbs().maxCoeff() <= 1e-12 * a_scale)
        break;
      Eigen::Matrix3d J = Eigen::Matrix3d::Zero();
      J(0, 0) = 2.0 * (lam[0] - b12 * lam[1]);
      J(0, 1) = 2.0 * (lam[1] - b12 * lam[0]);
      J(1, 0) = 2.0 * (lam[0] - b13 * lam[2]);
      J(1, 2) = 2.0 * (lam[2] - b13 * lam[0]);
      J(2, 1) = 2.0 * (lam[1] - b23 * lam[2]);
      J(2, 2) = 2.0 * (lam[2] - b23 * lam[1]);
      const Eigen::Vector3d step = J.fullPivLu().solve(-r);
      if (!step.allFinite())
        break;
      const Eigen::Vector3d next_lam = lam + step;
      if ((next_lam.array() <= 0.0).any())
        break;
      const Eigen::Vector3d next_r = cosine_res(next_lam);
      const double next_norm = next_r.norm();
      if (!std::isfinite(next_norm) || next_norm >= r_norm)
        break;
      lam = next_lam;
      r = next_r;
      r_norm = next_norm;
    }

    const std::array<Eigen::Vector3d, 3> y_pts = {lam[0] * y1, lam[1] * y2, lam[2] * y3};
    const Eigen::Vector3d y_bar = (y_pts[0] + y_pts[1] + y_pts[2]) / 3.0;
    Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
    for (int i = 0; i < 3; ++i)
      H.noalias() += (y_pts[i] - y_bar) * x_centered[i].transpose();
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d U = svd.matrixU();
    const Eigen::Matrix3d Vt = svd.matrixV().transpose();
    if ((U * Vt).determinant() < 0.0)
      U.col(2) = -U.col(2);
    const Eigen::Matrix3d R = U * Vt;
    const Eigen::Vector3d t = y_bar - R * x_bar;
    if (!R.allFinite() || !t.allFinite())
      continue;

    double max_rel = 0.0;
    for (int i = 0; i < 3; ++i) {
      const Eigen::Vector3d pred = R * world_pts[i] + t;
      max_rel = std::max(max_rel, (pred - y_pts[i]).norm() / std::max(1e-6, lam[i]));
    }
    if (max_rel > 1e-4)
      continue;

    Pose candidate;
    candidate.Set(Eigen::Quaterniond(R).normalized(), t);
    bool duplicate = false;
    for (const auto& prev : poses) {
      const double ang = candidate.Rotation().angularDistance(prev.Rotation());
      const double dt = (candidate.Translation() - prev.Translation()).norm();
      if (ang < 1e-5 && dt < 1e-5) {
        duplicate = true;
        break;
      }
    }
    if (!duplicate)
      poses.push_back(candidate);
  }
  return poses;
}

bool RecoverEssentialPose(const Eigen::Matrix3d& E, const std::vector<Eigen::Vector3d>& rays_a,
                          const std::vector<Eigen::Vector3d>& rays_b,
                          const std::vector<uint8_t>& inlier_mask, Pose& out_pose,
                          std::vector<uint8_t>& out_cheirality_mask, double max_distance) {
  const size_t n = rays_a.size();
  if (rays_b.size() != n || inlier_mask.size() != n || !E.allFinite())
    return false;

  const Eigen::JacobiSVD<Eigen::Matrix3d> svd(E, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3d U = svd.matrixU();
  Eigen::Matrix3d V = svd.matrixV();
  if (U.determinant() < 0.0)
    U.col(2) = -U.col(2);
  if (V.determinant() < 0.0)
    V.col(2) = -V.col(2);

  Eigen::Matrix3d W = Eigen::Matrix3d::Zero();
  W(0, 1) = -1.0;
  W(1, 0) = 1.0;
  W(2, 2) = 1.0;

  const std::array<Eigen::Matrix3d, 2> R_cands = {U * W * V.transpose(),
                                                  U * W.transpose() * V.transpose()};
  const Eigen::Vector3d t_unit = U.col(2).normalized();
  const std::array<Eigen::Vector3d, 2> t_cands = {t_unit, -t_unit};
  const double max_dist2 = max_distance * max_distance;

  size_t best_count = 0;
  Pose best_pose;
  std::vector<uint8_t> best_mask(n, 0);

  for (const auto& R : R_cands) {
    const Eigen::Quaterniond q(R);
    for (const auto& t : t_cands) {
      const Eigen::Vector3d C = -(R.transpose() * t);
      size_t count = 0;
      std::vector<uint8_t> cand_mask(n, 0);
      for (size_t i = 0; i < n; ++i) {
        if (!inlier_mask[i])
          continue;
        const Eigen::Vector3d d1 = rays_a[i].normalized();
        const Eigen::Vector3d d2 = (R.transpose() * rays_b[i]).normalized();
        const double b = d1.dot(d2);
        const double det = 1.0 - b * b;
        if (det <= 1e-12)
          continue;
        const double d = d1.dot(C);
        const double e = d2.dot(C);
        const double s = (d - b * e) / det;
        const double u = (b * d - e) / det;
        if (s <= 0.0 || u <= 0.0)
          continue;
        const Eigen::Vector3d P_a = 0.5 * (s * d1 + C + u * d2);
        const Eigen::Vector3d P_b = R * P_a + t;
        if (P_a.z() > 0.0 && P_b.z() > 0.0 && P_a.squaredNorm() < max_dist2 &&
            P_b.squaredNorm() < max_dist2) {
          cand_mask[i] = 1;
          ++count;
        }
      }
      if (count > best_count) {
        best_count = count;
        best_pose.Set(q, t);
        best_mask = std::move(cand_mask);
      }
    }
  }

  if (best_count == 0)
    return false;
  out_pose = best_pose;
  out_cheirality_mask = std::move(best_mask);
  return true;
}

}  // namespace geosun
