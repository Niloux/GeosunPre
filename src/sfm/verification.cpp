#include "sfm/sfm_internal.h"
#include "geometry/solvers.h"
#include "io/cache.h"
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <thread>

namespace geosun {
namespace {
// Polynomials in x, y, z of degree at most 3; monomials ordered 1, x, y, z, then degree 2 and 3.
struct Cubic {
  std::array<double, 20> c{};
};
struct Monomials {
  std::array<std::array<int, 3>, 20> exponent{};
  int index[4][4][4];
  int count[4];  // monomials of degree below d, for d = 1..3 ending at 4, 10, 20
  Monomials() {
    int n = 0;
    for (int degree = 0; degree <= 3; ++degree) {
      for (int a = degree; a >= 0; --a)
        for (int b = degree - a; b >= 0; --b) {
          exponent[n] = {a, b, degree - a - b};
          index[a][b][degree - a - b] = n++;
        }
      count[degree] = n;
    }
  }
};
const Monomials monomials;
// Product of a polynomial of degree da with one of degree db, da + db <= 3.
Cubic Multiply(const Cubic& p, int da, const Cubic& q, int db) {
  Cubic r;
  for (int i = 0; i < monomials.count[da]; ++i) {
    if (p.c[i] == 0)
      continue;
    const auto& u = monomials.exponent[i];
    for (int j = 0; j < monomials.count[db]; ++j) {
      const auto& v = monomials.exponent[j];
      r.c[monomials.index[u[0] + v[0]][u[1] + v[1]][u[2] + v[2]]] += p.c[i] * q.c[j];
    }
  }
  return r;
}
Cubic Combine(const Cubic& p, double a, const Cubic& q, double b) {
  Cubic r;
  for (int i = 0; i < 20; ++i)
    r.c[i] = a * p.c[i] + b * q.c[i];
  return r;
}
}  // namespace

// Essential matrices with b^T E a = 0 for five spherical unit-ray correspondences, unit Frobenius
// norm: E = xX + yY + zZ + W spans the null space of the epipolar constraints; det(E) = 0 and
// 2 E E^T E - tr(E E^T) E = 0 give ten cubics, whose degree-3 monomials are eliminated to an
// action matrix for multiplication by x. Its real eigenvectors are the solutions (Stewenius).
// Operating directly on unit bearing rays avoids the tan(theta) perspective blowup on wide 160 deg
// fisheye imagery and stays conditioned even at/past theta = 90 deg.
std::vector<Eigen::Matrix3d> FivePoint(const std::array<Eigen::Vector3d, 5>& a,
                                       const std::array<Eigen::Vector3d, 5>& b) {
  Eigen::Matrix<double, 5, 9> q;
  for (int i = 0; i < 5; ++i) {
    const Eigen::Vector3d ra = a[size_t(i)].normalized();
    const Eigen::Vector3d rb = b[size_t(i)].normalized();
    q.row(i) << rb.x() * ra.x(), rb.x() * ra.y(), rb.x() * ra.z(), rb.y() * ra.x(), rb.y() * ra.y(),
        rb.y() * ra.z(), rb.z() * ra.x(), rb.z() * ra.y(), rb.z() * ra.z();
  }
  const Eigen::JacobiSVD<Eigen::Matrix<double, 5, 9>> svd(q, Eigen::ComputeFullV);
  const Eigen::Matrix<double, 9, 4> basis = svd.matrixV().rightCols<4>();
  std::array<Cubic, 9> e;
  for (int k = 0; k < 9; ++k) {
    e[k].c[1] = basis(k, 0);
    e[k].c[2] = basis(k, 1);
    e[k].c[3] = basis(k, 2);
    e[k].c[0] = basis(k, 3);
  }
  auto at = [&](int r, int c) -> const Cubic& { return e[3 * r + c]; };
  std::array<Cubic, 10> equations;
  // det(E) by the first row.
  const auto minor = [&](int r0, int c0, int r1, int c1) {
    return Combine(Multiply(at(r0, c0), 1, at(r1, c1), 1), 1,
                   Multiply(at(r0, c1), 1, at(r1, c0), 1), -1);
  };
  equations[0] = Combine(Combine(Multiply(at(0, 0), 1, minor(1, 1, 2, 2), 2), 1,
                                 Multiply(at(0, 1), 1, minor(1, 0, 2, 2), 2), -1),
                         1, Multiply(at(0, 2), 1, minor(1, 0, 2, 1), 2), 1);
  std::array<Cubic, 9> eet;
  for (int i = 0; i < 3; ++i)
    for (int k = 0; k < 3; ++k)
      for (int j = 0; j < 3; ++j)
        eet[3 * i + k] = Combine(eet[3 * i + k], 1, Multiply(at(i, j), 1, at(k, j), 1), 1);
  const Cubic trace = Combine(Combine(eet[0], 1, eet[4], 1), 1, eet[8], 1);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      Cubic sum;
      for (int k = 0; k < 3; ++k)
        sum = Combine(sum, 1, Multiply(eet[3 * i + k], 2, at(k, j), 1), 1);
      equations[1 + 3 * i + j] = Combine(sum, 2, Multiply(trace, 2, at(i, j), 1), -1);
    }
  // Columns: the ten cubic monomials, then the basis x^2, xy, xz, y^2, yz, z^2, x, y, z, 1.
  Eigen::Matrix<double, 10, 10> cubic, rest;
  for (int r = 0; r < 10; ++r)
    for (int k = 0; k < 10; ++k) {
      cubic(r, k) = equations[r].c[10 + k];
      rest(r, k) = k < 6 ? equations[r].c[4 + k] : equations[r].c[k == 9 ? 0 : k - 5];
    }
  const Eigen::FullPivLU<Eigen::Matrix<double, 10, 10>> lu(cubic);
  if (!lu.isInvertible())
    return {};
  const Eigen::Matrix<double, 10, 10> reduced = lu.solve(rest);
  // x times each basis monomial: x^3, x^2y, x^2z, xy^2, xyz, xz^2 are cubic, the rest are basis.
  const std::array<std::array<int, 3>, 6> raised{
      {{3, 0, 0}, {2, 1, 0}, {2, 0, 1}, {1, 2, 0}, {1, 1, 1}, {1, 0, 2}}};
  Eigen::Matrix<double, 10, 10> action = Eigen::Matrix<double, 10, 10>::Zero();
  for (int i = 0; i < 6; ++i)
    action.row(i) = -reduced.row(
        monomials.index[raised[i][0]][raised[i][1]][raised[i][2]] - 10);
  action(6, 0) = action(7, 1) = action(8, 2) = action(9, 6) = 1;
  const Eigen::EigenSolver<Eigen::Matrix<double, 10, 10>> eigen(action);
  if (eigen.info() != Eigen::Success)
    return {};
  std::vector<Eigen::Matrix3d> solutions;
  for (int s = 0; s < 10; ++s) {
    if (std::abs(eigen.eigenvalues()[s].imag()) > 1e-10)
      continue;
    const Eigen::Matrix<double, 10, 1> v = eigen.eigenvectors().col(s).real();
    if (std::abs(v[9]) < 1e-10)
      continue;
    const Eigen::Matrix<double, 9, 1> flat =
        basis.col(0) * (v[6] / v[9]) + basis.col(1) * (v[7] / v[9]) + basis.col(2) * (v[8] / v[9]) +
        basis.col(3);
    Eigen::Matrix3d candidate;
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c)
        candidate(r, c) = flat[3 * r + c];
    solutions.push_back(candidate / candidate.norm());
  }
  return solutions;
}

bool Triangulate(const Pose& a, const Pose& b, const Eigen::Vector3d& ra, const Eigen::Vector3d& rb,
                 Eigen::Vector3d& point) {
  // Inverse-range-squared weighted unit-ray midpoint minimizes sum of squared angular errors on
  // the unit sphere without perspective z-division blowup near wide fisheye edges.
  const Eigen::Vector3d ca = a.Center();
  const Eigen::Vector3d cb = b.Center();
  const Eigen::Vector3d da = (a.Rotation().conjugate() * ra).normalized();
  const Eigen::Vector3d db = (b.Rotation().conjugate() * rb).normalized();
  if (!da.allFinite() || !db.allFinite())
    return false;
  const double dot = da.dot(db);
  const double det = 1.0 - dot * dot;
  if (det <= 1e-12)
    return false;
  const Eigen::Vector3d delta = cb - ca;
  const double d_a = da.dot(delta);
  const double d_b = db.dot(delta);
  const double s = (d_a - dot * d_b) / det;
  const double u = (dot * d_a - d_b) / det;
  if (!(s > 0.0) || !(u > 0.0) || !std::isfinite(s) || !std::isfinite(u))
    return false;
  const double scale = std::max(s, u);
  const double sn = s / scale, un = u / scale;
  const double sn2 = sn * sn, un2 = un * un;
  const double inv_sum = 1.0 / (sn2 + un2);
  const Eigen::Vector3d pa = ca + s * da;
  const Eigen::Vector3d pb = cb + u * db;
  point = (un2 * pa + sn2 * pb) * inv_sum;
  return point.allFinite() && a.Apply(point).z() > 1e-4 && b.Apply(point).z() > 1e-4;
}

Measurement Measure(const Camera& camera, const Eigen::Vector2d& pixel) {
  Measurement m;
  m.ray = camera.Ray(pixel);
  const auto& p = camera.params;
  const Eigen::Vector2d xy((pixel.x() - p[2]) / p[0], (pixel.y() - p[3]) / p[1]);
  const double r = xy.norm();
  if (r < 1e-7) {
    m.derivative.setZero();
    m.derivative(0, 0) = 1 / p[0];
    m.derivative(1, 1) = 1 / p[1];
    return m;
  }
  const double theta = std::atan2(m.ray.head<2>().norm(), m.ray.z()), t2 = theta * theta;
  const double slope = 1 + t2 * (3 * p[4] + t2 * (5 * p[5] + t2 * (7 * p[6] + t2 * 9 * p[7])));
  const double sine = std::sin(theta), cosine = std::cos(theta);
  m.derivative.topRows<2>() = Eigen::Matrix2d::Identity() * (sine / r) +
                              (cosine / (slope * r * r) - sine / (r * r * r)) * xy * xy.transpose();
  m.derivative.row(2) = -sine / (slope * r) * xy.transpose();
  m.derivative.col(0) /= p[0];
  m.derivative.col(1) /= p[1];
  return m;
}

double RotationAngleDeg(const Eigen::Matrix3d& R) {
  return std::acos(std::clamp((R.trace() - 1.) * .5, -1., 1.)) * 180. / Pi;
}

namespace {
Eigen::Matrix3d CrossMatrix(const Eigen::Vector3d& v) {
  Eigen::Matrix3d m;
  m << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
  return m;
}
Eigen::Matrix3d ExpSO3(const Eigen::Vector3d& w) {
  const double theta = w.norm();
  if (theta < 1e-12)
    return Eigen::Matrix3d::Identity() + CrossMatrix(w);
  return Eigen::AngleAxisd(theta, w / theta).toRotationMatrix();
}
double EpipolarSigned(const Eigen::Matrix3d& e, const Measurement& a, const Measurement& b) {
  const Eigen::Vector3d ea = e * a.ray, eb = e.transpose() * b.ray;
  const double value = b.ray.dot(ea);
  const double gradient =
      (a.derivative.transpose() * eb).squaredNorm() + (b.derivative.transpose() * ea).squaredNorm();
  return value / std::sqrt(std::max(gradient, 1e-24));
}
double EpipolarSquared(const Eigen::Matrix3d& e, const Measurement& a, const Measurement& b) {
  const double s = EpipolarSigned(e, a, b);
  return s * s;
}
bool RefitEssential(const std::vector<Measurement>& a, const std::vector<Measurement>& b,
                    const Eigen::Matrix3d& current, Eigen::Matrix3d& candidate) {
  Eigen::Matrix<double, 9, 9> normal = Eigen::Matrix<double, 9, 9>::Zero();
  size_t count = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (EpipolarSquared(current, a[i], b[i]) > 9)
      continue;
    const double gradient =
        (a[i].derivative.transpose() * current.transpose() * b[i].ray).squaredNorm() +
        (b[i].derivative.transpose() * current * a[i].ray).squaredNorm();
    Eigen::Matrix<double, 9, 1> row;
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c)
        row[3 * r + c] = b[i].ray[r] * a[i].ray[c];
    normal.noalias() += row * row.transpose() / std::max(gradient, 1e-24);
    ++count;
  }
  if (count < 8)
    return false;
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 9, 9>> solve(normal);
  if (solve.info() != Eigen::Success || solve.eigenvalues()[1] <= solve.eigenvalues()[8] * 1e-10)
    return false;
  const Eigen::Matrix<double, 9, 1> v = solve.eigenvectors().col(0);
  Eigen::Matrix3d e;
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      e(r, c) = v[3 * r + c];
  const auto svd = e.jacobiSvd(Eigen::ComputeFullU | Eigen::ComputeFullV);
  candidate = svd.matrixU() * Eigen::Vector3d(1, 1, 0).asDiagonal() * svd.matrixV().transpose();
  return candidate.allFinite();
}
Pair Verify(const Scene& scene, const Reconstruction& model, const MatchSet& matches) {
  Pair result{matches.a, matches.b};
  if (matches.matches.size() < 24)
    return result;
  const auto& ca = model.cameras[scene.images[matches.a].camera];
  const auto& cb = model.cameras[scene.images[matches.b].camera];
  std::vector<Eigen::Vector3d> rays_a, rays_b;
  std::vector<Measurement> ra, rb;
  for (const auto& m : matches.matches) {
    const auto x = Measure(ca, model.images[matches.a].pixels.at(m.a)),
               y = Measure(cb, model.images[matches.b].pixels.at(m.b));
    ra.push_back(x);
    rb.push_back(y);
    rays_a.push_back(x.ray);
    rays_b.push_back(y.ray);
  }
  Eigen::Matrix3d essential;
  size_t best = 0;
  double best_cost = INFINITY;
  auto score = [&](const Eigen::Matrix3d& e) {
    size_t support = 0;
    double cost = 0;
    for (size_t i = 0; i < ra.size(); ++i) {
      const double error = EpipolarSquared(e, ra[i], rb[i]);
      support += error <= 9;
      cost += std::min(error, 9.);
    }
    if (support > best || (support == best && cost < best_cost)) {
      best = support;
      best_cost = cost;
      essential = e;
      return true;
    }
    return false;
  };
  const uint32_t seed = matches.a * 73856093u ^ matches.b * 19349663u;
  // Five-point hypotheses operate directly on spherical unit bearing rays;
  // consensus and local refinement use the native fisheye pixel metric.
  std::mt19937 rng(seed);
  std::uniform_int_distribution<size_t> choose(0, ra.size() - 1);
  size_t trials = 1024;
  for (size_t trial = 0; trial < trials; ++trial) {
    std::array<size_t, 5> ids;
    std::array<Eigen::Vector3d, 5> sa, sb;
    for (size_t k = 0; k < ids.size(); ++k) {
      size_t id;
      do {
        id = choose(rng);
      } while (std::find(ids.begin(), ids.begin() + k, id) != ids.begin() + k);
      ids[k] = id;
      sa[k] = rays_a[id];
      sb[k] = rays_b[id];
    }
    bool improved = false;
    for (const auto& e : FivePoint(sa, sb))
      improved = score(e) || improved;
    if (improved && best >= 24) {
      for (int lo = 0; lo < 2; ++lo) {
        Eigen::Matrix3d candidate;
        if (!RefitEssential(ra, rb, essential, candidate) || !score(candidate))
          break;
      }
      const double success = std::pow(double(best) / ra.size(), 5);
      const double needed = success >= 1 ? 32 : std::ceil(std::log(.001) / std::log1p(-success));
      trials = std::min(trials, size_t(std::clamp(needed, 32., 1024.)));
    }
  }
  if (best < 24)
    return result;
  for (int round = 0; round < 3; ++round) {
    Eigen::Matrix3d candidate;
    if (!RefitEssential(ra, rb, essential, candidate) || !score(candidate))
      break;
  }
  std::vector<uint8_t> epipolar_mask(ra.size(), 0);
  for (size_t i = 0; i < ra.size(); ++i)
    epipolar_mask[i] = EpipolarSquared(essential, ra[i], rb[i]) <= 9 ? 1 : 0;
  std::vector<uint8_t> cheirality_mask;
  if (!RecoverEssentialPose(essential, rays_a, rays_b, epipolar_mask, result.relative,
                            cheirality_mask, 10000.0))
    return result;
  const auto R = result.relative.Rotation();
  std::vector<double> angles;
  Pose origin;
  for (size_t i = 0; i < matches.matches.size(); ++i) {
    if (!cheirality_mask[i])
      continue;
    const auto& m = matches.matches[i];
    const auto& xa = model.images[matches.a].pixels[m.a];
    const auto& xb = model.images[matches.b].pixels[m.b];
    Eigen::Vector3d point;
    if (Triangulate(origin, result.relative, ra[i].ray, rb[i].ray, point) &&
        (ca.Project(point) - xa).norm() <= 6 &&
        (cb.Project(result.relative.Apply(point)) - xb).norm() <= 6) {
      result.inliers.push_back(m);
      angles.push_back(std::acos(std::clamp(ra[i].ray.dot(R.conjugate() * rb[i].ray), -1., 1.)) *
                       180 / Pi);
    }
  }
  result.angle = angles.empty() ? 0 : Quantile(angles, .5);
  if (result.inliers.size() < 24)
    result.inliers.clear();
  return result;
}
}  // namespace

void ImuPriorContext::Initialize(const Scene& scene) {
  *this = ImuPriorContext{};
  auto kinematics = ReadExposureKinematics(scene);
  if (!kinematics.has_attitude || kinematics.body_rotation.size() != scene.images.size())
    return;
  for (const auto& q : kinematics.body_rotation)
    if (!q.coeffs().allFinite() || q.squaredNorm() <= 1e-12)
      return;
  body_rotation = std::move(kinematics.body_rotation);
  available = true;
}

bool ImuPriorContext::RelativeRotation(const Scene& scene, uint32_t a, uint32_t b,
                      Eigen::Matrix3d& R_ba) const {
  if (!available)
    return false;
  const uint32_t ca = scene.images[a].camera, cb = scene.images[b].camera;
  if (!verified[ca] || !verified[cb])
    return false;
  const Eigen::Matrix3d R_body_ba =
      (body_rotation[b].conjugate() * body_rotation[a]).normalized().toRotationMatrix();
  R_ba = boresight[cb] * R_body_ba * boresight[ca].transpose();
  return true;
}

void ImuPriorContext::CalibrateHandEye(const Scene& scene, const std::vector<Pair>& pairs) {
  if (!available)
    return;
  struct Obs {
    Eigen::Matrix3d A, B;
    Eigen::Matrix<double, 9, 9> rows;
    double w = 1.0;
  };
  for (uint32_t cid = 0; cid < 2; ++cid) {
    std::vector<Obs> obs;
    for (const auto& p : pairs) {
      if (p.inliers.size() < 48 || scene.images[p.a].camera != cid ||
          scene.images[p.b].camera != cid)
        continue;
      const Eigen::Matrix3d B =
          (body_rotation[p.b].conjugate() * body_rotation[p.a]).normalized().toRotationMatrix();
      if (RotationAngleDeg(B) < 2.0)
        continue;
      const Eigen::Matrix3d A = p.relative.Rotation().toRotationMatrix();
      Eigen::Matrix<double, 9, 9> rows = Eigen::Matrix<double, 9, 9>::Zero();
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) {
          const int row_idx = 3 * r + c;
          for (int m = 0; m < 3; ++m)
            rows(row_idx, 3 * m + c) += A(r, m);
          for (int n = 0; n < 3; ++n)
            rows(row_idx, 3 * r + n) -= B(n, c);
        }
      obs.push_back({A, B, rows, 1.0});
    }
    if (obs.size() < 8)
      continue;
    Eigen::Matrix3d X = Eigen::Matrix3d::Identity();
    Eigen::Matrix<double, 9, 1> eigvals = Eigen::Matrix<double, 9, 1>::Zero();
    size_t inliers = 0;
    std::vector<double> errors_deg;
    for (int pass = 0; pass < 3; ++pass) {
      Eigen::Matrix<double, 9, 9> N = Eigen::Matrix<double, 9, 9>::Zero();
      double sum_w = 0;
      for (const auto& item : obs)
        if (item.w > 0) {
          N.noalias() += item.w * item.rows.transpose() * item.rows;
          sum_w += item.w;
        }
      if (sum_w <= 0) {
        inliers = 0;
        break;
      }
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 9, 9>> solver(N);
      if (solver.info() != Eigen::Success) {
        inliers = 0;
        break;
      }
      eigvals = solver.eigenvalues();
      const Eigen::Matrix<double, 9, 1> v = solver.eigenvectors().col(0);
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
          X(r, c) = v(3 * r + c);
      if (X.determinant() < 0)
        X = -X;
      const auto svd = X.jacobiSvd(Eigen::ComputeFullU | Eigen::ComputeFullV);
      Eigen::Matrix3d U = svd.matrixU();
      if ((U * svd.matrixV().transpose()).determinant() < 0)
        U.col(2) = -U.col(2);
      X = U * svd.matrixV().transpose();
      if (!X.allFinite()) {
        inliers = 0;
        break;
      }
      inliers = 0;
      errors_deg.clear();
      errors_deg.reserve(obs.size());
      for (auto& item : obs) {
        const double theta =
            RotationAngleDeg(item.A.transpose() * X * item.B * X.transpose());
        errors_deg.push_back(theta);
        if (theta <= 3.0) {
          item.w = 1.0;
          ++inliers;
        } else if (theta <= 10.0) {
          const double s = 3.0 / theta;
          item.w = s * s;
        } else {
          item.w = 0.0;
        }
      }
    }
    if (inliers < 8 || errors_deg.size() != obs.size())
      continue;
    if (eigvals[1] / std::max(eigvals[0], 1e-12) < 2.0 ||
        eigvals[1] < 1e-4 * std::max(eigvals[8], 1e-12))
      continue;
    // Planar-motion observability guard: AX = XB has a 1-DOF rotation ambiguity around the motion
    // axis when body rotations are nearly planar (e.g., pure-yaw wheeled walk). Require at least
    // 1.5 deg RMS rotation excitation along a second independent axis before locking hand-eye.
    Eigen::Matrix3d axis_scatter = Eigen::Matrix3d::Zero();
    double axis_w = 0.0;
    for (const auto& item : obs) {
      if (!(item.w > 0.0))
        continue;
      const Eigen::AngleAxisd aa(item.B);
      if (!(aa.angle() > 1e-6) || !aa.axis().allFinite())
        continue;
      const Eigen::Vector3d omega = aa.angle() * aa.axis();
      axis_scatter.noalias() += item.w * omega * omega.transpose();
      axis_w += item.w;
    }
    if (!(axis_w > 0.0))
      continue;
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> axis_eig(axis_scatter / axis_w);
    if (axis_eig.info() != Eigen::Success)
      continue;
    const double secondary_rms_deg =
        std::sqrt(std::max(0.0, axis_eig.eigenvalues()[1])) * 180.0 / Pi;
    if (secondary_rms_deg < 1.5)
      continue;
    const double median = Quantile(errors_deg, .5);
    if (median <= 2.0) {
      boresight[cid] = X;
      verified[cid] = true;
      boresight_median_deg[cid] = median;
      source[cid] = "hand_eye";
    }
  }
  Log("IMU hand-eye boresight: L=" +
      (verified[0] ? std::to_string(boresight_median_deg[0]) + " deg" : std::string("unverified")) +
      ", R=" +
      (verified[1] ? std::to_string(boresight_median_deg[1]) + " deg" : std::string("unverified")));
}

void ImuPriorContext::RefreshFromNavigationModel(const Reconstruction& model) {
  if (!available)
    return;
  for (uint32_t cid = 0; cid < 2; ++cid) {
    std::vector<Eigen::Quaterniond> samples;
    for (uint32_t i = 0; i < model.images.size(); ++i)
      if (model.images[i].registered && model.images[i].camera == cid)
        samples.push_back((model.images[i].pose.Rotation() * body_rotation[i]).normalized());
    if (samples.size() < 8)
      continue;
    std::vector<uint8_t> inlier(samples.size(), 1);
    Eigen::Quaterniond q_mean = Eigen::Quaterniond::Identity();
    bool ok = true;
    for (int pass = 0; pass < 3; ++pass) {
      Eigen::Matrix4d sum = Eigen::Matrix4d::Zero();
      size_t count = 0;
      for (size_t k = 0; k < samples.size(); ++k)
        if (inlier[k]) {
          sum += samples[k].coeffs() * samples[k].coeffs().transpose();
          ++count;
        }
      if (count < 4) {
        ok = false;
        break;
      }
      const Eigen::Vector4d eig =
          Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d>(sum).eigenvectors().col(3);
      q_mean = Eigen::Quaterniond(eig[3], eig[0], eig[1], eig[2]).normalized();
      for (size_t k = 0; k < samples.size(); ++k)
        inlier[k] = samples[k].angularDistance(q_mean) <= 5.0 * Pi / 180.0;
    }
    if (!ok)
      continue;
    std::vector<double> errors_deg;
    errors_deg.reserve(samples.size());
    for (const auto& q : samples)
      errors_deg.push_back(q.angularDistance(q_mean) * 180.0 / Pi);
    const double median = Quantile(errors_deg, .5);
    if (median <= 2.0) {
      boresight[cid] = q_mean.toRotationMatrix();
      verified[cid] = true;
      boresight_median_deg[cid] = median;
      source[cid] = "navigation";
    }
  }
  Log("IMU navigation boresight: L=" +
      (verified[0] ? std::to_string(boresight_median_deg[0]) + " deg" : std::string("unverified")) +
      ", R=" +
      (verified[1] ? std::to_string(boresight_median_deg[1]) + " deg" : std::string("unverified")));
}

std::vector<RelativeRotationPrior> ImuPriorContext::BuildRelativeRotationPriors(const Scene& scene) const {
  std::vector<RelativeRotationPrior> priors;
  if (!available)
    return priors;
  for (uint32_t cid = 0; cid < 2; ++cid) {
    if (!verified[cid])
      continue;
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < scene.images.size(); ++i)
      if (scene.images[i].camera == cid)
        ids.push_back(i);
    std::sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) {
      const double ta = ExposureTime(scene.images[a]);
      const double tb = ExposureTime(scene.images[b]);
      return ta != tb ? ta < tb : a < b;
    });
    for (size_t k = 1; k < ids.size(); ++k) {
      const uint32_t a = ids[k - 1], b = ids[k];
      const double dt = ExposureTime(scene.images[b]) - ExposureTime(scene.images[a]);
      if (dt <= 0 || dt > 5.0)
        continue;
      Eigen::Matrix3d R_ba;
      if (RelativeRotation(scene, a, b, R_ba))
        priors.push_back(
            {a, b, Eigen::Quaterniond(R_ba).normalized(), ImuRelativeRotationSigma});
    }
  }
  return priors;
}

std::vector<BodyRelativePositionPrior> BuildBodyRelativePositionPriors(
    const Scene& scene, const Reconstruction& model,
    const std::vector<Eigen::Vector3d>& navigation, const ImuPriorContext& imu) {
  std::vector<BodyRelativePositionPrior> priors;
  if (!imu.available || navigation.size() != model.images.size() ||
      scene.images.size() != model.images.size() ||
      imu.body_rotation.size() != model.images.size())
    return priors;
  constexpr double kMaxDtS = 5.0;
  constexpr double kMaxStepM = 8.0;
  std::array<std::vector<std::pair<double, uint32_t>>, 2> by_lens;
  for (uint32_t id = 0; id < model.images.size(); ++id) {
    if (!model.images[id].registered || !navigation[id].allFinite() ||
        !imu.body_rotation[id].coeffs().allFinite())
      continue;
    const uint32_t cam = model.images[id].camera;
    if (cam < 2 && imu.verified[cam])
      by_lens[cam].emplace_back(ExposureTime(scene.images[id]), id);
  }
  for (uint32_t cam = 0; cam < 2; ++cam) {
    auto& seq = by_lens[cam];
    std::sort(seq.begin(), seq.end());
    for (size_t i = 1; i < seq.size(); ++i) {
      const double dt = seq[i].first - seq[i - 1].first;
      if (!(dt > 0.0) || dt > kMaxDtS)
        continue;
      const uint32_t a = seq[i - 1].second, b = seq[i].second;
      const Eigen::Vector3d delta_w = navigation[b] - navigation[a];
      if (!delta_w.allFinite() || delta_w.norm() > kMaxStepM)
        continue;
      const Eigen::Vector3d delta_cam_a =
          imu.boresight[cam] * (imu.body_rotation[a].conjugate() * delta_w);
      if (delta_cam_a.allFinite())
        priors.push_back({a, b, delta_cam_a, NavigationRelativeSigma});
    }
  }
  return priors;
}

// When hand-eye IMU boresights are verified, world-to-camera orientations are known up to ~0.5 deg,
// removing the roll ambiguity along collinear trajectories. Lock the 3-DOF rotation from the IMU
// prior and solve the remaining 4-DOF scale + translation with strict direction verification.
std::optional<Similarity> FitImuAnchoredSimilarity(const Scene& scene, const Reconstruction& model,
                                                   const ImuPriorContext& imu,
                                                   const std::vector<uint32_t>& ids,
                                                   const std::vector<Eigen::Vector3d>& centers,
                                                   const std::vector<Eigen::Vector3d>& targets) {
  if (!imu.available || ids.size() < 2)
    return std::nullopt;
  std::vector<size_t> imu_idx;
  std::vector<Eigen::Quaterniond> rot_samples;
  for (size_t k = 0; k < ids.size(); ++k) {
    const uint32_t id = ids[k];
    const uint32_t cid = scene.images[id].camera;
    if (!imu.verified[cid])
      continue;
    const Eigen::Quaterniond q_prior =
        (Eigen::Quaterniond(imu.boresight[cid]) * imu.body_rotation[id].conjugate()).normalized();
    const Eigen::Quaterniond q_sim =
        (q_prior.conjugate() * model.images[id].pose.Rotation()).normalized();
    imu_idx.push_back(k);
    rot_samples.push_back(q_sim);
  }
  if (rot_samples.size() < 2)
    return std::nullopt;

  Eigen::Quaterniond q_mean = rot_samples[0];
  if (rot_samples.size() == 2) {
    Eigen::Quaterniond q1 = rot_samples[1];
    if (q_mean.dot(q1) < 0)
      q1.coeffs() = -q1.coeffs();
    if (q_mean.angularDistance(q1) * 180.0 / Pi > 3.0)
      return std::nullopt;
    q_mean = q_mean.slerp(0.5, q1).normalized();
  } else {
    std::vector<uint8_t> rot_inlier(rot_samples.size(), 1);
    for (int pass = 0; pass < 3; ++pass) {
      Eigen::Matrix4d sum = Eigen::Matrix4d::Zero();
      size_t count = 0;
      for (size_t i = 0; i < rot_samples.size(); ++i)
        if (rot_inlier[i]) {
          sum += rot_samples[i].coeffs() * rot_samples[i].coeffs().transpose();
          ++count;
        }
      if (count < 2)
        return std::nullopt;
      const Eigen::Vector4d eig =
          Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d>(sum).eigenvectors().col(3);
      q_mean = Eigen::Quaterniond(eig[3], eig[0], eig[1], eig[2]).normalized();
      for (size_t i = 0; i < rot_samples.size(); ++i)
        rot_inlier[i] = rot_samples[i].angularDistance(q_mean) <= 5.0 * Pi / 180.0;
    }
    std::vector<double> ang_deg;
    ang_deg.reserve(rot_samples.size());
    for (const auto& q : rot_samples)
      ang_deg.push_back(q.angularDistance(q_mean) * 180.0 / Pi);
    if (Quantile(ang_deg, .5) > 3.0)
      return std::nullopt;
  }

  std::vector<size_t> good_rot;
  for (size_t i = 0; i < rot_samples.size(); ++i)
    if (rot_samples[i].angularDistance(q_mean) * 180.0 / Pi <= 3.0)
      good_rot.push_back(imu_idx[i]);
  if (good_rot.size() < 2)
    return std::nullopt;

  std::vector<Eigen::Vector3d> rotated(ids.size());
  for (size_t k = 0; k < ids.size(); ++k)
    rotated[k] = q_mean * centers[k];

  const double min_baseline = ids.size() == 2 ? 1.2 : 1.0;
  const double cos_dir_limit = std::cos(8.0 * Pi / 180.0);
  double best_scale = 0.0;
  Eigen::Vector3d best_t = Eigen::Vector3d::Zero();
  size_t best_inliers = 0;
  double best_cost = INFINITY;

  auto evaluate_pair = [&](size_t ia, size_t ib) {
    const Eigen::Vector3d du = rotated[ib] - rotated[ia];
    const Eigen::Vector3d dp = targets[ib] - targets[ia];
    const double len_u = du.norm(), len_p = dp.norm();
    if (len_u <= 1e-6 || len_p < min_baseline)
      return;
    if (du.dot(dp) / (len_u * len_p) < cos_dir_limit)
      return;
    const double s = ids.size() == 2 ? (len_p / len_u) : (du.dot(dp) / (len_u * len_u));
    if (!(s > 0.0) || !std::isfinite(s))
      return;
    const Eigen::Vector3d t = 0.5 * (targets[ia] + targets[ib]) - s * 0.5 * (rotated[ia] + rotated[ib]);
    size_t count = 0;
    double cost = 0.0;
    for (size_t k = 0; k < ids.size(); ++k) {
      const double e = (s * rotated[k] + t - targets[k]).norm();
      if (e <= NavigationGate) {
        ++count;
        cost += e * e;
      } else {
        cost += NavigationGate * NavigationGate;
      }
    }
    if (count > best_inliers || (count == best_inliers && cost < best_cost)) {
      best_inliers = count;
      best_cost = cost;
      best_scale = s;
      best_t = t;
    }
  };

  if (good_rot.size() <= 32) {
    for (size_t a = 0; a < good_rot.size(); ++a)
      for (size_t b = a + 1; b < good_rot.size(); ++b)
        evaluate_pair(good_rot[a], good_rot[b]);
  } else {
    std::mt19937 rng(0);
    std::uniform_int_distribution<size_t> pick(0, good_rot.size() - 1);
    for (size_t trial = 0; trial < 512; ++trial) {
      const size_t a = pick(rng);
      size_t b = pick(rng);
      if (a == b)
        continue;
      evaluate_pair(good_rot[a], good_rot[b]);
    }
  }
  if (best_inliers < 2)
    return std::nullopt;

  // Closed-form 4-DOF refinement on the consensus inliers.
  std::vector<size_t> consensus;
  for (size_t k = 0; k < ids.size(); ++k)
    if ((best_scale * rotated[k] + best_t - targets[k]).norm() <= NavigationGate)
      consensus.push_back(k);
  if (consensus.size() < 2)
    return std::nullopt;

  double final_scale = best_scale;
  Eigen::Vector3d final_t = best_t;
  if (consensus.size() >= 3) {
    Eigen::Vector3d mu_u = Eigen::Vector3d::Zero(), mu_p = Eigen::Vector3d::Zero();
    for (size_t k : consensus) {
      mu_u += rotated[k];
      mu_p += targets[k];
    }
    mu_u /= double(consensus.size());
    mu_p /= double(consensus.size());
    double num = 0.0, den = 0.0;
    for (size_t k : consensus) {
      const Eigen::Vector3d du = rotated[k] - mu_u;
      const Eigen::Vector3d dp = targets[k] - mu_p;
      num += du.dot(dp);
      den += du.squaredNorm();
    }
    if (den <= 1e-12 || !(num > 0.0))
      return std::nullopt;
    final_scale = num / den;
    final_t = mu_p - final_scale * mu_u;
  }

  // Verify the final inlier span along the trajectory is non-trivial.
  double max_span = 0.0;
  for (size_t a = 0; a < consensus.size(); ++a)
    for (size_t b = a + 1; b < consensus.size(); ++b)
      max_span = std::max(max_span, (targets[consensus[a]] - targets[consensus[b]]).norm());
  if (max_span < min_baseline || !(final_scale > 0.0) || !final_t.allFinite())
    return std::nullopt;

  return Similarity{final_scale, q_mean, final_t};
}


namespace {
bool RefineNearRotation(const std::vector<Measurement>& ra, const std::vector<Measurement>& rb,
                        const std::vector<size_t>& inliers, const Eigen::Matrix3d& R_prior,
                        double sigma_rad, double radius_px, Eigen::Matrix3d& R_inout,
                        Eigen::Vector3d& t_inout) {
  if (inliers.size() < 5 || t_inout.norm() < 1e-12)
    return false;
  const int n = int(inliers.size());
  const size_t m = size_t(n) + 3;
  const double inv_r = 1.0 / std::max(radius_px, 1e-12);
  const Eigen::AngleAxisd aa0(R_inout * R_prior.transpose());
  const Eigen::Vector3d d0 = aa0.angle() * aa0.axis();
  double x[5] = {d0.x(), d0.y(), d0.z(), 0.0, 0.0};
  Eigen::Vector3d t0 = t_inout.normalized();
  Eigen::Vector3d tu, tv;
  auto tangent_basis = [&]() {
    const Eigen::Vector3d ax =
        std::abs(t0.x()) < .9 ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitY();
    tu = ax.cross(t0).normalized();
    tv = t0.cross(tu);
  };
  tangent_basis();
  auto t_at = [&](const double* q) {
    return (t0 + q[3] * tu + q[4] * tv).normalized();
  };
  auto eval_at = [&](const double* q, std::vector<double>& e) {
    const Eigen::Matrix3d R = ExpSO3({q[0], q[1], q[2]}) * R_prior;
    const Eigen::Matrix3d E = CrossMatrix(t_at(q)) * R;
    e.resize(m);
    for (int k = 0; k < n; ++k)
      e[size_t(k)] = inv_r * EpipolarSigned(E, ra[inliers[size_t(k)]], rb[inliers[size_t(k)]]);
    for (int i = 0; i < 3; ++i)
      e[size_t(n) + i] = sigma_rad > 0 ? q[i] / sigma_rad : 0.0;
  };
  auto robust_cost = [&](const std::vector<double>& e) {
    double c = 0;
    for (int k = 0; k < n; ++k)
      c += std::log1p(e[size_t(k)] * e[size_t(k)]);
    for (int i = 0; i < 3; ++i)
      c += e[size_t(n) + i] * e[size_t(n) + i];
    return c;
  };
  std::vector<double> e0, ep, em, w(m, 1.0);
  std::vector<Eigen::Matrix<double, 5, 1>> J(m);
  eval_at(x, e0);
  double c0 = robust_cost(e0);
  double lambda = 1e-3;
  for (int it = 0; it < 15; ++it) {
    for (int k = 0; k < n; ++k)
      w[size_t(k)] = 1.0 / (1.0 + e0[size_t(k)] * e0[size_t(k)]);
    for (int p = 0; p < 5; ++p) {
      const double h = 1e-6;
      double xp[5], xm[5];
      std::copy_n(x, 5, xp);
      std::copy_n(x, 5, xm);
      xp[p] += h;
      xm[p] -= h;
      eval_at(xp, ep);
      eval_at(xm, em);
      for (size_t k = 0; k < m; ++k)
        J[k][p] = (ep[k] - em[k]) / (2.0 * h);
    }
    Eigen::Matrix<double, 5, 5> H = Eigen::Matrix<double, 5, 5>::Zero();
    Eigen::Matrix<double, 5, 1> g = Eigen::Matrix<double, 5, 1>::Zero();
    for (size_t k = 0; k < m; ++k) {
      H.noalias() += w[k] * J[k] * J[k].transpose();
      g.noalias() += w[k] * J[k] * e0[k];
    }
    bool accepted = false;
    for (int tries = 0; tries < 6 && !accepted; ++tries) {
      Eigen::Matrix<double, 5, 5> A = H;
      for (int a = 0; a < 5; ++a)
        A(a, a) += lambda * std::max(H(a, a), 1e-12);
      const Eigen::LDLT<Eigen::Matrix<double, 5, 5>> ldlt(A);
      if (ldlt.info() != Eigen::Success) {
        lambda *= 10.0;
        continue;
      }
      const Eigen::Matrix<double, 5, 1> d = ldlt.solve(-g);
      if (!d.allFinite()) {
        lambda *= 10.0;
        continue;
      }
      double xn[5];
      for (int k = 0; k < 5; ++k)
        xn[k] = x[k] + d[k];
      eval_at(xn, ep);
      const double c1 = robust_cost(ep);
      if (c1 < c0) {
        const double drop = (c0 - c1) / std::max(c0, 1e-300);
        for (int k = 0; k < 3; ++k)
          x[k] = xn[k];
        t0 = t_at(xn);
        x[3] = x[4] = 0.0;
        tangent_basis();
        e0.swap(ep);
        c0 = c1;
        lambda = std::max(lambda * 0.3, 1e-9);
        accepted = true;
        if (drop < 1e-6)
          it = 15;
      } else {
        lambda *= 10.0;
      }
    }
    if (!accepted)
      break;
  }
  const Eigen::Matrix3d R_out = ExpSO3({x[0], x[1], x[2]}) * R_prior;
  if (!R_out.allFinite() || !t0.allFinite())
    return false;
  R_inout = R_out;
  t_inout = t0;
  return true;
}

}  // namespace

Pair VerifyKnownRotation(const Scene& scene, const Reconstruction& model, const MatchSet& matches,
                         const Eigen::Matrix3d& R_prior, const Pose* free_pose) {
  Pair result{matches.a, matches.b};
  if (matches.matches.size() < 24)
    return result;
  const auto& ca = model.cameras[scene.images[matches.a].camera];
  const auto& cb = model.cameras[scene.images[matches.b].camera];
  std::vector<Measurement> ra, rb;
  std::vector<Eigen::Vector3d> epipolar_normals;
  ra.reserve(matches.matches.size());
  rb.reserve(matches.matches.size());
  epipolar_normals.reserve(matches.matches.size());
  for (const auto& m : matches.matches) {
    const auto x = Measure(ca, model.images[matches.a].pixels.at(m.a));
    const auto y = Measure(cb, model.images[matches.b].pixels.at(m.b));
    ra.push_back(x);
    rb.push_back(y);
    epipolar_normals.push_back(y.ray.cross(R_prior * x.ray));
  }
  const double focal = (ca.params[0] + ca.params[1] + cb.params[0] + cb.params[1]) / 4;
  constexpr double rot_sigma_rad = 1.5 * Pi / 180.0;
  const double loose_px = std::min(30.0, 3.0 + rot_sigma_rad * focal);
  const double loose_sq = loose_px * loose_px;
  Eigen::Vector3d best_t = Eigen::Vector3d::Zero();
  size_t best_loose = 0;
  double best_loose_cost = INFINITY;
  auto score_t = [&](const Eigen::Vector3d& t) {
    const Eigen::Matrix3d E = CrossMatrix(t) * R_prior;
    size_t support = 0;
    double cost = 0;
    for (size_t i = 0; i < ra.size(); ++i) {
      const double err = EpipolarSquared(E, ra[i], rb[i]);
      support += err <= loose_sq;
      cost += std::min(err, loose_sq);
    }
    if (support > best_loose || (support == best_loose && cost < best_loose_cost)) {
      best_loose = support;
      best_loose_cost = cost;
      best_t = t;
    }
  };
  const uint32_t seed = matches.a * 73856093u ^ matches.b * 19349663u ^ 0x517cc1b7u;
  std::mt19937 rng(seed);
  std::uniform_int_distribution<size_t> choose(0, ra.size() - 1);
  size_t trials = 256;
  for (size_t trial = 0; trial < trials; ++trial) {
    const size_t i = choose(rng);
    size_t j = 0;
    do {
      j = choose(rng);
    } while (j == i);
    const Eigen::Vector3d t = epipolar_normals[i].cross(epipolar_normals[j]);
    const double norm = t.norm();
    if (norm < 1e-10)
      continue;
    score_t(t / norm);
    if (best_loose >= 24) {
      const double success = std::pow(double(best_loose) / ra.size(), 2);
      const double needed = success >= 1 ? 32 : std::ceil(std::log(.001) / std::log1p(-success));
      trials = std::min(trials, size_t(std::clamp(needed, 32., 256.)));
    }
  }
  auto eval_strict = [&](const Eigen::Matrix3d& R_cand, const Eigen::Vector3d& t_cand,
                         size_t& support, double& cost) {
    const Eigen::Matrix3d E = CrossMatrix(t_cand) * R_cand;
    support = 0;
    cost = 0;
    for (size_t i = 0; i < ra.size(); ++i) {
      const double err = EpipolarSquared(E, ra[i], rb[i]);
      support += err <= 9.0;
      cost += std::min(err, 9.0);
    }
  };

  Eigen::Matrix3d R_best = R_prior;
  Eigen::Vector3d t_best = best_t;
  bool have_refined = false;
  size_t best_strict = 0;
  double best_strict_cost = INFINITY;
  if (best_loose >= 24) {
    std::vector<size_t> loose_inliers;
    const Eigen::Matrix3d E_loose = CrossMatrix(best_t) * R_prior;
    for (size_t i = 0; i < ra.size(); ++i)
      if (EpipolarSquared(E_loose, ra[i], rb[i]) <= loose_sq)
        loose_inliers.push_back(i);
    have_refined =
        RefineNearRotation(ra, rb, loose_inliers, R_prior, rot_sigma_rad, 3.0, R_best, t_best) &&
        RotationAngleDeg(R_best * R_prior.transpose()) <= 5.0;
    if (have_refined)
      eval_strict(R_best, t_best, best_strict, best_strict_cost);
  }
  if (free_pose &&
      RotationAngleDeg(free_pose->Rotation().toRotationMatrix() * R_prior.transpose()) <= 10.0) {
    Eigen::Matrix3d R_alt = free_pose->Rotation().toRotationMatrix();
    Eigen::Vector3d t_alt = free_pose->Translation();
    if (t_alt.norm() >= 1e-12) {
      t_alt.normalize();
      const Eigen::Matrix3d E_free = CrossMatrix(t_alt) * R_alt;
      std::vector<size_t> free_inliers;
      for (size_t i = 0; i < ra.size(); ++i)
        if (EpipolarSquared(E_free, ra[i], rb[i]) <= 9.0)
          free_inliers.push_back(i);
      if (free_inliers.size() < 24) {
        free_inliers.clear();
        for (size_t i = 0; i < ra.size(); ++i)
          if (EpipolarSquared(E_free, ra[i], rb[i]) <= loose_sq)
            free_inliers.push_back(i);
      }
      if (free_inliers.size() >= 6 &&
          RefineNearRotation(ra, rb, free_inliers, R_prior, rot_sigma_rad, 3.0, R_alt, t_alt) &&
          RotationAngleDeg(R_alt * R_prior.transpose()) <= 5.0) {
        size_t alt_strict = 0;
        double alt_cost = INFINITY;
        eval_strict(R_alt, t_alt, alt_strict, alt_cost);
        if (!have_refined || alt_strict > best_strict ||
            (alt_strict == best_strict && alt_cost < best_strict_cost)) {
          have_refined = true;
          R_best = R_alt;
          t_best = t_alt;
          best_strict = alt_strict;
          best_strict_cost = alt_cost;
        }
      }
    }
  }
  if (!have_refined || best_strict < 24)
    return result;

  const Eigen::Matrix3d E_final = CrossMatrix(t_best) * R_best;
  std::vector<uint8_t> strict_mask(ra.size(), 0);
  for (size_t i = 0; i < ra.size(); ++i)
    strict_mask[i] = EpipolarSquared(E_final, ra[i], rb[i]) <= 9.0 ? 1 : 0;

  const Pose origin;
  const Eigen::Quaterniond q_best(R_best);
  std::vector<Match> best_inliers;
  std::vector<double> best_angles;
  Pose best_pose;
  for (double sign : {1.0, -1.0}) {
    Pose cand;
    cand.Set(q_best, sign * t_best);
    std::vector<Match> inliers;
    std::vector<double> angles;
    for (size_t i = 0; i < matches.matches.size(); ++i) {
      if (!strict_mask[i])
        continue;
      const auto& m = matches.matches[i];
      const auto& xa = model.images[matches.a].pixels[m.a];
      const auto& xb = model.images[matches.b].pixels[m.b];
      Eigen::Vector3d point;
      if (Triangulate(origin, cand, ra[i].ray, rb[i].ray, point) &&
          (ca.Project(point) - xa).norm() <= 6 &&
          (cb.Project(cand.Apply(point)) - xb).norm() <= 6) {
        inliers.push_back(m);
        angles.push_back(
            std::acos(std::clamp(ra[i].ray.dot(q_best.conjugate() * rb[i].ray), -1., 1.)) *
            180.0 / Pi);
      }
    }
    if (inliers.size() > best_inliers.size()) {
      best_pose = cand;
      best_inliers = std::move(inliers);
      best_angles = std::move(angles);
    }
  }
  if (best_inliers.size() < 24)
    return result;
  result.relative = best_pose;
  result.inliers = std::move(best_inliers);
  result.angle = best_angles.empty() ? 0 : Quantile(best_angles, .5);
  return result;
}

// Each pair is verified independently with its own fixed seed, so the result does not depend on
// the thread count.
std::vector<Pair> VerifyPairs(const Scene& scene, const Reconstruction& model, const fs::path& work,
                              const std::vector<std::array<uint32_t, 2>>& candidates, int workers,
                              ImuPriorContext& imu) {
  std::vector<Pair> pairs(candidates.size());
  if (candidates.empty())
    return pairs;
  const auto archive_path = MatchesPath(work);
  const auto index = IndexMatchArchive(archive_path, false);
  std::atomic<size_t> next{0}, done{0};
  const int threads = std::min<int>(workers, int(candidates.size()));
  ParallelFor(size_t(threads), threads, 1, [&](size_t) {
    std::ifstream stream(archive_path, std::ios::binary);
    if (!stream)
      throw std::runtime_error("Cannot read match archive: " + archive_path.u8string());
    for (;;) {
      const size_t i = next.fetch_add(1);
      if (i >= candidates.size())
        break;
      const auto p = candidates[i];
      const auto it = index.find({p[0], p[1]});
      if (it == index.end())
        throw std::runtime_error("Missing match record in archive: " + std::to_string(p[0]) +
                                 "_" + std::to_string(p[1]));
      pairs[i] = Verify(scene, model, ReadMatchRecord(stream, it->second, p[0], p[1]));
      const auto n = done.fetch_add(1) + 1;
      if (n % 500 == 0)
        Log("Geometry " + std::to_string(n) + "/" + std::to_string(candidates.size()));
    }
  });
  imu.CalibrateHandEye(scene, pairs);
  if (imu.verified[0] || imu.verified[1]) {
    std::vector<size_t> check_indices;
    std::vector<Eigen::Matrix3d> check_priors;
    std::vector<double> check_angles;
    for (size_t i = 0; i < pairs.size(); ++i) {
      Eigen::Matrix3d R_prior;
      if (!imu.RelativeRotation(scene, candidates[i][0], candidates[i][1], R_prior))
        continue;
      if (pairs[i].inliers.empty()) {
        check_indices.push_back(i);
        check_priors.push_back(R_prior);
        check_angles.push_back(0.0);
      } else {
        const double angle_err =
            RotationAngleDeg(pairs[i].relative.Rotation().toRotationMatrix() * R_prior.transpose());
        if (angle_err > 3.0) {
          check_indices.push_back(i);
          check_priors.push_back(R_prior);
          check_angles.push_back(angle_err);
        }
      }
    }
    imu.pairs_checked = check_indices.size();
    if (!check_indices.empty()) {
      enum class Outcome : uint8_t { Unchanged = 0, Rescued = 1, Overruled = 2, Rejected = 3 };
      std::vector<Outcome> outcomes(check_indices.size(), Outcome::Unchanged);
      std::atomic<size_t> next_check{0};
      const int check_threads = std::min<int>(workers, int(check_indices.size()));
      ParallelFor(size_t(check_threads), check_threads, 1, [&](size_t) {
        std::ifstream stream(archive_path, std::ios::binary);
        if (!stream)
          throw std::runtime_error("Cannot read match archive: " + archive_path.u8string());
        for (;;) {
          const size_t k = next_check.fetch_add(1);
          if (k >= check_indices.size())
            break;
          const size_t idx = check_indices[k];
          const auto p = candidates[idx];
          const auto it = index.find({p[0], p[1]});
          if (it == index.end())
            throw std::runtime_error("Missing match record in archive: " + std::to_string(p[0]) +
                                     "_" + std::to_string(p[1]));
          const auto matches = ReadMatchRecord(stream, it->second, p[0], p[1]);
          if (pairs[idx].inliers.empty()) {
            Pair known = VerifyKnownRotation(scene, model, matches, check_priors[k], nullptr);
            if (!known.inliers.empty()) {
              pairs[idx] = std::move(known);
              outcomes[k] = Outcome::Rescued;
            }
          } else {
            Pair known = VerifyKnownRotation(scene, model, matches, check_priors[k],
                                             &pairs[idx].relative);
            const double angle_err = check_angles[k];
            if (!known.inliers.empty() &&
                (known.inliers.size() * 10 >= pairs[idx].inliers.size() * 7 || angle_err > 6.0)) {
              pairs[idx] = std::move(known);
              outcomes[k] = Outcome::Overruled;
            } else if (known.inliers.empty() && angle_err > 6.0) {
              pairs[idx].inliers.clear();
              outcomes[k] = Outcome::Rejected;
            }
          }
        }
      });
      for (Outcome o : outcomes) {
        if (o == Outcome::Rescued)
          ++imu.pairs_rescued;
        else if (o == Outcome::Overruled)
          ++imu.pairs_overruled;
        else if (o == Outcome::Rejected)
          ++imu.pairs_rejected;
      }
      Log("IMU verification pass: checked " + std::to_string(imu.pairs_checked) + ", rescued " +
          std::to_string(imu.pairs_rescued) + ", overruled " +
          std::to_string(imu.pairs_overruled) + ", rejected " +
          std::to_string(imu.pairs_rejected));
    }
  }
  return pairs;
}

}  // namespace geosun
