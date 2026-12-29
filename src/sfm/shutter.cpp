#include "sfm/shutter_internal.h"
#include "sfm/sfm_internal.h"
#include "alignment/alignment.h"
#include "core/hardware_profile.h"
#include "geometry/solvers.h"
#include "io/cache.h"
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <atomic>
#include <fstream>
#include <iterator>
#include <map>
#include <numeric>
#include <optional>
#include <set>

namespace geosun {
namespace {
constexpr size_t MinimumImageHoldout = 16;
constexpr double MinimumExplainedRotation = .1;
}  // namespace

namespace {
bool HasPositiveReferenceDepth(const Reconstruction& model, const ModelPoint& point,
                               double min_depth = 1e-3, double min_range = MinShutterRangeM) {
  return point.xyz.allFinite() &&
         std::all_of(point.track.begin(), point.track.end(), [&](const Observation& o) {
           if (!model.images[o.image].registered)
             return false;
           const Eigen::Vector3d v = model.images[o.image].pose.Apply(point.xyz);
           return v.allFinite() && v.z() > min_depth && v.norm() >= min_range;
         });
}
bool HasPositiveShutterDepth(const Reconstruction& model, const ShutterMotion& motion,
                             const ModelPoint& point, double min_depth = 1e-3,
                             double min_range = MinShutterRangeM) {
  return HasPositiveReferenceDepth(model, point, min_depth, min_range) &&
         std::all_of(point.track.begin(), point.track.end(), [&](const Observation& o) {
           const Eigen::Vector3d v = Exposed(model, motion, o, point.xyz);
           return v.allFinite() && v.z() > min_depth && v.norm() >= min_range;
         });
}
}  // namespace

// Readout rotation predicted by the readout time and the camera rotation rate. With verified IMU
// attitude the rate is the instantaneous 200 Hz rate at the exposure (+-20 ms), in the same sign
// convention as the ImuShutterRotation prior; otherwise it is the rotation between neighbouring
// exposures of the same lens. Exposures 0.8 s apart on a hand-held walk average away most of the
// rotation during a 20-50 ms readout (小场景: explained 0.02 for a lens whose readout cut the
// held-out error), so the neighbour rate is only the fallback. The readout time comes mainly from
// the translation term, so agreement is a physical check on it.
Json ReadoutConsistency(const Scene& scene, const Reconstruction& model,
                        const ShutterMotion& motion,
                        const std::vector<Eigen::Vector3d>& imu_omega, bool& consistent) {
  if (!imu_omega.empty() && imu_omega.size() != model.images.size())
    throw std::runtime_error("IMU angular velocity count differs from image count");
  Json lenses = Json::array();
  consistent = true;
  for (uint32_t lens = 0; lens < 2; ++lens) {
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < model.images.size(); ++i)
      if (model.images[i].registered && model.images[i].camera == lens)
        ids.push_back(i);
    std::sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) {
      return ExposureTime(scene.images[a]) < ExposureTime(scene.images[b]);
    });
    double wo = 0, oo = 0, ww = 0;
    std::vector<double> rates, rotations;
    auto add = [&](uint32_t i, const Eigen::Vector3d& omega) {
      const auto& w = motion.rotation[i];
      wo += w.dot(omega);
      oo += omega.squaredNorm();
      ww += w.squaredNorm();
      rates.push_back(omega.norm() * 180 / Pi);
      rotations.push_back(w.norm() * 180 / Pi);
    };
    if (!imu_omega.empty()) {
      for (const uint32_t i : ids)
        if (imu_omega[i].allFinite())
          add(i, model.images[i].pose.Rotation() * imu_omega[i]);
    } else {
      for (size_t k = 1; k + 1 < ids.size(); ++k) {
        const uint32_t a = ids[k - 1], i = ids[k], b = ids[k + 1];
        const double dt = ExposureTime(scene.images[b]) - ExposureTime(scene.images[a]);
        if (dt <= 0 || dt > 3)
          continue;
        const Eigen::AngleAxisd relative(model.images[b].pose.Rotation() *
                                         model.images[a].pose.Rotation().conjugate());
        add(i, relative.angle() * relative.axis() / dt);
      }
    }
    if (ids.empty())
      continue;
    const double readout = motion.readout[lens];
    const double explained =
        ww > 0 ? 1 - (ww - 2 * readout * wo + readout * readout * oo) / ww : 0;
    const bool passed = rates.size() >= 20 && explained >= MinimumExplainedRotation;
    consistent = consistent && passed;
    lenses.push_back({{"camera", lens},
                      {"rate_source", imu_omega.empty() ? "neighbouring exposures" : "imu"},
                      {"images", ids.size()},
                      {"rate_samples", rates.size()},
                      {"readout_s", readout},
                      {"rotation_fit_readout_s", oo > 0 ? wo / oo : 0},
                      {"explained_rotation", explained},
                      {"rotation_rate_deg_s", Statistics(rates)},
                      {"readout_rotation_deg", Statistics(rotations)},
                      {"passed", passed}});
  }
  return lenses;
}

namespace {
struct HoldoutErrors {
  std::vector<double> all;
  std::map<uint32_t, std::vector<double>> images;
  void Add(uint32_t image, double error) {
    all.push_back(error);
    images[image].push_back(error);
  }
};
}  // namespace

namespace {
std::array<double, 2> VerifyImuAttitude(const Scene& scene, const Reconstruction& model,
                                        const ExposureKinematics& kinematics, bool& verified) {
  std::array<double, 2> medians{-1., -1.};
  verified = false;
  if (!kinematics.has_attitude || kinematics.body_rotation.size() != model.images.size())
    return medians;
  size_t verified_lenses = 0;
  for (uint32_t cid = 0; cid < 2; ++cid) {
    const auto res = EvaluateLensImuConsistency(scene, model, kinematics.body_rotation, cid);
    if (!res.sufficient)
      continue;
    medians[cid] = res.global_median_deg;
    if (!res.verified)
      return medians;
    ++verified_lenses;
  }
  verified = verified_lenses > 0;
  return medians;
}
}  // namespace

namespace {
std::vector<RigFrame> BuildRigFrames(const Scene& scene, const ShutterInputs& inputs,
                                     std::string& rig_mode) {
  return BuildRigFrames(scene, inputs.kinematics, inputs.imu_attitude_verified, rig_mode);
}
}  // namespace

size_t ReanchorRigOutliers(const Scene& scene, Reconstruction& model, const ShutterInputs& inputs,
                           int workers) {
  Pose rig;
  if (inputs.frames.empty() || inputs.navigation.size() != model.images.size() ||
      scene.images.size() != model.images.size() || !RigExtrinsic(model, inputs.frames, rig))
    return 0;
  std::array<Eigen::Vector3d, 2> nav_bias{Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
  std::array<bool, 2> has_bias{false, false};
  for (uint32_t cam = 0; cam < 2; ++cam) {
    std::array<std::vector<double>, 3> diffs;
    for (uint32_t i = 0; i < model.images.size(); ++i)
      if (model.images[i].registered && model.images[i].camera == cam &&
          inputs.navigation[i].allFinite()) {
        const Eigen::Vector3d d =
            model.images[i].pose.Rotation() * (model.images[i].pose.Center() - inputs.navigation[i]);
        for (int k = 0; k < 3; ++k)
          diffs[k].push_back(d[k]);
      }
    if (diffs[0].size() >= 8) {
      nav_bias[cam] = {Quantile(diffs[0], .5), Quantile(diffs[1], .5), Quantile(diffs[2], .5)};
      has_bias[cam] = true;
    }
  }
  // Measure per-image outlier deviation relative to same-lens temporal neighbors when available so
  // bent-SLAM segments (>0.2 m smooth drift) still identify which lens actually jumped off-rig.
  std::array<std::vector<std::pair<double, uint32_t>>, 2> by_lens;
  std::vector<Eigen::Vector3d> img_drift(model.images.size(), Eigen::Vector3d::Zero());
  for (uint32_t i = 0; i < model.images.size(); ++i) {
    if (!model.images[i].registered || !inputs.navigation[i].allFinite())
      continue;
    img_drift[i] = model.images[i].pose.Center() - inputs.navigation[i];
    if (model.images[i].camera < 2)
      by_lens[model.images[i].camera].emplace_back(ExposureTime(scene.images[i]), i);
  }
  std::vector<double> local_dev(model.images.size(), -1.0);
  std::vector<Eigen::Vector3d> local_med(model.images.size(), Eigen::Vector3d::Zero());
  std::vector<uint8_t> has_local_med(model.images.size(), 0);
  for (uint32_t cam = 0; cam < 2; ++cam) {
    auto& seq = by_lens[cam];
    std::sort(seq.begin(), seq.end());
    for (size_t k = 0; k < seq.size(); ++k) {
      const uint32_t id = seq[k].second;
      const double t_id = seq[k].first;
      std::array<std::vector<double>, 3> nb_axes;
      for (int off = -2; off <= 2; ++off) {
        if (off == 0)
          continue;
        const int j = int(k) + off;
        if (j < 0 || size_t(j) >= seq.size())
          continue;
        if (std::abs(seq[size_t(j)].first - t_id) > 10.0)
          continue;
        const Eigen::Vector3d& dv = img_drift[seq[size_t(j)].second];
        for (int a = 0; a < 3; ++a)
          nb_axes[size_t(a)].push_back(dv[a]);
      }
      if (nb_axes[0].size() >= 2) {
        const Eigen::Vector3d med(Quantile(nb_axes[0], .5), Quantile(nb_axes[1], .5),
                                  Quantile(nb_axes[2], .5));
        local_med[id] = med;
        has_local_med[id] = 1;
        local_dev[id] = (img_drift[id] - med).norm();
      }
    }
  }
  auto global_dev = [&](uint32_t id) {
    const Eigen::Vector3d raw = img_drift[id];
    const uint32_t cam = model.images[id].camera;
    if (!has_bias[cam])
      return raw.norm();
    return (raw - model.images[id].pose.Rotation().conjugate() * nav_bias[cam]).norm();
  };
  std::set<uint32_t> moved;
  double max_shift = 0;
  for (const auto& f : inputs.frames) {
    if (!model.images[f.left].registered || !model.images[f.right].registered ||
        !inputs.navigation[f.left].allFinite() || !inputs.navigation[f.right].allFinite())
      continue;
    const Pose pred_r = PredictCompanionPose(model.images[f.left].pose, rig, f, true);
    const double err_pos = (model.images[f.right].pose.Center() - pred_r.Center()).norm();
    const double err_rot = model.images[f.right].pose.Rotation().angularDistance(pred_r.Rotation());
    const bool large_rot = err_rot > 1.5 * Pi / 180;
    if (err_pos <= .025 && !large_rot)
      continue;
    // Never mix local neighbor deviation (cm scale) against global drift (up to 5 m on bent SLAM):
    // compare local-vs-local when both have same-lens neighbors, inspect the known side directly
    // when only one lens has neighbors, and fall back to global-vs-global only when neither does.
    bool move_right = false;
    Pose snapped;
    const bool has_l = has_local_med[f.left] != 0;
    const bool has_r = has_local_med[f.right] != 0;
    if (has_l && has_r) {
      move_right = local_dev[f.right] > local_dev[f.left];
      const uint32_t target = move_right ? f.right : f.left;
      const uint32_t anchor = move_right ? f.left : f.right;
      snapped = PredictCompanionPose(model.images[anchor].pose, rig, f, move_right);
      if (!large_rot) {
        const double after_dev =
            ((snapped.Center() - inputs.navigation[target]) - local_med[target]).norm();
        if (local_dev[target] <= .025 || after_dev >= 0.75 * local_dev[target])
          continue;
      }
    } else if (has_l != has_r) {
      const bool known_is_right = has_r;
      const uint32_t known = known_is_right ? f.right : f.left;
      const uint32_t orphan = known_is_right ? f.left : f.right;
      const Pose snap_known =
          PredictCompanionPose(model.images[orphan].pose, rig, f, known_is_right);
      const double after_known =
          ((snap_known.Center() - inputs.navigation[known]) - local_med[known]).norm();
      if (local_dev[known] > .025 && after_known < 0.75 * local_dev[known]) {
        move_right = known_is_right;
        snapped = snap_known;
      } else if (local_dev[known] <= .025 || large_rot) {
        move_right = !known_is_right;
        snapped = PredictCompanionPose(model.images[known].pose, rig, f, move_right);
      } else {
        continue;
      }
    } else {
      move_right = global_dev(f.right) > global_dev(f.left);
      const uint32_t anchor = move_right ? f.left : f.right;
      snapped = PredictCompanionPose(model.images[anchor].pose, rig, f, move_right);
    }
    const uint32_t target = move_right ? f.right : f.left;
    const uint32_t anchor = move_right ? f.left : f.right;
    const Eigen::Vector3d dv_anchor =
        model.images[anchor].pose.Center() - inputs.navigation[anchor];
    if (((snapped.Center() - inputs.navigation[target]) - dv_anchor).norm() < NavigationGate) {
      max_shift = std::max(max_shift, (snapped.Center() - model.images[target].pose.Center()).norm());
      model.images[target].pose = snapped;
      moved.insert(target);
    }
  }
  if (moved.empty())
    return 0;
  std::vector<uint64_t> touched;
  for (uint64_t id = 0; id < model.points.size(); ++id) {
    auto& p = model.points[id];
    if (p.track.size() < 2 ||
        !std::any_of(p.track.begin(), p.track.end(), [&](const Observation& o) {
          return moved.count(o.image) != 0;
        }))
      continue;
    if (!HasPositiveReferenceDepth(model, p)) {
      p.error = 1e6;
      continue;
    }
    touched.push_back(id);
  }
  const double max_point_shift = std::max(5.0, 4.0 * max_shift);
  ParallelFor(touched.size(), std::max(1, workers), 64, [&](size_t k) {
    auto& p = model.points[touched[k]];
    Eigen::Vector3d candidate = p.xyz;
    bool accepted = false;
    try {
      RefinePoint(model, p.track, candidate);
      if (candidate.allFinite() && (candidate - p.xyz).norm() <= max_point_shift) {
        accepted = true;
        for (const auto& o : p.track) {
          const Eigen::Vector3d v = model.images[o.image].pose.Apply(candidate);
          if (!v.allFinite() || v.z() <= 1e-3 || v.norm() < MinShutterRangeM) {
            accepted = false;
            break;
          }
        }
      }
    } catch (const std::runtime_error&) {
      accepted = false;
    }
    if (accepted)
      p.xyz = candidate;
    p.error = model.PointError(p);
  });
  return moved.size();
}
namespace {
void RotateVelocitiesForReanchored(const Reconstruction& source, const Reconstruction& model,
                                   std::vector<Eigen::Vector3d>& velocity) {
  for (uint32_t i = 0; i < model.images.size(); ++i)
    if (model.images[i].registered)
      velocity[i] =
          (model.images[i].pose.Rotation() * source.images[i].pose.Rotation().conjugate()) *
          velocity[i];
}
Json MergeShutterTracksWithIndex(const fs::path& matches_path, const MatchArchiveIndex& index,
                                 Reconstruction& model, const ShutterMotion& motion, int workers) {
  const auto started = Clock::now();
  constexpr double PreGatePx = 9.0;
  constexpr double VerifyGatePx = 4.5;
  const int safe_workers = std::max(1, workers);

  std::vector<std::pair<std::pair<uint32_t, uint32_t>, uint64_t>> active_pairs;
  active_pairs.reserve(index.size());
  for (const auto& entry : index) {
    const uint32_t a = entry.first.first, b = entry.first.second;
    if (a < model.images.size() && b < model.images.size() && model.images[a].registered &&
        model.images[b].registered)
      active_pairs.push_back(entry);
  }
  if (active_pairs.empty())
    return {{"merged_points", 0},
            {"merged_components", 0},
            {"candidate_components", 0},
            {"seconds", Seconds(started)}};
  std::sort(active_pairs.begin(), active_pairs.end(),
            [](const auto& x, const auto& y) { return x.second < y.second; });

  const size_t read_threads = std::min<size_t>(size_t(safe_workers), active_pairs.size());
  std::vector<std::map<std::pair<uint64_t, uint64_t>, size_t>> thread_votes(read_threads);
  std::atomic<size_t> next_pair{0};
  ParallelFor(read_threads, int(read_threads), 1, [&](size_t tid) {
    std::ifstream stream(matches_path, std::ios::binary);
    if (!stream)
      throw std::runtime_error("Cannot read matches archive during shutter track merge");
    auto& local_votes = thread_votes[tid];
    for (;;) {
      const size_t k = next_pair.fetch_add(1);
      if (k >= active_pairs.size())
        break;
      const uint32_t a = active_pairs[k].first.first, b = active_pairs[k].first.second;
      const auto ms = ReadMatchRecord(stream, active_pairs[k].second, a, b);
      const auto& img_a = model.images[a];
      const auto& img_b = model.images[b];
      for (const auto& m : ms.matches) {
        if (m.a >= img_a.points.size() || m.b >= img_b.points.size() ||
            m.a >= img_a.pixels.size() || m.b >= img_b.pixels.size())
          continue;
        const uint64_t pa = img_a.points[m.a], pb = img_b.points[m.b];
        if (pa == NoPoint || pb == NoPoint || pa == pb || pa >= model.points.size() ||
            pb >= model.points.size())
          continue;
        if (model.points[pa].track.empty() || model.points[pb].track.empty())
          continue;
        const double ea = ShutterError(model, motion, {b, m.b}, model.points[pa].xyz);
        if (!std::isfinite(ea) || ea > PreGatePx)
          continue;
        const double eb = ShutterError(model, motion, {a, m.a}, model.points[pb].xyz);
        if (!std::isfinite(eb) || eb > PreGatePx)
          continue;
        const auto edge = pa < pb ? std::make_pair(pa, pb) : std::make_pair(pb, pa);
        ++local_votes[edge];
      }
    }
  });

  std::map<std::pair<uint64_t, uint64_t>, size_t> edge_votes;
  for (const auto& lv : thread_votes)
    for (const auto& [edge, count] : lv)
      edge_votes[edge] += count;
  if (edge_votes.empty())
    return {{"merged_points", 0},
            {"merged_components", 0},
            {"candidate_components", 0},
            {"seconds", Seconds(started)}};

  struct CandidateEdge {
    uint64_t a = 0, b = 0;
    size_t votes = 0;
  };
  std::vector<CandidateEdge> edges;
  edges.reserve(edge_votes.size());
  for (const auto& [edge, votes] : edge_votes)
    edges.push_back({edge.first, edge.second, votes});
  std::sort(edges.begin(), edges.end(), [](const CandidateEdge& x, const CandidateEdge& y) {
    if (x.votes != y.votes)
      return x.votes > y.votes;
    return x.a != y.a ? x.a < y.a : x.b < y.b;
  });

  // Deterministic conflict-free union-find over candidate point IDs.
  std::map<uint64_t, uint64_t> parent;
  std::map<uint64_t, std::vector<uint32_t>> comp_images;
  auto init_node = [&](uint64_t id) {
    if (parent.count(id))
      return;
    parent[id] = id;
    std::vector<uint32_t> imgs;
    imgs.reserve(model.points[id].track.size());
    for (const auto& o : model.points[id].track)
      imgs.push_back(o.image);
    std::sort(imgs.begin(), imgs.end());
    imgs.erase(std::unique(imgs.begin(), imgs.end()), imgs.end());
    comp_images.emplace(id, std::move(imgs));
  };
  auto find_root = [&](uint64_t id) {
    uint64_t r = id;
    while (parent[r] != r)
      r = parent[r];
    while (parent[id] != r) {
      const uint64_t next = parent[id];
      parent[id] = r;
      id = next;
    }
    return r;
  };
  for (const auto& e : edges) {
    init_node(e.a);
    init_node(e.b);
    uint64_t ra = find_root(e.a), rb = find_root(e.b);
    if (ra == rb)
      continue;
    if (comp_images[ra].size() < comp_images[rb].size() ||
        (comp_images[ra].size() == comp_images[rb].size() && rb < ra))
      std::swap(ra, rb);
    const auto& ia = comp_images[ra];
    const auto& ib = comp_images[rb];
    bool conflict = false;
    size_t p = 0, q = 0;
    while (p < ia.size() && q < ib.size()) {
      if (ia[p] == ib[q]) {
        conflict = true;
        break;
      }
      if (ia[p] < ib[q])
        ++p;
      else
        ++q;
    }
    if (conflict)
      continue;
    std::vector<uint32_t> merged_imgs;
    merged_imgs.reserve(ia.size() + ib.size());
    std::merge(ia.begin(), ia.end(), ib.begin(), ib.end(), std::back_inserter(merged_imgs));
    parent[rb] = ra;
    comp_images[ra] = std::move(merged_imgs);
    comp_images.erase(rb);
  }

  std::map<uint64_t, std::vector<uint64_t>> grouped;
  for (const auto& [id, _] : parent)
    grouped[find_root(id)].push_back(id);
  std::vector<std::vector<uint64_t>> components;
  for (auto& [_, members] : grouped) {
    if (members.size() < 2)
      continue;
    std::sort(members.begin(), members.end());
    components.push_back(std::move(members));
  }
  if (components.empty())
    return {{"merged_points", 0},
            {"merged_components", 0},
            {"candidate_components", 0},
            {"seconds", Seconds(started)}};

  struct MergeOutcome {
    bool valid = false;
    uint64_t winner = NoPoint;
    Eigen::Vector3d xyz = Eigen::Vector3d::Zero();
    std::vector<Observation> track;
  };
  std::vector<MergeOutcome> outcomes(components.size());
  ParallelFor(components.size(), safe_workers, 32, [&](size_t idx) {
    const auto& members = components[idx];
    uint64_t winner = members[0];
    std::map<uint32_t, uint32_t> image_feat;
    for (const uint64_t id : members) {
      const auto& pt = model.points[id];
      if (pt.track.size() > model.points[winner].track.size() ||
          (pt.track.size() == model.points[winner].track.size() && id < winner))
        winner = id;
      for (const auto& o : pt.track) {
        const auto ins = image_feat.emplace(o.image, o.feature);
        if (!ins.second && ins.first->second != o.feature)
          return;
      }
    }
    std::vector<Observation> track;
    track.reserve(image_feat.size());
    for (const auto& [img, feat] : image_feat)
      track.push_back({img, feat});
    Eigen::Vector3d candidate = model.points[winner].xyz;
    try {
      RefineShutterPoint(model, motion, track, candidate);
    } catch (const std::runtime_error&) {
      return;
    }
    if (!candidate.allFinite())
      return;
    for (const auto& o : track) {
      const Eigen::Vector3d ref = model.images[o.image].pose.Apply(candidate);
      const Eigen::Vector3d exp = Exposed(model, motion, o, candidate);
      if (!ref.allFinite() || !exp.allFinite() || ref.z() <= 1e-3 ||
          ref.norm() < MinShutterRangeM || exp.z() <= 1e-3 || exp.norm() < MinShutterRangeM)
        return;
      const double err = ShutterError(model, motion, o, candidate);
      if (!std::isfinite(err) || err > VerifyGatePx)
        return;
    }
    outcomes[idx] = {true, winner, candidate, std::move(track)};
  });

  size_t merged_points = 0;
  size_t merged_components = 0;
  for (size_t idx = 0; idx < components.size(); ++idx) {
    auto& out = outcomes[idx];
    if (!out.valid)
      continue;
    ++merged_components;
    for (const uint64_t id : components[idx]) {
      if (id != out.winner) {
        model.points[id].track.clear();
        ++merged_points;
      }
    }
    model.points[out.winner].xyz = out.xyz;
    model.points[out.winner].track = std::move(out.track);
    model.points[out.winner].error = ShutterPointError(model, motion, model.points[out.winner]);
    for (const auto& o : model.points[out.winner].track)
      model.images[o.image].points[o.feature] = out.winner;
  }
  return {{"merged_points", merged_points},
          {"merged_components", merged_components},
          {"candidate_components", components.size()},
          {"seconds", Seconds(started)}};
}
}  // namespace

// Rolling-shutter counterpart of SfM CompleteTracks: once rolling-shutter and rig-constrained BA
// resolves global-shutter cantilever drift, unify duplicate 3D tracks whose archived LoMa matches
// now agree under exact rolling-shutter projection.
Json MergeShutterTracks(const fs::path& work, Reconstruction& model, const ShutterMotion& motion,
                        int workers) {
  const auto matches_path = MatchesPath(work);
  if (work.empty() || !fs::exists(matches_path))
    throw std::runtime_error("Missing matches archive during shutter track merge: " +
                             matches_path.u8string());
  const auto index = IndexMatchArchive(matches_path, false);
  return MergeShutterTracksWithIndex(matches_path, index, model, motion, workers);
}

// Sanitizes a rolling-shutter model without mutating original photo pixels, pruning invalid/too-near
// observations under exact rolling-shutter projection and collecting the diagnostic pixel shift
// between exposed and reference-pose projections.
Reconstruction FinalizeShutterModel(const Reconstruction& model, const ShutterMotion& motion,
                                    int workers, std::vector<double>& shift) {
  const int effective_workers = workers > 0 ? workers : ActiveHardwareProfile().AutoWorkers();
  Reconstruction finalized = model;
  const size_t n = model.images.size();
  std::vector<std::vector<double>> shifts(n);
  ParallelFor(n, effective_workers, 4, [&](size_t i) {
    const auto& image = model.images[i];
    if (!image.registered)
      return;
    const auto& camera = model.cameras[image.camera];
    for (uint32_t k = 0; k < image.pixels.size(); ++k) {
      if (image.points[k] == NoPoint)
        continue;
      const Eigen::Vector3d& xyz = model.points[image.points[k]].xyz;
      const Eigen::Vector3d ref = image.pose.Apply(xyz);
      const Eigen::Vector3d exp = Exposed(model, motion, {uint32_t(i), k}, xyz);
      if (exp.allFinite() && ref.allFinite() && exp.z() > 1e-3 && ref.z() > 1e-3 &&
          exp.norm() >= MinShutterRangeM && ref.norm() >= MinShutterRangeM) {
        const double d = (camera.Project(exp) - camera.Project(ref)).norm();
        if (std::isfinite(d))
          shifts[i].push_back(d);
      }
    }
  });
  auto prune_point = [&](size_t idx) {
    auto& p = finalized.points[idx];
    if (p.track.empty()) {
      p.error = 0.;
      return;
    }
    p.track.erase(std::remove_if(p.track.begin(), p.track.end(),
                                 [&](const Observation& o) {
                                   const Eigen::Vector3d ref =
                                       finalized.images[o.image].pose.Apply(p.xyz);
                                   const Eigen::Vector3d exp = Exposed(finalized, motion, o, p.xyz);
                                   return !ref.allFinite() || !exp.allFinite() ||
                                          ref.z() <= 1e-3 || ref.norm() < MinShutterRangeM ||
                                          exp.z() <= 1e-3 || exp.norm() < MinShutterRangeM;
                                 }),
                  p.track.end());
    if (p.track.size() < 2) {
      p.track.clear();
      p.error = 0.;
    }
  };
  if (finalized.points.size() >= 1024 && effective_workers > 1) {
    ParallelFor(finalized.points.size(), effective_workers, 1024, prune_point);
  } else {
    for (size_t idx = 0; idx < finalized.points.size(); ++idx)
      prune_point(idx);
  }
  finalized.Filter(6., .5, effective_workers, &motion);
  shift.clear();
  for (const auto& rows : shifts)
    shift.insert(shift.end(), rows.begin(), rows.end());
  return finalized;
}
bool MotionStats(const Reconstruction& model, const ShutterMotion& motion,
                 std::vector<double>& rotation, std::vector<double>& translation) {
  rotation.clear();
  translation.clear();
  size_t registered = 0;
  size_t clamped_images = 0;
  for (uint32_t i = 0; i < model.images.size(); ++i)
    if (model.images[i].registered) {
      ++registered;
      rotation.push_back(motion.rotation[i].norm() * 180 / Pi);
      translation.push_back(std::abs(motion.readout[model.images[i].camera]) *
                            motion.velocity[i].norm());
      if (motion.rotation[i].cwiseAbs().maxCoeff() >= RotationBound * .999)
        ++clamped_images;
    }
  const size_t max_clamped = registered >= 20 ? std::max<size_t>(1, registered / 100) : 0;
  bool bounded = clamped_images <= max_clamped;
  for (uint32_t lens = 0; lens < 2; ++lens)
    bounded = bounded && std::abs(motion.readout[lens]) < ReadoutBound * .999;
  return bounded;
}

namespace {
struct AxisScreen {
  int axis = 1;
  bool consistent = false;
  std::array<double, 2> readout{};
  std::vector<double> explained;
  double cost_drop_ratio = 0;
  size_t tracks = 0;
  double seconds = 0;
  Json ToJson() const {
    return {{"readout_axis", axis ? "rows" : "columns"},
            {"consistent", consistent},
            {"readout_s", readout},
            {"explained_rotation", explained},
            {"cost_drop_ratio", cost_drop_ratio},
            {"tracks", tracks},
            {"seconds", seconds}};
  }
};
std::set<uint64_t> SelectScreenTracks(const Reconstruction& source,
                                      const std::set<uint64_t>& training) {
  auto by_length = [&](uint64_t a, uint64_t b) {
    const size_t sa = source.points[a].track.size();
    const size_t sb = source.points[b].track.size();
    return sa != sb ? sa > sb : a < b;
  };
  std::vector<uint64_t> pool;
  pool.reserve(training.size());
  for (uint64_t id : training)
    if (source.points[id].track.size() >= 3)
      pool.push_back(id);
  if (pool.empty())
    pool.assign(training.begin(), training.end());
  std::sort(pool.begin(), pool.end(), by_length);
  std::set<uint64_t> selected;
  std::vector<size_t> observations(source.images.size(), 0);
  auto add = [&](uint64_t id) {
    if (!selected.insert(id).second)
      return;
    for (const auto& o : source.points[id].track)
      ++observations[o.image];
  };
  const size_t limit = std::min<size_t>(8000, pool.size());
  for (size_t i = 0; i < limit; ++i)
    add(pool[i]);
  std::vector<uint64_t> ordered(training.begin(), training.end());
  std::sort(ordered.begin(), ordered.end(), by_length);
  for (uint64_t id : ordered)
    for (const auto& o : source.points[id].track)
      if (observations[o.image] < 24) {
        add(id);
        break;
      }
  return selected;
}
}  // namespace

std::set<uint64_t> SelectShutterBaTracks(const Reconstruction& model,
                                         const std::set<uint64_t>& candidate_tracks, int axis,
                                         size_t min_obs_per_image, size_t min_obs_per_band) {
  constexpr size_t kBands = 4;
  constexpr double kMinParallaxDeg = 1.5;
  constexpr double kPreferredMinRangeM = 1.5;
  const double max_cos_parallax = std::cos(kMinParallaxDeg * Pi / 180.0);

  auto band_of = [&](const Observation& o) -> size_t {
    const auto& img = model.images[o.image];
    const auto& cam = model.cameras[img.camera];
    const auto& px = img.pixels[o.feature];
    const double coord = axis ? px.y() : px.x();
    const double span = double(std::max(1, axis ? cam.height : cam.width));
    return size_t(std::clamp(int(std::floor(coord / span * double(kBands))), 0, int(kBands) - 1));
  };

  std::vector<Eigen::Vector3d> centers(model.images.size(), Eigen::Vector3d::Zero());
  for (size_t i = 0; i < model.images.size(); ++i)
    if (model.images[i].registered)
      centers[i] = model.images[i].pose.Center();

  std::set<uint64_t> selected;
  struct TwoViewCandidate {
    uint64_t id = 0;
    uint8_t tier = 2;  // 0: parallax>=1.5 deg & range>=1.5m; 1: parallax>=1.5 deg near; 2: low parallax
    double error = 0.0;
    std::array<size_t, 2> bands{};
  };
  std::vector<TwoViewCandidate> two_view;
  two_view.reserve(candidate_tracks.size() / 2);
  std::vector<size_t> observations(model.images.size(), 0);
  std::vector<std::array<size_t, kBands>> band_obs(model.images.size());
  for (auto& b : band_obs)
    b.fill(0);

  for (const uint64_t id : candidate_tracks) {
    const auto& pt = model.points[id];
    if (pt.track.size() >= 3) {
      selected.insert(id);
      for (const auto& o : pt.track) {
        ++observations[o.image];
        ++band_obs[o.image][band_of(o)];
      }
    } else if (pt.track.size() == 2) {
      const auto& o0 = pt.track[0];
      const auto& o1 = pt.track[1];
      const Eigen::Vector3d v0 = pt.xyz - centers[o0.image];
      const Eigen::Vector3d v1 = pt.xyz - centers[o1.image];
      const double r0 = v0.norm(), r1 = v1.norm();
      uint8_t tier = 2;
      if (r0 > 1e-6 && r1 > 1e-6 && std::isfinite(r0) && std::isfinite(r1)) {
        const double cos_p = v0.dot(v1) / (r0 * r1);
        if (cos_p <= max_cos_parallax)
          tier = (std::min(r0, r1) >= kPreferredMinRangeM) ? uint8_t(0) : uint8_t(1);
      }
      two_view.push_back({id, tier, std::isfinite(pt.error) ? pt.error : INFINITY,
                          {band_of(o0), band_of(o1)}});
    }
  }
  if (two_view.empty())
    return selected;

  // Supplement under-covered frames AND under-covered readout-axis bands so per-image shutter
  // rotation omega remains well-constrained across the full readout lever arm (s in [-0.5, 0.5])
  // even on fast-stride scenes where 3+ view tracks cluster near the center band.
  std::sort(two_view.begin(), two_view.end(), [](const TwoViewCandidate& a, const TwoViewCandidate& b) {
    if (a.tier != b.tier)
      return a.tier < b.tier;
    if (a.error != b.error)
      return a.error < b.error;
    return a.id < b.id;
  });
  for (const auto& cand : two_view) {
    const auto& track = model.points[cand.id].track;
    const bool allow_band_fill = (cand.tier <= 1) && (min_obs_per_band > 0);
    bool needed = false;
    for (size_t k = 0; k < 2; ++k) {
      const uint32_t img = track[k].image;
      if (observations[img] < min_obs_per_image ||
          (allow_band_fill && band_obs[img][cand.bands[k]] < min_obs_per_band)) {
        needed = true;
        break;
      }
    }
    if (!needed)
      continue;
    selected.insert(cand.id);
    for (size_t k = 0; k < 2; ++k) {
      const uint32_t img = track[k].image;
      ++observations[img];
      ++band_obs[img][cand.bands[k]];
    }
  }
  return selected;
}

Eigen::Vector3d SeedPointForUpdatedPoses(const std::vector<Pose>& old_poses,
                                         const Reconstruction& model, const ShutterMotion& motion,
                                         const std::vector<Observation>& track,
                                         const Eigen::Vector3d& old_xyz) {
  auto shutter_cost = [&](const Eigen::Vector3d& p) -> double {
    if (!p.allFinite())
      return INFINITY;
    double sum = 0.0;
    for (const auto& o : track) {
      const double e = ShutterError(model, motion, o, p);
      if (!std::isfinite(e))
        return INFINITY;
      sum += e * e;
    }
    return sum;
  };
  Eigen::Vector3d best = old_xyz;
  double best_cost = shutter_cost(old_xyz);

  // Rigidly transport camera-frame coordinates from pre-BA poses to updated poses.
  if (old_poses.size() == model.images.size() && old_xyz.allFinite()) {
    std::array<std::vector<double>, 3> coords;
    for (const auto& o : track) {
      if (o.image >= old_poses.size() || !model.images[o.image].registered)
        continue;
      const Eigen::Vector3d v_old = old_poses[o.image].Apply(old_xyz);
      if (!v_old.allFinite() || v_old.z() <= 1e-4)
        continue;
      const auto& p_new = model.images[o.image].pose;
      const Eigen::Vector3d x_new = p_new.Rotation().conjugate() * v_old + p_new.Center();
      if (x_new.allFinite())
        for (int k = 0; k < 3; ++k)
          coords[k].push_back(x_new[k]);
    }
    if (!coords[0].empty()) {
      const Eigen::Vector3d transported(Quantile(coords[0], .5), Quantile(coords[1], .5),
                                        Quantile(coords[2], .5));
      const double c = shutter_cost(transported);
      if (c < best_cost) {
        best = transported;
        best_cost = c;
      }
    }
  }
  if (std::isfinite(best_cost))
    return best;

  // Fallback: re-triangulate from the widest-parallax pair in the updated poses.
  std::vector<size_t> reg_idx;
  reg_idx.reserve(track.size());
  for (size_t i = 0; i < track.size(); ++i)
    if (track[i].image < model.images.size() && model.images[track[i].image].registered)
      reg_idx.push_back(i);
  std::vector<Eigen::Vector3d> cam_rays(reg_idx.size()), world_rays(reg_idx.size());
  for (size_t k = 0; k < reg_idx.size(); ++k) {
    const auto& obs = track[reg_idx[k]];
    const auto& im = model.images[obs.image];
    cam_rays[k] = model.cameras[im.camera].Ray(im.pixels[obs.feature]);
    world_rays[k] = (im.pose.Rotation().conjugate() * cam_rays[k]).normalized();
  }
  double min_dot = 1.0;
  size_t bi = 0, bj = 0;
  for (size_t i = 0; i < reg_idx.size(); ++i)
    for (size_t j = i + 1; j < reg_idx.size(); ++j) {
      const double d = world_rays[i].dot(world_rays[j]);
      if (d < min_dot) {
        min_dot = d;
        bi = i;
        bj = j;
      }
    }
  Eigen::Vector3d tri;
  if (bi != bj &&
      Triangulate(model.images[track[reg_idx[bi]].image].pose,
                  model.images[track[reg_idx[bj]].image].pose, cam_rays[bi], cam_rays[bj], tri) &&
      shutter_cost(tri) < best_cost)
    return tri;
  return best;
}

namespace {
void RefitExcludedShutterTracks(const std::vector<Pose>& pre_ba_poses, Reconstruction& model,
                                const ShutterMotion& motion,
                                const std::set<uint64_t>& candidate_tracks,
                                const std::set<uint64_t>& ba_tracks, int workers) {
  std::vector<uint64_t> excluded;
  if (candidate_tracks.size() > ba_tracks.size())
    excluded.reserve(candidate_tracks.size() - ba_tracks.size());
  for (const uint64_t id : candidate_tracks)
    if (!ba_tracks.count(id))
      excluded.push_back(id);
  if (excluded.empty())
    return;
  ParallelFor(excluded.size(), workers, 64, [&](size_t k) {
    auto& p = model.points[excluded[k]];
    const Eigen::Vector3d old_xyz = p.xyz;
    const double old_err = ShutterPointError(model, motion, p);
    Eigen::Vector3d candidate =
        SeedPointForUpdatedPoses(pre_ba_poses, model, motion, p.track, old_xyz);
    try {
      RefineShutterPoint(model, motion, p.track, candidate);
    } catch (const std::runtime_error&) {
      return;
    }
    if (!candidate.allFinite())
      return;
    for (const auto& o : p.track) {
      const Eigen::Vector3d ref = model.images[o.image].pose.Apply(candidate);
      const Eigen::Vector3d exp = Exposed(model, motion, o, candidate);
      if (!ref.allFinite() || !exp.allFinite() || ref.z() <= 1e-3 ||
          ref.norm() < MinShutterRangeM || exp.z() <= 1e-3 || exp.norm() < MinShutterRangeM)
        return;
    }
    ModelPoint trial = p;
    trial.xyz = candidate;
    const double new_err = ShutterPointError(model, motion, trial);
    if (std::isfinite(new_err) && (!std::isfinite(old_err) || new_err <= old_err + 1e-9))
      p.xyz = candidate;
  });
}
AxisScreen ScreenAlongAxis(const Scene& scene, const Reconstruction& screen_base,
                           const std::vector<Eigen::Vector3d>& screen_velocity,
                           const ShutterInputs& inputs,
                           const std::set<uint64_t>& active_screen_tracks,
                           const std::vector<PlaneConstraint>& screen_planes, int axis,
                           int ba_workers) {
  const auto started = Clock::now();
  AxisScreen screen;
  screen.axis = axis;
  auto model = screen_base;
  ShutterMotion motion;
  motion.axis = axis;
  motion.rotation.assign(screen_base.images.size(), Eigen::Vector3d::Zero());
  motion.velocity = screen_velocity;
  screen.tracks = active_screen_tracks.size();
  OptimizationOptions opt_cfg;
  opt_cfg.workers = ba_workers;
  opt_cfg.iterations = 5;
  opt_cfg.planes = screen_planes;
  opt_cfg.navigation = inputs.navigation;
  opt_cfg.selected_points = active_screen_tracks;
  opt_cfg.shutter = &motion;
  opt_cfg.frames = inputs.frames;
  opt_cfg.imu_omega = inputs.imu_omega;
  ApplyShutterPositionPriors(scene, model, inputs, opt_cfg);
  opt_cfg.shutter_velocities =
      BuildShutterVelocityPriors(model, inputs.kinematics, inputs.imu_attitude_verified);
  opt_cfg.kinematic_pairs = BuildKinematicVelocityPairs(scene, model);
  // Start from the pre-settled global-shutter screen_base so initial_cost -> final_cost measures
  // pure rolling-shutter cost reduction unconfounded by RigLink/plane relaxation.
  const auto opt = Optimize(model, scene.cameras, "fixed", opt_cfg);
  const auto consistency =
      ReadoutConsistency(scene, model, motion, inputs.imu_omega, screen.consistent);
  screen.readout = motion.readout;
  for (const auto& lens : consistency)
    screen.explained.push_back(lens.at("explained_rotation").get<double>());
  const double initial_cost = opt.at("initial_cost").get<double>(),
               final_cost = opt.at("final_cost").get<double>();
  screen.cost_drop_ratio = initial_cost > 0 ? (initial_cost - final_cost) / initial_cost : 0;
  screen.seconds = Seconds(started);
  return screen;
}
Json ComputeVelocityAdjustmentStats(const Reconstruction& finalized, const ShutterInputs& inputs,
                                    const ShutterMotion& motion) {
  std::vector<double> vel_adjust;
  for (uint32_t i = 0; i < finalized.images.size(); ++i)
    if (finalized.images[i].registered && i < inputs.kinematics.velocity.size() &&
        inputs.kinematics.velocity[i].allFinite() && i < motion.velocity.size() &&
        motion.velocity[i].allFinite()) {
      Eigen::Vector3d v_w = inputs.kinematics.velocity[i];
      if (inputs.imu_attitude_verified && i < inputs.kinematics.omega_world.size() &&
          i < inputs.kinematics.lever_arm.size() && inputs.kinematics.omega_world[i].allFinite() &&
          inputs.kinematics.lever_arm[i].allFinite())
        v_w -= inputs.kinematics.omega_world[i].cross(inputs.kinematics.lever_arm[i]);
      const Eigen::Vector3d v_prior_cam = finalized.images[i].pose.Rotation() * v_w;
      vel_adjust.push_back((motion.velocity[i] - v_prior_cam).norm());
    }
  return Statistics(vel_adjust);
}
EvaluatedAxis CorrectAlongAxis(const Scene& scene, const Reconstruction& source,
                               const ShutterInputs& inputs, int axis,
                               std::array<double, 2> initial_readout, int workers,
                               const AlignmentLimits& limits, int ba_workers) {
  const auto started = Clock::now();
  const auto& source_quality = inputs.source_quality;
  const auto& planes = inputs.planes;
  const auto& validation = inputs.validation;
  EvaluatedAxis evaluated;
  auto& result = evaluated.correction;
  auto model = source;
  const size_t reanchored = ReanchorRigOutliers(scene, model, inputs, workers);
  std::vector<PlaneConstraint> active_planes = inputs.training_planes;
  if (reanchored) {
    Log("Re-anchored " + std::to_string(reanchored) + " rig-outlier poses before shutter BA");
    active_planes.clear();
    for (const auto& plane :
         LasPlaneConstraints(inputs.las_surface, model, inputs.plane_max_distance, 3.))
      if (inputs.training.count(plane.point))
        active_planes.push_back(plane);
  }
  auto& motion = result.motion;
  const size_t n = source.images.size();
  motion.axis = axis;
  motion.rotation.assign(n, Eigen::Vector3d::Zero());
  motion.velocity = inputs.velocity;
  if (reanchored)
    RotateVelocitiesForReanchored(source, model, motion.velocity);
  for (size_t c = 0; c < 2; ++c)
    motion.readout[c] = std::clamp(initial_readout[c], -.04, .04);
  std::set<uint64_t> active_training;
  for (const uint64_t id : inputs.training)
    if (HasPositiveShutterDepth(model, motion, model.points[id]))
      active_training.insert(id);
  const auto ba_training = SelectShutterBaTracks(model, active_training, axis);
  Log(std::string("Rolling-shutter readout along ") + (axis ? "rows" : "columns") + " (" +
      std::to_string(ba_training.size()) + "/" + std::to_string(active_training.size()) +
      " BA tracks)");
  auto& report = result.report;
  report = {{"readout_axis", axis ? "rows" : "columns"}, {"used", false}};
  // Synchronous L/R reference (middle-line) poses are rigid; this is the only BA given the rig.
  OptimizationOptions opt_cfg;
  opt_cfg.workers = ba_workers;
  opt_cfg.iterations = 150;
  opt_cfg.function_tolerance = 1e-6;
  opt_cfg.planes = active_planes;
  opt_cfg.navigation = inputs.navigation;
  opt_cfg.selected_points = ba_training;
  opt_cfg.shutter = &motion;
  opt_cfg.frames = inputs.frames;
  opt_cfg.imu_omega = inputs.imu_omega;
  ApplyShutterPositionPriors(scene, model, inputs, opt_cfg);
  opt_cfg.shutter_velocities =
      BuildShutterVelocityPriors(model, inputs.kinematics, inputs.imu_attitude_verified);
  opt_cfg.kinematic_pairs = BuildKinematicVelocityPairs(scene, model);
  std::vector<Pose> pre_ba_poses(model.images.size());
  for (size_t i = 0; i < model.images.size(); ++i)
    pre_ba_poses[i] = model.images[i].pose;
  report["optimization"] = Optimize(model, scene.cameras, "principal", opt_cfg);
  RefitExcludedShutterTracks(pre_ba_poses, model, motion, active_training, ba_training, workers);
  // Held-out reprojection with every camera fixed: the source projection against the
  // rolling-shutter projection, each with its points refit to the same observations.
  // Transport each held-out seed from source poses into updated poses before RefineShutterPoint
  // so near-field points do not fall behind cameras shifted onto LAS planes during BA.
  std::vector<Pose> source_poses(source.images.size());
  for (size_t i = 0; i < source.images.size(); ++i)
    source_poses[i] = source.images[i].pose;
  auto before = source;
  ParallelFor(validation.size(), workers, 64, [&](size_t k) {
    const uint64_t id = validation[k];
    try {
      RefinePoint(before, before.points[id].track, before.points[id].xyz);
    } catch (const std::runtime_error&) {
    }
    model.points[id].xyz =
        SeedPointForUpdatedPoses(source_poses, model, motion, model.points[id].track,
                                 source.points[id].xyz);
    try {
      RefineShutterPoint(model, motion, model.points[id].track, model.points[id].xyz);
    } catch (const std::runtime_error&) {
    }
  });
  evaluated.unfinalized = model;
  HoldoutErrors held_before, held_after;
  for (const uint64_t id : validation)
    for (const auto& o : source.points[id].track) {
      const auto& image = before.images[o.image];
      const Eigen::Vector3d vb = image.pose.Apply(before.points[id].xyz);
      const double err_b =
          (vb.allFinite() && vb.z() > 1e-4)
              ? (before.cameras[image.camera].Project(vb) - image.pixels[o.feature]).norm()
              : INFINITY;
      held_before.Add(o.image, std::isfinite(err_b) ? err_b : INFINITY);
      held_after.Add(o.image, ShutterError(model, motion, o, model.points[id].xyz));
    }
  Json degraded = Json::array();
  size_t compared_images = 0;
  const double scene_before_med = Quantile(held_before.all, .5);
  const double scene_after_med = Quantile(held_after.all, .5);
  for (const auto& [image, errors] : held_before.images) {
    if (errors.size() < MinimumImageHoldout)
      continue;
    ++compared_images;
    const auto& after = held_after.images.at(image);
    // Per image only the median is held to the limit: with a few hundred held-out observations
    // an image's P90 follows its outliers. The P90 is checked over all held-out observations.
    // The limit also admits the sampling error of the image's median, the half-width of its 95%
    // distribution-free interval (order statistics l and n - l + 1), floored at the scene's own
    // min(before, after) held-out median so an abnormally sharp frame that remains better than
    // scene quality cannot veto the entire scene.
    const double a = Quantile(errors, .5), b = Quantile(after, .5), c = Quantile(errors, .9),
                 d = Quantile(after, .9);
    auto sorted = errors;
    std::sort(sorted.begin(), sorted.end());
    const size_t count = sorted.size(),
                 low = size_t(std::max(1., std::floor((count - 1.96 * std::sqrt(count)) / 2)));
    const double hi_stat = sorted[count - low], lo_stat = sorted[low - 1];
    const double allowance =
        (std::isfinite(hi_stat) && std::isfinite(lo_stat)) ? (hi_stat - lo_stat) / 2.0 : 0.0;
    const double limit = PerImageValidationLimit(a, allowance, scene_before_med, scene_after_med);
    if (!std::isfinite(b) || (std::isfinite(limit) && !(b <= limit)))
      degraded.push_back({{"image_index", image},
                          {"name", scene.images[image].name},
                          {"samples", errors.size()},
                          {"before_median", a},
                          {"after_median", b},
                          {"median_allowance", allowance},
                          {"median_limit", limit},
                          {"before_p90", c},
                          {"after_p90", d}});
  }
  // Keep original photo pixels intact and evaluate quality directly under rolling-shutter
  // projection, avoiding lossy RectifyModel -> cleanup -> OriginalPhotoObservations round-trips.
  std::vector<double> shift;
  auto& finalized = result.candidate;
  finalized = FinalizeShutterModel(model, motion, workers, shift);
  const auto quality =
      ModelQuality(finalized, scene, limits.median_px, limits.p90_px, &motion, workers);
  const auto plane_before = PlaneErrors(source, planes, workers),
             plane_after = PlaneErrors(finalized, planes, workers);
  bool consistent = false;
  const auto consistency =
      ReadoutConsistency(scene, finalized, motion, inputs.imu_omega, consistent);
  std::vector<double> rotation, translation;
  const bool bounded = MotionStats(source, motion, rotation, translation);
  const auto validation_before = Statistics(held_before.all),
             validation_after = Statistics(held_after.all);
  const double source_p90 = source_quality.at("reprojection_px").at("p90");
  const bool held_stats_finite = validation_before.at("median").is_number() &&
                                 validation_after.at("median").is_number() &&
                                 validation_before.at("p90").is_number() &&
                                 validation_after.at("p90").is_number();
  const Json checks = {
      {"visual_acceptance", quality.at("passed")},
      {"held_out_improvement",
       !held_before.all.empty() && held_stats_finite &&
           validation_after.at("median").get<double>() <
               validation_before.at("median").get<double>() &&
           validation_after.at("p90").get<double>() < validation_before.at("p90").get<double>()},
      {"per_image_validation", degraded.empty()},
      {"full_reprojection", quality.at("reprojection_px").at("p90").is_number() &&
                                quality.at("reprojection_px").at("p90").get<double>() <=
                                    source_p90 * 1.05 + .05},
      {"surface_fit", plane_before.at("p90").is_number() && plane_after.at("p90").is_number() &&
                          plane_after.at("p90").get<double>() <=
                              plane_before.at("p90").get<double>() * 1.25 + .01},
      {"physical_readout", consistent},
      {"motion_within_bounds", bounded},
      {"registered_images_preserved", finalized.Registered() == source.Registered()}};
  result.accepted = FailedChecks(checks).empty();
  report["used"] = result.accepted;
  report["reason"] = result.accepted ? "accepted" : "rolling-shutter candidate failed acceptance";
  report["readout_s"] = motion.readout;
  report["readout_rotation_deg"] = Statistics(rotation);
  report["readout_translation_m"] = Statistics(translation);
  report["velocity_adjustment_m_s"] = ComputeVelocityAdjustmentStats(finalized, inputs, motion);
  report["readout_consistency"] = consistency;
  report["observation_shift_px"] = Statistics(shift);
  report["validation_before_px"] = validation_before;
  report["validation_after_px"] = validation_after;
  report["validation_images_compared"] = compared_images;
  report["degraded_validation_images"] = degraded;
  report["plane_before_m"] = plane_before;
  report["plane_after_m"] = plane_after;
  const double scene_median_floor =
      (std::isfinite(scene_before_med) && std::isfinite(scene_after_med))
          ? std::min(scene_before_med, scene_after_med)
          : 0.;
  report["limits"] = {{"minimum_image_holdout", MinimumImageHoldout},
                      {"validation_relative_increase", 1.1},
                      {"validation_absolute_increase_px", .1},
                      {"validation_median_allowance",
                       "half-width of the 95% order-statistic interval of the image's held-out "
                       "median before correction"},
                      {"validation_median_scene_floor_px", scene_median_floor},
                      {"minimum_explained_rotation", MinimumExplainedRotation},
                      {"rotation_bound_rad", RotationBound},
                      {"readout_bound_s", ReadoutBound}};
  report["checks"] = checks;
  report["failed_checks"] = FailedChecks(checks);
  report["source_quality"] = source_quality;
  report["candidate_quality"] = quality;
  report["seconds"] = Seconds(started);
  return evaluated;
}
Json StructuralChecks(const Reconstruction& source, const Reconstruction& candidate,
                      const Json& source_quality, const Json& candidate_quality,
                      const std::vector<PlaneConstraint>& planes, const Json& plane_before,
                      const Json& plane_after, const Json* baseline_quality = nullptr,
                      Json* unstable_out = nullptr) {
  const auto& source_images = source_quality.at("images");
  const auto& alt_images =
      baseline_quality ? baseline_quality->at("images") : source_quality.at("images");
  const auto& candidate_images = candidate_quality.at("images");
  const double source_p90 = source_quality.at("reprojection_px").at("p90");
  const auto& full_p90 = candidate_quality.at("reprojection_px").at("p90");
  // Floor the per-image reference at min(source_p90, full_p90): a severed cantilever frame with
  // mostly 2-view overfit tracks can have an artificially low source P90; once re-anchored and
  // stitched back into multi-view tracks its P90 normalizes toward the scene's global P90 without
  // constituting a degradation. Capping at source_p90 prevents a degraded candidate from loosening
  // its own floor.
  const double scene_p90_floor =
      full_p90.is_number() ? std::min(source_p90, full_p90.get<double>()) : source_p90;
  bool per_image_stable = true;
  for (size_t i = 0; i < source.images.size(); ++i) {
    if (!source.images[i].registered)
      continue;
    const auto& a_p90 = source_images[i].at("reprojection_px").at("p90");
    const auto& b_p90 = alt_images[i].at("reprojection_px").at("p90");
    const auto& c_p90 = candidate_images[i].at("reprojection_px").at("p90");
    const double limit =
        (a_p90.is_number() && b_p90.is_number())
            ? std::max({a_p90.get<double>(), b_p90.get<double>(), scene_p90_floor}) * 1.1 + .1
            : -1.;
    if (!a_p90.is_number() || !b_p90.is_number() || !c_p90.is_number() ||
        c_p90.get<double>() > limit) {
      per_image_stable = false;
      if (unstable_out)
        unstable_out->push_back({{"name", candidate_images[i].at("name")},
                                 {"source_p90_px", a_p90},
                                 {"baseline_p90_px", b_p90},
                                 {"after_p90_px", c_p90},
                                 {"limit_px", limit}});
      else
        break;
    }
  }
  return {{"visual_acceptance", candidate_quality.at("passed")},
          {"per_image_stability", per_image_stable},
          {"full_reprojection",
           full_p90.is_number() && full_p90.get<double>() <= source_p90 * 1.05 + .05},
          {"surface_fit",
           planes.empty() ||
               (plane_after.at("p90").is_number() &&
                plane_after.at("p90").get<double>() <=
                    plane_before.at("p90").get<double>() * 1.25 + .01)},
          {"registered_images_preserved", candidate.Registered() == source.Registered()}};
}
void GlobalRigFallback(const Scene& scene, const Reconstruction& source,
                       const ShutterInputs& inputs, int workers, const AlignmentLimits& limits,
                       int ba_workers, ShutterCorrection& correction) {
  const auto started = Clock::now();
  auto model = source;
  const size_t reanchored = ReanchorRigOutliers(scene, model, inputs, workers);
  if (reanchored)
    Log("Re-anchored " + std::to_string(reanchored) + " rig-outlier poses for global rig fallback");
  const auto active_planes =
      reanchored ? LasPlaneConstraints(inputs.las_surface, model, inputs.plane_max_distance, 3.)
                 : inputs.planes;
  std::set<uint64_t> active_points;
  for (uint64_t id = 0; id < model.points.size(); ++id)
    if (model.points[id].track.size() >= 2 && HasPositiveReferenceDepth(model, model.points[id]))
      active_points.insert(id);
  OptimizationOptions opt_cfg;
  opt_cfg.workers = ba_workers;
  opt_cfg.iterations = 100;
  opt_cfg.planes = active_planes;
  opt_cfg.navigation = inputs.navigation;
  opt_cfg.selected_points = active_points;
  opt_cfg.frames = inputs.frames;
  opt_cfg.imu_omega = inputs.imu_omega;
  ApplyShutterPositionPriors(scene, model, inputs, opt_cfg);
  const auto opt = Optimize(model, scene.cameras, "principal", opt_cfg);
  bool cleared = false;
  for (auto& p : model.points)
    if (!p.track.empty() && !HasPositiveReferenceDepth(model, p)) {
      p.track.clear();
      cleared = true;
    }
  if (cleared)
    model.RebuildReferences();
  const auto quality = ModelQuality(model, scene, limits.median_px, limits.p90_px, nullptr, workers);
  const auto plane_before = PlaneErrors(source, inputs.planes, workers);
  const auto plane_after = PlaneErrors(model, inputs.planes, workers);
  const Json checks = StructuralChecks(source, model, inputs.source_quality, quality, inputs.planes,
                                       plane_before, plane_after);
  const auto failed = FailedChecks(checks);
  if (!failed.empty()) {
    correction.report["global_rig_fallback"] = {{"used", false},
                                                {"reanchored_images", reanchored},
                                                {"rig_frames", inputs.frames.size()},
                                                {"surface_constraints", active_planes.size()},
                                                {"checks", checks},
                                                {"failed_checks", failed},
                                                {"seconds", Seconds(started)}};
    return;
  }
  Log("Applied global-shutter rig refinement fallback (" + std::to_string(inputs.frames.size()) +
      " rig frames)");
  correction.rig_refined = true;
  correction.candidate = std::move(model);
  correction.report["plane_before_m"] = plane_before;
  correction.report["plane_after_m"] = plane_after;
  correction.report["candidate_quality"] = quality;
  correction.report["global_rig_fallback"] = {{"used", true},
                                              {"reanchored_images", reanchored},
                                              {"rig_frames", inputs.frames.size()},
                                              {"surface_constraints", active_planes.size()},
                                              {"optimization", opt},
                                              {"checks", checks},
                                              {"seconds", Seconds(started)}};
}
void UpdateImageVelocity(const Reconstruction& model, const ExposureKinematics& kinematics,
                         ShutterMotion& motion, uint32_t id) {
  const Eigen::Vector3d v_nav = model.images[id].pose.Rotation() * kinematics.velocity[id];
  const Eigen::Vector3d r_cam = model.images[id].pose.Rotation() * kinematics.lever_arm[id];
  const double tau = motion.readout[model.images[id].camera];
  motion.velocity[id] =
      std::abs(tau) > 1e-3 ? Eigen::Vector3d(v_nav - (motion.rotation[id] / tau).cross(r_cam))
                           : v_nav;
}
}  // namespace

void UpdateImageVelocity(const Reconstruction& model, const ShutterInputs& inputs,
                         ShutterMotion& motion, uint32_t id) {
  UpdateImageVelocity(model, inputs.kinematics, motion, id);
}

std::vector<ShutterVelocityPrior> BuildShutterVelocityPriors(
    const Reconstruction& model, const ExposureKinematics& kinematics, bool imu_attitude_verified) {
  std::vector<ShutterVelocityPrior> priors;
  const size_t n = model.images.size();
  if (kinematics.velocity.size() != n)
    return priors;
  priors.reserve(n);
  for (uint32_t i = 0; i < n; ++i) {
    if (!model.images[i].registered || !kinematics.velocity[i].allFinite())
      continue;
    Eigen::Vector3d v_world = kinematics.velocity[i];
    if (imu_attitude_verified && i < kinematics.omega_world.size() &&
        i < kinematics.lever_arm.size() && kinematics.omega_world[i].allFinite() &&
        kinematics.lever_arm[i].allFinite())
      v_world -= kinematics.omega_world[i].cross(kinematics.lever_arm[i]);
    if (v_world.allFinite())
      priors.push_back({i, v_world, 0.035});
  }
  return priors;
}

std::vector<KinematicVelocityPair> BuildKinematicVelocityPairs(const Scene& scene,
                                                               const Reconstruction& model) {
  std::vector<KinematicVelocityPair> pairs;
  const size_t n = model.images.size();
  if (scene.images.size() != n)
    return pairs;
  std::array<std::vector<std::pair<double, uint32_t>>, 2> by_lens;
  for (uint32_t i = 0; i < n; ++i)
    if (model.images[i].registered && model.images[i].camera < 2)
      by_lens[model.images[i].camera].emplace_back(ExposureTime(scene.images[i]), i);
  for (uint32_t cid = 0; cid < 2; ++cid) {
    auto& seq = by_lens[cid];
    std::sort(seq.begin(), seq.end());
    for (size_t k = 1; k < seq.size(); ++k) {
      const double dt = seq[k].first - seq[k - 1].first;
      if (dt >= 0.05 && dt <= 2.5)
        pairs.push_back({seq[k - 1].second, seq[k].second, dt});
    }
  }
  return pairs;
}

size_t PolishMinExtraMerges(size_t total_tracks) {
  return std::max<size_t>(200, total_tracks / 400);
}

bool ShouldRunExtraPolishRound(size_t merged_points, size_t total_tracks, bool plane_improved) {
  return plane_improved || merged_points >= PolishMinExtraMerges(total_tracks);
}

bool PolishPlaneFitImproved(double best_p90, double after_p90) {
  return std::isfinite(best_p90) && std::isfinite(after_p90) && after_p90 > 0.02 &&
         after_p90 < best_p90 - std::max(0.003, 0.05 * best_p90);
}

std::set<uint64_t> CollectPolishTracks(Reconstruction& model, const ShutterMotion& motion,
                                       int workers) {
  const int effective_workers = workers > 0 ? workers : ActiveHardwareProfile().AutoWorkers();
  const size_t n = model.points.size();
  std::vector<uint8_t> keep(n, 0);
  auto scan_point = [&](size_t id) {
    auto& point = model.points[id];
    if (point.track.size() < 2 || !HasPositiveShutterDepth(model, motion, point))
      return;
    point.error = ShutterPointError(model, motion, point);
    keep[id] = 1;
  };
  if (n >= 1024 && effective_workers > 1) {
    ParallelFor(n, effective_workers, 1024, scan_point);
  } else {
    for (size_t id = 0; id < n; ++id)
      scan_point(id);
  }
  std::set<uint64_t> all_tracks;
  for (uint64_t id = 0; id < n; ++id)
    if (keep[id])
      all_tracks.insert(all_tracks.end(), id);
  return all_tracks;
}
double PerImageValidationLimit(double before_median, double allowance, double scene_before_median,
                               double scene_after_median) {
  const double per_image = before_median * 1.1 + .1 + allowance;
  const double scene_floor =
      (std::isfinite(scene_before_median) && std::isfinite(scene_after_median))
          ? std::min(scene_before_median, scene_after_median)
          : 0.;
  return std::max(per_image, scene_floor);
}

std::vector<PlaneConstraint> UpdatePolishPlanes(const LasPlaneIndex& index,
                                                const Reconstruction& model,
                                                const std::set<uint64_t>& eligible_tracks,
                                                double max_distance, PolishPlaneState& state,
                                                double enter_error_px, double exit_error_px) {
  if (!index)
    throw std::invalid_argument("LasPlaneIndex is empty");
  if (!std::isfinite(max_distance) || max_distance <= 0.)
    throw std::invalid_argument("max_distance must be finite and positive");
  if (!std::isfinite(enter_error_px) || !std::isfinite(exit_error_px) || enter_error_px < 0. ||
      exit_error_px < enter_error_px)
    throw std::invalid_argument("Invalid polish plane hysteresis thresholds");
  for (auto it = state.active.begin(); it != state.active.end();) {
    const uint64_t id = it->first;
    if (id >= model.points.size() || !eligible_tracks.count(id) ||
        model.points[id].track.size() < 3) {
      state.dropped.insert(id);
      it = state.active.erase(it);
      continue;
    }
    const auto& p = model.points[id];
    if (!p.xyz.allFinite() || !std::isfinite(p.error) || p.error > exit_error_px) {
      state.dropped.insert(id);
      it = state.active.erase(it);
      continue;
    }
    it->second.plane.sigma = it->second.base_noise_sigma / PlaneTrackBoost(p.track.size());
    ++it;
  }
  std::vector<uint64_t> candidates;
  candidates.reserve(eligible_tracks.size());
  for (const uint64_t id : eligible_tracks) {
    if (id >= model.points.size() || state.active.count(id) || state.dropped.count(id))
      continue;
    const auto& p = model.points[id];
    if (p.track.size() >= 3 && p.xyz.allFinite() && std::isfinite(p.error) &&
        p.error <= enter_error_px)
      candidates.push_back(id);
  }
  if (!candidates.empty()) {
    for (const auto& c : LasPlaneConstraintsForPoints(index, model, candidates, max_distance)) {
      const double base_sigma = c.sigma * PlaneTrackBoost(model.points[c.point].track.size());
      state.active.emplace(c.point, PolishPlaneEntry{c, base_sigma});
    }
  }
  std::vector<PlaneConstraint> planes;
  planes.reserve(state.active.size());
  for (const auto& [_, entry] : state.active)
    planes.push_back(entry.plane);
  return planes;
}

namespace {
void PolishAcceptedShutter(const Scene& scene, const fs::path& work, const Reconstruction& source,
                           ShutterInputs& inputs, int workers, const AlignmentLimits& limits,
                           int ba_workers, EvaluatedAxis& accepted_axis) {
  const auto started = Clock::now();
  Reconstruction model = accepted_axis.unfinalized;
  ShutterMotion motion = accepted_axis.correction.motion;
  ExposureKinematics polish_kinematics = inputs.kinematics;
  std::vector<Eigen::Vector3d> polish_omega = inputs.imu_omega;
  std::vector<RigFrame> polish_frames = inputs.frames;
  std::array<double, 2> polish_half_window{0.02, 0.02};
  std::array<double, 2> polish_imu_sigma{ImuShutterRotationSigma, ImuShutterRotationSigma};
  Json polish_time_report = nullptr;
  Json polish_omega_time_report = nullptr;
  bool refreshed_kinematics = false;
  if (inputs.kinematics.has_attitude && inputs.imu_attitude_verified) {
    const double polish_offset_s = EstimateImuTimeOffset(scene, model, polish_time_report);
    for (size_t c = 0; c < 2; ++c)
      polish_half_window[c] = std::clamp(0.5 * std::abs(motion.readout[c]), 0.005, 0.025);
    const double polish_omega_offset_s = EstimateImuOmegaTimeOffset(
        scene, model, motion, polish_offset_s, polish_half_window, polish_omega_time_report);
    ExposureKinematics candidate_kin = ReadExposureKinematics(
        scene, polish_offset_s, polish_half_window, polish_omega_offset_s);
    bool polish_imu_ok = false;
    VerifyImuAttitude(scene, model, candidate_kin, polish_imu_ok);
    if (polish_imu_ok) {
      refreshed_kinematics = true;
      polish_kinematics = std::move(candidate_kin);
      polish_omega = polish_kinematics.omega_world;
      if (inputs.rig_mode == "asynchronous" && !inputs.frames.empty()) {
        std::string ignored_mode;
        auto candidate_frames = BuildRigFrames(scene, polish_kinematics, true, ignored_mode);
        if (candidate_frames.size() == inputs.frames.size())
          polish_frames = std::move(candidate_frames);
      }
      bool pre_consistent = false;
      const auto pre_consistency =
          ReadoutConsistency(scene, model, motion, polish_omega, pre_consistent);
      std::array<double, 2> pre_explained{0.0, 0.0};
      for (const auto& entry : pre_consistency) {
        const uint32_t cid = entry.at("camera").get<uint32_t>();
        if (cid < 2)
          pre_explained[cid] = entry.at("explained_rotation").get<double>();
      }
      for (uint32_t cid = 0; cid < 2; ++cid) {
        if (pre_explained[cid] < 0.40)
          continue;
        std::vector<double> axis_abs;
        size_t samples = 0;
        const double tau = motion.readout[cid];
        for (uint32_t i = 0; i < model.images.size(); ++i) {
          if (!model.images[i].registered || model.images[i].camera != cid ||
              !polish_omega[i].allFinite())
            continue;
          const Eigen::Vector3d pred =
              tau * (model.images[i].pose.Rotation() * polish_omega[i]);
          const Eigen::Vector3d diff = (motion.rotation[i] - pred).cwiseAbs();
          for (int k = 0; k < 3; ++k)
            axis_abs.push_back(diff[k]);
          ++samples;
        }
        if (samples >= 20 && !axis_abs.empty()) {
          const double mad = 1.4826 * Quantile(axis_abs, .5);
          polish_imu_sigma[cid] =
              std::clamp(mad, 0.04 * Pi / 180.0, ImuShutterRotationSigma);
        }
      }
    }
  }
  constexpr int MaxPolishMergeRounds = 6;
  const auto matches_path = MatchesPath(work);
  if (work.empty() || !fs::exists(matches_path))
    throw std::runtime_error("Missing matches archive during shutter track merge: " +
                             matches_path.u8string());
  const auto match_index = IndexMatchArchive(matches_path, false);
  auto& report = accepted_axis.correction.report;
  std::set<uint64_t> all_tracks;
  std::set<uint64_t> polish_ba_tracks;
  std::vector<PlaneConstraint> polish_planes;
  PolishPlaneState polish_plane_state;
  Json polish_opt;
  Json track_merge_rounds = Json::array();
  Json polish_rounds = Json::array();
  size_t total_merged_points = 0, total_merged_components = 0;
  auto plane_p90_of = [](const Json& stats) {
    const auto& v = stats.at("p90");
    return v.is_number() ? v.get<double>() : INFINITY;
  };
  double best_plane_p90 = INFINITY;
  bool plane_improved = false;
  for (int round = 0; round < MaxPolishMergeRounds; ++round) {
    const Json track_merge =
        MergeShutterTracksWithIndex(matches_path, match_index, model, motion, workers);
    const size_t merged_points = track_merge.at("merged_points").get<size_t>();
    const size_t merged_components = track_merge.at("merged_components").get<size_t>();
    const double merge_seconds = track_merge.at("seconds").get<double>();
    total_merged_points += merged_points;
    total_merged_components += merged_components;
    track_merge_rounds.push_back(track_merge);
    if (merged_points)
      Log("Rolling-shutter track merge (round " + std::to_string(round + 1) + "): unified " +
          std::to_string(merged_points) + " duplicate points across " +
          std::to_string(merged_components) + " tracks");
    if (round > 0 && !ShouldRunExtraPolishRound(merged_points, all_tracks.size(), plane_improved)) {
      if (merged_points)
        for (auto it = all_tracks.begin(); it != all_tracks.end();)
          it = model.points[*it].track.empty() ? all_tracks.erase(it) : std::next(it);
      break;
    }
    all_tracks = CollectPolishTracks(model, motion, workers);
    polish_ba_tracks = SelectShutterBaTracks(model, all_tracks, motion.axis);
    polish_planes = UpdatePolishPlanes(inputs.las_surface, model, all_tracks,
                                       inputs.plane_max_distance, polish_plane_state);
    const double before_plane_p90 = plane_p90_of(PlaneErrors(model, polish_planes, workers));
    if (!std::isfinite(best_plane_p90) && std::isfinite(before_plane_p90))
      best_plane_p90 = before_plane_p90;
    Log("Rolling-shutter polish (round " + std::to_string(round + 1) + "): " +
        std::to_string(polish_ba_tracks.size()) + "/" + std::to_string(all_tracks.size()) +
        " BA tracks, " + std::to_string(polish_planes.size()) + " LAS planes");
    OptimizationOptions polish_cfg;
    polish_cfg.workers = ba_workers;
    polish_cfg.iterations = round == 0 ? 100 : 60;
    polish_cfg.function_tolerance = 1e-6;
    polish_cfg.planes = polish_planes;
    polish_cfg.navigation = inputs.navigation;
    polish_cfg.selected_points = polish_ba_tracks;
    polish_cfg.shutter = &motion;
    polish_cfg.frames = polish_frames;
    polish_cfg.imu_omega = polish_omega;
    polish_cfg.imu_shutter_sigma = polish_imu_sigma;
    if (refreshed_kinematics && polish_kinematics.has_attitude &&
        polish_kinematics.body_rotation.size() == model.images.size()) {
      ShutterInputs polish_inputs = inputs;
      polish_inputs.imu.available = true;
      polish_inputs.imu.body_rotation = polish_kinematics.body_rotation;
      polish_inputs.imu.RefreshFromNavigationModel(scene, model);
      ApplyShutterPositionPriors(scene, model, polish_inputs, polish_cfg);
    } else {
      ApplyShutterPositionPriors(scene, model, inputs, polish_cfg);
    }
    polish_cfg.shutter_velocities =
        BuildShutterVelocityPriors(model, polish_kinematics, inputs.imu_attitude_verified);
    polish_cfg.kinematic_pairs = BuildKinematicVelocityPairs(scene, model);
    std::vector<Pose> pre_polish_poses(model.images.size());
    for (size_t i = 0; i < model.images.size(); ++i)
      pre_polish_poses[i] = model.images[i].pose;
    const auto ba_started = Clock::now();
    polish_opt = Optimize(model, scene.cameras, "principal", polish_cfg);
    const double ba_seconds = Seconds(ba_started);
    const auto refit_started = Clock::now();
    RefitExcludedShutterTracks(pre_polish_poses, model, motion, all_tracks, polish_ba_tracks,
                               workers);
    const double refit_seconds = Seconds(refit_started);
    const double after_plane_p90 = plane_p90_of(PlaneErrors(model, polish_planes, workers));
    plane_improved = PolishPlaneFitImproved(best_plane_p90, after_plane_p90);
    if (std::isfinite(after_plane_p90))
      best_plane_p90 = std::min(best_plane_p90, after_plane_p90);
    polish_rounds.push_back(
        {{"round", round + 1},
         {"ba_seconds", ba_seconds},
         {"merge_seconds", merge_seconds},
         {"refit_seconds", refit_seconds},
         {"merged_points", merged_points},
         {"plane_p90_before",
          std::isfinite(before_plane_p90) ? Json(before_plane_p90) : Json(nullptr)},
         {"plane_p90_after",
          std::isfinite(after_plane_p90) ? Json(after_plane_p90) : Json(nullptr)}});
  }
  const Json track_merge = {{"merged_points", total_merged_points},
                            {"merged_components", total_merged_components},
                            {"rounds", track_merge_rounds}};
  std::vector<double> shift;
  auto finalized = FinalizeShutterModel(model, motion, workers, shift);
  const auto quality =
      ModelQuality(finalized, scene, limits.median_px, limits.p90_px, &motion, workers);
  const auto plane_after = PlaneErrors(finalized, inputs.planes, workers);
  const auto polish_plane_fit = PlaneErrors(finalized, polish_planes, workers);
  bool consistent = false;
  const auto consistency =
      ReadoutConsistency(scene, finalized, motion, polish_omega, consistent);
  std::vector<double> rotation, translation;
  const bool bounded = MotionStats(source, motion, rotation, translation);
  const auto& unpolished_quality = report.at("candidate_quality");
  const auto& plane_before = report.at("plane_before_m");
  Json unstable_images = Json::array();
  Json checks = StructuralChecks(source, finalized, inputs.source_quality, quality, inputs.planes,
                                 plane_before, plane_after, &unpolished_quality, &unstable_images);
  checks["physical_readout"] = consistent;
  checks["motion_within_bounds"] = bounded;
  const auto failed = FailedChecks(checks);
  const std::array<double, 2> sigma_deg{polish_imu_sigma[0] * 180.0 / Pi,
                                        polish_imu_sigma[1] * 180.0 / Pi};
  const std::array<double, 2> hw_ms{polish_half_window[0] * 1000.0,
                                    polish_half_window[1] * 1000.0};
  if (!failed.empty()) {
    double max_rot = 0;
    for (uint32_t i = 0; i < model.images.size(); ++i)
      if (model.images[i].registered)
        max_rot = std::max(max_rot, motion.rotation[i].cwiseAbs().maxCoeff());
    report["polish"] = {{"used", false},
                        {"tracks", all_tracks.size()},
                        {"ba_tracks", polish_ba_tracks.size()},
                        {"track_merge", track_merge},
                        {"rounds", polish_rounds},
                        {"surface_constraints", polish_planes.size()},
                        {"readout_s", motion.readout},
                        {"max_rotation_rad", max_rot},
                        {"half_window_ms", hw_ms},
                        {"imu_shutter_sigma_deg", sigma_deg},
                        {"time_offset", polish_time_report},
                        {"omega_time_offset", polish_omega_time_report},
                        {"checks", checks},
                        {"failed_checks", failed},
                        {"unstable_images", unstable_images},
                        {"seconds", Seconds(started)}};
    return;
  }
  if (refreshed_kinematics) {
    inputs.kinematics = std::move(polish_kinematics);
    inputs.imu_omega = std::move(polish_omega);
    inputs.frames = std::move(polish_frames);
  }
  accepted_axis.unfinalized = std::move(model);
  accepted_axis.correction.candidate = std::move(finalized);
  accepted_axis.correction.motion = std::move(motion);
  report["readout_s"] = accepted_axis.correction.motion.readout;
  report["readout_rotation_deg"] = Statistics(rotation);
  report["readout_translation_m"] = Statistics(translation);
  report["velocity_adjustment_m_s"] = ComputeVelocityAdjustmentStats(
      accepted_axis.correction.candidate, inputs, accepted_axis.correction.motion);
  report["readout_consistency"] = consistency;
  report["observation_shift_px"] = Statistics(shift);
  report["plane_after_m"] = plane_after;
  report["candidate_quality"] = quality;
  report["polish"] = {{"used", true},
                      {"tracks", all_tracks.size()},
                      {"ba_tracks", polish_ba_tracks.size()},
                      {"track_merge", track_merge},
                      {"rounds", polish_rounds},
                      {"surface_constraints", polish_planes.size()},
                      {"half_window_ms", hw_ms},
                      {"imu_shutter_sigma_deg", sigma_deg},
                      {"time_offset", polish_time_report},
                      {"omega_time_offset", polish_omega_time_report},
                      {"plane_after_reassociated_m", polish_plane_fit},
                      {"optimization", polish_opt},
                      {"checks", checks},
                      {"seconds", Seconds(started)}};
}
}  // namespace

ShutterCorrection CorrectRollingShutter(const Scene& scene, const Reconstruction& source,
                                        const fs::path& work, int workers,
                                        const AlignmentLimits& limits, int ba_workers) {
  if (!ba_workers)
    ba_workers = workers;
  const auto started = Clock::now();
  ShutterInputs inputs;
  const fs::path las_sample_cache = work / "cache/las_sample.bin";
  inputs.source_quality = ModelQuality(source, scene, limits.median_px, limits.p90_px, nullptr, workers);
  if (!inputs.source_quality.at("passed").get<bool>())
    throw std::runtime_error("Rolling-shutter source reconstruction failed visual acceptance");
  Json time_offset_report;
  const double time_offset_s = EstimateImuTimeOffset(scene, source, time_offset_report);
  inputs.kinematics = ReadExposureKinematics(scene, time_offset_s);
  inputs.imu_boresight_median_deg =
      VerifyImuAttitude(scene, source, inputs.kinematics, inputs.imu_attitude_verified);
  if (time_offset_report.value("used", false))
    Log("IMU clock offset: " + std::to_string(time_offset_s * 1000.0) + " ms (boresight median " +
        std::to_string(time_offset_report.at("before_median_deg").get<double>()) + " -> " +
        std::to_string(time_offset_report.at("after_median_deg").get<double>()) + " deg)");
  if (inputs.imu_attitude_verified)
    inputs.imu_omega = inputs.kinematics.omega_world;
  if (inputs.kinematics.has_attitude &&
      inputs.kinematics.body_rotation.size() == source.images.size()) {
    inputs.imu.available = true;
    inputs.imu.body_rotation = inputs.kinematics.body_rotation;
    inputs.imu.RefreshFromNavigationModel(scene, source);
  }
  inputs.velocity.assign(source.images.size(), Eigen::Vector3d::Zero());
  for (uint32_t i = 0; i < source.images.size(); ++i)
    if (source.images[i].registered) {
      Eigen::Vector3d v_world = inputs.kinematics.velocity[i];
      if (inputs.imu_attitude_verified)
        v_world -= inputs.kinematics.omega_world[i].cross(inputs.kinematics.lever_arm[i]);
      inputs.velocity[i] = source.images[i].pose.Rotation() * v_world;
    }
  inputs.navigation = NavigationPositions(scene);
  Log("Rolling-shutter correction: " + std::to_string(source.Registered()) + " images");
  inputs.las_surface = BuildLasPlaneIndex(scene, workers, las_sample_cache);
  inputs.plane_max_distance = std::min(limits.p90_m, ShutterPlaneMaxDistance);
  inputs.planes = LasPlaneConstraints(inputs.las_surface, source, inputs.plane_max_distance, 3.);
  // Whole tracks are held out of the camera solve and refit afterwards with cameras fixed.
  for (uint64_t id = 0; id < source.points.size(); ++id) {
    const auto& point = source.points[id];
    if (point.track.size() < 2 || !HasPositiveReferenceDepth(source, point))
      continue;
    if (point.track.size() >= 3 && id % 5 == 0)
      inputs.validation.push_back(id);
    else
      inputs.training.insert(id);
  }
  inputs.frames = BuildRigFrames(scene, inputs, inputs.rig_mode);
  Log("Rolling-shutter rig mode: " + inputs.rig_mode + " (" +
      std::to_string(inputs.frames.size()) + " pairs), imu_attitude=" +
      std::string(inputs.imu_attitude_verified ? "verified" : "unavailable"));
  for (const auto& plane : inputs.planes)
    if (inputs.training.count(plane.point))
      inputs.training_planes.push_back(plane);
  // Pre-settle a shared global-shutter baseline (ReanchorRigOutliers + 3-iter RigLink/plane BA)
  // once before screening both axes so cost_drop_ratio isolates pure rolling-shutter improvement.
  const auto screen_tracks = SelectScreenTracks(source, inputs.training);
  auto screen_base = source;
  const size_t screen_reanchored = ReanchorRigOutliers(scene, screen_base, inputs, workers);
  std::vector<PlaneConstraint> screen_planes;
  if (screen_reanchored) {
    for (const auto& plane :
         LasPlaneConstraints(inputs.las_surface, screen_base, inputs.plane_max_distance, 3.))
      if (screen_tracks.count(plane.point))
        screen_planes.push_back(plane);
  } else {
    for (const auto& plane : inputs.training_planes)
      if (screen_tracks.count(plane.point))
        screen_planes.push_back(plane);
  }
  std::set<uint64_t> active_screen_tracks;
  for (const uint64_t id : screen_tracks)
    if (HasPositiveReferenceDepth(screen_base, screen_base.points[id]))
      active_screen_tracks.insert(id);
  OptimizationOptions base_cfg;
  base_cfg.workers = ba_workers;
  base_cfg.iterations = 3;
  base_cfg.planes = screen_planes;
  base_cfg.navigation = inputs.navigation;
  base_cfg.selected_points = active_screen_tracks;
  base_cfg.frames = inputs.frames;
  ApplyShutterPositionPriors(scene, screen_base, inputs, base_cfg);
  Optimize(screen_base, scene.cameras, "fixed", base_cfg);
  std::set<uint64_t> settled_screen_tracks;
  for (const uint64_t id : active_screen_tracks)
    if (HasPositiveReferenceDepth(screen_base, screen_base.points[id]))
      settled_screen_tracks.insert(id);
  auto screen_velocity = inputs.velocity;
  RotateVelocitiesForReanchored(source, screen_base, screen_velocity);
  const std::array<AxisScreen, 2> screens{
      ScreenAlongAxis(scene, screen_base, screen_velocity, inputs, settled_screen_tracks,
                      screen_planes, 1, ba_workers),
      ScreenAlongAxis(scene, screen_base, screen_velocity, inputs, settled_screen_tracks,
                      screen_planes, 0, ba_workers)};
#ifndef GEOSUN_DELIVERY_MODE
  for (const auto& s : screens)
    Log(std::string("Shutter axis screen ") + (s.axis ? "rows" : "columns") + ": consistent=" +
        (s.consistent ? "true" : "false") + ", cost_drop=" + std::to_string(s.cost_drop_ratio) +
        ", seconds=" + std::to_string(s.seconds));
#endif
  const bool prefer_columns = (screens[1].consistent != screens[0].consistent)
                                  ? screens[1].consistent
                                  : (screens[1].cost_drop_ratio > screens[0].cost_drop_ratio);
  const size_t primary_idx = prefer_columns ? 1 : 0, secondary_idx = 1 - primary_idx;
  std::array<std::optional<EvaluatedAxis>, 2> full;
  full[primary_idx] = CorrectAlongAxis(scene, source, inputs, screens[primary_idx].axis,
                                       screens[primary_idx].readout, workers, limits, ba_workers);
  const bool unambiguous = full[primary_idx]->correction.accepted &&
                           screens[primary_idx].consistent && !screens[secondary_idx].consistent;
  if (!unambiguous)
    full[secondary_idx] =
        CorrectAlongAxis(scene, source, inputs, screens[secondary_idx].axis,
                         screens[secondary_idx].readout, workers, limits, ba_workers);
  EvaluatedAxis best;
  Json attempts = Json::array(), screen_report = Json::array();
  const auto held = [](const ShutterCorrection& c) {
    const auto& median = c.report.at("validation_after_px").at("median");
    return median.is_number() ? median.get<double>() : INFINITY;
  };
  for (size_t idx = 0; idx < 2; ++idx) {
    const auto& s = screens[idx];
    screen_report.push_back(s.ToJson());
    if (full[idx]) {
      auto& attempt = *full[idx];
      const auto& r = attempt.correction.report;
      Json explained = Json::array();
      for (const auto& lens : r.at("readout_consistency"))
        explained.push_back(lens.at("explained_rotation"));
      attempts.push_back({{"readout_axis", r.at("readout_axis")},
                          {"evaluated", "full"},
                          {"accepted", attempt.correction.accepted},
                          {"failed_checks", r.at("failed_checks")},
                          {"readout_s", r.at("readout_s")},
                          {"explained_rotation", explained},
                          {"validation_after_px", r.at("validation_after_px")},
                          {"seconds", r.at("seconds")}});
      if (best.correction.report.is_null() ||
          (attempt.correction.accepted && !best.correction.accepted) ||
          (attempt.correction.accepted == best.correction.accepted &&
           held(attempt.correction) < held(best.correction)))
        best = std::move(attempt);
    } else {
      attempts.push_back({{"readout_axis", s.axis ? "rows" : "columns"},
                          {"evaluated", "screen"},
                          {"accepted", false},
                          {"failed_checks", Json::array({"physical_readout"})},
                          {"readout_s", s.readout},
                          {"explained_rotation", s.explained},
                          {"cost_drop_ratio", s.cost_drop_ratio},
                          {"seconds", s.seconds}});
    }
  }
  if (best.correction.accepted) {
    PolishAcceptedShutter(scene, work, source, inputs, workers, limits, ba_workers, best);
    RescueRigFrames(scene, work, inputs, workers, limits, ba_workers, best);
  } else if (!inputs.frames.empty()) {
    GlobalRigFallback(scene, source, inputs, workers, limits, ba_workers, best.correction);
  }
  auto& report = best.correction.report;
  Json boresight_json = Json::array();
  for (double deg : inputs.imu_boresight_median_deg)
    boresight_json.push_back(deg >= 0 ? Json(deg) : Json(nullptr));
  report["method"] = "per-image readout rotation and per-lens readout time with the navigation "
                     "velocity, jointly with cameras, points and intrinsics, screened along rows "
                     "and columns";
  report["rig_mode"] = inputs.rig_mode;
  report["imu_attitude"] = {{"available", inputs.kinematics.has_attitude},
                            {"verified", inputs.imu_attitude_verified},
                            {"boresight_median_deg", boresight_json},
                            {"time_offset", time_offset_report}};
  report["holdout_rule"] = "whole tracks of at least three views with IDs divisible by five";
  report["training_tracks"] = inputs.training.size();
  report["validation_tracks"] = inputs.validation.size();
  report["surface_constraints"] = inputs.planes.size();
  report["axis_screen"] = screen_report;
  report["axis_attempts"] = attempts;
  report["seconds"] = Seconds(started);
  return std::move(best.correction);
}
}  // namespace geosun
