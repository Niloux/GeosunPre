#include "sfm/sfm_internal.h"
#include "sfm/structure.h"
#include "geometry/solvers.h"
#include "io/cache.h"
#include <Eigen/SVD>
#include <Eigen/Eigenvalues>
#include <atomic>
#include <thread>
#include <numeric>
#include <unordered_map>
#include <set>
#include <random>

namespace geosun {
namespace {
// Cached features become the observations of a new model, or must match those of a resumed one.
FeatureColors LoadFeatures(const Scene& scene, const fs::path& work, Reconstruction& m,
                           bool resumed) {
  FeatureColors colors(m.images.size());
  for (uint32_t id = 0; id < m.images.size(); ++id) {
    auto f = ReadFeatures(FeaturePath(work, id));
    if (f.image != id)
      throw std::runtime_error("Feature/image identity differs");
    if (resumed) {
      if (m.images[id].camera != scene.images[id].camera ||
          m.images[id].pixels.size() != f.pixels.size())
        throw std::runtime_error("Incremental feature identity differs");
      for (size_t k = 0; k < f.pixels.size(); ++k)
        if (m.images[id].pixels[k] != Eigen::Vector2d(f.pixels[k][0], f.pixels[k][1]))
          throw std::runtime_error("Incremental feature coordinates differ");
    } else {
      m.images[id].camera = scene.images[id].camera;
      for (const auto& p : f.pixels)
        m.images[id].pixels.emplace_back(p[0], p[1]);
      m.images[id].points.assign(f.pixels.size(), NoPoint);
    }
    colors[id] = std::move(f.colors);
  }
  return colors;
}
// Each point takes the colour of its feature in the first image of its track.
void ColorPoints(Reconstruction& m, const FeatureColors& colors) {
  for (uint32_t id = 0; id < m.images.size(); ++id) {
    for (uint32_t k = 0; k < m.images[id].points.size(); ++k)
      if (m.images[id].points[k] != NoPoint) {
        auto& p = m.points[m.images[id].points[k]];
        if (p.track.front().image != id)
          continue;
        p.color = colors[id][k];
      }
  }
}
}  // namespace

void FeatureCompaction::Compact(Reconstruction& model, std::vector<Pair>& pairs, FeatureColors& colors) {
  const size_t n_images = model.images.size();
  original_pixels.resize(n_images);
  original_colors = colors;
  new_to_old.resize(n_images);
  old_to_new.assign(n_images, {});
  std::vector<std::vector<uint8_t>> used(n_images);
  features_before = 0;
  for (size_t img = 0; img < n_images; ++img) {
    const size_t n = model.images[img].pixels.size();
    features_before += n;
    used[img].assign(n, 0);
    for (size_t k = 0; k < model.images[img].points.size() && k < n; ++k)
      if (model.images[img].points[k] != NoPoint)
        used[img][k] = 1;
  }
  for (const auto& pair : pairs)
    for (const auto& match : pair.inliers) {
      used[pair.a][match.a] = 1;
      used[pair.b][match.b] = 1;
    }
  for (const auto& point : model.points)
    for (const auto& obs : point.track)
      used[obs.image][obs.feature] = 1;

  features_after = 0;
  for (size_t img = 0; img < n_images; ++img) {
    auto& im = model.images[img];
    const size_t n = im.pixels.size();
    original_pixels[img] = im.pixels;
    old_to_new[img].assign(n, UINT32_MAX);
    std::vector<Eigen::Vector2d> kept_pixels;
    std::vector<uint64_t> kept_points;
    std::vector<std::array<uint8_t, 3>> kept_colors;
    auto& map_new = new_to_old[img];
    for (size_t k = 0; k < n; ++k) {
      if (!used[img][k])
        continue;
      old_to_new[img][k] = uint32_t(map_new.size());
      map_new.push_back(uint32_t(k));
      kept_pixels.push_back(im.pixels[k]);
      kept_points.push_back(k < im.points.size() ? im.points[k] : NoPoint);
      kept_colors.push_back(colors[img][k]);
    }
    features_after += map_new.size();
    im.pixels = std::move(kept_pixels);
    im.points = std::move(kept_points);
    colors[img] = std::move(kept_colors);
  }

  for (auto& pair : pairs)
    for (auto& match : pair.inliers) {
      match.a = old_to_new[pair.a][match.a];
      match.b = old_to_new[pair.b][match.b];
    }
  for (auto& point : model.points)
    for (auto& obs : point.track)
      obs.feature = old_to_new[obs.image][obs.feature];
}

// Lazily restores an original feature evicted during initial compaction so geometry-guided
// matching can attach observations across the full detected feature set.
uint32_t FeatureCompaction::EnsureFeature(Reconstruction& model, FeatureColors& colors,
                       std::vector<std::vector<uint32_t>>& lookup, uint32_t img,
                       uint32_t old_feat, size_t* restored_count) {
  const uint32_t existing = old_to_new[img][old_feat];
  if (existing != UINT32_MAX)
    return existing;
  const uint32_t new_id = uint32_t(new_to_old[img].size());
  old_to_new[img][old_feat] = new_id;
  new_to_old[img].push_back(old_feat);
  model.images[img].pixels.push_back(original_pixels[img][old_feat]);
  model.images[img].points.push_back(NoPoint);
  colors[img].push_back(original_colors[img][old_feat]);
  if (img < lookup.size())
    lookup[img].push_back(UINT32_MAX);
  if (restored_count)
    ++(*restored_count);
  return new_id;
}

void FeatureCompaction::ExpandInPlace(Reconstruction& model) const {
  for (size_t img = 0; img < model.images.size(); ++img) {
    model.images[img].pixels = original_pixels[img];
    model.images[img].points.assign(original_pixels[img].size(), NoPoint);
  }
  for (auto& point : model.points)
    for (auto& obs : point.track)
      obs.feature = new_to_old[obs.image][obs.feature];
  model.RebuildReferences();
}

Reconstruction FeatureCompaction::ExpandedCopy(const Reconstruction& model) const {
  Reconstruction copy = model;
  ExpandInPlace(copy);
  return copy;
}

Tracks::Tracks(const Reconstruction& model, const std::vector<Pair>& pairs) {
  std::vector<size_t> offset{0};
  for (const auto& image : model.images)
    offset.push_back(offset.back() + image.pixels.size());
  std::vector<size_t> parent(offset.back()), sizes(offset.back(), 1);
  std::iota(parent.begin(), parent.end(), 0);
  std::unordered_map<size_t, std::vector<uint32_t>> labels;
  auto root = [&](size_t x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  auto images = [&](size_t r) {
    const auto it = labels.find(r);
    return it != labels.end()
               ? it->second
               : std::vector<uint32_t>{uint32_t(
                     std::upper_bound(offset.begin(), offset.end(), r) - offset.begin() - 1)};
  };
  for (const auto& pair : pairs)
    for (const auto& match : pair.inliers) {
      auto a = root(offset[pair.a] + match.a), b = root(offset[pair.b] + match.b);
      if (a == b)
        continue;
      auto ia = images(a), ib = images(b);
      bool conflict = false;
      for (uint32_t id : ia)
        if (std::binary_search(ib.begin(), ib.end(), id)) {
          conflict = true;
          break;
        }
      if (conflict)
        continue;
      if (sizes[a] < sizes[b]) {
        std::swap(a, b);
        std::swap(ia, ib);
      }
      std::vector<uint32_t> merged;
      std::merge(ia.begin(), ia.end(), ib.begin(), ib.end(), std::back_inserter(merged));
      parent[b] = a;
      sizes[a] += sizes[b];
      labels[a] = std::move(merged);
      labels.erase(b);
    }
  lookup.resize(model.images.size());
  std::unordered_map<size_t, uint32_t> ids;
  for (uint32_t im = 0; im < model.images.size(); ++im) {
    lookup[im].assign(model.images[im].pixels.size(), UINT32_MAX);
    for (uint32_t k = 0; k < model.images[im].pixels.size(); ++k) {
      const auto r = root(offset[im] + k);
      if (sizes[r] < 2)
        continue;
      auto it = ids.find(r);
      if (it == ids.end()) {
        const uint32_t id = uint32_t(tracks.size());
        tracks.emplace_back();
        it = ids.emplace(r, id).first;
      }
      lookup[im][k] = it->second;
      tracks[it->second].push_back({im, k});
    }
  }
}

bool AddPoint(Reconstruction& model, const std::vector<Observation>& observations,
              uint64_t& identity, bool refine, double min_range) {
  auto point_within_range = [&](const std::vector<Observation>& obs, const Eigen::Vector3d& pt) {
    if (obs.size() < 2 || !pt.allFinite())
      return false;
    double max_baseline = 0.0;
    for (size_t i = 0; i < obs.size(); ++i) {
      const Eigen::Vector3d ci = model.images[obs[i].image].pose.Center();
      for (size_t j = i + 1; j < obs.size(); ++j)
        max_baseline = std::max(max_baseline, (ci - model.images[obs[j].image].pose.Center()).norm());
    }
    const double max_dist = std::max(2000.0, 500.0 * max_baseline);
    for (const auto& o : obs) {
      const auto& image = model.images[o.image];
      if (!image.registered)
        return false;
      const Eigen::Vector3d v = image.pose.Apply(pt);
      const double range = v.norm();
      if (v.z() <= 1e-4 || (min_range > 0.0 && range < min_range) || range > max_dist)
        return false;
    }
    return true;
  };
  if (identity != NoPoint && !model.points[identity].track.empty()) {
    auto& point = model.points[identity];
    std::set<uint32_t> seen;
    for (const auto& o : point.track)
      seen.insert(o.image);
    const size_t before = point.track.size();
    const Eigen::Vector3d prev_xyz = point.xyz;
    for (const auto& o : observations) {
      const auto& image = model.images[o.image];
      if (!image.registered || seen.count(o.image) ||
          (image.points[o.feature] != NoPoint && image.points[o.feature] != identity))
        continue;
      const auto v = image.pose.Apply(point.xyz);
      if (v.z() > 1e-4 && (min_range <= 0.0 || v.norm() >= min_range) &&
          (model.cameras[image.camera].Project(v) - image.pixels[o.feature]).norm() <= 4.5) {
        point.track.push_back(o);
        model.images[o.image].points[o.feature] = identity;
        seen.insert(o.image);
      }
    }
    if (refine || point.track.size() > before) {
      RefinePoint(model, point.track, point.xyz);
      if (!point_within_range(point.track, point.xyz)) {
        for (size_t k = before; k < point.track.size(); ++k)
          model.images[point.track[k].image].points[point.track[k].feature] = NoPoint;
        point.track.resize(before);
        point.xyz = prev_xyz;
        return false;
      }
    }
    return true;
  }
  std::vector<Observation> track;
  for (const auto& o : observations)
    if (model.images[o.image].registered && (model.images[o.image].points[o.feature] == NoPoint ||
                                             model.images[o.image].points[o.feature] == identity))
      track.push_back(o);
  if (track.size() < 2)
    return false;
  double best = 1;
  size_t first = 0, second = 0;
  std::vector<Eigen::Vector3d> rays, world;
  for (const auto& o : track) {
    const auto& image = model.images[o.image];
    const auto ray = model.cameras[image.camera].Ray(image.pixels[o.feature]);
    rays.push_back(ray);
    world.push_back(image.pose.Rotation().conjugate() * ray);
  }
  for (size_t i = 0; i < track.size(); ++i)
    for (size_t j = i + 1; j < track.size(); ++j) {
      const double cosine = world[i].dot(world[j]);
      if (cosine < best) {
        best = cosine;
        first = i;
        second = j;
      }
    }
  if (best > std::cos(.5 * Pi / 180))
    return false;
  Eigen::Vector3d point;
  if (!Triangulate(model.images[track[first].image].pose, model.images[track[second].image].pose,
                   rays[first], rays[second], point))
    return false;
  std::vector<Observation> good;
  for (const auto& o : track) {
    const auto& im = model.images[o.image];
    const auto v = im.pose.Apply(point);
    if (v.z() > 1e-4 && (min_range <= 0.0 || v.norm() >= min_range) &&
        (model.cameras[im.camera].Project(v) - im.pixels[o.feature]).norm() <= 6)
      good.push_back(o);
  }
  if (!point_within_range(good, point))
    return false;
  RefinePoint(model, good, point);
  if (!point_within_range(good, point))
    return false;
  if (identity == NoPoint) {
    identity = model.points.size();
    model.points.push_back({point, {127, 127, 127}, 0, good});
  } else {
    model.points[identity].xyz = point;
    model.points[identity].track = std::move(good);
  }
  for (const auto& o : model.points[identity].track)
    model.images[o.image].points[o.feature] = identity;
  return true;
}

namespace {
Json CompleteTracks(Reconstruction& model, const Tracks& graph, std::vector<uint64_t>& identities,
                    double min_range = 0.0) {
  const auto started = Clock::now();
  const size_t before = model.Observations();
  size_t merged = 0;
  for (size_t i = 0; i < graph.tracks.size(); ++i) {
    std::set<uint64_t> existing;
    for (const auto& o : graph.tracks[i])
      if (model.images[o.image].points[o.feature] != NoPoint)
        existing.insert(model.images[o.image].points[o.feature]);
    if (existing.size() == 1)
      identities[i] = *existing.begin();
    else if (existing.size() > 1) {
      std::map<uint32_t, uint32_t> features;
      std::vector<Observation> track;
      bool conflict = false;
      uint64_t winner = *existing.begin();
      for (uint64_t id : existing) {
        if (model.points[id].track.size() > model.points[winner].track.size())
          winner = id;
        for (const auto& o : model.points[id].track) {
          const auto inserted = features.emplace(o.image, o.feature);
          if (!inserted.second && inserted.first->second != o.feature)
            conflict = true;
          if (inserted.second)
            track.push_back(o);
        }
      }
      if (conflict)
        continue;
      Eigen::Vector3d point = model.points[winner].xyz;
      RefinePoint(model, track, point);
      bool valid = true;
      for (const auto& o : track) {
        const auto& image = model.images[o.image];
        const auto v = image.pose.Apply(point);
        valid = valid && v.z() > 1e-4 && (min_range <= 0.0 || v.norm() >= min_range) &&
                (model.cameras[image.camera].Project(v) - image.pixels[o.feature]).norm() <= 4.5;
      }
      if (!valid)
        continue;
      for (uint64_t id : existing)
        if (id != winner) {
          model.points[id].track.clear();
          ++merged;
        }
      model.points[winner].xyz = point;
      model.points[winner].track = std::move(track);
      for (const auto& o : model.points[winner].track)
        model.images[o.image].points[o.feature] = winner;
      identities[i] = winner;
    }
    AddPoint(model, graph.tracks[i], identities[i], true, min_range);
  }
  const size_t completed = model.Observations();
  model.Filter(6., .5, 0, nullptr, min_range);
  return {{"added_observations", completed - before},
          {"removed_observations", completed - model.Observations()},
          {"merged_points", merged},
          {"seconds", Seconds(started)}};
}
Json CompleteUnassignedTracks(Reconstruction& model, const Tracks& graph, double min_range = 0.0) {
  const auto started = Clock::now();
  constexpr int maximum_rounds = 3;
  const size_t before_points = std::count_if(model.points.begin(), model.points.end(),
                                           [](const auto& p) { return !p.track.empty(); });
  const size_t before_observations = model.Observations();
  // A matching component can contain more than one landmark. Once its primary
  // point is established, observations rejected by that point must still get
  // a chance to form independent tracks. Keep the current cameras fixed.
  for (int round = 0; round < maximum_rounds; ++round) {
    const size_t before = model.Observations();
    for (const auto& track : graph.tracks) {
      std::vector<Observation> unassigned;
      for (const auto& o : track)
        if (model.images[o.image].registered && model.images[o.image].points[o.feature] == NoPoint)
          unassigned.push_back(o);
      if (unassigned.size() < 2)
        continue;
      uint64_t identity = NoPoint;
      AddPoint(model, unassigned, identity, false, min_range);
    }
    model.Filter(6., .5, 0, nullptr, min_range);
    if (model.Observations() == before)
      break;
  }
  const size_t after_points = std::count_if(model.points.begin(), model.points.end(),
                                          [](const auto& p) { return !p.track.empty(); });
  return {{"added_points", after_points - before_points},
          {"added_observations", model.Observations() - before_observations},
          {"cameras_fixed", true}, {"seconds", Seconds(started)}};
}
}  // namespace

size_t Correspondences(const Reconstruction& model, const std::vector<Pair>& pairs,
                       const std::vector<size_t>& neighbors, uint32_t id,
                       std::vector<Eigen::Vector3d>* xyz,
                       std::vector<uint32_t>* features,
                       std::vector<uint64_t>* identities) {
  const auto& im = model.images[id];
  std::vector<uint8_t> supported(im.pixels.size());
  struct Vote {
    size_t count = 0;
    double score = 0;
  };
  std::map<uint32_t, std::map<uint64_t, Vote>> votes;
  for (size_t index : neighbors) {
    const auto& pair = pairs[index];
    const bool first = pair.a == id;
    const auto& other = model.images[first ? pair.b : pair.a];
    if (!other.registered)
      continue;
    for (const auto& match : pair.inliers) {
      const uint32_t feature = first ? match.a : match.b;
      const uint64_t point = other.points[first ? match.b : match.a];
      if (point == NoPoint)
        continue;
      supported[feature] = 1;
      if (xyz) {
        auto& vote = votes[feature][point];
        ++vote.count;
        vote.score += match.score;
      }
    }
  }
  if (!xyz)
    return std::count(supported.begin(), supported.end(), uint8_t(1));
  struct Candidate {
    uint32_t feature;
    uint64_t point;
    Vote vote;
  };
  std::vector<Candidate> candidates;
  for (const auto& [feature, options] : votes) {
    Candidate best{feature, NoPoint, {}};
    for (const auto& [point, vote] : options)
      if (vote.count > best.vote.count ||
          (vote.count == best.vote.count && vote.score > best.vote.score))
        best = {feature, point, vote};
    candidates.push_back(best);
  }
  std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
    if (a.vote.count != b.vote.count)
      return a.vote.count > b.vote.count;
    if (a.vote.score != b.vote.score)
      return a.vote.score > b.vote.score;
    return a.feature < b.feature;
  });
  std::set<uint64_t> used;
  for (const auto& candidate : candidates) {
    if (used.insert(candidate.point).second) {
      const auto& p = model.points[candidate.point].xyz;
      xyz->push_back(p);
      features->push_back(candidate.feature);
      identities->push_back(candidate.point);
    }
  }
  return xyz->size();
}

namespace {
bool PredictImageRotation(const Scene& scene, const Reconstruction& model,
                          const std::vector<Pair>& pairs, const std::vector<size_t>& neighbors,
                          uint32_t id, const ImuPriorContext& imu, bool in_nav_frame,
                          Eigen::Matrix3d& R_pred) {
  if (!imu.available)
    return false;
  size_t best_shared = 0, best_inliers = 0;
  uint32_t best_nbr = UINT32_MAX;
  Eigen::Matrix3d best_rel = Eigen::Matrix3d::Identity();
  for (size_t index : neighbors) {
    const auto& pair = pairs[index];
    const bool first = pair.a == id;
    const uint32_t nbr = first ? pair.b : pair.a;
    if (!model.images[nbr].registered)
      continue;
    Eigen::Matrix3d R_rel;
    if (!imu.RelativeRotation(scene, nbr, id, R_rel))
      continue;
    size_t shared = 0;
    for (const auto& m : pair.inliers)
      if (model.images[nbr].points[first ? m.b : m.a] != NoPoint)
        ++shared;
    if (shared == 0)
      continue;
    if (shared > best_shared || (shared == best_shared && pair.inliers.size() > best_inliers) ||
        (shared == best_shared && pair.inliers.size() == best_inliers && nbr < best_nbr)) {
      best_shared = shared;
      best_inliers = pair.inliers.size();
      best_nbr = nbr;
      best_rel = R_rel;
    }
  }
  if (best_nbr != UINT32_MAX) {
    R_pred = best_rel * model.images[best_nbr].pose.Rotation().toRotationMatrix();
    return true;
  }
  const uint32_t cam_id = scene.images[id].camera;
  if (in_nav_frame && imu.verified[cam_id] && imu.source[cam_id] == "navigation") {
    R_pred = imu.boresight[cam_id] * imu.body_rotation[id].conjugate().toRotationMatrix();
    return true;
  }
  return false;
}
}  // namespace

bool SolvePnPKnownRotation(const Camera& cam, const ModelImage& image,
                           const std::vector<Eigen::Vector3d>& xyz,
                           const std::vector<uint32_t>& features, const Eigen::Matrix3d& R_pred,
                           const Eigen::Vector3d* navigation, uint32_t id, Pose& out_pose,
                           size_t* out_inliers, size_t* out_cells) {
  const size_t n = xyz.size();
  if (n < 24)
    return false;
  std::vector<Eigen::Vector3d> pts(n), rays(n), rx(n);
  for (size_t i = 0; i < n; ++i) {
    pts[i] = xyz[i];
    rays[i] = cam.Ray(image.pixels[features[i]]);
    rx[i] = R_pred * pts[i];
  }
  const Eigen::Quaterniond q_pred(R_pred);
  Pose best_pose;
  size_t best_loose = 0;
  double best_loose_cost = INFINITY;
  std::mt19937 rng(id * 2654435761u ^ 0x517cc1b7u);
  std::uniform_int_distribution<size_t> choose(0, n - 1);
  size_t trials = 512;
  for (size_t trial = 0; trial < trials; ++trial) {
    const size_t i = choose(rng);
    size_t j = 0;
    do {
      j = choose(rng);
    } while (j == i);
    if (std::abs(rays[i].dot(rays[j])) > 1. - 1e-8)
      continue;
    Eigen::Matrix3d N = Eigen::Matrix3d::Zero();
    Eigen::Vector3d rhs = Eigen::Vector3d::Zero();
    for (size_t k : {i, j}) {
      const Eigen::Matrix3d P = Eigen::Matrix3d::Identity() - rays[k] * rays[k].transpose();
      N.noalias() += P;
      rhs.noalias() -= P * rx[k];
    }
    const Eigen::LDLT<Eigen::Matrix3d> ldlt(N);
    if (ldlt.info() != Eigen::Success || ldlt.vectorD().minCoeff() <= 1e-8)
      continue;
    const Eigen::Vector3d t = ldlt.solve(rhs);
    if (!t.allFinite())
      continue;
    if ((rx[i] + t).dot(rays[i]) <= 0 || (rx[j] + t).dot(rays[j]) <= 0)
      continue;
    Pose cand;
    cand.Set(q_pred, t);
    if (navigation && (cand.Center() - *navigation).norm() > NavigationGate)
      continue;
    size_t support = 0;
    double cost = 0;
    for (size_t k = 0; k < n; ++k) {
      const Eigen::Vector3d v = cand.Apply(pts[k]);
      const double err =
          v.z() > 0 ? (cam.Project(v) - image.pixels[features[k]]).squaredNorm() : INFINITY;
      support += err <= 144.;
      cost += std::min(err, 144.);
    }
    if (support > best_loose || (support == best_loose && cost < best_loose_cost)) {
      best_pose = cand;
      best_loose = support;
      best_loose_cost = cost;
    }
    if (best_loose >= 24) {
      const double success = std::pow(double(best_loose) / n, 2);
      const double needed = success >= 1 ? 32 : std::ceil(std::log(.001) / std::log1p(-success));
      trials = std::min(trials, size_t(std::clamp(needed, 32., 512.)));
    }
  }
  if (best_loose < 24)
    return false;
  auto strict_score = [&](const Pose& pose, size_t& support, double& cost, size_t& cell_count) {
    if (navigation && (pose.Center() - *navigation).norm() > NavigationGate)
      return false;
    if (RotationAngleDeg(pose.Rotation().toRotationMatrix() * R_pred.transpose()) > 5.0)
      return false;
    support = 0;
    cost = 0;
    std::set<int> cells;
    for (size_t i = 0; i < n; ++i) {
      const Eigen::Vector3d v = pose.Apply(pts[i]);
      const Eigen::Vector2d& px = image.pixels[features[i]];
      const double err = v.z() > 0 ? (cam.Project(v) - px).squaredNorm() : INFINITY;
      if (err <= 36.) {
        ++support;
        cells.insert(cam.CoverageCell(px));
      }
      cost += std::min(err, 36.);
    }
    cell_count = cells.size();
    return true;
  };
  Pose cur = best_pose;
  size_t cur_support = 0, cur_cells = 0;
  double cur_cost = INFINITY;
  strict_score(cur, cur_support, cur_cost, cur_cells);
  for (int round = 0; round < 2; ++round) {
    const double threshold = round == 0 ? 12.0 : 6.0;
    std::vector<Eigen::Vector3d> fit_points;
    std::vector<Eigen::Vector2d> fit_pixels;
    for (size_t i = 0; i < n; ++i) {
      const Eigen::Vector3d v = cur.Apply(pts[i]);
      const Eigen::Vector2d& px = image.pixels[features[i]];
      if (v.z() > 0 && (cam.Project(v) - px).norm() <= threshold) {
        fit_points.push_back(pts[i]);
        fit_pixels.push_back(px);
      }
    }
    if (fit_points.size() < 6)
      break;
    Pose cand = cur;
    RefinePose(cam, cand, fit_points, fit_pixels);
    size_t cand_support = 0, cand_cells = 0;
    double cand_cost = INFINITY;
    if (strict_score(cand, cand_support, cand_cost, cand_cells) &&
        (cand_support > cur_support || (cand_support == cur_support && cand_cost < cur_cost))) {
      cur = cand;
      cur_support = cand_support;
      cur_cost = cand_cost;
      cur_cells = cand_cells;
    } else if (round == 1) {
      break;
    }
  }
  if (cur_support < MinimumImageObservations || cur_cells < MinimumImageCells)
    return false;
  out_pose = cur;
  if (out_inliers)
    *out_inliers = cur_support;
  if (out_cells)
    *out_cells = cur_cells;
  return true;
}

// With the model in the navigation frame, pose hypotheses whose centre is beyond the navigation
// gate are rejected: repeated texture can otherwise support a pose shifted along the pattern.
PoseEstimate EstimateImagePose(const Scene& scene, const Reconstruction& model,
                               const std::vector<Pair>& pairs,
                               const std::vector<size_t>& neighbors, uint32_t id,
                               const std::vector<Eigen::Vector3d>& xyz,
                               const std::vector<uint32_t>& features,
                               const Eigen::Vector3d* navigation, const ImuPriorContext& imu,
                               bool in_nav_frame) {
  PoseEstimate result;
  if (xyz.size() < 24)
    return result;
  const auto& image = model.images[id];
  const auto& cam = model.cameras[image.camera];
  Pose selected;
  size_t maximum = 0;
  double best_cost = INFINITY;
  auto score = [&](const Pose& pose) {
    if (navigation && (pose.Center() - *navigation).norm() > NavigationGate)
      return false;
    size_t support = 0;
    double cost = 0;
    for (size_t i = 0; i < xyz.size(); ++i) {
      const auto v = pose.Apply(xyz[i]);
      const double error =
          v.z() > 0 ? (cam.Project(v) - image.pixels[features[i]]).squaredNorm() : INFINITY;
      support += error <= 36;
      cost += std::min(error, 36.);
    }
    if (support > maximum || (support == maximum && cost < best_cost)) {
      selected = pose;
      maximum = support;
      best_cost = cost;
      return true;
    }
    return false;
  };
  // Bearing rays directly serve the minimal P3P solver without perspective blowup;
  // consensus scoring stays in original fisheye image pixels.
  std::vector<Eigen::Vector3d> rays;
  rays.reserve(xyz.size());
  for (size_t i = 0; i < xyz.size(); ++i)
    rays.push_back(cam.Ray(image.pixels[features[i]]));
  std::mt19937 rng(id * 2654435761u ^ 0x9e3779b9u);
  std::uniform_int_distribution<size_t> choose(0, xyz.size() - 1);
  size_t trials = 2000;
  for (size_t trial = 0; trial < trials; ++trial) {
    std::array<size_t, 3> ids;
    for (size_t k = 0; k < ids.size(); ++k) {
      size_t picked;
      do {
        picked = choose(rng);
      } while (std::find(ids.begin(), ids.begin() + k, picked) != ids.begin() + k);
      ids[k] = picked;
    }
    const Eigen::Vector3d ab = xyz[ids[1]] - xyz[ids[0]];
    const Eigen::Vector3d ac = xyz[ids[2]] - xyz[ids[0]];
    if (ab.cross(ac).norm() <= 1e-8 * ab.norm() * ac.norm())
      continue;
    const auto candidates =
        SolveP3P({xyz[ids[0]], xyz[ids[1]], xyz[ids[2]]},
                 {rays[ids[0]], rays[ids[1]], rays[ids[2]]});
    for (const auto& cand : candidates)
      score(cand);
    if (maximum >= 24) {
      const double success = std::pow(double(maximum) / xyz.size(), 3);
      const double needed = success >= 1 ? 32 : std::ceil(std::log(.001) / std::log1p(-success));
      trials = std::min(trials, size_t(std::clamp(needed, 32., 2000.)));
    }
  }
  bool free_ok = false;
  size_t free_cells = 0;
  if (maximum >= 24) {
    for (int round = 0; round < 2; ++round) {
      std::vector<Eigen::Vector3d> fit_points;
      std::vector<Eigen::Vector2d> fit_pixels;
      for (size_t i = 0; i < xyz.size(); ++i) {
        const Eigen::Vector3d& point = xyz[i];
        const auto v = selected.Apply(point);
        const auto& pixel = image.pixels[features[i]];
        if (v.z() > 0 && (cam.Project(v) - pixel).norm() <= 6) {
          fit_points.push_back(point);
          fit_pixels.push_back(pixel);
        }
      }
      Pose pose = selected;
      RefinePose(cam, pose, fit_points, fit_pixels);
      if (!score(pose))
        break;
    }
    std::set<int> cells;
    for (size_t i = 0; i < xyz.size(); ++i) {
      const auto v = selected.Apply(xyz[i]);
      const auto& pixel = image.pixels[features[i]];
      if (v.z() > 0 && (cam.Project(v) - pixel).norm() <= 6)
        cells.insert(cam.CoverageCell(pixel));
    }
    free_cells = cells.size();
    free_ok = maximum >= MinimumImageObservations && free_cells >= MinimumImageCells;
  }
  Eigen::Matrix3d R_pred;
  if (PredictImageRotation(scene, model, pairs, neighbors, id, imu, in_nav_frame, R_pred)) {
    if (!free_ok) {
      Pose known_pose;
      size_t known_inliers = 0, known_cells = 0;
      if (!SolvePnPKnownRotation(cam, image, xyz, features, R_pred, navigation, id, known_pose,
                                 &known_inliers, &known_cells))
        return result;
      result.ok = true;
      result.pose = known_pose;
      result.inliers = known_inliers;
      result.occupied_cells = known_cells;
      result.imu_action = PoseEstimate::ImuAction::Rescued;
      return result;
    }
    const double angle_err =
        RotationAngleDeg(selected.Rotation().toRotationMatrix() * R_pred.transpose());
    if (angle_err > 3.0) {
      Pose known_pose;
      size_t known_inliers = 0, known_cells = 0;
      if (SolvePnPKnownRotation(cam, image, xyz, features, R_pred, navigation, id, known_pose,
                                &known_inliers, &known_cells)) {
        result.ok = true;
        result.pose = known_pose;
        result.inliers = known_inliers;
        result.occupied_cells = known_cells;
        result.imu_action = PoseEstimate::ImuAction::Overruled;
        return result;
      }
      if (angle_err > 8.0) {
        result.imu_action = PoseEstimate::ImuAction::Rejected;
        return result;
      }
    }
  } else if (!free_ok) {
    return result;
  }
  result.ok = true;
  result.pose = selected;
  result.inliers = maximum;
  result.occupied_cells = free_cells;
  return result;
}

Eigen::Vector3d LocalNavigationTarget(const Scene& scene, const Reconstruction& model,
                                      const std::vector<Pair>& pairs,
                                      const std::vector<size_t>& neighbors,
                                      const std::vector<Eigen::Vector3d>& positions, uint32_t id,
                                      Eigen::Vector3d* out_offset, double* out_spread) {
  if (out_offset)
    out_offset->setZero();
  if (out_spread)
    *out_spread = 0.0;
  if (id >= positions.size() || !positions[id].allFinite())
    return Eigen::Vector3d::Zero();
  constexpr double kMaxSaneDriftM = 5.0;
  std::array<std::vector<double>, 3> axes;
  std::vector<Eigen::Vector3d> pair_dvs;
  std::set<uint32_t> used;
  auto push_neighbor = [&](uint32_t v, bool from_pair) {
    if (v >= model.images.size() || v >= positions.size() || !model.images[v].registered ||
        !positions[v].allFinite() || !used.insert(v).second)
      return;
    const Eigen::Vector3d dv = model.images[v].pose.Center() - positions[v];
    if (!dv.allFinite() || dv.norm() > kMaxSaneDriftM)
      return;
    for (int k = 0; k < 3; ++k)
      axes[size_t(k)].push_back(dv[k]);
    if (from_pair)
      pair_dvs.push_back(dv);
  };
  for (const size_t pidx : neighbors) {
    const auto& pr = pairs[pidx];
    push_neighbor(pr.a == id ? pr.b : pr.a, true);
  }
  if (axes[0].size() < 2 && id < scene.images.size()) {
    const double t_id = ExposureTime(scene.images[id]);
    for (uint32_t v = 0; v < model.images.size() && v < scene.images.size(); ++v) {
      if (!model.images[v].registered || v >= positions.size() || !positions[v].allFinite())
        continue;
      if ((positions[v] - positions[id]).squaredNorm() <= 144.0 ||
          std::abs(ExposureTime(scene.images[v]) - t_id) <= 12.0)
        push_neighbor(v, false);
    }
  }
  Eigen::Vector3d offset = Eigen::Vector3d::Zero();
  if (!axes[0].empty()) {
    for (int k = 0; k < 3; ++k)
      offset[k] = Quantile(axes[size_t(k)], 0.5);
  }
  if (out_spread && pair_dvs.size() >= 2) {
    // Robust arm-collision spread over visual pair neighbors: on smooth bent SLAM all visual
    // neighbors share nearly the same drift (spread < 0.15 m); when two drifted arms meet,
    // neighbors split into two clusters with large deviation from the median. Taking the
    // 2nd-largest deviation when >= 4 neighbors exist ignores any single outlier neighbor.
    std::vector<double> devs;
    devs.reserve(pair_dvs.size());
    for (const auto& dv : pair_dvs)
      devs.push_back((dv - offset).norm());
    std::sort(devs.rbegin(), devs.rend());
    *out_spread = devs.size() >= 4 ? devs[1] : devs[0];
  }
  if (out_offset)
    *out_offset = offset;
  return positions[id] + offset;
}

Json DiagnoseStallNavigationGate(const Scene& scene, const Reconstruction& model,
                                 const std::vector<Pair>& pairs,
                                 const std::vector<std::vector<size_t>>& adjacency,
                                 const std::vector<Eigen::Vector3d>& positions,
                                 const ImuPriorContext& imu, bool in_nav_frame,
                                 const std::vector<uint32_t>& missing) {
  std::vector<uint32_t> sorted_missing = missing;
  std::sort(sorted_missing.begin(), sorted_missing.end());
  size_t frontier_candidates = 0;
  std::vector<double> nav_errors;
  Json rejected_samples = Json::array();
  for (uint32_t id : sorted_missing) {
    if (id >= model.images.size() || model.images[id].registered || id >= adjacency.size())
      continue;
    std::vector<Eigen::Vector3d> xyz;
    std::vector<uint32_t> features;
    std::vector<uint64_t> identities;
    const size_t cand_obs =
        Correspondences(model, pairs, adjacency[id], id, &xyz, &features, &identities);
    if (cand_obs < 24)
      continue;
    ++frontier_candidates;
    if (!in_nav_frame || id >= positions.size() || !positions[id].allFinite())
      continue;
    const PoseEstimate est = EstimateImagePose(scene, model, pairs, adjacency[id], id, xyz,
                                               features, nullptr, imu, true);
    if (!est.ok)
      continue;
    const Eigen::Vector3d target =
        LocalNavigationTarget(scene, model, pairs, adjacency[id], positions, id);
    const double nav_err_m = (est.pose.Center() - target).norm();
    if (!std::isfinite(nav_err_m) || nav_err_m <= NavigationGate)
      continue;
    nav_errors.push_back(nav_err_m);
    rejected_samples.push_back({{"image_index", id},
                                {"name", id < scene.images.size() ? scene.images[id].name : ""},
                                {"candidate_observations", cand_obs},
                                {"inliers", est.inliers},
                                {"occupied_cells", est.occupied_cells},
                                {"nav_err_m", nav_err_m}});
  }
  Json err_summary = nullptr;
  if (!nav_errors.empty()) {
    std::sort(nav_errors.begin(), nav_errors.end());
    err_summary = {{"min", nav_errors.front()},
                   {"median", Quantile(nav_errors, 0.5)},
                   {"p90", Quantile(nav_errors, 0.9)},
                   {"max", nav_errors.back()}};
  }
  return {{"stalled", true},
          {"unregistered_images", sorted_missing.size()},
          {"frontier_candidates", frontier_candidates},
          {"navigation_gate_active", in_nav_frame},
          {"navigation_gate_m", NavigationGate},
          {"navigation_gate_rejected_images", rejected_samples.size()},
          {"navigation_gate_error_m", std::move(err_summary)},
          {"rejected_samples", std::move(rejected_samples)}};
}

namespace {
bool Register(const Scene& scene, Reconstruction& model, const std::vector<Pair>& pairs,
              const std::vector<size_t>& neighbors, uint32_t id,
              const Eigen::Vector3d* navigation, ImuPriorContext& imu, bool in_nav_frame) {
  std::vector<Eigen::Vector3d> xyz;
  std::vector<uint32_t> features;
  std::vector<uint64_t> identities;
  if (Correspondences(model, pairs, neighbors, id, &xyz, &features, &identities) < 24)
    return false;
  const PoseEstimate est = EstimateImagePose(scene, model, pairs, neighbors, id, xyz, features,
                                             navigation, imu, in_nav_frame);
  if (est.imu_action == PoseEstimate::ImuAction::Rescued)
    ++imu.pnp_rescued;
  else if (est.imu_action == PoseEstimate::ImuAction::Overruled)
    ++imu.pnp_overruled;
  else if (est.imu_action == PoseEstimate::ImuAction::Rejected)
    ++imu.pnp_rejected;
  if (!est.ok)
    return false;
  auto& image = model.images[id];
  const auto& cam = model.cameras[image.camera];
  const Pose& selected = est.pose;
  image.pose = selected;
  image.registered = true;
  for (size_t i = 0; i < xyz.size(); ++i) {
    const auto v = selected.Apply(model.points[identities[i]].xyz);
    if (v.z() > 1e-4 && (cam.Project(v) - image.pixels[features[i]]).norm() <= 6) {
      model.points[identities[i]].track.push_back({id, features[i]});
      image.points[features[i]] = identities[i];
    }
  }
  return true;
}
}  // namespace

std::set<uint64_t> CalibrationTracks(const Scene& scene, const Reconstruction& model,
                                     Json& report) {
  std::set<uint64_t> selected;
  std::vector<size_t> observations(model.images.size());
  std::vector<std::set<int>> cells(model.images.size());
  std::vector<uint32_t> parent(model.images.size());
  std::iota(parent.begin(), parent.end(), 0);
  auto root = [&](uint32_t id) {
    while (parent[id] != id) {
      parent[id] = parent[parent[id]];
      id = parent[id];
    }
    return id;
  };
  std::array<std::array<size_t, 4>, 2> angles{};
  for (uint64_t id = 0; id < model.points.size(); ++id) {
    const auto& point = model.points[id];
    if (point.track.size() < 3 || point.error > 2)
      continue;
    bool parallax = false;
    for (size_t a = 0; a < point.track.size() && !parallax; ++a)
      for (size_t b = a + 1; b < point.track.size(); ++b) {
        const auto ra = (point.xyz - model.images[point.track[a].image].pose.Center()).normalized();
        const auto rb = (point.xyz - model.images[point.track[b].image].pose.Center()).normalized();
        if (ra.dot(rb) <= std::cos(Pi / 180)) {
          parallax = true;
          break;
        }
      }
    if (!parallax)
      continue;
    selected.insert(id);
    for (const auto& o : point.track) {
      parent[root(o.image)] = root(point.track.front().image);
      const auto& im = model.images[o.image];
      const auto& camera = scene.cameras[im.camera];
      const auto& xy = im.pixels[o.feature];
      ++observations[o.image];
      cells[o.image].insert(camera.CoverageCell(xy));
      const double angle = std::acos(std::clamp(camera.Ray(xy).z(), -1., 1.));
      ++angles[im.camera][std::clamp(int(angle * 180 / Pi / 20), 0, 3)];
    }
  }
  std::vector<uint32_t> insufficient;
  bool connected = true;
  Json per_image = Json::array();
  for (uint32_t id = 0; id < model.images.size(); ++id)
    if (model.images[id].registered) {
      per_image.push_back({{"image_index", id},
                           {"observations", observations[id]},
                           {"occupied_cells", cells[id].size()}});
      if (observations[id] < MinimumImageObservations || cells[id].size() < MinimumImageCells)
        insufficient.push_back(id);
      connected = connected && root(id) == root(model.gauge_image);
    }
  report = {{"points", selected.size()},
            {"observations", std::accumulate(observations.begin(), observations.end(), size_t(0))},
            {"minimum_track_length", 3},
            {"minimum_angle_degrees", 1},
            {"maximum_mean_error_px", 2},
            {"minimum_image_observations", 32},
            {"minimum_image_cells", 8},
            {"minimum_supported_angle_bands", 3},
            {"minimum_observations_per_angle_band", 100},
            {"image_graph_connected", connected},
            {"observations_by_angle", angles},
            {"per_image", per_image},
            {"insufficient_images", insufficient}};
  if (!insufficient.empty()) {
    const auto id = insufficient.front();
    throw CalibrationCoverageIncomplete(
        insufficient, "Calibration lacks image coverage: " + scene.images[id].name + " (" +
                          std::to_string(observations[id]) + " observations, " +
                          std::to_string(cells[id].size()) + " cells)");
  }
  if (!connected)
    throw std::runtime_error("Calibration track graph is disconnected");
  for (uint32_t cid = 0; cid < angles.size(); ++cid) {
    const auto& bins = angles[cid];
    const bool used = std::any_of(model.images.begin(), model.images.end(), [&](const auto& image) {
      return image.registered && image.camera == cid;
    });
    if (used && std::count_if(bins.begin(), bins.end(), [](size_t n) { return n >= 100; }) < 3)
      throw std::runtime_error("Calibration needs at least three supported angle bands per lens");
  }
  return selected;
}

Reconstruction Reconstruct(const Scene& scene, const fs::path& work, int workers, Json& report,
                           bool stable_calibration, bool allow_partial, int ba_workers) {
  if (!ba_workers)
    ba_workers = workers;
  const auto started = Clock::now();
  Reconstruction m;
  const auto checkpoint = work / "cache/incremental.bin";
  double selection_seconds = 0, registration_seconds = 0, triangulation_seconds = 0,
         filter_seconds = 0, checkpoint_seconds = 0;
  // Empty until the model is moved into the navigation frame; then every BA holds the camera
  // centres to navigation, registration is gated by it, and metric range bounds apply.
  std::vector<Eigen::Vector3d> nav;
  auto active_min_range = [&] { return nav.empty() ? 0.0 : MinMetricRangeM; };
  auto filter = [&] {
    const auto phase = Clock::now();
    m.Filter(6., .5, 0, nullptr, active_min_range());
    filter_seconds += Seconds(phase);
  };
  auto filter_subset = [&](const std::set<uint32_t>& subset) {
    const auto phase = Clock::now();
    m.FilterSubset(subset, 6., .5, active_min_range());
    filter_seconds += Seconds(phase);
  };
  FeatureCompaction compaction;
  auto last_checkpoint = Clock::now();
  auto save_checkpoint = [&] {
    const auto phase = Clock::now();
    WriteModel(checkpoint, compaction.ExpandedCopy(m));
    checkpoint_seconds += Seconds(phase);
    last_checkpoint = Clock::now();
  };
  const bool resumed = fs::exists(checkpoint);
  if (resumed) {
    m = ReadModel(checkpoint);
    if (m.images.size() != scene.images.size())
      throw std::runtime_error("Incremental image count differs");
    Log("Resume SfM at " + std::to_string(m.Registered()) + "/" + std::to_string(m.images.size()));
  } else {
    m.cameras = scene.cameras;
    m.images.resize(scene.images.size());
  }
  auto colors = LoadFeatures(scene, work, m, resumed);
  const double cache_read_seconds = Seconds(started);
  const auto catalog = ReadJson(work / "cache/pairs.json");
  std::vector<std::array<uint32_t, 2>> candidates;
  for (const auto& pair : catalog.at("pairs"))
    candidates.push_back(pair.get<std::array<uint32_t, 2>>());
  const auto geometry_started = Clock::now();
  ImuPriorContext imu;
  imu.Initialize(scene);
  // Pair verification uses the whole CPU.
  const int geometry_workers =
      std::clamp(int(std::thread::hardware_concurrency()), workers, 32);
  auto pairs = VerifyPairs(scene, m, work, candidates, geometry_workers, imu);
  std::vector<RelativeRotationPrior> rel_rot_priors = imu.BuildRelativeRotationPriors(scene);
  const double geometry_seconds = Seconds(geometry_started);
  const auto graph_started = Clock::now();
  compaction.Compact(m, pairs, colors);
  Log("Compacted features: " + std::to_string(compaction.features_before) + " -> " +
      std::to_string(compaction.features_after));
  Tracks graph(m, pairs);
  std::vector<uint64_t> points(graph.tracks.size(), NoPoint);
  size_t guided_rounds = 0, guided_attempted = 0, guided_registered = 0;
  double guided_rescue_seconds = 0.;
  std::vector<std::vector<size_t>> adjacency(m.images.size());
  for (size_t i = 0; i < pairs.size(); ++i)
    if (!pairs[i].inliers.empty()) {
      adjacency[pairs[i].a].push_back(i);
      adjacency[pairs[i].b].push_back(i);
    }
  Json optimization = Json::array();
  Json completion = Json::array();
  Json calibration_selection = Json::array();
  Json navigation_frame = {{"used", false}};
  const double graph_seconds = Seconds(graph_started);
  const auto positions = NavigationPositions(scene);
  // SfM bundle adjustment, with the navigation prior once it applies. Synchronous L/R poses are
  // not tied here: a global-shutter pose absorbs its own lens's readout distortion, so they are
  // not rigid (on 展厅 a rig-constrained SfM left the L readout time at zero later on, and a rig
  // pose hypothesis in registration lost three R exposures).
  auto ba = [&](const std::string& stage, int iterations, const std::set<uint32_t>& variable = {},
                const std::set<uint64_t>& selected = {}, double function_tolerance = 0.) {
    OptimizationOptions opt;
    opt.workers = ba_workers;
    opt.iterations = iterations;
    opt.function_tolerance = function_tolerance;
    opt.variable_images = variable;
    opt.navigation = nav;
    opt.selected_points = selected;
    opt.relative_rotations = rel_rot_priors;
    if (!nav.empty())
      opt.relative_positions = BuildRelativePositionPriors(scene, m, nav);
    return Optimize(m, scene.cameras, stage, opt);
  };
  std::vector<uint32_t> reg_neighbors(m.images.size(), 0);
  auto rebuild_reg_neighbors = [&] {
    std::fill(reg_neighbors.begin(), reg_neighbors.end(), 0);
    for (uint32_t i = 0; i < m.images.size(); ++i) {
      if (!m.images[i].registered)
        continue;
      for (const size_t pidx : adjacency[i]) {
        const uint32_t nb = pairs[pidx].a == i ? pairs[pidx].b : pairs[pidx].a;
        ++reg_neighbors[nb];
      }
    }
  };
  auto mark_registered = [&](uint32_t id) {
    for (const size_t pidx : adjacency[id]) {
      const uint32_t nb = pairs[pidx].a == id ? pairs[pidx].b : pairs[pidx].a;
      ++reg_neighbors[nb];
    }
  };
  std::set<uint32_t> recent;
  auto unregister = [&](const std::vector<uint32_t>& ids) {
    for (uint32_t id : ids) {
      m.images[id].registered = false;
      recent.erase(id);
    }
    for (auto& point : m.points)
      point.track.erase(
          std::remove_if(point.track.begin(), point.track.end(),
                         [&](const auto& o) { return !m.images[o.image].registered; }),
          point.track.end());
    filter();
    rebuild_reg_neighbors();
  };
  Json seed_report = nullptr;
  if (resumed) {
    for (size_t i = 0; i < graph.tracks.size(); ++i) {
      std::set<uint64_t> existing;
      for (const auto& o : graph.tracks[i])
        if (m.images[o.image].points[o.feature] != NoPoint)
          existing.insert(m.images[o.image].points[o.feature]);
      if (existing.size() == 1)
        points[i] = *existing.begin();
    }
  } else {
    struct SeedCandidate {
      const Pair* pair = nullptr;
      int tier = 0;
      double score = 0.;
      double baseline_m = 0.;
      size_t local_neighbors = 0;
      double local_transverse_m = 0.;
      double imu_error_deg = -1.;
    };
    SeedCandidate best_seed;
    for (const auto& p : pairs) {
      const double baseline_m = (positions[p.a] - positions[p.b]).norm();
      if (p.inliers.size() < 100 || p.angle < 1. || baseline_m <= .2)
        continue;
      bool imu_ok = true;
      double imu_error_deg = -1.;
      Eigen::Matrix3d R_prior;
      if (imu.RelativeRotation(scene, p.a, p.b, R_prior)) {
        imu_error_deg = RotationAngleDeg(p.relative.Rotation().toRotationMatrix() * R_prior.transpose());
        imu_ok = imu_error_deg <= 3.0;
      }
      std::set<uint32_t> local_ids{p.a, p.b};
      for (const uint32_t end_id : {p.a, p.b})
        for (const size_t pidx : adjacency[end_id]) {
          const auto& nb = pairs[pidx];
          if (nb.inliers.size() < 48)
            continue;
          local_ids.insert(nb.a == end_id ? nb.b : nb.a);
        }
      Eigen::Vector3d mean = Eigen::Vector3d::Zero();
      std::array<size_t, 2> local_cam{};
      for (const uint32_t id : local_ids) {
        mean += positions[id];
        ++local_cam[scene.images[id].camera];
      }
      mean /= double(local_ids.size());
      Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
      for (const uint32_t id : local_ids) {
        const Eigen::Vector3d d = positions[id] - mean;
        cov += d * d.transpose();
      }
      cov /= double(local_ids.size());
      const double lambda2 =
          Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(cov).eigenvalues()[1];
      const double transverse_m = std::sqrt(std::max(0., lambda2));
      int tier = 0;
      if (imu_ok && local_ids.size() >= 8 && transverse_m >= 0.30)
        tier = 2;
      else if (imu_ok && local_ids.size() >= 4)
        tier = 1;
      const bool cross_lens = scene.images[p.a].camera != scene.images[p.b].camera;
      const double angle_weight = std::min(p.angle, 20.0);
      const double spread_weight = std::clamp(transverse_m / 0.5, 0.5, 3.0);
      const double hub_weight = std::sqrt(double(std::min<size_t>(local_ids.size(), 32)));
      const double lens_weight =
          cross_lens ? 1.5 : ((local_cam[0] >= 2 && local_cam[1] >= 2) ? 1.15 : 1.0);
      const double score =
          double(p.inliers.size()) * angle_weight * spread_weight * hub_weight * lens_weight;
      if (!best_seed.pair || tier > best_seed.tier ||
          (tier == best_seed.tier && score > best_seed.score))
        best_seed = {&p, tier, score, baseline_m, local_ids.size(), transverse_m, imu_error_deg};
    }
    if (!best_seed.pair)
      throw std::runtime_error("No nondegenerate reconstruction seed");
    const Pair* seed = best_seed.pair;
    m.gauge_image = seed->a;
    m.scale_image = seed->b;
    m.gauge_baseline = 1;
    m.images[seed->a].registered = true;
    m.images[seed->b].registered = true;
    m.images[seed->b].pose = seed->relative;
    const auto triangulation_started = Clock::now();
    for (uint32_t i = 0; i < graph.tracks.size(); ++i)
      AddPoint(m, graph.tracks[i], points[i]);
    m.RebuildReferences();
    triangulation_seconds += Seconds(triangulation_started);
    optimization.push_back(ba("fixed", 100));
    filter();
    seed_report = {{"image_a", seed->a},
                   {"image_b", seed->b},
                   {"name_a", scene.images[seed->a].name},
                   {"name_b", scene.images[seed->b].name},
                   {"inliers", seed->inliers.size()},
                   {"angle_deg", seed->angle},
                   {"baseline_m", best_seed.baseline_m},
                   {"local_neighbors", best_seed.local_neighbors},
                   {"local_transverse_m", best_seed.local_transverse_m},
                   {"imu_error_deg", best_seed.imu_error_deg},
                   {"tier", best_seed.tier}};
    Log("Seed " + scene.images[seed->a].name + " + " + scene.images[seed->b].name +
        " (tier " + std::to_string(best_seed.tier) + ", neighbors " +
        std::to_string(best_seed.local_neighbors) + ", spread " +
        std::to_string(best_seed.local_transverse_m) + " m, baseline " +
        std::to_string(best_seed.baseline_m) + " m, imu_err " +
        std::to_string(best_seed.imu_error_deg) + " deg)");
  }
  size_t last_global = m.Registered();
  if (!resumed)
    recent = {m.gauge_image, m.scale_image};
  std::array<size_t, 2> resumed_counts{};
  for (const auto& image : m.images)
    if (image.registered)
      ++resumed_counts[image.camera];
  bool calibrated =
      resumed && m.Registered() >= 32 && resumed_counts[0] >= 8 && resumed_counts[1] >= 8;
  bool principal_calibrated =
      resumed && m.Registered() >= 96 && resumed_counts[0] >= 32 && resumed_counts[1] >= 32;
  auto lens_counts = [&] {
    std::array<size_t, 2> counts{};
    for (const auto& image : m.images)
      if (image.registered)
        ++counts[image.camera];
    return counts;
  };
  auto growth_stage = [&]() -> std::string {
    if (principal_calibrated)
      return "principal";
    return calibrated ? "radial" : "fixed";
  };
  // Move the visual model into the navigation frame as soon as the 7-DOF transform is well
  // constrained: either from >= 8 images spanning >= 0.3 m transversely, or (even on collinear
  // corridors / seeds) via 4-DOF scale+translation anchored to verified hand-eye IMU orientations.
  // Exposures beyond the navigation gate are unregistered and may register again under the gate.
  auto to_navigation = [&](bool allow_majority = false) -> bool {
    std::vector<uint32_t> ids;
    std::vector<Eigen::Vector3d> centers, targets;
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (uint32_t id = 0; id < m.images.size(); ++id)
      if (m.images[id].registered) {
        ids.push_back(id);
        centers.push_back(m.images[id].pose.Center());
        targets.push_back(positions[id]);
        mean += positions[id];
      }
    if (ids.size() < 2)
      return false;
    mean /= double(ids.size());
    Similarity fit;
    bool have_fit = false;
    bool imu_anchored = false;
    if (ids.size() >= 8) {
      Eigen::Matrix3d spread = Eigen::Matrix3d::Zero();
      for (const auto& p : targets)
        spread += (p - mean) * (p - mean).transpose();
      if (Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(spread / double(ids.size()))
              .eigenvalues()[1] >= .3 * .3) {
        try {
          fit = RobustSimilarity(centers, targets, NavigationGate);
          have_fit = true;
        } catch (const std::runtime_error&) {
        }
      }
    }
    if (!have_fit) {
      if (auto anchored = FitImuAnchoredSimilarity(scene, m, imu, ids, centers, targets)) {
        fit = *anchored;
        have_fit = true;
        imu_anchored = true;
      }
    }
    if (!have_fit)
      return false;
    std::vector<uint32_t> inliers, outliers;
    std::vector<Eigen::Vector3d> inlier_targets;
    std::vector<uint8_t> is_inlier(m.images.size(), 0);
    Json omitted = Json::array();
    for (size_t k = 0; k < ids.size(); ++k) {
      const double error = (fit.Apply(centers[k]) - targets[k]).norm();
      if (error > NavigationGate) {
        outliers.push_back(ids[k]);
        omitted.push_back({{"image_index", ids[k]}, {"error_m", error}});
      } else {
        inliers.push_back(ids[k]);
        inlier_targets.push_back(targets[k]);
        is_inlier[ids[k]] = 1;
      }
    }
    const size_t min_inliers = imu_anchored ? 2 : 8;
    if (ids.size() == 2 && !outliers.empty())
      return false;
    if (!allow_majority && outliers.size() > ids.size() / 10)
      return false;
    if (allow_majority && inliers.size() < std::max<size_t>(min_inliers, ids.size() / 2 + 1))
      return false;
    if (!outliers.empty()) {
      if (inliers.size() < min_inliers)
        return false;
      if (!imu_anchored) {
        Eigen::Vector3d inlier_mean = Eigen::Vector3d::Zero();
        for (const auto& p : inlier_targets)
          inlier_mean += p;
        inlier_mean /= double(inlier_targets.size());
        Eigen::Matrix3d inlier_spread = Eigen::Matrix3d::Zero();
        for (const auto& p : inlier_targets)
          inlier_spread += (p - inlier_mean) * (p - inlier_mean).transpose();
        if (Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(inlier_spread /
                                                           double(inlier_targets.size()))
                .eigenvalues()[1] < .3 * .3)
          return false;
      } else {
        double max_span = 0.0;
        for (size_t a = 0; a < inlier_targets.size(); ++a)
          for (size_t b = a + 1; b < inlier_targets.size(); ++b)
            max_span = std::max(max_span, (inlier_targets[a] - inlier_targets[b]).norm());
        if (max_span < 1.0)
          return false;
      }
      size_t supported_points = 0;
      for (const auto& point : m.points) {
        if (point.track.empty())
          continue;
        size_t count = 0;
        for (const auto& o : point.track)
          if (is_inlier[o.image] && ++count >= 2)
            break;
        if (count >= 2 && ++supported_points >= 24)
          break;
      }
      if (supported_points < 24)
        return false;
    }
    m.Apply(fit);
#ifndef GEOSUN_DELIVERY_MODE
    for (uint32_t id : outliers)
      Log("Unregister " + scene.images[id].name + " (beyond the navigation gate)");
#endif
    unregister(outliers);
    Json replaced_refs = nullptr;
    if (!m.images[m.gauge_image].registered || !m.images[m.scale_image].registered) {
      std::vector<uint32_t> candidates;
      for (uint32_t id = 0; id < m.images.size(); ++id)
        if (m.images[id].registered &&
            std::any_of(m.images[id].points.begin(), m.images[id].points.end(),
                        [](uint64_t p) { return p != NoPoint; }))
          candidates.push_back(id);
      if (candidates.size() < 2) {
        candidates.clear();
        for (uint32_t id = 0; id < m.images.size(); ++id)
          if (m.images[id].registered)
            candidates.push_back(id);
      }
      if (candidates.size() < 2)
        throw std::runtime_error("Insufficient registered images for reference pair");
      auto farthest = [&](uint32_t ref) {
        uint32_t best_id = candidates[0];
        double best_dist = -1.;
        for (uint32_t id : candidates) {
          const double d = (positions[id] - positions[ref]).norm();
          if (d > best_dist) {
            best_dist = d;
            best_id = id;
          }
        }
        return best_id;
      };
      const uint32_t a = farthest(candidates[0]);
      const uint32_t b = farthest(a);
      m.gauge_image = a;
      m.scale_image = b;
      m.gauge_baseline = (m.images[a].pose.Center() - m.images[b].pose.Center()).norm();
      Log("Replaced navigation-outlier reference images: " + scene.images[a].name + " + " +
          scene.images[b].name);
      replaced_refs = Json::array({a, b});
    }
    nav = positions;
    imu.RefreshFromNavigationModel(m);
    rel_rot_priors = imu.BuildRelativeRotationPriors(scene);
    navigation_frame = {{"used", true},
                        {"method", imu_anchored ? "imu_anchored" : "similarity"},
                        {"registered_images", ids.size()},
                        {"scale", fit.scale},
                        {"unregistered", omitted}};
    if (!replaced_refs.is_null())
      navigation_frame["replaced_reference_images"] = replaced_refs;
    optimization.push_back(ba(growth_stage(), 100, {}, {}, 5e-4));
    filter();
    last_global = m.Registered();
    Log("Navigation frame (" + std::string(imu_anchored ? "imu_anchored" : "similarity") +
        ") at " + std::to_string(m.Registered()) + " registered images");
    return true;
  };
  bool similarity_realigned = false;
  size_t nav_realignments = 0;
  size_t jump_bridges = 0;
  Json jump_bridge_log = Json::array();
  auto realign_to_navigation = [&]() -> bool {
    if (nav.empty() || jump_bridges > 0)
      return false;
    std::vector<uint32_t> ids;
    std::vector<Eigen::Vector3d> centers, targets;
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (uint32_t id = 0; id < m.images.size(); ++id)
      if (m.images[id].registered) {
        ids.push_back(id);
        centers.push_back(m.images[id].pose.Center());
        targets.push_back(positions[id]);
        mean += positions[id];
      }
    if (ids.size() < 8)
      return false;
    mean /= double(ids.size());
    Eigen::Matrix3d spread = Eigen::Matrix3d::Zero();
    for (const auto& p : targets)
      spread += (p - mean) * (p - mean).transpose();
    if (Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(spread / double(ids.size()))
            .eigenvalues()[1] < .3 * .3)
      return false;

    std::vector<double> before_err(ids.size());
    for (size_t k = 0; k < ids.size(); ++k)
      before_err[k] = (centers[k] - targets[k]).norm();
    std::sort(before_err.begin(), before_err.end());
    const double before_med = before_err[ids.size() / 2];
    const double before_p90 = before_err[std::min(ids.size() - 1, size_t(ids.size() * 0.9))];

    Similarity fit;
    try {
      fit = RobustSimilarity(centers, targets, 1.0);
    } catch (const std::runtime_error&) {
      return false;
    }
    std::vector<Eigen::Vector3d> inlier_c, inlier_t;
    for (size_t k = 0; k < ids.size(); ++k)
      if ((fit.Apply(centers[k]) - targets[k]).norm() <= 0.5) {
        inlier_c.push_back(centers[k]);
        inlier_t.push_back(targets[k]);
      }
    if (inlier_c.size() >= 8 && inlier_c.size() * 10 >= ids.size() * 8) {
      try {
        fit = FitSimilarity(inlier_c, inlier_t);
      } catch (const std::runtime_error&) {
        return false;
      }
    }
    const double rot_deg = RotationAngleDeg(fit.rotation.toRotationMatrix());
    if (fit.scale < 0.90 || fit.scale > 1.10 || rot_deg > 5.0)
      return false;

    std::vector<double> after_err(ids.size());
    size_t after_inliers = 0;
    for (size_t k = 0; k < ids.size(); ++k) {
      after_err[k] = (fit.Apply(centers[k]) - targets[k]).norm();
      if (after_err[k] <= 1.0)
        ++after_inliers;
    }
    if (after_inliers < 8 || after_inliers * 10 < ids.size() * 8)
      return false;
    std::sort(after_err.begin(), after_err.end());
    const double after_med = after_err[ids.size() / 2];
    const double after_p90 = after_err[std::min(ids.size() - 1, size_t(ids.size() * 0.9))];
    if (!(after_p90 < before_p90 - 0.005 || after_med < before_med - 0.002) ||
        after_p90 > before_p90 + 1e-4)
      return false;

    m.Apply(fit);
    imu.RefreshFromNavigationModel(m);
    rel_rot_priors = imu.BuildRelativeRotationPriors(scene);
    similarity_realigned = true;
    ++nav_realignments;
    navigation_frame["realignments"] = nav_realignments;
    Log("Navigation realign: p90 " + std::to_string(before_p90) + " -> " +
        std::to_string(after_p90) + " m (med " + std::to_string(before_med) + " -> " +
        std::to_string(after_med) + " m, scale " + std::to_string(fit.scale) + ", rot " +
        std::to_string(rot_deg) + " deg)");
    return true;
  };
  to_navigation();
  if (navigation_frame.value("method", "") == "similarity")
    similarity_realigned = true;
  rebuild_reg_neighbors();
  Json stall_diagnostics;
  bool stalled_at_growth = false;
  for (;;) {
    bool stalled = false;
    while (m.Registered() < m.images.size()) {
    const auto selection_started = Clock::now();
    std::vector<std::pair<size_t, uint32_t>> options;
    for (uint32_t id = 0; id < m.images.size(); ++id)
      if (!m.images[id].registered && reg_neighbors[id] > 0)
        options.emplace_back(Correspondences(m, pairs, adjacency[id], id), id);
    std::sort(options.rbegin(), options.rend());
    selection_seconds += Seconds(selection_started);
    bool added = false;
    for (const auto& [count, id] : options) {
      if (count < 24)
        break;
      const auto registration_started = Clock::now();
      Eigen::Vector3d local_nav;
      const Eigen::Vector3d* nav_ptr = nullptr;
      if (!nav.empty()) {
        local_nav = LocalNavigationTarget(scene, m, pairs, adjacency[id], positions, id);
        nav_ptr = &local_nav;
      }
      const bool success = Register(scene, m, pairs, adjacency[id], id, nav_ptr, imu, !nav.empty());
      registration_seconds += Seconds(registration_started);
      if (!success)
        continue;
      added = true;
      mark_registered(id);
      recent.insert(id);
      const auto triangulation_started = Clock::now();
      std::set<uint32_t> touched;
      for (uint32_t track : graph.lookup[id])
        if (track != UINT32_MAX)
          touched.insert(track);
      for (uint32_t track : touched)
        AddPoint(m, graph.tracks[track], points[track], false, active_min_range());
      triangulation_seconds += Seconds(triangulation_started);
      if (nav.empty())
        to_navigation(m.Registered() >= 24);
      const auto registered = m.Registered();
      if (registered % 8 == 0) {
        std::set<uint32_t> local = recent;
        std::map<uint32_t, size_t> connections;
        for (uint32_t image : recent)
          for (uint64_t point : m.images[image].points)
            if (point != NoPoint)
              for (const auto& o : m.points[point].track)
                if (!recent.count(o.image))
                  ++connections[o.image];
        std::vector<std::pair<size_t, uint32_t>> neighbors;
        for (const auto& [image, shared_points] : connections)
          neighbors.emplace_back(shared_points, image);
        std::sort(neighbors.rbegin(), neighbors.rend());
        for (size_t k = 0; k < std::min<size_t>(8, neighbors.size()); ++k)
          local.insert(neighbors[k].second);
        optimization.push_back(ba("fixed", 30, local, {}, 1e-3));
        filter_subset(local);
        recent.clear();
        if (!nav.empty() && !similarity_realigned &&
            navigation_frame.value("method", "") == "imu_anchored")
          realign_to_navigation();
        if (!nav.empty() && imu.available &&
            (imu.source[0] != "navigation" || imu.source[1] != "navigation")) {
          const auto prev_source = imu.source;
          imu.RefreshFromNavigationModel(m);
          if (imu.source != prev_source)
            rel_rot_priors = imu.BuildRelativeRotationPriors(scene);
        }
      }
      const auto counts = lens_counts();
      const size_t next_global =
          std::max(last_global + 40, std::min(size_t(last_global * 1.35), last_global + 600));
      if (registered >= 32 && !calibrated && counts[0] >= 8 && counts[1] >= 8) {
        realign_to_navigation();
        optimization.push_back(ba("focal", 100, {}, {}, 5e-4));
        filter();
        completion.push_back(CompleteTracks(m, graph, points, active_min_range()));
        optimization.push_back(ba("radial", 100, {}, {}, 5e-4));
        filter();
        completion.push_back(CompleteTracks(m, graph, points, active_min_range()));
        calibrated = true;
        last_global = registered;
      } else if (registered >= next_global) {
        if (!nav.empty() && calibrated && !principal_calibrated && counts[0] >= 32 &&
            counts[1] >= 32)
          principal_calibrated = true;
        realign_to_navigation();
        optimization.push_back(ba(growth_stage(), 100, {}, {}, 5e-4));
        filter();
        completion.push_back(CompleteTracks(m, graph, points, active_min_range()));
        last_global = registered;
      }
      if (registered % 16 == 0)
        Log("Registered " + std::to_string(registered) + "/" + std::to_string(m.images.size()));
      if (registered % 8 == 0 && Seconds(last_checkpoint) >= 20.0)
        save_checkpoint();
      break;
    }
    if (!added) {
      if (m.Registered() > last_global) {
        const auto counts = lens_counts();
        if (!nav.empty() && calibrated && !principal_calibrated && counts[0] >= 32 &&
            counts[1] >= 32)
          principal_calibrated = true;
        realign_to_navigation();
        optimization.push_back(ba(growth_stage(), 150, {}, {}, 5e-4));
        filter();
        completion.push_back(CompleteTracks(m, graph, points, active_min_range()));
        last_global = m.Registered();
        continue;
      }
      if (nav.empty() && to_navigation(true))
        continue;
      const auto counts = lens_counts();
      if (!nav.empty() && calibrated && !principal_calibrated && counts[0] >= 16 &&
          counts[1] >= 16) {
        principal_calibrated = true;
        realign_to_navigation();
        optimization.push_back(ba("principal", 150, {}, {}, 1e-4));
        filter();
        completion.push_back(CompleteTracks(m, graph, points, active_min_range()));
        realign_to_navigation();
        continue;
      }
      if (!nav.empty() && guided_rounds < 3) {
        realign_to_navigation();
        const auto gr_started = Clock::now();
        ++guided_rounds;
        const size_t n_rescued = GuidedRegisterStalled(
            work, scene, m, pairs, adjacency, positions, imu, compaction, colors, graph, points,
            recent, guided_attempted);
        guided_rescue_seconds += Seconds(gr_started);
        if (n_rescued > 0) {
          guided_registered += n_rescued;
          rebuild_reg_neighbors();
          continue;
        }
      }
      // High-confidence visual + IMU bridge across isolated upstream SLAM/POS jumps (>0.25 m)
      // after normal growth and guided rescue have exhausted all local-gate candidates.
      const size_t max_jump_bridges = std::max<size_t>(16, m.images.size() / 20);
      if (!nav.empty() && jump_bridges < max_jump_bridges) {
        struct BridgeCandidate {
          uint32_t id = UINT32_MAX;
          Pose pose;
          size_t inliers = 0;
          size_t cells = 0;
          double med_err = INFINITY;
          double jump_m = 0.0;
          std::vector<Eigen::Vector3d> xyz;
          std::vector<uint32_t> features;
          std::vector<uint64_t> identities;
        } best_bridge;
        for (const auto& [count, id] : options) {
          if (count < 64)
            break;
          std::vector<Eigen::Vector3d> xyz;
          std::vector<uint32_t> features;
          std::vector<uint64_t> identities;
          if (Correspondences(m, pairs, adjacency[id], id, &xyz, &features, &identities) < 64)
            continue;
          const PoseEstimate est = EstimateImagePose(scene, m, pairs, adjacency[id], id, xyz,
                                                     features, nullptr, imu, true);
          if (!est.ok || est.inliers < 64 || est.occupied_cells < 12)
            continue;
          Eigen::Matrix3d R_pred;
          if (PredictImageRotation(scene, m, pairs, adjacency[id], id, imu, true, R_pred) &&
              RotationAngleDeg(est.pose.Rotation().toRotationMatrix() * R_pred.transpose()) > 3.0)
            continue;
          const Eigen::Vector3d local_nav =
              LocalNavigationTarget(scene, m, pairs, adjacency[id], positions, id);
          const double jump_m = (est.pose.Center() - local_nav).norm();
          if (!std::isfinite(jump_m) || jump_m <= NavigationGate || jump_m > 5.0)
            continue;
          const auto& cam = m.cameras[m.images[id].camera];
          std::vector<double> errs;
          errs.reserve(xyz.size());
          for (size_t k = 0; k < xyz.size(); ++k) {
            const Eigen::Vector3d v = est.pose.Apply(xyz[k]);
            if (v.z() <= 1e-4)
              continue;
            const double e = (cam.Project(v) - m.images[id].pixels[features[k]]).norm();
            if (e <= 6.0)
              errs.push_back(e);
          }
          if (errs.size() < 64)
            continue;
          const double med_err = Quantile(errs, 0.5);
          if (med_err > 2.0)
            continue;
          if (best_bridge.id == UINT32_MAX || est.inliers > best_bridge.inliers ||
              (est.inliers == best_bridge.inliers && med_err < best_bridge.med_err) ||
              (est.inliers == best_bridge.inliers && med_err == best_bridge.med_err &&
               id < best_bridge.id)) {
            best_bridge = {id,     est.pose, est.inliers, est.occupied_cells, med_err,
                           jump_m, std::move(xyz), std::move(features), std::move(identities)};
          }
        }
        if (best_bridge.id != UINT32_MAX) {
          const uint32_t id = best_bridge.id;
          auto& image = m.images[id];
          const auto& cam = m.cameras[image.camera];
          image.pose = best_bridge.pose;
          image.registered = true;
          std::vector<std::pair<uint64_t, uint32_t>> attached;
          std::set<uint64_t> attached_pids;
          for (size_t i = 0; i < best_bridge.xyz.size(); ++i) {
            const uint64_t pid = best_bridge.identities[i];
            const uint32_t feat = best_bridge.features[i];
            const auto v = best_bridge.pose.Apply(m.points[pid].xyz);
            if (v.z() > 1e-4 && (cam.Project(v) - image.pixels[feat]).norm() <= 6.0) {
              m.points[pid].track.push_back({id, feat});
              image.points[feat] = pid;
              attached.emplace_back(pid, feat);
              attached_pids.insert(pid);
            }
          }
          // Verify single-frame pose self-consistency against fixed map points before mutating any
          // neighbor pose or committing the bridge.
          OptimizationOptions bridge_opt;
          bridge_opt.workers = ba_workers;
          bridge_opt.iterations = 30;
          bridge_opt.function_tolerance = 1e-3;
          bridge_opt.variable_images = {id};
          bridge_opt.navigation = nav;
          bridge_opt.selected_points = attached_pids;
          bridge_opt.fixed_points = attached_pids;
          bridge_opt.relative_rotations = rel_rot_priors;
          bridge_opt.relative_positions = BuildRelativePositionPriors(scene, m, nav);
          Optimize(m, scene.cameras, "fixed", bridge_opt);
          std::vector<double> verify_errs;
          std::set<int> verify_cells;
          for (const auto& [pid, feat] : attached) {
            const auto v = image.pose.Apply(m.points[pid].xyz);
            if (v.z() <= 1e-4)
              continue;
            const double e = (cam.Project(v) - image.pixels[feat]).norm();
            if (e <= 4.0) {
              verify_errs.push_back(e);
              verify_cells.insert(cam.CoverageCell(image.pixels[feat]));
            }
          }
          const bool bridge_consistent = verify_errs.size() >= MinimumImageObservations &&
                                         verify_cells.size() >= MinimumImageCells &&
                                         Quantile(verify_errs, 0.5) <= 2.0;
          if (!bridge_consistent) {
            for (const auto& [pid, feat] : attached) {
              auto& tr = m.points[pid].track;
              if (!tr.empty() && tr.back().image == id && tr.back().feature == feat)
                tr.pop_back();
              else
                tr.erase(std::remove_if(tr.begin(), tr.end(),
                                        [&](const auto& o) {
                                          return o.image == id && o.feature == feat;
                                        }),
                         tr.end());
              image.points[feat] = NoPoint;
            }
            image.registered = false;
          } else {
            mark_registered(id);
            recent.insert(id);
            std::set<uint32_t> touched;
            for (uint32_t track : graph.lookup[id])
              if (track != UINT32_MAX)
                touched.insert(track);
            for (uint32_t track : touched)
              AddPoint(m, graph.tracks[track], points[track], false, active_min_range());
            std::set<uint32_t> local = recent;
            for (const size_t pidx : adjacency[id]) {
              const uint32_t nb = pairs[pidx].a == id ? pairs[pidx].b : pairs[pidx].a;
              if (m.images[nb].registered)
                local.insert(nb);
            }
            optimization.push_back(ba("fixed", 30, local, {}, 1e-3));
            filter_subset(local);
            recent.clear();
            ++jump_bridges;
            guided_rounds = 0;
            jump_bridge_log.push_back({{"image_index", id},
                                       {"name", scene.images[id].name},
                                       {"inliers", best_bridge.inliers},
                                       {"occupied_cells", best_bridge.cells},
                                       {"median_err_px", best_bridge.med_err},
                                       {"jump_m", best_bridge.jump_m}});
            navigation_frame["jump_bridges"] = jump_bridge_log;
            Log("Navigation jump bridge registered " + scene.images[id].name + " (" +
                std::to_string(best_bridge.inliers) + " inliers, " +
                std::to_string(best_bridge.cells) + " cells, jump " +
                std::to_string(best_bridge.jump_m) + " m)");
            continue;
          }
        }
      }
      std::vector<uint32_t> missing_ids;
      for (uint32_t id = 0; id < m.images.size(); ++id)
        if (!m.images[id].registered)
          missing_ids.push_back(id);
      Json missing(missing_ids);
      WriteJson(work / "cache/unregistered.json", missing);
      save_checkpoint();
#ifndef GEOSUN_DELIVERY_MODE
      stall_diagnostics = DiagnoseStallNavigationGate(
          scene, m, pairs, adjacency, positions, imu, !nav.empty(), missing_ids);
      for (uint32_t id : missing_ids)
        Log("Unregistered " + scene.images[id].name + ": " +
            std::to_string(Correspondences(m, pairs, adjacency[id], id)) +
            " candidate observations");
      Log("SfM stalled at " + std::to_string(m.Registered()) + "/" +
          std::to_string(m.images.size()));
      const size_t nav_rejected =
          stall_diagnostics.value("navigation_gate_rejected_images", size_t(0));
      if (nav_rejected > 0) {
        const auto& err = stall_diagnostics.at("navigation_gate_error_m");
        Log("SfM stall diagnostics: " + std::to_string(nav_rejected) + "/" +
            std::to_string(stall_diagnostics.value("frontier_candidates", size_t(0))) +
            " frontier unregistered images (" + std::to_string(missing_ids.size()) +
            " total unregistered) had valid visual poses rejected by NavigationGate (" +
            std::to_string(NavigationGate) + " m); nav_err min=" +
            std::to_string(err.at("min").get<double>()) + " m, med=" +
            std::to_string(err.at("median").get<double>()) + " m, max=" +
            std::to_string(err.at("max").get<double>()) +
            " m (check upstream POS/SLAM drift)");
      }
#endif
      if (!allow_partial)
        throw RegistrationIncomplete(missing_ids);
      Log("Finalize registered subset");
      stalled = true;
      stalled_at_growth = true;
      break;
    }
    }
    if (!stalled && nav.empty() && to_navigation(true))
      continue;
    break;
  }
  if (resumed && m.Registered() == m.images.size()) {
    filter();
    completion.push_back(CompleteTracks(m, graph, points, active_min_range()));
  }
  if (m.Registered() >= 1500) {
    // Settle poses and points with fixed intrinsics before unlocking global intrinsics under
    // ITERATIVE_SCHUR (avoids SCHUR_JACOBI ill-conditioning from unconverged poses + shared cams).
    optimization.push_back(ba("fixed", 80, {}, {}, 1e-5));
    filter();
    completion.push_back(CompleteTracks(m, graph, points, active_min_range()));
  }
  const Json guided_densify_report = GuidedDensifyTracks(work, m, pairs, adjacency, compaction,
                                                         colors, graph, active_min_range());
  // Growth has already refined focal length and distortion. Calibrate the
  // registered image set once, hold intrinsics while incorporating new tracks,
  // then check the calibration support again and refine cameras and points with
  // intrinsics held. A second full calibration there lowered the cost by under
  // 0.1% on 生产车间; the rolling-shutter stage refines the intrinsics again.
  Json calibration_completion = Json::array();
  auto calibrate = [&](const char* stage, int iterations, bool skip_redundant_fixed = false) {
    bool dropped_any = false;
    for (;;) {
      filter();
      const size_t obs_before = m.Observations();
      auto unassigned = CompleteUnassignedTracks(m, graph, active_min_range());
      const size_t added_obs = unassigned.at("added_observations").get<size_t>();
      calibration_completion.push_back(std::move(unassigned));
      Json support;
      std::set<uint64_t> selected;
      try {
        selected = CalibrationTracks(scene, m, support);
      } catch (const CalibrationCoverageIncomplete& missing) {
        support["used"] = false;
        calibration_selection.push_back(std::move(support));
        if (!allow_partial) {
          save_checkpoint();
          throw RegistrationIncomplete(missing.images);
        }
        // The usable subset must meet the same calibration limits. Remove
        // unsupported exposures and all their observations, then check again.
        for (uint32_t id : missing.images) {
          if (id == m.gauge_image || id == m.scale_image)
            throw std::runtime_error("Calibration cannot retain its reference images: " +
                                     scene.images[id].name);
          Log("Omit from final calibration: " + scene.images[id].name +
              " (insufficient reliable track coverage)");
        }
        dropped_any = true;
        unregister(missing.images);
        save_checkpoint();
        continue;
      }
      support["optimization_tracks"] = stable_calibration ? "stable" : "all";
      support["used"] = true;
      calibration_selection.push_back(std::move(support));
      if (skip_redundant_fixed && !stable_calibration && !dropped_any &&
          added_obs <= std::max<size_t>(1, size_t(obs_before * 0.0005)) &&
          !optimization.empty() && optimization.back().at("converged").get<bool>())
        break;
      if (!stable_calibration)
        selected.clear();
      optimization.push_back(ba(stage, iterations, {}, selected));
      break;
    }
  };
  calibrate("principal", 150);
  for (int round = 0; round < 3; ++round) {
    const size_t before = m.Observations();
    filter();
    const size_t removed = before - m.Observations();
    auto completed = CompleteTracks(m, graph, points, active_min_range());
    const size_t total_removed = removed + completed.at("removed_observations").get<size_t>();
    const size_t changed = total_removed + completed.at("added_observations").get<size_t>();
    completed["removed_observations"] = total_removed;
    completion.push_back(std::move(completed));
    if (round == 2 || (changed <= std::max<size_t>(1, size_t(before * .0005)) &&
                       optimization.back().at("converged").get<bool>()))
      break;
    optimization.push_back(ba("fixed", 100));
  }
  calibrate("fixed", 100, true);
  if (stable_calibration)
    optimization.push_back(ba("fixed", 200));
  filter();
  const auto unassigned_completion = CompleteUnassignedTracks(m, graph, active_min_range());
  const Json visual_seams_audit = AuditVerifiedPairSeams(scene, m, pairs, workers);
  if (!visual_seams_audit.at("passed").get<bool>()) {
    Log("WARNING: SfM finished with " +
        std::to_string(visual_seams_audit.at("severe_seams").get<size_t>()) +
        " unresolved visual seam(s), max gap " +
        std::to_string(visual_seams_audit.at("max_gap_m").get<double>()) + " m");
  }
  const auto color_started = Clock::now();
  ColorPoints(m, colors);
  const double color_seconds = Seconds(color_started);
  compaction.ExpandInPlace(m);
  if (stall_diagnostics.is_null()) {
    stall_diagnostics = {{"stalled", stalled_at_growth},
                         {"unregistered_images", m.images.size() - m.Registered()},
                         {"frontier_candidates", 0},
                         {"navigation_gate_active", !nav.empty()},
                         {"navigation_gate_m", NavigationGate},
                         {"navigation_gate_rejected_images", 0},
                         {"navigation_gate_error_m", nullptr},
                         {"rejected_samples", Json::array()}};
  }
  report = {{"verified_pairs", std::count_if(pairs.begin(), pairs.end(),
                                             [](const auto& p) { return !p.inliers.empty(); })},
            {"tracks", graph.tracks.size()},
            {"compact_features",
             {{"features_before", compaction.features_before},
              {"features_after", compaction.features_after},
              {"kept_fraction",
               compaction.features_before
                   ? double(compaction.features_after) / double(compaction.features_before)
                   : 1.0}}},
            {"seconds", Seconds(started)},
            {"geometry_seconds", geometry_seconds},
            {"geometry_threads", geometry_workers},
            {"timing",
             {{"cache_read_seconds", cache_read_seconds},
              {"track_build_seconds", graph_seconds},
              {"candidate_selection_seconds", selection_seconds},
              {"pose_registration_seconds", registration_seconds},
              {"triangulation_seconds", triangulation_seconds},
              {"filter_seconds", filter_seconds},
              {"checkpoint_seconds", checkpoint_seconds},
              {"color_seconds", color_seconds}}},
            {"completion", completion},
            {"guided_rescue",
             {{"rounds", guided_rounds},
              {"attempted_images", guided_attempted},
              {"registered_images", guided_registered},
              {"seconds", guided_rescue_seconds}}},
            {"stall_diagnostics", stall_diagnostics},
            {"guided_densify", guided_densify_report},
            {"unassigned_completion", unassigned_completion},
            {"pre_calibration_completion", calibration_completion},
            {"seed", seed_report},
            {"navigation_frame", navigation_frame},
            {"imu_prior",
             {{"available", imu.available},
              {"used", imu.verified[0] || imu.verified[1]},
              {"verified", imu.verified},
              {"source", imu.source},
              {"boresight_median_deg", imu.boresight_median_deg},
              {"relative_rotation_priors", rel_rot_priors.size()},
              {"pairs_checked", imu.pairs_checked},
              {"pairs_rescued", imu.pairs_rescued},
              {"pairs_overruled", imu.pairs_overruled},
              {"pairs_rejected", imu.pairs_rejected},
              {"pnp_rescued", imu.pnp_rescued},
              {"pnp_overruled", imu.pnp_overruled},
              {"pnp_rejected", imu.pnp_rejected}}},
            {"calibration_tracks", stable_calibration ? "stable" : "all"},
            {"calibration_selection", calibration_selection},
            {"visual_seams", visual_seams_audit},
            {"optimization", optimization}};
  if (m.Registered() == m.images.size())
    fs::remove(work / "cache/unregistered.json");
  else {
    Json missing = Json::array();
    for (uint32_t id = 0; id < m.images.size(); ++id)
      if (!m.images[id].registered)
        missing.push_back(id);
    WriteJson(work / "cache/unregistered.json", missing);
  }
  return m;
}
}  // namespace geosun
