#include "geometry/static_masks_internal.h"
#include "core/hardware_profile.h"
#include "geometry/supervision.h"
#include "gpu/device.h"
#include "gpu/nvjpeg_codec.h"
#include "gpu/sky_refine_cuda.h"
#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <map>
#include <mutex>
#include <thread>
#include <tuple>
#include <unordered_map>

namespace geosun {
namespace static_masks_internal {
namespace {
struct AxisSpan {
  int start = 0;
  int count = 0;
  int offset = 0;
};
struct AxisWeightTable {
  std::vector<AxisSpan> spans;
  std::vector<float> weights;
};
AxisWeightTable BuildAreaWeights(int src_n, int dst_n) {
  AxisWeightTable out;
  out.spans.resize(static_cast<size_t>(dst_n));
  out.weights.reserve(size_t(dst_n) * size_t((src_n + dst_n - 1) / dst_n + 2));
  const double scale = double(src_n) / double(dst_n);
  std::vector<double> tmp;
  for (int i = 0; i < dst_n; ++i) {
    const double lo = i * scale;
    const double hi = (i + 1) * scale;
    const int s0 = std::max(0, int(std::floor(lo)));
    const int s1 = std::min(src_n - 1, int(std::ceil(hi)) - 1);
    const int off = int(out.weights.size());
    tmp.clear();
    double sum = 0.0;
    for (int s = s0; s <= s1; ++s) {
      const double overlap =
          std::max(0.0, std::min(hi, double(s + 1)) - std::max(lo, double(s)));
      tmp.push_back(overlap);
      sum += overlap;
    }
    if (sum > 0.0) {
      for (double v : tmp)
        out.weights.push_back(float(v / sum));
      out.spans[size_t(i)] = {s0, int(tmp.size()), off};
    } else {
      out.weights.push_back(1.0f);
      out.spans[size_t(i)] = {s0, 1, off};
    }
  }
  return out;
}
AxisWeightTable BuildLinearWeights(int src_n, int dst_n) {
  AxisWeightTable out;
  out.spans.resize(static_cast<size_t>(dst_n));
  out.weights.reserve(size_t(dst_n) * 2);
  const double scale = double(src_n) / double(dst_n);
  for (int i = 0; i < dst_n; ++i) {
    const double fx = (i + 0.5) * scale - 0.5;
    const int s0 = int(std::floor(fx));
    const double a = fx - s0;
    const int i0 = std::clamp(s0, 0, src_n - 1);
    const int i1 = std::clamp(s0 + 1, 0, src_n - 1);
    const int off = int(out.weights.size());
    if (i1 == i0 + 1) {
      out.weights.push_back(float(1.0 - a));
      out.weights.push_back(float(a));
      out.spans[size_t(i)] = {i0, 2, off};
    } else {
      out.weights.push_back(1.0f);
      out.spans[size_t(i)] = {i0, 1, off};
    }
  }
  return out;
}
}  // namespace

Image SampleMaskPredicateNearest(ImageView mask, const Image* optional_domain, uint8_t target_val,
                                 bool match_equal, int dst_w, int dst_h) {
  if (mask.Empty() || mask.channels != 1 || mask.type != PixelType::U8 || dst_w <= 0 || dst_h <= 0)
    throw std::runtime_error("Invalid SampleMaskPredicateNearest arguments");
  if (optional_domain &&
      (optional_domain->Empty() || optional_domain->channels != 1 ||
       optional_domain->type != PixelType::U8 || optional_domain->width != mask.width ||
       optional_domain->height != mask.height))
    throw std::runtime_error("Invalid domain mask in SampleMaskPredicateNearest");
  Image out = Image::Create(dst_w, dst_h, 1, PixelType::U8, false);
  const double sx_scale = double(mask.width) / double(dst_w);
  const double sy_scale = double(mask.height) / double(dst_h);
  std::vector<int> sx_map(static_cast<size_t>(dst_w));
  for (int x = 0; x < dst_w; ++x)
    sx_map[size_t(x)] = std::min(int(std::floor(x * sx_scale)), mask.width - 1);
  for (int y = 0; y < dst_h; ++y) {
    const int sy = std::min(int(std::floor(y * sy_scale)), mask.height - 1);
    const uint8_t* mrow = mask.Row<uint8_t>(sy);
    const uint8_t* drow = optional_domain ? optional_domain->Row<uint8_t>(sy) : nullptr;
    uint8_t* dst = out.Row<uint8_t>(y);
    for (int x = 0; x < dst_w; ++x) {
      const int sx = sx_map[size_t(x)];
      const bool hit = (match_equal ? (mrow[sx] == target_val) : (mrow[sx] != target_val)) &&
                       (!drow || drow[sx] != 0);
      dst[x] = hit ? 255 : 0;
    }
  }
  return out;
}

std::string ClassifyStaticCandidate(size_t seen, size_t flagged, double flagged_span,
                                    double total_seen_span, double flagged_spread_m) {
  if (seen < size_t(MinSeen))
    return "few_views";
  const double ratio = double(flagged) / double(seen);
  const bool span_share_ok =
      !(total_seen_span > 0.0) || (flagged_span / total_seen_span >= MinSpanShare);
  if (ratio >= MinRatio && flagged_span >= MinSpan && span_share_ok &&
      flagged_spread_m >= JudgeMinFlaggedSpreadM)
    return "static";
  return "dynamic";
}

// Positive-evidence motion test for vehicle/animal candidates (default static so parked cars,
// scooters, display exhibits, buildings, and vehicle posters are never stripped). Requires strong
// temporal absence (< 20% flagged across >= 5 time-separated views) AND consistent multi-point
// calibrated RGB disappearance across >= 75% of unflagged unoccluded views.
std::string ClassifyMovableCandidate(size_t seen_time_sep, size_t flagged_time_sep,
                                     size_t unflagged_unoccluded, size_t photo_diff_cells) {
  if (seen_time_sep < MovableMinSeenTimeSep)
    return "few_views";
  if (double(flagged_time_sep) / double(seen_time_sep) >= MovableMaxFlaggedRatio)
    return "static_movable";
  if (unflagged_unoccluded < MovableMinUnflagged)
    return "static_movable";
  if (photo_diff_cells >= MovableMinPhotoDiffCells &&
      double(photo_diff_cells) >= MovableMinPhotoDiffShare * double(unflagged_unoccluded))
    return "moving";
  return "static_movable";
}

std::vector<MovableSurfaceSample> SelectMovableSurfacePixels(const Image& comp_patch,
                                                             const Image& depth_grid,
                                                             const Rect& box) {
  std::vector<MovableSurfaceSample> out;
  if (comp_patch.Empty() || comp_patch.type != PixelType::U8 || comp_patch.channels != 1 ||
      depth_grid.Empty() || depth_grid.type != PixelType::F32 || depth_grid.channels != 1)
    return out;
  const int bw = comp_patch.width;
  const int bh = comp_patch.height;
  if (bw <= 0 || bh <= 0 || box.x < 0 || box.y < 0 || box.x + bw > depth_grid.width ||
      box.y + bh > depth_grid.height)
    return out;

  // 2-pass L1 Manhattan distance transform inside the component silhouette so surface samples stay
  // inside the object interior and avoid mask-boundary leakage onto adjacent guardrail/road shadow.
  const int kInf = bw + bh + 1;
  std::vector<int> dist(size_t(bw) * size_t(bh), 0);
  for (int y = 0; y < bh; ++y) {
    const uint8_t* row = comp_patch.Row<uint8_t>(y);
    int* drow = dist.data() + size_t(y) * size_t(bw);
    for (int x = 0; x < bw; ++x) {
      if (!row[x])
        continue;
      int d = kInf;
      if (y == 0 || x == 0 || y == bh - 1 || x == bw - 1)
        d = 1;
      if (y > 0)
        d = std::min(d, dist[size_t(y - 1) * size_t(bw) + size_t(x)] + 1);
      if (x > 0)
        d = std::min(d, drow[x - 1] + 1);
      drow[x] = d;
    }
  }
  int max_dist = 0;
  for (int y = bh - 1; y >= 0; --y) {
    int* drow = dist.data() + size_t(y) * size_t(bw);
    for (int x = bw - 1; x >= 0; --x) {
      int d = drow[x];
      if (d == 0)
        continue;
      if (y + 1 < bh)
        d = std::min(d, dist[size_t(y + 1) * size_t(bw) + size_t(x)] + 1);
      if (x + 1 < bw)
        d = std::min(d, drow[x + 1] + 1);
      drow[x] = d;
      if (d > max_dist)
        max_dist = d;
    }
  }

  const int core_min_dist = std::max(1, max_dist / 4);
  std::vector<MovableSurfaceSample> core_hits;
  std::vector<MovableSurfaceSample> all_hits;
  size_t total_pixels = 0;
  for (int y = 0; y < bh; ++y) {
    const uint8_t* mrow = comp_patch.Row<uint8_t>(y);
    const float* drow = depth_grid.Row<float>(y + box.y) + box.x;
    const int* dtrow = dist.data() + size_t(y) * size_t(bw);
    for (int x = 0; x < bw; ++x) {
      if (!mrow[x])
        continue;
      ++total_pixels;
      const double d = double(drow[x]);
      if (d <= 0.3 || d > MovableMaxRangeM)
        continue;
      const MovableSurfaceSample sample{x, y, d};
      all_hits.push_back(sample);
      if (dtrow[x] >= core_min_dist)
        core_hits.push_back(sample);
    }
  }
  if (all_hits.size() < size_t(MinSamples) || all_hits.size() * 10 < total_pixels * 3)
    return out;

  const auto& pool = core_hits.size() >= size_t(MinSamples) ? core_hits : all_hits;
  std::vector<double> ds;
  ds.reserve(pool.size());
  for (const auto& s : pool)
    ds.push_back(s.depth_m);
  const size_t q25_idx = ds.size() / 4;
  std::nth_element(ds.begin(), ds.begin() + std::ptrdiff_t(q25_idx), ds.end());
  const double d_fg = ds[q25_idx];
  const double band_tol = std::max(0.35, 0.25 * d_fg);

  std::vector<MovableSurfaceSample> band;
  band.reserve(pool.size());
  for (const auto& s : pool) {
    if (std::abs(s.depth_m - d_fg) <= band_tol)
      band.push_back(s);
  }
  const auto& chosen = band.size() >= MovableMinSurfaceSamples ? band : pool;
  if (chosen.size() < MovableMinSurfaceSamples)
    return out;

  int min_x = INT_MAX, max_x = INT_MIN, min_y = INT_MAX, max_y = INT_MIN;
  for (const auto& s : chosen) {
    min_x = std::min(min_x, s.x);
    max_x = std::max(max_x, s.x);
    min_y = std::min(min_y, s.y);
    max_y = std::max(max_y, s.y);
  }
  const double span_x = double(max_x - min_x + 1);
  const double span_y = double(max_y - min_y + 1);
  std::array<std::vector<MovableSurfaceSample>, MovableSampleGrid * MovableSampleGrid> cells;
  for (const auto& s : chosen) {
    const int gx = std::clamp(int(double(s.x - min_x) * MovableSampleGrid / span_x), 0,
                              MovableSampleGrid - 1);
    const int gy = std::clamp(int(double(s.y - min_y) * MovableSampleGrid / span_y), 0,
                              MovableSampleGrid - 1);
    cells[size_t(gy * MovableSampleGrid + gx)].push_back(s);
  }
  out.reserve(MovableMaxSurfaceSamples);
  for (auto& cell : cells) {
    if (cell.empty())
      continue;
    const size_t mid = cell.size() / 2;
    std::nth_element(cell.begin(), cell.begin() + std::ptrdiff_t(mid), cell.end(),
                     [](const MovableSurfaceSample& a, const MovableSurfaceSample& b) {
                       return a.depth_m < b.depth_m;
                     });
    out.push_back(cell[mid]);
  }
  if (out.size() < MovableMinSurfaceSamples) {
    out.clear();
    const size_t n_pick = std::min(MovableMaxSurfaceSamples, chosen.size());
    for (size_t i = 0; i < n_pick; ++i) {
      const size_t idx = (i * chosen.size() + chosen.size() / (2 * n_pick)) / n_pick;
      out.push_back(chosen[std::min(idx, chosen.size() - 1)]);
    }
  }
  return out;
}

bool IsMovableViewFlagged(size_t flagged_pts, size_t visible_pts) {
  return visible_pts > 0 && flagged_pts * 3 >= visible_pts;
}

bool IsMovableDepthFreeSpace(const Image& depth_mm, int gx, int gy, double d_proj) {
  if (depth_mm.Empty() || depth_mm.type != PixelType::U16 || depth_mm.channels != 1 ||
      gx < 0 || gy < 0 || gx >= depth_mm.width || gy >= depth_mm.height)
    return false;
  const double behind_margin = std::max(0.50, 0.20 * d_proj);
  const double min_behind = d_proj + behind_margin;
  int valid_count = 0;
  for (int y = std::max(0, gy - 1); y <= std::min(depth_mm.height - 1, gy + 1); ++y) {
    const uint16_t* dp = depth_mm.Row<uint16_t>(y);
    for (int x = std::max(0, gx - 1); x <= std::min(depth_mm.width - 1, gx + 1); ++x) {
      const float d = PhotoDepthMeters(dp[x]);
      if (d > 0.20f) {
        if (double(d) <= min_behind)
          return false;
        ++valid_count;
      }
    }
  }
  return valid_count >= 5;
}

int AdaptiveRestoreDilateRadius(int full_w, int full_h, int grid_w, int grid_h) {
  const double sx = grid_w > 0 ? double(full_w) / double(grid_w) : 1.0;
  const double sy = grid_h > 0 ? double(full_h) / double(grid_h) : 1.0;
  return std::max(2, int(std::ceil(std::max(sx, sy))));
}

Image DownsampleMaskPredicateArea(ImageView mask, const Image* optional_domain, uint8_t target_val,
                                  bool match_equal, int dst_w, int dst_h) {
  if (mask.Empty() || mask.channels != 1 || mask.type != PixelType::U8 || dst_w <= 0 || dst_h <= 0)
    throw std::runtime_error("Invalid DownsampleMaskPredicateArea arguments");
  if (optional_domain &&
      (optional_domain->Empty() || optional_domain->channels != 1 ||
       optional_domain->type != PixelType::U8 || optional_domain->width != mask.width ||
       optional_domain->height != mask.height))
    throw std::runtime_error("Invalid domain mask in DownsampleMaskPredicateArea");
  Image out = Image::Create(dst_w, dst_h, 1, PixelType::U8, false);
  if (dst_w == mask.width && dst_h == mask.height) {
    for (int y = 0; y < dst_h; ++y) {
      const uint8_t* mrow = mask.Row<uint8_t>(y);
      const uint8_t* drow = optional_domain ? optional_domain->Row<uint8_t>(y) : nullptr;
      uint8_t* dst = out.Row<uint8_t>(y);
      for (int x = 0; x < dst_w; ++x) {
        const bool hit = (match_equal ? (mrow[x] == target_val) : (mrow[x] != target_val)) &&
                         (!drow || drow[x] != 0);
        dst[x] = hit ? 255 : 0;
      }
    }
    return out;
  }
  const AxisWeightTable wx =
      dst_w < mask.width ? BuildAreaWeights(mask.width, dst_w)
                         : BuildLinearWeights(mask.width, dst_w);
  const AxisWeightTable wy =
      dst_h < mask.height ? BuildAreaWeights(mask.height, dst_h)
                          : BuildLinearWeights(mask.height, dst_h);
  const size_t dst_stride = size_t(dst_w);
  int max_y_count = 1;
  for (int y = 0; y < dst_h; ++y)
    max_y_count = std::max(max_y_count, wy.spans[size_t(y)].count);
  const int ring_rows = max_y_count + 1;
  std::vector<float> ring(size_t(ring_rows) * dst_stride);
  std::vector<int> ring_sy(static_cast<size_t>(ring_rows), -1);
  auto ensure_row = [&](int sy) -> const float* {
    const int slot = sy % ring_rows;
    float* hrow = ring.data() + size_t(slot) * dst_stride;
    if (ring_sy[size_t(slot)] != sy) {
      const uint8_t* mrow = mask.Row<uint8_t>(sy);
      const uint8_t* drow = optional_domain ? optional_domain->Row<uint8_t>(sy) : nullptr;
      for (int x = 0; x < dst_w; ++x) {
        const auto& ax = wx.spans[size_t(x)];
        const float* w = wx.weights.data() + ax.offset;
        float acc = 0.0f;
        if (drow) {
          if (match_equal) {
            for (int k = 0; k < ax.count; ++k) {
              const int sx = ax.start + k;
              if (mrow[sx] == target_val && drow[sx] != 0)
                acc += w[k] * 255.0f;
            }
          } else {
            for (int k = 0; k < ax.count; ++k) {
              const int sx = ax.start + k;
              if (mrow[sx] != target_val && drow[sx] != 0)
                acc += w[k] * 255.0f;
            }
          }
        } else {
          if (match_equal) {
            for (int k = 0; k < ax.count; ++k) {
              if (mrow[ax.start + k] == target_val)
                acc += w[k] * 255.0f;
            }
          } else {
            for (int k = 0; k < ax.count; ++k) {
              if (mrow[ax.start + k] != target_val)
                acc += w[k] * 255.0f;
            }
          }
        }
        hrow[x] = acc;
      }
      ring_sy[size_t(slot)] = sy;
    }
    return hrow;
  };
  std::vector<float> row_acc(dst_stride);
  for (int y = 0; y < dst_h; ++y) {
    const auto& ay = wy.spans[size_t(y)];
    const float* w = wy.weights.data() + ay.offset;
    const float w0 = w[0];
    const float* hr0 = ensure_row(ay.start);
    for (size_t i = 0; i < dst_stride; ++i)
      row_acc[i] = w0 * hr0[i];
    for (int k = 1; k < ay.count; ++k) {
      const float wk = w[k];
      const float* hr = ensure_row(ay.start + k);
      for (size_t i = 0; i < dst_stride; ++i)
        row_acc[i] += wk * hr[i];
    }
    uint8_t* drow = out.Row<uint8_t>(y);
    for (size_t i = 0; i < dst_stride; ++i)
      drow[i] = uint8_t(std::clamp(int(row_acc[i] + 0.5f), 0, 255));
  }
  return out;
}
}  // namespace static_masks_internal

using namespace static_masks_internal;

namespace {
struct Labelled {
  Image mask, transient_map;
  ConnectedComponents cc;
};

class BoundedTaskPool {
 public:
  BoundedTaskPool(int workers, size_t max_pending)
      : max_pending_(std::max<size_t>(1, max_pending)) {
    const int n = std::max(1, workers);
    threads_.reserve(size_t(n));
    for (int i = 0; i < n; ++i)
      threads_.emplace_back([this] { WorkerLoop(); });
  }
  ~BoundedTaskPool() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stopping_ = true;
    }
    cv_work_.notify_all();
    for (auto& t : threads_)
      if (t.joinable())
        t.join();
  }
  template <class Fn>
  void Enqueue(Fn&& fn) {
    std::unique_lock<std::mutex> lock(mu_);
    cv_space_.wait(lock, [&] { return pending_ < max_pending_ || err_ != nullptr; });
    if (err_)
      std::rethrow_exception(err_);
    queue_.emplace_back(std::forward<Fn>(fn));
    ++pending_;
    lock.unlock();
    cv_work_.notify_one();
  }
  void Wait() {
    std::unique_lock<std::mutex> lock(mu_);
    cv_done_.wait(lock, [&] { return pending_ == 0; });
    if (err_) {
      auto ex = err_;
      err_ = nullptr;
      std::rethrow_exception(ex);
    }
  }

 private:
  void WorkerLoop() {
    for (;;) {
      std::function<void()> task;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_work_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
        if (stopping_ && queue_.empty())
          return;
        task = std::move(queue_.front());
        queue_.pop_front();
      }
      try {
        task();
      } catch (...) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!err_)
          err_ = std::current_exception();
      }
      {
        std::lock_guard<std::mutex> lock(mu_);
        --pending_;
      }
      cv_space_.notify_all();
      cv_done_.notify_all();
    }
  }
  size_t max_pending_;
  std::mutex mu_;
  std::condition_variable cv_work_, cv_space_, cv_done_;
  std::deque<std::function<void()>> queue_;
  std::vector<std::thread> threads_;
  size_t pending_ = 0;
  bool stopping_ = false;
  std::exception_ptr err_;
};

// Transient components of an image's mask, on the given grid.
Labelled Label(const Context& context, uint32_t id, Point2i grid) {
  const auto& name = context.scene.images[id].name;
  const auto& camera = context.model.cameras[context.model.images[id].camera];
  Labelled out;
  out.mask = ReadImage(context.source(id), ImageReadMode::Gray);
  if (out.mask.width != camera.width || out.mask.height != camera.height)
    throw std::runtime_error("Mask size differs from its camera: " + name);
  const Image& domain = context.domains[context.model.images[id].camera];
  out.transient_map = SampleMaskPredicateNearest(out.mask, &domain, 0, true, grid.x, grid.y);
  out.cc = ConnectedComponentsWithStats(out.transient_map, 8);
  return out;
}

// Pass 1, per image: where each transient candidate is in the world (median LAS point of it).
void Collect(Context& context, uint32_t id, const Image& depth) {
  const auto& model = context.model;
  const auto& camera = model.cameras[model.images[id].camera];
  auto labelled = Label(context, id, {depth.width, depth.height});
  BuildPhotoView(context, id, labelled.mask, depth);
  const double scale_x = double(camera.width) / depth.width, scale_y = double(camera.height) / depth.height;
  const Image& domain = context.domains[model.images[id].camera];
  const Image transient = DownsampleMaskPredicateArea(
      labelled.mask, &domain, 0, true, camera.width / ThumbScale, camera.height / ThumbScale);
  context.thumbs[id] = BitMask2D::PackGeU8(transient, 80);
  std::vector<Candidate> found;
  for (int k = 1; k < labelled.cc.count; ++k) {
    const auto& st = labelled.cc.stats[size_t(k)];
    Candidate c;
    c.image = id;
    c.label = k;
    c.area = st.area;
    if (c.area < MinArea)
      continue;
    c.x = st.cx;
    c.y = st.cy;
    const Rect box{st.left, st.top, st.width, st.height};
    const uint32_t cid = model.images[id].camera;
    if (context.grid_rim_bands[cid].width != labelled.cc.width ||
        context.grid_rim_bands[cid].height != labelled.cc.height)
      throw std::runtime_error("Static masks rim band size differs from label grid");
    const Image comp_patch = CropLabelEq(labelled.cc, box, k);
    if (double(c.area) >= OperatorRimMinShare * double(context.full_domain_grid_pixels[cid])) {
      const Image rim_patch = Crop(context.grid_rim_bands[cid], box);
      if (CountNonZero(AndU8(comp_patch, rim_patch)) > 0) {
        c.reason = "operator_rim";
        found.push_back(std::move(c));
        continue;
      }
    }
    const auto pixels = FindNonZero(comp_patch);
    std::array<std::vector<double>, 3> coordinates;
    for (const auto& p : pixels) {
      const double d = depth.At<float>(p.y + box.y, p.x + box.x);
      if (d <= 0)
        continue;
      const Eigen::Vector2d pixel{(p.x + box.x + .5) * scale_x, (p.y + box.y + .5) * scale_y};
      const auto ray = camera.Ray(pixel);
      const Eigen::Vector3d moved = ray * d;
      const Eigen::Vector3d cam_point =
          context.motion ? context.motion->Reference(
                               id, model.images[id].camera,
                               context.motion->Fraction(camera, pixel), moved)
                         : moved;
      const Eigen::Vector3d world =
          context.rotations[id].transpose() * (cam_point - context.translations[id]);
      for (int a = 0; a < 3; ++a)
        coordinates[a].push_back(world[a]);
    }
    if (coordinates[0].size() < size_t(MinSamples) || coordinates[0].size() < pixels.size() * 3 / 10) {
      c.reason = "no_las";
    } else {
      for (int a = 0; a < 3; ++a) {
        auto& values = coordinates[a];
        std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
        c.place[a] = values[values.size() / 2];
      }
      c.located = true;
    }
    found.push_back(std::move(c));
  }
  context.candidates[id] = std::move(found);
  if (std::memchr(labelled.mask.bytes.data(), RawMaskMovable, labelled.mask.bytes.size()) !=
      nullptr) {
    const Image mov_thumb = DownsampleMaskPredicateArea(
        labelled.mask, &domain, RawMaskMovable, true, camera.width / ThumbScale,
        camera.height / ThumbScale);
    context.movable_thumbs[id] = BitMask2D::PackGeU8(mov_thumb, 80);
    const Image mov_grid = SampleMaskPredicateNearest(
        labelled.mask, &domain, RawMaskMovable, true, depth.width, depth.height);
    const ConnectedComponents mov_cc = ConnectedComponentsWithStats(mov_grid, 8);
    std::vector<MovableCandidate> mov_found;
    for (int k = 1; k < mov_cc.count; ++k) {
      const auto& st = mov_cc.stats[size_t(k)];
      if (st.area < MinArea)
        continue;
      MovableCandidate mc;
      mc.image = id;
      mc.label = k;
      mc.area = st.area;
      mc.x = st.cx;
      mc.y = st.cy;
      const uint32_t cid = model.images[id].camera;
      const Rect box{st.left, st.top, st.width, st.height};
      const Image comp_patch = CropLabelEq(mov_cc, box, k);
      const auto selected = SelectMovableSurfacePixels(comp_patch, depth, box);
      if (selected.size() < MovableMinSurfaceSamples) {
        mc.reason = "no_las";
      } else {
        mc.samples.reserve(selected.size());
        Eigen::Vector3d mean_p = Eigen::Vector3d::Zero();
        for (const auto& s : selected) {
          const Eigen::Vector2d pixel{(s.x + box.x + .5) * scale_x, (s.y + box.y + .5) * scale_y};
          const auto ray = camera.Ray(pixel);
          const Eigen::Vector3d moved = ray * s.depth_m;
          const Eigen::Vector3d cam_point =
              context.motion ? context.motion->Reference(
                                   id, cid, context.motion->Fraction(camera, pixel), moved)
                             : moved;
          const Eigen::Vector3d world =
              context.rotations[id].transpose() * (cam_point - context.translations[id]);
          mc.samples.push_back(world);
          mean_p += world;
        }
        mc.place = mean_p / double(mc.samples.size());
        mc.located = true;
      }
      mov_found.push_back(std::move(mc));
    }
    context.movable_candidates[id] = std::move(mov_found);
  }
  const bool has_raw_sky = std::memchr(labelled.mask.bytes.data(), 128, labelled.mask.bytes.size()) != nullptr;
  if (has_raw_sky) {
    SkyImage sky_info;
    sky_info.has_raw_sky = true;
    sky_info.valid_grid_pixels = context.full_domain_grid_pixels[model.images[id].camera];
    const Image sky_down =
        DownsampleMaskPredicateArea(labelled.mask, nullptr, 128, true, depth.width, depth.height);
    const ConnectedComponents sky_cc = ConnectedComponentsWithStats(GtU8(sky_down, 0), 8);
    const int k_sky = 2 * SkyCoreErosion + 1;
    context.las_sky_guard[id] = BuildLasSkyGuard(depth);
    std::vector<uint8_t> is_open_sky_label(size_t(std::max(1, sky_cc.count)), 0);
    for (int k = 1; k < sky_cc.count; ++k) {
      const auto& st = sky_cc.stats[size_t(k)];
      SkyComponent comp;
      comp.label = k;
      comp.area = st.area;
      const Rect box{st.left, st.top, st.width, st.height};
      if (comp.area >= MinArea && box.width > 2 * SkyCoreErosion &&
          box.height > 2 * SkyCoreErosion) {
        const Image patch = CropLabelEq(sky_cc, box, k);
        const Image core =
            Erode(patch, k_sky, k_sky, MorphShape::Ellipse, BorderMode::Constant, 0.0);
        comp.core_area = int(CountNonZero(core));
        if (comp.core_area >= MinArea) {
          const auto core_pixels = FindNonZero(core);
          for (const auto& p : core_pixels)
            if (depth.At<float>(p.y + box.y, p.x + box.x) > 0.f)
              ++comp.core_las;
          if (comp.core_las >= MinSamples &&
              double(comp.core_las) >= SkyLasShare * double(comp.core_area))
            comp.surface = true;
        }
      }
      if (!comp.surface) {
        sky_info.open_sky_grid_pixels += comp.area;
        is_open_sky_label[size_t(k)] = 1;
      }
      sky_info.components.push_back(comp);
    }
    if (sky_info.open_sky_grid_pixels > 0) {
      Image open_sky_grid = Image::Create(depth.width, depth.height, 1, PixelType::U8, false);
      const size_t n_lbl = sky_cc.labels.size();
      for (size_t i = 0; i < n_lbl; ++i) {
        const int32_t lbl = sky_cc.labels[i];
        open_sky_grid.bytes[i] =
            (lbl > 0 && is_open_sky_label[size_t(lbl)] != 0) ? uint8_t(255) : uint8_t(0);
      }
      const auto& pg = context.photo_grids[model.images[id].camera];
      const Image open_sky_small = Resize(open_sky_grid, pg.width, pg.height, ResizeMode::Area);
      context.open_sky_thumbs[id] = BitMask2D::PackGeU8(open_sky_small, 200);
    }
    context.skies[id] = std::move(sky_info);
  }
}

struct CameraSpatialGrid {
  struct CellKey {
    int x, y, z;
    bool operator==(const CellKey& o) const { return x == o.x && y == o.y && z == o.z; }
  };
  struct CellHash {
    size_t operator()(const CellKey& k) const {
      const uint64_t h = uint64_t(uint32_t(k.x)) * 73856093ULL ^
                         uint64_t(uint32_t(k.y)) * 19349663ULL ^
                         uint64_t(uint32_t(k.z)) * 83492791ULL;
      return size_t(h ^ (h >> 33));
    }
  };
  double cell_size = MaxRange;
  std::unordered_map<CellKey, std::vector<uint32_t>, CellHash> cells;

  CellKey Key(const Eigen::Vector3d& p) const {
    return {int(std::floor(p.x() / cell_size)), int(std::floor(p.y() / cell_size)),
            int(std::floor(p.z() / cell_size))};
  }
  void Build(const Reconstruction& model, const std::vector<Eigen::Vector3d>& centers) {
    cells.clear();
    cells.reserve(model.images.size());
    for (uint32_t b = 0; b < model.images.size(); ++b)
      if (model.images[b].registered)
        cells[Key(centers[b])].push_back(b);
  }
};

// Pass 2: how many spatially distinct 0.5 m viewpoint cells that see a candidate's place flagged it.
void Judge(Context& context, const CameraSpatialGrid& cam_grid, Candidate& c) {
  const auto& model = context.model;
  struct CellStat {
    int total = 0;
    int flagged = 0;
    double seen_min_t = 1e30;
    double seen_max_t = -1e30;
    double min_t = 1e30;
    double max_t = -1e30;
    Eigen::Vector3d flagged_pos_sum = Eigen::Vector3d::Zero();
  };
  std::map<std::tuple<int, int, int>, CellStat> cells;
  const std::array<double, 2> max_valid_r2 = {
      std::pow(model.cameras[0].Radius() * ValidShare, 2),
      std::pow(model.cameras[1].Radius() * ValidShare, 2),
  };
  const auto ck = cam_grid.Key(c.place);
  for (int dz = -1; dz <= 1; ++dz)
    for (int dy = -1; dy <= 1; ++dy)
      for (int dx = -1; dx <= 1; ++dx) {
        const auto it = cam_grid.cells.find({ck.x + dx, ck.y + dy, ck.z + dz});
        if (it == cam_grid.cells.end())
          continue;
        for (const uint32_t b : it->second) {
          if (b == c.image)
            continue;
          if ((context.centers[b] - context.centers[c.image]).norm() < JudgeMinSelfDistM)
            continue;
          const Eigen::Vector3d seen = context.rotations[b] * c.place + context.translations[b];
          const uint32_t other_cam_id = model.images[b].camera;
          const auto& other = model.cameras[other_cam_id];
          if (seen.z() <= .3 || seen.norm() < .8 || seen.norm() > MaxRange)
            continue;
          const auto pixel = other.Project(seen);
          const double dx_r = (pixel.x() - other.params[2]) / other.params[0],
                       dy_r = (pixel.y() - other.params[3]) / other.params[1];
          if (dx_r * dx_r + dy_r * dy_r > max_valid_r2[other_cam_id] ||
              pixel.x() < 0 || pixel.y() < 0 || pixel.x() >= other.width ||
              pixel.y() >= other.height)
            continue;
          const BitMask2D& thumb = context.thumbs[b];
          bool flagged = false;
          if (!thumb.Empty()) {
            const int tx = int(pixel.x() / ThumbScale), ty = int(pixel.y() / ThumbScale);
            for (int y = std::max(0, ty - 1); y <= std::min(thumb.height - 1, ty + 1) && !flagged;
                 ++y)
              for (int x = std::max(0, tx - 1); x <= std::min(thumb.width - 1, tx + 1); ++x)
                if (thumb.Get(y, x)) {
                  flagged = true;
                  break;
                }
          }
          const Eigen::Vector3d& cam_pos = context.centers[b];
          const std::tuple<int, int, int> cell_key{int(std::floor(cam_pos.x() / JudgeCellSizeM)),
                                                   int(std::floor(cam_pos.y() / JudgeCellSizeM)),
                                                   int(std::floor(cam_pos.z() / JudgeCellSizeM))};
          auto& stat = cells[cell_key];
          ++stat.total;
          stat.seen_min_t = std::min(stat.seen_min_t, context.seconds[b]);
          stat.seen_max_t = std::max(stat.seen_max_t, context.seconds[b]);
          if (flagged) {
            ++stat.flagged;
            stat.min_t = std::min(stat.min_t, context.seconds[b]);
            stat.max_t = std::max(stat.max_t, context.seconds[b]);
            stat.flagged_pos_sum += cam_pos;
          }
        }
      }
  c.seen = cells.size();
  double first = context.seconds[c.image], last = first;
  double seen_first = first, seen_last = first;
  Eigen::Vector3d bb_min(1e30, 1e30, 1e30), bb_max(-1e30, -1e30, -1e30);
  for (const auto& [key, stat] : cells) {
    (void)key;
    seen_first = std::min(seen_first, stat.seen_min_t);
    seen_last = std::max(seen_last, stat.seen_max_t);
    if (stat.flagged > 0 && 2 * stat.flagged >= stat.total) {
      ++c.flagged;
      first = std::min(first, stat.min_t);
      last = std::max(last, stat.max_t);
      const Eigen::Vector3d mean_p = stat.flagged_pos_sum / double(stat.flagged);
      bb_min = bb_min.cwiseMin(mean_p);
      bb_max = bb_max.cwiseMax(mean_p);
    }
  }
  const double flagged_spread_m = c.flagged >= 2 ? (bb_max - bb_min).norm() : 0.0;
  c.span = last - first;
  c.total_seen_span = std::max(0.0, seen_last - seen_first);
  c.reason = ClassifyStaticCandidate(c.seen, c.flagged, c.span, c.total_seen_span, flagged_spread_m);
}

bool SampleCalibratedRgbPixel(const Context& context, uint32_t img_id, const Eigen::Vector2d& full_px,
                              Eigen::Vector3d& out_rgb) {
  const auto& srgb = context.photo_views[img_id].srgb_cal;
  if (srgb.Empty())
    return false;
  const uint32_t cid = context.model.images[img_id].camera;
  const auto& dg = context.diffuse_grids[cid];
  const int gx = int(std::floor(full_px.x() * dg.scale_x));
  const int gy = int(std::floor(full_px.y() * dg.scale_y));
  if (gx < 0 || gy < 0 || gx >= dg.width || gy >= dg.height || !dg.domain.At<uint8_t>(gy, gx))
    return false;
  const uint8_t* sp = srgb.Row<uint8_t>(gy) + size_t(gx) * 3;
  out_rgb = Eigen::Vector3d(double(sp[0]), double(sp[1]), double(sp[2])) * (1.0 / 255.0);
  return true;
}

bool MinCalibratedRgbDiff3x3(const Context& context, uint32_t img_id, const Eigen::Vector2d& full_px,
                             const Eigen::Vector3d& ref_rgb, double& out_min_l1) {
  const auto& srgb = context.photo_views[img_id].srgb_cal;
  if (srgb.Empty())
    return false;
  const uint32_t cid = context.model.images[img_id].camera;
  const auto& dg = context.diffuse_grids[cid];
  const int gx = int(std::floor(full_px.x() * dg.scale_x));
  const int gy = int(std::floor(full_px.y() * dg.scale_y));
  if (gx < 0 || gy < 0 || gx >= dg.width || gy >= dg.height)
    return false;
  const int rad = std::max(1, int(std::lround(double(dg.width) / double(PhotoGridSize))));
  double best = 1e9;
  bool found = false;
  for (int y = std::max(0, gy - rad); y <= std::min(dg.height - 1, gy + rad); ++y) {
    const uint8_t* dp = dg.domain.Row<uint8_t>(y);
    const uint8_t* sp = srgb.Row<uint8_t>(y);
    for (int x = std::max(0, gx - rad); x <= std::min(dg.width - 1, gx + rad); ++x) {
      if (!dp[x])
        continue;
      const Eigen::Vector3d rgb =
          Eigen::Vector3d(double(sp[3 * x]), double(sp[3 * x + 1]), double(sp[3 * x + 2])) *
          (1.0 / 255.0);
      best = std::min(best, (rgb - ref_rgb).cwiseAbs().mean());
      found = true;
    }
  }
  if (!found)
    return false;
  out_min_l1 = best;
  return true;
}

bool IsOccludedByForegroundLas(const Context& context, uint32_t img_id,
                               const Eigen::Vector2d& full_px, double d_proj) {
  const auto& depth_mm = context.photo_data[img_id].depth_mm;
  if (depth_mm.Empty())
    return false;
  const uint32_t cid = context.model.images[img_id].camera;
  const auto& pg = context.photo_grids[cid];
  const int gx = int(std::floor(full_px.x() * pg.scale_x));
  const int gy = int(std::floor(full_px.y() * pg.scale_y));
  if (gx < 0 || gy < 0 || gx >= pg.width || gy >= pg.height)
    return false;
  const double occ_margin = std::max(0.35, 0.08 * d_proj);
  for (int y = std::max(0, gy - 1); y <= std::min(pg.height - 1, gy + 1); ++y) {
    const uint16_t* dp = depth_mm.Row<uint16_t>(y);
    for (int x = std::max(0, gx - 1); x <= std::min(pg.width - 1, gx + 1); ++x) {
      const float d = PhotoDepthMeters(dp[x]);
      if (d > 0.20f && double(d) < d_proj - occ_margin)
        return true;
    }
  }
  return false;
}

bool IsDisappearedIntoOpenSkyOrFreeSpace(const Context& context, uint32_t img_id,
                                         const Eigen::Vector2d& full_px, double d_proj) {
  const uint32_t cid = context.model.images[img_id].camera;
  const auto& pg = context.photo_grids[cid];
  const int gx = int(std::floor(full_px.x() * pg.scale_x));
  const int gy = int(std::floor(full_px.y() * pg.scale_y));
  if (gx < 0 || gy < 0 || gx >= pg.width || gy >= pg.height)
    return false;
  if (context.keep_sky && img_id < context.open_sky_thumbs.size()) {
    const BitMask2D& sky_thumb = context.open_sky_thumbs[img_id];
    if (!sky_thumb.Empty() && sky_thumb.width == pg.width && sky_thumb.height == pg.height) {
      bool all_sky = true;
      for (int y = std::max(0, gy - 1); y <= std::min(pg.height - 1, gy + 1) && all_sky; ++y) {
        for (int x = std::max(0, gx - 1); x <= std::min(pg.width - 1, gx + 1); ++x) {
          if (!sky_thumb.Get(y, x)) {
            all_sky = false;
            break;
          }
        }
      }
      if (all_sky)
        return true;
    }
  }
  return IsMovableDepthFreeSpace(context.photo_data[img_id].depth_mm, gx, gy, d_proj);
}

// Pass 2.75: judge movable (vehicle/animal) candidates via multi-point actual LAS surface samples
// and 3x3 minimum calibrated RGB discrepancy (or verified open-sky / free-space disappearance),
// eliminating non-convex centroid & specular false hits.
void JudgeMovable(const Context& context, const CameraSpatialGrid& cam_grid, MovableCandidate& c) {
  const auto& model = context.model;
  if (c.samples.size() < MovableMinSurfaceSamples ||
      context.photo_views[c.image].srgb_cal.Empty()) {
    c.reason = "static_movable";
    return;
  }
  const uint32_t src_cam_id = model.images[c.image].camera;
  std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>> src_pts;
  src_pts.reserve(c.samples.size());
  for (const auto& p : c.samples) {
    const Eigen::Vector3d pc = context.rotations[c.image] * p + context.translations[c.image];
    if (pc.z() <= 0.2)
      continue;
    const Eigen::Vector2d px = model.cameras[src_cam_id].Project(pc);
    Eigen::Vector3d rgb = Eigen::Vector3d::Zero();
    if (SampleCalibratedRgbPixel(context, c.image, px, rgb))
      src_pts.emplace_back(p, rgb);
  }
  if (src_pts.size() < MovableMinSurfaceSamples) {
    c.reason = "static_movable";
    return;
  }

  struct MovCellStat {
    int total = 0;
    int flagged = 0;
    int unflagged_unoccluded = 0;
    int photo_diff = 0;
  };
  std::map<std::tuple<int, int, int>, MovCellStat> cells;
  const std::array<double, 2> max_valid_r2 = {
      std::pow(model.cameras[0].Radius() * ValidShare, 2),
      std::pow(model.cameras[1].Radius() * ValidShare, 2),
  };
  const auto ck = cam_grid.Key(c.place);
  std::vector<double> l1_diffs;
  l1_diffs.reserve(src_pts.size());
  for (int dz = -1; dz <= 1; ++dz)
    for (int dy = -1; dy <= 1; ++dy)
      for (int dx = -1; dx <= 1; ++dx) {
        const auto it = cam_grid.cells.find({ck.x + dx, ck.y + dy, ck.z + dz});
        if (it == cam_grid.cells.end())
          continue;
        for (const uint32_t b : it->second) {
          if (b == c.image || context.photo_views[b].srgb_cal.Empty())
            continue;
          if (std::abs(context.seconds[b] - context.seconds[c.image]) < MovableMinTimeSepS)
            continue;
          if ((context.centers[b] - context.centers[c.image]).norm() < JudgeMinSelfDistM)
            continue;
          const uint32_t other_cam_id = model.images[b].camera;
          const auto& other = model.cameras[other_cam_id];
          const BitMask2D& mthumb = context.movable_thumbs[b];

          size_t visible = 0, flagged_pts = 0, occluded_pts = 0;
          l1_diffs.clear();
          for (const auto& [p_world, rgb_ref] : src_pts) {
            const Eigen::Vector3d seen = context.rotations[b] * p_world + context.translations[b];
            const double d_proj = seen.norm();
            if (seen.z() <= 0.3 || d_proj < 0.8 || d_proj > MovableMaxRangeM)
              continue;
            const auto pixel = other.Project(seen);
            const double dx_r = (pixel.x() - other.params[2]) / other.params[0],
                         dy_r = (pixel.y() - other.params[3]) / other.params[1];
            if (dx_r * dx_r + dy_r * dy_r > max_valid_r2[other_cam_id] ||
                pixel.x() < 0 || pixel.y() < 0 || pixel.x() >= other.width ||
                pixel.y() >= other.height)
              continue;
            ++visible;
            bool pt_flagged = false;
            if (!mthumb.Empty()) {
              const int tx = int(pixel.x() / ThumbScale), ty = int(pixel.y() / ThumbScale);
              for (int y = std::max(0, ty - 1);
                   y <= std::min(mthumb.height - 1, ty + 1) && !pt_flagged; ++y)
                for (int x = std::max(0, tx - 1); x <= std::min(mthumb.width - 1, tx + 1); ++x)
                  if (mthumb.Get(y, x)) {
                    pt_flagged = true;
                    break;
                  }
            }
            if (pt_flagged) {
              ++flagged_pts;
            } else if (IsOccludedByForegroundLas(context, b, pixel, d_proj)) {
              ++occluded_pts;
            } else if (IsDisappearedIntoOpenSkyOrFreeSpace(context, b, pixel, d_proj)) {
              l1_diffs.push_back(1.0);
            } else {
              double min_l1 = 0.0;
              if (MinCalibratedRgbDiff3x3(context, b, pixel, rgb_ref, min_l1))
                l1_diffs.push_back(min_l1);
            }
          }

          if (visible < MovableMinSurfaceSamples)
            continue;
          const bool view_flagged = IsMovableViewFlagged(flagged_pts, visible);
          if (!view_flagged && (occluded_pts * 2 >= visible || l1_diffs.size() < MovableMinSurfaceSamples))
            continue;
          bool view_photo_diff = false;
          if (!view_flagged) {
            std::nth_element(l1_diffs.begin(), l1_diffs.begin() + l1_diffs.size() / 2,
                             l1_diffs.end());
            view_photo_diff = (l1_diffs[l1_diffs.size() / 2] >= MovablePhotoDiffL1);
          }

          const Eigen::Vector3d& cam_pos = context.centers[b];
          const std::tuple<int, int, int> cell_key{int(std::floor(cam_pos.x() / JudgeCellSizeM)),
                                                   int(std::floor(cam_pos.y() / JudgeCellSizeM)),
                                                   int(std::floor(cam_pos.z() / JudgeCellSizeM))};
          auto& stat = cells[cell_key];
          ++stat.total;
          if (view_flagged) {
            ++stat.flagged;
          } else {
            ++stat.unflagged_unoccluded;
            if (view_photo_diff)
              ++stat.photo_diff;
          }
        }
      }

  c.seen_time_sep = cells.size();
  c.flagged_time_sep = 0;
  c.unflagged_unoccluded = 0;
  c.photo_diff_cells = 0;
  for (const auto& [key, stat] : cells) {
    (void)key;
    if (stat.flagged > 0 && 2 * stat.flagged >= stat.total) {
      ++c.flagged_time_sep;
    } else if (stat.unflagged_unoccluded > 0) {
      ++c.unflagged_unoccluded;
      if (stat.photo_diff > 0 && 2 * stat.photo_diff >= stat.unflagged_unoccluded)
        ++c.photo_diff_cells;
    }
  }
  c.reason = ClassifyMovableCandidate(c.seen_time_sep, c.flagged_time_sep, c.unflagged_unoccluded,
                                      c.photo_diff_cells);
}

struct Pass3CpuTimingUs {
  std::atomic<uint64_t> read_us{0};
  std::atomic<uint64_t> sky_us{0};
  std::atomic<uint64_t> write_us{0};
};

inline uint64_t ElapsedUs(Clock::time_point started) {
  return uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - started).count());
}

// Pass 3, per image: static candidates become static in the mask, unless a candidate that stays
// masked is next to them; false-positive sky components and indoor skies become static too.
ApplyCounts Apply(Context& context, const std::array<Image, 2>& rig_full_masks, uint32_t id,
                  Point2i grid, Pass3CpuTimingUs& pass3_timing) {
  const auto& model = context.model;
  const auto& camera = model.cameras[model.images[id].camera];
  auto& found = context.candidates[id];
  ApplyCounts counts;
  const bool any = std::any_of(found.begin(), found.end(),
                               [](const Candidate& c) { return c.reason == "static"; });
  Image mask;
  const auto read_started = Clock::now();
  if (any) {
    auto labelled = Label(context, id, grid);
    mask = std::move(labelled.mask);
    Image stays = std::move(labelled.transient_map);
    for (const auto& c : found)
      if (c.reason == "static")
        SetMaskWhere(stays, LabelEq(labelled.cc, c.label), 0);
    const int reach = int(ShadowReach * grid.x);
    stays = Dilate(stays, 2 * reach + 1, 2 * reach + 1, MorphShape::Ellipse);
    Image restored = Image::Create(grid.x, grid.y, 1, PixelType::U8, true);
    for (auto& c : found) {
      if (c.reason != "static")
        continue;
      const Image region = LabelEq(labelled.cc, c.label);
      if (CountNonZero(AndU8(stays, region)))
        c.reason = "static_near_masked";
      else
        SetMaskWhere(restored, region, 255);
    }
    if (CountNonZero(restored)) {
      Image region = Resize(restored, camera.width, camera.height, ResizeMode::Nearest);
      const int restore_r = AdaptiveRestoreDilateRadius(camera.width, camera.height, grid.x, grid.y);
      const int restore_k = 2 * restore_r + 1;
      region = Dilate(region, restore_k, restore_k, MorphShape::Rect);
      const Image& dom = context.domains[model.images[id].camera];
      uint64_t unmasked = 0;
      const size_t n = mask.bytes.size();
      uint8_t* mp = mask.bytes.data();
      const uint8_t* rp = region.bytes.data();
      const uint8_t* dp = dom.bytes.data();
      for (size_t i = 0; i < n; ++i) {
        if (rp[i] && mp[i] == 0 && dp[i]) {
          mp[i] = 255;
          ++unmasked;
        }
      }
      counts.person_unmasked = unmasked;
    }
  } else {
    mask = ReadImage(context.source(id), ImageReadMode::Gray);
    if (mask.width != camera.width || mask.height != camera.height)
      throw std::runtime_error("Mask size differs from its camera: " +
                               context.scene.images[id].name);
  }
  pass3_timing.read_us.fetch_add(ElapsedUs(read_started), std::memory_order_relaxed);
  // Apply moving vehicle/animal masks (64 -> 0) and promote remaining static movable (64) &
  // mirror (96) cache labels back to 255 so cache/static_masks stays strictly {0, 128, 255}.
  const auto& mov_found = context.movable_candidates[id];
  const bool any_moving = std::any_of(mov_found.begin(), mov_found.end(),
                                      [](const MovableCandidate& mc) { return mc.reason == "moving"; });
  if (any_moving) {
    const Image& dom = context.domains[model.images[id].camera];
    const Image mov_grid = SampleMaskPredicateNearest(
        mask, &dom, RawMaskMovable, true, grid.x, grid.y);
    const ConnectedComponents mov_cc = ConnectedComponentsWithStats(mov_grid, 8);
    Image moving_grid = Image::Create(grid.x, grid.y, 1, PixelType::U8, true);
    for (const auto& mc : mov_found) {
      if (mc.reason == "moving" && mc.label > 0 && mc.label < mov_cc.count)
        SetMaskWhere(moving_grid, LabelEq(mov_cc, mc.label), 255);
    }
    if (CountNonZero(moving_grid) > 0) {
      Image moving_full = Resize(moving_grid, camera.width, camera.height, ResizeMode::Nearest);
      const int mov_r =
          AdaptiveRestoreDilateRadius(camera.width, camera.height, grid.x, grid.y) +
          MovableMaskMarginPx;
      const int mov_k = 2 * mov_r + 1;
      moving_full = Dilate(moving_full, mov_k, mov_k, MorphShape::Ellipse);
      uint64_t masked = 0;
      uint8_t* mp = mask.bytes.data();
      const uint8_t* mv = moving_full.bytes.data();
      const size_t n = mask.bytes.size();
      for (size_t i = 0; i < n; ++i) {
        if (mv[i] && (mp[i] == RawMaskMovable || mp[i] == 255)) {
          mp[i] = 0;
          ++masked;
        }
      }
      counts.movable_masked = masked;
    }
  }
  {
    uint8_t* mp = mask.bytes.data();
    const size_t n = mask.bytes.size();
    for (size_t i = 0; i < n; ++i) {
      if (mp[i] == RawMaskMovable || mp[i] == RawMaskMirror)
        mp[i] = 255;
    }
  }
  const auto& sky_info = context.skies[id];
  if (sky_info.has_raw_sky) {
    if (!context.keep_sky) {
      uint64_t cleared = 0;
      uint8_t* mp = mask.bytes.data();
      const size_t n = mask.bytes.size();
      for (size_t i = 0; i < n; ++i) {
        if (mp[i] == 128) {
          mp[i] = 255;
          ++cleared;
        }
      }
      counts.sky_cleared = cleared;
    } else {
      uint64_t cleared = 0;
      if (std::any_of(sky_info.components.begin(), sky_info.components.end(),
                      [](const SkyComponent& c) { return c.surface; })) {
        const Image sky_down = DownsampleMaskPredicateArea(mask, nullptr, 128, true, grid.x, grid.y);
        const ConnectedComponents sky_cc = ConnectedComponentsWithStats(GtU8(sky_down, 0), 8);
        Image sky_restored = Image::Create(grid.x, grid.y, 1, PixelType::U8, true);
        for (const auto& comp : sky_info.components)
          if (comp.surface)
            SetMaskWhere(sky_restored, LabelEq(sky_cc, comp.label), 255);
        sky_restored = Dilate(sky_restored, 3, 3, MorphShape::Rect);
        const Image full_sky_restored =
            Resize(sky_restored, camera.width, camera.height, ResizeMode::Nearest);
        uint8_t* mp = mask.bytes.data();
        const uint8_t* sr = full_sky_restored.bytes.data();
        const size_t n = mask.bytes.size();
        for (size_t i = 0; i < n; ++i) {
          if (sr[i] && mp[i] == 128) {
            mp[i] = 255;
            ++cleared;
          }
        }
      }
      // Also rescue mask == 128 pixels backed by solid depth-continuous LAS interior (2 grid-px
      // inset from any LAS edge/discontinuity), recovering sunlit white concrete surfaces that
      // merged into the main open-sky component without spilling into open sky or foliage pores.
      if (id < context.las_sky_guard.size() && !context.las_sky_guard[id].Empty())
        cleared += RescueLasInteriorSky(context.las_sky_guard[id], mask);
      counts.sky_cleared = cleared;
    }
  }
  const uint32_t cam_idx = model.images[id].camera;
  if (!rig_full_masks[cam_idx].Empty()) {
    uint64_t rig_masked = 0;
    uint8_t* mp = mask.bytes.data();
    const uint8_t* rp = rig_full_masks[cam_idx].bytes.data();
    const size_t n = mask.bytes.size();
    for (size_t i = 0; i < n; ++i) {
      if (rp[i] && mp[i] != 0) {
        mp[i] = 0;
        ++rig_masked;
      }
    }
    counts.rig_masked = rig_masked;
  }
  if (context.keep_sky &&
      std::memchr(mask.bytes.data(), 128, mask.bytes.size()) != nullptr) {
    const auto sky_started = Clock::now();
    RefineOutdoorSkyBoundary(context, id, mask, counts);
    pass3_timing.sky_us.fetch_add(ElapsedUs(sky_started), std::memory_order_relaxed);
  }
  if (id < context.las_sky_guard.size())
    context.las_sky_guard[id] = {};
  for (int y = 0; y < mask.height; ++y) {
    const uint8_t* row = mask.Row<uint8_t>(y);
    int left = 0;
    while (left < mask.width && row[left] == 0)
      ++left;
    if (left == mask.width)
      continue;
    int right = mask.width - 1;
    while (right > left && row[right] == 0)
      --right;
    counts.x0 = std::min(counts.x0, left);
    counts.x1 = std::max(counts.x1, right + 1);
    counts.y0 = std::min(counts.y0, y);
    counts.y1 = y + 1;
  }
  const auto write_started = Clock::now();
  const auto path = context.destination(id);
  fs::create_directories(path.parent_path());
  WriteImage(path, mask, 1);
  pass3_timing.write_us.fetch_add(ElapsedUs(write_started), std::memory_order_relaxed);
  auto& diffuse_w = context.photo_views[id].diffuse_weight;
  if (!diffuse_w.Empty()) {
    const Image non_keep_small =
        DownsampleMaskPredicateArea(mask, nullptr, 255, false, diffuse_w.width, diffuse_w.height);
    SetMaskWhere(diffuse_w, GeU8(non_keep_small, DiffuseNonKeepMaxArea), 0);
  }
  return counts;
}
}  // namespace

Json StaticMaskRules() {
  return {{"flagged_share_minimum", MinRatio},
          {"span_seconds_minimum", MinSpan},
          {"span_share_minimum", MinSpanShare},
          {"restore_dilation", "adaptive_scale_ceil"},
          {"views_seeing_minimum", MinSeen},
          {"max_range_m", MaxRange},
          {"shadow_reach", ShadowReach},
          {"operator_rim_min_share", OperatorRimMinShare},
          {"judge_min_self_dist_m", JudgeMinSelfDistM},
          {"judge_cell_size_m", JudgeCellSizeM},
          {"judge_min_flagged_spread_m", JudgeMinFlaggedSpreadM},
          {"rig_min_move_dist_m", RigMinMoveDistM},
          {"rig_fallback_move_dist_m", RigFallbackMoveDistM},
          {"rig_min_frames", RigMinFrames},
          {"rig_max_frames", RigMaxFrames},
          {"rig_min_grad_coherence", RigMinGradCoh},
          {"rig_min_grad_norm", RigMinGradNorm},
          {"rig_coh_eps", RigCohEps},
          {"rig_min_comp_area", RigMinCompArea},
          {"rig_dilate_radius", RigDilateRadius},
          {"rig_max_comp_share", RigMaxCompShare},
          {"rig_max_total_share", RigMaxTotalShare},
          {"sky_core_erosion_pixels", SkyCoreErosion},
          {"sky_las_share_minimum", SkyLasShare},
          {"sky_image_share_minimum", SkyImageMinShare},
          {"sky_scene_image_share_minimum", SkySceneMinImageShare},
          {"sky_scene_images_minimum", SkySceneMinImages},
          {"sky_edge_guided_filter_radius_4k", SkyEdgeGuidedRadius4k},
          {"sky_edge_alpha_threshold", SkyEdgeAlphaThreshold},
          {"sky_edge_mode", "rescue_static_and_canopy_pores_v2"},
          {"sky_las_interior_rescue", true},
          {"sky_canopy_pore_max_area_4k", SkyCanopyPoreMaxArea4k},
          {"sky_canopy_foliage_border_share", SkyCanopyFoliageBorderShare},
          {"photo_grid_size", PhotoGridSize},
          {"diffuse_grid_size", DiffuseGridSize},
          {"diffuse_views_version", DiffuseViewsVersion},
          {"photo_min_depth_m", PhotoMinDepthM},
          {"photo_max_depth_m", PhotoMaxDepthM},
          {"photo_max_depth_grad", PhotoMaxDepthGrad},
          {"diffuse_non_keep_max_area", DiffuseNonKeepMaxArea},
          {"blur_min_edges", BlurMinEdges},
          {"blur_min_images_per_lens", BlurMinImagesPerLens},
          {"blur_min_motion_deg_s", BlurMinMotionDegS},
          {"blur_motion_start_rel", BlurMotionStartRel},
          {"blur_motion_full_rel", BlurMotionFullRel},
          {"blur_motion_min_weight", BlurMotionMinWeight},
          {"blur_severe_start_rel", BlurSevereStartRel},
          {"blur_severe_full_rel", BlurSevereFullRel},
          {"blur_severe_min_weight", BlurSevereMinWeight},
          {"movable_max_range_m", MovableMaxRangeM},
          {"movable_min_time_sep_s", MovableMinTimeSepS},
          {"movable_min_seen_time_sep", MovableMinSeenTimeSep},
          {"movable_min_unflagged", MovableMinUnflagged},
          {"movable_max_flagged_ratio", MovableMaxFlaggedRatio},
          {"movable_min_photo_diff_cells", MovableMinPhotoDiffCells},
          {"movable_min_photo_diff_share", MovableMinPhotoDiffShare},
          {"movable_photo_diff_l1", MovablePhotoDiffL1},
          {"movable_judge_version", MovableJudgeVersion},
          {"photometric_calibration", PhotometricRules()}};
}

Json StaticMasks(const Scene& scene, const Reconstruction& model, const ShutterMotion* motion,
                 const LasHeader& header, LasSurfelCache& cache,
                 const std::function<fs::path(uint32_t)>& source,
                 const std::function<fs::path(uint32_t)>& destination, int workers_arg) {
  const auto started = Clock::now();
  Context context{scene, model, motion, source, destination};
  const HardwareProfile hw = RefreshHardwareProfile();
  const int workers = workers_arg > 0 ? std::clamp(workers_arg, 1, 128) : hw.AutoWorkers();
  std::unique_ptr<NvJpegPool> nvjpeg_pool = std::make_unique<NvJpegPool>(hw.NvJpegStreams());
  context.nvjpeg_pool = nvjpeg_pool->GpuAvailable() ? nvjpeg_pool.get() : nullptr;
  context.thumbs.resize(model.images.size());
  context.movable_thumbs.resize(model.images.size());
  context.open_sky_thumbs.resize(model.images.size());
  context.las_sky_guard.resize(model.images.size());
  context.candidates.resize(model.images.size());
  context.movable_candidates.resize(model.images.size());
  context.skies.resize(model.images.size());
  context.photo_data.resize(model.images.size());
  context.photo_views.resize(model.images.size());
  for (int c = 0; c < 2; ++c) {
    Image domain = model.cameras[c].Mask();
    context.full_domains[c] = domain;
    const auto grid_cam = MapCamera(model.cameras[c], MapSize);
    const Image grid_domain = Resize(domain, grid_cam.width, grid_cam.height, ResizeMode::Nearest);
    context.full_domain_grid_pixels[c] = int(CountNonZero(grid_domain));
    domain = Erode(domain, 31, 31, MorphShape::Ellipse);
    context.domains[c] = domain;
    const Image eroded_grid = Resize(domain, grid_cam.width, grid_cam.height, ResizeMode::Nearest);
    const Image inner_grid =
        Erode(eroded_grid, 9, 9, MorphShape::Ellipse, BorderMode::Constant, 0.0);
    context.grid_rim_bands[c] = AndU8(GtU8(eroded_grid, 0), EqU8(inner_grid, 0));

    auto& pg = context.photo_grids[c];
    pg.grid_cam = MapCamera(model.cameras[c], PhotoGridSize);
    pg.width = pg.grid_cam.width;
    pg.height = pg.grid_cam.height;
    pg.scale_x = double(pg.width) / double(model.cameras[c].width);
    pg.scale_y = double(pg.height) / double(model.cameras[c].height);
    pg.domain = pg.grid_cam.Mask();
    pg.rays.resize(size_t(pg.width) * size_t(pg.height));
    pg.rho.resize(size_t(pg.width) * size_t(pg.height), 0.f);
    for (int y = 0; y < pg.height; ++y) {
      const uint8_t* dp = pg.domain.Row<uint8_t>(y);
      for (int x = 0; x < pg.width; ++x) {
        if (!dp[x])
          continue;
        const size_t gidx = size_t(y) * size_t(pg.width) + size_t(x);
        const Eigen::Vector3d ray = model.cameras[c].Ray(
            {(x + 0.5) / pg.scale_x, (y + 0.5) / pg.scale_y});
        pg.rays[gidx] = ray;
        const double theta = std::acos(std::clamp(ray.z(), -1.0, 1.0));
        pg.rho[gidx] = float(theta / (80.0 * Pi / 180.0));
      }
    }

    auto& dg = context.diffuse_grids[c];
    dg.grid_cam = MapCamera(model.cameras[c], DiffuseGridSize);
    dg.width = dg.grid_cam.width;
    dg.height = dg.grid_cam.height;
    dg.scale_x = double(dg.width) / double(model.cameras[c].width);
    dg.scale_y = double(dg.height) / double(model.cameras[c].height);
    dg.domain = dg.grid_cam.Mask();
    dg.rho.resize(size_t(dg.width) * size_t(dg.height), 0.f);
    for (int y = 0; y < dg.height; ++y) {
      const uint8_t* dp = dg.domain.Row<uint8_t>(y);
      for (int x = 0; x < dg.width; ++x) {
        if (!dp[x])
          continue;
        const size_t gidx = size_t(y) * size_t(dg.width) + size_t(x);
        const Eigen::Vector3d ray = model.cameras[c].Ray(
            {(x + 0.5) / dg.scale_x, (y + 0.5) / dg.scale_y});
        const double theta = std::acos(std::clamp(ray.z(), -1.0, 1.0));
        dg.rho[gidx] = float(theta / (80.0 * Pi / 180.0));
      }
    }
  }
  for (const auto& image : model.images) {
    context.rotations.push_back(image.pose.Rotation().toRotationMatrix());
    context.translations.push_back(image.pose.Translation());
    context.centers.push_back(image.pose.Center());
  }
  for (const auto& image : scene.images)
    context.seconds.push_back(ExposureTime(image));
  // Pass 1: every image's candidates and their places, while the LAS is projected.
  const auto pass1_started = Clock::now();
  const int pool_workers = workers;
  size_t images = 0;
  {
    BoundedTaskPool pool(pool_workers, size_t(pool_workers) * 2);
    ProjectLasDepths(cache, header, model, motion, MapSize,
                     [&](uint32_t id, Image&& depth) {
                       pool.Enqueue([&context, id, depth = std::move(depth)]() {
                         Collect(context, id, depth);
                       });
                       if (++images % 64 == 0)
                         Log("Static masks: located " + std::to_string(images) + "/" +
                             std::to_string(model.Registered()));
                     });
    pool.Wait();
  }
  const double pass1_seconds = Seconds(pass1_started);
  // Pass 2: judge every candidate against all views within MaxRange.
  const auto pass2_started = Clock::now();
  CameraSpatialGrid cam_grid;
  cam_grid.Build(model, context.centers);
  std::vector<std::pair<uint32_t, size_t>> work;
  for (uint32_t i = 0; i < model.images.size(); ++i)
    for (size_t k = 0; k < context.candidates[i].size(); ++k)
      if (context.candidates[i][k].located)
        work.emplace_back(i, k);
  ParallelFor(work.size(), workers, 4, [&](size_t i) {
    Judge(context, cam_grid, context.candidates[work[i].first][work[i].second]);
  });
  context.thumbs.clear();
  context.thumbs.shrink_to_fit();
  // Scene-level sky decision before Pass 2.5 and Pass 3.
  std::vector<uint32_t> written;
  for (uint32_t i = 0; i < model.images.size(); ++i)
    if (model.images[i].registered)
      written.push_back(i);
  size_t raw_sky_images = 0, open_sky_images = 0, surface_sky_components = 0;
  for (const auto id : written) {
    const auto& s = context.skies[id];
    if (!s.has_raw_sky)
      continue;
    ++raw_sky_images;
    for (const auto& comp : s.components)
      surface_sky_components += comp.surface ? 1 : 0;
    if (s.valid_grid_pixels > 0 &&
        double(s.open_sky_grid_pixels) >= SkyImageMinShare * double(s.valid_grid_pixels))
      ++open_sky_images;
  }
  const size_t min_open_images = std::min<size_t>(SkySceneMinImages, (written.size() + 1) / 2);
  context.keep_sky =
      open_sky_images >= min_open_images &&
      double(open_sky_images) >= SkySceneMinImageShare * double(written.size());
  if (!context.keep_sky) {
    context.las_sky_guard.clear();
    context.las_sky_guard.shrink_to_fit();
    context.open_sky_thumbs.clear();
    context.open_sky_thumbs.shrink_to_fit();
  }
  const double pass2_seconds = Seconds(pass2_started);
  // Pass 2.25: per-lens fixed rig self-occlusion detection before photometric calibration.
  const auto rig_started = Clock::now();
  DetectFixedRigOccluders(context, written);
  const double rig_seconds = Seconds(rig_started);
  // Pass 2.5: multi-view photometric outlier detection (moving shadows and specular glare).
  const auto photo_det_started = Clock::now();
  DetectPhotometricTransients(context, written, workers);
  const double photo_det_seconds = Seconds(photo_det_started);
  // Pass 2.75: judge movable (vehicle/animal) candidates using calibrated appearance + depth.
  const auto mov_started = Clock::now();
  std::vector<std::pair<uint32_t, size_t>> mov_work;
  for (uint32_t i = 0; i < model.images.size(); ++i)
    for (size_t k = 0; k < context.movable_candidates[i].size(); ++k)
      if (context.movable_candidates[i][k].located)
        mov_work.emplace_back(i, k);
  if (!mov_work.empty()) {
    CameraSpatialGrid mov_grid;
    mov_grid.cell_size = MovableMaxRangeM;
    mov_grid.Build(model, context.centers);
    ParallelFor(mov_work.size(), workers, 4, [&](size_t i) {
      JudgeMovable(context, mov_grid,
                   context.movable_candidates[mov_work[i].first][mov_work[i].second]);
    });
  }
  context.movable_thumbs.clear();
  context.movable_thumbs.shrink_to_fit();
  context.open_sky_thumbs.clear();
  context.open_sky_thumbs.shrink_to_fit();
  context.photo_data.clear();
  context.photo_data.shrink_to_fit();
  const double mov_seconds = Seconds(mov_started);
  // Pass 3: the new masks, on the same grid as pass 1.
  const auto pass3_started = Clock::now();
  std::array<Image, 2> rig_full_masks;
  for (int c = 0; c < 2; ++c) {
    if (!context.rig_masks[c].Empty()) {
      const Image rig_up = Resize(context.rig_masks[c], model.cameras[c].width,
                                  model.cameras[c].height, ResizeMode::Linear);
      rig_full_masks[c] = AndU8(GeU8(rig_up, 128), context.full_domains[c]);
      if (!written.empty() && CountNonZero(rig_full_masks[c]) > 0) {
        WriteImage(RigMaskCacheFile(context.destination(written.front()).parent_path(), c),
                   rig_full_masks[c]);
      }
    }
  }
  const auto map_camera = [&](uint32_t id) { return MapCamera(model.cameras[model.images[id].camera], MapSize); };
  std::unique_ptr<SkyRefineGpuPool> sky_gpu_pool;
  if (context.keep_sky) {
    sky_gpu_pool = std::make_unique<SkyRefineGpuPool>(RefreshHardwareProfile().SkyRefineStreams());
    context.sky_gpu = sky_gpu_pool.get();
  }
  Pass3CpuTimingUs pass3_timing;
  std::vector<ApplyCounts> applied(model.images.size());
  ParallelFor(written.size(), workers, 1, [&](size_t i) {
    const auto grid = map_camera(written[i]);
    applied[written[i]] =
        Apply(context, rig_full_masks, written[i], {grid.width, grid.height}, pass3_timing);
  });
  context.sky_gpu = nullptr;
  sky_gpu_pool.reset();
  const uint64_t nvjpeg_decoded = nvjpeg_pool ? nvjpeg_pool->GpuDecoded() : 0;
  const uint64_t nvjpeg_cpu_fallback = nvjpeg_pool ? nvjpeg_pool->CpuFallbackDecoded() : 0;
  context.nvjpeg_pool = nullptr;
  nvjpeg_pool.reset();
  {
    std::lock_guard<std::mutex> lock(context.gpu_scratch.mu);
    context.gpu_scratch.free_items.clear();
  }
  const double pass3_seconds = Seconds(pass3_started);
  const double pass3_read_cpu_s = double(pass3_timing.read_us.load()) * 1e-6;
  const double pass3_sky_cpu_s = double(pass3_timing.sky_us.load()) * 1e-6;
  const double pass3_write_cpu_s = double(pass3_timing.write_us.load()) * 1e-6;
  (void)pass3_read_cpu_s;
  (void)pass3_sky_cpu_s;
  (void)pass3_write_cpu_s;
  const auto diffuse_started = Clock::now();
  if (context.photo_cal.calibrated && !written.empty()) {
    std::vector<DiffuseViewRecord> records;
    records.reserve(written.size());
    for (const uint32_t id : written) {
      auto& view = context.photo_views[id];
      if (!view.diffuse_depth_mm.Empty() && !view.diffuse_weight.Empty() &&
          !view.srgb_cal.Empty()) {
        records.push_back({id, model.images[id].camera, std::move(view.diffuse_depth_mm),
                           std::move(view.diffuse_weight), std::move(view.srgb_cal)});
      }
    }
    if (!records.empty()) {
      WriteDiffuseViewsArchive(
          context.destination(written.front()).parent_path() / "diffuse_views.bin",
          context.diffuse_grids, records);
    }
  }
  const double diffuse_write_seconds = Seconds(diffuse_started);
  Json rows = Json::array();
  std::map<std::string, size_t> reasons;
  std::map<std::string, size_t> movable_reasons;
  uint64_t pixels = 0, movable_pixels = 0, rig_pixels = 0, sky_pixels = 0, sky_edge_to_sky = 0,
           sky_edge_to_static = 0;
  uint64_t static_grid_px = 0;
  double weight_sum = 0.0;
  size_t changed = 0, movable_changed = 0, movable_components = 0, movable_moving = 0,
         rig_changed = 0, sky_changed = 0, sky_edge_refined = 0;
  std::array<std::array<int, 4>, 2> camera_extents{
      {{INT_MAX, INT_MAX, 0, 0}, {INT_MAX, INT_MAX, 0, 0}}};
  for (const auto id : written) {
    if (applied[id].x1 > applied[id].x0 && applied[id].y1 > applied[id].y0) {
      auto& ext = camera_extents[model.images[id].camera];
      ext[0] = std::min(ext[0], applied[id].x0);
      ext[1] = std::min(ext[1], applied[id].y0);
      ext[2] = std::max(ext[2], applied[id].x1);
      ext[3] = std::max(ext[3], applied[id].y1);
    }
    pixels += applied[id].person_unmasked;
    changed += applied[id].person_unmasked > 0;
    movable_pixels += applied[id].movable_masked;
    movable_changed += applied[id].movable_masked > 0;
    for (const auto& mc : context.movable_candidates[id]) {
      ++movable_components;
      ++movable_reasons[mc.reason];
      if (mc.reason == "moving")
        ++movable_moving;
    }
    rig_pixels += applied[id].rig_masked;
    rig_changed += applied[id].rig_masked > 0;
    sky_pixels += applied[id].sky_cleared;
    sky_changed += applied[id].sky_cleared > 0;
    sky_edge_to_sky += applied[id].sky_edge_to_sky;
    sky_edge_to_static += applied[id].sky_edge_to_static;
    sky_edge_refined += (applied[id].sky_edge_to_sky > 0 || applied[id].sky_edge_to_static > 0);
    static_grid_px += context.photo_views[id].static_grid_px;
    weight_sum += context.photo_views[id].weight_sum;
    for (const auto& c : context.candidates[id]) {
      ++reasons[c.reason];
      Json row = {{"image_index", id},
                  {"name", scene.images[id].name},
                  {"area", c.area},
                  {"x", c.x},
                  {"y", c.y},
                  {"reason", c.reason}};
      if (c.located)
        row["place"] = {c.place.x(), c.place.y(), c.place.z()};
      if (c.seen) {
        row["seen"] = c.seen;
        row["flagged"] = c.flagged;
        row["ratio"] = double(c.flagged) / double(c.seen);
        row["span_seconds"] = c.span;
        row["total_seen_span_seconds"] = c.total_seen_span;
      }
      rows.push_back(std::move(row));
    }
  }
  Json exposure_ev = Json::array();
  Json blur_weights = Json::array();
  for (const auto id : written) {
    const double bw = double(context.photo_views[id].blur_weight);
    blur_weights.push_back({{"image_index", id}, {"blur_weight", bw}});
    if (context.photo_cal.calibrated && context.photo_cal.exposure_valid[id]) {
      const auto& wb = context.photo_cal.wb_gains[id];
      exposure_ev.push_back({{"image_index", id},
                             {"ev", context.photo_cal.exposure_ev[id]},
                             {"pixel_ev_shift", context.photo_cal.pixel_ev_shift[id]},
                             {"residual_ev", context.photo_cal.residual_ev[id]},
                             {"wb_gains", {wb[0], wb[1], wb[2]}},
                             {"blur_weight", bw}});
    }
  }
  const auto& pm = context.photo_cal.report;
  const double holdout_p50 =
      pm.contains("holdout") ? pm.at("holdout").value("lum_after_p50_ev", 0.0) : 0.0;
  const double new_clip_pct =
      100.0 * (pm.contains("homogenization") ? pm.at("homogenization").value("new_clip_rate", 0.0)
                                             : 0.0);
  const double mean_static_weight =
      static_grid_px > 0 ? weight_sum / double(static_grid_px) : 1.0;
  const size_t blur_attenuated =
      pm.contains("motion_blur") ? pm.at("motion_blur").value("attenuated_images", size_t(0)) : 0;
  (void)holdout_p50;
  (void)new_clip_pct;
  (void)blur_attenuated;
  Log("Static masks: unmasked " + std::to_string(pixels) + " person pixels (" +
      std::to_string(changed) + " images), moving vehicles masked " +
      std::to_string(movable_pixels) + " px (" + std::to_string(movable_moving) + "/" +
      std::to_string(movable_components) + " comps, " + std::to_string(movable_changed) +
      " images), rig masked " + std::to_string(rig_pixels) + " px (" +
      std::to_string(rig_changed) + " images, shares=[" +
      std::to_string(100.0 * context.rig_mask_share[0]) + "%, " +
      std::to_string(100.0 * context.rig_mask_share[1]) + "%]), sky " +
      std::string(context.keep_sky ? "kept" : "cleared (indoor)") + ", cleared " +
      std::to_string(sky_pixels) + " sky pixels (" + std::to_string(sky_changed) +
      " images), edge refined " + std::to_string(sky_edge_refined) + " images (+" +
      std::to_string(sky_edge_to_sky) + " sky, +" + std::to_string(sky_edge_to_static) +
      " static), photometric " +
      std::string(context.photo_cal.calibrated ? "calibrated" : "uncalibrated") +
      " (holdout_p50=" + std::to_string(holdout_p50) + " EV, new_clip=" +
      std::to_string(new_clip_pct) + "%, wb=" +
      std::string(context.photo_cal.wb_calibrated ? "calibrated" : "off") +
      ", mean_blur_w=" + std::to_string(mean_static_weight) + ", blur_atten=" +
      std::to_string(blur_attenuated) + ") in " +
      std::to_string(context.photo_seconds) + " s");
  Json photometric_report = context.photo_cal.report;
  photometric_report["diffuse_weights"] = {{"static_grid_pixels", static_grid_px},
                                           {"mean_static_weight", mean_static_weight}};
  photometric_report["seconds"] = context.photo_seconds;
  Json camera_extents_json = Json::array();
  for (int c = 0; c < 2; ++c)
    camera_extents_json.push_back(
        {camera_extents[c][0], camera_extents[c][1], camera_extents[c][2], camera_extents[c][3]});
  Log("Static masks timing: pass1=" + std::to_string(pass1_seconds) + "s, pass2=" +
      std::to_string(pass2_seconds) + "s, rig=" + std::to_string(rig_seconds) + "s, photo=" +
      std::to_string(photo_det_seconds) + "s, pass3=" + std::to_string(pass3_seconds) +
      "s, pass3_cpu(read=" + std::to_string(pass3_read_cpu_s) + "s, sky=" +
      std::to_string(pass3_sky_cpu_s) + "s, write=" + std::to_string(pass3_write_cpu_s) +
      "s), diffuse=" + std::to_string(diffuse_write_seconds) + "s");
  return {{"images", written.size()},
          {"images_changed", changed},
          {"components", rows.size()},
          {"unmasked_pixels", pixels},
          {"movable",
           {{"components", movable_components},
            {"moving_components", movable_moving},
            {"moving_images", movable_changed},
            {"masked_pixels", movable_pixels},
            {"reasons", movable_reasons}}},
          {"rig_occluder",
           {{"selected_frames", {context.rig_selected_frames[0], context.rig_selected_frames[1]}},
            {"mask_share", {context.rig_mask_share[0], context.rig_mask_share[1]}},
            {"masked_images", rig_changed},
            {"masked_pixels", rig_pixels}}},
          {"reasons", reasons},
          {"camera_nonzero_extents", std::move(camera_extents_json)},
          {"sky",
           {{"kept", context.keep_sky},
            {"images_with_raw_sky", raw_sky_images},
            {"images_with_open_sky", open_sky_images},
            {"surface_components", surface_sky_components},
            {"images_changed", sky_changed},
            {"cleared_pixels", sky_pixels},
            {"edge_refined_images", sky_edge_refined},
            {"edge_to_sky_pixels", sky_edge_to_sky},
            {"edge_to_static_pixels", sky_edge_to_static}}},
          {"photometric", std::move(photometric_report)},
          {"timing",
           {{"pass1_seconds", pass1_seconds},
            {"pass2_seconds", pass2_seconds},
            {"rig_seconds", rig_seconds},
            {"photometric_seconds", photo_det_seconds},
            {"movable_seconds", mov_seconds},
            {"pass3_seconds", pass3_seconds},
            {"diffuse_write_seconds", diffuse_write_seconds}}},
          {"nvjpeg",
           {{"gpu_decoded", nvjpeg_decoded},
            {"cpu_fallback_decoded", nvjpeg_cpu_fallback}}},
          {"rules", StaticMaskRules()},
          {"seconds", Seconds(started)},
          {"exposure_ev", exposure_ev},
          {"blur_weights", blur_weights},
          {"component_rows", rows}};
}
}  // namespace geosun
