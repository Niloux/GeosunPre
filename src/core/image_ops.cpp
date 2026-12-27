#include "core/image_ops.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace geosun {
namespace {

int MapIndex(int idx, int n, BorderMode mode) {
  if (idx >= 0 && idx < n)
    return idx;
  switch (mode) {
    case BorderMode::Constant:
      return -1;
    case BorderMode::Replicate:
      return std::clamp(idx, 0, n - 1);
    case BorderMode::Reflect101:
      if (n <= 1)
        return 0;
      while (idx < 0 || idx >= n) {
        if (idx < 0)
          idx = -idx;
        if (idx >= n)
          idx = 2 * (n - 1) - idx;
      }
      return idx;
  }
  return -1;
}

template <class T>
T Sample1ch(ImageView src, int y, int x, BorderMode mode, T constant_val) {
  const int sy = MapIndex(y, src.height, mode);
  if (sy < 0)
    return constant_val;
  const int sx = MapIndex(x, src.width, mode);
  if (sx < 0)
    return constant_val;
  return src.Row<T>(sy)[sx];
}

// 1D sliding extrema over an array with a virtual halo of [border, border_val].
template <class T, bool IsErode>
void Morph1DLine(const T* in, T* out, int n, int k, BorderMode mode, T border_val,
                 std::vector<int>& dq_idx, std::vector<T>& dq_val) {
  if (k <= 1) {
    if (n > 0)
      std::memcpy(out, in, size_t(n) * sizeof(T));
    return;
  }
  const int left = k / 2;
  const int right = k - 1 - left;
  auto op = [](T a, T b) -> T {
    if constexpr (IsErode)
      return a < b ? a : b;
    else
      return a > b ? a : b;
  };
  if (k <= 9 && n >= k) {
    auto eval_border = [&](int x) -> T {
      const int m0 = MapIndex(x - left, n, mode);
      T best = m0 < 0 ? border_val : in[m0];
      for (int d = -left + 1; d <= right; ++d) {
        const int m = MapIndex(x + d, n, mode);
        best = op(best, m < 0 ? border_val : in[m]);
      }
      return best;
    };
    for (int x = 0; x < left; ++x)
      out[x] = eval_border(x);
    const int interior_end = n - right;
    if (k == 3) {
      for (int x = left; x < interior_end; ++x)
        out[x] = op(op(in[x - 1], in[x]), in[x + 1]);
    } else if (k == 5) {
      for (int x = left; x < interior_end; ++x)
        out[x] = op(op(op(in[x - 2], in[x - 1]), op(in[x], in[x + 1])), in[x + 2]);
    } else {
      for (int x = left; x < interior_end; ++x) {
        T best = in[x - left];
        for (int d = -left + 1; d <= right; ++d)
          best = op(best, in[x + d]);
        out[x] = best;
      }
    }
    for (int x = interior_end; x < n; ++x)
      out[x] = eval_border(x);
    return;
  }

  dq_idx.clear();
  dq_val.clear();
  size_t head = 0;

  auto better = [](T a, T b) { return IsErode ? (a <= b) : (a >= b); };

  const int total = n + left + right;
  for (int step = 0; step < total; ++step) {
    const int src_x = step - left;
    const int mapped = MapIndex(src_x, n, mode);
    const T val = mapped < 0 ? border_val : in[mapped];

    while (dq_val.size() > head && better(val, dq_val.back())) {
      dq_val.pop_back();
      dq_idx.pop_back();
    }
    dq_idx.push_back(step);
    dq_val.push_back(val);

    if (dq_idx[head] <= step - k)
      ++head;

    const int out_x = step - left - right;
    if (out_x >= 0 && out_x < n)
      out[out_x] = dq_val[head];
  }
}

template <class T, bool IsErode>
Image MorphRectImpl(ImageView src, int kw, int kh, BorderMode border, T border_val) {
  const int w = src.width, h = src.height;
  Image horiz = Image::Create(w, h, 1, src.type, false);
  std::vector<int> dq_idx;
  std::vector<T> dq_val;
  if (kw > 9 || w < kw) {
    dq_idx.reserve(size_t(w) + size_t(kw));
    dq_val.reserve(size_t(w) + size_t(kw));
  }

  for (int y = 0; y < h; ++y)
    Morph1DLine<T, IsErode>(src.Row<T>(y), horiz.Row<T>(y), w, kw, border, border_val, dq_idx,
                            dq_val);

  if (kh == 1)
    return horiz;

  auto op = [](T a, T b) -> T {
    if constexpr (IsErode)
      return a < b ? a : b;
    else
      return a > b ? a : b;
  };
  Image out = Image::Create(w, h, 1, src.type, false);
  const int top = kh / 2;
  const int bottom = kh - 1 - top;

  // Row-major vertical pass avoids power-of-2 stride L1 cache set aliasing on w=1024 grids
  // while enabling full AVX2 auto-vectorization across x.
  if (kh <= 9) {
    for (int y = 0; y < h; ++y) {
      const T* rows[9];
      int n_rows = 0;
      bool has_const = false;
      for (int dy = -top; dy <= bottom; ++dy) {
        const int sy = MapIndex(y + dy, h, border);
        if (sy < 0)
          has_const = true;
        else
          rows[n_rows++] = horiz.Row<T>(sy);
      }
      T* dst = out.Row<T>(y);
      if (!has_const && n_rows == 3) {
        const T* r0 = rows[0];
        const T* r1 = rows[1];
        const T* r2 = rows[2];
        for (int x = 0; x < w; ++x)
          dst[x] = op(op(r0[x], r1[x]), r2[x]);
      } else if (!has_const && n_rows == 5) {
        const T* r0 = rows[0];
        const T* r1 = rows[1];
        const T* r2 = rows[2];
        const T* r3 = rows[3];
        const T* r4 = rows[4];
        for (int x = 0; x < w; ++x)
          dst[x] = op(op(op(r0[x], r1[x]), op(r2[x], r3[x])), r4[x]);
      } else if (n_rows == 0) {
        std::fill(dst, dst + w, border_val);
      } else {
        int start = 0;
        if (has_const) {
          const T* r0 = rows[0];
          for (int x = 0; x < w; ++x)
            dst[x] = op(border_val, r0[x]);
          start = 1;
        } else {
          std::memcpy(dst, rows[0], size_t(w) * sizeof(T));
          start = 1;
        }
        for (int r = start; r < n_rows; ++r) {
          const T* rr = rows[r];
          for (int x = 0; x < w; ++x)
            dst[x] = op(dst[x], rr[x]);
        }
      }
    }
    return out;
  }

  // Row-major van Herk / Gil-Werman block prefix-suffix for arbitrary kh > 9 (O(1) ops/pixel).
  const int total_v = h + kh - 1;
  std::vector<T> const_row(size_t(w), border_val);
  auto vrow = [&](int v) -> const T* {
    const int sy = MapIndex(v - top, h, border);
    return sy < 0 ? const_row.data() : horiz.Row<T>(sy);
  };
  std::vector<T> suffix(size_t(kh) * size_t(w));
  std::vector<T> prefix(static_cast<size_t>(w));
  for (int b0 = 0; b0 < h; b0 += kh) {
    const int b1 = std::min(total_v, b0 + kh);
    const int len = b1 - b0;
    std::memcpy(suffix.data() + size_t(len - 1) * size_t(w), vrow(b1 - 1), size_t(w) * sizeof(T));
    for (int j = len - 2; j >= 0; --j) {
      const T* cur = vrow(b0 + j);
      const T* nxt = suffix.data() + size_t(j + 1) * size_t(w);
      T* dst = suffix.data() + size_t(j) * size_t(w);
      for (int x = 0; x < w; ++x)
        dst[x] = op(cur[x], nxt[x]);
    }
    std::memcpy(out.Row<T>(b0), suffix.data(), size_t(w) * sizeof(T));
    const int next_start = b0 + kh;
    const int max_j = std::min(len - 1, h - 1 - b0);
    for (int j = 0; j < max_j; ++j) {
      const T* cur = vrow(next_start + j);
      if (j == 0) {
        std::memcpy(prefix.data(), cur, size_t(w) * sizeof(T));
      } else {
        for (int x = 0; x < w; ++x)
          prefix[size_t(x)] = op(prefix[size_t(x)], cur[x]);
      }
      const T* suf = suffix.data() + size_t(j + 1) * size_t(w);
      T* dst = out.Row<T>(b0 + 1 + j);
      for (int x = 0; x < w; ++x)
        dst[x] = op(suf[x], prefix[size_t(x)]);
    }
  }
  return out;
}

template <bool IsErode>
Image MorphEllipseU8(ImageView src, int kw, int kh, BorderMode border, uint8_t border_val) {
  const int w = src.width, h = src.height;
  const int cx = kw / 2, cy = kh / 2;
  const double inv_r2 = cy > 0 ? 1.0 / (double(cy) * double(cy)) : 0.0;

  // Group ellipse rows sharing the same horizontal half-width dx to run 1D sliding extrema once.
  struct SpanGroup {
    int dx = 0;
    std::vector<int> dy_offsets;  // dy - cy
  };
  std::vector<SpanGroup> groups;
  for (int dy = 0; dy < kh; ++dy) {
    const int off_y = dy - cy;
    const int dx = cy > 0
                       ? std::clamp(int(std::nearbyint(
                                        cx * std::sqrt(std::max(0.0, 1.0 - double(off_y) * off_y * inv_r2)))),
                                    0, cx)
                       : cx;
    auto it = std::find_if(groups.begin(), groups.end(),
                           [&](const SpanGroup& g) { return g.dx == dx; });
    if (it == groups.end()) {
      groups.push_back({dx, {off_y}});
    } else {
      it->dy_offsets.push_back(off_y);
    }
  }

  Image out = Image::Create(w, h, 1, PixelType::U8, false);
  std::fill(out.bytes.begin(), out.bytes.end(), IsErode ? uint8_t(255) : uint8_t(0));

  std::vector<uint8_t> horiz_row(static_cast<size_t>(w));
  std::vector<int> dq_idx;
  std::vector<uint8_t> dq_val;
  dq_idx.reserve(size_t(w) + size_t(kw));
  dq_val.reserve(size_t(w) + size_t(kw));

  const int min_ry = -cy;
  const int max_ry = h - 1 + (kh - 1 - cy);
  for (const auto& g : groups) {
    const int span_w = 2 * g.dx + 1;
    for (int ry = min_ry; ry <= max_ry; ++ry) {
      const int sy = MapIndex(ry, h, border);
      if (sy < 0) {
        std::fill(horiz_row.begin(), horiz_row.end(), border_val);
      } else if (span_w == 1) {
        std::memcpy(horiz_row.data(), src.Row<uint8_t>(sy), size_t(w));
      } else {
        Morph1DLine<uint8_t, IsErode>(src.Row<uint8_t>(sy), horiz_row.data(), w, span_w, border,
                                      border_val, dq_idx, dq_val);
      }
      for (int off_y : g.dy_offsets) {
        const int y = ry - off_y;
        if (y < 0 || y >= h)
          continue;
        uint8_t* dst = out.Row<uint8_t>(y);
        if constexpr (IsErode) {
          for (int x = 0; x < w; ++x)
            dst[x] = std::min(dst[x], horiz_row[size_t(x)]);
        } else {
          for (int x = 0; x < w; ++x)
            dst[x] = std::max(dst[x], horiz_row[size_t(x)]);
        }
      }
    }
  }
  return out;
}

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
      const double overlap = std::max(0.0, std::min(hi, double(s + 1)) - std::max(lo, double(s)));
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

AxisWeightTable BuildResizeAxisWeights(int src_n, int dst_n, ResizeMode mode) {
  if (mode == ResizeMode::Area && dst_n < src_n)
    return BuildAreaWeights(src_n, dst_n);
  return BuildLinearWeights(src_n, dst_n);
}

template <class SrcT, int Ch>
void ResizeHorizRow(const SrcT* srow, float* hrow, int dst_w, const AxisWeightTable& wx) {
  for (int x = 0; x < dst_w; ++x) {
    const auto& ax = wx.spans[size_t(x)];
    const float* w = wx.weights.data() + ax.offset;
    const SrcT* sp = srow + size_t(ax.start) * size_t(Ch);
    if constexpr (Ch == 1) {
      float acc = 0.0f;
      for (int k = 0; k < ax.count; ++k)
        acc += w[k] * float(sp[k]);
      hrow[x] = acc;
    } else {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
      for (int k = 0; k < ax.count; ++k) {
        const float wk = w[k];
        a0 += wk * float(sp[3 * k + 0]);
        a1 += wk * float(sp[3 * k + 1]);
        a2 += wk * float(sp[3 * k + 2]);
      }
      hrow[3 * x + 0] = a0;
      hrow[3 * x + 1] = a1;
      hrow[3 * x + 2] = a2;
    }
  }
}

template <class SrcT>
void BoxFilterHorizPass(ImageView src, int rx_l, int rx_r, BorderMode border, double* horiz) {
  const int w = src.width, h = src.height;
  auto read_clamped = [&](const SrcT* srow, int x) -> double {
    const int sx = MapIndex(x, w, border);
    return sx < 0 ? 0.0 : double(srow[sx]);
  };
  const int interior_begin = std::min(w, rx_l + 1);
  const int interior_end = std::max(interior_begin, w - rx_r);
  for (int y = 0; y < h; ++y) {
    const SrcT* srow = src.Row<SrcT>(y);
    double* hrow = horiz + size_t(y) * size_t(w);
    double sum = 0.0;
    for (int dx = -rx_l; dx <= rx_r; ++dx)
      sum += read_clamped(srow, dx);
    hrow[0] = sum;
    for (int x = 1; x < interior_begin; ++x) {
      sum += read_clamped(srow, x + rx_r) - read_clamped(srow, x - 1 - rx_l);
      hrow[x] = sum;
    }
    for (int x = interior_begin; x < interior_end; ++x) {
      sum += double(srow[x + rx_r]) - double(srow[x - 1 - rx_l]);
      hrow[x] = sum;
    }
    for (int x = interior_end; x < w; ++x) {
      sum += read_clamped(srow, x + rx_r) - read_clamped(srow, x - 1 - rx_l);
      hrow[x] = sum;
    }
  }
}

template <class T>
Image SeparableBoxFilter(ImageView src, int kw, int kh, bool normalize, BorderMode border,
                         PixelType out_type) {
  if (src.Empty() || src.channels != 1 || kw <= 0 || kh <= 0)
    throw std::runtime_error("Invalid input for BoxFilter");
  const int w = src.width, h = src.height;
  const int rx_l = kw / 2, rx_r = kw - 1 - rx_l;
  const int ry_t = kh / 2, ry_b = kh - 1 - ry_t;
  const double scale = normalize ? 1.0 / (double(kw) * double(kh)) : 1.0;

  std::vector<double> horiz(size_t(w) * size_t(h));
  switch (src.type) {
    case PixelType::U8:
      BoxFilterHorizPass<uint8_t>(src, rx_l, rx_r, border, horiz.data());
      break;
    case PixelType::U16:
      BoxFilterHorizPass<uint16_t>(src, rx_l, rx_r, border, horiz.data());
      break;
    case PixelType::F32:
      BoxFilterHorizPass<float>(src, rx_l, rx_r, border, horiz.data());
      break;
    case PixelType::F64:
      BoxFilterHorizPass<double>(src, rx_l, rx_r, border, horiz.data());
      break;
  }

  Image out = Image::Create(w, h, 1, out_type, false);
  std::vector<double> col_acc(size_t(w), 0.0);
  for (int dy = -ry_t; dy <= ry_b; ++dy) {
    const int sy = MapIndex(dy, h, border);
    if (sy < 0)
      continue;
    const double* hrow = horiz.data() + size_t(sy) * size_t(w);
    for (int x = 0; x < w; ++x)
      col_acc[size_t(x)] += hrow[x];
  }

  auto write_row = [&](int y) {
    T* dst = out.Row<T>(y);
    for (int x = 0; x < w; ++x)
      dst[x] = static_cast<T>(col_acc[size_t(x)] * scale);
  };
  write_row(0);
  for (int y = 1; y < h; ++y) {
    const int sy_add = MapIndex(y + ry_b, h, border);
    const int sy_sub = MapIndex(y - 1 - ry_t, h, border);
    const double* r_add = sy_add >= 0 ? (horiz.data() + size_t(sy_add) * size_t(w)) : nullptr;
    const double* r_sub = sy_sub >= 0 ? (horiz.data() + size_t(sy_sub) * size_t(w)) : nullptr;
    T* dst = out.Row<T>(y);
    if (r_add && r_sub) {
      for (int x = 0; x < w; ++x) {
        const double v = col_acc[size_t(x)] + (r_add[x] - r_sub[x]);
        col_acc[size_t(x)] = v;
        dst[x] = static_cast<T>(v * scale);
      }
    } else if (r_add) {
      for (int x = 0; x < w; ++x) {
        const double v = col_acc[size_t(x)] + r_add[x];
        col_acc[size_t(x)] = v;
        dst[x] = static_cast<T>(v * scale);
      }
    } else if (r_sub) {
      for (int x = 0; x < w; ++x) {
        const double v = col_acc[size_t(x)] - r_sub[x];
        col_acc[size_t(x)] = v;
        dst[x] = static_cast<T>(v * scale);
      }
    } else {
      for (int x = 0; x < w; ++x)
        dst[x] = static_cast<T>(col_acc[size_t(x)] * scale);
    }
  }
  return out;
}

std::vector<double> BuildGaussianKernel1D(int ksize, double sigma) {
  if (sigma <= 0.0)
    sigma = 0.3 * ((ksize - 1) * 0.5 - 1.0) + 0.8;
  const int r = ksize / 2;
  std::vector<double> k(static_cast<size_t>(ksize));
  const double inv_2s2 = 1.0 / (2.0 * sigma * sigma);
  double sum = 0.0;
  for (int i = 0; i < ksize; ++i) {
    const double d = double(i - r);
    k[size_t(i)] = std::exp(-d * d * inv_2s2);
    sum += k[size_t(i)];
  }
  for (double& v : k)
    v /= sum;
  return k;
}

void DistanceTransform1D(const float* f, int n, float* d, std::vector<int>& v, std::vector<float>& z) {
  constexpr float kInf = 1e18f;
  v.clear();
  z.clear();
  for (int q = 0; q < n; ++q) {
    if (f[q] >= kInf * 0.5f)
      continue;
    if (v.empty()) {
      v.push_back(q);
      z.push_back(-kInf);
      z.push_back(kInf);
      continue;
    }
    for (;;) {
      const int r = v.back();
      const float s =
          ((f[q] + float(q) * float(q)) - (f[r] + float(r) * float(r))) / (2.0f * float(q - r));
      if (s <= z[v.size() - 1]) {
        v.pop_back();
        z.pop_back();
        if (v.empty()) {
          v.push_back(q);
          z.clear();
          z.push_back(-kInf);
          z.push_back(kInf);
          break;
        }
      } else {
        v.push_back(q);
        z.back() = s;
        z.push_back(kInf);
        break;
      }
    }
  }
  if (v.empty()) {
    std::fill(d, d + n, kInf);
    return;
  }
  size_t k = 0;
  for (int q = 0; q < n; ++q) {
    while (z[k + 1] < float(q))
      ++k;
    const float diff = float(q - v[k]);
    d[q] = diff * diff + f[v[k]];
  }
}

}  // namespace

size_t CountNonZero(ImageView src) {
  if (src.Empty())
    return 0;
  if (src.channels != 1 || src.type != PixelType::U8)
    throw std::runtime_error("CountNonZero requires 1-channel U8 image");
  const size_t n = src.Pixels();
  const uint8_t* p = src.TypedData<uint8_t>();
  size_t count = 0;
  for (size_t i = 0; i < n; ++i)
    count += p[i] != 0;
  return count;
}

Rect BoundingRect(ImageView src) {
  if (src.Empty())
    return {};
  if (src.channels != 1 || src.type != PixelType::U8)
    throw std::runtime_error("BoundingRect requires 1-channel U8 image");
  int x0 = src.width, y0 = src.height, x1 = -1, y1 = -1;
  for (int y = 0; y < src.height; ++y) {
    const uint8_t* row = src.Row<uint8_t>(y);
    for (int x = 0; x < src.width; ++x)
      if (row[x] != 0) {
        x0 = std::min(x0, x);
        y0 = std::min(y0, y);
        x1 = std::max(x1, x);
        y1 = std::max(y1, y);
      }
  }
  if (x1 < x0)
    return {};
  return {x0, y0, x1 - x0 + 1, y1 - y0 + 1};
}

std::vector<Point2i> FindNonZero(ImageView src) {
  std::vector<Point2i> out;
  if (src.Empty())
    return out;
  if (src.channels != 1 || src.type != PixelType::U8)
    throw std::runtime_error("FindNonZero requires 1-channel U8 image");
  for (int y = 0; y < src.height; ++y) {
    const uint8_t* row = src.Row<uint8_t>(y);
    for (int x = 0; x < src.width; ++x)
      if (row[x] != 0)
        out.push_back({x, y});
  }
  return out;
}

Image Crop(ImageView src, const Rect& roi) {
  if (roi.Empty() || roi.x < 0 || roi.y < 0 || roi.x + roi.width > src.width ||
      roi.y + roi.height > src.height)
    throw std::runtime_error("Crop ROI out of bounds");
  Image out = Image::Create(roi.width, roi.height, src.channels, src.type, false);
  const size_t elem = size_t(src.channels) * PixelTypeBytes(src.type);
  const size_t copy_bytes = size_t(roi.width) * elem;
  const size_t src_stride = src.RowBytes();
  const auto* base = static_cast<const uint8_t*>(src.data);
  for (int y = 0; y < roi.height; ++y) {
    const uint8_t* sp = base + size_t(roi.y + y) * src_stride + size_t(roi.x) * elem;
    std::memcpy(out.bytes.data() + size_t(y) * copy_bytes, sp, copy_bytes);
  }
  return out;
}

Image CopyMakeBorder(ImageView src, int top, int bottom, int left, int right, BorderMode mode,
                     double constant_value) {
  if (src.Empty() || src.channels != 1 || top < 0 || bottom < 0 || left < 0 || right < 0)
    throw std::runtime_error("Invalid CopyMakeBorder arguments");
  const int dw = src.width + left + right;
  const int dh = src.height + top + bottom;
  Image out = Image::Create(dw, dh, 1, src.type, false);
  auto run = [&](auto dummy) {
    using T = decltype(dummy);
    const T cval = static_cast<T>(constant_value);
    for (int y = 0; y < dh; ++y) {
      T* dst = out.Row<T>(y);
      for (int x = 0; x < dw; ++x)
        dst[x] = Sample1ch<T>(src, y - top, x - left, mode, cval);
    }
  };
  switch (src.type) {
    case PixelType::U8:
      run(uint8_t{});
      break;
    case PixelType::U16:
      run(uint16_t{});
      break;
    case PixelType::F32:
      run(float{});
      break;
    case PixelType::F64:
      run(double{});
      break;
  }
  return out;
}

std::vector<uint8_t> ReduceMaxCols(ImageView src) {
  if (src.Empty() || src.channels != 1 || src.type != PixelType::U8)
    throw std::runtime_error("ReduceMaxCols requires 1-channel U8 image");
  std::vector<uint8_t> out(size_t(src.width), 0);
  for (int y = 0; y < src.height; ++y) {
    const uint8_t* row = src.Row<uint8_t>(y);
    for (int x = 0; x < src.width; ++x)
      out[size_t(x)] = std::max(out[size_t(x)], row[x]);
  }
  return out;
}

std::vector<uint8_t> ReduceMaxRows(ImageView src) {
  if (src.Empty() || src.channels != 1 || src.type != PixelType::U8)
    throw std::runtime_error("ReduceMaxRows requires 1-channel U8 image");
  std::vector<uint8_t> out(size_t(src.height), 0);
  for (int y = 0; y < src.height; ++y) {
    const uint8_t* row = src.Row<uint8_t>(y);
    uint8_t m = 0;
    for (int x = 0; x < src.width; ++x)
      m = std::max(m, row[x]);
    out[size_t(y)] = m;
  }
  return out;
}

void SwapRedBlueInPlace(Image& img) {
  if (img.Empty())
    return;
  if (img.channels != 3 || img.type != PixelType::U8)
    throw std::runtime_error("SwapRedBlueInPlace requires 3-channel U8 image");
  uint8_t* p = img.Data<uint8_t>();
  const size_t n = img.Pixels();
  for (size_t i = 0; i < n; ++i)
    std::swap(p[3 * i], p[3 * i + 2]);
}

Image SwapRedBlue(ImageView src) {
  if (src.Empty())
    return {};
  if (src.channels != 3 || src.type != PixelType::U8)
    throw std::runtime_error("SwapRedBlue requires 3-channel U8 image");
  Image out = Image::Create(src.width, src.height, 3, PixelType::U8, false);
  const uint8_t* sp = src.TypedData<uint8_t>();
  uint8_t* dp = out.Data<uint8_t>();
  const size_t n = src.Pixels();
  for (size_t i = 0; i < n; ++i) {
    dp[3 * i] = sp[3 * i + 2];
    dp[3 * i + 1] = sp[3 * i + 1];
    dp[3 * i + 2] = sp[3 * i];
  }
  return out;
}

Image BgrToGray(ImageView src) {
  if (src.Empty())
    return {};
  if (src.channels != 3 || src.type != PixelType::U8)
    throw std::runtime_error("BgrToGray requires 3-channel U8 image");
  Image out = Image::Create(src.width, src.height, 1, PixelType::U8, false);
  const uint8_t* sp = src.TypedData<uint8_t>();
  uint8_t* dp = out.Data<uint8_t>();
  const size_t n = src.Pixels();
  for (size_t i = 0; i < n; ++i) {
    const uint32_t b = sp[3 * i], g = sp[3 * i + 1], r = sp[3 * i + 2];
    dp[i] = uint8_t((b * 1868u + g * 9617u + r * 4899u + 8192u) >> 14);
  }
  return out;
}

Image Resize(ImageView src, int dst_w, int dst_h, ResizeMode mode) {
  if (src.Empty() || dst_w <= 0 || dst_h <= 0)
    throw std::runtime_error("Invalid Resize dimensions");
  if (src.type != PixelType::U8 && src.type != PixelType::F32)
    throw std::runtime_error("Resize supports U8 and F32 images only");
  if (src.channels != 1 && src.channels != 3)
    throw std::runtime_error("Resize supports 1 or 3 channels only");

  Image out = Image::Create(dst_w, dst_h, src.channels, src.type, false);
  if (dst_w == src.width && dst_h == src.height) {
    std::memcpy(out.bytes.data(), src.data, out.bytes.size());
    return out;
  }

  if (mode == ResizeMode::Nearest) {
    const double sx_scale = double(src.width) / double(dst_w);
    const double sy_scale = double(src.height) / double(dst_h);
    std::vector<int> sx_map(static_cast<size_t>(dst_w));
    for (int x = 0; x < dst_w; ++x)
      sx_map[size_t(x)] = std::min(int(std::floor(x * sx_scale)), src.width - 1);
    const int ch = src.channels;
    for (int y = 0; y < dst_h; ++y) {
      const int sy = std::min(int(std::floor(y * sy_scale)), src.height - 1);
      if (src.type == PixelType::U8) {
        const uint8_t* srow = src.Row<uint8_t>(sy);
        uint8_t* drow = out.Row<uint8_t>(y);
        for (int x = 0; x < dst_w; ++x) {
          const int sx = sx_map[size_t(x)];
          for (int c = 0; c < ch; ++c)
            drow[x * ch + c] = srow[sx * ch + c];
        }
      } else {
        const float* srow = src.Row<float>(sy);
        float* drow = out.Row<float>(y);
        for (int x = 0; x < dst_w; ++x) {
          const int sx = sx_map[size_t(x)];
          for (int c = 0; c < ch; ++c)
            drow[x * ch + c] = srow[sx * ch + c];
        }
      }
    }
    return out;
  }

  const auto wx = BuildResizeAxisWeights(src.width, dst_w, mode);
  const auto wy = BuildResizeAxisWeights(src.height, dst_h, mode);
  const int ch = src.channels;
  const size_t dst_stride = size_t(dst_w) * size_t(ch);
  int max_y_count = 1;
  for (int y = 0; y < dst_h; ++y)
    max_y_count = std::max(max_y_count, wy.spans[size_t(y)].count);
  // Sliding horizontal-row ring buffer keeps working set in L1/L2 cache (~50-100 KB vs ~43 MB).
  const int ring_rows = max_y_count + 1;
  std::vector<float> ring(size_t(ring_rows) * dst_stride);
  std::vector<int> ring_sy(static_cast<size_t>(ring_rows), -1);
  auto ensure_row = [&](int sy) -> const float* {
    const int slot = sy % ring_rows;
    float* hrow = ring.data() + size_t(slot) * dst_stride;
    if (ring_sy[size_t(slot)] != sy) {
      if (src.type == PixelType::U8) {
        if (ch == 1)
          ResizeHorizRow<uint8_t, 1>(src.Row<uint8_t>(sy), hrow, dst_w, wx);
        else
          ResizeHorizRow<uint8_t, 3>(src.Row<uint8_t>(sy), hrow, dst_w, wx);
      } else {
        if (ch == 1)
          ResizeHorizRow<float, 1>(src.Row<float>(sy), hrow, dst_w, wx);
        else
          ResizeHorizRow<float, 3>(src.Row<float>(sy), hrow, dst_w, wx);
      }
      ring_sy[size_t(slot)] = sy;
    }
    return hrow;
  };

  std::vector<float> row_acc(src.type == PixelType::U8 ? dst_stride : 0);
  for (int y = 0; y < dst_h; ++y) {
    const auto& ay = wy.spans[size_t(y)];
    const float* w = wy.weights.data() + ay.offset;
    float* acc_ptr = src.type == PixelType::U8 ? row_acc.data() : out.Row<float>(y);
    const float w0 = w[0];
    const float* hr0 = ensure_row(ay.start);
    for (size_t i = 0; i < dst_stride; ++i)
      acc_ptr[i] = w0 * hr0[i];
    for (int k = 1; k < ay.count; ++k) {
      const float wk = w[k];
      const float* hr = ensure_row(ay.start + k);
      for (size_t i = 0; i < dst_stride; ++i)
        acc_ptr[i] += wk * hr[i];
    }
    if (src.type == PixelType::U8) {
      uint8_t* drow = out.Row<uint8_t>(y);
      for (size_t i = 0; i < dst_stride; ++i)
        drow[i] = uint8_t(std::clamp(int(acc_ptr[i] + 0.5f), 0, 255));
    }
  }
  return out;
}

void ResizeDualAreaRgbU8(ImageView src, int w1, int h1, int w2, int h2, Image& out1, Image& out2) {
  if (src.Empty() || src.type != PixelType::U8 || src.channels != 3 || w1 <= 0 || h1 <= 0 ||
      w2 <= 0 || h2 <= 0)
    throw std::runtime_error("Invalid ResizeDualAreaRgbU8 arguments");
  if (w1 >= src.width || h1 >= src.height || w2 >= src.width || h2 >= src.height) {
    out1 = Resize(src, w1, h1, ResizeMode::Area);
    out2 = Resize(src, w2, h2, ResizeMode::Area);
    return;
  }
  out1 = Image::Create(w1, h1, 3, PixelType::U8, false);
  out2 = Image::Create(w2, h2, 3, PixelType::U8, false);
  const auto wx1 = BuildAreaWeights(src.width, w1);
  const auto wy1 = BuildAreaWeights(src.height, h1);
  const auto wx2 = BuildAreaWeights(src.width, w2);
  const auto wy2 = BuildAreaWeights(src.height, h2);
  const size_t stride1 = size_t(w1) * 3;
  const size_t stride2 = size_t(w2) * 3;
  std::vector<float> hrow1(stride1), hrow2(stride2);
  std::vector<float> acc1a(stride1, 0.0f), acc1b(stride1, 0.0f);
  std::vector<float> acc2a(stride2, 0.0f), acc2b(stride2, 0.0f);

  // Two-slot active-row accumulator per target (for downsampling, any source row sy overlaps at
  // most 2 output rows). Reading each 12MP source row once keeps it L1-resident across both passes.
  struct TargetState {
    Image& out;
    const AxisWeightTable& wx;
    const AxisWeightTable& wy;
    size_t stride;
    std::vector<float>& hrow;
    std::array<std::vector<float>*, 2> acc;
    std::array<int, 2> active_y{-1, -1};
    int next_y = 0;

    void ConsumeSourceRow(const uint8_t* srow, int sy) {
      ResizeHorizRow<uint8_t, 3>(srow, hrow.data(), out.width, wx);
      while (next_y < out.height && wy.spans[size_t(next_y)].start <= sy) {
        const int slot = (active_y[0] < 0) ? 0 : 1;
        active_y[size_t(slot)] = next_y;
        std::fill(acc[size_t(slot)]->begin(), acc[size_t(slot)]->end(), 0.0f);
        ++next_y;
      }
      for (int slot = 0; slot < 2; ++slot) {
        const int dy = active_y[size_t(slot)];
        if (dy < 0)
          continue;
        const auto& ay = wy.spans[size_t(dy)];
        const int k = sy - ay.start;
        if (k < 0 || k >= ay.count)
          continue;
        const float wk = wy.weights[size_t(ay.offset + k)];
        float* ap = acc[size_t(slot)]->data();
        const float* hp = hrow.data();
        if (k == 0) {
          for (size_t i = 0; i < stride; ++i)
            ap[i] = wk * hp[i];
        } else {
          for (size_t i = 0; i < stride; ++i)
            ap[i] += wk * hp[i];
        }
        if (k + 1 == ay.count) {
          uint8_t* drow = out.Row<uint8_t>(dy);
          for (size_t i = 0; i < stride; ++i)
            drow[i] = uint8_t(std::clamp(int(ap[i] + 0.5f), 0, 255));
          active_y[size_t(slot)] = -1;
        }
      }
    }
  };
  TargetState t1{out1, wx1, wy1, stride1, hrow1, {&acc1a, &acc1b}};
  TargetState t2{out2, wx2, wy2, stride2, hrow2, {&acc2a, &acc2b}};
  for (int sy = 0; sy < src.height; ++sy) {
    const uint8_t* srow = src.Row<uint8_t>(sy);
    t1.ConsumeSourceRow(srow, sy);
    t2.ConsumeSourceRow(srow, sy);
  }
}

SquareInputTransform PlanSquareInputTransform(int width, int height, int target_size,
                                              double max_direct_aspect) {
  if (width <= 0 || height <= 0 || target_size <= 0 ||
      !std::isfinite(max_direct_aspect) || max_direct_aspect < 1.0)
    throw std::runtime_error("Invalid PlanSquareInputTransform arguments");

  const int long_side = std::max(width, height);
  const int short_side = std::min(width, height);
  const double aspect = double(long_side) / double(std::max(1, short_side));
  if (aspect <= max_direct_aspect)
    return {target_size, 0, 0, target_size, target_size, false};

  const double scale = double(target_size) / double(long_side);
  const int cw = std::clamp(int(std::lround(double(width) * scale)), 1, target_size);
  const int ch = std::clamp(int(std::lround(double(height) * scale)), 1, target_size);
  return {target_size, (target_size - cw) / 2, (target_size - ch) / 2, cw, ch, true};
}

Image PrepareSquareModelInput(ImageView rgb, int target_size,
                              SquareInputTransform& out_transform,
                              double max_direct_aspect) {
  if (rgb.Empty() || rgb.type != PixelType::U8 || rgb.channels != 3 || target_size <= 0 ||
      !std::isfinite(max_direct_aspect) || max_direct_aspect < 1.0)
    throw std::runtime_error("Invalid PrepareSquareModelInput arguments");

  out_transform = PlanSquareInputTransform(rgb.width, rgb.height, target_size, max_direct_aspect);
  if (!out_transform.letterboxed)
    return Resize(rgb, target_size, target_size, ResizeMode::Area);

  const int cw = out_transform.content_w;
  const int ch = out_transform.content_h;
  const int px = out_transform.pad_x;
  const int py = out_transform.pad_y;

  const Image resized = Resize(rgb, cw, ch, ResizeMode::Area);
  Image canvas = Image::Create(target_size, target_size, 3, PixelType::U8, false);
  std::memset(canvas.bytes.data(), 128, canvas.bytes.size());
  const size_t row_bytes = size_t(cw) * 3;
  for (int y = 0; y < ch; ++y)
    std::memcpy(canvas.Row<uint8_t>(py + y) + size_t(px) * 3, resized.Row<uint8_t>(y), row_bytes);
  return canvas;
}

Image Erode(ImageView src, int kw, int kh, MorphShape shape, BorderMode border, double border_val) {
  if (src.Empty() || src.channels != 1 || kw <= 0 || kh <= 0)
    throw std::runtime_error("Invalid Erode arguments");
  if (src.type == PixelType::F32) {
    if (shape != MorphShape::Rect)
      throw std::runtime_error("F32 Erode supports Rect only");
    return MorphRectImpl<float, true>(src, kw, kh, border, float(border_val));
  }
  if (src.type != PixelType::U8)
    throw std::runtime_error("Erode supports U8 and F32 only");
  const uint8_t b = uint8_t(std::clamp(int(std::llround(border_val)), 0, 255));
  if (shape == MorphShape::Rect)
    return MorphRectImpl<uint8_t, true>(src, kw, kh, border, b);
  return MorphEllipseU8<true>(src, kw, kh, border, b);
}

Image Dilate(ImageView src, int kw, int kh, MorphShape shape, BorderMode border, double border_val) {
  if (src.Empty() || src.channels != 1 || kw <= 0 || kh <= 0)
    throw std::runtime_error("Invalid Dilate arguments");
  if (src.type == PixelType::F32) {
    if (shape != MorphShape::Rect)
      throw std::runtime_error("F32 Dilate supports Rect only");
    return MorphRectImpl<float, false>(src, kw, kh, border, float(border_val));
  }
  if (src.type != PixelType::U8)
    throw std::runtime_error("Dilate supports U8 and F32 only");
  const uint8_t b = uint8_t(std::clamp(int(std::llround(border_val)), 0, 255));
  if (shape == MorphShape::Rect)
    return MorphRectImpl<uint8_t, false>(src, kw, kh, border, b);
  return MorphEllipseU8<false>(src, kw, kh, border, b);
}

Image MorphClose(ImageView src, int kw, int kh, MorphShape shape, BorderMode border,
                 double border_val) {
  if (border == BorderMode::Constant) {
    const Image dilated = Dilate(src, kw, kh, shape, BorderMode::Constant, 0.0);
    return Erode(dilated, kw, kh, shape, BorderMode::Constant, 255.0);
  }
  const Image dilated = Dilate(src, kw, kh, shape, border, border_val);
  return Erode(dilated, kw, kh, shape, border, border_val);
}

ConnectedComponents ConnectedComponentsWithStats(ImageView src, int connectivity) {
  if (src.Empty() || src.channels != 1 || src.type != PixelType::U8)
    throw std::runtime_error("ConnectedComponentsWithStats requires 1-channel U8 image");
  if (connectivity != 4 && connectivity != 8)
    throw std::runtime_error("Connectivity must be 4 or 8");

  const int w = src.width, h = src.height;
  ConnectedComponents result;
  result.width = w;
  result.height = h;
  result.labels.assign(size_t(w) * size_t(h), 0);

  std::vector<int32_t> parent{0};
  auto find_root = [&](int32_t x) {
    while (parent[size_t(x)] != x) {
      parent[size_t(x)] = parent[size_t(parent[size_t(x)])];
      x = parent[size_t(x)];
    }
    return x;
  };
  auto unite = [&](int32_t a, int32_t b) {
    a = find_root(a);
    b = find_root(b);
    if (a == b)
      return a;
    if (b < a)
      std::swap(a, b);
    parent[size_t(b)] = a;
    return a;
  };

  for (int y = 0; y < h; ++y) {
    const uint8_t* row = src.Row<uint8_t>(y);
    int32_t* lrow = result.labels.data() + size_t(y) * size_t(w);
    const int32_t* prev = y > 0 ? (result.labels.data() + size_t(y - 1) * size_t(w)) : nullptr;
    for (int x = 0; x < w; ++x) {
      if (row[x] == 0)
        continue;
      int32_t best = 0;
      auto consider = [&](int32_t lbl) {
        if (lbl == 0)
          return;
        best = (best == 0) ? find_root(lbl) : unite(best, lbl);
      };
      if (x > 0)
        consider(lrow[x - 1]);
      if (prev) {
        consider(prev[x]);
        if (connectivity == 8) {
          if (x > 0)
            consider(prev[x - 1]);
          if (x + 1 < w)
            consider(prev[x + 1]);
        }
      }
      if (best == 0) {
        best = int32_t(parent.size());
        parent.push_back(best);
      }
      lrow[x] = best;
    }
  }

  std::vector<int32_t> remap(parent.size(), -1);
  remap[0] = 0;
  int next_id = 1;
  for (int32_t& lbl : result.labels) {
    if (lbl == 0)
      continue;
    const int32_t r = find_root(lbl);
    if (remap[size_t(r)] < 0)
      remap[size_t(r)] = next_id++;
    lbl = remap[size_t(r)];
  }

  result.count = next_id;
  result.stats.assign(size_t(next_id), {w, h, 0, 0, 0, 0.0, 0.0});
  std::vector<int> max_x(size_t(next_id), -1), max_y(size_t(next_id), -1);
  std::vector<double> sum_x(size_t(next_id), 0.0), sum_y(size_t(next_id), 0.0);
  for (int y = 0; y < h; ++y) {
    const int32_t* lrow = result.labels.data() + size_t(y) * size_t(w);
    for (int x = 0; x < w; ++x) {
      const int32_t lbl = lrow[x];
      auto& st = result.stats[size_t(lbl)];
      ++st.area;
      st.left = std::min(st.left, x);
      st.top = std::min(st.top, y);
      max_x[size_t(lbl)] = std::max(max_x[size_t(lbl)], x);
      max_y[size_t(lbl)] = std::max(max_y[size_t(lbl)], y);
      sum_x[size_t(lbl)] += double(x);
      sum_y[size_t(lbl)] += double(y);
    }
  }
  for (int id = 0; id < next_id; ++id) {
    auto& st = result.stats[size_t(id)];
    if (st.area == 0) {
      st = {0, 0, 0, 0, 0, 0.0, 0.0};
    } else {
      st.width = max_x[size_t(id)] - st.left + 1;
      st.height = max_y[size_t(id)] - st.top + 1;
      st.cx = sum_x[size_t(id)] / double(st.area);
      st.cy = sum_y[size_t(id)] / double(st.area);
    }
  }
  return result;
}

Image BoxFilterF32(ImageView src, int kw, int kh, bool normalize, BorderMode border) {
  return SeparableBoxFilter<float>(src, kw, kh, normalize, border, PixelType::F32);
}

Image BoxFilterF64(ImageView src, int kw, int kh, bool normalize, BorderMode border) {
  return SeparableBoxFilter<double>(src, kw, kh, normalize, border, PixelType::F64);
}

Image GaussianBlurF32(ImageView src, int kw, int kh, double sigma, BorderMode border) {
  if (src.Empty() || src.type != PixelType::F32 || (src.channels != 1 && src.channels != 3) ||
      kw <= 0 || kh <= 0)
    throw std::runtime_error("Invalid GaussianBlurF32 arguments");
  const auto kx = BuildGaussianKernel1D(kw, sigma);
  const auto ky = BuildGaussianKernel1D(kh, sigma);
  const int rx = kw / 2, ry = kh / 2;
  const int w = src.width, h = src.height, ch = src.channels;

  std::vector<double> horiz(size_t(w) * size_t(h) * size_t(ch), 0.0);
  for (int y = 0; y < h; ++y) {
    const float* srow = src.Row<float>(y);
    double* hrow = horiz.data() + size_t(y) * size_t(w) * size_t(ch);
    for (int x = 0; x < w; ++x) {
      double acc[3]{};
      for (int i = 0; i < kw; ++i) {
        const int sx = MapIndex(x + i - rx, w, border);
        if (sx < 0)
          continue;
        for (int c = 0; c < ch; ++c)
          acc[c] += kx[size_t(i)] * double(srow[sx * ch + c]);
      }
      for (int c = 0; c < ch; ++c)
        hrow[x * ch + c] = acc[c];
    }
  }

  Image out = Image::Create(w, h, ch, PixelType::F32, false);
  for (int y = 0; y < h; ++y) {
    float* drow = out.Row<float>(y);
    for (int x = 0; x < w; ++x) {
      double acc[3]{};
      for (int j = 0; j < kh; ++j) {
        const int sy = MapIndex(y + j - ry, h, border);
        if (sy < 0)
          continue;
        const double* hrow = horiz.data() + size_t(sy) * size_t(w) * size_t(ch);
        for (int c = 0; c < ch; ++c)
          acc[c] += ky[size_t(j)] * hrow[x * ch + c];
      }
      for (int c = 0; c < ch; ++c)
        drow[x * ch + c] = float(acc[c]);
    }
  }
  return out;
}

void Sobel3x3F32(ImageView src, Image& gx, Image& gy) {
  if (src.Empty() || src.channels != 1 || src.type != PixelType::F32)
    throw std::runtime_error("Sobel3x3F32 requires 1-channel F32 image");
  const int w = src.width, h = src.height;
  gx = Image::Create(w, h, 1, PixelType::F32, false);
  gy = Image::Create(w, h, 1, PixelType::F32, false);
  auto at = [&](int y, int x) -> float {
    const int sy = MapIndex(y, h, BorderMode::Reflect101);
    const int sx = MapIndex(x, w, BorderMode::Reflect101);
    return src.Row<float>(sy)[sx];
  };
  for (int y = 0; y < h; ++y) {
    float* dx = gx.Row<float>(y);
    float* dy = gy.Row<float>(y);
    for (int x = 0; x < w; ++x) {
      const float tl = at(y - 1, x - 1), tc = at(y - 1, x), tr = at(y - 1, x + 1);
      const float ml = at(y, x - 1), mr = at(y, x + 1);
      const float bl = at(y + 1, x - 1), bc = at(y + 1, x), br = at(y + 1, x + 1);
      dx[x] = (tr - tl) + 2.0f * (mr - ml) + (br - bl);
      dy[x] = (bl - tl) + 2.0f * (bc - tc) + (br - tr);
    }
  }
}

Image MagnitudeF32(ImageView gx, ImageView gy) {
  if (gx.Empty() || gx.width != gy.width || gx.height != gy.height || gx.channels != 1 ||
      gy.channels != 1 || gx.type != PixelType::F32 || gy.type != PixelType::F32)
    throw std::runtime_error("MagnitudeF32 requires matching 1-channel F32 images");
  Image out = Image::Create(gx.width, gx.height, 1, PixelType::F32, false);
  const float* ax = gx.TypedData<float>();
  const float* ay = gy.TypedData<float>();
  float* dst = out.Data<float>();
  const size_t n = gx.Pixels();
  for (size_t i = 0; i < n; ++i)
    dst[i] = std::hypot(ax[i], ay[i]);
  return out;
}

Image DistanceTransformL2(ImageView src) {
  if (src.Empty() || src.channels != 1 || src.type != PixelType::U8)
    throw std::runtime_error("DistanceTransformL2 requires 1-channel U8 image");
  const int w = src.width, h = src.height;
  constexpr float kInf = 1e18f;
  std::vector<float> tmp(size_t(w) * size_t(h));
  for (int y = 0; y < h; ++y) {
    const uint8_t* row = src.Row<uint8_t>(y);
    float* trow = tmp.data() + size_t(y) * size_t(w);
    for (int x = 0; x < w; ++x)
      trow[x] = row[x] == 0 ? 0.0f : kInf;
  }

  std::vector<int> v;
  std::vector<float> z;
  std::vector<float> col_in(static_cast<size_t>(h));
  std::vector<float> col_out(static_cast<size_t>(h));
  v.reserve(size_t(std::max(w, h)) + 1);
  z.reserve(size_t(std::max(w, h)) + 2);
  for (int x = 0; x < w; ++x) {
    for (int y = 0; y < h; ++y)
      col_in[size_t(y)] = tmp[size_t(y) * size_t(w) + size_t(x)];
    DistanceTransform1D(col_in.data(), h, col_out.data(), v, z);
    for (int y = 0; y < h; ++y)
      tmp[size_t(y) * size_t(w) + size_t(x)] = col_out[size_t(y)];
  }

  Image out = Image::Create(w, h, 1, PixelType::F32, false);
  std::vector<float> row_out(static_cast<size_t>(w));
  for (int y = 0; y < h; ++y) {
    DistanceTransform1D(tmp.data() + size_t(y) * size_t(w), w, row_out.data(), v, z);
    float* dst = out.Row<float>(y);
    for (int x = 0; x < w; ++x)
      dst[x] = std::sqrt(row_out[size_t(x)]);
  }
  return out;
}

}  // namespace geosun
