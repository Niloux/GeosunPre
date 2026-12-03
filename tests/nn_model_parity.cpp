#include "core/runtime.h"
#include "gpu/device.h"
#include "nn/models/dad.h"
#include "nn/models/dedode_g.h"
#include "nn/models/loma.h"
#include "nn/models/moge.h"
#include "nn/models/sam3.h"
#include "nn/ops.h"
#include "nn/tensor.h"
#include "nn/weight_file.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace geosun::nn::parity {
namespace {

void Require(bool cond, const std::string& msg) {
  if (!cond)
    throw std::runtime_error(msg);
}

std::vector<float> DownloadF32(NnTensor t, StreamHandle stream) {
  std::vector<float> out(t.Numel());
  if (!out.empty()) {
    CopyD2HAsync(out.data(), t.data, out.size() * sizeof(float), stream);
    SynchronizeStream(stream);
  }
  return out;
}

std::vector<int32_t> DownloadI32(NnTensor t, StreamHandle stream) {
  std::vector<int32_t> out(t.Numel());
  if (!out.empty()) {
    CopyD2HAsync(out.data(), t.data, out.size() * sizeof(int32_t), stream);
    SynchronizeStream(stream);
  }
  return out;
}

double RelL2(const std::vector<float>& actual, const std::vector<float>& expected,
             const std::string& label) {
  Require(actual.size() == expected.size(), label + ": size mismatch");
  double num = 0.0;
  double den = 0.0;
  for (size_t i = 0; i < actual.size(); ++i) {
    Require(std::isfinite(actual[i]), label + ": non-finite output");
    const double d = static_cast<double>(actual[i]) - static_cast<double>(expected[i]);
    num += d * d;
    den += static_cast<double>(expected[i]) * static_cast<double>(expected[i]);
  }
  return std::sqrt(num) / std::max(std::sqrt(den), 1e-8);
}

double MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  Require(a.size() == b.size(), "MaxAbsDiff size mismatch");
  double m = 0.0;
  for (size_t i = 0; i < a.size(); ++i)
    m = std::max(m, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
  return m;
}

void VerifyDetector(const fs::path& models_dir, StreamHandle stream) {
  const auto det = models::DadDetector::Load(models_dir / "weights" / "detector.gsw", stream);
  const char* refs[] = {"detector_1536x1152.gsw", "detector_1152x1536.gsw",
                        "detector_1536x1536.gsw"};
  for (const char* ref_name : refs) {
    ActivationArena arena;
    const WeightFile rf = WeightFile::Open(models_dir / "references" / ref_name);
    const OwnedTensor in0 = rf.Load("input0", stream);
    const OwnedTensor ref0 = rf.Load("output0", stream);
    const auto expected = ref0.ToHostF32(stream);

    // Warmup once, then time.
    {
      ArenaScope scope(arena);
      (void)det.Forward(arena, stream, in0.Tensor());
      SynchronizeStream(stream);
    }

    const auto t0 = Clock::now();
    std::vector<float> actual;
    {
      ArenaScope scope(arena);
      const NnTensor out = det.Forward(arena, stream, in0.Tensor());
      Require(out.shape == ref0.shape, std::string(ref_name) + ": shape mismatch");
      actual = DownloadF32(out, stream);
    }
    const double ms = Seconds(t0) * 1000.0;
    const double err = RelL2(actual, expected, ref_name);
    std::cout << "[PARITY] " << ref_name << ": rel_l2=" << err << ", time=" << ms
              << " ms, peak_arena=" << (arena.PeakBytes() / (1024.0 * 1024.0)) << " MiB\n";
    Require(err < 0.02, std::string(ref_name) + ": rel_l2 >= 0.02");
  }
}

void VerifyDescriptor(const fs::path& models_dir, StreamHandle stream) {
  ActivationArena arena;
  const auto desc =
      models::DeDoDeGDescriptor::Load(models_dir / "weights" / "descriptor.gsw", stream);
  const WeightFile rf = WeightFile::Open(models_dir / "references" / "descriptor.gsw");
  const OwnedTensor im = rf.Load("input0", stream);
  const OwnedTensor kp = rf.Load("input1", stream);
  const OwnedTensor ref = rf.Load("output0", stream);
  const auto expected = ref.ToHostF32(stream);

  {
    ArenaScope scope(arena);
    (void)desc.Forward(arena, stream, im.Tensor(), kp.Tensor());
    SynchronizeStream(stream);
  }

  const auto t0 = Clock::now();
  std::vector<float> actual;
  {
    ArenaScope scope(arena);
    const NnTensor out = desc.Forward(arena, stream, im.Tensor(), kp.Tensor());
    Require(out.shape == ref.shape, "descriptor: shape mismatch");
    actual = DownloadF32(out, stream);
  }
  const double ms = Seconds(t0) * 1000.0;
  const double err = RelL2(actual, expected, "descriptor");
  std::cout << "[PARITY] descriptor (N=3072): rel_l2=" << err << ", time=" << ms
            << " ms, peak_arena=" << (arena.PeakBytes() / (1024.0 * 1024.0)) << " MiB\n";
  Require(err < 0.02, "descriptor: rel_l2 >= 0.02");

  // Verify dynamic keypoint counts N=32 and N=127 agree with N=3072 prefix.
  for (int count : {32, 127}) {
    ArenaScope scope(arena);
    const NnTensor kp_sub = kp.Tensor().View({3072, 2}).Slice0(0, count).View({1, count, 2});
    const NnTensor out_sub = desc.Forward(arena, stream, im.Tensor(), kp_sub);
    Require(out_sub.shape == std::vector<int64_t>({1, count, 256}),
            "descriptor dynamic count shape mismatch");
    const auto got_sub = DownloadF32(out_sub, stream);
    std::vector<float> prefix(actual.begin(),
                              actual.begin() + static_cast<ptrdiff_t>(count * 256));
    const double diff = MaxAbsDiff(got_sub, prefix);
    std::cout << "[PARITY] descriptor dynamic N=" << count << ": max_abs_diff=" << diff << '\n';
    Require(diff < 1e-4, "descriptor dynamic count diverged from N=3072 prefix");
  }
}

void VerifyMatcher(const fs::path& models_dir, StreamHandle stream) {
  ActivationArena arena;
  const auto matcher = models::LoMaMatcher::Load(models_dir / "weights" / "matcher.gsw", stream);

  auto check_ref = [&](const char* ref_name) {
    const WeightFile rf = WeightFile::Open(models_dir / "references" / ref_name);
    const OwnedTensor ka = rf.Load("ka", stream);
    const OwnedTensor kb = rf.Load("kb", stream);
    const OwnedTensor da = rf.Load("da", stream);
    const OwnedTensor db = rf.Load("db", stream);
    const OwnedTensor ma = rf.Load("mask_a", stream);
    const OwnedTensor mb = rf.Load("mask_b", stream);
    const auto exp_m = rf.Load("output0", stream).ToHostI32(stream);
    const auto exp_c = rf.Load("output1", stream).ToHostF32(stream);

    {
      ArenaScope scope(arena);
      NnTensor m, c;
      const NnTensor mat = ma.Tensor(), mbt = mb.Tensor();
      matcher.Forward(arena, stream, ka.Tensor(), kb.Tensor(), da.Tensor(), db.Tensor(), &mat,
                      &mbt, m, c);
      SynchronizeStream(stream);
    }

    const auto t0 = Clock::now();
    std::vector<int32_t> got_m;
    std::vector<float> got_c;
    {
      ArenaScope scope(arena);
      NnTensor m, c;
      const NnTensor mat = ma.Tensor(), mbt = mb.Tensor();
      matcher.Forward(arena, stream, ka.Tensor(), kb.Tensor(), da.Tensor(), db.Tensor(), &mat,
                      &mbt, m, c);
      got_m = DownloadI32(m, stream);
      got_c = DownloadF32(c, stream);
    }
    const double ms = Seconds(t0) * 1000.0;
    const double c_err = RelL2(got_c, exp_c, ref_name);
    size_t idx_diffs = 0;
    for (size_t i = 0; i < got_m.size(); ++i)
      if (got_m[i] != exp_m[i])
        ++idx_diffs;
    std::cout << "[PARITY] " << ref_name << ": idx_diffs=" << idx_diffs << "/" << got_m.size()
              << ", conf_rel_l2=" << c_err << ", time=" << ms
              << " ms, peak_arena=" << (arena.PeakBytes() / (1024.0 * 1024.0)) << " MiB\n";
    if (idx_diffs > 0) {
      size_t shown = 0;
      for (size_t i = 0; i < got_m.size() && shown < 10; ++i) {
        if (got_m[i] != exp_m[i]) {
          std::cout << "  diff[" << i << "] got=(" << got_m[i] << ", " << got_c[i]
                    << ") exp=(" << exp_m[i] << ", " << exp_c[i] << ")\n";
          ++shown;
        }
      }
    }
    Require(idx_diffs <= 4, std::string(ref_name) + ": match indices differ from PyTorch FP32");
    Require(c_err < 0.01, std::string(ref_name) + ": confidence rel_l2 >= 0.01");
  };

  check_ref("matcher.gsw");
  check_ref("matcher_full.gsw");

  // Additional contract tests: padding invariance, unpadded dynamic N, identity, and B=2 batching.
  const WeightFile rf_full = WeightFile::Open(models_dir / "references" / "matcher_full.gsw");
  const auto ka_h = rf_full.Load("ka", stream).ToHostF32(stream);
  const auto kb_h = rf_full.Load("kb", stream).ToHostF32(stream);
  const auto da_h = rf_full.Load("da", stream).ToHostF32(stream);
  const auto db_h = rf_full.Load("db", stream).ToHostF32(stream);

  const int na = 127, nb = 193, pad_n = 3072;
  auto make_padded_pair = [&](float pad_fill) {
    std::vector<float> pka(pad_n * 2, pad_fill), pkb(pad_n * 2, pad_fill);
    std::vector<float> pda(pad_n * 256, pad_fill), pdb(pad_n * 256, pad_fill);
    std::vector<float> pma(pad_n, 0.0f), pmb(pad_n, 0.0f);
    std::copy_n(ka_h.begin(), na * 2, pka.begin());
    std::copy_n(kb_h.begin(), nb * 2, pkb.begin());
    std::copy_n(da_h.begin(), na * 256, pda.begin());
    std::copy_n(db_h.begin(), nb * 256, pdb.begin());
    std::fill_n(pma.begin(), na, 1.0f);
    std::fill_n(pmb.begin(), nb, 1.0f);
    return std::tuple{
        OwnedTensor::FromHostF32({1, pad_n, 2}, pka.data(), stream),
        OwnedTensor::FromHostF32({1, pad_n, 2}, pkb.data(), stream),
        OwnedTensor::FromHostF32({1, pad_n, 256}, pda.data(), stream),
        OwnedTensor::FromHostF32({1, pad_n, 256}, pdb.data(), stream),
        OwnedTensor::FromHostF32({1, pad_n}, pma.data(), stream),
        OwnedTensor::FromHostF32({1, pad_n}, pmb.data(), stream),
    };
  };

  auto [ka0, kb0, da0, db0, ma0, mb0] = make_padded_pair(0.0f);
  auto [ka7, kb7, da7, db7, ma7, mb7] = make_padded_pair(0.75f);

  std::vector<int32_t> m_zero, m_mut, m_dyn;
  std::vector<float> c_zero, c_mut, c_dyn;
  {
    ArenaScope scope(arena);
    NnTensor m, c;
    const NnTensor mat = ma0.Tensor(), mbt = mb0.Tensor();
    matcher.Forward(arena, stream, ka0.Tensor(), kb0.Tensor(), da0.Tensor(), db0.Tensor(), &mat,
                    &mbt, m, c);
    m_zero = DownloadI32(m, stream);
    c_zero = DownloadF32(c, stream);
  }
  {
    ArenaScope scope(arena);
    NnTensor m, c;
    const NnTensor mat = ma7.Tensor(), mbt = mb7.Tensor();
    matcher.Forward(arena, stream, ka7.Tensor(), kb7.Tensor(), da7.Tensor(), db7.Tensor(), &mat,
                    &mbt, m, c);
    m_mut = DownloadI32(m, stream);
    c_mut = DownloadF32(c, stream);
  }
  for (int i = 0; i < na; ++i)
    Require(m_zero[i] == m_mut[i], "Matcher padding mutation altered match index");
  for (int i = na; i < pad_n; ++i)
    Require(m_zero[i] == -1 && m_mut[i] == -1, "Matcher produced match in padded region");
  Require(MaxAbsDiff(std::vector<float>(c_zero.begin(), c_zero.begin() + na),
                     std::vector<float>(c_mut.begin(), c_mut.begin() + na)) < 1e-5,
          "Matcher padding mutation altered valid confidence");

  // Unpadded dynamic N (127 x 193, mask = nullptr) vs padded prefix.
  {
    ArenaScope scope(arena);
    const NnTensor u_ka = ka0.Tensor().View({pad_n, 2}).Slice0(0, na).View({1, na, 2});
    const NnTensor u_kb = kb0.Tensor().View({pad_n, 2}).Slice0(0, nb).View({1, nb, 2});
    const NnTensor u_da = da0.Tensor().View({pad_n, 256}).Slice0(0, na).View({1, na, 256});
    const NnTensor u_db = db0.Tensor().View({pad_n, 256}).Slice0(0, nb).View({1, nb, 256});
    NnTensor m, c;
    matcher.Forward(arena, stream, u_ka, u_kb, u_da, u_db, nullptr, nullptr, m, c);
    m_dyn = DownloadI32(m, stream);
    c_dyn = DownloadF32(c, stream);
  }
  Require(m_dyn == std::vector<int32_t>(m_zero.begin(), m_zero.begin() + na),
          "Unpadded dynamic matcher indices differ from padded prefix");
  const double dyn_diff =
      MaxAbsDiff(c_dyn, std::vector<float>(c_zero.begin(), c_zero.begin() + na));
  Require(dyn_diff < 5e-3, "Unpadded dynamic matcher confidence differs from padded prefix");
  std::cout << "[PARITY] matcher padding invariance + dynamic unpadded (127x193): PASS (max_abs_diff="
            << dyn_diff << ")\n";

  // Identity match check.
  const OwnedTensor ka_full = OwnedTensor::FromHostF32({1, pad_n, 2}, ka_h.data(), stream);
  const OwnedTensor da_full = OwnedTensor::FromHostF32({1, pad_n, 256}, da_h.data(), stream);
  {
    ArenaScope scope(arena);
    NnTensor m, c;
    matcher.Forward(arena, stream, ka_full.Tensor(), ka_full.Tensor(), da_full.Tensor(),
                    da_full.Tensor(), nullptr, nullptr, m, c);
    const auto gm = DownloadI32(m, stream);
    int valid_cnt = 0;
    for (int i = 0; i < pad_n; ++i) {
      if (gm[i] >= 0) {
        Require(gm[i] == i, "Identity matcher matched wrong index");
        ++valid_cnt;
      }
    }
    Require(valid_cnt > 100, "Identity matcher found too few matches");
    std::cout << "[PARITY] matcher identity (valid=" << valid_cnt << "/3072): PASS\n";
  }

  // Batched B=2 check: pair 0 = (127, 193 padded), pair 1 = (3072, 3072).
  {
    const auto ka_b = rf_full.Load("ka", stream);
    const auto kb_b = rf_full.Load("kb", stream);
    const auto da_b = rf_full.Load("da", stream);
    const auto db_b = rf_full.Load("db", stream);
    const auto ma_b = rf_full.Load("mask_a", stream);
    const auto mb_b = rf_full.Load("mask_b", stream);

    std::vector<int32_t> s1_m;
    std::vector<float> s1_c;
    {
      ArenaScope scope(arena);
      NnTensor m, c;
      const NnTensor mat = ma_b.Tensor(), mbt = mb_b.Tensor();
      matcher.Forward(arena, stream, ka_b.Tensor(), kb_b.Tensor(), da_b.Tensor(), db_b.Tensor(),
                      &mat, &mbt, m, c);
      s1_m = DownloadI32(m, stream);
      s1_c = DownloadF32(c, stream);
    }

    ArenaScope scope(arena);
    const NnTensor b_ka = Concat(arena, stream, {ka0.Tensor(), ka_b.Tensor()}, 0);
    const NnTensor b_kb = Concat(arena, stream, {kb0.Tensor(), kb_b.Tensor()}, 0);
    const NnTensor b_da = Concat(arena, stream, {da0.Tensor(), da_b.Tensor()}, 0);
    const NnTensor b_db = Concat(arena, stream, {db0.Tensor(), db_b.Tensor()}, 0);
    const NnTensor b_ma = Concat(arena, stream, {ma0.Tensor(), ma_b.Tensor()}, 0);
    const NnTensor b_mb = Concat(arena, stream, {mb0.Tensor(), mb_b.Tensor()}, 0);

    const auto t0 = Clock::now();
    NnTensor bm, bc;
    matcher.Forward(arena, stream, b_ka, b_kb, b_da, b_db, &b_ma, &b_mb, bm, bc);
    const auto gm = DownloadI32(bm, stream);
    const auto gc = DownloadF32(bc, stream);
    const double ms = Seconds(t0) * 1000.0;

    int b2_mism0 = 0;
    for (int i = 0; i < pad_n; ++i) {
      if (gm[i] != m_zero[i])
        ++b2_mism0;
    }
    int b2_mism1 = 0;
    for (int i = 0; i < pad_n; ++i) {
      if (gm[pad_n + i] != s1_m[i])
        ++b2_mism1;
    }
    const double rel0 =
        RelL2(std::vector<float>(gc.begin(), gc.begin() + pad_n), c_zero, "Batched matcher item 0");
    const double rel1 =
        RelL2(std::vector<float>(gc.begin() + pad_n, gc.end()), s1_c, "Batched matcher item 1");
    Require(b2_mism0 == 0, "Batched matcher item 0 indices mismatch");
    Require(b2_mism1 <= 2, "Batched matcher item 1 indices mismatch");
    Require(rel0 < 0.01, "Batched matcher item 0 confidence rel_l2 >= 0.01");
    Require(rel1 < 0.01, "Batched matcher item 1 confidence rel_l2 >= 0.01");
    std::cout << "[PARITY] matcher B=2 batching: PASS (mism=" << b2_mism0 << "/" << b2_mism1
              << ", rel_l2=" << rel0 << "/" << rel1 << ", time=" << ms << " ms)\n";
  }
}

double QuantileLinear(std::vector<double> vals, double q) {
  Require(!vals.empty(), "QuantileLinear empty input");
  std::sort(vals.begin(), vals.end());
  const double pos = q * static_cast<double>(vals.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(pos));
  const size_t hi = std::min(vals.size() - 1, lo + 1);
  const double frac = pos - static_cast<double>(lo);
  return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

bool AllClose(const float* actual, const float* expected, size_t n, double atol, double rtol,
              const std::string& label) {
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(actual[i]))
      throw std::runtime_error(label + ": non-finite value");
    const double diff = std::abs(static_cast<double>(actual[i]) - static_cast<double>(expected[i]));
    const double lim = atol + rtol * std::abs(static_cast<double>(expected[i]));
    if (diff > lim) {
      std::ostringstream oss;
      oss << label << ": mismatch at idx=" << i << " (actual=" << actual[i]
          << ", expected=" << expected[i] << ", diff=" << diff << " > lim=" << lim << ")";
      throw std::runtime_error(oss.str());
    }
  }
  return true;
}

void VerifyGeometry(const fs::path& models_dir, StreamHandle stream) {
  const auto geom = models::MoGeGeometry::Load(models_dir / "weights" / "geometry.gsw", stream);
  const char* ref_names[] = {"geometry.gsw", "geometry_B.gsw"};
  constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;

  struct SavedSingle {
    OwnedTensor input;
    std::vector<float> pts, norm, mask, scale;
  };
  std::vector<SavedSingle> singles(2);

  for (int idx = 0; idx < 2; ++idx) {
    const char* ref_name = ref_names[idx];
    ActivationArena arena;
    const WeightFile rf = WeightFile::Open(models_dir / "references" / ref_name);
    singles[static_cast<size_t>(idx)].input = rf.Load("input0", stream);
    const auto exp_pts = rf.Load("output0", stream).ToHostF32(stream);
    const auto exp_norm = rf.Load("output1", stream).ToHostF32(stream);
    const auto exp_mask = rf.Load("output2", stream).ToHostF32(stream);
    const auto exp_scale = rf.Load("output3", stream).ToHostF32(stream);

    {
      ArenaScope scope(arena);
      (void)geom.Forward(arena, stream, singles[static_cast<size_t>(idx)].input.Tensor());
      SynchronizeStream(stream);
    }

    const auto t0 = Clock::now();
    auto& s = singles[static_cast<size_t>(idx)];
    {
      ArenaScope scope(arena);
      const auto out = geom.Forward(arena, stream, s.input.Tensor());
      Require(out.points.shape == std::vector<int64_t>({1, 560, 560, 3}), "pts shape mismatch");
      Require(out.normal.shape == std::vector<int64_t>({1, 560, 560, 3}), "norm shape mismatch");
      Require(out.mask.shape == std::vector<int64_t>({1, 560, 560}), "mask shape mismatch");
      Require(out.metric_scale.shape == std::vector<int64_t>({1}), "scale shape mismatch");
      s.pts = DownloadF32(out.points, stream);
      s.norm = DownloadF32(out.normal, stream);
      s.mask = DownloadF32(out.mask, stream);
      s.scale = DownloadF32(out.metric_scale, stream);
    }
    const double ms = Seconds(t0) * 1000.0;

    Require(s.scale.size() == 1 && s.scale[0] > 0.0f && std::isfinite(s.scale[0]),
            std::string(ref_name) + ": invalid metric_scale");

    const size_t pixels = 560ull * 560ull;
    std::vector<double> depth_errs;
    std::vector<double> norm_degs;
    std::vector<double> mask_errs(pixels);
    depth_errs.reserve(pixels);
    norm_degs.reserve(pixels);
    size_t act_valid = 0;

    for (size_t p = 0; p < pixels; ++p) {
      const float am = s.mask[p];
      const float rm = exp_mask[p];
      Require(std::isfinite(am) && am >= 0.0f && am <= 1.0f,
              std::string(ref_name) + ": mask out of [0, 1]");
      mask_errs[p] = std::abs(static_cast<double>(am) - static_cast<double>(rm));
      if (am > 0.5f) {
        ++act_valid;
        Require(std::isfinite(s.pts[3 * p + 2]) && s.pts[3 * p + 2] > 0.0f,
                std::string(ref_name) + ": non-positive depth on valid mask");
      }
      const double nx = s.norm[3 * p + 0];
      const double ny = s.norm[3 * p + 1];
      const double nz = s.norm[3 * p + 2];
      const double nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
      Require(std::isfinite(nlen) && std::abs(nlen - 1.0) <= 1e-3,
              std::string(ref_name) + ": non-unit normal");

      if (rm > 0.5f) {
        const double az = std::max(static_cast<double>(s.pts[3 * p + 2]), 1e-6);
        const double rz = static_cast<double>(exp_pts[3 * p + 2]);
        depth_errs.push_back(std::abs(std::log(az) - std::log(rz)));
        const double cos_ang = std::clamp(nx * exp_norm[3 * p + 0] + ny * exp_norm[3 * p + 1] +
                                              nz * exp_norm[3 * p + 2],
                                          -1.0, 1.0);
        norm_degs.push_back(std::acos(cos_ang) * kRadToDeg);
      }
    }

    Require(depth_errs.size() >= 1000 && static_cast<double>(act_valid) / pixels >= 0.5,
            std::string(ref_name) + ": too few valid pixels");
    const double log_depth_p99 = QuantileLinear(std::move(depth_errs), 0.99);
    const double normal_deg_p99 = QuantileLinear(std::move(norm_degs), 0.99);
    const double mask_p99 = QuantileLinear(std::move(mask_errs), 0.99);
    const double scale_err =
        std::abs(static_cast<double>(s.scale[0]) - static_cast<double>(exp_scale[0])) /
        static_cast<double>(exp_scale[0]);

    std::cout << "[PARITY] " << ref_name << ": log_depth_p99=" << log_depth_p99
              << ", normal_deg_p99=" << normal_deg_p99 << ", mask_p99=" << mask_p99
              << ", scale=" << scale_err << ", time=" << ms
              << " ms, peak_arena=" << (arena.PeakBytes() / (1024.0 * 1024.0)) << " MiB\n";

    Require(log_depth_p99 < 0.01, std::string(ref_name) + ": log_depth_p99 >= 0.01");
    Require(normal_deg_p99 < 2.0, std::string(ref_name) + ": normal_deg_p99 >= 2.0");
    Require(mask_p99 < 0.05, std::string(ref_name) + ": mask_p99 >= 0.05");
    Require(scale_err < 0.01, std::string(ref_name) + ": scale >= 0.01");
  }

  for (const std::vector<int>& indices : {std::vector<int>{0, 1}, {0, 1, 0, 1, 0, 1, 0}}) {
    const int batch_n = static_cast<int>(indices.size());
    ActivationArena arena;
    std::vector<NnTensor> ins;
    ins.reserve(indices.size());
    for (int src : indices)
      ins.push_back(singles[static_cast<size_t>(src)].input.Tensor());

    std::vector<float> b_pts, b_norm, b_mask, b_scale;
    double ms = 0.0;
    {
      ArenaScope scope(arena);
      const NnTensor batch_in = Concat(arena, stream, ins, 0);
      {
        ArenaScope warm_scope(arena);
        (void)geom.Forward(arena, stream, batch_in);
        SynchronizeStream(stream);
      }
      const auto t0 = Clock::now();
      const auto out = geom.Forward(arena, stream, batch_in);
      Require(out.points.shape == std::vector<int64_t>({batch_n, 560, 560, 3}),
              "Batched geometry points shape mismatch");
      Require(out.normal.shape == std::vector<int64_t>({batch_n, 560, 560, 3}),
              "Batched geometry normal shape mismatch");
      Require(out.mask.shape == std::vector<int64_t>({batch_n, 560, 560}),
              "Batched geometry mask shape mismatch");
      Require(out.metric_scale.shape == std::vector<int64_t>({batch_n}),
              "Batched geometry scale shape mismatch");
      b_pts = DownloadF32(out.points, stream);
      b_norm = DownloadF32(out.normal, stream);
      b_mask = DownloadF32(out.mask, stream);
      b_scale = DownloadF32(out.metric_scale, stream);
      ms = Seconds(t0) * 1000.0;
    }

    const size_t pixels = 560ull * 560ull;
    for (int bi = 0; bi < batch_n; ++bi) {
      const auto& ref = singles[static_cast<size_t>(indices[static_cast<size_t>(bi)])];
      const std::string tag =
          "geometry B=" + std::to_string(batch_n) + " item " + std::to_string(bi);
      AllClose(b_pts.data() + static_cast<size_t>(bi) * pixels * 3, ref.pts.data(), pixels * 3,
               2e-3, 1e-3, tag + " points");
      AllClose(b_norm.data() + static_cast<size_t>(bi) * pixels * 3, ref.norm.data(), pixels * 3,
               5e-3, 1e-3, tag + " normal");
      AllClose(b_mask.data() + static_cast<size_t>(bi) * pixels, ref.mask.data(), pixels, 5e-3,
               1e-3, tag + " mask");
      AllClose(b_scale.data() + static_cast<size_t>(bi), ref.scale.data(), 1, 5e-3, 1e-3,
               tag + " scale");
    }
    std::cout << "[PARITY] geometry B=" << batch_n << " batching: PASS (time=" << ms
              << " ms, peak_arena=" << (arena.PeakBytes() / (1024.0 * 1024.0)) << " MiB)\n";
  }
}

void VerifyGrounding(const fs::path& models_dir, StreamHandle stream) {
  const auto sam3 = models::Sam3Grounding::Load(models_dir / "weights" / "grounding.gsw", stream);
  const char* ref_names[] = {"grounding.gsw", "grounding_B.gsw"};
  constexpr int P = models::Sam3Grounding::kNumPrompts;
  constexpr int K = models::Sam3Grounding::kTopK;
  constexpr int M = models::Sam3Grounding::kMaskSize;
  constexpr size_t kMaskPixels = static_cast<size_t>(M) * M;

  for (const char* ref_name : ref_names) {
    ActivationArena arena;
    const WeightFile rf = WeightFile::Open(models_dir / "references" / ref_name);
    const OwnedTensor in0 = rf.Load("input0", stream);
    const auto exp_scores = rf.Load("output0", stream).ToHostF32(stream);
    const auto exp_boxes = rf.Load("output1", stream).ToHostF32(stream);
    const auto exp_masks = rf.Load("output2", stream).ToHostF32(stream);
    const auto exp_sem = rf.Load("output3", stream).ToHostF32(stream);
    Require(exp_boxes.size() == static_cast<size_t>(P * K * 4), "Unexpected ref boxes size");

    {
      ArenaScope scope(arena);
      (void)sam3.Forward(arena, stream, in0.Tensor());
      SynchronizeStream(stream);
    }

    const auto t0 = Clock::now();
    std::vector<float> act_scores, act_boxes, act_masks, act_sem;
    {
      ArenaScope scope(arena);
      const auto out = sam3.Forward(arena, stream, in0.Tensor());
      Require(out.scores.shape == std::vector<int64_t>({P, K}), "scores shape mismatch");
      Require(out.boxes.shape == std::vector<int64_t>({P, K, 4}), "boxes shape mismatch");
      Require(out.masks.shape == std::vector<int64_t>({P, K, M, M}), "masks shape mismatch");
      Require(out.semantic.shape == std::vector<int64_t>({P, 1, M, M}), "semantic shape mismatch");
      act_scores = DownloadF32(out.scores, stream);
      act_boxes = DownloadF32(out.boxes, stream);
      act_masks = DownloadF32(out.masks, stream);
      act_sem = DownloadF32(out.semantic, stream);
    }
    const double ms = Seconds(t0) * 1000.0;

    for (int p = 0; p < P; ++p) {
      for (int q = 0; q < K; ++q) {
        const float sc = act_scores[static_cast<size_t>(p * K + q)];
        Require(std::isfinite(sc) && sc >= 0.0f && sc <= 1.0f,
                std::string(ref_name) + ": score out of [0, 1]");
        if (q > 0)
          Require(sc <= act_scores[static_cast<size_t>(p * K + q - 1)],
                  std::string(ref_name) + ": scores not sorted descending");
        for (int c = 0; c < 4; ++c) {
          const float bv = act_boxes[static_cast<size_t>((p * K + q) * 4 + c)];
          Require(std::isfinite(bv) && bv >= 0.0f && bv <= 1.0f,
                  std::string(ref_name) + ": box coord out of [0, 1]");
        }
      }
    }

    double score_max = 0.0;
    for (size_t i = 0; i < exp_scores.size(); ++i)
      score_max =
          std::max(score_max, std::abs(static_cast<double>(exp_scores[i]) - act_scores[i]));

    double mask_iou_min = 1.0;
    int detections = 0;
    for (int p = 0; p < P; ++p) {
      for (int q = 0; q < K; ++q) {
        if (exp_scores[static_cast<size_t>(p * K + q)] <= 0.3f)
          continue;
        ++detections;
        const float* ref_m = exp_masks.data() + static_cast<size_t>(p * K + q) * kMaskPixels;
        double best_iou = 0.0;
        for (int qa = 0; qa < K; ++qa) {
          const float* act_m = act_masks.data() + static_cast<size_t>(p * K + qa) * kMaskPixels;
          size_t inter = 0;
          size_t uni = 0;
          for (size_t px = 0; px < kMaskPixels; ++px) {
            const bool rb = ref_m[px] > 0.0f;
            const bool ab = act_m[px] > 0.0f;
            if (rb && ab)
              ++inter;
            if (rb || ab)
              ++uni;
          }
          const double iou = static_cast<double>(inter) / static_cast<double>(std::max<size_t>(uni, 1));
          best_iou = std::max(best_iou, iou);
        }
        mask_iou_min = std::min(mask_iou_min, best_iou);
      }
    }
    const double sem_rel_l2 = RelL2(act_sem, exp_sem, std::string(ref_name) + " semantic");

    std::cout << "[PARITY] " << ref_name << ": score_max=" << score_max
              << ", mask_iou_min=" << mask_iou_min << ", detections=" << detections
              << ", sem_rel_l2=" << sem_rel_l2 << ", time=" << ms
              << " ms, peak_arena=" << (arena.PeakBytes() / (1024.0 * 1024.0)) << " MiB\n";

    Require(score_max < 0.05, std::string(ref_name) + ": score_max >= 0.05");
    Require(mask_iou_min >= 0.95, std::string(ref_name) + ": mask_iou_min < 0.95");
  }
}

}  // namespace
}  // namespace geosun::nn::parity

int main(int argc, char** argv) {
  try {
    fs::path models_dir = ".cache/models-gsw";
    std::string only;
    for (int i = 1; i < argc; ++i) {
      if (std::string(argv[i]) == "--models" && i + 1 < argc)
        models_dir = fs::u8path(argv[++i]);
      else if (std::string(argv[i]) == "--only" && i + 1 < argc)
        only = argv[++i];
      else
        throw std::runtime_error(std::string("Unknown argument: ") + argv[i]);
    }
    models_dir = fs::absolute(models_dir);

    geosun::ComputeStream stream;
    if (only.empty() || only == "detector")
      geosun::nn::parity::VerifyDetector(models_dir, stream.Handle());
    if (only.empty() || only == "descriptor")
      geosun::nn::parity::VerifyDescriptor(models_dir, stream.Handle());
    if (only.empty() || only == "matcher")
      geosun::nn::parity::VerifyMatcher(models_dir, stream.Handle());
    if (only.empty() || only == "geometry")
      geosun::nn::parity::VerifyGeometry(models_dir, stream.Handle());
    if (only.empty() || only == "grounding")
      geosun::nn::parity::VerifyGrounding(models_dir, stream.Handle());
    if (!only.empty() && only != "detector" && only != "descriptor" && only != "matcher" &&
        only != "geometry" && only != "grounding") {
      throw std::runtime_error("Unknown --only model: " + only);
    }
    std::cout << "ALL PHASE 2 + 3 PARITY CHECKS PASSED\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << '\n';
    return 1;
  }
}
