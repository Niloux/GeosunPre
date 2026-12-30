#pragma once
#include "geometry/photometric.h"
#include "core/image_ops.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace geosun::photometric_internal {

inline constexpr double kMaxFovRad = 80.0 * Pi / 180.0;
inline constexpr double kVigMinGain = 0.40;
inline constexpr double kVigMaxGain = 1.05;
inline constexpr double kMinSrgb = 0.12;
inline constexpr double kMaxSrgb = 0.76;
inline constexpr double kMaxSeedGrad = kPhotoMaxSeedGrad;
inline constexpr double kMaxTrackGrad = kPhotoMaxTrackGrad;
inline constexpr double kMinViewCos = 0.35;
inline constexpr double kLasVoxelSizeM = 0.20;
inline constexpr double kLasMaxProjectDistM = 15.0;
inline constexpr double kLasMaxViewAngleCos = 0.4226;  // cos(65 deg)
inline constexpr size_t kMaxLasSeedsPerBandPerImage = 100;
inline constexpr size_t kMaxLasSeedsTotal = 25000;
inline constexpr size_t kMaxLasTrackObs = 20;
inline constexpr size_t kMaxSfmTracks = 15000;
inline constexpr double kSfmMaxReprojPx = 2.0;
inline constexpr double kHoldoutBlockM = 1.0;
inline constexpr double kMaxProjRho = 0.99;
inline constexpr double kMinComponentShare = 0.90;
inline constexpr double kMaxHoldoutMedianEv = 0.18;
inline constexpr int kMinOuterObsOrder2 = 50;
inline constexpr int kMinOuterObsOrder3 = 200;
inline constexpr int kPass1Iters = 10;
inline constexpr int kPass2Iters = 12;
inline constexpr double kPass1HuberEv = 0.12;
inline constexpr double kPass2HuberEv = 0.08;
inline constexpr double kOutlierTrimEv = 0.40;
inline constexpr double kHoldoutOrderMarginEv = 0.002;
inline constexpr double kVigRegOrder2 = 1e-2;
inline constexpr double kVigRegOrder3 = 5e-2;
inline constexpr double kExifPriorWeight = 0.5;
inline constexpr double kExifMinValidShare = 0.90;
inline constexpr double kExifMinSpanEv = 0.25;
inline constexpr double kExifVerifyTrackMinSpanEv = 0.20;
inline constexpr size_t kExifVerifyMinTracks = 30;
inline constexpr double kExifPriorMinImproveRatio = 0.95;
inline constexpr double kExifResponseAlphaMin = 0.50;
inline constexpr double kExifResponseAlphaMax = 1.20;
inline constexpr double kExpSmoothMaxDtS = 2.5;
inline constexpr double kExpSmoothWeight = 0.25;
inline constexpr double kExpSmoothHuberEv = 0.15;
inline constexpr double kExpGlobalPrior = 1e-2;
inline constexpr int kWbSmoothIters = 5;
inline constexpr double kWbSmoothMaxDtS = 2.5;
inline constexpr double kWbSmoothWeight = 2.0;
inline constexpr double kWbSmoothHuberEv = 0.06;
inline constexpr double kWbGlobalPrior = 1e-3;
inline constexpr double kWbMaxAbsEv = 0.80;
inline constexpr double kKdeBandwidthEv = 0.35;
inline constexpr double kRefBrightModeMinHeightRatio = 0.25;
inline constexpr double kRefMaxAboveP10Ev = 0.60;
inline constexpr double kSafeMaxBrightenEv = 0.30;
inline constexpr double kSafeBrightenTargetLin = 0.92;
inline constexpr double kSafeMaxDarkenEv = 0.80;
inline constexpr double kSafeMinP50Srgb = 0.30;
inline constexpr double kSafeMinP10Srgb = 0.06;
inline constexpr double kSafeSatLoShare = 0.005;
inline constexpr double kSafeSatHiShare = 0.020;
inline constexpr double kPostClipLinThresh = 0.985;
inline constexpr double kPostDarkSatShiftEv = 0.25;
inline constexpr size_t kActiveLightMinProbeTracks = 100;
inline constexpr double kActiveLightMinDistSpanLog2 = 0.35;
inline constexpr double kActiveLightProbeMinMedianGamma = 0.15;
inline constexpr double kActiveLightProbeMinP75Gamma = 0.40;
inline constexpr double kActiveLightMaxGamma = 2.5;
inline constexpr double kActiveLightSmoothWeight = 4.0;
inline constexpr double kActiveLightZeroPrior = 0.05;
inline constexpr double kActiveLightBeamReg0 = 0.05;
inline constexpr double kActiveLightBeamReg1 = 0.10;
inline constexpr double kActiveLightAmbientMaxWeight = 0.18;
inline constexpr double kActiveLightActiveMinWeight = 0.65;
inline constexpr size_t kActiveLightRegimeMinFrames = 10;
inline constexpr double kActiveLightRegimeMinSpan = 0.40;
inline constexpr double kActiveLightMinHoldoutDropEv = 0.015;
inline constexpr double kActiveLightMinHoldoutRelDrop = 0.05;
inline constexpr double kDiskMeanR2 = 0.5;
inline constexpr double kDiskMeanR4 = 1.0 / 3.0;

inline double MedianOf(std::vector<double> v) {
  if (v.empty())
    return 0.0;
  const size_t mid = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + mid, v.end());
  return v[mid];
}

inline double PercentileOf(std::vector<double> v, double frac) {
  if (v.empty())
    return 0.0;
  const size_t idx = std::min(v.size() - 1, size_t(std::floor(frac * double(v.size() - 1))));
  std::nth_element(v.begin(), v.begin() + idx, v.end());
  return v[idx];
}

inline uint64_t SplitMix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline bool IsHoldoutBlock(const Eigen::Vector3d& world) {
  const int64_t ix = int64_t(std::floor(world.x() / kHoldoutBlockM));
  const int64_t iy = int64_t(std::floor(world.y() / kHoldoutBlockM));
  const int64_t iz = int64_t(std::floor(world.z() / kHoldoutBlockM));
  const uint64_t h = SplitMix64(uint64_t(ix) * 73856093ULL ^ uint64_t(iy) * 19349663ULL ^
                                uint64_t(iz) * 83492791ULL);
  return (h % 10ULL) == 0ULL;
}

inline std::array<float, 3> SampleBilinearRgbLin(const Image& rgb_srgb_u16, double u, double v) {
  const auto& lut = SrgbU16ToLinLut();
  const int x0 = int(std::floor(u)), y0 = int(std::floor(v));
  const float fx = float(u - x0), fy = float(v - y0);
  const uint16_t* r0 = rgb_srgb_u16.Row<uint16_t>(y0);
  const uint16_t* r1 = rgb_srgb_u16.Row<uint16_t>(y0 + 1);
  const uint16_t* p00 = r0 + 3 * x0;
  const uint16_t* p01 = p00 + 3;
  const uint16_t* p10 = r1 + 3 * x0;
  const uint16_t* p11 = p10 + 3;
  const float w00 = (1.f - fx) * (1.f - fy), w01 = fx * (1.f - fy), w10 = (1.f - fx) * fy,
              w11 = fx * fy;
  return {lut[p00[0]] * w00 + lut[p01[0]] * w01 + lut[p10[0]] * w10 + lut[p11[0]] * w11,
          lut[p00[1]] * w00 + lut[p01[1]] * w01 + lut[p10[1]] * w10 + lut[p11[1]] * w11,
          lut[p00[2]] * w00 + lut[p01[2]] * w01 + lut[p10[2]] * w10 + lut[p11[2]] * w11};
}

struct TrackObs {
  uint32_t slot = 0;  // index into written (0..N-1)
  uint8_t cam = 0;    // 0 or 1
  float rho = 0.f;
  float log2_eff_dist = 0.f;  // log2(d / sqrt(cos_inc)) for LAS, log2(d) for SfM
  std::array<float, 3> log2_rgb{};
  bool active = true;
};

struct PhotometricTrack {
  bool holdout = false;
  bool from_las = true;
  std::vector<TrackObs> obs;
};

struct ViewCellKey {
  int64_t x = 0, y = 0, z = 0;
  bool operator==(const ViewCellKey& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct ViewCellHash {
  size_t operator()(const ViewCellKey& k) const {
    uint64_t h = uint64_t(k.x) * 73856093ULL;
    h ^= uint64_t(k.y) * 19349663ULL;
    h ^= uint64_t(k.z) * 83492791ULL;
    return size_t(h);
  }
};

struct ChannelSolution {
  std::vector<double> e;
  std::array<std::array<double, 3>, 2> vig{};
  std::array<double, 2> asym{};                 // zero-mean L/R radial lamp/flare asymmetry s_c*(d0*(r^2-0.5)+d1*(r^4-1/3))
  std::array<std::array<double, 2>, 2> beam{};  // zero-mean active-light angular beam a_s*(b0*(r^2-0.5)+b1*(r^4-1/3))
};

struct HoldoutMetrics {
  size_t lum_samples = 0;
  double lum_before_p50 = 0.0, lum_before_p90 = 0.0;
  double lum_after_p50 = 0.0, lum_after_p90 = 0.0;
  double edge_after_p50 = 0.0;
  double cross_rg_after_p50 = 0.0, cross_bg_after_p50 = 0.0;
};

std::vector<PhotometricTrack> BuildPhotometricTracks(
    const Reconstruction& model, const ShutterMotion* motion, const std::vector<uint32_t>& written,
    const std::vector<int>& slot_of_image, const std::vector<Eigen::Matrix3d>& rotations,
    const std::vector<Eigen::Vector3d>& translations, const std::vector<Eigen::Vector3d>& centers,
    const std::array<PhotometricCamGrid, 2>& grids, const std::vector<PhotometricViewData>& views,
    int workers, size_t& out_las_tracks, size_t& out_sfm_tracks);

std::vector<std::pair<int, int>> BuildTemporalExposureEdges(const Reconstruction& model,
                                                            const std::vector<uint32_t>& written,
                                                            const std::vector<double>& seconds);

void ComputeExposureComponents(size_t n, const std::vector<PhotometricTrack>& tracks,
                               const std::vector<std::pair<int, int>>* temporal_edges,
                               std::vector<int>& out_obs_per_img,
                               std::vector<int>& out_comp_id,
                               std::vector<std::vector<int>>& out_components,
                               size_t& out_largest_idx,
                               std::vector<int>& out_comp_anchors);

std::vector<int> FilterComponentAnchorsForExif(const std::vector<std::vector<int>>& components,
                                               const std::vector<int>& comp_anchors,
                                               bool exif_prior_active,
                                               const std::vector<uint8_t>& exif_valid);

bool SolveChannelSchur(int ch, size_t n_imgs, const std::vector<PhotometricTrack>& tracks,
                       const std::vector<std::pair<int, int>>& temporal_edges,
                       const std::vector<int>& comp_anchors, const std::vector<int>& largest_comp,
                       const std::array<int, 2>& vig_order, bool exif_prior_active,
                       const std::vector<double>& exif_rel,
                       const std::vector<uint8_t>& exif_valid, int iters, double huber_delta,
                       ChannelSolution& sol,
                       const std::vector<double>* active_gamma = nullptr,
                       const std::vector<double>* active_weight = nullptr,
                       double ref_log2_dist = 0.0);

void ProbeActiveLightSlope(const std::vector<PhotometricTrack>& tracks,
                           const std::array<ChannelSolution, 3>& ch_sol,
                           const std::array<int, 2>& vig_order, size_t& out_probe_tracks,
                           double& out_median_gamma, double& out_p75_gamma);

bool SolveActiveLightLuminanceSchur(size_t n_imgs, const std::vector<PhotometricTrack>& tracks,
                                    const std::vector<std::pair<int, int>>& temporal_edges,
                                    const std::vector<int>& comp_anchors,
                                    const std::vector<int>& largest_comp,
                                    const std::array<int, 2>& vig_order, double ref_log2_dist,
                                    int iters, double huber_delta,
                                    std::vector<double>& out_gamma,
                                    const std::vector<double>* active_weight = nullptr);

bool VignettingInBounds(const std::array<double, 3>& coeffs, int order);

HoldoutMetrics EvaluateHoldout(const std::vector<PhotometricTrack>& tracks,
                               const std::array<ChannelSolution, 3>& ch_sol,
                               const std::vector<double>& ev_slot,
                               const std::vector<std::array<double, 3>>& wb_slot,
                               const std::array<int, 2>& vig_order,
                               const std::vector<double>* active_gamma = nullptr,
                               const std::vector<double>* active_weight = nullptr,
                               double ref_log2_dist = 0.0);

std::vector<double> SmoothWbChannel(const Reconstruction& model, const std::vector<uint32_t>& written,
                                    const std::vector<double>& seconds,
                                    const std::vector<double>& raw_offset,
                                    const std::vector<int>& obs_counts);

double ComputeKdeMode(const std::vector<double>& vals);

}  // namespace geosun::photometric_internal
