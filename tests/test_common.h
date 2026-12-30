#pragma once
#include "alignment/alignment.h"
#include "app/pipeline.h"
#include "export/bundle_export.h"
#include "frontend/frontend.h"
#include "core/hardware_profile.h"
#include "core/image.h"
#include "core/image_ops.h"
#include "core/runtime.h"
#include "gpu/device.h"
#include "gpu/inference.h"
#include "gpu/nvjpeg_codec.h"
#include "gpu/photometric_norm_cuda.h"
#include "gpu/preprocessing.h"
#include "io/raw_jpeg_cache.h"
#include "geometry/camera.h"
#include "geometry/dynamic_las_filter.h"
#include "geometry/las_warp.h"
#include "geometry/model.h"
#include "geometry/monocular.h"
#include "geometry/photometric.h"
#include "geometry/photometric_internal.h"
#include "geometry/solvers.h"
#include "geometry/static_masks_internal.h"
#include "geometry/supervision.h"
#include "gpu/supervision_kernels.h"
#include "io/cache.h"
#include "io/colmap.h"
#include "io/crop.h"
#include "io/las.h"
#include "io/scene.h"
#include "io/scene_bundle.h"
#include "io/supervision_map.h"
#include "sfm/global_sfm.h"
#include "sfm/gpu_ba.h"
#include "sfm/optimization.h"
#include "sfm/rig.h"
#include "sfm/sfm_internal.h"
#include "sfm/structure.h"
#ifdef ERROR
#undef ERROR
#endif
#include <ceres/ceres.h>
#include "sfm/shutter.h"
#include "sfm/shutter_internal.h"
#include "../dependencies/ceres_explicit_schur_precond.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace geosun {

inline void Require(bool cond, const std::string& msg) {
  if (!cond)
    throw std::runtime_error(msg);
}


template <class A, class B>
void RequireNear(const A& a, const B& b, double tol, const std::string& msg) {
  const double err = (a - b).norm();
  if (!(err <= tol)) {
    std::ostringstream oss;
    oss << msg << " (err=" << err << " > tol=" << tol << ")";
    throw std::runtime_error(oss.str());
  }
}


inline void RequireNearScalar(double a, double b, double tol, const std::string& msg) {
  const double err = std::abs(a - b);
  if (!(err <= tol)) {
    std::ostringstream oss;
    oss << msg << " (got=" << a << ", expected=" << b << ", err=" << err << " > tol=" << tol << ")";
    throw std::runtime_error(oss.str());
  }
}


inline Camera MakeFisheyeCamera(uint32_t id) {
  Camera cam;
  cam.label = id == 0 ? "L" : "R";
  cam.width = 3600;
  cam.height = 3600;
  cam.params = {1120.0 + 15.0 * id, 1120.0 + 15.0 * id, 1795.0 + 6.0 * id, 1804.0 - 5.0 * id,
                0.04, -0.015, 0.002, -0.0003};
  cam.principal_offset = {0.0, 0.0};
  return cam;
}


struct TempDirGuard {
  fs::path path;
  explicit TempDirGuard(const std::string& tag) {
    static std::atomic<uint64_t> seq{0};
    const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
    const uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
    path = fs::temp_directory_path() /
           ("geosunpre_ut_" + tag + "_" + std::to_string(tick) + "_" + std::to_string(id));
    fs::create_directories(path);
  }
  TempDirGuard(const TempDirGuard&) = delete;
  TempDirGuard& operator=(const TempDirGuard&) = delete;
  TempDirGuard(TempDirGuard&&) = delete;
  TempDirGuard& operator=(TempDirGuard&&) = delete;
  ~TempDirGuard() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

inline void WriteTestExifJpeg(const fs::path& path, double relative_ev) {
  const double t_i = 0.01 * std::exp2(std::clamp(relative_ev, -12.0, 12.0));
  uint32_t num = 1, den = 100;
  if (t_i >= 0.01) {
    den = 1000000;
    num = static_cast<uint32_t>(std::clamp<long long>(std::llround(t_i * 1000000.0), 1LL, 4000000000LL));
  } else {
    num = 1000;
    den = static_cast<uint32_t>(std::clamp<long long>(std::llround(1000.0 / t_i), 1LL, 4000000000LL));
  }
  std::vector<uint8_t> app1(102, 0);
  std::memcpy(app1.data(), "Exif\0\0", 6);
  uint8_t* t = app1.data() + 6;
  t[0] = 'I';
  t[1] = 'I';
  auto put_u16 = [&](size_t off, uint16_t v) {
    t[off] = uint8_t(v & 0xffu);
    t[off + 1] = uint8_t((v >> 8) & 0xffu);
  };
  auto put_u32 = [&](size_t off, uint32_t v) {
    t[off] = uint8_t(v & 0xffu);
    t[off + 1] = uint8_t((v >> 8) & 0xffu);
    t[off + 2] = uint8_t((v >> 16) & 0xffu);
    t[off + 3] = uint8_t((v >> 24) & 0xffu);
  };
  auto put_entry = [&](size_t off, uint16_t tag, uint16_t type, uint32_t count, uint32_t value) {
    put_u16(off, tag);
    put_u16(off + 2, type);
    put_u32(off + 4, count);
    put_u32(off + 8, value);
  };
  put_u16(2, 42);
  put_u32(4, 8);
  put_u16(8, 2);
  put_entry(10, 0x0112, 3, 1, 1);
  put_entry(22, 0x8769, 4, 1, 38);
  put_u32(34, 0);
  put_u16(38, 3);
  put_entry(40, 0x829A, 5, 1, 80);
  put_entry(52, 0x829D, 5, 1, 88);
  put_entry(64, 0x8827, 3, 1, 100);
  put_u32(76, 0);
  put_u32(80, num);
  put_u32(84, den);
  put_u32(88, 1);
  put_u32(92, 1);

  std::ofstream out(path, std::ios::binary);
  Require(bool(out), "Failed to write test EXIF JPEG");
  const uint16_t seg_len = static_cast<uint16_t>(app1.size() + 2);
  const uint8_t soi_app1[4] = {0xFF, 0xD8, 0xFF, 0xE1};
  const uint8_t len_be[2] = {uint8_t((seg_len >> 8) & 0xffu), uint8_t(seg_len & 0xffu)};
  const uint8_t eoi[2] = {0xFF, 0xD9};
  out.write(reinterpret_cast<const char*>(soi_app1), 4);
  out.write(reinterpret_cast<const char*>(len_be), 2);
  out.write(reinterpret_cast<const char*>(app1.data()), static_cast<std::streamsize>(app1.size()));
  out.write(reinterpret_cast<const char*>(eoi), 2);
}


inline void WriteSyntheticLas12Format2(const fs::path& path, const Eigen::Vector3d& origin,
                                 const Eigen::Vector3d& scale,
                                 const std::vector<LasPoint>& records) {
  Eigen::Vector3d lo = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
  Eigen::Vector3d hi = Eigen::Vector3d::Constant(-std::numeric_limits<double>::infinity());
  for (const auto& r : records) {
    const Eigen::Vector3d w =
        Eigen::Vector3d(r.raw[0], r.raw[1], r.raw[2]).cwiseProduct(scale) + origin;
    lo = lo.cwiseMin(w);
    hi = hi.cwiseMax(w);
  }
  if (records.empty()) {
    lo = hi = origin;
  }
  std::array<uint8_t, 227> hdr{};
  std::memcpy(hdr.data(), "LASF", 4);
  hdr[24] = 1;
  hdr[25] = 2;
  const uint16_t hdr_size = 227;
  const uint32_t offset = 227;
  const uint8_t format = 2;
  const uint16_t rec_size = 26;
  const uint32_t count = static_cast<uint32_t>(records.size());
  std::memcpy(hdr.data() + 94, &hdr_size, 2);
  std::memcpy(hdr.data() + 96, &offset, 4);
  hdr[104] = format;
  std::memcpy(hdr.data() + 105, &rec_size, 2);
  std::memcpy(hdr.data() + 107, &count, 4);
  for (int i = 0; i < 3; ++i) {
    std::memcpy(hdr.data() + 131 + 8 * i, &scale[i], 8);
    std::memcpy(hdr.data() + 155 + 8 * i, &origin[i], 8);
    std::memcpy(hdr.data() + 179 + 16 * i, &hi[i], 8);
    std::memcpy(hdr.data() + 187 + 16 * i, &lo[i], 8);
  }
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary);
  Require(bool(out), "Failed to open synthetic LAS output");
  out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
  for (const auto& r : records) {
    std::array<uint8_t, 26> rec{};
    for (int j = 0; j < 3; ++j)
      std::memcpy(rec.data() + 4 * j, &r.raw[j], 4);
    rec[15] = r.classification;
    for (int j = 0; j < 3; ++j)
      std::memcpy(rec.data() + 20 + 2 * j, &r.rgb[j], 2);
    out.write(reinterpret_cast<const char*>(rec.data()), static_cast<std::streamsize>(rec.size()));
  }
  out.close();
  Require(bool(out), "Failed to flush synthetic LAS output");
}


inline void WriteSyntheticLas12Format3(const fs::path& path, const Eigen::Vector3d& origin,
                                       const Eigen::Vector3d& scale,
                                       const std::vector<LasPoint>& records) {
  Eigen::Vector3d lo = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
  Eigen::Vector3d hi = Eigen::Vector3d::Constant(-std::numeric_limits<double>::infinity());
  for (const auto& r : records) {
    const Eigen::Vector3d w =
        Eigen::Vector3d(r.raw[0], r.raw[1], r.raw[2]).cwiseProduct(scale) + origin;
    lo = lo.cwiseMin(w);
    hi = hi.cwiseMax(w);
  }
  if (records.empty()) {
    lo = hi = origin;
  }
  std::array<uint8_t, 227> hdr{};
  std::memcpy(hdr.data(), "LASF", 4);
  hdr[24] = 1;
  hdr[25] = 2;
  const uint16_t hdr_size = 227;
  const uint32_t offset = 227;
  const uint8_t format = 3;
  const uint16_t rec_size = 34;
  const uint32_t count = static_cast<uint32_t>(records.size());
  std::memcpy(hdr.data() + 94, &hdr_size, 2);
  std::memcpy(hdr.data() + 96, &offset, 4);
  hdr[104] = format;
  std::memcpy(hdr.data() + 105, &rec_size, 2);
  std::memcpy(hdr.data() + 107, &count, 4);
  for (int i = 0; i < 3; ++i) {
    std::memcpy(hdr.data() + 131 + 8 * i, &scale[i], 8);
    std::memcpy(hdr.data() + 155 + 8 * i, &origin[i], 8);
    std::memcpy(hdr.data() + 179 + 16 * i, &hi[i], 8);
    std::memcpy(hdr.data() + 187 + 16 * i, &lo[i], 8);
  }
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary);
  Require(bool(out), "Failed to open synthetic LAS format-3 output");
  out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
  for (const auto& r : records) {
    std::array<uint8_t, 34> rec{};
    for (int j = 0; j < 3; ++j)
      std::memcpy(rec.data() + 4 * j, &r.raw[j], 4);
    rec[15] = r.classification;
    std::memcpy(rec.data() + 20, &r.gps_time, 8);
    for (int j = 0; j < 3; ++j)
      std::memcpy(rec.data() + 28 + 2 * j, &r.rgb[j], 2);
    out.write(reinterpret_cast<const char*>(rec.data()), static_cast<std::streamsize>(rec.size()));
  }
  out.close();
  Require(bool(out), "Failed to flush synthetic LAS format-3 output");
}


// Registered test entry points
void TestCameraKB8ProjectRayAndJacobian();
void TestSO3RodriguesAndLeftJacobian();
void TestShutterMotionRoundtripAndSyntheticBA();
void TestRefineTrackPointDampingAndNearParallel();
void TestRigExtrinsicSyncAndAsyncWithOutliers();
void TestShutterMotionJsonRoundtrip();
void TestCoreImageCodecJpegPng16BitRoundtrip();
void TestCoreImageOpsResizeMorphCcBoxSobelDistance();
void TestSolversLambdaTwistP3PAndRecoverPose();
void TestCorePlatformPathContainsAndSrgbToLin();
void TestGpuDeviceBufferStreamCopyRoundtrip();
void TestCameraMaskPureCoreImageOutput();
void TestAlignmentAcceptanceDecoupledSupport();
void TestPhotometricCalibrationUntiedAndPerLensExif();
void TestExportNormalizedJpegStripsExif();
void TestExportNormalizedJpegHighlightSafeWb();
void TestMonocularLasNormalFusionAndDepthAlignment();
void TestRecolorPlyDiffuseRejectsSkyCorner();
void TestRecolorPlyDiffuseThinWallSingleSideHemisphere();
void TestCameraCalibInputsAndValidation();
void TestSceneBundleRoundtripAndBounds();
void TestLasReachCacheBitExactPlyParity();
void TestLasRecheckMatchesBruteForce();
void TestColmapIOBinaryRoundtrip();
void TestGpuSelectionAutoAndInvalidIndex();
void TestImageCodecColorRgbAndFastPngFilter();
void TestCropJpegMcuHeaderMatchesLibjpeg();
void TestCropVignettingMapMatchesLut();
void TestSupervisionFootprintOrMatchesAreaResize();
void TestSupervisionIndoorOutOfBoxMapsStaticOnlyToIgnore();
void TestSupervisionOutdoorBelowHorizonNoLasValleyGuard();
void TestSupervisionLasSolidBridgesCloseWallsGuardsGlassAndFoliage();
void TestLasPlyParallelAndInMemoryRecolorParity();
void TestSupervisionGpuFp32ProjectNearestParity();
void TestSupervisionGpuDedupVoxelCentroids();
void TestCacheReadFeatureRetrievalParityAndErrors();
void TestCoreImageOpsBoxFilterReferenceParityAndEdgeCases();
void TestModelFilterSubsetMatchesFullFilter();
void TestOptimizationLocalVariableImagesFastPointLookup();
void TestSupervisionGpuTiledMultiCameraParity();
void TestCeresExplicitSchurCudaParity();
void TestSupervisionLasCachePlanAndFallback();
void TestSupervisionLasProjSparsePackParity();
void TestLasExportLasPlyHashReduceParity();
void TestStaticMasksFusedDownsampleParity();
void TestFrontendRimSemanticAndTemporalFill();
void TestKeypointDetectorBorderAndRuntimeParsing();
void TestSupervisionRequantizeDepthAfterMasking();
void TestRigLinkWorldOriginTranslationInvariance();
void TestShutterMergeSplitTracksRespectsConflictAndReprojGate();
void TestStaticMasksRigOccluderUnitSobelScale();
void TestStaticMasksJudgeSpanShareAndRestoreDilation();
void TestSupervisionLasSolidPinholeMidRangeAndFullResSkyRim();
void TestStaticMasksSkyBoundaryProtectsWhitePillarsAndRescuesWires();
void TestDynamicLasFilterSyncMaskNearCamAndClockFallback();
void TestSupervisionGpuSurfelPlaneSnap();
void TestConnectedCleanLasDepthProtectsBackgroundFromSingleStray();
void TestSparseVerifiedLasDepthAndDecoupledNormals();
void TestMonocularSinglePassDecodeSkyInvalidSeparationAndLetterbox();
void TestCountsAllowsDecoupledSparseDepthAndDenseNormals();
void TestSurfelStrayPointsSkipProjection();
void TestSupervisionGpuSubpixelSurfelNormalAndDepth();
void TestExportLasPlyCullsIsolatedStrayPoints();
void TestOptimizationPlaneGatePullsDriftedWallAndBoundsOutlier();
void TestAlignmentThinWallPlanesAndClutterRejection();
void TestLasDriftWarpHalfSpaceSeparationAndGates();
void TestExportLasPlyCoverageFirstAndOrientationInvariance();
void TestSolversP3PAndRobustSimilarityEdgeCases();
void TestVerifyKnownRotationUsesFreePoseInliers();
void TestEstimateImuTimeOffsetRecoversLargeOffset();
void TestBuildRigFramesGlitchFilteringAndMotionStats();
void TestGuidedRegisterStalledGrowsPointsAndCenters();
void TestLasPlyPreservesWarpedBoundsBeyondHeader();
void TestSmoothWbChannelTridiagonalMatchesDense();
void TestOptimizationRelativeNavAndCauchyGlobalAnchor();
void TestSfmLocalNavigationTargetTracksSmoothDrift();
void TestAlignmentThinWallCoarseVoxelAndDriftAwareCleanup();
void TestVerificationUnitRayFivePointAndTriangulateWideFov();
void TestVerificationHandEyeRejectsPlanarMotionAccepts3D();
void TestShutterNativeRollingShutterCleanupWithoutRectification();
void TestAlignmentLasPlaneIndexParityAndDistanceGate();
void TestShutterPolishPlaneHysteresisAndMergeGate();
void TestOptimizationGlobalNavResistsOpenChainBow();
void TestAlignmentBentSlamDriftUpToFiveMeters();
void TestShutterPerImageValidationSceneFloor();
void TestSfmMinMetricRangeRejectsZeroBaselineNearPoints();
void TestShutterReanchorRigOutliersBentSlamAndCoherentBlock();
void TestPhotometricBlindLasVerificationAndNormalFusion();
void TestOptimizationPlaneDepthGuardAndConsecutiveSeamAudit();
void TestRigHeaderAndVerifiedPairSeamAudit();
void TestOptimizationSoftRigAndBodyRelativePosition();
void TestShutterProbabilisticVelocityStationaryAndAccel();
void TestExplicitSchurBorderedClusterPrecondSpdAndParity();
void TestGlobalRotationAveragingLoopOutliersImuAndRig();
void TestGlobalPositioningAllSevenRegimes();
void TestGlobalSfmEndToEndSyncAndAsyncRig();
void TestGlobalSfmPeriodicSpatialAliasing();
void TestCorePrepareSquareModelInput();
void TestFrontendMasksSmallProbPostProcessAndClassIsolation();
void TestGpuBaPackingAndPriorSubproblemParity();
void TestGpuBaNormalEquationsMatchCeres6DAnd12D();
void TestGpuBaSpMvSolversAndBackSubstituteParity();
void TestGpuBaEndToEndConvergenceBoundsAndFallback();
void TestGpuBaDeviceSidePcgParityAndBreakdownGuard();
void TestBatch1CropLasPngAndDeliveryRegressions();
void TestBatch2AlgorithmAndCudaRegressions();
void TestBatch3DeliveryCheckBundleAndInvariants();
void TestBatch4P2EdgeCasesAndRegressions();
void TestShutterSelectBaTracksCoversReadoutBands();
void TestCleanupRangeScaledSigmaAndTwoViewPlaneRetention();
void TestPhotometricActiveLightInverseSquareDecoupling();
void TestLasDriftWarpLocalSe3AndChordBoresight();
void TestA4GroundingMovableMirrorAndStaticMotionJudge();
void TestA4SeeThroughBlocksThroughGlassLasAndPreservesOpaque();
void TestA5RecolorVisibilityFirstTier2AndDiffuseDepth();
void TestA6ExtendedCloseupScaleAndHighSupportFoliageGate();
void TestB1SinglePassSurfelReuseAndDynamicFilterParity();
void TestB2SkyRefineCudaParityAndPoolConcurrency();
void TestB3GsmkMaskCodecAndPrecomputedSupervisionPhotos();
void TestB4RecheckLasFeaturesAndTracksParity();
void TestSupervisionMapGsdGsnCodecAndChecks();
void TestInitShardsExportVerifyAndCorruptionChecks();
void TestDiffuseRecolorGpuCpuRollingShutterAndPagedParity();
void TestStaticMasksCompactBuffersAndLifecycle();
void TestHardwareProfileAdaptiveBudgetsAndResolution();
void TestFrontendFusedComposeFullMaskBitExactParity();
void TestCoreIoFeatureCacheV2Fp16RoundTripAndV1Reject();
void TestGpuNvJpegDecodeEncodeFallbackAndMarkerHygiene();
void TestGpuPhotometricNormalizeAndSupervisionDownsampleParity();
void TestSupervisionOutdoorOutOfBoxDemotesSolidToTransitionOnly();
void TestSupervisionWritePoolDrainAllNeverDropsLastResultOrError();
void TestDynamicLasFilterMultiEpisodeVoxelAndStaticOcclusion();
void TestSupervisionLasSolidFretworkPassthroughAndBlindGlareVeto();

}  // namespace geosun
