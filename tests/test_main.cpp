#include "test_common.h"

int main(int argc, char** argv) {
  struct Case {
    const char* name;
    void (*fn)();
  };
  const std::vector<Case> cases = {
      {"CameraKB8_ProjectRayAndJacobian", geosun::TestCameraKB8ProjectRayAndJacobian},
      {"SO3_RodriguesAndLeftJacobian", geosun::TestSO3RodriguesAndLeftJacobian},
      {"ShutterMotion_RoundtripAndSyntheticBA", geosun::TestShutterMotionRoundtripAndSyntheticBA},
      {"RefineTrackPoint_DampingAndNearParallel", geosun::TestRefineTrackPointDampingAndNearParallel},
      {"RigExtrinsic_SyncAndAsyncWithOutliers", geosun::TestRigExtrinsicSyncAndAsyncWithOutliers},
      {"ShutterMotion_JsonRoundtrip", geosun::TestShutterMotionJsonRoundtrip},
      {"CoreImage_CodecJpegPng16BitRoundtrip", geosun::TestCoreImageCodecJpegPng16BitRoundtrip},
      {"CoreImageOps_ResizeMorphCcBoxSobelDistance", geosun::TestCoreImageOpsResizeMorphCcBoxSobelDistance},
      {"Solvers_LambdaTwistP3PAndRecoverPose", geosun::TestSolversLambdaTwistP3PAndRecoverPose},
      {"CorePlatform_PathContainsAndSrgbToLin", geosun::TestCorePlatformPathContainsAndSrgbToLin},
      {"GpuDevice_BufferStreamCopyRoundtrip", geosun::TestGpuDeviceBufferStreamCopyRoundtrip},
      {"CameraMask_PureCoreImageOutput", geosun::TestCameraMaskPureCoreImageOutput},
      {"Alignment_AcceptanceDecoupledSupport", geosun::TestAlignmentAcceptanceDecoupledSupport},
      {"Photometric_UntiedAndPerLensExif", geosun::TestPhotometricCalibrationUntiedAndPerLensExif},
      {"ExportNormalizedJpeg_StripsExif", geosun::TestExportNormalizedJpegStripsExif},
      {"ExportNormalizedJpeg_HighlightSafeWb", geosun::TestExportNormalizedJpegHighlightSafeWb},
      {"Monocular_LasNormalFusionAndDepthAlignment", geosun::TestMonocularLasNormalFusionAndDepthAlignment},
      {"RecolorPlyDiffuse_RejectsSkyCorner", geosun::TestRecolorPlyDiffuseRejectsSkyCorner},
      {"RecolorPlyDiffuse_ThinWallSingleSideHemisphere", geosun::TestRecolorPlyDiffuseThinWallSingleSideHemisphere},
      {"CameraCalib_InputsAndValidation", geosun::TestCameraCalibInputsAndValidation},
      {"SceneBundle_RoundtripAndBounds", geosun::TestSceneBundleRoundtripAndBounds},
      {"LasReachCache_BitExactPlyParity", geosun::TestLasReachCacheBitExactPlyParity},
      {"LasRecheck_MatchesBruteForce", geosun::TestLasRecheckMatchesBruteForce},
      {"ColmapIO_BinaryRoundtrip", geosun::TestColmapIOBinaryRoundtrip},
      {"GpuSelection_AutoAndInvalidIndex", geosun::TestGpuSelectionAutoAndInvalidIndex},
      {"ImageCodec_ColorRgbAndFastPngFilter", geosun::TestImageCodecColorRgbAndFastPngFilter},
      {"Crop_JpegMcuHeaderMatchesLibjpeg", geosun::TestCropJpegMcuHeaderMatchesLibjpeg},
      {"Crop_VignettingMapMatchesLut", geosun::TestCropVignettingMapMatchesLut},
      {"Supervision_FootprintOrMatchesAreaResize", geosun::TestSupervisionFootprintOrMatchesAreaResize},
      {"Supervision_IndoorOutOfBoxMapsStaticOnlyToIgnore", geosun::TestSupervisionIndoorOutOfBoxMapsStaticOnlyToIgnore},
      {"Supervision_OutdoorBelowHorizonNoLasValleyGuard", geosun::TestSupervisionOutdoorBelowHorizonNoLasValleyGuard},
      {"Supervision_LasSolidBridgesCloseWallsGuardsGlassAndFoliage", geosun::TestSupervisionLasSolidBridgesCloseWallsGuardsGlassAndFoliage},
      {"LasPly_ParallelAndInMemoryRecolorParity", geosun::TestLasPlyParallelAndInMemoryRecolorParity},
      {"SupervisionGpu_Fp32ProjectNearestParity", geosun::TestSupervisionGpuFp32ProjectNearestParity},
      {"SupervisionGpu_DedupVoxelCentroids", geosun::TestSupervisionGpuDedupVoxelCentroids},
      {"Cache_ReadFeatureRetrievalParityAndErrors", geosun::TestCacheReadFeatureRetrievalParityAndErrors},
      {"CoreImageOps_BoxFilterReferenceParityAndEdgeCases", geosun::TestCoreImageOpsBoxFilterReferenceParityAndEdgeCases},
      {"Model_FilterSubsetMatchesFullFilter", geosun::TestModelFilterSubsetMatchesFullFilter},
      {"Optimization_LocalVariableImagesFastPointLookup", geosun::TestOptimizationLocalVariableImagesFastPointLookup},
      {"SupervisionGpu_TiledMultiCameraParity", geosun::TestSupervisionGpuTiledMultiCameraParity},
      {"Ceres_ExplicitSchurCudaParity", geosun::TestCeresExplicitSchurCudaParity},
      {"Supervision_LasCachePlanAndFallback", geosun::TestSupervisionLasCachePlanAndFallback},
      {"Supervision_LasProjSparsePackParity", geosun::TestSupervisionLasProjSparsePackParity},
      {"Las_ExportLasPlyHashReduceParity", geosun::TestLasExportLasPlyHashReduceParity},
      {"StaticMasks_FusedDownsampleParity", geosun::TestStaticMasksFusedDownsampleParity},
      {"Frontend_RimSemanticAndTemporalFill", geosun::TestFrontendRimSemanticAndTemporalFill},
      {"KeypointDetector_BorderAndRuntimeParsing", geosun::TestKeypointDetectorBorderAndRuntimeParsing},
      {"Supervision_RequantizeDepthAfterMasking", geosun::TestSupervisionRequantizeDepthAfterMasking},
      {"RigLink_WorldOriginTranslationInvariance", geosun::TestRigLinkWorldOriginTranslationInvariance},
      {"Shutter_MergeSplitTracksRespectsConflictAndReprojGate", geosun::TestShutterMergeSplitTracksRespectsConflictAndReprojGate},
      {"StaticMasks_RigOccluderUnitSobelScale", geosun::TestStaticMasksRigOccluderUnitSobelScale},
      {"StaticMasks_JudgeSpanShareAndRestoreDilation", geosun::TestStaticMasksJudgeSpanShareAndRestoreDilation},
      {"Supervision_LasSolidPinholeMidRangeAndFullResSkyRim", geosun::TestSupervisionLasSolidPinholeMidRangeAndFullResSkyRim},
      {"StaticMasks_SkyBoundaryProtectsWhitePillarsAndRescuesWires", geosun::TestStaticMasksSkyBoundaryProtectsWhitePillarsAndRescuesWires},
      {"DynamicLasFilter_SyncMaskNearCamAndClockFallback", geosun::TestDynamicLasFilterSyncMaskNearCamAndClockFallback},
      {"SupervisionGpu_SurfelPlaneSnapReducesShallowBias", geosun::TestSupervisionGpuSurfelPlaneSnap},
      {"Monocular_ConnectedCleanLasDepthProtectsBackground", geosun::TestConnectedCleanLasDepthProtectsBackgroundFromSingleStray},
      {"Monocular_SparseVerifiedLasDepthAndDecoupledNormals", geosun::TestSparseVerifiedLasDepthAndDecoupledNormals},
      {"Monocular_SinglePassDecodeSkyInvalidSeparationAndLetterbox", geosun::TestMonocularSinglePassDecodeSkyInvalidSeparationAndLetterbox},
      {"Supervision_CountsAllowsDecoupledSparseDepthAndDenseNormals", geosun::TestCountsAllowsDecoupledSparseDepthAndDenseNormals},
      {"SupervisionGpu_SurfelStrayPointsSkipProjection", geosun::TestSurfelStrayPointsSkipProjection},
      {"SupervisionGpu_SubpixelSurfelNormalAndDepth", geosun::TestSupervisionGpuSubpixelSurfelNormalAndDepth},
      {"LasPly_CullsIsolatedStrayPoints", geosun::TestExportLasPlyCullsIsolatedStrayPoints},
      {"Optimization_PlaneGatePullsDriftedWallAndBoundsOutlier", geosun::TestOptimizationPlaneGatePullsDriftedWallAndBoundsOutlier},
      {"Alignment_ThinWallPlanesAndClutterRejection", geosun::TestAlignmentThinWallPlanesAndClutterRejection},
      {"LasDriftWarp_HalfSpaceSeparationAndGates", geosun::TestLasDriftWarpHalfSpaceSeparationAndGates},
      {"LasPly_CoverageFirstAndOrientationInvariance", geosun::TestExportLasPlyCoverageFirstAndOrientationInvariance},
      {"Solvers_P3PAndRobustSimilarityEdgeCases", geosun::TestSolversP3PAndRobustSimilarityEdgeCases},
      {"Verification_KnownRotationUsesFreePoseInliers", geosun::TestVerifyKnownRotationUsesFreePoseInliers},
      {"Scene_EstimateImuTimeOffsetRecoversLargeOffset", geosun::TestEstimateImuTimeOffsetRecoversLargeOffset},
      {"Shutter_BuildRigFramesGlitchesAndMotionStats", geosun::TestBuildRigFramesGlitchFilteringAndMotionStats},
      {"Sfm_GuidedRegisterStalledGrowsPointsAndCenters", geosun::TestGuidedRegisterStalledGrowsPointsAndCenters},
      {"LasPly_PreservesWarpedBoundsBeyondHeader", geosun::TestLasPlyPreservesWarpedBoundsBeyondHeader},
      {"Photometric_SmoothWbTridiagonalMatchesDense", geosun::TestSmoothWbChannelTridiagonalMatchesDense},
      {"Optimization_RelativeNavAndCauchyGlobalAnchor", geosun::TestOptimizationRelativeNavAndCauchyGlobalAnchor},
      {"Sfm_LocalNavigationTargetTracksSmoothDrift", geosun::TestSfmLocalNavigationTargetTracksSmoothDrift},
      {"Alignment_ThinWallCoarseVoxelAndDriftAwareCleanup", geosun::TestAlignmentThinWallCoarseVoxelAndDriftAwareCleanup},
      {"Verification_UnitRayFivePointAndTriangulateWideFov", geosun::TestVerificationUnitRayFivePointAndTriangulateWideFov},
      {"Verification_HandEyeRejectsPlanarMotionAccepts3D", geosun::TestVerificationHandEyeRejectsPlanarMotionAccepts3D},
      {"Shutter_NativeRollingShutterCleanupWithoutRectification", geosun::TestShutterNativeRollingShutterCleanupWithoutRectification},
      {"Alignment_LasPlaneIndexParityAndDistanceGate", geosun::TestAlignmentLasPlaneIndexParityAndDistanceGate},
      {"Shutter_PolishPlaneHysteresisAndMergeGate", geosun::TestShutterPolishPlaneHysteresisAndMergeGate},
      {"Optimization_GlobalNavResistsOpenChainBow", geosun::TestOptimizationGlobalNavResistsOpenChainBow},
      {"Alignment_BentSlamDriftUpToFiveMeters", geosun::TestAlignmentBentSlamDriftUpToFiveMeters},
      {"Shutter_PerImageValidationSceneFloor", geosun::TestShutterPerImageValidationSceneFloor},
      {"Sfm_MinMetricRangeRejectsZeroBaselineNearPoints", geosun::TestSfmMinMetricRangeRejectsZeroBaselineNearPoints},
      {"Shutter_ReanchorRigOutliersBentSlamAndCoherentBlock", geosun::TestShutterReanchorRigOutliersBentSlamAndCoherentBlock},
      {"Monocular_PhotometricBlindLasVerificationAndNormalFusion", geosun::TestPhotometricBlindLasVerificationAndNormalFusion},
      {"Optimization_PlaneDepthGuardAndConsecutiveSeamAudit", geosun::TestOptimizationPlaneDepthGuardAndConsecutiveSeamAudit},
      {"Rig_HeaderAndVerifiedPairSeamAudit", geosun::TestRigHeaderAndVerifiedPairSeamAudit},
      {"Optimization_SoftRigAndBodyRelativePosition", geosun::TestOptimizationSoftRigAndBodyRelativePosition},
      {"Shutter_ProbabilisticVelocityStationaryAndAccel", geosun::TestShutterProbabilisticVelocityStationaryAndAccel},
      {"Ceres_ExplicitSchurBorderedClusterPrecondSpdAndParity", geosun::TestExplicitSchurBorderedClusterPrecondSpdAndParity},
      {"GlobalSfm_RotationAveragingLoopOutliersImuAndRig", geosun::TestGlobalRotationAveragingLoopOutliersImuAndRig},
      {"GlobalSfm_PositioningAllSevenRegimes", geosun::TestGlobalPositioningAllSevenRegimes},
      {"GlobalSfm_EndToEndSyncAsyncAndDisconnected", geosun::TestGlobalSfmEndToEndSyncAndAsyncRig},
      {"GlobalSfm_PeriodicSpatialAliasingAndNegativeControls", geosun::TestGlobalSfmPeriodicSpatialAliasing},
      {"Core_PrepareSquareModelInput", geosun::TestCorePrepareSquareModelInput},
      {"Frontend_MasksSmallProbPostProcessAndClassIsolation", geosun::TestFrontendMasksSmallProbPostProcessAndClassIsolation},
      {"GpuBa_PackingAndPriorSubproblemParity", geosun::TestGpuBaPackingAndPriorSubproblemParity},
      {"GpuBa_NormalEquationsMatchCeres6DAnd12D", geosun::TestGpuBaNormalEquationsMatchCeres6DAnd12D},
      {"GpuBa_SpMvSolversAndBackSubstituteParity", geosun::TestGpuBaSpMvSolversAndBackSubstituteParity},
      {"GpuBa_EndToEndConvergenceBoundsAndFallback", geosun::TestGpuBaEndToEndConvergenceBoundsAndFallback},
      {"GpuBa_DeviceSidePcgParityAndBreakdownGuard", geosun::TestGpuBaDeviceSidePcgParityAndBreakdownGuard},
      {"Batch1_CropLasPngAndDeliveryRegressions", geosun::TestBatch1CropLasPngAndDeliveryRegressions},
      {"Batch2_AlgorithmAndCudaRegressions", geosun::TestBatch2AlgorithmAndCudaRegressions},
      {"Batch3_DeliveryCheckBundleAndInvariants", geosun::TestBatch3DeliveryCheckBundleAndInvariants},
      {"Batch4_P2EdgeCasesAndRegressions", geosun::TestBatch4P2EdgeCasesAndRegressions},
      {"Shutter_SelectBaTracksCoversReadoutBands", geosun::TestShutterSelectBaTracksCoversReadoutBands},
      {"Cleanup_RangeScaledSigmaAndTwoViewPlaneRetention", geosun::TestCleanupRangeScaledSigmaAndTwoViewPlaneRetention},
      {"Photometric_ActiveLightInverseSquareDecoupling", geosun::TestPhotometricActiveLightInverseSquareDecoupling},
      {"LasDriftWarp_LocalSe3AndChordBoresight", geosun::TestLasDriftWarpLocalSe3AndChordBoresight},
      {"Grounding_MovableMirrorAndPositiveMotionJudge", geosun::TestA4GroundingMovableMirrorAndStaticMotionJudge},
      {"Supervision_SeeThroughBlocksThroughGlassLas", geosun::TestA4SeeThroughBlocksThroughGlassLasAndPreservesOpaque},
      {"RecolorPlyDiffuse_VisibilityFirstTier2AndDiffuseDepth", geosun::TestA5RecolorVisibilityFirstTier2AndDiffuseDepth},
      {"Monocular_ExtendedCloseupScaleAndHighSupportFoliageGate", geosun::TestA6ExtendedCloseupScaleAndHighSupportFoliageGate},
      {"Supervision_SinglePassSurfelReuseAndDynamicFilterParity", geosun::TestB1SinglePassSurfelReuseAndDynamicFilterParity},
      {"StaticMasks_SkyRefineCudaParityAndPoolConcurrency", geosun::TestB2SkyRefineCudaParityAndPoolConcurrency},
      {"CoreIo_GsmkMaskCodecAndPrecomputedSupervisionPhotos", geosun::TestB3GsmkMaskCodecAndPrecomputedSupervisionPhotos},
      {"CoreIo_B4RecheckLasFeaturesAndTracksParity", geosun::TestB4RecheckLasFeaturesAndTracksParity},
      {"CoreIo_SupervisionMapGsdGsnCodecAndChecks", geosun::TestSupervisionMapGsdGsnCodecAndChecks},
      {"CoreIo_InitShardsExportVerifyAndCorruptionChecks", geosun::TestInitShardsExportVerifyAndCorruptionChecks},
      {"CoreIo_DiffuseRecolorGpuCpuRollingShutterAndPagedParity", geosun::TestDiffuseRecolorGpuCpuRollingShutterAndPagedParity},
      {"StaticMasks_CompactBuffersAndLifecycle", geosun::TestStaticMasksCompactBuffersAndLifecycle},
      {"CoreIo_HardwareProfileAdaptiveBudgetsAndResolution",
       geosun::TestHardwareProfileAdaptiveBudgetsAndResolution},
      {"Frontend_FusedComposeFullMaskBitExactParity",
       geosun::TestFrontendFusedComposeFullMaskBitExactParity},
      {"CoreIo_FeatureCacheV2Fp16RoundTripAndV1Reject",
       geosun::TestCoreIoFeatureCacheV2Fp16RoundTripAndV1Reject},
      {"Gpu_NvJpegDecodeEncodeFallbackAndMarkerHygiene",
       geosun::TestGpuNvJpegDecodeEncodeFallbackAndMarkerHygiene},
      {"Gpu_PhotometricNormalizeAndSupervisionDownsampleParity",
       geosun::TestGpuPhotometricNormalizeAndSupervisionDownsampleParity},
      {"Supervision_OutdoorOutOfBoxDemotesSolidToTransitionOnly",
       geosun::TestSupervisionOutdoorOutOfBoxDemotesSolidToTransitionOnly},
      {"Supervision_WritePoolDrainAllNeverDropsLastResultOrError",
       geosun::TestSupervisionWritePoolDrainAllNeverDropsLastResultOrError},
      {"DynamicLasFilter_MultiEpisodeVoxelAndStaticOcclusion",
       geosun::TestDynamicLasFilterMultiEpisodeVoxelAndStaticOcclusion},
      {"Supervision_LasSolidFretworkPassthroughAndBlindGlareVeto",
       geosun::TestSupervisionLasSolidFretworkPassthroughAndBlindGlareVeto},
  };

  std::string filter;
  bool list_only = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--list") {
      list_only = true;
    } else if (arg == "--filter" && i + 1 < argc) {
      filter = argv[++i];
    } else if (arg.rfind("--filter=", 0) == 0) {
      filter = arg.substr(9);
    } else {
      std::cerr << "Unknown test runner option: " << arg << "\n"
                << "Usage: geosunpre_tests [--list] [--filter SUBSTR]\n";
      return 2;
    }
  }

  if (list_only) {
    for (const auto& c : cases) {
      if (filter.empty() || std::string(c.name).find(filter) != std::string::npos)
        std::cout << c.name << '\n';
    }
    return 0;
  }

  size_t ran = 0, failed = 0;
  std::vector<std::string> failed_names;
  for (const auto& c : cases) {
    if (!filter.empty() && std::string(c.name).find(filter) == std::string::npos)
      continue;
    ++ran;
    try {
      c.fn();
      std::cout << "[PASS] " << c.name << '\n';
    } catch (const std::exception& e) {
      ++failed;
      failed_names.push_back(c.name);
      std::cerr << "[FAIL] " << c.name << ": " << e.what() << '\n';
    } catch (...) {
      ++failed;
      failed_names.push_back(c.name);
      std::cerr << "[FAIL] " << c.name << ": unknown exception\n";
    }
  }
  if (ran == 0) {
    std::cerr << "No tests matched filter '" << filter << "'\n";
    return 1;
  }
  std::cout << "Summary: " << (ran - failed) << "/" << ran << " passed";
  if (failed > 0) {
    std::cout << ", " << failed << " failed:";
    for (const auto& n : failed_names)
      std::cout << ' ' << n;
  }
  std::cout << '\n';
  return failed == 0 ? 0 : 1;
}
