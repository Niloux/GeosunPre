# GeosunPre & GeosunSplat v1.2.4 Controlled Subtraction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Archive the regressed `v2` clean-room branches in both repos (`archive/v2-cleanroom`), rebuild `v2` from `v1.2.4`, backport 5 verified `GeosunPre` physical/engineering fixes, and execute M1–M4 controlled subtraction + darkroom GUI migration on `GeosunSplat v1.2.4` with zero change to core training mathematics.

**Architecture:** `GeosunPre` stays on `v1.2.4`'s `SceneBundle v2` loose-file contract while cherry-picking only orthogonal verified fixes (`RigLink`/shutter merge, 8× Sobel scale, close-range LAS wall bridge, depth requantization, P0–P2 fixes). `GeosunSplat` keeps `v1.2.4`'s entire proven training kernel (`MRNF`, `gsplat` 3DGUT + 2-lobe `SphericalBeta`, `CalibrationCorrection`, `GrazingSurfelPrior`, `CornerWedges`, `DepthAnchor`, `PPISP`/`BilateralGrid`/`CameraVeilingGlare`, §22 `behind_surface`/`free_space`, `color_variance`, `depth_distortion`) and `src/core/tensor` container untouched in math, while removing dead LFS bypasses/strategies, replacing `external/nvImageCodec` with native `nvJPEG`, consolidating Windows-only layout and `geosun::splat` namespaces, and porting `archive/v2-cleanroom`'s 3-column darkroom GUI shell.

**Tech Stack:** C++17 (`GeosunPre`), C++23 (`GeosunSplat`), CUDA 12.8+ / `nvJPEG`, Win32 / Direct3D 11 / ImGui 1.93 / DXGI, Ninja + MSVC x64 (`/W4`), vcpkg, GoogleTest / CTest.

**Spec:** [docs/superpowers/specs/2026-12-19-v124-controlled-subtraction-design.md](../specs/2026-12-19-v124-controlled-subtraction-design.md)

## Global Constraints

- **Zero training-math drift:** Do not alter any `GeosunSplat v1.2.4` `mrnf_defaults()` training loss, regularizer, optimizer step, sampling order, `CalibrationCorrection`, `GrazingSurfelPrior`, `CornerWedges`, or default hyperparameter.
- **No Phase 0 / automated long training sweeps:** Engineering gates are zero-warning `/W4` builds across all presets, 100% CTest pass, and Delivery CLI smoke checks; real-scene visual/3D acceptance is performed by the human partner.
- **Protect existing data:** `input/` and `models/` are read-only; existing `work/` and `output/` directories must never be modified or deleted.
- **Local Git only:** Never force-push or push to `origin/v2` unless explicitly asked; keep only `main` (`v1.2.4`) and `v2` (rebuilt `2.0.0`) plus local tag `archive/v2-cleanroom`.
- **Windows x64 MSVC UTF-8 build rule (`GeosunSplat`):** Always initialize MSVC x64 (`vcvars64.bat`), run `chcp 65001`, and pass `-DENABLE_COMPILER_CACHE=OFF` so Ninja tracks `/showIncludes` dependencies accurately on Chinese Windows.
- **External delivery contracts preserved:** `gs_pre.exe`, `geosun_sdk.dll`, `gs_train.exe` (`GSPLAT_DELIVERY_MODE=1`), `.ply`/`.sog` outputs, and `SceneBundle v2` stay 100% compatible with `v1.2.4`.
- **Dual-repo version sync:** Both repos set `PROJECT_VERSION` to `2.0.0` on rebuilt `v2`; `main` stays `1.2.4`.

## Review Focus

1. **Non-alpha JPEG black-corner masking (`corner_wedges`):** Pruning dead bypasses in M1 must keep `corner_wedges` active unconditionally for JPEG training images without alpha (pinned by unit test in Task 4).
2. **Standalone GUI viewer rendering external SH-3 `.ply`/`.sog`:** Removing `sh_degree > 0` from training/export must preserve `SplatData::shN`, `SphericalHarmonicsCUDA.cu`, and PLY/SOG reading so external SH-3 assets load and render accurately (pinned by unit test in Task 4 and re-verified in Task 8).
3. **Bit-exact 16-bit sidecar caching & RGB decode parity after removing `nvImageCodec`:** Replacing JPEG2000/nvImageCodec must not corrupt 16-bit depth/mask/normal sidecars or shift RGB `[0,1]` channel/resize values vs `libjpeg-turbo` (pinned by unit test in Task 5).
4. **Resume & curve restoration on `v1.2.4` `LFKP` `.resume` via `v2` `run_artifacts`:** `StartTrainModal` and `run_artifacts` must peek `LFKP` headers, resume `CalibrationCorrection`/`PPISP`/`BilateralGrid`/`VeilingGlare`/`MRNF`, and restore `TelemetryDock` eval `history` without breaking existing `eval_summary.json` / `metrics.csv` keys (pinned by unit test in Task 7).
5. **Delivery binary isolation (`gs_train.exe` & `geosun_sdk.dll`):** Backporting `GeosunPre` `445bea3` without `v2` SDK bound tightening, stripping M1 flags from `gs_train`, and building `windows-delivery` with GUI disabled must keep all `v1.2.4` Delivery flags passing and removed internal flags rejected (pinned by tests in Tasks 2, 4, 6, and 8).

---

### Task 1: Archive Old `v2` (`archive/v2-cleanroom`) and Rebuild `v2` from `v1.2.4` in Both Repos

**Files:**
- Modify (`GeosunPre` old `v2` → commit): `.gitignore`, `docs/experiments.md`
- Modify (`GeosunSplat` old `v2` → commit): 20 currently modified `v124fix` files
- Create/Update (`GeosunPre` new `v2`): `docs/experiments.md` (§24–§35), `docs/superpowers/specs/2026-12-19-v124-controlled-subtraction-design.md`, `docs/superpowers/plans/2026-12-19-v124-controlled-subtraction.md`

**Interfaces:**
- Produces: Local annotated tag `archive/v2-cleanroom` in both `GeosunPre` and `GeosunSplat`; clean `v2` branch reset to `v1.2.4` (`main`) in both repos, ready for Stage 1 and Stage 2.

- [ ] **Step 1: Archive uncommitted tracked changes onto old `v2` and create `archive/v2-cleanroom` tag in both repos**

  In `c:\Users\youwu\Documents\GeosunPre`: stage ONLY tracked files (`git add -u` — specifically `.gitignore` and `docs/experiments.md`, NOT untracked `docs/superpowers/` or `output-v124fix`), commit with message `chore(archive): snapshot v124fix experiment record before cleanroom archive`, and run `git tag -a archive/v2-cleanroom -m "Archive v2 clean-room & v5mono/v124fix experiment track"`.

  In `c:\Users\youwu\Documents\GeosunSplat`: stage ONLY tracked files (`git add -u` — the 20 `v124fix` files, NOT `.codegraph/` or untracked `docs/superpowers/`), commit with message `chore(archive): snapshot v124fix working tree before cleanroom archive`, and run `git tag -a archive/v2-cleanroom -m "Archive v2 clean-room & v124fix experiment track"`.

- [ ] **Step 2: Rebuild local `v2` branches at `v1.2.4` (`main`) without touching remote**

  In both `GeosunPre` and `GeosunSplat`, run `git checkout -B v2 v1.2.4`. Verify `git rev-parse v2` equals `git rev-parse v1.2.4` and `git tag -l archive/v2-cleanroom` exists in both repos.

- [ ] **Step 3: Restore `docs/experiments.md` §24–§34 from `archive/v2-cleanroom`, append §35 pivot record, and commit docs on `GeosunPre` `v2`**

  Restore `docs/experiments.md` from `archive/v2-cleanroom` (`git checkout archive/v2-cleanroom -- docs/experiments.md`) and `.gitignore` `/output/` entry; append `## 35. 归档旧 v2 洁净室分支并转向 v1.2.4 受控减法基线（2026-12-19）` recording the root cause of the archive decision, tag `archive/v2-cleanroom`, and the approved subtraction roadmap (placeholder for Task 2–9 verification summary). Commit `docs/experiments.md`, `.gitignore`, `docs/superpowers/specs/2026-12-19-v124-controlled-subtraction-design.md`, and `docs/superpowers/plans/2026-12-19-v124-controlled-subtraction.md` on `GeosunPre` `v2`.

- [ ] **Step 4: Baseline build/test smoke check on untouched `v1.2.4` in both repos**

  Run in `GeosunPre`:
  `powershell -File tools/windows/build.ps1 -Configure -Tests`
  Expected: 0 new `/W4` warnings, `CTest` 100% PASS.

  Run in `GeosunSplat` (MSVC x64 + `chcp 65001`):
  `cmake --preset windows-headless -B build-tests -DGSPLAT_BUILD_TESTS=ON -DENABLE_COMPILER_CACHE=OFF`
  `cmake --build build-tests --target geosunsplat_tests`
  `ctest --test-dir build-tests --output-on-failure`
  Expected: `geosunsplat_tests` builds cleanly and passes 100% (`99/99`).

---

### Task 2: `GeosunPre` Stage 1 — Backport 5 Verified Physical & Engineering Fixes onto `v1.2.4`

**Files:**
- Modify: `CMakeLists.txt` (`VERSION 2.0.0`), `README.md`, `run.ps1`, `sdk/src/geosun_sdk.cpp`, `sdk/tests/sdk_tests.cpp`, `src/alignment/alignment.cpp`, `src/app/pipeline.cpp`, `src/core/runtime.cpp`, `src/export/bundle_export.cpp`, `src/frontend/frontend.cpp`, `src/geometry/monocular.cpp`, `src/geometry/supervision.{h,cpp}`, `src/geometry/static_masks.{cpp}`, `src/geometry/static_masks_detectors.cpp`, `src/geometry/static_masks_internal.h`, `src/gpu/keypoints_cuda.cu`, `src/io/las.cpp`, `src/io/scene.cpp`, `src/sfm/optimization.cpp`, `src/sfm/reconstruction.cpp`, `src/sfm/rig_rescue.cpp`, `src/sfm/sfm_internal.h`, `src/sfm/shutter.cpp`, `src/sfm/shutter_internal.h`, `docs/{cache,deployment,input,optimization-plan,output,reconstruction,supervision}.md`
- Test: `tests/unit_tests.cpp`, `sdk/tests/sdk_tests.cpp`

**Interfaces:**
- Consumes: `archive/v2-cleanroom` commits `445bea3`, `f8b1351`, `6741390`, `34bd9f1`, `0629104`.
- Produces: `GeosunPre` `v2` (`2.0.0`) emitting `SceneBundle v2` loose PNGs (100% compatible with `GeosunSplat v1.2.4`) with all 5 verified fixes and `v1.2.4`-compatible `geosun_sdk.dll` bounds.

- [ ] **Step 1: Backport `445bea3` (P0–P2 fixes + `PROJECT_VERSION 2.0.0`) without `supervision.pack` or `v2` SDK bound tightening**

  Apply non-pack hunks from commit `445bea3` (reachable via tag `archive/v2-cleanroom`) onto `GeosunPre` `v2`:
  - Keep `CMakeLists.txt` `VERSION 2.0.0`, `alignment.cpp`, `pipeline.cpp`, `runtime.cpp`, `frontend.cpp`, `keypoints_cuda.cu`, `las.cpp`, `scene.cpp`, `reconstruction.cpp`, `rig_rescue.cpp`, non-pack `bundle_export.cpp`/`supervision.cpp`/`monocular.cpp` fixes, `run.ps1`, docs, and unit tests.
  - Strip ONLY: (a) `PackMaskBands2Bit` / `pack_file` / `supervision.pack` hunks; (b) `sdk/src/geosun_sdk.cpp` and `sdk/tests/sdk_tests.cpp` `iterations in [1, 500000]` / `cap_max in [1000, 20000000]` bound tightening (keep `v1.2.4` Delivery CLI bounds unchanged).
  - Run `powershell -File tools/windows/build.ps1 -Tests` and commit `fix(pipeline,gpu,sdk): backport P0-P2 review fixes and set v2.0.0`.

- [ ] **Step 2: Backport `f8b1351` (`depth_u16` requantization after OOB/indoor-sky masking)**

  Apply `src/geometry/supervision.cpp` hunks from `f8b1351`, omitting `np_oct[k] = 0` (since `SceneBundle v2` writes `normal_u8` PNGs rather than `normal_oct16`). Add/keep unit coverage confirming `min_distance_m`/`max_distance_m` and `depth_u16` recompute (or zero out when all pixels masked).
  Build & run tests, then commit `fix(supervision): requantize depth_u16 after OOB and indoor-sky masking`.

- [ ] **Step 3: Backport `6741390` (`BuildLasSolidGrid` close-range LAS wall 4-quadrant bridging)**

  Cherry-pick/apply `6741390` (`src/geometry/supervision.{h,cpp}`, `docs/{cache,output,supervision}.md`, `Supervision_LasSolidBridgesCloseWallsGuardsGlassAndFoliage` in `tests/unit_tests.cpp`; skip `docs/experiments.md` hunk already restored in Task 1).
  Build & run tests, then commit `fix(supervision): bridge close-range LAS wall solid gaps with 4-quadrant enclosure`.

- [ ] **Step 4: Backport `34bd9f1` (`RigLink` origin-invariant SE(3), true LAS planes, `MergeShutterTracks`)**

  Cherry-pick/apply `34bd9f1` (`src/sfm/optimization.cpp`, `src/sfm/shutter.{cpp}`, `src/sfm/shutter_internal.h`, `docs/reconstruction.md`, `RigLink_WorldOriginTranslationInvariance` and `Shutter_MergeSplitTracksRespectsConflictAndReprojGate` in `tests/unit_tests.cpp`; skip `docs/experiments.md`).
  Build & run tests, then commit `fix(shutter): enforce origin-invariant RigLink, true LAS planes, and iterative track merge`.

- [ ] **Step 5: Backport `0629104` (`DetectFixedRigOccluders` 8× Sobel scale & `NavigationGate` stall diagnostics)**

  Cherry-pick/apply `0629104` (`src/geometry/static_masks*.{h,cpp}`, `src/sfm/reconstruction.cpp`, `src/sfm/sfm_internal.h`, `docs/{cache,output,reconstruction}.md`, `StaticMasks_RigOccluderUnitSobelScale` and `Sfm_StallDiagnosticsNavigationGate` in `tests/unit_tests.cpp`; skip `docs/experiments.md`).
  Commit `fix(masks,sfm): normalize rig occluder Sobel scale and log SfM NavigationGate stall diagnostics`.

- [ ] **Step 6: Verify Stage 1 across both Release and Delivery modes**

  Run:
  `powershell -File tools/windows/build.ps1 -Configure -Tests`
  `powershell -File tools/windows/build.ps1 -Configure -Delivery -Tests`
  Expected: 0 new `/W4` or NVCC warnings in both builds; `geosunpre_unit_tests` (all backported tests included) and `geosun_sdk_unit_tests` 100% PASS; `gs_pre.exe --version` reports `2.0.0` and `SceneBundle` contract remains `v2` (no `supervision.pack` emitted).

---

### Task 3: `GeosunSplat` M1a — Remove Unused Strategies and Dead LFS Bypasses

**Files:**
- Delete:
  - `src/training/strategies/mcmc.{hpp,cpp}`, `src/training/strategies/strategy_factory.{hpp,cpp}`, `src/training/kernels/mcmc_kernels.{hpp,cu}`
  - `src/training/strategies/blob_seeding.{hpp,cpp}`, `src/training/kernels/blob_seeding.{hpp,cu}`
  - `src/training/components/popspa_controller.{hpp,cpp}`, `src/training/trainer_popspa.cpp`, `src/training/popspa_cameras.hpp`, `src/training/include/lfs/kernels/popspa.cuh`, `src/training/kernels/popspa.cu`
  - `src/training/noise_infill.{hpp,cpp}`
  - `src/training/components/ppisp_controller.{hpp,cu}`, `src/training/components/ppisp_controller_pool.{hpp,cu}`, `src/training/components/ppisp_file.{hpp,cpp}`
  - `src/training/components/normal_bilateral_grid.{hpp,cpp}`, `src/training/kernels/normal_bilateral_grid.{cuh,cu}`
  - `src/training/normal_auto_generate.{hpp,cpp}`
  - `src/training/components/capture_sessions.{hpp,cpp}`, `src/training/session_colors.{hpp,cpp}`
  - `src/training/perf_bench.cpp`, `src/training/include/lfs/training/perf_bench.hpp`, `src/training/splat_mesh_parallel.hpp`
- Modify: `src/training/CMakeLists.txt`, `src/training/trainer.{hpp,cpp}`, `src/training/trainer_step_{render,appearance,loss,densify}.cpp`, `src/training/trainer_step_internal.hpp`, `src/training/training_setup.cpp`, `src/training/checkpoint.{hpp,cpp}`, `src/training/strategies/mrnf.{hpp,cpp}`, `src/training/components/config_serialization.cpp`, `src/core/include/core/parameters.hpp`, `src/core/parameters.cpp`, `src/core/optimization_properties.cpp`, `src/app/cli_parser.cpp`, `src/app/headless_runner.cpp`, `src/app/training_session.cpp`, `src/gui/params_panel.cpp`, `tests/test_cli_and_params.cpp`, `tests/test_mrnf_fixes.cpp`

**Interfaces:**
- Consumes: `GeosunSplat` `v1.2.4` `MRNF` strategy directly (`std::unique_ptr<MRNF>` in `Trainer`, removing `IStrategy` / `StrategyFactory` indirection if only MRNF remains, or keeping direct `MRNF` ownership).
- Produces: Single-strategy `MRNF` `Trainer` with all dead LFS bypasses and their CLI/JSON/`.resume`/GUI bindings cleanly removed, while keeping `CornerWedges`, `CalibrationCorrection`, `GrazingSurfelPrior`, `DepthAnchor`, `PPISP`, `BilateralGrid`, `CameraVeilingGlare`, `SkyboxSH`, and `RollingShutter` 100% intact.

- [ ] **Step 1: Delete unused strategies (`mcmc`, `igs+`, `strategy_factory`) and `blob_seeding`**

  Remove files listed above for `mcmc`, `igs_plus_defaults`, `strategy_factory`, and `blob_seeding`. Wire `Trainer` directly to `MRNF` (`mrnf_defaults()`). Remove `mcmc_defaults()`, `igs_plus_defaults()`, `strategy` CLI flag / JSON branching, `sync_blob_seeding`, and `blob_seeding` hooks in `mrnf.cpp` and `trainer.cpp`. Keep `CornerWedges` completely untouched.

- [ ] **Step 2: Delete `popspa`, `noise_infill`, `ppisp_controller`/`ppisp_file`, `normal_bilateral_grid`, `normal_auto_generate`, `capture_sessions`/`session_colors`, `perf_bench`, `splat_mesh_parallel`**

  Remove the listed files from `src/training/CMakeLists.txt` and disk. Strip their members, initialization calls, step hooks, checkpoint serialization blocks, `OptimizationParameters` fields, CLI flags (`cli_parser.cpp`), JSON keys (`parameters.cpp` / `config_serialization.cpp`), and UI controls (`params_panel.cpp`). Keep `use_exposure_correction` (`PPISP` + `BilateralGrid` + `CameraVeilingGlare`) and `use_normal_loss` / `use_depth_loss` (consuming pre-generated `GeosunPre` priors) intact.

- [ ] **Step 3: Update tests that referenced deleted strategies/flags**

  Remove test cases in `tests/test_cli_and_params.cpp` (and any other test files) that specifically asserted deleted `mcmc`/`popspa`/`normal_bilateral_grid`/`ppisp_controller` options; verify zero tests covering active `v1.2.4` behavior (`test_grazing_surfel_prior`, `test_mrnf_fixes`, `test_spherical_beta`, `test_skybox_boundary`, `test_phase1_photometric`, `test_micro_scene_e2e`, `test_cross_repo_contracts`) are weakened.

- [ ] **Step 4: Build all presets & run full CTest suite**

  Run under MSVC x64 + `chcp 65001`:
  - `cmake --preset windows-headless -B build-tests -DGSPLAT_BUILD_TESTS=ON -DENABLE_COMPILER_CACHE=OFF` & `cmake --build build-tests --target geosunsplat_tests` & `ctest --test-dir build-tests --output-on-failure`
  - `scripts\build-windows-release.cmd`
  - `cmake --preset windows-headless -B build-delivery -DGSPLAT_DELIVERY_MODE=ON -DENABLE_COMPILER_CACHE=OFF` & `cmake --build build-delivery --target GeosunSplat`
  Expected: 0 new `/W4`/NVCC warnings; `ctest` 100% PASS; `GeosunSplat.exe --version` and Delivery binary `--help` smoke pass.

- [ ] **Step 5: Commit M1a**

  `git add -A` (verify no untracked build/codegraph files) and commit `refactor(training): remove unused LFS strategies and disabled experimental bypasses (M1a)`.

---

### Task 4: `GeosunSplat` M1b — Remove `!gut`, Training/Export `sh_degree > 0`, and Misc Dead Switches (Pinning Viewer SH-3 & `CornerWedges` Invariants)

**Files:**
- Delete: `src/training/optimizer/cuda/src/adam_shN_joint.cu`
- Modify: `src/training/optimizer/cuda/CMakeLists.txt`, `src/training/optimizer/adam_optimizer.{hpp,cpp}`, `src/training/trainer.{hpp,cpp}`, `src/training/trainer_step_{render,loss,densify}.cpp`, `src/training/strategies/mrnf.{hpp,cpp}`, `src/training/strategies/mrnf_retire.cpp`, `src/training/rasterization/gsplat_rasterizer.{hpp,cpp}`, `src/core/include/core/parameters.hpp`, `src/core/parameters.cpp`, `src/app/cli_parser.cpp`, `src/app/headless_runner.cpp`, `src/app/training_session.cpp`, `src/io/formats/{ply,sogs}.cpp` (export path locked to SH0; **keep** SH>0 reader paths!), `src/gui/{export_modal,params_panel}.cpp`
- Test: `tests/test_cli_and_params.cpp`, `tests/test_export_prepare.cpp`, `tests/test_phase1_photometric.cpp`, `tests/test_micro_scene_e2e.cpp`

**Interfaces:**
- Consumes: Single-strategy `MRNF` `Trainer` from Task 3.
- Produces: 3DGUT-only, training/export SH0 + SB2 `Trainer` that preserves `SplatData::shN` + `SphericalHarmonicsCUDA.cu` + PLY/SOG readers for standalone GUI SH-3 viewing, preserves `CornerWedges`, and pins Delivery CLI contract via unit tests.

- [ ] **Step 1: Write unit tests pinning M1b invariants (Review Focus #1, #2, #5)**

  Add/update GoogleTest cases:
  1. `CornerWedgesActiveOnNonAlphaJpeg` (in `tests/test_phase1_photometric.cpp` or `tests/test_mrnf_fixes.cpp`): synthesize an RGB non-alpha image with `2%` black corner wedges and verify `CornerWedges` produces non-trivial `outside_wedges` mask (`< 1.0` in black corners, `1.0` in interior).
  2. `StandaloneViewerLoadsAndRendersExternalSh3Ply` (in `tests/test_export_prepare.cpp`): write a minimal valid SH-3 `.ply` (`f_dc_0..2` + `f_rest_0..44`), load it through the PLY loader, assert `splat.get_max_sh_degree() == 3` and `splat.shN().is_valid()`, and render a pinhole frame confirming non-zero view-dependent SH-3 contribution differs from SH-0-only render.
  3. `TrainingLocksSh0AndDeliveryRejectsRemovedFlags` (in `tests/test_cli_and_params.cpp`): assert training config rejects/disallows `sh_degree > 0`, `gut == false`, and removed flags (`--strategy mcmc`, `--use-normal-bilateral-grid`, `--enable-sparsity`, `--colors-only`, `--undistort`, `--bg-modulation`, `--eval-green-infill`), while accepting all `v1.2.4` Delivery flags.

- [ ] **Step 2: Run new tests to verify current behavior before M1b cleanup**

  Run `ctest --test-dir build-tests -R "CornerWedgesActiveOnNonAlphaJpeg|StandaloneViewerLoadsAndRendersExternalSh3Ply|TrainingLocksSh0AndDeliveryRejectsRemovedFlags" --output-on-failure`.
  Expected: `TrainingLocksSh0AndDeliveryRejectsRemovedFlags` FAILS (removed flags/SH>0 still accepted); `CornerWedgesActiveOnNonAlphaJpeg` and `StandaloneViewerLoadsAndRendersExternalSh3Ply` PASS (locking invariants before refactoring).

- [ ] **Step 3: Remove `!gut` dead paths, training/export `sh_degree > 0`, and misc dead flags**

  - Delete `adam_shN_joint.cu` and remove SH-rest optimizer states/allocations/steps from `AdamOptimizer`, `MRNF`, and `Trainer`; remove `sh_degree`, `sh_degree_interval`, `sh_rest_reg`, `export_sh_degree` training/export switches (training and export always use SH0 + SB2).
  - **Keep** `SplatData::shN`, `SphericalHarmonicsCUDA.cu`, `sh_value_{codec,storage,quant}`, `sh_layout.cu`, and PLY/SOG **readers** so standalone viewer opens and renders external SH-3 `.ply`/`.sog` files faithfully.
  - Fold `params.gut` to unconditional 3DGUT across `trainer*.cpp`, `mrnf*.cpp`, `gsplat_rasterizer.cpp`, and delete unreachable non-GUT branches.
  - Delete `enable_sparsity`, `bg_modulation`, `colors_only`, `undistort`, `eval_green_infill`, and `depth_auto_generate` dead branches & CLI/JSON/checkpoint fields.

- [ ] **Step 4: Build all presets & run full CTest suite**

  Rebuild `build-tests`, `windows-release`, and Delivery (`-DGSPLAT_DELIVERY_MODE=ON`); run `ctest --test-dir build-tests --output-on-failure` and Delivery CLI smoke checks.
  Expected: 0 new `/W4` warnings; all tests including the 3 new invariant tests PASS 100%.

- [ ] **Step 5: Commit M1b**

  Commit `refactor(training): lock 3DGUT and SH0 training/export while keeping standalone SH-3 viewing (M1b)`.

---

### Task 5: `GeosunSplat` M2 — Replace `external/nvImageCodec` with Native `nvJPEG` & Lossless Sidecar Cache

**Files:**
- Delete: `external/nvImageCodec/` (entire directory), `src/io/nvcodec_image_loader.{hpp,cpp}`
- Create: `src/io/nvjpeg_decoder.{hpp,cu}` (ported from `archive/v2-cleanroom:src/io/nvjpeg_decoder.{hpp,cu}`, adapted for `gsplat_io` without changing `[0, 1]` CHW output semantics)
- Modify: `external/CMakeLists.txt`, `CMakeLists.txt`, `src/io/CMakeLists.txt`, `src/io/cache_image_loader.cpp`, `src/io/include/io/cache_image_loader.hpp`, `src/io/pipelined_image_loader.cpp`, `src/io/include/io/pipelined_image_loader.hpp`, `src/core/include/core/executable_path.hpp`, `src/diagnostics/vram_ledger_model.cpp`
- Test: `tests/test_core_smoke.cpp` (or new `tests/test_nvjpeg_io.cpp` added to `tests/CMakeLists.txt`)

**Interfaces:**
- Consumes: CUDA Toolkit `CUDA::nvjpeg`, vcpkg `libjpeg-turbo` (`turbojpeg`), `libpng`, `zlib`.
- Produces: `NvJpegDecoder` (GPU JPEG decode + `libjpeg-turbo` CPU fallback, returning CHW float `[0, 1]` GPU buffer/Tensor) and lossless 16-bit sidecar cache encode/decode (PNG or zlib-compressed raw uint16 header) used by `CacheImageLoader` and `PipelinedImageLoader`, with zero `nvImageCodec` dependency.

- [ ] **Step 1: Write failing tests for native `nvJPEG` parity & 16-bit lossless sidecar roundtrip (Review Focus #3)**

  Add `tests/test_nvjpeg_io.cpp` (registered in `tests/CMakeLists.txt`) with two tests:
  1. `NvJpegDecodeMatchesLibjpegTurboParity`: encode a deterministic 640×480 RGB gradient+checkerboard pattern with `libjpeg-turbo`, decode via `NvJpegDecoder` (at `resize_factor = 1` and `2`), compare channel-by-channel against CPU `libjpeg-turbo` reference (`max abs diff <= 2.0f / 255.0f`, exact width/height/channel order).
  2. `Sidecar16BitCacheRoundtripIsBitExact`: roundtrip a 16-bit depth tensor (`[0, 1311, 32768, 65535]` sentinel + ramp values) and 8-bit 4-band mask (`{0, 128, 192, 255}`) through the sidecar cache encoder/decoder and assert **0 bit error** (`max diff == 0`).

- [ ] **Step 2: Run test build to verify it fails before implementation**

  Build `geosunsplat_tests`; expected FAIL (missing `nvjpeg_decoder.hpp` / sidecar codec symbols).

- [ ] **Step 3: Port `NvJpegDecoder` and replace all `NvCodecImageLoader` call sites**

  - Port `src/io/nvjpeg_decoder.{hpp,cu}` from `archive/v2-cleanroom` and link `CUDA::nvjpeg` in `src/io/CMakeLists.txt`.
  - Update `cache_image_loader.cpp` and `pipelined_image_loader.{hpp,cpp}`:
    - RGB JPEG decode → `NvJpegDecoder` (GPU decode + same resize/lanczos/float `[0,1]` normalization contract as `v1.2.4`);
    - RGB derived disk cache encode → `libjpeg-turbo` (`tjCompress2` at `cache_jpeg_quality`);
    - 16-bit depth / 8-bit normal / 8-bit mask sidecar cache encode/decode → lossless 16-bit/8-bit PNG (`libpng`) or raw+zlib framing (exact `uint16_t`/`uint8_t` bit preservation, removing JPEG2000 completely).
  - Delete `src/io/nvcodec_image_loader.{hpp,cpp}` and `external/nvImageCodec/`; remove `nvimgcodec` targets/hooks from `external/CMakeLists.txt`, `src/io/CMakeLists.txt`, `src/core/include/core/executable_path.hpp`, and `src/diagnostics/vram_ledger_model.cpp`.

- [ ] **Step 4: Build all presets, run CTest, and audit zero `nvImageCodec` remnants**

  Run `git grep -i "nvimgcodec\|nvImageCodec\|nvcodec" -- CMakeLists.txt external/ src/` (expected: 0 matches).
  Build `build-tests`, `windows-release`, and Delivery; run `ctest --test-dir build-tests --output-on-failure`.
  Expected: 0 new `/W4`/NVCC warnings; 100% PASS including `NvJpegDecodeMatchesLibjpegTurboParity` and `Sidecar16BitCacheRoundtripIsBitExact`.

- [ ] **Step 5: Commit M2**

  Commit `refactor(io): replace external/nvImageCodec with native nvJPEG and lossless sidecar cache (M2)`.

---

### Task 6: `GeosunSplat` M3 — Windows-Only Consolidation, Dead Tensor/NN Op Pruning, `geosun::splat` Namespace & Preset Alignment

**Files:**
- Delete: `cmake/triplets/release-only/x64-linux.cmake`, `vcpkg-overlays/libsystemd/` (if present), plus verified unreferenced dead ops/headers in `src/core/tensor/` and `src/core/nn/`
- Modify: `CMakeLists.txt` (`PROJECT_VERSION 2.0.0`), `CMakePresets.json` (remove `linux-*`, add `windows-delivery`), `vcpkg.json` (remove Linux-only conditions if any), `src/**` & `tests/**` (consolidate `lfs::` namespaces to `geosun::splat`, flatten redundant `include/<mod>/` double-wrappers)

**Interfaces:**
- Consumes: Slimmed `nvJPEG`-backed `GeosunSplat` from Task 5.
- Produces: Clean Windows-only `geosun::splat` `2.0.0` codebase with 4 standard presets (`windows-release`, `windows-headless`, `windows-delivery`, `build-tests`), preserved `Tensor` container semantics, and zero `/W4` warnings.

- [ ] **Step 1: Converge build system to Windows x64 (`2.0.0` + `windows-delivery` preset)**

  - Update `CMakeLists.txt` `VERSION` to `2.0.0`.
  - Remove `linux-release` / `linux-relwithdebinfo` from `CMakePresets.json`, delete `cmake/triplets/release-only/x64-linux.cmake` and `vcpkg-overlays/libsystemd/`.
  - Add `windows-delivery` preset (`GSPLAT_DELIVERY_MODE=ON`, headless, `ENABLE_COMPILER_CACHE=OFF`, output `gs_train.exe` or standard Delivery target matching `v1.2.4` `GSPLAT_DELIVERY_MODE` behavior).

- [ ] **Step 2: Prune strictly unreferenced dead ops in `src/core/tensor/` and `src/core/nn/`**

  Audit symbol references across `src/` and `tests/` (via `codegraph` / `git grep`): delete only functions/files with 0 callers after M1 (for example unused attention/transformer NN kernels if unreferenced by LPIPS). Do NOT change the signature or numerical behavior of any retained `Tensor` or LPIPS op.

- [ ] **Step 3: Consolidate `lfs::` namespaces to `geosun::splat` and flatten redundant `include/` wrapper directories**

  - Migrate `namespace lfs::core / io / training / app / gui / geometry / diagnostics` to `namespace geosun::splat` (with clean internal sub-namespaces if helpful, e.g. `geosun::splat::detail` / `geosun::splat::gui`) and update `tests/` accordingly.
  - Flatten redundant `src/<mod>/include/<mod>/` headers into `src/<mod>/` (matching `AGENTS.md` module map) and update CMake `target_include_directories`.

- [ ] **Step 4: Build all 4 Windows presets & run full verification (Review Focus #5)**

  Under MSVC x64 + `chcp 65001`:
  - `scripts\build-windows-release.cmd` (`--version` reports `2.0.0`)
  - `cmake --preset windows-headless -DENABLE_COMPILER_CACHE=OFF` & `cmake --build build-windows-headless --target GeosunSplat`
  - `cmake --preset windows-delivery -DENABLE_COMPILER_CACHE=OFF` & `cmake --build build-windows-delivery --target GeosunSplat` (verify Delivery CLI accepts `v1.2.4` flags and rejects removed internal flags)
  - `cmake --preset windows-headless -B build-tests -DGSPLAT_BUILD_TESTS=ON -DENABLE_COMPILER_CACHE=OFF` & `cmake --build build-tests --target geosunsplat_tests` & `ctest --test-dir build-tests --output-on-failure`
  Expected: 0 `/W4` or NVCC warnings across all 4 presets; `ctest` 100% PASS.

- [ ] **Step 5: Commit M3**

  Commit `refactor(core,build): consolidate Windows presets, geosun::splat namespace, and prune dead core ops (M3)`.

---

### Task 7: `GeosunSplat` M4a — Port `run_artifacts` on `LFKP` `.resume`, Session Lifecycle & Read-Only VRAM/Step Profiler

**Files:**
- Create: `src/app/run_artifacts.{hpp,cpp}` (ported from `archive/v2-cleanroom`, adapted to `v1.2.4` `LFKP` `.resume`, `training_config.json`, `eval_summary.json` + optional `history`, `metrics.csv`)
- Create/Update: `src/base/viewer_admission.hpp` (or `src/core/cuda/viewer_admission.hpp` upgraded from `archive/v2-cleanroom`)
- Modify: `src/app/CMakeLists.txt`, `src/app/training_session.{hpp,cpp}`, `src/app/headless_runner.{hpp,cpp}`, `src/training/trainer.{hpp,cpp}`, `src/training/metrics/metrics.{hpp,cpp}`
- Test: `tests/test_run_artifacts.cpp` (registered in `tests/CMakeLists.txt`)

**Interfaces:**
- Consumes: Slimmed `geosun::splat` `Trainer`, `LFKP` `checkpoint.{hpp,cpp}` (`load_checkpoint_header()`), `MetricsEvaluator` from Task 6.
- Produces:
  - `RunArtifacts`: `save_run_config()`, `load_run_config()`, `peek_run_checkpoint()` (backed by `LFKP` `.resume`), `append_eval_history()` / `load_eval_history()` (preserving existing `v1.2.4` `eval_summary.json` keys + optional `history` array), `attach_run_log()`.
  - `PerfSnapshot`: read-only DXGI process VRAM breakdown (`dxgi_used_bytes`, `dxgi_budget_bytes`, `model_bytes`, `optimizer_bytes`, `arena_bytes`, `other_bytes`) + non-blocking CUDA Event per-phase step timings (`raster_fwd_ms`, `loss_ms`, `raster_bwd_ms`, `optim_ms`, `total_ms`).
  - `TrainingSession`: 3-state eval policy (`off` / `periodic` / `final-only`), cancellable manual eval, auto-export, checkpoint resume lifecycle, and lock-free/read-only `perf_snapshot()` & `telemetry_snapshot()`.

- [ ] **Step 1: Write failing tests for `LFKP` `run_artifacts` persistence & read-only profiler (Review Focus #4)**

  Add `tests/test_run_artifacts.cpp`:
  1. `RunArtifactsPeeksLfkCheckpointAndRestoresEvalHistory`: save a `v1.2.4` `LFKP` `.resume` + `training_config.json` + `eval_summary.json` with 2 eval records; verify `peek_run_checkpoint()` extracts exact iteration/splat count without loading tensors, `eval_summary.json` preserves `v1.2.4` top-level keys (`psnr`, `ssim`, `lpips`, `flip`, `depth_absrel`, `normal_angle_deg`) alongside `history`, and `load_eval_history()` restores both records cleanly.
  2. `StepTimingProfilerIsReadOnlyAndNonNegative`: run a tiny 5-step `Trainer` micro-step with profiler enabled and assert `PerfSnapshot` reports finite non-negative phase timings and DXGI VRAM bytes without modifying final splat parameters vs profiler-off run (identical seed → identical loss/params).

- [ ] **Step 2: Run tests to confirm failure before implementation**

  Build `geosunsplat_tests`; expected FAIL (`run_artifacts.hpp` / `PerfSnapshot` not yet present).

- [ ] **Step 3: Implement `run_artifacts`, `PerfSnapshot` read-only probes, and `TrainingSession` enhancements**

  - Port `src/app/run_artifacts.{hpp,cpp}` from `archive/v2-cleanroom` (commits `2bbcb8de5`, `305579095`, `72012674e`, `92008e06a`), adapting checkpoint path/peek to `LFKP` `.resume` (`load_checkpoint_header()`), config to `training_config.json`, and `eval_summary.json` to preserve `v1.2.4` keys + optional `history` array.
  - Port read-only non-blocking CUDA Event step timing ring + Windows DXGI process VRAM breakdown (`fe71ea470`, `cf2c23a20`) into `Trainer` & `TrainingSession` (strictly read-only instrumentation — zero math or stream-ordering side effects).
  - Port 3-state eval policy, cancellable manual eval, steady-clock ETA timer, and auto-export lifecycle (`4c8f53a69`, `82f44a96d`, `07b98d2a0`) into `TrainingSession`.

- [ ] **Step 4: Build all 4 presets & run full CTest suite**

  Verify `windows-release`, `windows-headless`, `windows-delivery`, and `build-tests` build with 0 `/W4` warnings and `ctest` passes 100% (including `test_run_artifacts`).

- [ ] **Step 5: Commit M4a**

  Commit `feat(app,training): add LFKP run_artifacts persistence, session eval controls, and read-only perf profiler (M4a)`.

---

### Task 8: `GeosunSplat` M4b — Port Complete `archive/v2-cleanroom` 3-Column Darkroom GUI Shell

**Files:**
- Delete: `src/gui/log_drawer.{hpp,cpp}`
- Replace/Create (from `archive/v2-cleanroom:src/gui/`): `CMakeLists.txt`, `app_context.{hpp,cpp}`, `command_palette.{hpp,cpp}`, `confirm_modals.{hpp,cpp}`, `cuda_renderer.{hpp,cpp}`, `cuda_renderer_kernels.cu`, `d3d11_host.{hpp,cpp}`, `export_modal.{hpp,cpp}`, `gui_entry.{hpp,cpp}`, `gui_helpers.{hpp,cpp}`, `image_compare.{hpp,cpp}`, `nav_camera.{hpp,cpp}`, `outliner_panel.{hpp,cpp}`, `params_panel.{hpp,cpp}`, `sidebar_panel.{hpp,cpp}`, `start_train_modal.{hpp,cpp}`, `status_bar.{hpp,cpp}`, `telemetry_dock.{hpp,cpp}`, `telemetry_math.hpp`, `theme.{hpp,cpp}`, `title_bar.{hpp,cpp}`, `toast_overlay.{hpp,cpp}`, `ui_state.{hpp,cpp}`, `viewport_bridge.{hpp,cpp}`, `viewport_stage.{hpp,cpp}`
- Test: `tests/test_export_prepare.cpp`, `tests/test_cli_and_params.cpp`, plus GUI telemetry/math unit tests from `archive/v2-cleanroom` if applicable

**Interfaces:**
- Consumes: `RunArtifacts`, `PerfSnapshot`, `TrainingSession` from Task 7; `v1.2.4` `OptimizationParameters` from Task 6; `v1.2.4` `src/training/metrics/flip.cu` & `metrics.cpp`; `SplatData` (including `shN` for standalone SH-3 viewing) from Task 4.
- Produces: Complete 3-column Studio/Expert darkroom GUI (`GeosunSplat.exe`) wired cleanly to `v1.2.4`'s slimmed engine, with `windows-delivery` (`gs_train.exe`) remaining completely GUI-free.

- [ ] **Step 1: Replace `src/gui/` with `archive/v2-cleanroom` 3-column darkroom shell & wire build**

  Copy the complete `src/gui/` file set from `archive/v2-cleanroom` (removing obsolete `log_drawer.{hpp,cpp}`), update `src/gui/CMakeLists.txt` and `vcpkg.json` (ensure `imgui` / `implot` features match), and adapt includes to Task 6's `geosun::splat` headers.

- [ ] **Step 2: Adapt `params_panel.cpp`, `start_train_modal.cpp`, `export_modal.cpp`, and `outliner_panel.cpp` to `v1.2.4`'s real `OptimizationParameters` & `LFKP` `.resume`**

  - **Critical invariant:** `params_panel.cpp` must bind directly to `v1.2.4`'s actual slimmed `OptimizationParameters` (exposing `calibration_correction`, `GrazingSurfelPrior`, `behind_surface`/`free_space`, `depth_distortion_weight`, `color_variance_weight`, `use_exposure_correction`, `MRNF` controls, etc. — NOT old `v2`'s stripped `train_config.def`).
  - Wire `start_train_modal.cpp` to Task 7's `LFKP` `.resume` peek/resume flow.
  - Wire `export_modal.cpp` to `v1.2.4`'s `.ply`/`.sog` exporter (SH0 + optional background merge).

- [ ] **Step 3: Wire `cuda_renderer`, `viewport_stage`, `d3d11_host`, `image_compare`, and `telemetry_dock`**

  - Connect `d3d11_host` grow-only `CudaD3D11Texture` + `viewer_admission` lock-separated async rendering + `nav_camera.update(dt)` to `v1.2.4`'s `gsplat` 3DGUT renderer (ensuring standalone `.ply`/`.sog` rendering still evaluates `shN` when `max_sh_degree > 0` for external SH-3 files!).
  - Connect `image_compare` FLIP Magma heatmap to `v1.2.4`'s existing `flip.cu` / `metrics.cpp` outputs.
  - Connect `telemetry_dock` (Training/Eval/Performance/Logs tabs) to Task 7's `TrainingSession` telemetry, `PerfSnapshot` DXGI/timing breakdown, and log sink.

- [ ] **Step 4: Build all 4 presets, verify Delivery GUI isolation, and run full test + smoke suite**

  Run under MSVC x64 + `chcp 65001`:
  - `scripts\build-windows-release.cmd` (includes `GeosunSplat.exe --version` and `--headless --help`)
  - `cmake --preset windows-headless -DENABLE_COMPILER_CACHE=OFF` & `cmake --build build-windows-headless --target GeosunSplat`
  - `cmake --preset windows-delivery -DENABLE_COMPILER_CACHE=OFF` & `cmake --build build-windows-delivery --target GeosunSplat` (verify no D3D11/ImGui dependency in headless/delivery binary)
  - `cmake --build build-tests --target geosunsplat_tests` & `ctest --test-dir build-tests --output-on-failure`
  Expected: 0 `/W4`/NVCC warnings across all 4 presets; 100% CTest PASS (including `StandaloneViewerLoadsAndRendersExternalSh3Ply`, `CornerWedgesActiveOnNonAlphaJpeg`, `test_run_artifacts`, `test_micro_scene_e2e`).

- [ ] **Step 5: Commit M4b**

  Commit `feat(gui): port v2 3-column darkroom GUI shell onto slimmed v1.2.4 engine (M4b)`.

---

### Task 9: Final Dual-Repo Verification, Cleanliness Audit & `docs/experiments.md` §35 Sign-Off

**Files:**
- Modify: `GeosunPre/docs/experiments.md` (§35 completion metrics: file counts before/after, build/test results for both repos, ready-for-human-inspection handoff)

**Interfaces:**
- Consumes: Completed `GeosunPre` `v2` (Task 2) and `GeosunSplat` `v2` (Task 8).
- Produces: Clean, verified dual-repo `v2` (`2.0.0`) ready for user human-eye visual acceptance on `小场景` / `室内` / `展厅` / `厦门室内`.

- [ ] **Step 1: Full dual-repo clean verification sweep**

  - `GeosunPre`: `tools/windows/build.ps1 -Tests` and `tools/windows/build.ps1 -Delivery -Tests` → 0 new `/W4` warnings, `CTest` 100% PASS.
  - `GeosunSplat`: `scripts\build-windows-release.cmd`, `windows-headless`, `windows-delivery`, `build-tests` → 0 `/W4` warnings, `ctest` 100% PASS, CLI smoke pass.

- [ ] **Step 2: Git, filesystem, and contract cleanliness audit**

  - Verify in both repos: `git status` clean, only `main` (`v1.2.4`) and `v2` branches exist, `archive/v2-cleanroom` tag intact, remote `origin/v2` untouched, `input/`/`models/`/`work/`/`output/` untouched.
  - Record final file-count reduction (`628 -> N`), removed module summary, build/test evidence, and remaining user human-eye verification items in `GeosunPre/docs/experiments.md` §35.

- [ ] **Step 3: Commit §35 final record on `GeosunPre` `v2`**

  Commit `docs(experiments): record v1.2.4 controlled subtraction build and test verification (§35)`.
