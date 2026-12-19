# GeosunPre & GeosunSplat 基于 v1.2.4 的受控减法重构设计

- **日期**：2026-12-19
- **适用仓库**：`GeosunPre`、`GeosunSplat`（双仓同步）
- **状态**：待审阅确认

---

## 1. 背景、问题与意图

此前在双仓 `v2` 分支尝试基于 `v1.2.4` 进行全面重构，但经过 §24–§34 共 11 轮实验与补丁后，重构版（含工作区未提交的 `v124fix`）在实际训练效果上仍然全面落后于 `v1.2.4`——包括 2D 清晰度/纹理细节、3D 几何平整度/干净度以及新视角稳定性。

根因在于当时同时跨出了两步过大的重构：
1. **在并不存在严格法律去 GPL-3.0 商业闭源硬约束的前提下，对 `GeosunSplat` 执行了从零开始的洁净室重写**，丢弃了 `v1.2.4` 中经过长期实景打磨的训练内核与默认机制（如 `calibration_correction`、`GrazingSurfelPrior`、§22 修复后的 `behind_surface`/`free_space`、blur-tolerant SSIM、解耦外观链、完整 MRNF 调度与 `late_lr_anneal` 等）。
2. **同步在上游 `GeosunPre` 连续三轮推翻监督与点云初始化方案**（`las_sfm_coupled_bilateral_v3` → Route B `v4` 稀疏深度 → `v5mono` 单目稠密深度 + 激进裁剪约半数 LAS 初始化点），导致上游数据与下游内核同时漂移，彻底丧失了与 `v1.2.4` 的可控等价对照。

本次重构的核心意图是**先保住 `v1.2.4` 已经验证的训练效果（零退化），再以“受控减法”完成工程独立与架构瘦身**，并只把旧 `v2` 中已经证实好用且零算法副作用的成果（上游物理修复、下游新版暗房 GUI）有序迁回。

---

## 2. 目标、非目标与反目标

### 目标（Goals）
1. **完整归档旧 `v2` 实验**：双仓将当前未提交的 `v124fix` 与 `docs/experiments.md` §34 存档提交至旧 `v2` 末端，同步打本地归档标签 `archive/v2-cleanroom`，随后基于 `v1.2.4`（`main`）重建本地 `v2` 作为新的减法瘦身分支。
2. **上游 `GeosunPre` 精准回迁已验证物理修复**：在 `v1.2.4` 之上仅挑回 5 项已验证无副作用的物理与工程修复，保持与 `GeosunSplat 1.2.4` 原生兼容的 `SceneBundle v2` 散文件交付契约。
3. **下游 `GeosunSplat` 以 `v1.2.4` 为基线做稳健减法**：
   - 删除全部未启用的 LFS 遗留策略、旁路模块与废弃 CLI/配置/旧 `.resume` 兼容；
   - 以轻量原生 `nvJPEG` 替换重型 `external/nvImageCodec`；
   - 收拢冗余目录结构与命名空间（保留 `src/core/tensor` 作为内部 GPU 容器，仅清理死算子）；
   - 将 `archive/v2-cleanroom` 的新版暗房 GUI 与交互体验迁回瘦身后的 `v1.2.4` 内核之上。
4. **守住全部外部交付契约**：`gs_pre.exe` / `geosun_sdk.dll` / `gs_train.exe` 交付模式命令行与行为、`.ply` / `.sog` 输出格式、`GeosunPre <-> GeosunSplat` `SceneBundle v2` 数据契约 100% 兼容。

### 非目标（Non-Goals）
- **不做严格法律意义上的洁净室去 GPL-3.0 重写**：本轮“脱离 LFS”的目标是工程独立、代码瘦身与长期可维护，不要求消除全部 GPL-3.0 衍生文件。
- **不移除 `src/core/tensor`**：它被 138 个源码文件直接引用，属于高耦合基础容器；本轮保留其语义与接口，只清理明确无调用的死算子。
- **本轮不迁入以下旧 `v2` 特性**（严格推迟到 Phase 3）：
  - `SceneBundle v3` / 单文件 `supervision.pack`；
  - `GeosunPre` 的三轮监督与点云初始化改写（`las_sfm_coupled_bilateral_v3`、Route B `v4`、`v5mono`）；
  - `GeosunSplat` 旧 `v2` 的激进底层算子重写或 DISTS/新评测重造（复用 `1.2.4` 既有 `metrics.cpp`、`flip.cu`、`lpips.cpp`）。
- **不做历史 `.resume` 断点或废弃 CLI 开关向后兼容**：被删除的废弃策略与旁路功能的配置字段、CLI 开关及旧 `.resume` 兼容路径直接删除，不背历史包袱。
- **不自动运行 Phase 0 原始 `1.2.4` 实景训练基线或自动多场景长训对比**：训练画质与 3D 效果验收由用户肉眼把关；工程侧聚焦编译、全量单测、交付冒烟与数学等价性静态/单测守护。

### 反目标（Anti-Goals，出现即判定失败）
- **严禁在本轮瘦身与 GUI 迁移中修改任何 `v1.2.4` 核心训练数学、损失公式、正则项、优化器步进或默认超参**（包括 `calibration_correction`、`GrazingSurfelPrior`、`behind_surface`/`free_space`、`PPISP`/exposure、blur-tolerant SSIM、`MRNF`、`color_variance`、`depth_distortion` 等）。
- **严禁顺手夹带算法改进**（如试图顺便修复 `展厅` 反光空洞或 `厦门室内` 非刚性漂移墙）。
- **严禁破坏 `work/`、`output/` 已有成果目录或只读目录 `input/`、`models/`**。
- **严禁在未经用户明确要求时对远端 `origin/v2` 执行 force-push**。

---

## 3. 备选方案对比与选型结论

| 方案 | 核心做法 | 权衡与风险 | 结论 |
| --- | --- | --- | --- |
| **方案 A（选定）：以 `1.2.4` 为基线做受控减法** | 归档旧 `v2`，双仓回到 `1.2.4`；上游只挑回 5 项已验证物理修复；下游按 M1–M4 逐阶段砍死代码、换 `nvJPEG`、收拢结构、迁回新版 GUI；全程冻结训练数学 | 效果确定性最高（每步与 `1.2.4` 训练数学 100% 等价）；不满足严格法律去 GPL，但完全契合“工程独立瘦身 + 保效果优先”的真实诉求 | **采用** |
| 方案 B：先跑 2×2 交叉对照再决定加法或减法 | 在切分支前先做 `1.2.4/v2 Pre × 1.2.4/v2 Splat` 4 组长训归因 | 额外消耗大量训练时间；且用户已明确全面落后且无需洁净室去 GPL，即使归因出来也仍应回归 `1.2.4` 内核做减法 | 否决 |
| 方案 C：继续在旧 `v2` 上做加法追平 `1.2.4` | 在 `v2` 洁净室内核上补回 `calibration_correction`、`GrazingSurfelPrior`、`behind_surface` 等剩余缺失机制 | 已有 11 轮补窟窿先例，每次补一项就引入新耦合；在无硬性去 GPL 约束下继续承担重写风险得不偿失 | 否决 |

---

## 4. 详细架构与分阶段设计

### Stage 0：双仓归档旧 `v2` 并基于 `v1.2.4` 重建 `v2`

1. **存档提交（旧 `v2` 末端）**：
   - `GeosunPre`：仅暂存并提交已跟踪修改（`docs/experiments.md` §34 与 `.gitignore`），不提交未跟踪的 `docs/superpowers/` 或临时输出目录。
   - `GeosunSplat`：仅暂存并提交已跟踪的 20 个 `v124fix` 工作区改动文件，不提交 `.codegraph/` 或 `docs/superpowers/`。
2. **双仓本地打归档标签**：
   - 在双仓旧 `v2` 末端统一创建注解标签 `archive/v2-cleanroom`。
3. **双仓重建本地 `v2`（遵循 `AGENTS.md` 仅保留 `main` + `v2`）**：
   - 双仓将本地 `v2` 强制重置/重建至 `v1.2.4`（即当前 `main`）。
   - 不对远端 `origin/v2` 做任何推送操作（保留远端现状，由用户后续决定是否推送）。
4. **保留实验脉络**：
   - 将 `archive/v2-cleanroom` 中 `GeosunPre/docs/experiments.md` 的 §24–§34 完整迁移回新 `v2`，并追加 §35 记录本次旧 `v2` 归档原因、设计取舍与受控减法基线定案；同时将本设计文档提交至新 `v2`。

---

### Stage 1：`GeosunPre` 精准回迁 5 项已验证物理/工程修复

起点为 `GeosunPre v1.2.4`（输出 `SceneBundle v2` + 散落 PNG 监督文件，与 `GeosunSplat v1.2.4` 零适配成本直接对接）。从 `archive/v2-cleanroom` 按序挑回以下 5 个提交并剥离其中耦合 `supervision.pack` / `normal_oct16` 的局部块：

| 序号 | 来源提交 | 回迁范围 | 剥离项（不带入） |
| --- | --- | --- | --- |
| 1 | `445bea3` | P0/P1/P2 管线、GPU 关键点、对齐、前端、LAS、场景读写、SDK 与单测修复；同步将 `v2` 分支 `PROJECT_VERSION` 置为 `2.0.0`（设计方裁定：遵循双仓 `AGENTS.md` 2.0 发版约定，`main` 保持 `1.2.4`） | ① `bundle_export.cpp` / `supervision.cpp` 中针对 `supervision.pack`（`PackMaskBands2Bit`、`pack_file`）的改动；② `sdk/src/geosun_sdk.cpp` 与 `sdk/tests/sdk_tests.cpp` 中针对旧 `v2` `gs_train` 新增的 `iterations`/`cap_max` 上下限收紧块（设计方裁定：保持与 `v1.2.4` `gs_train` Delivery 边界 100% 兼容） |
| 2 | `f8b1351` | OOB 裁剪盒与室内天空掩码清零后按保留像素重算 `[p0.1, p99.9]` `min/max_distance_m` 与 `depth_u16` | `np_oct[k] = 0`（`v1.2.4` 仅输出 `normal_u8` 散 PNG，无 `oct16`） |
| 3 | `6741390` | `BuildLasSolidGrid` 近景 LAS 白墙 4 象限不相交实心桥接（`MogeSkyFusionVersion = 3`）及对应单测与文档 | 无（纯 `supervision.{h,cpp}` 与文档/单测） |
| 4 | `34bd9f1` | `RigLink` 严格世界原点平移不变 `SE(3)` 残差、全 6-DoF `ReanchorRigOutliers`、真实 LAS 平面重关联、`MergeShutterTracks` 迭代轨迹合并及单测/文档 | 无（纯 `sfm/` 与文档/单测） |
| 5 | `0629104` | `DetectFixedRigOccluders` 8× Sobel 单位梯度尺度修复、SfM `NavigationGate` 停滞只读诊断及单测/文档 | 无（纯 `static_masks` / `sfm` 与文档/单测） |

**明确不带入**：`66bce35`（`SceneBundle v3` / `supervision.pack`）、`f10195a..8c7601b`（`las_sfm_coupled_bilateral_v3`）、`1c0d649..eb147c6`（Route B `v4`）、`a61a0de`（`v5mono` 及 PLY 激进净化）。

**Stage 1 工程验收**：
- `tools/windows/build.ps1 -Tests`（Ninja Release）与 `-Delivery -Tests`（`gs_pre.exe` + `geosun_sdk.dll`）均 `/W4` 零新增警告；
- `CTest` 全套单元测试通过（含回迁的 `RigLink`、卷帘轨迹合并、Sobel 尺度、近景白墙桥接、`NavigationGate` 诊断与 SDK 契约测试）。

---

### Stage 2：`GeosunSplat` v1.2.4 四阶段受控减法与 GUI 迁回

**全局铁律**：M1–M4 任意一步均不得改变 `GeosunSplat v1.2.4` 在 `mrnf_defaults()` 默认路径上的任何训练计算逻辑、数值公式、随机采样顺序或默认超参。

#### M1：砍掉未用 LFS 策略与死旁路（含废弃 CLI/配置/旧 `.resume` 清理）
- **删除未用策略与多策略分发**：
  - 删除 `mcmc`、`igs+` 策略实现、`strategy_factory` 多策略分支与策略枚举切换，收敛为单一 `MRNF` 主线。
- **删除 `v1.2.4` 在 GeosunPre 双鱼眼主线上未启用的遗留/实验旁路**：
  - `popspa`（`popspa_controller.*`、`trainer_popspa.cpp`、`popspa_cameras.hpp`、`kernels/popspa.cuh` 及相关配置/优化器分支）
  - `noise_infill`（`noise_infill.{hpp,cpp}`）
  - `ppisp_controller`（`ppisp_controller*.{cu,hpp}`、`ppisp_file.*`）
  - `normal_bilateral_grid`（`normal_bilateral_grid.{hpp,cpp}`）
  - `normal_auto_generate`（`normal_auto_generate.{hpp,cpp}`）与已废弃的 `depth_auto_generate` 开关
  - `blob_seeding`（`strategies/blob_seeding.*`、`kernels/blob_seeding.*` 及 `sync_blob_seeding`；仅在无畸变针孔 COLMAP 数据上触发，GeosunPre 双鱼眼场景为空操作，经确认直接删除）
  - `capture_sessions` & `session_colors`
  - 其余死分支：`!gut` 非 3DGUT 光栅与条件分支、`enable_sparsity`、`bg_modulation`、`colors_only`、`undistort`、`eval_green_infill`、`perf_bench`、`splat_mesh_parallel`。
- **高阶球谐（`sh_degree > 0`）的精确裁剪边界**：
  - **仅从训练、优化器与导出路径移除 `sh_degree > 0`**（删除 `adam_shN_joint.cu`、训练期非零阶 SH 升阶/优化逻辑及导出高阶选项，训练与导出固定为 `SH0 + SB 2 瓣`）；
  - **保留独立 GUI 查看器对外部 SH-3 `.ply`/`.sog` 的只读兼容**：保留 `SplatData::shN` 存储读取、`SphericalHarmonicsCUDA.cu` 前向求值及 `ply.cpp`/`sogs.cpp` 读取端，确保独立查看器仍可准确打开并渲染第三方 SH-3 资产。
- **同步清理死接口**：
  - 同步从 `parameters.{hpp,cpp}`、`cli_parser.cpp`、`checkpoint.cpp`、`config_serialization.cpp`、`params_panel.cpp` 移除上述废弃模块的 CLI 参数、JSON 字段与 `.resume` 序列化分支（不保留历史兼容）。
  - **必须完整保留的 `v1.2.4` 活跃组件**：`MRNF`、`gsplat` 3DGUT 光栅器（含 `SphericalBeta` 2 瓣、`SkyboxSH`、`RollingShutter`）、`Physical`/LFS 曝光外观链（`use_exposure_correction` 所驱动的 `PPISP` / `BilateralGrid` / `CameraVeilingGlare`）、`CalibrationCorrection`、`GrazingSurfelPrior`、`CornerWedges`（注：在 `v1.2.4` 中对全部无 Alpha 通道 JPEG 训练图无条件启用，负责黑角权重屏蔽，严格保留以守住数学等价）、`DepthAnchor`、§22 修复后的 `behind_surface`/`free_space`/`depth_distortion`/`color_variance`、4-Band 掩码与 `OrientedCropBox`、`metrics`（PSNR/SSIM/FLIP/LPIPS）。
- **M1 验收**：全预设零新增 `/W4` 警告，保留的有效单元测试（含 `test_grazing_surfel_prior`、`test_mrnf_fixes`、`test_spherical_beta`、`test_skybox_boundary`、`test_phase1_photometric`、`test_micro_scene_e2e`、`test_cross_repo_contracts` 等）100% 通过，`gs_train.exe` Delivery 模式 CLI 冒烟通过。

#### M2：以轻量原生 `nvJPEG` 替换 `external/nvImageCodec`
- **目标**：彻底移除 `external/nvImageCodec/` 及其扩展 DLL 路径解析与编译开销。
- **实现边界**：
  - 从 `archive/v2-cleanroom` 迁入轻量原生 `nvJPEG`（带 `libjpeg-turbo` CPU 回退）解码实现，替代 `src/io/nvcodec_image_loader.{hpp,cpp}` 中的 GPU JPEG 解码能力。
  - 检查 `cache_image_loader.cpp` 与 `pipelined_image_loader.cpp` 对 `nvcodec` 的 3 类调用（JPEG 解码、16-bit 深度/掩码缓存编码与解码、derived JPEG 缓存编码）：
    - RGB JPEG 解码走原生 `nvJPEG`（GPU 解码 + 与原版一致的缩放与浮点归一化语义）；
    - 16-bit 深度/掩码 PNG 与派生缓存改用仓库已有的 `libpng` / `libjpeg-turbo` 或无损内存/文件读写，彻底消除对 JPEG2000 与 `nvImageCodec` 的依赖。
  - 删除 `external/nvImageCodec/` 目录及 `CMakeLists.txt` / `executable_path.hpp` / `vram_ledger_model.cpp` 中相关引用。
- **M2 验收**：无 `nvImageCodec` 任何残留编译/链接/运行时依赖；新增/运行图像解码数值一致性单测（确认与 CPU `libjpeg-turbo`/原图解码通道顺序、尺寸缩放、值域 `[0,1]` 严格一致）；全预设零警告 + 全量 CTest 通过。

#### M3：目录与命名空间收拢（保留 `src/core/tensor`，纯 Windows 构建）
- **核心约束**：保留 `src/core/tensor/` 作为内部 GPU 数组容器，不重写 138 个业务调用点的张量语义；仅删除 `src/core/tensor/` 与 `src/core/nn/` 中被 M1 切断后无任何引用的死算子与死头文件。
- **架构整理与纯 Windows 收敛**：
  - 统一命名空间（将 `lfs::` 收拢为 `geosun::splat` 或清晰的子命名空间，消除上游 LFS 历史命名痕迹）；
  - 精简冗余 `include/<module>/` 双层包装目录（保持清晰模块分层：`base`/`core`、`model`/`io`、`training`/`engine`、`app`、`gui`）；
  - 彻底收敛为 **Windows x64 专属工程**：删除 `CMakePresets.json` 中的 `linux-release` / `linux-relwithdebinfo` 预设、`cmake/triplets/release-only/x64-linux.cmake` 与 `vcpkg-overlays/libsystemd/`，消除无用的 Linux 条件编译分支；
  - 补齐 `CMakePresets.json` 中的 `windows-delivery` 预设，并将 `v2` 分支 `PROJECT_VERSION` 与 `GeosunPre` 同步置为 `2.0.0`（设计方裁定：对齐 `AGENTS.md` 2.0 双仓版本同步规范），保持 `windows-release`、`windows-headless`、`windows-delivery`、`build-tests` 四套预设一致且零 `/W4` 警告。
- **M3 验收**：四预设零警告编译 + 全量 CTest 100% 通过 + `GeosunSplat.exe --version` / `--headless --help` 及 `gs_train.exe` Delivery 冒烟校验通过。

#### M4：从 `archive/v2-cleanroom` 迁回新版暗房 GUI 与交互体验
- **迁入范围**（完整暗房 GUI 外壳 + 薄应用层支撑，零触碰训练数学）：
  1. **完整 3 栏暗房双模式外壳（设计方裁定：整体替换 `1.2.4` 旧 2 栏壳与 `log_drawer`，避免拼凑割裂界面）**：迁入 `archive/v2-cleanroom` 完整 Studio/Expert 双模式界面，包含 `outliner_panel`（左侧场景/相机树）、`command_palette`（`Ctrl+K`）、`toast_overlay`、自绘标题栏、状态栏停靠快捷键、2K 排版与 85–150% 缩放、统一暗色弹窗/模态框作用域、扁平 Studio 侧栏与底部训练进度 Dock；原 `log_drawer` 统一迁入 `TelemetryDock` 的 Logs 标签页。
  2. **启动弹窗与运行持久化（设计方裁定：沿用 `v1.2.4` 原生产物契约，不重写 `LFKP` 二进制格式）**：迁入 `src/app/run_artifacts.{hpp,cpp}`、`StartTrainModal`、`ConfirmModals`、`ExportModal` 与 `TrainingSession` 运行持久化/自动导出/续训生命周期增强；`run_artifacts` 与 `StartTrainModal` 适配 `v1.2.4` 既有的 `LFKP` `.resume` 断点格式（已具备 `load_checkpoint_header()` 快速头读取并天然序列化 `CalibrationCorrection`/`PPISP`/`BilateralGrid`/`VeilingGlare`/`MRNF`，仅去除 M1 删掉的废弃字段）、`training_config.json` 与 `v1.2.4` `eval_summary.json`（新增可选 `history` 数组用于续训恢复 `TelemetryDock` 曲线，保持既有 `eval_summary.json` 字段与 `metrics.csv` 兼容）。
  3. **遥测曲线与性能剖析面板**：迁入 `TelemetryDock`（ImGui 1.93 AA 折线、双 Y 轴与分段评测）与 `Performance` 剖析页（Windows DXGI 进程显存拆解 + 非阻塞 CUDA Event 步进耗时采样，以只读探针接入 `1.2.4` `Trainer`，绝不改变训练流逻辑）。
  4. **交互式视口与对比增强**：迁入 `CudaD3D11Texture` 只增不减纹理池（消除拖拽缩放重建卡顿）、读写锁分离的异步视口渲染准入（`viewer_admission`）、`NavCamera` 每帧 `update(dt)` 修复、`ImageCompare` FLIP Magma 热图（底层复用 `1.2.4` 既有 `src/training/metrics/flip.cu` 与 `metrics.cpp`）及 3 态评测控制/可取消手动评测。
- **关键适配红线**：
  - `params_panel` 必须如实映射 **`1.2.4` 瘦身后的真实 `OptimizationParameters`**（保留 `calibration_correction`、`GrazingSurfelPrior`、`behind_surface` 等有效开关，剔除 M1 已删的废弃参数），严禁照搬旧 `v2` 精简参数表导致 `1.2.4` 参数丢失或错绑。
- **M4 验收**：四预设零警告编译 + 全量 CTest 通过 + Delivery 无 GUI 编译干净 + GUI 启动与核心交互冒烟校验，交由用户进行真实场景训练与 3D 视口人眼验收。

---

### Stage 3（严格延后，不在本轮实施）

待 Stage 0–2 全部完成并经用户人眼验收通过、锁死新基线之后，再按独立专题逐项推进：
1. 双仓同步接入 `SceneBundle v3` + 单文件 `supervision.pack`；
2. 针对 `展厅`（反光弧面空洞）与 `厦门室内`（非刚性 LAS 漂移双层墙）的算法专项研究与独立 A/B 验证。

---

## 5. 验证策略与交付约定

1. **工程侧每里程碑强制门禁（Stage 1、M1、M2、M3、M4）**：
   - `GeosunPre`：`tools/windows/build.ps1 -Tests` 与 `-Delivery -Tests`，`/W4` 零新增警告，`CTest` 全通过；
   - `GeosunSplat`：`windows-release`、`windows-headless`、`windows-delivery`、`build-tests` 全 4 预设 `/W4` 零新增警告，`ctest --test-dir build-tests --output-on-failure` 100% 通过，`GeosunSplat.exe` 与 `gs_train.exe` CLI 冒烟通过。
2. **训练效果验收（用户人眼把关）**：
   - 本轮跳过 Phase 0 自动化原始 `1.2.4` 基线跑测；
   - 当用户需要肉眼验收时，优先采用本地 `input/` 下的快场景 **`小场景`**（室外/天空/植被）+ **`室内`**（强反光/墙面几何）做日常目检，最终收口加测 **`展厅`** / **`厦门室内`**，所有输出写入 `work/` 下新目录保留在本地，不覆盖已有 `work/` / `output/` 目录。
3. **实验记录**：
   - 在 `GeosunPre/docs/experiments.md` 统一追加 §35，记录旧 `v2` 归档决定、双仓减法重构各里程碑的编译/单测结果及后续用户验收结论。

---

## 6. 明确留给实施计划（Builder）的工程裁量项

以下纯实现细节不需要再次向用户确认，由实施计划与编码阶段按代码实情决定：
- `GeosunPre` 挑回 5 个提交时的具体冲突解决方式（保持每个提交原逻辑不变，仅剥离 `supervision.pack` / `oct16` 耦合）；
- `M1` 删除死分支的精确文件分批顺序（建议按模块小步提交，每批编过测过）；
- `M2` 替换 `nvImageCodec` 时 16-bit 缓存的精确本地编码格式（只要对训练期张量数值 100% 无损等价即可）；
- `M3` 中 `src/core/tensor/` 具体可清理的死算子列表与目录扁平化后的精确路径映射；
- `M4` 中新版 GUI 与 `1.2.4` `Trainer`/`TrainingSession` 之间的具体桥接适配层签名与非阻塞事件采集点布局。
