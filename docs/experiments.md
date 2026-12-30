# 实验记录

统一记录 `GeosunPre`（含跨仓协同的 `GeosunSplat`）关键算法、配置和产物规格改动后的实测对照数据与取舍结论，便于跨对话延续上下文；只写已实际观测到的数据。

> **历史归档说明（2026-12-25 收口）**：原 Batch 1–4、§1–§23.5（早期 `v1.2.x` / `LichtFeld-Studio` / 旧增量 SfM 快照）及 §24–§34（已在 §35 放弃并打 `archive/v2-cleanroom` 标签的洁净室分支过程实验）的完整明细均已留存于 Git 历史（`git log -p docs/experiments.md`），正向改动均已固化进契约与流程文档；以下仅提炼其中仍具长期“防复测 / 防踩坑”价值的负向与硬约束结论，正文自当前现役主线起点 **§35** 起连续保留原编号（保证所有跨节引用与历史提交索引一致）。

---

## 0. 历史关键否决与防踩坑索引（原 §1–§34 提炼）

| 来源 | 方向 / 问题 | 实测结论与硬约束（禁止复测或踩坑） |
| --- | --- | --- |
| **原 §1** (12-01) | CUDA `DENSE_SCHUR` 混合精度（`use_mixed_precision_solves=true`） | 在 `小场景` 中引入高达 **`27.091 mm`** 复跑平移漂移；中小规模标定矩阵（现行阈值 `schur_cols <= 6000`）必须强制纯 FP64（复跑漂移归零至 `<= 0.005 mm` / `0.0000°`）。 |
| **原 §3.1** (12-01) | `LoMa-R` 替换 `LoMa-B` | **否决 `LoMa-R`**：虽原始匹配多 `+6.6%–13.6%`，但 `展厅`/`电力` IMU 拒收配对反增 **`+24.1% / +33.3%`**，注册率与重投影误差双降；保留 `LoMa-B` 为唯一主线。 |
| **原 §3.2** (12-01) | 异步双鱼眼 `per_lens` 独立 IMU 时差 | **否决 `per_lens`**：双镜头与 IMU 共享同一硬件时钟，独立拟合反而使 `小场景` 预处理与下游 `PSNR/SSIM/LPIPS` 全面略退；严格保持单一共享时差 `EstimateImuTimeOffset`。 |
| **原 §7** (12-05) | 启发式光度硬裁切（`clip_mask`）与阴影/肩部降权（`w_dark`/`w_shoulder`） | **否决**：`clip_mask` 会对高亮白色变电站立柱挖出圆形黑洞，`w_dark`/`w_shoulder` 与 `1.5 px` 羽化会把静止阴影和碎石路面压暗为黑斑并导致表面收敛饥饿；光度仅保留匀光与帧级 `blur_weight`。 |
| **原 §8 / §23** (12-06 / 12-16) | 鱼眼/针孔深度排序翻转与墙顶巨型穿墙面片 | `ProjectionUT3DGSFused.cu` 针孔 `z_cam` 排序在俯仰视角下会让背后凸差墙体翻至前景穿墙；Pinhole 与 Fisheye `sort_depth` 须统一严格旋转不变的相机中心欧氏距离 `length(mean_c)`，且产物侧收紧 `max_screen_share = 0.08f`。 |
| **原 §21** (12-15) | 无空间门控的纯时序反向变形 LAS（`LasTimeWarp`） | **正式否决并撤回**：纯时序变形会撕厚交叉通次锐利墙体并破坏下游结构清理；非刚性弯曲 SLAM 纠偏须采用 §39 带半空间门控与双级自验证的 `LasDriftWarp`。 |
| **原 §23.5** (12-16) | SDK Delivery 打包运行期堆损坏（`0xC0000374`） | `GeosunSplat/CMakeLists.txt` 全局向 `nvcc` 传递 `GSPLAT_DELIVERY_MODE=1` 在 `BUILD_CUDA_PTX_ONLY=ON` 下会触发 `Trainer::initialize` 堆损坏；必须以 `$<$<COMPILE_LANGUAGE:CXX>:GSPLAT_DELIVERY_MODE=1>` 仅限 C++ 编译单元。 |
| **原 §31** (12-18) | 上游无夹逼法向积分（screened-Poisson）填补 LAS 空洞 | **否决**：在黑色凹槽切断上沿的悬臂弧面上，MoGe-2 系统俯仰偏置经无锚定积分线性放大，使 `展厅` 顶部凹陷由 `+1.50 cm` 恶化至 **`+7.74 cm`**。 |
| **原 §32** (12-19) | 下游 `depth_normal_weight`（Layer 2b）用 `n_gt` 反烤深度法向 | **否决并永久删除**：0%-LAS 空洞处 raw MoGe 法向存在 `+6°..+10°` 俯仰偏置，强开 Layer 2b 使 `展厅` 空洞退化且在 `厦门室内` 鼓出圆形伪包。 |
| **原 §33** (12-19) | 稠密单目脑补深度（`v5mono`）及 `nodepth` / `plasticity` / `sfminit` 三旁路 | **否决**：① `v5mono` 虽抬高 2D 指标，但 3D 目检平面呈波浪起伏且残留脏点；② 仅关深度（`nodepth`）无法根治空旷地面雾团；③ 强塑性（`plasticity`）致 `PA-PSNR` 回落且 `Hole<95%` 飙升至 `3.43%`；④ 纯 SfM 初始化（`sfminit`）在低纹理走廊长出 `44 cm` 漂浮地面。 |

---

## 35. 归档旧 v2 洁净室分支并完成 v1.2.4 受控减法基线收口（2026-12-19）

- **归档原因与基线重置（Stage 0）**：
  - §24–§34 共 11 轮实验及 `v124fix` 补丁后，旧 `v2`（已在双仓打本地注解标签 `archive/v2-cleanroom` 存档：`GeosunPre` `9403c79` / 标签对象 `059b051`、`GeosunSplat` `20aa080cc` / 标签对象 `3687354`）在 2D 清晰度/纹理细节、3D 几何平整度/干净度及新视角稳定性上仍全面落后于 `v1.2.4`。根因在于同时进行了 `GeosunSplat` 洁净室重写（丢失 `CalibrationCorrection`、`GrazingSurfelPrior`、`behind_surface`/`free_space`、blur-tolerant SSIM、解耦外观链与完整 `MRNF` 调度）及 `GeosunPre` 三轮上游方案切换。
  - 双仓本地 `v2` 已重置回 `v1.2.4`（`main`：`GeosunPre` `4334576`、`GeosunSplat` `a42084520`），远端 `origin/v2` 保持原位未推送（`GeosunPre` `940640c`、`GeosunSplat` `d865d43d2`），双仓 `v2` 的 `PROJECT_VERSION` 均升为 `2.0.0`（`main` 保持 `1.2.4`）。`GeosunPre` 已通过 `e9dc27a`（恢复 §24–§34 并建立 §35）与 `af11992`（保留 `main` 的 SDK `1.2.4` 堆损坏修复记录为 `§23.5`）留存全部历史实验记录。
  - 设计文档与执行计划（已归档至 Git 历史）：`docs/superpowers/specs/2026-12-19-v124-controlled-subtraction-design.md`、`docs/superpowers/plans/2026-12-19-v124-controlled-subtraction.md`。

- **上游 `GeosunPre` Stage 1 回迁（`af11992..f270002`，5 个已验证提交，`29 files changed, +2238 / -340`，`src/` `71 -> 71`）**：
  - 保持 `SceneBundle v2`（`kVersion = 2u`）散文件 PNG 交付契约与 `v1.2.4` SDK 边界，零 `supervision.pack` / `normal_oct16` 耦合：
    1. `619c5b6`（源自 `445bea3`）：P0–P2 审查修复、`PROJECT_VERSION 2.0.0`、CUDA `-Xcompiler=/utf-8`、CUB GPU Top-K、大小写不敏感匹配、`cap_resolver` 与 SDK 错误码详情格式化（剥离 `supervision.pack` 与 SDK 边界收紧）。
    2. `6e2350b`（源自 `f8b1351`）：OOB 与室内天空掩码清零后重算 `depth_u16` 与 `min/max_distance_m`（`RequantizeDepthU16AfterMasking`，剥离 `normal_oct16`）。
    3. `d2d3d54`（源自 `6741390`）：`MogeSkyFusionVersion = 3` / `BuildLasSolidGrid` 四象限包围近景实心墙面桥接。
    4. `51a7b70`（源自 `34bd9f1`）：世界原点平移不变 `RigLink`、重锚后重关联真实 LAS 平面与卷帘迭代轨迹合并 `MergeShutterTracks`。
    5. `f270002`（源自 `0629104`）：`DetectFixedRigOccluders` 单位 Sobel `1/8` 尺度归一化与 SfM 停滞 `NavigationGate` 只读诊断日志。

- **下游 `GeosunSplat` Stage 2 受控减法与暗房 GUI 迁回（`a42084520..1624f507a`，14 个提交）**：
  - **规模变化（`v1.2.4..1624f507a`）**：`src/` 跟踪文件 **`628 -> 595`**（`-33`；其中 `src/training/` `263 -> 223`、`src/gui/` `36 -> 47`），`external/` **`258 -> 6`**（`-252`，移除 `external/nvImageCodec`），仓库总跟踪文件 **`975 -> 688`**（`-287`）；代码行变化 `src/` `615 files changed, +25,977 / -40,001`（净 **`-14,024`** 行），排除 `external/` 为 `642 files changed, +27,413 / -41,044`（净 **`-13,631`** 行），含 `external/` 全仓共 `895 files changed, +27,413 / -87,317`（净 **`-59,904`** 行）。
  - **分阶段提交明细**：
    1. **M1a** `a486bed39`（`76 files, +293/-11,978`，删除 37 文件）：移除未用策略与死旁路（`mcmc`、`igs+`、`strategy_factory`、`blob_seeding`、`popspa`、`noise_infill`、`ppisp_controller`/`pool`/`file`、`normal_bilateral_grid`、`normal_auto_generate`、`capture_sessions`、`session_colors`、`perf_bench`、`splat_mesh_parallel`）。
    2. **M1b** `b79c444d6` + `269617d97`（`50 files, +462/-2,347`）：锁定 3DGUT 与 `SH0 + SB2` 训练/导出（删除 `adam_shN_joint.cu`、`!gut`、`sh_rest_reg`、`BackgroundMode::Modulation` 与废弃 CLI/JSON 开关），新增回归单测钉死 `CornerWedges` 与独立 SH-3 查看器兼容性。
    3. **M2** `7c5053162` + `40c273c16`（`273 files, +2,009/-50,307`）：移除 `external/nvImageCodec`（252 个跟踪文件）与 `nvcodec_image_loader.{hpp,cpp}`，替换为原生 `CUDA::nvjpeg`（`NvJpegDecoder` + 事件池化防跨流 `nvjpegJpegState_t` 竞态 + `ScopedCudaDevice`）+ `libjpeg-turbo` + 无损 `LFZSIDE\x01` `zlib` 边车缓存，完整保留 `v1.2.4` Lanczos-2 缩放数学。
    4. **M3** `aa8ee16aa`、`9750b00f4`、`a23891a42`、`b1c42d05a`（`583 files, +9,948/-18,286`）：升版 `2.0.0`、收敛为 Windows-only 构建并新增 `windows-delivery` 预设、清理零调用死代码（`nn/attention.cu`、`tensor_nn_ops`、`fused_adam_types.h`、`kernel_utils.cuh` 等，净 `-8,156` 行）、拍平 147 个 `src/*/include/` 头文件至 `src/`、552 文件命名空间统一迁移为 `geosun::splat::*`。
    5. **M4a** `b0178e0dc` + `c9e63fe2c`（`16 files, +3,180/-176`）：在 `LFKP` `.resume` 上补齐 `RunArtifacts` 持久化（`#ifndef GSPLAT_DELIVERY_MODE` 隔离）、线程安全 `AttachableFileSink`、只读 DXGI 与非阻塞 4 槽 CUDA-Event `PerfSnapshot`，以及 `TrainingSession` 生命周期/可取消手动评测控制。
    6. **M4b** `22519469b` + `79b658e77`（`48 files, +11,563/-4,296`，严格限于 `src/gui/`）：迁回三栏暗房 GUI 壳（`telemetry_dock`、`command_palette`、`confirm_modals`、`outliner_panel`、`start_train_modal`、`toast_overlay`，移除 `log_drawer`），`params_panel` 完整绑定真实 `v1.2.4` 训练参数、`ImageCompare` 复用 `flip.cuh` Magma 热力图、所有 D2H/分配/staging 上传严格移出 Trainer 锁、导出弹窗与 `SH0` 实际输出对齐、取消弹窗正确回滚 eval 策略；`src/gui/` 严格受 `GSPLAT_ENABLE_GUI` 门控（`CMakeLists.txt`、`src/app/CMakeLists.txt`、`src/app/main.cpp`）。
    7. **终审修复** `1624f507a`（`6 files, +39/-8`）：修复 GUI 手动停止训练时 `user_stopped` 状态误判为 `Completed` 及与 `runAutoExports()` 的竞态（`stopTraining()`/`joinWorker()` 先置 `train_thread_.request_stop()` 再调 `trainer_->request_stop()`）；新增 `Trainer::flush_optimizer_lazy_steps()`（持独占 `model_access_mutex_` 并等待渲染读端完成），使周期性/终态/手动 Checkpoint 落盘前均 flush 延迟 Adam 步，并在 `saveCheckpoint()` 与 `title_bar` 菜单拦截运行中/未达暂停安全点时的保存；修正 `telemetry_dock` `EvalMode::Off` 文案准确提示需改选“仅最终评估”或在启动前开启评估。
  - **保留的 `v1.2.4` 核心不变量**：`corner_wedges`、`CalibrationCorrection`、`GrazingSurfelPrior`、独立 SH-3 `.ply`/`.sog`/`.resume` 查看与渲染、`LFKP` `.resume` 检查点与 `RunArtifacts`、`v1.2.4` `mrnf_defaults()` 默认路径零训练数学漂移。

- **最终构建、测试与审计状态（2026-12-19 Task 9）**：
  - **`GeosunPre`（`f270002`）**：
    - Delivery（`tools/windows/build.ps1 -Delivery -Tests`）：增量 `ninja: no work to do`，0 新增警告，CTest **`2/2` PASS**（`geosunpre_unit_tests` `51/51` + `geosun_sdk_unit_tests` `1/1`）；`gs_pre.exe info` 输出 `Geosun 3DGS Runtime`（exit `1`，符合交付脱敏契约）。
    - Release（`tools/windows/build.ps1 -Tests`）：增量 `ninja: no work to do`，0 新增警告，`build\ninja\bin\geosunpre.exe info` 返回 `"version": "2.0.0"`、`"revision": "v1.2.4-7-gf270002"`；`geosun_sdk_unit_tests` `4/4` PASS，但既有 CUDA 流竞态测试 `SupervisionGpu_TiledMultiCameraParity` 在 Task 9 四次执行中出现 **`2/4` 偶发失败**（`got=inf, expected=5`，与 Task 2 记录一致，见下方待办）。
  - **`GeosunSplat`（`1624f507a`）**：
    - Clean `windows-release`（`scripts\build-windows-release.cmd`）：`33 s` 通过，**0 警告、0 光栅化内核重编**；`build-windows-release\GeosunSplat.exe --version` 输出洁净 `Geosun Splat v2.0.0-dev-14-g1624f507a (1624f507a)`（无 `-dirty`），`--headless --help` 退出码 `0`。
    - 分里程碑历史验证：M1a `100/100` CTest + Release + Delivery；M1b `103/103` CTest + Release + Delivery；M2 `105/105` CTest + Release + Delivery；M3 `windows-release` / `windows-headless` / `windows-delivery` 通过（`build-tests` 于 `[257/263]` 按 Ruling U-1 取消）；M4a/M4b 增量 `windows-release` 0 警告通过。
  - **目录与 Git 洁净度**：双仓均无已跟踪脏文件，本地 `main`、`v2` 与 `archive/v2-cleanroom` / `v1.2.4` 标签完好，`origin/v2` 未改动；`input/`、`models/`、`work/`、`output/` 均未改动；既有未跟踪文件（`GeosunPre` 旧计划/规格草稿、`GeosunSplat` `.codegraph/`、`docs/`、`resources/weights/perceptual_vgg16_fp16.bin`）均原样保留。

- **显式延期与待办项**：
  1. **Ruling U-1（用户编译耗时指令）**：M3 之后 `GeosunSplat` 的 `build-tests` CTest 与最终 `windows-headless` / `windows-delivery` 重建已按用户指令延期，待光栅化编译耗时与预设精简专项完成后统一补跑。
  2. **实景画质与 3D 效果人工验收**：`小场景` / `室内` / `展厅` / `厦门室内` 的实景训练与肉眼检查待用户执行。
  3. **桌面交互式 GUI 手工冒烟**：三栏暗房界面、D3D11 只增不减纹理缩放、FLIP Magma 热力图、训练期 `telemetry_dock` 曲线、`start_train_modal` 及独立 SH-3 查看待用户实操核验。
  4. **既有单测偶发竞态**：`GeosunPre` `tests/unit_tests.cpp` 的 `SupervisionGpu_TiledMultiCameraParity` 存在 `CopyH2D`（stream 0）与非阻塞流缺少同步的偶发竞态，本轮范围外暂未改动，建议后续单独修复。
  5. **次要非阻塞清理项**：Task 4–8 审查记录的轻微后续优化项汇总于 `.superpowers/sdd/v124-subtraction/progress.md`。

---

## 36. `GeosunSplat v2` Phase 1 纯 CUDA/系统工程加速专项（`feat/v2-phase1-2x-perf`，2026-12-20）

- **目标与路线（Approach B — 两阶段解耦之 Phase 1）**：
  - 在 `GeosunSplat v2`（分支 `feat/v2-phase1-2x-perf`，基线 `b0d8966e5`，`GeosunPre` 零代码修改）上仅实施**零数学漂移**的纯 CUDA / 系统工程优化（WS1–WS6，共 19 个提交 `b0d8966e5..2ec78d6eb`），保留完整 3DGUT 双鱼眼卷帘主线、`v2` 全套几何/外观监督栈、`SH0 + 2-lobe SB` 与纯 FP32 梯度精度（`tests/test_phase1_photometric.cpp` 0 行修改）；算法协同提速（`K=4` 惰性法向、DashGaussian 进度、延迟 SB、代数二次 `rho2` 反向核等）留待 Phase 2。
- **核心改动（WS1–WS6）**：
  1. **WS1（`bwd_splat_kernel` 零寄存器溢出 + 活跃像素压缩 + `kValueOnlyGeom`）**：消除 `CDIM=8 Extra` `152–192 B` 局部内存 spill（96 个实例化全过 `glob=1 && STACK==0`、`STACK <= 48 B`、`0 bytes spill stores/loads`），保留 4 组逐命中高频图（`s_cv_target`/`s_free`/`s_behind`/`s_prior_depth`）于纯 FP32 SMEM（`kSplatBwdSurvivors=72`、`kSplatBwdMinBlocks=10`、`10 blocks/SM`；实测迁出 SMEM 改逐命中 `__ldg` 曾导致 `raster_bwd` 回退至 `17.59 ms`，热修 `0eb58df08` 恢复后降至 `9.41 ms`）；增加 `__ballot_sync` 2-pass 活跃像素压缩与 `kValueOnlyGeom` 编译期裁剪。
  2. **WS2（`adam_sb_joint` 零溢出 + `Sh0` `dc_reg` 脏块位图）**：全部 6 个 `adam_step_sb_joint_from_color_cu` 实例化 `STACK: 128–416 B -> 0 B` 并用 `w / cos_sim` 省去第 2 次 `powf`；新增 ~10 KB `sh0_oob_block` 脏块位图接入 `step_gut_fused_sh0` 与 `step()`，在 `Morton`/`MRNF` 重排及紧缩 `dc_max_rgb` 时全量失效。
  3. **WS3（宿主零抖动：`HostCameraMapCache` + Windows 缓存防溢出 + TBB `GrazingSurfelPrior`）**：新增 Pin-on-Fill `HostCameraMapCache`（预算 `min(4096 MiB, 12% RAM)`、薄结构优先、2×4 MiB staging 槽、动态 RGBA 旁路、原生 FP16 `edge_weight_map`）；`PipelinedImageLoader` Windows 默认上限降至 `55% RAM` + O(1) LRU + 无锁盘溢出与 `in_flight_spill_bytes_` 严格双阶段上限 + `_heapmin()`/`HeapCompact` + 5 s 冷却与恢复回升；`GrazingSurfelPrior::build_from_initial_points` 改 TBB 固定分块（`<= 64` 块按 `0..C-1` 确定性归并）+ 胶囊 AABB 预剪枝（`5,114 ms -> 95.8 ms`，**53.4×** 加速，逐比特一致）。
  4. **WS4 & WS5（单遍 UT 紧凑投影 + 64B `VisibleSplat` AoS + 8 行线性卷帘 + 紧凑 `[nnz]` L2 VJP + `Intersect` 单 Band Gather & 重叠推测排序）**：单遍 `projection_ut_3dgs_compact` 含容量溢出自动回卷重跑与 `GSPLAT_DETERMINISTIC=1` 回退；前后向 4×`float4` `__ldg` 消费 `VisibleSplat`（含 `kGlobalShutter == is_global_shutter_launch` 契约守卫）；8 行线性卷帘带 `1e-4 m` 曲率/NaN 失败关闭守卫；紧凑 `[nnz]` VJP 累积与无锁散写；`Intersect` 单 Band Gather + 哨兵尾填充重叠推测排序与 pre-loss `cudaEventSynchronize` 精确回退。
  5. **WS6（双输出深度引导 + 零 `clone()` 外观链 + 零分配掩码 + 稀疏 `52 MB` 清零/持久 TLS `gid_to_vis` + 异步周期检查点）**：单核双输出米制深度引导（0-ULP）、`BilateralGrid`/`CameraVeilingGlare` `apply_to` 缓冲复用、NaN 安全原地掩码核、`SparseRowResetState` 状态机稀疏清零与持久 TLS `gid_to_vis`、以及带严格 Join 屏障与 `< 2 GiB` 低内存同步回退的 `VectorOstreamBuf` 后台周期检查点写盘（`LFKP` 逐字节兼容）。
- **构建、单测、SASS 与交付审计（`2ec78d6eb`）**：
  - `windows-release` + `windows-headless` + `windows-delivery`（多 SM `80-virtual;86-real;89-real;120-real`、`gs_train.exe`、`GSPLAT_DELIVERY_MODE=ON`）全部 **0 新增 `/W4` 警告**，交付 CLI 零内部开关泄露。
  - CTest **`131/131`（100%，新增 16 项严格 TDD 回归单测）**，`tests/test_phase1_photometric.cpp` 0 行修改且 100% 通过。
  - `cuobjdump --dump-resource-usage`（SM 120）：96 个 `bwd_splat_kernel` 变体 `glob=1 && STACK!=0: 0`、`STACK > 48: 0`；6 个 `adam_sb_joint` 变体 `STACK: 0`；`visible_splat_vjp_scatter_kernel` `REG=48 STACK=0`。
- **实景全量 A/B 对照（`展厅`，RTX 5070 Ti 16 GB，统一 `--full-budget-schedule --seed 42 --eval --test-every 8 --eval-steps 7000,31000 --eval-flip --eval-photo-align --no-save-eval-images --export sog`，74 留出视角）**：

| 版本与输出目录 | 训练耗时（含 2 次 Eval） / 均速 | 相对基线 / 旧参考提速 | 分段速度 `1k / 3k / 15k / 30.5k` (`it/s`) | `GrazingSurfelPrior` | 31k `Raw / Aligned / PhotoAligned` PSNR (dB) | 31k `Raw / Aligned` SSIM | 31k `FLIP` / `NormalDeg` / `DepthAbsRel(med)` | `>1m` 巨点 / 盘溢出 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **基线 (`b0d8966e5`)** ([work/展厅-v2-perf-baseline](../work/展厅-v2-perf-baseline)) | `845.18 s` (`36.7 it/s`) | `1.00×` / `1.20×` | `53.2 / 32.4 / 38.0 / 44.9` | `5,114.3 ms` | `22.9589 / 23.2856 / 24.4864` | `0.8395 / 0.8496` | `0.2373 / 16.202° / 0.0058 (0.0050)` | `2` / `0` |
| **Wave 1b (`0eb58df08`)** ([work/展厅-v2-perf-w1b](../work/展厅-v2-perf-w1b)) | `687.82 s` (`45.1 it/s`) | `1.23×` / `1.47×` | `60.7 / 40.9 / 47.2 / 53.7` | `99.4 ms` | `22.9287 / 23.2540 / —` | `0.8394 / 0.8495` | `0.2380 / 16.207° / 0.0057 (0.0050)` | `0` / `0` |
| **Wave 2 终版 (`2ec78d6eb`)** ([work/展厅-v2-perf-w2](../work/展厅-v2-perf-w2)) | **`665.19 s` (`46.6 it/s`)** | **`1.27×` (`-180 s`) / `1.52×`** | **`63.7 / 42.2 / 49.1 / 55.7`** | **`95.8 ms` (`53.4×`)** | **`22.9543 (-0.005) / 23.2812 (-0.004) / 24.4694`** | **`0.8393 / 0.8494`** | **`0.2374 / 16.167° (-0.035°) / 0.0058 (0.0049)`** | **`0` / `0`** |

  - **7k 节点质量对照**：Baseline `Raw 23.0230 / Aligned 23.2868 / Normal 14.238°` vs Wave 2 **`Raw 23.0278 (+0.005) / Aligned 23.2923 (+0.006) / Normal 14.217°`**。
  - **峰值显存**：`展厅` 训练全程总 GPU 显存峰值 **`5,215 MiB`**（含 Windows 桌面，仅占 16 GB 显卡 `32%`，远低于历史基线 `8,131 MiB` 与 `+256 MiB` 门限）。
  - **跨场景 2,000 步冒烟回归（`2ec78d6eb`，零 NaN、零溢盘、完整 SOG 导出）**：
    - **`小场景`**（室外含天空盒 SH3、296 图行卷帘、`2.5M` 点，[work/小场景-v2-perf-smoke](../work/小场景-v2-perf-smoke)）：`72.22 s`、`GrazingSurfelPrior 92.8 ms`、37 留出视角 `PSNR 19.37 / Aligned 19.57 dB`、`SSIM 0.7259`、`NormalDeg 11.60°`、`>1m=0`；
    - **`厦门室内`**（闭合室内、878 图**列卷帘**、旋转裁剪盒、`1.9M` 点，[work/厦门室内-v2-perf-smoke](../work/厦门室内-v2-perf-smoke)）：`87.18 s`、`GrazingSurfelPrior 76.3 ms`、110 留出视角 `PSNR 21.23 / Aligned 21.34 dB`、`SSIM 0.8392`、`NormalDeg 11.91°`、`>1m=0`。
- **Phase 1 实测复盘与迈向 `>= 2.0×` 的下一步（Phase 2）**：
  - Phase 1 已在**严格零质量退化**（`ΔPSNR = -0.0046 dB`、`ΔNormalDeg = -0.035°` 略优）下将 `展厅` 31k 实测总耗时由 `845.2 s` 压至 `665.2 s`（`1.27×` vs `b0d8966e5`、`1.52×` vs 旧 `1,011 s` 基准，`raster_bwd` 降 `-52%`）。
  - 剩余 `21.46 ms/it` 的两大主瓶颈经 `GSPLAT_GUT_PROFILE=1` 定量定位：① **`raster_bwd ≈ 9.8 ms/it`（46%）** 仍使用 `ray_gaussian_power` 的 `rsqrtf` + 3 次 `cross` + `safe_normalize_bw_precomp`，且在 RTX 5070 Ti 48 MB L2 下 `CompactVjpGradBuf`（13 次原子加 + 30–45 MB清零 + scatter）收益接近中性；改用代数二次型 `rho2`（零 `rsqrtf`/零 `cross`）并评估 `CompactVjpGradBuf` 门控有望再降 `2–3 ms/it`；② **非 GUT 阶段仍占 `~7–8 ms/it`（35%）**，叠加 Phase 2 算法协同（`K=4` 惰性法向监督减免 75% `CDIM=8 Extra` 步、DashGaussian 动态分辨率进度、延迟 SB 激活）方能将总耗时从 `665 s` 进一步压至 `<= 422 s`（达成 `>= 2.0×` 目标）。
- **未验证项**：① 尚未合入 `v2`（待用户选择合入/PR/保留分支）；② 未执行桌面 GUI 交互冒烟及超 4M 点大场景（如 `电力`）全量训练验证；③ 因非管理员权限限制（`ERR_NVGPUCTRPERM`），未采集 Nsight Compute 硬件计数器。

---

## 37. `GeosunPre` 上游四项根因修复（`厦门室内` 漂移/漂浮点/近距偏浅与空洞，2026-12-20）

- **问题根因与修复路线（Approach A 阶段 1：先动上游、`GeosunSplat` 核心零修改）**：
  - 针对 `output/厦门室内` 三类实景缺陷：① 前台 `"ORIGIN / DRONES"` 缺失 `'D'/'S'`（前台墙 `+13.8 cm` LAS–SfM 局部漂移 + 孤立字母在 92% 视角被 `free_space` 压死）；② 展厅地面 `370` 个近地漂浮点（`1.las` 含 `74,217` 行人点、`StaticMasks::Judge` `0.20` 低门槛误放回 67 个驻留行人块、`Apply()` 最近邻升采样 `floor` 偏置残留 1px 虚线边、行人残点致 `00145..00150-L` 子面尺度崩塌与 `0.85` 负门限挖坑）；③ 白柱 Face A 疑似 Alpha 空洞（`+7.3 cm` 局部漂移 + 近距 `EstimateSurfels` 无 PCA 平面吸附与 `MaxSplat=8` 导致 `-1.6~-8.0 cm` 偏浅 + `00062-R` 路人点 `-39.7 cm` 深度坑）。
- **上游四模块改动（分支 `v2`，基线 `bdef786`）**：
  1. **Module 1 (`StaticMasks`)**：静态恢复门槛收紧至 `MinRatio = 0.65` 且新增 `MinSpanShare = 0.60`（需覆盖该空间点总被观测时间跨度 `>= 60%`）；`Apply()` 改用自适应恢复膨胀核 `2 * ceil(max(w/grid.x, h/grid.y)) + 1`（4000/1024 下为 `9×9`）消除 1px 左上残边；持久化 `cache/static_masks/rig_mask_{0,1}.png`。
  2. **Module 2 (`DynamicLasFilter`)**：在 `PrepareSupervisionLasProjections` 单遍扫描 LAS 时按最终静态掩码（排除 `rig_mask_{0,1}.png` 与有效域外）剔除距相机 `< 0.30 m` 贴脸点及同步 `gps_time`（自动识别 `week_seconds`/`adjusted_gps`/`full_gps`，重合 `< 10%` 或无时间字段自动降级）`±0.60 s` 窗口内全部观测落入动态掩码（`dyn_hits > 0 && static_hits == 0`）的瞬时动态点，同步净化 `las_proj.bin` 与共享 `LasReachData`（`points3D.ply`）。`BuildStaticMasks` 改用临时未过滤面元缓存随用随放。
  3. **Module 3 (GPU 面元吸附 + `monocular.cpp`)**：`EstimateSurfels` 将平面面元 `out.raw` 沿法向吸附至局部 trimmed-PCA 平面并收紧 `MaxFootprint = 0.03 m / MaxSplat = 3`；`FitFaceToLas` 收紧 `a_scale ∈ [0.35, 3.0]`、最优拟合相对残差 `<= 0.30`（保持既有 `2×` 前景过冲测试 `rel_scale = 0.2857` 兼容）并新增同图跨子面纯尺度 `[0.40, 2.50] * med_a` 拒止；`ComputeLasDepthConfidence` 将缺失 LAS 法向的 `w_norm` 从 `1.0` 降至 `0.35`，Pass 0 双边 `0.85` 负门限仅对 `conf >= 0.50 && n_las · n_moge >= 0.70` 开放；`EncodeMogeSsiMaps` 增加 `las_ignore_mask`。
  4. **Module 4 (`OrientedDriftGrid` + 两阶段漂移屏蔽 + SfM 补种)**：当 `cleanup.used == true` 时读取预清理模型（如 `cache/shutter.bin`，附加 `track >= 3 / error <= 1.5 px / parallax >= 1.5° / sigma <= 0.05 m` 纯几何门控）与干净 `las_proj.bin` 构建 `1.5 m × 6` 世界主导法向桶漂移网格（`|err| <= 0.35 m` 拒止玻璃穿透，`3×3×3` 同法向邻域判定 `points >= 3 && obs >= 10 && |med| >= 0.045 m && p75 >= 0.060 m`）；Stage 1 (`pre_drift_grid` 含缺失法向 `IsDriftedFacing` 回退) 保护子面/双边对齐，Stage 2 (`post_drift_grid` 并集 `5×5` 膨胀) 清零漂移面 `depth_u16`/`normal_rgb` 且保持 `masks/` 实心 `255`；漂移面视觉 SfM 种子点在 `ExportLasPly` 抽稀后追加并跳过 `RecolorPlyDiffuseBuffer`（保留 SfM 均值 RGB）。
- **实景 `厦门室内` 增量导出与上游数据核验（终版 `aaccb11`：[work/厦门室内-upstream-fix-r2](../work/厦门室内-upstream-fix-r2)，对比基线 [output/厦门室内](../output/厦门室内)）**：
  - **回读校验**：`run.ps1 check` 全量通过（`passed: true`，878/878 图，`depth_pixels = normal_pixels = 495,649,972`）。

| 核验维度 | 基线 (`output/厦门室内`) | 修复后终版 (`work/厦门室内-upstream-fix-r2`) | 核验结论 |
| --- | :---: | :---: | --- |
| `StaticMasks` 展厅驻留行人误放回 | 67 块误放回（`00143-L` 两名行人全未遮） | **`0` 像素 / `0` 图误放回**（`00143-L` 实心遮蔽、`+465,605` 零掩码像素，无 1px 残边） | 根治 |
| `DynamicLasFilter` 动态 LAS 清洗 | 无 | 剔除 `481,630` 近相机 + `1,928,462` 同步动态点（共 `2,410,092 / 221,111,219`，`week_seconds`，支持首段无曝光 lead-in 多块续探） | 生效 |
| `points3D.ply` 展厅行人清零与前墙补种 | `1,455,725` 点（展厅行人区 `27,746` 点、无 SfM 补种） | `1,426,519` 点（`1,422,563` LAS + **`3,956` SfM 种子**；展厅行人区清掉 **`9,851`** 点；前台 Logo 墙命中 **`1,004`** 种子、墙心 `593` 点与 LAS 偏移 `-22.9 cm`） | 根治 |
| 全量 878 图 LAS–MoGe 中位绝对误差 | `p50 = 9.6 mm / p90 = 18.1 mm` | **`p50 = 7.0 mm (-27%) / p90 = 14.3 mm (-21%)`** | 显著改善 |
| 子面纯尺度崩塌（`aligned_scale < 0.35` 且无仿射平移） | `90` 个子面（如 `00145-L` `0.138`、`00148-L` `0.119/0.381`） | **`0` 个纯尺度崩塌**（剩余 9 处均为 `b=+0.27~+1.12 m` 正常仿射斜率；`00147-L` 空地黑坑与 `00062-R` `-39.7 cm` 黑坑完全消失） | 根治 |
| `OrientedDriftGrid` 定向漂移屏蔽 | 无 | `194 / 967` 定向体素（同号自身门控消除 12 个邻域漫延误标、并行构建耗时 `5.18 s`）、`145.2M` 深度像素置零（单次 `5×5` 膨胀精准覆盖前台 Logo 墙与白柱/窗帘漂移面，保留天花板/走廊/办公桌及展厅正常面） | 生效 |

- **未验证项**：按用户安排跳过本轮 `GeosunSplat` 下游重训，终版交付目录 [work/厦门室内-upstream-fix-r2](../work/厦门室内-upstream-fix-r2)（以及初版 [work/厦门室内-upstream-fix](../work/厦门室内-upstream-fix)）均保留本地供直接试训验证图 1/2/3 渲染效果；室外含天空/无 `gps_time` 场景端到端实景导出未在本轮覆盖（已在单元测试锁定 `full_gps`、lead-in 续探、`< 10%` 降级与旋转坐标系）。

---

## 38. SfM–LAS 错位根因定性（单图光学证伪）与薄双面墙/红降平面约束修复（`展厅` + `厦门室内`，2026-12-21）

- **关键诊断结论（两场景根因截然不同）**：
  1. **`展厅`（GEOSUN 走廊薄墙分层）确实是 `GeosunPre` 对齐缺陷**：GEOSUN 隔墙厚仅 `10.8 cm`，北侧展厅面密（`14,227` 体素）、南侧走廊面稀（`2,066` 体素），原 `CoherentSurfaces` 的 `k=20` 欧氏 PCA 穿透薄墙导致南侧连贯率 **`0.0%`**（`0/148` 点获得平面约束），叠加密集瓦片惩罚将南侧权重压弱 `7.6×` 与 `p.error <= 2` 引起的 `shutter.polish` 两周期震荡，使南侧墙漂离 LAS `-38.2 mm`。
  2. **`厦门室内`（前台白柱鼓包）100% 证实是上游 `1.las` 自身 LiDAR-SLAM 弯曲 `0.872°`（`125–150 mm`），而非 SfM 弯曲**：
     - 同一静止单张实拍照片 `00136-L.JPG`（去卷帘偏移仅 `-0.03 px`）经开放门洞同时直视前景展厅白柱与背景前台奖牌架：当相机刚性锁定至展厅 `1.las`（前景白柱与展厅后墙 `0 px` 贴合）时，前台 `1.las`（奖牌架、玻璃门框、黑椅、吊灯、ORIGIN 字样）整体向右偏离真实像素 **`+14.1 px`（`+125 mm`）**；将 `1.las` 旋转 **`0.872°`** 对齐前台后，前景展厅白柱与后墙立即反向错开 **`-15 px`**（在 `00130-R`/`00104-L`/`00109-R`/`00138-L`/`00430-R` 呈同号 `8–14 px` 矛盾，反向视角 `00046-R` 从前台锁定回看展厅无人机亦呈 `+6.7 px` 矛盾，且 `cleaned.bin` 与出厂 `1.pro` 内参完全一致）。
     - 相反，纯视觉 `SfM`（`visual.bin` / `cleaned.bin`）在上述全部跨房间单图上均以 `1.00–1.23 px` 无偏同时拟合两房间。先前将弯曲的 `1.las` 投影至正确 `SfM` 相机生成深度/法向监督与 `points3D.ply` 初值（且简化方案去掉 `OrientedDriftGrid` 后，`125 mm` 漂移低于 `GrazingSurfelPrior` `180 mm` 自否决门槛并落在 GM 深度与 `0.85` LAS 法向融合有效带内），导致 3DGS 前台白柱被拉出鼓包。
     - 由此也否决了实验性 `CovisibilityWarmStart`（强制用同样弯曲的 `CameraPos` 掰弯正确 `SfM` 会引入 `+158k` 视觉代价与 `14 px` 光学冲突），已彻底移除不留包袱。
- **核心改动（分支 `v2`，涉及 [alignment.h](../src/alignment/alignment.h)、[alignment.cpp](../src/alignment/alignment.cpp)、[optimization.h](../src/sfm/optimization.h)、[optimization.cpp](../src/sfm/optimization.cpp)、[shutter.cpp](../src/sfm/shutter.cpp)、[structure.cpp](../src/sfm/structure.cpp)、[unit_tests.cpp](../tests/unit_tests.cpp)、[reconstruction.md](reconstruction.md)）**：
  1. **薄双面墙局部单面恢复与三维杂波拒止**（`Surfaces`）：对 `voxel <= 0.12 m` 且原始 `k=20` PCA 无效或噪声 `> 2.5 cm` 的体素，在 `k=36` 邻域按确定性 16 对叉积法向执行薄片/外包壳（`[slab, 3*slab]`）浓度比 `>= 0.70` 检验与局部重拟合，将 `展厅` GEOSUN 南侧连贯率从 **`0.0% -> 72.4%`**，同时合成三维随机植被杂波误检率为 **`0.0%`**。
  2. **去瓦片惩罚与红降 Cauchy 平面约束**：`BuildPlaneConstraints` 移除误伤薄墙双面的密集瓦片惩罚，以 `PlaneBaseSigma = 8 mm` 为噪底（粗糙面保留实测局部噪声）并按轨迹长度 `sqrt(min(tl, 9) / 3)` 匹配视觉射线数；`Optimize` 改用红降 **`CauchyLoss(PlaneGate / PlaneBaseSigma)`**（`PlaneGate = 2.5 cm`）加 `ScaledLoss`——对 `1–4 cm` 真实 SfM 漂移拉力较旧版增强 `2×`，对 `> 10 cm` 弯曲 LAS 离群区拉力红降至低于旧版（消除了中间实验 `Huber(45 mm)` 撕裂 `厦门室内` ORIGIN 墙 `648` 点超 `2 px` 的副作用）。
  3. **`LasPlaneConstraints` 误差门限解耦与多轮收敛**：增加 `max_error` 参数（默认 `2.0 px` 供 `CleanSparseStructure` 保留率校验，`shutter.cpp` 传入 `3.0 px` 消除 `polish` 平面数两周期震荡）；`JointRefinement` 补齐 `scene_p90_floor` 与 `unstable_images` 诊断、最多 3 轮重关联；`shutter.polish` 增加 LAS 平面 P90 续轮判据。
  4. **新增单测**：[tests/unit_tests.cpp](../tests/unit_tests.cpp) 新增 `Optimization_PlaneGatePullsDriftedWallAndBoundsOutlier` 与 `Alignment_ThinWallPlanesAndClutterRejection`（覆盖 `11 cm` 疏密双面薄墙与 `4500` 点三维随机杂波）。
- **构建、单测与双实景 `align -> shutter -> cleanup` 对照（均零新增 `/W4` 警告，`CTest 2/2 PASS`）**：

| 场景与工作目录 | `align` `p2p` (`med / p90`) / `joint` | `shutter.polish` 平面数 / `used` | `cleanup` `used` / 保留率 | 最终重投影 (`med / p90`) | 最终平面残差 (`med / p90`) | 关键区域核验 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| **`展厅` 基线**（[work/展厅](../work/展厅)） | `5.49 / 16.30 mm` (`True`, `0` 异常图) | `48,750` (`True`) | `True` (`96.41%`) | `0.826 / 1.990 px` | `5.32 / 15.91 mm` | GEOSUN 南侧 **`-38.2 mm`**（`0.69 px`） |
| **`展厅` 修复后**（[work/展厅-sfmfix](../work/展厅-sfmfix)） | **`4.37 / 15.07 mm`** (`True`, `0` 异常图) | **`69,331`** (`True`) | **`True`** (`95.50%`) | **`0.829 / 1.991 px`** | **`3.92 / 14.59 mm`** | GEOSUN 南侧 **`-22.2 mm (-42%)`**（`0.80 px`） |
| **`厦门室内` 基线**（[work/厦门室内](../work/厦门室内)） | `11.55 / 47.05 mm` (`True`, `0` 异常图) | `38,366` (`True`) | `True` (`91.33%`) | `0.998 / 2.210 px` | `10.68 / 42.00 mm` | ORIGIN 墙 `1.207 / 1.793 px`（`>2px: 24`） |
| **`厦门室内` 修复后**（[work/厦门室内-sfmfix](../work/厦门室内-sfmfix)） | **`7.60 / 47.43 mm`** (`True`, `0` 异常图) | **`74,946`** (`True`) | **`True`** (`90.59%`) | **`1.005 / 2.210 px`** | **`7.46 / 40.10 mm`** | ORIGIN 墙 **`1.218 / 1.802 px`（`>2px: 23`，未撕裂）** |

- **未验证项与下一步**：
  1. 已增量导出 [output/展厅-sfmfix](../output/展厅-sfmfix) 并通过 `run.ps1 check` 全量回读校验（`passed: true`，`588/588` 图、`150,455` 稀疏点、`1,968,410` 初始化 PLY 顶点、`depth_pixels = 340,305,086`、`normal_pixels = 407,357,793`），尚待下游 `GeosunSplat` 重训目视验收 GEOSUN 走廊分层消除效果。
  2. `厦门室内` 根因已锁定为 `1.las` 前台段相对展厅弯曲 `0.872°`（`125–150 mm`），已在下节落地半空间空间 RBF 非刚性纠偏（`LasDriftWarp`）并导出验证。

---

## 39. 导出阶段轨迹锚定半空间空间 RBF 纠偏（`LasDriftWarp`，`厦门室内` + `展厅` 门控验证，2026-12-21）

- **问题本质与与第 21 节 `LasTimeWarp` 的根本区别**：
  - 手持多房间室内 LiDAR-SLAM 无 RTK 时易产生 `0.5°–1.0°` 低频偏航弯曲（`1.las` 与 `1_pos / CameraPos` 同图共弯），而双鱼眼全景 SfM 跨门洞保持光学刚性无偏；原 `GeosunPre` 导出阶段假定单一全局 7-DoF 刚体变换恒精确，导致弯曲房间深度/法向图与 `points3D.ply` 相对实拍偏移 `~25 px`（直接引发 `GeosunSplat` 前台白柱鼓包）。
  - 第 21 节撤回的 `LasTimeWarp` 按扫描时间戳 `Δ(t)` 形变，因 360° 雷达跨房间扫描同一墙面而将单层锐利墙面撕裂重影（只读复测：`planar valid` 由 `4,562` 跌至 `1,524`，前后重访墙面错位最大恶化至 `158.2 mm`）。
  - 本次改用**半空间空间 RBF（`Δ(p, u_hat)`）**：先对每机架帧 `C_sfm - C_nav` 做 3 s Huber-IRLS 时间平滑并按 `0.75 m` 弧长抽稀锚点；对每个 LAS 点 `p` 用其激光发射位置求室内侧方向 `u_hat = normalize(c_nav(t) - p)`，在**点位 `p` 本身的 3D 空间位置**求高斯 RBF（`σ = 2.0 m`）并以正半空间斜坡 `clip((c_nav_k - p) · u_hat / 0.25, 0, 1)` 隔离 20 cm 隔断墙背面房间。同房间扫到同一墙面的远近射线拿到完全一致位移（**零重影**），空间梯度自动还原房间级偏航旋转（匹配局部 `SE(3)` 至 `< 1 px`）。
- **核心实现与双重安全门控**（[las_warp.h](../src/geometry/las_warp.h)、[las_warp.cpp](../src/geometry/las_warp.cpp)、[supervision.h](../src/geometry/supervision.h)、[supervision.cpp](../src/geometry/supervision.cpp)、[bundle_export.cpp](../src/export/bundle_export.cpp)、[CMakeLists.txt](../CMakeLists.txt)、[unit_tests.cpp](../tests/unit_tests.cpp)、[supervision.md](supervision.md)）：
  1. **Stage 1 零 I/O 触发门控**：仅当 LAS 含 `gps_time` 且平滑轨迹漂移 `P90 >= 35 mm`（或 `max >= 55 mm`，`med <= 2.0 m`）才触发——实测正常场景 `展厅` 平滑漂移仅 `med 14.4 / P90 22.1 / max 30.6 mm`（零 I/O 直通），弯曲场景 `厦门室内` 为 `med 22.4 / P90 139.3 / max 170.1 mm`（>4× 清晰分界）。
  2. **Stage 2 自验证验收门控（仅 `1.13 s`）**：全文件 128 窗跨时序采样（~4M 点）识别时钟模式，并在 4,000 个高置信 SfM 稀疏点（`track >= 4, error < 1.2 px`）上以 3 cm 体素 + 12-NN PCA 验证纠偏前后残差，须同时满足 `p2p P90` 或 `NN P90` 降幅 `>= 12%`、双 P90 均不退化、`p2p` 中位增幅 `<= 3 mm` 及平面有效率保留 `>= 90%`（防撕裂守卫），否则自动回退原始 LAS（保护 POS 异常但 LAS 正常的场景）。
  3. **单遍无缝合流**：在 `LasPointCache` 读取 LAS 流内使用 8 m 预合并 27 邻格 O(1) 查找实时纠偏并量化回 `Vec3i`（不改写 `input/`），`StaticMasks`、`DynamicLasFilter`、`ExportLasPly`（`points3D.ply` + 漫反射重着色）与监督深度/法向图共享同一套光学对齐几何。
- **验证结果（`/W4` 零新增警告，`CTest 2/2 PASS`，新增 `LasDriftWarp_HalfSpaceSeparationAndGates`）**：
  - **只读全区域剖析（`厦门室内` 11M LAS 采样）**：平面有效率 `4,991 -> 4,926 / 8,000`（98.7%，无重影）；LAS 重访墙面一致性 `4.2 / 15.7 / 27.5 -> 4.0 / 13.4 / 17.2 mm`；前台 Reception `p2p P90 / P95` 由 `52.4 / 90.7 mm` 降至 **`19.5 / 27.5 mm` (`-63% / -70%`)**，`NN P90` 由 `82.1 mm` 降至 **`28.6 mm` (`-65%`)**；ORIGIN 墙偏移由 **`-94.8 mm` 降至 `+4.3 mm`**；`00136-L` 跨房间双区与 `00046-R` 白柱/玻璃门框 1:1 叠图均压回 `0–1 px`。
  - **正式导出与回读验收（[output/厦门室内-sfmfix](../output/厦门室内-sfmfix) vs 基线 [output/厦门室内](../output/厦门室内)）**：

| 指标 | 基线 (`output/厦门室内`) | 纠偏后 (`output/厦门室内-sfmfix`) | 变化 |
| --- | :---: | :---: | --- |
| `LasDriftWarp` 门控与耗时 | 未启用 | `active=true` (`week_seconds`, `131` 锚点, **`1.13 s`**) | 零显存增量 |
| 自验 4,000 SfM 点 `planar_valid` | `2,911` | **`2,911` (`100.0%`)** | 零墙面撕裂 |
| 自验全场景 `p2p P90` / `NN P90` | `26.85 mm` / `50.72 mm` | **`20.38 mm (-24.1%)`** / **`40.17 mm (-20.8%)`** | 通过验收 |
| 全量 878 图已验深度像素 / `verified_ratio` 中位 | `567,359,088` / `92.45%` | **`575,365,352 (+8.01M)`** / **`94.31% (+1.86%)`** | 全场一致性提升 |
| 全量 `las_normal_fusion` `p90_angle_before` 中位 | `9.69°` | **`9.32°`** | 与 MoGe 法向更一致 |
| 白柱视角 `00046-R` 已验深度 / 通过率 / 法向 P90 | `634,454` / `87.98%` / `14.08°` | **`659,492 (+25k)`** / **`91.19%`** / **`12.86°`** | 交付深度图白柱/门框 0 px 锁齐 |
| `run.ps1 check` / 导出耗时 / PLY 重着色 | `passed: true` | **`passed: true`** (`4m 46s`, `1,497,488` 点, `78.39%` 重着色) | 全部通过 |

- **未验证项**：[output/厦门室内-sfmfix](../output/厦门室内-sfmfix) 已保留本地，尚待下游 `GeosunSplat` 重训目视验证前台白柱鼓包与 ORIGIN 墙面平整度；另需在下一轮补一次室外大场景的门控回归验证。

---

## 40. 下游 `GeosunSplat` 共性漂浮点/薄雾幕布与薄轴塌缩系统性修复（`古建筑原始数据` 10k 实景验证，2026-12-21）

- **问题现象与跨场景共性根因**（针对 [output/古建筑原始数据/output](../output/古建筑原始数据/output) `470R` 亭廊红框漂浮薄雾，并交叉核验 `小场景`、`厦门室内`、`展厅` 四场景）：
  1. **全链路薄轴塌缩（纸片幕布躲避正交视角）**：原 `log_scale_reg`（`adam_kernels.cuh` / `gut_regularization.cu`）、`mrnf_decay_kernel`（`mrnf_kernels.cu`）、`densification_kernels.cu` 分裂内核与侧视角光度梯度均无面片纵横比下限，导致四场景 `aspect p95 = 50,081 .. 9,422,658`、`s_min_p10` 压至 `1e-12 m`；拱门内 `15–23 cm` 悬浮薄雾幕布将 `s_min` 压到 `~1e-7 m`（`aspect = 14k..5.8M`）以完全逃避侧视走廊相机惩罚。
  2. **可见透明熵正则配置脱节**：`parameters.cpp` 仅启用废弃 FastGS 字段 `vis_opacity_entropy_reg = 0.9`，而 3DGUT 实际读取的 `gut_vis_opacity_entropy_reg` 默认 `0.0`，巨型低不透明雾幕（`op = 0.03..0.15`、`rad = 60..125 px`）长期无惩罚。
  3. **`free_space` 过早关闭 + `behind_surface` 反向抬升前漂浮点/删真墙（Pass 1 10k 实测暴露）**：`free_space` 在 `45%`（`kFsEnd = 0.45`）硬关停、而 MRNF 持续生长至 `80%`、`metric_depth` 在 `70%` 硬归零；同时 `behind_surface`（权重 `0.60`，自 `30%` 持续到 `100%`）既未校验 metric LAS 深度，又在 `fs_lim <= 0`（`45%` 之后）把 `in_front_surface_band` 恒判为真，对远前漂浮点注入负不透明度梯度（主动抬升幕布不透明度！）并在前层假墙形成时反向删除后方真实 LAS 墙（Pass 1 导致 `470R` 远墙 `12.9 m` 真面流失 `76%`、红框 `front >10cm` 恶化至 `38.14%`）。
  4. **过曝白洞与过早解锁 `Spherical Beta`**：室内望室外过曝走廊帧（`RGB ≈ [253,250,243]`）缺饱和降权（`loss_saturation_threshold` 默认 `0.0`），且 `sb_start_iter` 在 1,438 相机大场景下未按相机轮次延后，导致 SB 在 `PPISP/BilateralGrid` 未遍历一遍相机前就吸收了 5.2 EV 曝光跳变。
- **核心修复（全部位于 `GeosunSplat`，24 文件，`/W4` 零新增警告）**：
  1. **四链路 25:1 / 40:1 面片纵横比护栏**：`log_scale_reg`、`mrnf_decay_kernel` 与长轴分裂内核对 `s_min` 设 `25:1`（`0.04`）衰减下限以对齐 `NormalFlatness.cuh`，并在 `MRNF::initialize` 启用 `AdamOptimizer::set_min_scale_axis_log_ratio(log(0.025))`（`40:1` 硬底），彻底杜绝幕布纸片化躲避侧视。
  2. **开启 GUT 可见透明熵正则与纯白过曝降权**：`mrnf_defaults()` 启用 `gut_vis_opacity_entropy_reg = 0.9`（5%–15% 渐入并捕获 `compensations_ptr`）与 `loss_saturation_threshold = 0.98`；`grad_alpha.cu` 新增无 FP32 分配的 `u8` 内核并加亮度护栏（保护彩色灯源），双向过曝置 `0`、单向过曝降权 `0.15×`，且仅作用于光度/梯度/致密化误差图（保持 `normal_pixel_weight` 洁净不削弱 LAS 深度/`free_space`），并在 `mask_preprocess.cu` 保留实体 alpha 空洞完整 `solid_boost`。
  3. **`free_space`、`metric_depth` 与 `behind_surface` 全程安全耦合**：`free_space` 改为 `8%..18%` 爬升至 `0.08`、`18%..80%` 余弦缓降至 `0.03` 并维持至 `100%`；`metric_depth` 在 `70%..100%` 保留 `5%` 轻锚定底；`build_self_sealing_map_kernel` 接入可选已验 metric LAS 深度，在 `d_med_c < d_las - max(0.06 m, 1.5% * d_las)` 时自动放弃自封（禁止删真墙）；三个光栅化反向内核在 `fs_lim <= 0` 时要求 `depth >= 0.75 * |bk_lim|` 才进入 `in_front_surface_band`，禁止对远前漂浮点抬升不透明度。
  4. **`SB` 解锁延后**：`scene_policy.cpp` 在开启曝光校正且未显式覆盖 `sb_start_iter` 时，将 `sb_start_iter` 至少延至 `min(grid_start + 3 * train_images, 30% * target_iters)`（53k 场景 `4,667` 轮、10k 场景 `3,000` 轮）。
- **单测与 `古建筑原始数据` 10,000 轮实景 A/B/C 对照**（`GeosunSplat` `windows-release` CTest **`152/154 PASS`**，新增 5 项单测全过，仅 2 项既有无关 `NvJpegIo` 精度失败；`--iter 10000 --max-cap 7700000 --seed 42`，RTX 5070 Ti）：

| 指标 | 基线 `output/古建筑原始数据/output` (`11.6k/53k` 暂停) | Pass 1 (`work/古建筑原始数据-splatfix-10k`, `10k/10k`) | **Pass 2 (`work/古建筑原始数据-splatfix2-10k`, `10k/10k`)** | Pass 2 相对基线变化 |
| --- | :---: | :---: | :---: | :---: |
| 全场景 off-PLY (`>20 cm`, `op>0.03`) | `26,602` | `11,145` | **`7,197` (`0.09%`)** | **`-72.9%`** |
| 全场景宽体雾状漂浮 (`>20 cm`, `s_max>=8 cm`, `op<0.30`) | `6,416` | `2,930` | **`2,870`** | **`-55.3%`** |
| `aspect` `p50 / p95 / max` | `31.4 / 50,081.5 / >1e6` | `54.5 / 8,992.8 / 5.8M` | **`29.0 / 40.0 / 40.0`** | `p95` 降 **`1,252×`** |
| `SB rgb_max p95` / `PPISP color_rms` | `0.3822` / `0.3833` | `0.4066` / `0.1922` | **`0.3473`** / **`0.1927`** | `-9.1%` / **`-49.7%`** |
| `BilateralGrid ch0 EV` 范围 / `Glare slot0 max` | `[-3.551, +3.329]` / `0.0749` | `[-1.421, +1.399]` / `0.0074` | **`[-1.424, +1.395]`** / **`0.0062`** | 跨度缩 `2.4×` / **`-91.7%`** |
| 训练相机 EMA loss (`p50 / p95`) | `0.2797 / 0.3847` | `0.2681 / 0.3825` | **`0.2672 / 0.3793`** | 全分位改善 |
| `470R` 红框深度 `front >50 cm` / `>30 cm` | `4.95%` / `7.53%` | `11.48%` / `15.63%` | **`2.92%`** / **`6.61%`** | **`-41.0%`** / `-12.2%` |
| `470R` 红框深度 `MAE` / `p95 \|err\|` | `0.2149 m` / `1.1789 m` | `0.2921 m` / `1.4325 m` | **`0.1875 m`** / **`0.8220 m`** | **`-12.8%`** / **`-30.3%`** |
| `470R` 拱门中心 `(520,200)` 深度（GT `9.920 m`） | `8.716 m`（`-1.204 m`） | `8.734 m`（`-1.186 m`） | **`9.739 m`（`-0.181 m`）** | 误差缩 **`-85.0%`** |
| `470R` 拱门射线 `w(d_ply > 16 cm)`（主拱/远墙画/檐角） | `0.130 / 0.000 / 0.000` | `0.137 / 0.118 / 0.000`（远墙中 `0.765`） | **`0.000 / 0.000 / 0.000`**（远墙中 `0.023`） | 拱门悬浮雾幕清零 |

- **目视与未验证项**：
  - `470R` 红框渲染与深度误差图确认：Pass 2 彻底清除了基线中的红柱旁/拱门悬浮雾幕、木格栅灰翳以及 Pass 1 暴露的远墙双层/蓝灰檐团；红框内剩余极少量深色误差集中在游廊地面原 LAS 脚下盲区与远端人群/人物衣袖掩膜漏检等**上游 `GeosunPre` 问题**（本轮未改 `GeosunPre` 代码）。
  - 终版 10k 成果保留于 [work/古建筑原始数据-splatfix2-10k](../work/古建筑原始数据-splatfix2-10k)（含 `.ply`/`.sog`）；**未验证项**：53k 全周期完整训练、`展厅`/`厦门室内`/`小场景` 多场景回归，以及 `windows-delivery`（`gs_train.exe`）打包构建。

---

## 41. 上游 `ExportLasPly` 覆盖优先多分辨率采样与去 Z 轴水平面偏置修复（2026-12-21）

- **问题根因与排查取舍**（围绕 `古建筑原始数据` `470R` 排查上游隐患）：
  1. **明确排除两项非根因改动**：① `residual_ev`（`[-0.88, +5.17 EV]`，`5.22 EV = 37.3×` 线性照度差）绝不可直接注入下游 `PPISP` 全局曝光——导出 `.ply`/`.sog` 为 LDR `[0, 1]` 且剥离外观模型，`PPISP` 零均值归一化后强吃 5.2 EV 会将室内墙面压黑至 `~0.16` 并将室外日光面裁白至 `1.0`；现有“源头 `safe_bounded` 有界匀光 + 窄 `PPISP` + 局部 `BilateralGrid`”天然提供稳定局域色调映射。② 地平线以上梁柱/屋檐边 `192 (Transition Keep)` 仅占 `470R` 远离天空像素的 `2.23%`，保留完整 100% 光度权重，其 `5×5`/`3×3` 腐蚀与四象限包围是保护玻璃/树叶/细线不被封死的有意安全权衡，不放宽。
  2. **确认两处叠加的 `ExportLasPly` 算法缺陷**（[src/io/las.cpp](../src/io/las.cpp)）：
     - **细化破坏粗覆盖不变式**：原 `corridor_near_fine_importance` 在 `ref_voxel_vertices >= las_cap` 时仍将 `≤5 m` 走廊拆为 `2.5 cm` 子体素（`古建筑原始数据` 从 `2.57M` 膨胀至 `8.16M` 再抽稀到 `2.50M`），`adaptive_near_fine_importance` 在 `ref < las_cap < fine` 时也将全部 `2.5 cm` 子体素混抽，不保证每个 `5 cm` 父体素留点；导致 `古建筑原始数据` 全场 `5 cm` 覆盖率跌至 `60.3%`（`470R` 走廊地面 `36.3%`、下墙 `40.7%` 出现空洞），`展厅` `5 cm` 覆盖率仅 `87.44%`。
     - **`ComputeImportanceScoreQ` Z 轴朝向偏置**：原 `geom_boost` 仅用体素内世界 Z 跨度 `dz_world`，令水平地面/天花板天然得 `0`、竖直立柱/白墙得 `1.0`（`470R` 上墙/立柱 `2.5 cm` 存活率 `33.6%` vs 地面 `23.0%`，高出 `1.46×`），且单点稀疏体素恒拿最低分。
- **核心修复（[src/io/las.cpp](../src/io/las.cpp)、[src/export/bundle_export.cpp](../src/export/bundle_export.cpp)、[tests/unit_tests.cpp](../tests/unit_tests.cpp)、[docs/output.md](output.md)）**：
  1. **覆盖优先两层流（`CoarseL0 / CoarseRest / FinePrimary / FineExtra`）**：`ref_voxel_vertices < las_cap` 时，10 m 内每个 `5 cm` 父体素固定保底输出 1 个最高原始点数（同票取最小 sub）的 `2.5 cm` 主代表点（`FinePrimary`）并 100% 保留 `CoarseRest`，仅对剩余 `k - 1` 个细化子体素（`FineExtra`）按富余预算 `las_cap - ref_voxel_vertices` 执行确定性分层抽稀（`adaptive_near_fine_coverage`）；`ref_voxel_vertices >= las_cap` 时保持 `5 cm` 基准体素直接抽稀（`importance_tiered`），不再拆细打洞。
  2. **去 Z 轴偏置与 `Aggregate` 瘦身**：移除 `dz_world` 与 `min_raw/max_raw`/`z_scale`（`sizeof(Aggregate)` `96 B → 72 B`，`-25%` 扫描/桶归并内存与磁盘吞吐），保留 5 档距相机权重 `[1.10, 1.00, 0.80, 0.55, 0.30]` 与朝向无关的轻度亮度极差增益 `1 + 0.35 * color_boost`；`request["ply_filter"]` 新增 `"coverage_first": true`。
  3. **编译与单测**：`tools/windows/build.ps1 -Tests` 与 `tools/windows/build.ps1 -Delivery` 均零新增 `/W4` 警告通过，`CTest` **`2/2`（100%）**，新增 `LasPly_CoverageFirstAndOrientationInvariance` 覆盖三种预算档位、100% 父体素保底、水平/竖直等权存活与单/多线程逐比特一致。
- **双实景对比验证（均通过 `CheckBundle` `passed: true`，产物保留本地）**：

| 场景与对比目录 | 模式 / `near_voxel` | 导出点数 / 基准 `5 cm` 总数 | 全场唯一 `5 cm` 体素覆盖 | 分区 `5 cm` 覆盖率（旧 → 新） | `stray_culled` | `ExportLasPly` 耗时 |
| --- | :---: | :---: | :---: | --- | :---: | :---: |
| **`古建筑原始数据`** 基线 ([output/古建筑原始数据](../output/古建筑原始数据)) | `corridor_near_fine_importance` / `2.5 cm` | `2,498,572` / `2,571,971` | `1,552,110` (`60.3%`) | `470R` 地面 `63.7%` · 下墙 `59.3%` · 上墙 `68.0%` · 檐顶 `66.6%` | `1,428` | — |
| **`古建筑原始数据` 修复** ([work/古建筑原始数据-plycov](../work/古建筑原始数据-plycov)，完整含监督) | `importance_tiered` / `5.0 cm` | `2,499,223` / `2,571,971` | **`2,498,089` (`97.1%`, `+60.9%`)** | `470R` 地面 **`97.0%`** · 下墙 **`89.5%`** · 上墙 **`96.6%`** · 檐顶 **`97.6%`** | **`777`** | `3.82 s` (`50M` 点) |
| **`展厅`** 基线 ([output/展厅](../output/展厅)) | `adaptive_near_fine_importance` / `2.5 cm` | `1,970,592` / `875,868` | `765,830` (`87.44%`) | 地面 `121,709` · 墙 `494,299` · 顶 `120,343` | `111` | — |
| **`展厅` 修复** ([work/展厅-plycov](../work/展厅-plycov)，`--no-las-supervision`) | `adaptive_near_fine_coverage` / `2.5 cm` | `1,983,379` / `881,509` | **`881,103` (`99.95%`)** | 地面 **`137,295 (+12.8%)`** · 墙 **`570,453 (+15.4%)`** · 顶 **`136,904 (+13.8%)`** | **`16`** | `5.51 s` (`31.6M` 点) |

- **联合 10k 实景复核与 `GeosunSplat` `loss_saturation_threshold` 回撤修正（2026-12-22）**：
  1. **白墙/灯具副作用审计与回撤**：四场景前景 `keep` 像素实测显示，§40 开启的 `loss_saturation_threshold = 0.98`（`max >= 0.98 && luma >= 0.92` + 单侧 `0.15×`）会误命中大量非裁顶受光白墙与灯具（`展厅` 均值 `4.05%` / 峰值 `10.12%`、`厦门室内` `4.12%` / `12.18%`、`古建筑 00376-L` `16.67%` 而三通道 `>=0.98` 为 `0.00%`），且 `pred_max`/`pred_luma` 判定会导致偏黄渲染 `(1.00, 0.98, 0.45)` 权重归零卡死。已在 `GeosunSplat` 将 `mrnf_defaults().loss_saturation_threshold` 撤回默认 **`0.0f`**，并把 `apply_saturation_mask_kernel` 修正为仅在**双边全三通道 `min(r,g,b) >= threshold`** 时置 `0`（单侧保持 `1.0×` 满权重），`windows-release` 零警告、CTest `152/154 PASS`（17/17 核心单测全过）。
  2. **双仓联合 10,000 轮实景验证**（输入 [work/古建筑原始数据-plycov](../work/古建筑原始数据-plycov)，输出留存于 [work/古建筑原始数据-plycov-10k](../work/古建筑原始数据-plycov-10k)，`--iter 10000 --max-cap 7700000 --seed 42`，RTX 5070 Ti）：
     - 耗时 **`276.1 s`（`36.2 it/s`）**，训练相机 EMA loss `p50 / p95` 由 Pass 2 `0.2672 / 0.3793` 进一步改善至 **`0.2669 / 0.3785`**；
     - 统一以 `97.1%` 覆盖的新 LAS PLY 为真值基准：同旧裁剪盒内全场景 off-LAS（`>20 cm, op>0.03`）为 `4,392`（`0.058%`，与 Pass 2 `4,157 / 0.055%` 持平，证实关闭 `loss_saturation_threshold` 无漂浮回退），而 **`470-R` 相机 `10 m` 内亭廊 off-LAS 漂浮点由 Pass 2 的 `50` 进一步锐降至 `13`（`-74.0%`）**，`aspect p50 / p95 / max = 29.3 / 40.0 / 40.0`。
- **未验证项**：尚未跑 53k 完整周期、`展厅`/`厦门室内`/`小场景` 多场景回归，以及 `GeosunSplat` `windows-delivery`（`gs_train.exe`）打包构建。

---

## 42. 下游 `GeosunSplat` 门框粘连脏点与稀疏 LAS/稠密法向解耦共性缺陷系统修复（2026-12-22）

- **问题现象与共性根因定位**（针对 [output/展厅/output/run_20261222_005420](../output/展厅/output/run_20261222_005420) 相机 `552/588` `2436-214238-275_00296-R.JPG` 门框粘连脏点，并核查上游 `GeosunPre`）：
  - **排除上游数据缺陷**：核验 `GeosunPre` `EncodeMogeSsiMaps` / `CleanLasDepth` 与 `output/展厅` 实测数据确认，`depths/` 按设计为已验稀疏 LAS（非零像素均通过 MoGe 深度与法向一致性复核，暗房/门缘 `0` 洞源于稀疏 LAS 本身），而 `normals/` 稠密率达 `~99.9%` 且门框边界锐利。
  - **锁定下游 `GeosunSplat` 四处共性架构缺陷**（自指正则盲信自渲染 `median_depth` + 法向损失被剥夺可见度权限，构成暗区/弱对比边缘上的正反馈粘连闭环）：
    1. **`free_space` 自我哑火与 3×3 全满吞边**（[depth_loss.cu](../../GeosunSplat/src/training/kernels/depth_loss.cu)）：原 `build_free_space_map_kernel` 使用 `d_ref = fminf(d_min_nbr, dm)`，一旦悬出脏点不透明度 `>= 0.5` 将自身中位深度拉前，`free_space` 立即停止惩罚；同时 `3×3` 严苛全非零过滤在稀疏 LAS 门洞边缘丢弃 `40%–65%` 有效像素。
    2. **`behind_surface` 无稠密法向门控且仅查中心像素 LAS**（[depth_loss.cu](../../GeosunSplat/src/training/kernels/depth_loss.cu)）：`w = 0.60`（`30%→100%`）在 `GT_depth == 0` 像素或 3×3 边缘像素上未校验渲染法向与稠密 `GT Normal` 一致性及 `GT Normal` 折痕边，反而通过 `-s_behind_buf * ra` 主动把错法向粘连脏点推至 `op ≈ 0.996` 并抹掉后方暗房真墙。
    3. **`depth_distortion` 缺少已验 LAS 前向违例与法向折痕门控**（[depth_distortion_loss.cu](../../GeosunSplat/src/training/kernels/depth_distortion_loss.cu)）：在门框悬出边（`2.26 m` 压在 `5.0 m` 暗房上）缺乏法向一致与 LAS 前向阻断，为压扁深度方差而主动把边缘面片拖向后方悬空并抬升其不透明度。
    4. **`normal_loss` 全局 `value_only_normal_grad = true` 剥夺可见度梯度**（[normal_loss.cu](../../GeosunSplat/src/training/kernels/normal_loss.cu)、[RasterizeToPixelsFromWorld3DGSBwdImpl.cuh](../../GeosunSplat/src/training/rasterization/gsplat/RasterizeToPixelsFromWorld3DGSBwdImpl.cuh)、[RasterizeToPixelsFromWorld3DGSBwdMicro.cuh](../../GeosunSplat/src/training/rasterization/gsplat/RasterizeToPixelsFromWorld3DGSBwdMicro.cuh)）：法向损失只能原地扭转脏点朝向（令其悬在空中伪装成后墙法向），无法剥离遮挡正确背景的错法向悬出面片；而若朴素开启 `v_alpha` 则会因法向噪声在单层表面挖出 Alpha 空洞。

- **无补丁架构根治改动**（全部位于 `GeosunSplat`，17 文件，零新增 CLI 开关与历史兼容包袱）：
  1. **精确商法则法向-不透明度耦合梯度**：[normal_loss.{hpp,cu}](../../GeosunSplat/src/training/kernels/normal_loss.cu) 对归一化渲染法向 $\bar{n} = N_{\text{sum}} / \alpha$ 发射精确商法则抵消项 `grad_alpha = -(g_n · render_bar)`，并在 [trainer_step_loss.cpp](../../GeosunSplat/src/training/trainer_step_loss.cpp) 汇入 `tile_grad_alpha`、向 [gsplat_rasterizer.{hpp,cpp}](../../GeosunSplat/src/training/rasterization/gsplat_rasterizer.cpp) 传 `couple_normal_alpha = true`。数学上严格保证单层或同法向表面 `v_alpha_i ≡ 0`（零空洞偏置），而在错法向悬出面片遮挡正确法向背景时直接产生精确分层剥离与轮廓修剪梯度；三个反向核（`bwd_kernel`、`bwd_splat_kernel`、`bwd_micro_kernel`）通过短生命周期 `__ldg` 解锁运行时 `value_only_normal_grad`，同步放开 [Rasterization.cpp](../../GeosunSplat/src/training/rasterization/gsplat/Rasterization.cpp#L726) 的 `bwd_splat_eligible` 门控（仅以 `!extra_depth.value_only_median_alpha` 门控），完整保留 `kRegColors = 3u`、`bwd_micro_kernel` 快路径、`CompactVjp` AoS 与融合 MRNF 后处理（SM 120 SASS 核验：`bwd_splat_kernel` 全局快门变体全量 `STACK:0, LOCAL:0`，`bwd_micro_kernel` 全局快门变体全量 `REG:80, STACK:0, LOCAL:0`、卷帘+`kCachedRays=1` 变体 `REG:80, STACK:40..56, LOCAL:0`）。
  2. **有界负号 `free_space` + 稠密平滑法向稀疏边界恢复**：[Ops.h](../../GeosunSplat/src/training/rasterization/gsplat/Ops.h)、三反向核与 [depth_loss.cu](../../GeosunSplat/src/training/kernels/depth_loss.cu) 支持带符号 `fs_lim`——当渲染 `dm < d_free_las`（不透明前层违背已验 LAS `> max(20 cm, 10%)`）时不再静默自闭，改发射负号 `-d_free_las` 触发**有界 `1×` 基础权重**（关闭 `10×` 宽空气放大，保护真实前景细线/树叶不被误削同时经 Adam 持续汽化零对比悬空脏点）；同时对 `>= 5/9` 平滑有效邻域且 `3×3` 稠密 `GT Normal` 平滑（`cos >= 0.80`）的稀疏 LAS 边界恢复 `free_space` 覆盖。
  3. **`behind_surface` 与 `depth_distortion` 统一接入 `3×3` 已验 LAS 前向违例、法向一致（`>= 0.75`）与 4 邻域法向折痕（`>= 0.75`）门控**：[depth_loss.{hpp,cu}](../../GeosunSplat/src/training/kernels/depth_loss.cu)、[depth_distortion_loss.{hpp,cu}](../../GeosunSplat/src/training/kernels/depth_distortion_loss.cu) 与 [trainer_step_loss.cpp](../../GeosunSplat/src/training/trainer_step_loss.cpp) 共享缓存的 `adapted_target_normal`（含完整形状一致性校验与 `load_rendered_edge_depth` 兜底），彻底阻断在 `GT_depth == 0` 门框边或错法向悬出层上执行自封抬权或深度方差向后拖拽。

- **构建、SASS、独立 Code Review 收口与单元测试验证**：
  - **独立 Code Review 关键发现与修复**：审查捕获 [Rasterization.cpp:726-727](../../GeosunSplat/src/training/rasterization/gsplat/Rasterization.cpp#L726) 遗漏镜像放开 `value_only_normal_grad` 导致初轮训练在 `couple_normal_alpha = true` 下静默回退非 AoS `bwd_splat_kernel`（引发 `古建筑原始数据-10k` `+22.1%` 耗时回退：`276.1 s → 337.1 s`），同时补齐 `depth_distortion_loss.cu` `3×3` LAS 邻域门控、`HasRayGrid = true`（`prior_is_ray_distance = true/false`）单测与 `mrnf_fused_applied == true` 断言。
  - `windows-release`（`GeosunSplat.exe`）与多 SM `windows-delivery`（`gs_train.exe`）均在改动文件上 **0 新增 `/W4` / `nvcc` 警告**，`gs_train.exe --version` 输出正常。
  - `geosunsplat_tests` **`155/157 PASS`**（较 §40 `152/154` 新增 3 项核心单测全通过：`SelfSealingAndDistortionGuardedByNormalAndNeighborhoodLas`、`QuotientRuleNormalAlphaZeroSingleLayerBiasAndMultiLayerParity`、`BoundedNegativeFreeSpaceParityAcrossThreeBackwardKernels`，严格断言 `bwd_micro_kernel` AoS 真实执行、`Opacity / Means / Rotation / Scaling` 全四梯度 `pix == splat == micro` 一致、单层零偏、`3×3` LAS 邻域与 `HasRayGrid = true` 全部门控；仅余 2 项既有无关 `NvJpegIo` 失败）。

- **三场景端到端实景回归对照（RTX 5070 Ti，全部产物保留本地 `work/`）**：
  1. **主目标 `展厅` 31,000 步全量训练**（输入 [output/展厅](../output/展厅) → [work/展厅-doorfix](../work/展厅-doorfix)，`--full-budget-schedule --seed 42 --eval --test-every 8 --eval-steps 7000,22000,31000 --eval-flip --eval-photo-align --export ply,sog`；注：该次运行位于审查解锁 `Rasterization.cpp:726` 之前，实测已与三核数值等价）：

| 对比维度 | 旧 31k (`splat_31000.sog`) | `run22` 基线 (`22.0k`) | **修复后 `work/展厅-doorfix` (`31.0k`)** | 变化（vs `run22` / vs 旧 31k） |
| --- | :---: | :---: | :---: | :---: |
| 门洞开孔 off-LAS `>5 / >10 / >15 / >20 cm` | `540 / 396 / 324 / 255` | `541 / 272 / 106 / 19` | **`233 / 98 / 37 / 12`** | `>10cm` **`-64.0% / -75.3%`**；`>15cm` **`-65.1% / -88.6%`** |
| 门洞 `>10 cm` 高不透明 (`op > 0.5`) 与分区 (`top / right / left`) | `209` (`100 / 129 / 55`) | `226` (`192 / 54 / 26`) | **`67` (`53 / 45* / 0`)** | 高不透明 **`-70.4%`**；左框 **`-100%`**；顶框 **`-72.4%`**（`*`注：`right=45` 为 `GT_d==0` 且与 `GT Normal` 贴合 `20.5°` 的真实门框内壁延伸） |
| 全场 off-LAS `>15 cm` (`op > 0.05` / `op > 0.5`) | `93,190` / `47,734` | `94,497` / `56,142` | **`70,504` (`2.72%`) / `40,970`** | **`-25.4%` / `-27.0%`** |
| `296-R` 门洞精准光追粘连像素（总数 / `GT_d>3.5` / `GT_d==0`） | — | `2,059` (`1,051 / 1,008`) | **`1,083` (`397 / 686`)** | 总数 **`-47.4%`**，`GT_d>3.5` **`-62.2%`**；暗房远墙保留 `171` 点（旧 31k 仅余 `6` 点） |
| 耗时与均速（含 3 次全量 Eval + 存图） | — | `§36 Wave 2`: `665.2 s` (`46.6 it/s`) | `631.5 s` (`49.1 it/s`, 审查前非 AoS 路径) | 审查修复 AoS 后大场景提速 `-21.5%`（见下第 3 项同口径实测） |
| 74 留出视角 31k `Raw / Aligned / PA` PSNR (dB) | — | `§36 Wave 2`: `22.954 / 23.281 / 24.469` | **`22.946 / 23.293 / 24.589`** | Aligned `+0.012`，**PA-PSNR `+0.120 dB`** |
| 74 留出视角 31k `Raw / Aligned` SSIM & `NormalDeg` / `DepthAbsRel(med)` | — | `0.8393 / 0.8494` · `16.167°` · `0.0049` | **`0.8431 / 0.8535` · `8.371°` (`flip 0.034%`) · `0.0048`** | **SSIM `+0.0038 / +0.0041`**；**`NormalDeg` 锐降 `-7.80°`**；`solid255_alpha<0.5` 仅 `0.0157%` |

  2. **室外跨场景回归 `小场景` 10k**（输入 [output/小场景](../output/小场景) → [work/小场景-doorfix-10k](../work/小场景-doorfix-10k)，开放天空盒 + 遮阳伞细骨 + 树冠枝叶 + 玻璃门，`242.0 s` / `41.3 it/s`，`giant > 1m = 0`、`nan = 0`）：37 留出视角 `Raw / Aligned / PA PSNR = 19.673 / 20.011 / 21.619 dB`、`SSIM = 0.7583 / 0.7666`、`FLIP = 0.2897`、`NormalDeg = 7.727°`（翻转仅 `0.12%`）、`DepthAbsRel = 0.0097`、`solid255_alpha<0.5 = 0.083%`；留出视角 `00039-L` / `00059-R` 目检确认细线/伞骨/桌椅腿/树叶/玻璃与天空边界完整锐利、无误削与空洞。
  3. **大场景同口径回归 `古建筑原始数据-plycov` 10k**（输入 [work/古建筑原始数据-plycov](../work/古建筑原始数据-plycov)，`7.7M` 点、`1,438` 相机，`--iter 10000 --max-cap 7700000 --seed 42`，统一对标 §41 `work/古建筑原始数据-plycov-10k`）：
     - 审查前非 AoS 路径（[work/古建筑原始数据-doorfix-10k](../work/古建筑原始数据-doorfix-10k)）：`337.1 s`（`29.7 it/s`，较 §41 `276.1 s` 慢 `+22.1%`），EMA loss `0.2665 / 0.3766`，off-LAS `>20 cm` `14,312`（`op>0.5`: `2,202`，`470-R 10 m`: `457`）；
     - **审查收口 `bwd_micro_kernel` AoS 恢复版（[work/古建筑原始数据-doorfix-micro-10k](../work/古建筑原始数据-doorfix-micro-10k)）**：耗时骤降至 **`264.7 s`（`37.8 it/s`，较审查前 `-21.5%` / `-72.3 s`，较 §41 基线 `276.1 s` 再快 `-4.1%`）**；训练相机 EMA loss `p50 / p95` 进一步降至 **`0.2663 / 0.3762`**（§41 基线 `0.2669 / 0.3785`）；同口径全场 off-LAS `>20 cm`（`op > 0.03`）由 §41 的 `17,319` 降至 **`14,269`（`-17.6%`）**，高不透明（`op > 0.5`）由 `3,041` 降至 **`2,108`（`-30.7%`）**，`470-R` 10 m 走廊区由 `576` 降至 **`503`（`-12.7%`）**。
- **未验证项**：`厦门室内` 全周期重训、`古建筑原始数据` 53k 完整周期，以及桌面 GUI 3D 视口人工漫游目检（已保留全部 `work/*-doorfix*` `.ply`/`.sog` 供直接在 GUI 打开核验）。

---

## 43. `GeosunPre` 重建鲁棒性 P0 缺陷清零与导航/LAS 信任链重构（升级 1，2026-12-22）

> **后续演进注**：本节中属于旧增量 SfM 路径的 `jump_bridges` / `DiagnoseStallNavigationGate` 已在 **§49**（Global SfM 重构）中彻底删除；全局导航先验 `NavigationGlobalSigma / Gate` 随后于 **§47** 由 `10 / 15 cm` 回调至 `4 / 12 cm`；其余 P0 修复、相对导航先验、薄双面墙与漂移感知清理均延续至现役主线。

- **背景与架构问题**：全仓审阅 `GeosunPre` 重建链路确认 9 项确定性 P0 缺陷，以及一处核心架构矛盾：`sfm`（原 `NavigationSigma = 2 cm` Huber `12.5` + 绝对 `NavigationGate = 0.25 m`）、`align`、`shutter` 与 `cleanup` 将原始导航/LAS 当作全局刚性真值，而 `export` 的 `LasDriftWarp` 却反过来以 `SfM - Nav` 纠偏弯曲 LAS——结果在局部弯曲 SLAM 区域先被导航拉弯视觉、又在 `cleanup` 阶段误删弯曲墙面上光学一致的三维点。
- **第一阶段：9 项确定性 P0 修复与回归单测**（涉及 [guided.cpp](../src/sfm/guided.cpp)、[verification.cpp](../src/sfm/verification.cpp)、[sfm_internal.h](../src/sfm/sfm_internal.h)、[solvers.cpp](../src/geometry/solvers.cpp)、[camera.cpp](../src/geometry/camera.cpp)、[optimization.cpp](../src/sfm/optimization.cpp)、[scene.cpp](../src/io/scene.cpp)、[model.h](../src/geometry/model.h)、[shutter.cpp](../src/sfm/shutter.cpp)、[shutter_internal.h](../src/sfm/shutter_internal.h)、[rig_rescue.cpp](../src/sfm/rig_rescue.cpp)、[alignment.cpp](../src/alignment/alignment.cpp)、[las.h](../src/io/las.h)、[las.cpp](../src/io/las.cpp)、[supervision.cpp](../src/geometry/supervision.cpp)、[photometric_solver.cpp](../src/geometry/photometric_solver.cpp)）：
  1. `GuidedRegisterStalled` 修复 `AddPoint` 扩容后 `pid_seen` 越界、`centers[id]` 未更新及深度阈 `v.z() > 1e-4`。
  2. `VerifyKnownRotation` 取消 `best_loose < 24` 对 `free_pose` 的提前截断，并为 `free_pose` 独立构造内点集。
  3. `SolveQuadricPair` 补全 `|A| ≈ 0` 射影根 `(1, 0)`、改用 Citardauq 无抵消求根并归一 `a12/a13/a23`、修正 `ref` 二次型选择与单调 3 步 GN 精调；`RobustSimilarity` 补目标共线检测、RANSAC 内 `try/catch` 及 3 遍精调 `>= 3` 保护。
  4. `Optimize` 为全部 `use_cuda_dense`（含 FP64）保存 `BaSnapshot`，确保回退 `ITERATIVE_SCHUR` 时状态洁净。
  5. `EstimateImuTimeOffset` 移除 `dt = 0` 处的先验自否决死锁，全区间扫完后再判有效。
  6. `ShutterRotationBound` 提至 `0.25 rad`、`MotionStats` 允许 `max(1, N/100)`（`N >= 20`）触边、`RigRescue` 补逐帧 `rot_bounded` 检查；`BuildRigFrames` 改用 `ExposureTime` + IQR（`p75 - p25 <= 5 ms`）毛刺过滤与先过滤后 `>= 80%` 同步判定。
  7. `FilterSparseStructure` 将后置 `sigma`/LAS 剪枝并入覆盖率不动点循环；`LasReachData` 记录 `LasDriftWarp` 后真实包围盒供 `ExportLasPly` 并集防裁剪；`SmoothWbChannel` 以精确 $O(k)$ 对称三对角 Thomas 求解替换 20× $O(k^3)$ 稠密 `ldlt()`。
- **第二阶段（升级 1）：导航与 LAS 信任链 4 模块重构**（涉及 [optimization.h](../src/sfm/optimization.h)、[optimization.cpp](../src/sfm/optimization.cpp)、[sfm_internal.h](../src/sfm/sfm_internal.h)、[reconstruction.cpp](../src/sfm/reconstruction.cpp)、[guided.cpp](../src/sfm/guided.cpp)、[shutter.cpp](../src/sfm/shutter.cpp)、[rig_rescue.cpp](../src/sfm/rig_rescue.cpp)、[alignment.cpp](../src/alignment/alignment.cpp)、[input.md](input.md)、[reconstruction.md](reconstruction.md)）：
  1. **BA 导航先验拆分**：拆为同镜头连续帧短窗相对位移 `RelativePositionCost`（`dt <= 5 s, ||Δ|| <= 8 m`, `σ = 2 cm`, `8 cm` Cauchy 红降）+ 全局绝对锚定 `Position`（`σ = 10 cm`, `15 cm` Cauchy 红降，尾部力比 `5 cm` 降为 1/4、比旧 `2 cm` Huber 弱 `33×–89×`），并在全部 SfM/Align/Shutter/RigRescue BA 中接入。
  2. **局部漂移自适应门限与停滞跳变桥接**：新增 `LocalNavigationTarget`（共视已注册邻域 `pose.Center() - nav` 中位偏移，不足 2 帧回退 `12 m / 12 s` 时空近邻，封顶 `5 m`），贯通 SfM 增量注册、`GuidedRegisterStalled`（`C_screen`）、`ReanchorRigOutliers` 与 `RigRescue`；首次停滞且 `guided_rescue` 耗尽后新增高置信视觉+IMU 跳变桥接（`>= 64` 对应、无导航位姿 `inliers >= 64`、`cells >= 12`、中位 `<= 2.0 px`、IMU `<= 3.0°`、局部跳变 `(0.25, 5.0] m` 及固定地图单帧自洽复核，记入 `navigation_frame.jump_bridges` 并关闭后续全局重对齐）。
  3. **`Align` 稳健加固**：`RefineSimilarity` 瓦片权底 `max(count, 10)`、平面缺秩（`< 7`）时弱 Cauchy 导航正则兜底、`any_full_rank` 跟踪与 `±5% / 5°` 尺度转角护栏；薄双面墙恢复扩展至粗体素 `<= 0.22 m` 并收紧三维杂波拒止；`LasPlaneConstraints` 改用自适应细体素 `clamp(AdaptiveLasFineVoxel, 0.025, 0.10)`；`CheckLasSurfaceHitRate` 补相机局部漂移补偿（`0.15..2.0 m`）、`5.0 m` 全量复核上限、邻域覆盖率级联与规范参考图重选。
  4. **漂移感知 `FilterSparseStructure`（`LasSupportDistances`）**：对观测相机呈相干漂移（`>= 2` 观测、中位偏移 `3.5 cm..2.0 m`、离散度 `<= 15 cm`）的轨迹在抽样与全量 LAS 复核中同步评估 `p.xyz - d_med`，避免在 `LasDriftWarp` 运行前误删局部弯曲墙面上的光学一致点。
- **构建与单测**：
  - `.\tools\windows\build.ps1 -Tests`（Dev Release，`/W4` **0 新增警告**）：CTest **2/2 `[PASS]`**（`3.94 s`），`geosunpre_tests.exe` **73/73 `[PASS]`**（新增 7 项 P0 回归单测 + 3 项升级 1 单测：`Optimization_RelativeNavAndCauchyGlobalAnchor`、`Sfm_LocalNavigationTargetTracksSmoothDrift`、`Alignment_ThinWallCoarseVoxelAndDriftAwareCleanup`）。
  - `.\tools\windows\build.ps1 -Delivery -Tests`（Delivery Release，`/W4` **0 新增警告**）：CTest **2/2 `[PASS]`**（`3.51 s`）。
- **实景对比验证**（所有新产物保留在独立 `work/*-navtrust` 目录，均通过 `geosunpre check` `passed: true`）：

| 场景与对比目录（严格同输入核验） | 注册率 | `sfm+align+shutter+cleanup` 耗时 | `align` `planar_sup` / `p2p (med/p90)` | `shutter` 留出验证 (`before → after`) / `polish` 平面数 | `cleanup` 点数变化 / `removed_las` / `drift_hits` | 最终重投影 (`med/p90`) / 关键特征 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| **`厦门室内` 基线**（[work/厦门室内](../work/厦门室内) / [output/厦门室内](../output/厦门室内)，今日同 `6fe2e76` 同 `1.pro`） | `867 → 878/878` | `1,098.0 s` (`sfm 238.4 / sh 760.1`) | `80.92%` / `7.6 / 46.9 mm` | `1.433 → 1.248 px` / `74,540` (`plane_after 9.73/79.63 mm`) | `265,765 → 166,816` / `32,879` / `—` | `1.005 / 2.212 px`；`00046-R 0.99/2.16 (1058)`、`00430-R (513)`；Warp `p2p P90 25.6 → 19.6 mm` |
| **`厦门室内` 升级 1**（[work/厦门室内-navtrust](../work/厦门室内-navtrust)） | **`867 → 878/878`** | **`832.0 s` (`-24.2%`, `sfm 159.5 / sh 553.0`)** | **`82.31%` (`+1.39 pp`)** / `7.6 / 48.1 mm` | **`1.428 → 1.240 px`** / **`75,677` (`plane_after 9.44/75.37 mm`)** | **`265,725 → 171,788` (`+4,972`)** / **`27,807` (`-5,072`)** / **`6,973`** | **`1.000 / 2.205 px`**；`00046-R 0.96/2.06 (1087)`、`00430-R (579, +12.9%)`；Warp `p2p P90 46.1 → 20.6 mm (-55.3%)`、`NN P90 69.2 → 39.0 mm (-43.6%)` |
| **`小场景` 历史基线**（`GeosunEval/pre_cache/a4e343b/小场景`，同 `1120.pro` 但早于 §38） | `296/296` | `95.6 s` | `—` / `6.3 / 22.3 mm` (`las_sup 98.33%`) | `1.112 → 0.871 px` / `—` | `162,547 → 120,502` | `0.682 / 1.726 px`；`surface_check min_hit 0.891` |
| **`小场景` 升级 1**（[work/小场景-navtrust](../work/小场景-navtrust)） | **`296/296`** | `151.6 s` | `89.86%` / **`4.2 / 17.9 mm`** (`las_sup 98.55%`) | **`1.126 → 0.865 px`** | `158,219 → 117,096` / `drift_hits 864` | `0.703 / 1.760 px`；`surface_check min_hit 0.904 (0 dropped)`；Warp 自验 `p2p 2.4 / 8.7 mm`（未误触发） |

- **关于 `涵洞` 的实证排除说明**：同期另在 `D:\Data\涵洞` 跑通了 [work/涵洞-navtrust](../work/涵洞-navtrust)（`832/832` 全注册、`p2p 6.1/20.0 mm`、`check passed: true`），但核对 `manifest.json` / `sampling` 确认当前 `D:\Data\涵洞` 已更换为新版无漂移输入 `1221.pro`（`22,027,097` 点），与旧 `eval_cache` 的有漂移输入 `涵洞.pro`（`21,260,629` 点）**非同一输入**，故严格排除出 A/B 对比表，仅作新版输入健康回归记录。
- **未验证项**：
  1. 真实含 `> 0.5 m` SLAM 跳变的实景数据上的端到端跳变桥接（`jump_bridges`）尚未实景压测（仅在单元测试覆盖了 `LocalNavigationTarget` 边界与 `RelativePositionCost` 跨跳变红降）。
  2. 尚未以 [work/厦门室内-navtrust](../work/厦门室内-navtrust) 执行下游 `GeosunSplat` 训练并定量/目视核验前台白柱与 `ORIGIN` 墙面渲染。
  3. 架构升级 2（IMU 时差与一阶无深度旋转去卷帘前移至 SfM、全链路单位射线替换针孔五点/三角化、`CalibrateHandEye` 平面退化修复、消除 `RectifyModel ↔ OriginalPhotoObservations` 往返）尚未实施，待本阶段确认后再推进。

---

## 44. `GeosunPre` 架构升级 2A：160° 鱼眼单位射线几何、手眼平面退化守卫、卷帘轴预筛去偏与原像素直通清理导出（2026-12-22）

- **实施范围与核心改动**（基于 `v2` `6818dbc`；架构升级 2B 的 SfM 早期旋转去卷帘按决策暂缓）：
  1. **全链路球面单位射线替代针孔 `x/z, y/z`**（[sfm_internal.h](../src/sfm/sfm_internal.h)、[verification.cpp](../src/sfm/verification.cpp)、[reconstruction.cpp](../src/sfm/reconstruction.cpp)、[guided.cpp](../src/sfm/guided.cpp)）：
     - `FivePoint` 改为直接以 `std::array<Eigen::Vector3d, 5>` 单位射线构造 `rb ⊗ ra` 约束行（零堆分配，且在 `θ >= 90°` 即 `z = 0` 时无除零奇异）；
     - `Triangulate` 由针孔 4×4 DLT 改为闭式**反距平方加权角度中点**（`w_a = u²/(s²+u²)`, `w_b = s²/(s²+u²)`），解析最小化双视图单位球平方角误差并避免宽视场边缘 `z` 放大；实测在 `小场景` 种子像对 `(29, 31)` 上较旧 DLT 救回 `+87` 个真匹配（`1,312 → 1,399`，零丢失，中位重投影误差 `0.957 → 0.769 px`），在跨镜头 `L-R` 像对 `(29, 134)` 上由 `53 → 154`（`2.9×`）；
     - 彻底移除 `Correspondences` 中废弃的针孔 `xy` 出参。
  2. **`CalibrateHandEye` 近平面退化守卫**（[verification.cpp](../src/sfm/verification.cpp)）：
     - 基于 9 个实景数据集 POS 实测旋转激励（最平手持场景 `古建筑原始数据` 二轴 RMS `2.46°`，其余 `3.18°–14.66°`），为 `A X = X B` 新增归一化特征值间隙门限 `eigvals[1] >= 1e-4 * max(eigvals[8], 1e-12)` 与加权内点旋转矢量散度矩阵二轴 RMS `>= 1.5°` 守卫，防止平面纯偏航运动（车载/推车）将未激励的俯仰/横滚自由度锁为伪视轴。
  3. **`ScreenAlongAxis` 卷帘轴预筛去偏**（[shutter.cpp](../src/sfm/shutter.cpp)）：
     - 预筛前共享构建一次去偏全局快门基线 `screen_base`（执行一次 `ReanchorRigOutliers`、重锚时同步重关联 `screen_planes`，再跑 3 轮固定内参全局快门 `RigLink`+平面 BA 后统一旋转 `screen_velocity`），随后从该同一基线出发对 `rows`/`columns` 各跑 5 轮卷帘轻量预筛，使 `cost_drop_ratio` 剥离 `RigLink`/平面松弛混杂、纯粹反映卷帘增益。
  4. **消除有损 `RectifyModel → cleanup → OriginalPhotoObservations` 像素往返**（[model.h](../src/geometry/model.h)、[model.cpp](../src/geometry/model.cpp)、[optimization.h](../src/sfm/optimization.h)、[optimization.cpp](../src/sfm/optimization.cpp)、[shutter.h](../src/sfm/shutter.h)、[shutter_internal.h](../src/sfm/shutter_internal.h)、[shutter.cpp](../src/sfm/shutter.cpp)、[rig_rescue.cpp](../src/sfm/rig_rescue.cpp)、[alignment.h](../src/alignment/alignment.h)、[alignment.cpp](../src/alignment/alignment.cpp)、[structure.h](../src/sfm/structure.h)、[structure.cpp](../src/sfm/structure.cpp)、[pipeline.cpp](../src/app/pipeline.cpp)、[bundle_export.cpp](../src/export/bundle_export.cpp)）：
     - 彻底删除 `Rectify`、`RectifyModel`、`OriginalPhotoObservations` 与 `MaximumShutterRange`；
     - `RefineShutterPoint` 下沉至 `sfm/optimization.{h,cpp}`，`Reconstruction::Filter`、`FixedCameraPositionSigma`、`FilterSparseStructure`、`CleanSparseStructure`、`PostprocessResult` 均新增 `const ShutterMotion* motion = nullptr`，`shutter.bin` / `cleaned.bin` 全程保持原始照片像素坐标零篡改，在 `shutter → cleanup → export` 全链路直接按精确卷帘投影评估与导出。
  5. **实景验真顺带修复既有 SfM 单镜头全局 BA 被吞缺陷**（[reconstruction.cpp](../src/sfm/reconstruction.cpp)）：
     - 修复 `if (registered >= 32 && !calibrated)` 内嵌 `if (counts[0] >= 8 && counts[1] >= 8)` 导致单镜头增长满 32 帧而另一镜头尚不足 8 帧期间外层 `else if` 全局 BA 被完全跳过（`小场景-u2a` 初测曾连续 102 帧无全局 BA）；平展至外层条件后立即恢复每 `+40` 帧全局 BA 与导航重对齐（`小场景` `align` 联合 BA 位移 P90 `94.0 → 61.8 mm`、`shutter` `117.6 → 84.0 s`）。
  6. **文档同步**：同步更新 [docs/reconstruction.md](reconstruction.md) 与 [docs/cache.md](cache.md)。

- **构建与单测**：
  - `.\tools\windows\build.ps1 -Tests`（Dev Release，`/W4` **0 新增警告**）：CTest **2/2 `[PASS]`**，`geosunpre_tests.exe` **76/76 `[PASS]`**（新增 3 项单测：`Verification_UnitRayFivePointAndTriangulateWideFov`、`Verification_HandEyeRejectsPlanarMotionAccepts3D`、`Shutter_NativeRollingShutterCleanupWithoutRectification`）。
  - `.\tools\windows\build.ps1 -Delivery -Tests`（Delivery Release，`/W4` **0 新增警告**）：CTest **2/2 `[PASS]`**。

- **三实景全流程对比验证**（所有新产物保留于独立 `work/*-u2a*` 目录，均通过 `geosunpre check` `passed: true`）：

| 场景与对比目录 | 注册率 / 总耗时 | `sfm` 点数 / 观测数 | `align` `p2p (med/p90)` | `axis_screen` 相对降幅 (`主轴 vs 错轴` / 对比度) | 最终清理点数 / 观测数 | `result.json` vs 导出 `quality.json` 中位重投影差 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`厦门室内` 升级 1** ([work/厦门室内-navtrust](../work/厦门室内-navtrust)，`6818dbc`) | `878/878` / `1,796.9 s` | `270,235` / `1,338,169` | `7.62 / 48.10 mm` | `cols 34.6%` vs `rows 22.3%` (`1.55×`) | `171,788` / `969,035` (`drift_hits 6,973`) | `2.37e-4 px` (`0.9996 / 2.2051`) |
| **`厦门室内` 升级 2A** ([work/厦门室内-u2a](../work/厦门室内-u2a)) | **`878/878` / `1,468.5 s` (`-18.3%`)** | **`286,731 (+16,496)` / `1,385,425 (+47,256)`** | **`7.55 / 48.58 mm`** (`disp P90 17.6 mm`) | **`cols 19.4%` vs `rows 5.7%` (`3.43×`, 错轴 `-4×`)** | **`177,088 (+5,300)` / `983,950 (+14,915)` (`drift_hits 7,103`)** | **`2.89e-15 px`** (`1.0112 / 2.2255`，Warp `p2p P90 43.2 → 20.6 mm`) |
| **`展厅` 缓存基线** (`GeosunEval/pre_cache/a4e343b/展厅`) | `588/588` | `208,804` / `978,158` | `5.50 / 15.85 mm` | `rows 58.3%` vs `cols 48.2%` (`1.21×`) | `153,822` / `766,778` | `7.69e-6 px` (`0.8204 / 1.9802`) |
| **`展厅` 升级 2A** ([work/展厅-u2a](../work/展厅-u2a)) | **`588/588` / `681.7 s`** (`rig_rescue 2/2`) | **`217,576 (+8,772)` / `998,249 (+20,091)`** | **`4.43 (-19.5%) / 15.10 mm`** | **`rows 26.3%` vs `cols 9.9%` (`2.66×`, 错轴 `-4.9×`)** | `153,568` / **`770,238 (+3,460)`** | **`1.14e-13 px`** (`0.8363 / 2.0043`，P90 逐位一致) |
| **`小场景` 升级 1** ([work/小场景-navtrust](../work/小场景-navtrust)，`6818dbc`) | `296/296` / `309.5 s` (`sh 95.3 s`) | `162,840` / `546,307` | `4.17 / 17.90 mm` | `rows 30.3%` vs `cols 18.9%` (`1.60×`) | `117,096` / `419,067` | `5.72e-5 px` (`0.7033 / 1.7597`) |
| **`小场景` 升级 2A** ([work/小场景-u2a2](../work/小场景-u2a2)) | **`296/296` / `310.9 s` (`sh 84.0 s`)** | **`168,686 (+5,846)` / `548,495 (+2,188)`** | `4.58 / 18.31 mm` | **`rows 25.1%` vs `cols 12.4%` (`2.03×`)** | **`117,998 (+902)`** / `410,562` | **`1.11e-13 px`** (`0.7104 / 1.7761`) |

- **未验证项**：
  1. 依用户指示，本轮未运行下游 `GeosunSplat` 3DGS 训练对比（因 `GeosunSplat` 训练端近期已独立大幅改动，跨版本 3DGS 不可直接归因于上游改动）。
  2. `CalibrateHandEye` 平面退化守卫在 3 个手持实景（二轴激励 `3.18°–14.66°`）上确认零误拒，在纯偏航/平面运动上的拒止目前通过单元测试 `Verification_HandEyeRejectsPlanarMotionAccepts3D` 验证，尚无真实车载纯平面采集数据集实测。
  3. 架构升级 2B（SfM 早期基于 200 Hz IMU 的无深度旋转去卷帘）与大场景全量夜间回归（`古建筑原始数据`/`日本`/`生产车间`/`树林`）暂未执行；当前升级 2A 改动位于工作区尚未 `git commit`。

---

## 45. `MoGe-2` 世界重力正向 6×110° 切面重构与 LAS 法向一致性融合修复（`las_surfel_robust_v3`，2026-12-22）

- **问题现象与根因定位**（`output/厦门室内/output/splats.sog` 近距空白白墙内凹 `-0.16..-0.33 m`）：
  1. **下游协同诱因（已于 `GeosunSplat` 提交 `ed6573efc` 修复）**：`screen_share` 峰值在 `refine_every` 窗口内过期反复压缩 + `MRNF::refine()` 先剪后裂把近距白墙压薄成空壳。
  2. **上游 `GeosunPre` 五处核心几何/算法缺陷**（经实景 9 布局离线评测与 `Spirula` 源码对照证实，整张 160° 鱼眼直出 MoGe-2 会令正常室内视角墙面崩至 `64°–72°`，正确路线是修正针孔切面几何与 LAS 融合一致性）：
     - `SolveMogeShiftsKernel` 硬编码 `half_degrees == 45°` 的焦距假设，子图视场角非 90° 时求解 z 偏移失真；
     - `SampleMogeFacesKernel` 对鱼眼有效域外填纯黑 `0.0`，诱发边缘伪深度与暗影偏置；
     - 160° 鱼眼采用相机局部系 7 张 90° 切面（1 张正中纯白墙盲视野 + 6 张倾角 50° 倾斜旋转面），贴墙时中心子图失去房间上下文、侧环子图违背 MoGe-2 竖直重力先验，将竖直白墙误判为水平地板（`00242-R` `42.8°`、`00243-R` `40.4°`、`00260-L` `18.2°`）；
     - `EncodeMogeSsiMaps` 顺序错误：先将所有子面混入 `blended_normals` 再调用 `FitFaceScaleToLas`，且 `blended_normals` 不排除 `las_aligned == false` 的崩坏子面，导致崩坏子面反向污染邻面对齐与最终法线；
     - `FuseLasNormals` 与 `verified_las` 门控自相矛盾：`verified_las` 放行 `[-0.55, +0.45]` 与 `cos >= 0.50`，但 `FuseLasNormals` 施加 3× 更紧的 `|log_d| < 0.16` 截断、`w_depth` 与倒退的 `w_agree`（`30°→55°` 衰减归零），在 MoGe 恰好出错时反向剥夺 5×5 共面实测 LiDAR 法向纠偏权。
- **五项第一性原理修复（零启发式补丁）**（涉及 [supervision_kernels.h](../src/gpu/supervision_kernels.h)、[supervision_cuda.cu](../src/gpu/supervision_cuda.cu)、[monocular.h](../src/geometry/monocular.h)、[monocular.cpp](../src/geometry/monocular.cpp)、[supervision.cpp](../src/geometry/supervision.cpp)、[tests/unit_tests.cpp](../tests/unit_tests.cpp)）：
  1. `SolveMogeShifts` 接入真实双精度 `focal` 参数；
  2. `SampleMogeFacesKernel` 有效域外改为中灰 `0.5f` 填充；
  3. 宽视场 160° 鱼眼取消中心盲面，改为 **6 张 110°（`FaceHalfDegrees = 55°`）世界重力正向单环切面**（`world_up_cam = pose.Rotation() * (0, 0, 1)`、倾角 `clamp(0.45 * widest, 25°, safe_half - 10°) ≈ 36°`、方位偏置 `π/6 = 30°`，窄镜头维持单张正视），并优化 `EncodeMogeSsiMaps` 内存布局（直接累加已对齐面至 `float` 缓冲、仅存在未对齐面时按需分配 `fallback_*`、按面数收紧预分配并合并后立即释放、跳过 `face_count <= MaxSamples` 冗余插排与正交旋转二次归一）；
  4. `FitFaceScaleToLas` 改用每面自身单位法向过滤，拼接 `merged` 与 `blended_normals` 时**严格优先已对齐子面**，仅无对齐覆盖像素回退未对齐子面；
  5. `FuseLasNormals` 与 `verified_las` 对齐为统一门控（`LasVerifyMinLogRatio/LasVerifyMaxLogRatio` 与 `dot_before > 0.50`，移除 `|log_d| < 0.16`、`w_depth` 与 `w_agree`，权重 `0.90 * w_density * w_coherence * w_inc * w_dist`），法向对齐标识升级为 `las_surfel_robust_v3`（交付态 `p_nalign_v3`）；同步更新 [docs/supervision.md](supervision.md)、[docs/cache.md](cache.md) 与 [docs/output.md](output.md)。
- **构建、单测与交付审计**：
  - `.\tools\windows\build.ps1 -Tests`（Dev Release，`/W4` **0 警告**）：CTest **2/2 `[PASS]`**（`3.61 s`，新增 `Monocular_WorldUprightWideFovAndShiftSolve` 与 `Monocular_UnalignedFaceIsolationAndConsistentFusion` 覆盖 110° GPU `SolveMogeShifts`、非法焦距拒止、重力正向切面、`half_degrees=35°` 边界回退、58.1° 方镜 45° 横滚防丢角、LAS 空洞未对齐面隔离、`fallback_*` 回退以及 `build_pixel_cache=false` + 卷帘 `EncodeMogeSsiMaps` 生产路径）。
  - `.\tools\windows\build.ps1 -Delivery -Tests`（Delivery Release，改动文件 **0 警告**）：CTest **2/2 `[PASS]`**（`3.91 s`）；`gs_pre.exe` 二进制字符串审计确认 `las_surfel_robust_v3: 0`、`p_nalign_v3: 1`。
  - **独立 Code Review 收口加固**：修复 4K（`--supervision-max-size 4096`）并发内存峰值（按面数收紧 `reserve_per_face = min(pixels, 5*pixels/(2*face_count))`、合并后立即释放 `face_samples` 与 `fallback_*`、按 `6 GiB` 预算对 `write_workers`/`max_in_flight` 限流、`ExportSupervision` 传 `build_pixel_cache=false` 省去 96 B/px 静态表）；修复 `PlanMonocularLens` `safe_half >= 35°` 防 `std::clamp` UB、单环无异常回退多环、单面按 `widest <= safe_half` 防横滚丢角及 `half_degrees ∈ (5, 85)` 校验；修复 `SamplesAtRay` 先转 `float` 再判界及 `SampleFaceFast` 边界守卫、`FuseLasNormals` 统一复用 `LasVerifyMinLogRatio/LasVerifyMaxLogRatio`、`SolveMogeShiftsKernel` 守卫 `focal > 0`。收口版在 [work/小场景-u2a2-moge-fix-rev](../work/小场景-u2a2-moge-fix-rev) 复验 `export` + `check`（`passed: true`，`28.9 s`），`depth_pixels`（`187,149,582`）、`normal_pixels`（`215,107,930`）与 `covered_pixels`（`[785821, 787692]`）均与收口前完全一致。
- **双实景独立 `export` + `check` 对比验证**（复用升级 2A 工作目录独立导出至 `work/*-moge-fix`，均通过 `geosunpre check` `passed: true`）：

| 场景与对比目录 | 监督耗时 (`GPU / write_wait`) | 全面对齐率 (`af`) | `verified_ratio` (`med / p10`) | `fused_ratio` (`med / min`) | 融合前原 MoGe 法线 (`med / p90`) | 融合后法线 (`med / max`) | 专项指标 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **`厦门室内` 基线** ([work/厦门室内-u2a](../work/厦门室内-u2a)) | `94.0 s` (`83.9 / 0.37 s`) | `810/878` (`92.3%`, `<full 68`) | `94.3% / 84.8%` | `83.3% / 34.0%` | `3.54° / 7.53°` | `0.60° / 10.78°` | 凹陷墙 `BOT 16.65° (vz +0.218)`、`MID 13.21°`、`TOP 14.72°`；`00242-R 42.8°`、`00243-R 40.4°`、`00260-L 18.2°` |
| **`厦门室内` 修复** ([work/厦门室内-u2a-moge-fix](../work/厦门室内-u2a-moge-fix)) | **`79.3 s (-15.6%)`** (`71.9 / 0.40 s`) | **`856/878` (`97.5%`, `<full 22`)** | **`95.1% / 87.1%`** | **`86.5% / 58.2%`** | **`2.65°`** / `7.92°` | **`0.29° / 4.24°`** | 凹陷墙 **`BOT 7.06° (vz +0.070)`**、**`MID 4.97°`**、**`TOP 10.01°`**；`00242-R 8.9°`、`00243-R 8.4°`、`00260-L 2.1°` |
| **`小场景` 室外基线** ([work/小场景-u2a2](../work/小场景-u2a2)) | `33.2 s` (`28.2 / 0.44 s`) | `292/296` (`98.6%`) | `96.0% / 90.4%` (`min 75.6%`) | `85.6% / 67.4%` | `3.66° / 4.82°` | `0.59° / 1.67°` | `solid 65.07% / trans 6.24% / sky_prom 0.00%` |
| **`小场景` 室外修复** ([work/小场景-u2a2-moge-fix](../work/小场景-u2a2-moge-fix)) | **`28.7 s (-13.6%)`** (`24.3 / 0.46 s`) | `292/296` (`98.6%`) | **`96.2% / 90.5%` (`min 80.9%`)** | **`88.7% / 71.6%`** | **`2.47° / 3.20° (-33%)`** | **`0.26° / 0.45°`** | `solid 65.00% / trans 6.31% / sky_prom 0.00%`（零退化） |

- **下游 `GeosunSplat` 全量 `40,000` 步白墙平整度端到端验真**（RTX 4090，默认 `scene_policy`，产物留存于 [work/厦门室内-u2a-moge-fix/output](../work/厦门室内-u2a-moge-fix/output) 含 `splat_40000.{ply,sog}`，`373.2 s`，`1,988,412` 活跃高斯，零 NaN/越界）：

| 模型版本 | `BOT z=[0.3, 1.0]` 前墙/凹背数 & `d[p10, p50, p90]` | `MID z=[1.0, 1.7]` 前墙/凹背数 & `d[p10, p50, p90]` | `TOP z=[2.2, 2.8]` 前墙/凹背数 & `d[p10, p50, p90]` |
| --- | :---: | :---: | :---: |
| 原问题模型 (`output/厦门室内/output/splats.sog`) | `9 / 1,355` · **`[-0.310, -0.239, -0.196] m`** | `839 / 3,160` · **`[-0.206, -0.163, -0.005] m`** | `4,495 / 0` · `[-0.020, -0.011, -0.008] m` |
| 仅修下游 `screen_share`（仍用旧 7f 90° 法线） | `6 / 1,707` · `[-0.284, -0.252, -0.222] m` | `925 / 2,613` · `[-0.231, -0.171, -0.001] m` | `2,712 / 86` · `[-0.061, -0.016, -0.010] m` |
| **双侧修复（`GeosunSplat ed6573efc` + `GeosunPre` 本次修复）** | **`1,413 / 32` · `[-0.051, -0.011, -0.001] m`** | **`5,769 / 131` · `[+0.002, +0.009, +0.026] m`** | **`3,263 / 0` · `[-0.012, -0.006, -0.002] m`** |

- **未验证项**：① 尚未对全套夜间回归场景（如 `展厅`、`电力`、`树林`、`古建筑原始数据`）执行 `GeosunEval` 全量夜间基准对比；② 尚未在实机以 `--supervision-max-size 4096` 运行完整压测（4K 内存限流逻辑经代码路径核算验证，`1024` 实景像素与耗时零回归）。

## 46. `shutter` 阶段耗时暴涨（2.9×–4.9×）深层根因定位与系统性修复（三实景受控验证，2026-12-22）

- **问题现象与实测归因**（对照旧基线 `a4e343b` 与 `5309e8f`）：`展厅` `shutter` 从 `78.5 s` 涨至 `381.8 s`（`4.86×`）、`厦门室内` 从 `213.6 s` 涨至 `612.4 s`（`2.87×`，且 `polish` R2 撞 60 iter 上限 `NO_CONVERGENCE`）、`小场景` 从 `31.1 s` 涨至 `90.5 s`（`2.91×`）。经逐轮 Ceres 曲线、源码审计与隔离复现定位出三类相互叠加的缺陷（源自 `51a7b70` / `9cfcf69` / `5195223`）：
  1. **静态 LAS 相干表面反复从零重建**：`CorrectRollingShutter` / 预筛重锚 / `CorrectAlongAxis` / `GlobalRigFallback` / `PolishAcceptedShutter` 每轮均重复调用 `LasPlaneConstraints`，在 `shutter` 内 4–7 次重载 150 万点 `las_sample.bin` 并重建双尺度 `CoherentSurfaces`（且 `5195223` 将薄墙 `k=36`×16 对恢复放宽至粗体素 `<= 0.22 m`）。
  2. **`PolishAcceptedShutter` 跨轮 2-周期平面震荡 + 过低合并门限 + 跨集 `plane_improved` 误判**：每轮无状态以 `error <= 3.0 px` 全量重查 LAS 平面，引发 `3.0 px` 硬阈值与墙角处的严格 2-周期震荡（`小场景` `55,327 → 55,459 → 55,314 → 55,455`），使仅合并 20–84 点的追加轮出现 `6k–12k` 虚假代价跳升并拖满 60 iter；同时固定 `MinExtraRoundMerges = 16` 仅为大场景轨迹的 `0.005%–0.01%`，且 Round 0 用旧集 `inputs.planes` 与新集 `polish_planes` 比较 `plane_p90` 引入跨集偏差。
  3. **`CauchyLoss(PlaneGate=2.5 cm)` × `0.30 m` 关联半径 × `1e-7` 容差诱发 Ceres IRLS 鞍点逃逸孤立波**：Ceres `corrector.cc` 在 `rho[2] <= 0` 时将 Triggs 修正钳为 `alpha = 0`，`9cfcf69` 将 `shutter` 平面匹配半径由 `0.10 m` 扩至 `0.30 m` 后，大量 `(10 cm, 30 cm]` 弯曲 LAS/遮挡点落入 Cauchy 非凸双阱与鞍结瓶颈，单点慢爬与雪崩产生连续钟形 `dcost` 波浪（`rel = 1e-7 .. 6e-7`），反复重置 `1e-7` 停机条件，令主 BA 与 `polish` 空耗 40–60 轮（总代价仅变 `0.0005%–0.0011%`）。
- **核心改动**（涉及 [alignment.h](../src/alignment/alignment.h)、[alignment.cpp](../src/alignment/alignment.cpp)、[shutter_internal.h](../src/sfm/shutter_internal.h)、[shutter.cpp](../src/sfm/shutter.cpp)、[unit_tests.cpp](../tests/unit_tests.cpp)、[reconstruction.md](reconstruction.md)）：
  1. **一次构建、全程复用的 `LasPlaneIndex`**：新增 `BuildLasPlaneIndex` 与 `LasPlaneConstraints` / `LasPlaneConstraintsForPoints` 重载，在 `CorrectRollingShutter` 构建一次并由 `ShutterInputs::las_surface` 复用于所有 5 处调用点（空索引显式抛 `std::invalid_argument`）。
  2. **`shutter` 平面关联半径收紧至 `min(limits.p90_m, 0.10 m)`**：与 `CleanSparseStructure` 对齐并远离 `13 cm+` Cauchy 双阱区，同时完整保留 `align` 阶段 `0.30 m` 粗配准与 `CauchyLoss(2.5 cm)` 抗弯曲 LAS 保护。
  3. **`polish` 单调滞回平面追踪、同集 `plane_improved` 与规模缩放合并门限**：新增 `PolishPlaneState` + `UpdatePolishPlanes`（新点 `<= 3.0 px` 准入后冻结中心/法向，已激活点在 `<= 4.5 px` 滞回带内保面仅按 `track_boost` 刷新 `sigma`，超 `4.5 px` 单调丢弃且不再重入）；新增 `PolishPlaneFitImproved` 改为单轮 BA 前后对同一 `polish_planes` 比较 `p90`；追加轮合并门限改为 `PolishMinExtraMerges(total_tracks) = max(200, total_tracks / 400)`。
  4. **主卷帘 BA 与 `polish` 收敛容差回归 `1e-6`**：与 `align` / `sfm` 终局 BA 一致，切断 `[1e-6, 1e-7]` 尾部单个 Cauchy 鞍结瓶颈空转；三实景 `1e-7` vs `1e-6` 受控消融实测确认 `readout_s` 差异 `<= 0.001 ms`、`explained_rot` 差异 `<= 0.0001`、`val_px` 差异 `<= 0.0002 px`、清理后 `plane_p90` 差异 `0.0 mm`。
- **构建与回归单测**（含独立 Code Review 收口加固：`BuildPlaneConstraints` 拦截非有限 `p.xyz` 与 `nanoflann` 0 命中、`LasPlaneConstraintsForPoints`/`LasPlaneConstraints`/`UpdatePolishPlanes` 参数显式校验、`BuildLasPlaneIndex` `workers` 夹紧、`Surface` 禁拷贝/移动、`UpdatePolishPlanes` 全路径单调 `dropped`、共享 `PlaneTrackBoost`、清理废弃 `ShutterInputs::las_sample_cache`，并于 `小场景` 实景复验逐位一致）：
  - `.\tools\windows\build.ps1 -Tests`（Dev Release，`/W4` **0 警告**）：CTest **2/2 `[PASS]`**（`3.97 s`），新增 `Alignment_LasPlaneIndexParityAndDistanceGate` 与 `Shutter_PolishPlaneHysteresisAndMergeGate`。
  - `.\tools\windows\build.ps1 -Delivery -Tests`（Delivery Release，改动文件 **0 警告**）：CTest **2/2 `[PASS]`**（`5.47 s`）。
- **三实景同输入受控 A/B 对比**（严格复用各场景既有 `aligned.bin` / `las_sample.bin` / `matches.bin` / `features/`，独立运行 `shutter → cleanup` 至 `work/*-shutterfix` (`1e-7` 消融) 与 `work/*-shutterfix2` (终版 `1e-6`)，全部场景 `shutter.used=true`、`cleanup.used=true`、全帧注册且零失败检查）：

| 场景与版本 | `shutter` 耗时 (主 BA / `polish`) | 合并轮次 | `readout_s` (ms) | `explained_rot` | 留出 `val_after` (`med/p90` px) | 清理后点数 & 重投影 (`med/p90` px) | 清理后 `plane_p90` / `las_p90` (m) | `rig_rescue` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`小场景` `a4e343b`** | `31.1 s` (`33i 10.4s` / `36i 16.3s`) | `[]` | `[-39.682, 39.668]` | `[0.4248, 0.5823]` | `0.8707 / 2.4375` | `120,502` · `0.6821 / 1.7264` | `0.0132 / 0.0509` | `0/0` |
| **`小场景` `5309e8f` 改前** | `90.5 s` (`64i 13.1s` / `60i 68.1s`) | `[3861,422,84,20,11]` | `[-44.578, 44.563]` | `[0.4332, 0.5428]` | `0.8860 / 2.4837` | `117,998` · `0.7104 / 1.7761` | `0.0120 / 0.0533` | `0/0` |
| **`小场景` 消融 `1e-7`** ([work/小场景-shutterfix](../work/小场景-shutterfix)) | `32.0 s` (`41i 7.3s` / `36i 20.2s`) | `[3857,413,83]` | `[-44.521, 44.507]` | `[0.4374, 0.5470]` | `0.8857 / 2.4842` | `118,040` · `0.7104 / 1.7762` | `0.0119 / 0.0534` | `0/0` |
| **`小场景` 终版 `1e-6`** ([work/小场景-shutterfix2](../work/小场景-shutterfix2)) | **`20.6 s (4.39×)`** (`30i 4.9s` / `18i 11.3s`) | `[3857,413,83]` | `[-44.521, 44.507]` | **`[0.4374, 0.5471]`** | **`0.8857 / 2.4842`** | **`118,041`** · `0.7105 / 1.7762` | **`0.0119 / 0.0534`** | `0/0` |
| **`展厅` `a4e343b`** | `78.5 s` (`26i 25.7s` / `32i 42.9s`) | `[]` | `[24.571, 24.556]` | `[0.9666, 0.9632]` | `1.0125 / 2.9818` | `153,822` · `0.8204 / 1.9802` | `0.0156 / 0.0551` | `0/0` |
| **`展厅` `5309e8f` 改前** | `381.8 s` (`88i 139.7s` / `53i 213.6s`) | `[3857,156,10]` | `[24.801, 24.785]` | `[0.9766, 0.9735]` | `1.0315 / 3.0262` | `153,568` · `0.8363 / 2.0043` | `0.0147 / 0.0551` | `2/2` |
| **`展厅` 消融 `1e-7`** ([work/展厅-shutterfix](../work/展厅-shutterfix)) | `152.4 s` (`67i 71.0s` / `45i 61.7s`) | `[3869,149]` | `[24.658, 24.642]` | `[0.9670, 0.9629]` | `1.0316 / 3.0256` | `153,613` · `0.8365 / 2.0064` | `0.0147 / 0.0553` | `2/2` |
| **`展厅` 终版 `1e-6`** ([work/展厅-shutterfix2](../work/展厅-shutterfix2)) | **`72.1 s (5.29×)`** (`23i 24.4s` / `20i 28.1s`) | `[3869,147]` | `[24.657, 24.641]` | `[0.9670, 0.9629]` | **`1.0315 / 3.0254`** | **`153,607`** · `0.8365 / 2.0067` | **`0.0147 / 0.0552`** | **`2/2`** |
| **`厦门室内` `a4e343b`** | `213.6 s` (`25i 58.0s` / `33i 97.7s`) | `[]` | `[22.781, -22.783]` | `[0.9730, 0.9725]` | `1.2511 / 3.5040` | `169,191` · `0.9965 / 2.1996` | `0.0393 / 0.0777` | `10/10` |
| **`厦门室内` `5309e8f` 改前** | `612.4 s` (`70i 157.3s` / `61i NO_C 410.0s`) | `[3282,224,14]` | `[21.689, -21.689]` | `[0.9564, 0.9566]` | `1.2733 / 3.5906` | `189,651` · `1.0235 / 2.2396` | `0.0406 / 0.0756` | `10/10` |
| **`厦门室内` 消融 `1e-7`** ([work/厦门室内-shutterfix](../work/厦门室内-shutterfix)) | `421.7 s` (`51i 125.4s` / `40i 254.0s`) | `[3293,204,6]` | `[21.769, -21.770]` | `[0.9588, 0.9586]` | `1.2731 / 3.5896` | `189,305` · `1.0224 / 2.2380` | `0.0393 / 0.0753` | `10/10` |
| **`厦门室内` 终版 `1e-6`** ([work/厦门室内-shutterfix2](../work/厦门室内-shutterfix2)) | **`221.0 s (2.77×)`** (`28i 63.2s` / `20i 117.0s`) | `[3295,202,8]` | `[21.769, -21.769]` | **`[0.9588, 0.9586]`** | **`1.2731 / 3.5897`** | `189,316` · **`1.0224 / 2.2381`** | **`0.0393 / 0.0753`** | **`10/10`** |

- **未验证项**：尚未执行含 `export` 与下游 `GeosunSplat` 训练的 `GeosunEval` 全量夜间回归（`shutter` 输出位姿、读出时间、留出重投影误差与清理后几何精度均与改前持平或略优）。

## 47. 13 场景基准回落根因排障：`树林` 环路位姿撕裂、`日本` >2 m 弯曲 SLAM 幽灵杆臂与镜内幻影点修复（2026-12-23）

- **问题现象与跨 13 场景深层根因定位**（`GeosunEval` `baseline-v2-2026-12-22`，`GeosunPre 23d8ab1` vs 黄金基线 `a4e343b`）：
  1. **确认的 7 处 `GeosunPre` 第一性原理缺陷（经逐阶段证据链复现，零阈值补丁）**：
     - **缺陷 1（`树林` 环路弓弯与交汇撕裂）**：提交 `5195223` 将 `NavigationGlobalSigma` 从实测传感器噪底 `2 cm` 放宽 `5×` 至 `10 cm`（`[0, 10 cm]` 刚度暴跌 `25×`，峰值拉力仅 `7.5`）。在 `树林` 100 m 密林卷帘环路（`28.5 ms`、无跨林视线）上，全局快门 SfM 令环路两支分别弓弯 `-20 cm` 与 `+17 cm`；在 `f=227`（回环 `f=55..59`）与 `f=328/329`（回环 `f=126..130`）交汇时同帧 L/R 分别吸附至不同分支（`|dL - dR| = 22.9 / 27.7 cm`），`Filter` 洗净全部跨缝与 L-R 共视（`0`），随后 `NavigationRelativeGate = 8 cm` Cauchy 红降放手导致撕裂永久固化（评估块 #6 漂移 `10.9–13.1 cm`）。
     - **缺陷 2（`日本` `align` 硬编码 `2.0 m` 漂移上限误删 43 帧）**：`CheckLasSurfaceHitRate` 与 `LasSupportDistances` 的局部漂移补偿上限仍为 `2.0 m`，与 SfM `5.0 m` 上限失配，导致 `日本` `2.44–2.59 m` 合法弯曲 SLAM 触发全量 LAS 复核（`align` 飙至 `562.7 s`）并误删 `43` 帧（`REDLINE`）；且原筛查缺少邻域相干检验。
     - **缺陷 3（`日本` `cleanup` 全轨迹 `15 cm` 一票否决误剪长轨迹）**：`LasSupportDistances` 要求一条轨迹的全部观测漂移均在单一中位 `±15 cm` 内，否决了 `00269-L`（`96.6%`）与 `00273-L`（`95.7%`）跨多通次弯曲 `~29 cm` 的 60–150 视角建筑长轨迹，导致两帧覆盖格跌至 `7–8` 触发 `CheckBundle` 失败。
     - **缺陷 4（异步 `RigFrame` 全局 `c_offset` 幽灵杆臂公式缺陷，相关系数 `r = 0.88`）**：`BuildRigFrames` / `RescueRigFrames` 以全局中位 `c_offset` 计算 `p_l = body_position[l] + c_offset` 与 `dt = p_l - dR * p_r`，`RigLink` / `RigExtrinsic` / `PredictCompanionPose` 再做 `c_l_tilde = dR^T * (c_l - dt)`。在局部弯曲 SLAM 漂移 `D`（`日本` 达 `2.61 m`）下，相当于绕 `2.6 m` 外的虚假支点旋转相机，直接注入 `(dR^T - I) D` 幽灵杆臂误差（`f=320` 处 `dR = 6.26°` 高达 **`28.30 cm`**），造成 `日本` `262` 组异步对 `> 2.5 cm`、`21` 组 `> 7.5 cm`、`shutter` 崩溃。
     - **缺陷 5（`ReanchorRigOutliers` 全局 `nav_dev` 选边错误 + 相干静止/运动段锯齿重锚）**：在 `2.1 m` 弯曲区沿用全局 `nav_dev` 选边等价于随机挑边；且在无隔离检验下对静止块（`日本 f=88..109`、`f=258..273`）交替 `SNAP_R / SNAP_L` 锯齿撕裂连续帧（以及误吸附正常匀速卷帘偏移帧），令 `columns` / `global_rig_fallback` 分别拖满 `151` / `101` iter `NO_CONVERGENCE`。
     - **缺陷 6（`SfM::AddPoint` / `shutter` 缺少最小物理距离下界导致镜内零基线幻影点）**：`AddPoint` 与 `HasPositiveReferenceDepth` 仅检查 `z > 1e-4 / 1e-3`，在 `日本` 落地静止 13 秒（`f=262..273`，基线仅 **`0.22 mm`**）期间三角化出 **`1,319` 个 `0.6–3.0 cm` 镜内幻影点**（占 `00262..00273-R` 轨迹 `15%`，且与 `FinalizeShutterModel` 已有的 `MinShutterRangeM = 0.20 m` 自相矛盾），叠加工地静止段 GNSS 漂移伪速度（`0.11–0.16 m/s`）使 `00262..00273-R` 留出误差飙升至 `1.1–1.79 px`。
     - **缺陷 7（`shutter` 单图留出验收缺少场景中位托底）**：`CorrectAlongAxis` 的 `per_image_validation` 缺乏 `StructuralChecks` 已有的 `min(scene_before_med, scene_after_med)` 托底，使静止 `LR_cov ≈ 0` 处无 rig 过拟合虚低帧（修完缺陷 4–6 后仅余 `00091-R: 0.458 → 0.734 px`、`00273-R: 0.707 → 0.984 px`，均严格优于全场景中位 `1.031 px`）一票否决整场卷帘校正。
  2. **非故障项与归属界定（13 场景全量核验）**：
     - 其余 10 个常规场景位姿对比黄金基线 `dC p90 <= 1.9 cm`、`maxStepDiff <= 1.9 cm` 均稳定；`电力` 仅 `f=270→271` 有 `6.1 cm` 局部偏差（原始 `CameraPos` 含 `11.16 cm` 固定 L-R 杆臂偏移）。
     - 深度覆盖率下降（`树林 68.4% → 30.2%`，13 场景零空深度帧）属于 `las_verified_sparse_v1` 预期设计；全场景共性 `HazeP90` / `mask_reg` 波动归属下游 `GeosunSplat`。
     - `树林 00278-R` `Hole05` 源于 `6fe2e76` `roi_cropbox` 扩大 `+3.4 m` 叠加 `28f2ca3` 6×110° 切面尺度变化使 `out_of_box_ignore` 减少 `62%`，属既有取舍，本次不回退。
- **七项第一性原理修复**（涉及 [optimization.h](../src/sfm/optimization.h)、[optimization.cpp](../src/sfm/optimization.cpp)、[alignment.h](../src/alignment/alignment.h)、[alignment.cpp](../src/alignment/alignment.cpp)、[model.h](../src/geometry/model.h)、[model.cpp](../src/geometry/model.cpp)、[sfm_internal.h](../src/sfm/sfm_internal.h)、[reconstruction.cpp](../src/sfm/reconstruction.cpp)、[guided.cpp](../src/sfm/guided.cpp)、[shutter_internal.h](../src/sfm/shutter_internal.h)、[shutter.cpp](../src/sfm/shutter.cpp)、[rig_rescue.cpp](../src/sfm/rig_rescue.cpp)、[tests/unit_tests.cpp](../tests/unit_tests.cpp)、[reconstruction.md](reconstruction.md)）：
  1. `NavigationGlobalSigma / Gate` 回归物理噪底 **`0.04 / 0.12 m`** Cauchy（`3σ` 过渡，`[0, 10 cm]` 刚度恢复 `6.25×`，弯曲 SLAM 尾力在 `0.5 m` 处比 `2 cm` Huber 弱 `~37×`、`>= 1.0 m` 处弱 `> 70×`）。
  2. 新增 `MaxBentSlamDriftM = 5.0` 与 `ComputeCoherentImageDrift`（`12 s / 12 m` 至多 8 近邻、不少于 2 帧、中位偏差 `<= 30 cm`）。
  3. `LasSupportDistances` 升级为 `<= 5.0 m` 最近观测相干漂移聚类（`<= 25 cm` 聚类半径、至多 8 近邻、至少 2 视图）。
  4. **彻底重构异步 `RigFrame` 运动学**：直接存储相机 L 光心世界位移 `Δc_L = (p_b(t_L) - p_b(t_R)) + (I - dR^T) * lever_arm_L(t_L)`，令 `c_L_tilde = c_L - Δc_L`，彻底删除 `BuildRigFrames` / `RescueRigFrames` 中的全局 `c_offset` 逻辑；严格对世界原点及任意局部弯曲 SLAM 平移漂移不变（`日本` `err_pos max` 由 `32.06 cm → 8.53 cm`、`>7.5 cm` 由 `21 → 1`）。
  5. **`ReanchorRigOutliers` 孤立离群守卫**（保持原 `2.5 cm / 1.5°` 门限，零阈值补丁）：以同镜头 `±2` 帧 / `10 s` 局部邻域漂移偏离度选边，且对非大转角离群要求重锚后显著拉近至同镜头邻域连续性（`after_dev < 0.75 * local_dev`），消除静止块锯齿重锚与匀速卷帘误吸附（`日本` 重锚 `260 → 48`，`小场景` `8 → 0`）。
  6. **最小物理距离下界**：SfM 米制阶段（`AddPoint`、`CompleteTracks`、`CompleteUnassignedTracks`、`GuidedRegisterStalled`、`GuidedDensifyTracks`、`Filter` / `FilterSubset`）强制 `MinMetricRangeM = 0.10 m`；`shutter` 内 `HasPositiveReferenceDepth` / `HasPositiveShutterDepth` 与 `FinalizeShutterModel` 统一 `MinShutterRangeM = 0.20 m`（`日本` 退化验证图由 `7 → 2`，`00273-R` 由 `1.790 → 0.984 px`）。
  7. 新增 `PerImageValidationLimit` 为单图留出中位校验引入 `min(scene_before_med, scene_after_med)` 托底（与 `StructuralChecks` 一致），使 `日本` 首次通过全量 `rows` 卷帘校正验收。
- **构建、单测与独立 Code Review 收口**：
  - 独立 Senior Code Reviewer 审查全量 diff（`0 Critical, 6 Important, 5 Minor`），逐条收口完成：禁止 `ReanchorRigOutliers` 单侧无邻域跨尺度混比并补齐双侧 `local_dev > 0.025` 对称守卫；`LasSupportDistances` / `ComputeCoherentImageDrift` 增加 `image` ID 确定性破平、`p.xyz.allFinite()` 守卫与按近到远多锚点相干聚类；`AddPoint` 新建/更新分支预筛 `< MinMetricRangeM` 擦肩视角；`ReanchorRigOutliers` / `MergeShutterTracksWithIndex` / `RefitExcludedShutterTracks` / `FilterSparseStructure` 全链路统一 `MinShutterRangeM` / `MinMetricRangeM`；抽出 `MakeAsyncRigFrame` 去重并补齐尺寸校验、清理废弃 `NavigationSigma` 别名、`shutter.json` 记录 `validation_median_scene_floor_px` 并修正注释力矩倍数。
  - `.\tools\windows\build.ps1 -Tests`（Dev Release，改动文件 `/W4` **0 新增警告**）：CTest **2/2 `[PASS]`**（`3.56 s`），直接运行 `geosunpre_tests.exe` **`PASS=85 FAIL=0`**（新增 5 项及扩展 1 项回归单测，覆盖开链抗弓弯、5 m 弯曲 SLAM 多锚点清理与空间回退相干漂移、2.6 m 弯曲 SLAM + 6° 异步 rig `RigLink` 双向 BA、单图留出场景托底与 NaN 兜底、`MinMetricRangeM` 擦肩预筛/更新分支/`FilterSubset`/卷帘 `Filter`，以及 `ReanchorRigOutliers` 弯曲 SLAM 孤立跳变/旋转离群/单侧孤立双方向/一致块边界保护）。
  - `.\tools\windows\build.ps1 -Delivery -Tests`（Delivery Release `gs_pre.exe`，改动文件 **0 新增警告**）：CTest **2/2 `[PASS]`**（`4.02 s`）。
  - 审查收口版在 [work/小场景-rev-20261223](../work/小场景-rev-20261223) 复验 `shutter → cleanup`（`14.32 s / 4.27 s`）：`readout=[-44.302, +44.288] ms`、`val=0.8859 / 2.4851 px`、`polish=true`、`floor=0.8859 px`、`cleanup` `118,189` 点、`0.7114 / 1.7770 px`、`plane_p90 12.03 mm`，与收口前完全一致。
- **三实景受控与全流程端到端验真**（独立目录完整留存，`树林`、`日本` 均通过 `geosunpre check` **`passed: true`**）：

| 场景与版本 | 注册数 | `align` 耗时 & 删帧 | `shutter` 耗时 / 状态 / `readout_s` (ms) | `shutter` 留出 `val_px` & 平面 `plane_m` | 最终交付 / 清理点数 & 重投影 (`med/p90`) | 位姿 / `LasDriftWarp` 指标 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| **`树林` `23d8ab1` 改前** | `635/635` | `27.15 s` · `0` | `33.64 s` · `used=true` | 裂缝 L-R 共视 `0` | — | COLMAP vs Nav `3.82/6.40/13.87 cm`, `maxStep 17.45 cm`, 块 #6 `13.1 cm`, `p2p_p90 57.8 mm` |
| **`树林` 终版修复** ([output/树林-clean-20261223](../output/树林-clean-20261223)) | **`635/635`** | **`19.6 s`** · `0` | **`29.0 s`** · **`used=true`** `[+29.76, -29.76]` | **`1.326→1.050 px`** · **`13.8 / 45.4 mm`** | **`178,010`** · `548,262` obs · `check passed` | COLMAP vs Nav **`2.28/3.56/5.03 cm`**, **`maxStep 6.27 cm`**, 块 #6 **`<= 3.55 cm`**, **`p2p_p90 50.4 mm`** |
| **`日本` `23d8ab1` 改前** | `1992/2035` (`REDLINE`) | `562.7 s` · `43` 误删 | `used=false`（`fix1` 改前 `814.9 s`） | `per_image_validation` 失败 | 未完整注册 | 缺失 `43` 帧 |
| **`日本` 终版修复** ([output/日本-rigtest4-20261223](../output/日本-rigtest4-20261223)) | **`2035/2035 (100%)`** | **`186.7 s (-67%)`** · **`0` 删** | **`used=true` (`rows`)** **`[-28.94, +28.93]`** (`exp_rot 83.4%/77.3%`) | **`1.272→1.031 px`** · **`41.9/81.3 → 13.9/53.9 mm`** | **`539,119`** · **`2,051,601` obs** · **`0.779 / 1.903 px`** (`check passed`) | `LasDriftWarp active` (`p2p_p90 209.0→68.6 mm`, `nn_p90 261.2→122.5 mm`) |
| **`小场景` 改前 (`shutterfix2`)** | `296/296` | — | `20.6 s` · `used=true` (`pol=true`) `[-44.52, +44.51]` | `0.8857 / 2.4842 px` | `118,041` · `0.7105 / 1.7762 px` · `11.88 mm` | 正常异步基线（原 `Reanchor 8` 帧） |
| **`小场景` 终版修复** ([work/小场景-clean-20261223](../work/小场景-clean-20261223)) | **`296/296`** | — | **`16.8 s (-18%)`** · **`used=true` (`pol=true`)** `[-44.30, +44.29]` | **`0.8859 / 2.4851 px`** | **`118,189`** · `0.7114 / 1.7770 px` · `12.03 mm` | `Reanchor 0` 误吸附，零退化且提速 `18%` |

- **未验证项**：① 尚未对终版 `树林`、`日本` 交付包运行下游 `GeosunSplat` 3DGS 训练及 `GeosunEval` 全 13 场景夜间基准回归（待 `GeosunSplat` 侧修复同步后一并跑通验真）；② `日本` 本次 `rigtest4` 复用了 `fix2` 的 `aligned.bin` 验证 `shutter → cleanup → export → check`（`MinMetricRangeM = 0.10 m` 在 `SfM` 源头的过滤已由 `树林-clean` 全流程及单测验真，尚未重跑 `日本` 完整 `sfm` 阶段）；③ `厦门室内`、`电力` 等其余场景尚未单独端到端重跑。

## 48. 极端曝光过渡黑紫漂浮点与洞壁色偏跨仓根治（`涵洞` 10,000 轮 A/B 对照，2026-12-23）

- **问题现象与三条正交根因（基于 [output/涵洞/output/checkpoint.resume](../output/涵洞/output/checkpoint.resume)，10,000 轮）**：
  1. **上游 `GeosunPre` 被动单目对主动 LiDAR 的盲区误否决**：室外拍欠曝黑洞（如 `00058-L`、`00065-L`、`00070-L`）及深洞暗壁（`00347-L`）处 RGB 欠曝致盲，MoGe-2 在洞口脑补约 `4–5 m` 平墙并否决了 `8–23 m` 真实 `las_clean` 深度与面元法向（`00065-L` 最大有效深度被截断在 `5.21 m`），导致下游 `BilateralGrid` 深度引导错位且 `3×3 free_space` 空域约束失效。
  2. **下游 `GeosunSplat` 外观解耦不足、负 EV 失控与 `1/g` 暗噪放大**：共享物理镜头 `CameraLightGrid` 无帧级门控，室外日光帧被迫共享洞内 LED 的 `-8.769 EV` 远距衰减；增益空间 TV 导数 $2^{\text{ev}}\ln 2$ 在深负 EV 处指数坍缩导致无界漂移；832 帧下 `BilateralGrid` 首访冷启动慢；且深负曝光（`-4 ~ -6 EV`）区 `sh0` 与 MRNF 误差图缺少异方差辐射可观测性加权，Scale-invariant Adam 将 8-bit JPEG 暗区天空蓝雾/暗红拖尾/色噪按 $1/g_{\text{eff}}$ 放大烤成洞口紫红墙面与深洞大片紫斑，同时诱导虚假 `SSIM-CS` 增密漂浮点。
  3. **优化时序倒挂与宽波瓣 SB 替代漫反射**：`start_refine = 0` 使 `iter 206..618` 在 `grid_start = 253`、首轮全图网格遍历（`832` 帧）及 `free_space` 启动（`iter 3,040`）之前就撞顶 `2.70M`；`sb_min_beta = 0.25` 允许非负宽波瓣吸收曝光变化。
- **四支柱第一性原理改造**（无场景特判开关，保持所有外部交付与检查点向后兼容）：
  1. **Pillar 1（`GeosunPre`）**：[monocular.h](../src/geometry/monocular.h)、[monocular.cpp](../src/geometry/monocular.cpp)、[supervision.cpp](../src/geometry/supervision.cpp)、[supervision.md](supervision.md) 新增监督网格级 RGB 光度致盲掩码 `BuildPhotometricBlindMask`（欠曝 `Y <= 0.055 && maxRGB <= 0.12 && C_5x5 <= 0.050`；过曝 `minRGB >= 0.96 && C_5x5 <= 0.030`）。`FitFaceScaleToLas` 跳过致盲像素；非致盲明场严格保留 MoGe 深度/法向双否决（保护玻璃与细前景），致盲像素改用 `5×5` 深度相干邻域（`>= 6`）+ 非背向入射自洽放行，并在 `FuseLasNormals` 中对致盲区共面 LiDAR 面元高权替换 MoGe 脑补法向；`supervision.json` 增记 `blind_bypass_las_pixels` 与 `blind_fused_pixels`。
  2. **Pillar 2（`GeosunSplat`）**：[bilateral_grid.hpp](../../GeosunSplat/src/training/components/bilateral_grid.hpp) / [bilateral_grid.cpp](../../GeosunSplat/src/training/components/bilateral_grid.cpp) / [bilateral_grid_forward.cu](../../GeosunSplat/src/training/kernels/bilateral_grid_forward.cu) / [bilateral_grid_backward.cu](../../GeosunSplat/src/training/kernels/bilateral_grid_backward.cu) / [bilateral_grid_tv.cu](../../GeosunSplat/src/training/kernels/bilateral_grid_tv.cu) / [checkpoint.cpp](../../GeosunSplat/src/training/checkpoint.cpp) 实现：（2A）`CameraLightGrid` 帧级门控 $m_i \in [0, 1]$（融合前后向、1 线程 GPU 投影 Adam、v5 序列化并兼容旧 v2–v4 检查点）；（2B）有界增益空间 Charbonnier TV（`ev < -5.5` 斜率线性下限 + `[-6.0, +4.0]` EV 二次软范围屏障）；（2C）每帧首访 `ch0` 辐射度闭式初始化（`keep_mask && alpha >= 0.5`，夹紧 `[-3.5, +1.5]` EV）。
  3. **Pillar 3（`GeosunSplat`）**：前向融合输出异方差 Wiener 可观测性权重图 `obs_weight_map_`（$g_{\text{cut}} = 0.08$、$\tilde{\tau} = 0.25$，$g \ge 1 \Rightarrow 1.0$、$g \le 0.08 \Rightarrow 0.0$），仅乘入 3D Splat `raster_grad`（严格置于外观模型反传、`bg_separate` Alpha 校正与 `skybox` 反传之后）及 [mask_preprocess.cu](../../GeosunSplat/src/training/kernels/mask_preprocess.cu) 光度 `tile_error_map`（置于 `solid_boost` 之前，不削弱实心补洞与任何 LiDAR 几何监督）。
  4. **Pillar 4（`GeosunSplat`）**：[scene_policy.cpp](../../GeosunSplat/src/io/scene_policy.cpp) 将未显式覆盖的 `start_refine` 对齐至 $\ge \min(\text{grid\_start} + N_{\text{train}},\; 8\%\,T)$（`涵洞` 为 `1,085`）；[trainer_step_loss.cpp](../../GeosunSplat/src/training/trainer_step_loss.cpp) 将 `free_space` 提前至 `min(8% * T, grid_start)`（`253`）；[parameters.cpp](../../GeosunSplat/src/core/parameters.cpp) `mrnf_defaults()` 收紧 `sb_min_beta: 0.25 -> 1.0`、`sb_color_reg: 0.15 -> 0.25`、`sb_chroma_reg: 0.60 -> 0.80`。
- **编译与单测验收**：
  - `GeosunPre`：`tools/windows/build.ps1 -Tests` 与 `-Delivery -Tests`（Ninja Release Dev & Delivery，`/W4` 零新增警告），CTest **2/2 `[PASS]`**（含 `Monocular_PhotometricBlindLasVerificationAndNormalFusion` 致盲放行、反例防误判、背向法向拒收、`has_normal==0` 法向补全及 `las_aligned_faces==0` 非致盲隔离护栏）。
  - `GeosunSplat`：`scripts\build-windows-release.cmd test`，CTest **158/158 `[PASS]`**（含 5 项光度/门控真数值有限差分/`aux_grad` 阻断/有界 TV/首访 `bg_separate` 与非 `per_image_adam` 初始化/3 项 EV 融合与串行等价 Wiener `obs_weight`/v5 与旧 v3 检查点兼容及 `load_checkpoint_appearance` 跳过校验，`scene_policy` `stop_refine` 边界与 `SphericalBeta` 契约更新），`--version` 与 `--headless --help` 冒烟通过。
- **独立跨仓 Code Review 与修复闭环**：
  - `GeosunPre` 修复 3 处：在 `las_aligned_faces == 0 && blind_bypass_pixels >= 256` 场景阻断非致盲像素绕过 MoGe 否决（Critical）；`SupervisionRequest` 增配 `photometric_blind_version: 1` 防旧 `manifest.json` 缓存串用（Important）；同步掩码清零统计、`docs/output.md` 与 `docs/cache.md` 并补全单测。
  - `GeosunSplat` 修复 6 处：`scene_policy` 对 `start_refine` 兜底夹紧至 `opt.stop_refine`（Critical）；修复 `!per_image_adam` 模式不递增 `image_steps_` 及旧 v2/v3 检查点反序列化未推断 `image_steps_` 导致续训重跑首访初始化的漏洞（Critical）；补齐双网格非融合串行回退路径的 `m_i·ev1` 累加至 `obs_weight_map_`（Important）；首访初始化提高有效覆盖门槛至 `alpha >= 0.80` 并在 `bg_separate` 下扣除 `(1-α)·Y_bg` 消除天空正偏（Important）；补全非 `charbonnier_tv` 投影同步、门控张量流同步、非法 HWC/越界 `frame_idx` 显式报错与 `init_scratch_` 状态交换（Important/Minor）。
- **实景 10,000 轮受控 A/B 验证（只读复用 [work/涵洞](../work/涵洞)，独立输出至 [output/涵洞-exp-exposure-fix](../output/涵洞-exp-exposure-fix)，`geosunpre check` 返回 `passed: true`）**：

| 维度与指标 | 基线（[output/涵洞](../output/涵洞)，10k） | 改造版（[output/涵洞-exp-exposure-fix](../output/涵洞-exp-exposure-fix)，10k） | 变化 |
| --- | :---: | :---: | :---: |
| 全场景有效 LAS 深度像素（`supervision.json`） | `542,975,853` | **`552,206,570`** | **`+9,230,717`**（致盲放行 `15.15M` 深度 / `11.47M` 法向） |
| 过渡帧 `00065-L` / `00070-L` / `00347-L` 最大有效深度 | `5.21 m` / `5.30 m` / `2.64 m` | **`23.26 m` / `20.96 m` / `14.56 m`** | **`4.0× – 5.5×` 恢复洞内真值深度** |
| 主视角红框漂浮点 `z ∈ [4, 5) m`（`op>0.05, las_d>0.20m`） | `928`（暗色 `764`） | **`37`（暗色 `7`）** | **`-96.0%`（暗色 `-99.1%`）** |
| 主视角红框漂浮点 `z ∈ [2, 4)` / `[6, 7)` / `[7, 10) m` | `10` / `109` / `29` | **`0` / `48` / `11`** | **`-100%` / `-56.0%` / `-62.1%`** |
| 隧道壁紫/靛色偏点（洞口 `[-10,-5)` / 中段 `[-30,-10)` / 深洞 `[-55,-45)`） | `1,046` / `1,178` / `6,280` | **`581` / `618` / `2,244`** | **`-44.5%` / `-47.5%` / `-64.3%`** |
| 隧道壁暗红染色点（洞口 / 中段 / 深洞） | `34,429` / `64,803` / `17,049` | **`30,242` / `46,860` / `12,769`** | **`-12.2%` / `-27.7%` / `-25.1%`** |
| `CameraLightGrid` `p05 EV` & 帧门控均值（室外 / 过渡 / 洞内 LED） | `-0.830 EV`（无门控） | **`-0.271 EV`**（`0.365 / 0.468 / 0.553`） | 室外误压暗降 `3×`，室外/洞内光场自然分离 |
| `BilateralGrid` 过渡帧 `00058-L` / `00065-L` `[min, max]` EV | `[-3.78, +2.55]` / `[-3.81, +3.69]` | **`[-6.70, +1.46]` / `[-4.91, +1.58]`** | 首访到位且消除 `+3.7 EV` 过冲 |
| `SphericalBeta` `beta_p10 / p50` & `frac_rgb>0.05` | `0.25 / 0.487` · `33.2%` | **`1.00 / 1.195` · `26.5%`** | 宽波瓣漫反射偷渡收紧，`SB` 开关视觉一致 |
| 10,000 轮训练耗时（RTX 4090，38k 调度） | `01:43` | **`01:37`** | 零额外热路径开销（略快） |

- **视口目检结论**（保留于 [output/涵洞-exp-exposure-fix/ab_renders](../output/涵洞-exp-exposure-fix/ab_renders)）：
  - 主视角 `(-2.04, 3.68, 1.10)`（`base_sb.png` vs `fix_sb.png` / `fix_nosb.png`）：洞口黑紫色大团漂浮物与右侧洞拱暗红染色**完全消除**，洞道深处岩壁清晰通透，且开关 SB 视觉高度一致。
  - 洞内反向望向强光洞口 `(-7.68, 1.23, 1.57)`（`base_exit_sb.png` vs `fix_exit_sb.png`）：阻塞步道的成团黑紫漂浮物**完全消失**。
  - 深洞通道 `(-41.46, -21.58, 1.60)`（`base_deep_sb.png` vs `fix_deep_sb.png`）：右壁及顶拱大片紫色污染**完全消除**，且近壁真实蓝色喷漆与远壁红色标记完整保留（证明 Wiener 权重无虚假去饱和副作用）。
- **未验证项**：① 尚未在 review 修复补丁合入后重跑 `涵洞` 10,000 / 38,000 轮实景训练及 `GeosunEval` 全多场景（含玻璃室内、纯室外强光、纯暗隧道）回归评测（注：review 补丁均为边界收紧与退化路径修复，未改变正常主路径数学）；② 尚未编译验证 `GeosunSplat` `windows-delivery`（`gs_train.exe`）产物。

## 49. Global SfM + 13D 概率卷帘速度 + GPU Bordered Cluster-Jacobi 架构重构与 8 场景全量回归（2026-12-24）

- **重构动机与彻底退役项（零补丁、零历史包袱）**：
  - 针对旧贪心增量 SfM 的四大底层缺陷（增长顺序敏感与双臂碰撞 `公园 1.15 m` 断缝、SfM 缺失早期软双目 Rig 致背靠背无共视静止段解耦漂开、`shutter` 将带噪 ENH 差分速度锁死为常量并靠规则树 `ZeroStationaryKinematicsVelocities` 硬开关、大场景 `ITERATIVE_SCHUR + SCHUR_JACOBI` 无法处理长环路与共享内参耦合低频模态），完成四项正交架构重构，并**彻底删除** `src/sfm/pose_graph.{h,cpp}`（`SynchronizePoseGraph` / `DetectVisualSeams` / `pose_graph` 钩子）、`ZeroStationaryKinematicsVelocities`、`cache/incremental.bin`、`DiagnoseStallNavigationGate`、`FitImuAnchoredSimilarity` 与 `jump_bridges`。
- **四大正交架构支柱**：
  1. **M1 — 统一双目 Rig、只读断缝审计、抗弯曲 IMU 一致性与 13D 概率卷帘速度**：
     - 抽出 [src/sfm/rig.{h,cpp}](../src/sfm/rig.cpp) 统一 `RigFrame` / `MakeAsyncRigFrame` / `BuildRigFrames` / `PredictCompanionPose` / 紧共识 `RigExtrinsic`；抽出只读审计 `AuditVerifiedPairSeams` 与 `AuditConsecutiveVisualSeams`（[src/sfm/structure.{h,cpp}](../src/sfm/structure.cpp)）。
     - 统一三处重复 IMU 视轴核验（`EstimateImuTimeOffset` / `VerifyImuAttitude` / `RefreshFromNavigationModel`）至单源 `EvaluateLensImuConsistency`（[src/io/scene.{h,cpp}](../src/io/scene.cpp)：全局 `<= 2.0°` 直接通过；`(2.0°, 8.0°]` 时按同镜头动态相邻像对相对旋转 `<= 1.0°` 且 `<= 25%` 相机转角中位抗弯曲 SLAM 漂移放行，同时严格拒收静态/反号 IMU）。
     - `shutter` 升级为 13 自由度解析雅可比联合优化 `[q(4), t(3), ω(3), u(3)]`（[src/sfm/optimization.{h,cpp}](../src/sfm/optimization.cpp)）：观测数加权 `ShutterVelocityPriorCost`（`σ = 0.035 m/s`、`Cauchy(2.5)`、`clamp(obs/100, 1, 8)`）+ 零位姿力矩步长缩放 `KinematicTrapezoidCost`（`σ = hypot(0.010, 0.35·v_chord·dt)`、`Huber(3.0)`）+ 消除梯形 `(-1)^k` 棋盘格零空间的三帧零加加速度 `KinematicJerkCost`（`σ = hypot(0.08, 0.50·max_step_m)`、`Huber(2.0)`）；并新增 `SeedPointForUpdatedPoses`（[src/sfm/shutter.cpp](../src/sfm/shutter.cpp)）在 BA 平移近景相机块后从新位姿重播留出与排除轨迹种子，根治近景 `z <= 0` 触发 `RefineShutterPoint` `INFINITY` 退化。
  2. **M2 — 严格 SPD GPU/CPU Bordered Cluster-Jacobi 显式 Schur CG 预条件子**：
     - 新增 [dependencies/ceres_explicit_schur_precond.hpp](../dependencies/ceres_explicit_schur_precond.hpp) 并接入 [dependencies/ceres-schur.cmake](../dependencies/ceres-schur.cmake) Patch 5：在显式 Schur 补 CG 中按共视强度将相机块聚为 `max_cluster_dim = 192` 的块对角簇，并对高度连接的共享内参/Rig 边界块 `G` 按 `rho <= 0.95` 谱阻尼构造精确对称秩-`g` 舒尔补逆 `M^{-1} = M_{diag,0}^{-1} + V V^T`（零行重排，GPU 上通过 `cuSPARSE` SpMV + `cuBLAS` `dgemv` 零同步施加，CPU 侧完全同构）；较候选方案 `CLUSTER_TRIDIAGONAL` 快 `6.5–8×`。
  3. **M3 — 7 阶段无顺序依赖 Global SfM + 早期软双目 Rig + 载体系相对位移先验**：
     - 新增 [src/sfm/global_sfm.{h,cpp}](../src/sfm/global_sfm.cpp) 实现 Stage 1 `SolveGlobalRotations`（三元环抗离群 MST + Chatterjee–Govindu `SO(3)` L1→Geman–McClure IRLS + 双通 Rig 旋转估计 + 离群像对过滤）、Stage 2 `SolveGlobalPositions`（三路径坐标系一致线性/IRLS 预初始化 + 覆盖优先子采样 + 两阶段 Huber→Cauchy 解析归一化射线联合定位 + Step 2c 鲁棒 `SE(3)` Umeyama ENH 对齐）与 Stage 3 `GlobalTriangulateTracks`（多线程去重 + 最宽 3 对 / 适中 3 对多样基线择优 + `<= 4.5 px` + `MinMetricRangeM = 0.10 m`）。
     - [src/sfm/reconstruction.cpp](../src/sfm/reconstruction.cpp) 精简为 Stage 0–6 清晰主线：SfM 全程启用 `SoftSfMRigConfig()`（`1.0° / 4 cm / Huber(2.0)`）与 IMU 验真镜头无偏航漂移 `BodyRelativePositionPrior`；Stage 5 自动释放 `< 32 obs || < 8 cells` 低支撑帧并执行视觉 PnP + `GuidedRegisterStalled` 补救；Stage 6 先跑 `radial` BA 消畸变再做 `GuidedDensifyTracks` 与 `principal`/`fixed` 标定（含单次低覆盖 PnP 重试）并在 `ExpandInPlace` 前执行只读 `AuditVerifiedPairSeams`。
- **8 实景全量回归对照表**（所有新产物完整保留于独立目录 `work/<场景>-arch`，原始基线与 `*-pgo-*` 均严格只读未动；8/8 场景全部实现 **100% 注册**、`shutter.used = true`、`polish.used = true`、`degraded = 0`、`cleanup.used = true` 与 **`cleanup` 连续视觉断缝 `0`**）：

| 场景（图像数 / 模态） | 版本 | `sfm` / `align` / `shutter` / `cleanup` (s) | 注册 | `sfm` 中位 (px) / 断缝 | `shutter` `ro` (ms) / `val` (px) / `pl_p90` (mm) | 速度调整 `med/p90` (m/s) / 主 BA CG 迭代 | 终态清理点数 / 重投影 (`med/p90` px) / `cl` 断缝 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`小场景`** (`296` / 异步室外) | 基线 | `40.9 / 20.2 / 18.3 / 4.4` | `296/296` | `1.0138` / — | `[-44.46, 44.45]` / `0.8815` / `13.90` | — / `25` | `118,484` / `0.7110 / 1.7774` / — |
| | **重构 `-arch`** | **`32.5 (-21%)`** `/ 19.3 / 29.9 / 4.5` | `296/296` | `1.0384` / `0` | `[-44.67, 44.66]` / `0.9309` / `15.17` | `0.021 / 0.048` / `24` | `121,319` / `0.7375 / 1.8188` / **`0`** |
| **`树林`** (`635` / 异步冠层环路) | 基线 | `80.4 / 20.9 / 24.8 / 8.3` | `635/635` | `1.1588` / — | `[29.77, -29.77]` / `1.0503` / `43.96` | — / `16` | `178,026` / `0.7151 / 1.7916` / — |
| | **重构 `-arch`** | **`64.9 (-19%)`** `/ 19.9 / 32.0 / 8.0` | `635/635` | `1.1706` / `0` | `[33.12, -33.12]` / `1.1344` / `45.33` | `0.022 / 0.042` / `19` | `184,167` / `0.7567 / 1.8303` / **`0`** |
| **`展厅`** (`588` / 同步室内) | 基线 | `91.1 / 42.9 / 113.5 / 9.5` | `588/588` | `1.2477` / — | `[24.78, 24.77]` / `1.0339` / `17.90` | — / `22` | `153,716` / `0.8361 / 2.0069` / — |
| | **重构 `-arch`** | **`64.0 (-30%) / 30.1 / 104.2 / 6.6`** | `588/588` | **`1.2137`** / `0` | `[26.66, 26.65]` / **`1.0093`** / `18.31` | `0.034 / 0.145` / `27` | **`158,568`** / **`0.8277 / 1.9973`** / **`0`** |
| **`友好医院`** (`594` / 同步半室外) | 基线 | `85.5 / 31.2 / 85.4 / 5.7` | `594/594` | `1.2245` / — | `[22.53, 22.53]` / `1.2645` / `29.52` | — / `26` | `184,035` / `1.1745 / 3.3160` / — |
| | **重构 `-arch`** | **`60.8 (-29%)`** `/ 29.4 / 122.1 / 5.7` | `594/594` | **`1.2053`** / `0` | `[21.68, 21.67]` / **`1.2634`** / `30.60` | `0.014 / 0.031` / `28` | `183,056` / **`1.1622 / 3.1944`** / **`0`** |
| **`涵洞`** (`832` / 异步隧道) | 基线 | `127.1 / 45.8 / 74.2 / 7.6` | `832/832` | `1.0030` / — | `[-37.14, 37.14]` / `0.8168` / `21.42` | — / `20` | `403,584` / `0.7313 / 1.8108` / — |
| | **重构 `-arch`** | **`99.4 (-22%)`** `/ 47.8 / 75.7 / 7.5` | `832/832` | **`0.9979`** / `0` | `[-41.61, 41.62]` / **`0.8153`** / `21.48` | `0.034 / 0.072` / `18` | `399,406` / `0.7337 / 1.8104` / **`0`** |
| **`南非展会`** (`1,073` / 异步大展馆) | 基线 | `264.8 / 124.8 / 151.2 / 18.1` | `1073/1073` | `1.1928` / — | `[-39.17, 39.18]` / `1.0702` / `15.83` | — / `22` | `306,272` / `0.8721 / 2.0049` / — |
| | **重构 `-arch`** | **`117.7 (-56%) / 83.7 / 150.8 / 11.6`** | `1073/1073` | **`1.1761`** / `68`* | `[-39.95, 39.95]` / **`1.0692`** / `17.16` | `0.022 / 0.046` / `323` | **`314,760`** / `0.8756 / 2.0133` / **`0`** |
| **`公园`** (`4,308` / 异步大环路) | 基线 / `pgo-fix3` | `754.1` (`1036.9`) `/ 322.9 / 442.8 / 69.2` | `4308/4308` | `1.0894` (`1.0912`) / `3 撕裂` (`2`) | `[25.38, -25.38]` / `0.9136` / `21.14` | — / `5,586 + 3,880` (`7` 撞限) | `1,049,072` / `0.6225 / 1.6814` / 撕裂 |
| | **重构 `-arch`** | **`665.8 (-12%/-36%) / 270.0 / 512.9 / 67.1`** | `4308/4308` | `1.1131` / **`0`** | `[24.83, -24.82]` / `0.9705` / `21.85` | `0.014 / 0.028` / **`384 + 327` (`13.3×`↓, `0` 撞限)** | **`1,074,311`** / `0.6490 / 1.7242` / **`0`** |
| **`日本`** (`2,035` / 异步 2.6 m 弯曲 + 静止砾石) | `pgo-fix4` | `371.6 / 157.2 / 292.8 / 18.2` | `2035/2035` | `1.1755` / `0` | `[-31.18, 31.17]` / `1.0254` / `65.06` | 规则硬置零 / `12,553 + 3,447` | `530,231` / `0.7957 / 1.9273` / `0` |
| | **重构 `-arch`** | **`302.4 (-19%)`** `/ 157.8 / 365.0 / 18.3` | **`2035/2035`** | **`1.1636`** / **`0`** | `[-36.43, 36.42]` / `1.0506` / **`60.47 (-4.6)`** | `0.031 / 0.114` / **`3,889 + 1,739` (`3.2×`↓)** | **`546,029`** / `0.8129 / 1.9407` / **`0`** |

  - 注*：`南非展会-arch` `sfm` 只读审计检出的 `68` 条（`32` 对去重）`visual_seams` 全为相距 `13.09–19.80 m` 的相同重复展位误检索外观回环（`< 5 m` 为 `0`，`cleanup` 连续断缝 `0`）。
  - **关键定性验证**：
    - `公园-arch` 在 **不依赖任何外挂 PGO 补丁** 下一次彻底消除基线 `1.15 m` 环路撕裂（`sfm` 断缝 `0`、`cl` 断缝 `0`），`sfm → cleanup` 合计耗时 **`1,515.8 s`**（快于原撕裂基线 `1,589.0 s` 及 `pgo-fix3` `sfm` 提速 `36%`）；51,696 列 13D 显式 Schur CG 总迭代从 9D 基线 `9,466`（7 次撞限）降至 **`711`（`13.3×` 下降、0 撞限）**。
    - `日本-arch` 彻底去除 `ZeroStationaryKinematicsVelocities` 后，37 cm 砾石静止段（`00265..00273-R`）与落地静止段（`00089..00109-L`）后验速度在概率模型下自然收敛至 **`0.0055–0.0327 m/s`**（起飞尾帧 `00109-L` 平滑过渡至 `0.0721 m/s`），`degraded = 0`，且 `polish` 重关联 LAS 平面 `p90` 由 `65.06 mm` 改善至 **`60.47 mm`**、有效清理点数增至 `546,029`（`+15,798`）。
- **代表场景 `export` + `geosunpre check` 端到端交付回读校验**：
  - [output/展厅-arch](../output/展厅-arch)（同步室内）：`588/588` 注册、`158,568` 点 / `779,211` 观测、`Diffuse PLY` `72.68%` 重着色、监督 `344.2M` 深度 / `407.6M` 法向像素，`geosunpre check` **`passed: true`**。
  - [output/日本-arch](../output/日本-arch)（异步室外 2.6 m 弯曲 SLAM + 静止砾石）：`2035/2035` 注册、`546,029` 点 / `2,156,542` 观测、`LasDriftWarp active`（`smooth_p90 = 940.8 mm`，`p2p_p90 201.5 → 72.7 mm`）、监督 `687.8M` 深度 / `1,303.9M` 法向像素，`geosunpre check` **`passed: true`**。
- **整支独立代码审查与收口复验（`b3cde71..89d8b1f` → `55c8f7d`）**：
  - 独立只读审查检出 3 项 Critical、7 项 Important 与 6 项清理型 Minor，已全部一次性修复并补齐 6 组回归单测：Stage 6 `calibrate` 低覆盖复救失败在 `allow_partial=false` 下严格抛 `RegistrationIncomplete`；`EstimateImuTimeOffset` 全程锁定单一可比评分模式（`global` / `relative`）防跨 `2.0°` 悬崖误跳；`SolveGlobalPositions` Path 2 全小步长（`< 5 cm`）自动回退 `path3_visual_fallback` 并在 `m_count == 0` 锁定尺度规范；`RefreshFromNavigationModel` 在弯曲 SLAM 下保留精确相对 `"hand_eye"` 视轴；`BorderedClusterJacobiCore` 异常 Cholesky 回退改特征值钳位严格 SPD 并将 `Erase(this)` 移出 `#ifndef CERES_NO_CUDA`；`GlobalTriangulateTracks` `RefinePoint` 异常隔离与确定性破平；Step 2b 三层覆盖优先采样；`gauge_image != scale_image` 守卫；`RigExtrinsic` 宽共识退火与保底；刷新 `polish` 后 `velocity_adjustment_m_s` 及清理 `LocalNavigationTarget` 死参数与 Delivery `C4189` 警告。
  - 终态编译与单测：`.\tools\windows\build.ps1 -Tests`（Dev Release，`/W4` 零新增警告，CTest **2/2 `[PASS]`**，`12.97 s`）与 `.\tools\windows\build.ps1 -Delivery`（Delivery Release `gs_pre.exe`，`/W4` 零新增警告）均一次通过。
  - 审查收口版弯曲 SLAM 独立复测（[work/日本-arch-rev](../work/日本-arch-rev)，`55c8f7d`）：`2035/2035` 全注册，因保留精确 `"hand_eye"` 视轴（`imu_src=['hand_eye','navigation']`），`sfm` 进一步提速至 **`206.4 s`（较 `pgo-fix4` `371.6 s` 提速 `-44.5%`、较审查前 `-31.7%`）**，`sfm` 与 `cl` 断缝均为 `0`，`shutter`（`scoring_mode=relative, 0.0 ms`、`degraded=0`、`val=1.0475 px`、`polish plane_p90=61.82 mm`、`vadj=0.035/0.148 m/s`）与 `cleanup`（`546,943` 点、`0.8128/1.9397 px`）全部一次通过且优于审查前。
- **未验证项**：尚未将 `output/展厅-arch`、`output/日本-arch` 等交付包送入下游 `GeosunSplat` 执行 3DGS 全量训练对比；其余 6 个 `-arch` 工作目录与 `work/日本-arch-rev` 仅验证至 `cleanup`（均完整留存本地，可随时独立 `export`）。

## 50. 外部方案调研：`cvg/dmap`（DMap + `dsolve`，ICLR 2027）与大场景 13D BA 瓶颈对照（2026-12-25）

- **调研对象与架构摘要**（[cvg/dmap](https://github.com/cvg/dmap)、[arXiv:2612.35478](https://arxiv.org/abs/2612.35478)、[dmap.observer](https://dmap.observer/)，ETH Zurich CVG + Google + Microsoft Spatial AI Lab）：
  - **两套独立 Python 包**：① `dmap`：以冻结 3D 基础模型（`LoopMap` / `Pi4` / `VGGT-Omega`，大图集启用 ASAP-3R 采样全局注意力）单次前向产出初始位姿/针孔内参/深度与中间特征，经权重共享的 Looped Feature Adapter（按视图摊销）+ 层次化读出 + RoMa-Ω 局部 CNN 细化生成多视角稠密匹配，再经 GPU 稠密 BA 与基于 Gauss-Newton Hessian 不确定度的加权深度融合输出 COLMAP/点云/深度；② `dsolve`（`pydsolve`）：独立 GPU 稠密非线性最小二乘求解器，将 Python 符号表达式图自动微分并编译为融合 Triton GPU Kernel，采用宿主像素规则网格星型 1D 逆深度（不做不规则点轨迹合并），将线性化与 Schur 消元融于单遍核函数避免海量雅可比落盘，逐匹配残差/导数用 FP32、全局归约与相机系统用 FP64（≥ 500 视角稀疏场景自动切 NVIDIA cuDSS 直接求解）。
  - **论文公开基准（RTX 5090）**：ETH3D（25 场景）`AUC@1°` 达 `86.97%`（`3.9 s`）/ HR `88.64%`（`8.8 s`，vs `COLMAP+LoMa-G` `78.36%` / `189 s`）；Texture-Poor（840 组）`AUC@3°` `66.33%`（`1.6 s`）；TUM RGB-D 无标定 ATE 由初值 `6.1 cm → 2.2 cm → 1.0 cm`（+ 卷帘，`34 s`）；ETH3D-SLAM ATE `0.5 cm`（`23 s`）；Eyeful Tower `kitchen`（6,042 图）总耗时 `1,167 s`（其中 20 轮 LM 稠密 BA 仅 `27.3 s` / `19.0 GiB`）；GPU BA 单轮耗时 `1.70 / 11.6 / 14.1 ms`（较 `DROID-SLAM` 快 `3.0×–8.6×`，较 `DroidCalib` 快 `16×–88×`）。

- **对 `GeosunPre` / `GeosunSplat` 主线的适用性评估与明确否决项**：
  1. **不接入、不替换现有双鱼眼 + LAS 主线**：
     - **商用合规阻塞**：代码（`dmap` + `dsolve`）为 Apache-2.0，但三套骨干与全部 `dmap_*.pt` 匹配器权重均为非商用协议（FAIR Noncommercial Research License / CC BY-NC 4.0），且训练代码未开源；仅 `romaomega.pth` 为 MIT。
     - **平台栈冲突**：强依赖 Linux + Python ≥ 3.12 + PyTorch ≥ 2.13（CUDA 13）+ Triton ≥ 3.7，与 Windows x64 原生 C++17/CUDA 独立交付包路线不兼容。
     - **传感器与物理建模错位**：DMap 面向纯视觉、无 LiDAR/IMU 的针孔图或单目视频；`dsolve` 内置 `OPENCV_FISHEYE` / `MEI` / `SIMPLE_EUCM` 均以 `z = 1` 归一化射线表达并硬限制 **FOV < 180°**（且端到端 `dmap` 对 `OPENCV_FISHEYE` 跳过点云融合），显式拒绝多视角共享 3D 点轨迹与多相机刚体 Rig；其卷帘校正（`RollingShutterWarp`）仅为基于外部角速度的**离线纯旋转像素重映射**（忽略读出平移）再对 $\tau \in [0, 65]\text{ ms}$ 网格重复跑整场 BA，显著弱于我们现有的 13-DOF 联合优化；深度监督方面我们已有实测稀疏 LAS 射线深度，不依赖视觉稠密匹配脑补。
  2. **否决借鉴项 — `invalid="ceiling"`**：
     - `dsolve` 对负深度/出界观测赋固定上限代价而非 `0`，是稠密百万像素无法因单点越界拒绝整步的妥协（且官方文档注明边界跨跳会引发无效步抖动）；[src/sfm/optimization.cpp](../src/sfm/optimization.cpp) 已有 `v.z() <= 1e-6 -> return false` 硬拒步 + 光滑 `Depth<7/13>` 正深度软屏障，既无置零作弊漏洞也无边界阶跃震荡，不采用。

- **潜在高价值方向：本机大场景 BA 实测账单与 GPU 融合 Schur 消元评估**：
  - 核查本机 4 个实景最新缓存（`work/{涵洞,南非展会,日本,公园}/cache/{sfm,shutter}.json`）的 BA 分段耗时如下：

| 场景（图像数 / 阶段） | 观测数 | 求解器 / 切空间维度 | LM 轮 / CG 轮 | BA 总耗时 | `jac`（CPU） | `lin`（CPU 消元+预条件+CG） | 单轮 `lin` | `jac + lin` 占比 |
| --- | ---: | --- | :---: | ---: | ---: | ---: | ---: | :---: |
| **`涵洞`**（832 / `sfm` 6 次合计） | 1.58M–1.91M | CUDA `DENSE_SCHUR` / 6D | 71 / 64 | `61.1 s` | `12.6 s` | `20.7 s` | `0.29 s` | `54%` |
| **`涵洞`**（832 / `shutter polish`） | 1.53M | CUDA `DENSE_SCHUR` / 12D | 16 / 15 | `30.96 s` | `7.59 s` | `14.94 s` | `0.93 s` | `73%` |
| **`南非展会`**（1,073 / `sfm` 6 次合计） | 1.62M–2.14M | CUDA `DENSE_SCHUR` / 6D | 54 / 48 | `74.8 s` | `12.7 s` | `32.1 s` | `0.59 s` | `60%` |
| **`南非展会`**（1,073 / `shutter polish`） | 1.74M | `ITERATIVE_SCHUR` / 12D | 21 / 223 | `65.27 s` | `10.12 s` | `44.43 s` | `2.12 s` | `84%` |
| **`日本`**（2,035 / `sfm[fixed]` 首轮） | 2.53M | `ITERATIVE_SCHUR` / 6D | 21 / 8,074 | `25.3 s` | `3.5 s` | `14.9 s` | **`0.71 s`** | `73%` |
| **`日本`**（2,035 / `shutter polish`） | 2.36M | `ITERATIVE_SCHUR` / 12D | 17 / 2,504 | `62.41 s` | `8.71 s` | `42.56 s` | **`2.50 s` (`3.5×`)** | `82%` |
| **`公园`**（4,308 / `sfm[principal]`） | 8.08M | `ITERATIVE_SCHUR` / 6D | 30 / 1,512 | `225.7 s` | `39.6 s` | `130.8 s` | **`4.36 s`** | `75%` |
| **`公园`**（4,308 / `shutter polish`） | 6.17M | `ITERATIVE_SCHUR` / 12D | 13 / 327 | **`203.35 s`** | `18.43 s` | **`158.53 s`** | **`12.20 s` (`2.8×`)** | **`87%`** |

  - **核心归因**：在 §49 启用 GPU `BorderedClusterJacobi` 大幅压缩 CG 迭代后（`公园` `shutter polish` 13 轮仅 327 次 GPU SpMV，纯 CG 耗时 `< 1 s`），剩余大头已集中在 **CPU 观测雅可比落盘（数 GB）+ CPU `SchurEliminator::Eliminate()`**；且 13D 卷帘 BA（12 维切空间）使每个相机对块由 `6×6`（36 doubles）扩至 `12×12`（144 doubles，4× 外积与内存流量），单轮 `lin` 较 6D `sfm` 放大 `2.8×–3.5×`（`南非展会` 也因 `12D` 使 `schur_cols = 12,876 > 12,000` 退出 CUDA `DENSE_SCHUR`）。
  - **取舍与后续推进策略（按需触发，暂不立即立项）**：
    - `< 1,000` 图常规场景全流程瓶颈在 `masks` / `features` / `matches` / `export`，BA 加速对端到端总耗时收益有限（`< 10%`），当前不投入；
    - 若后续将 `2,000–5,000+` 图大场景加速（尤其是 13D `shutter` 阶段，`公园` 导出前 `sfm+align+shutter = 1,449 s` 占 ~60%）列为明确目标，**不脱离 Ceres 全量重写**（保留 Ceres LM、Box Bounds、Manifold 与 15+ 种少量相机先验），建议分两步推进：① 在 [dependencies/ceres-schur.cmake](../dependencies/ceres-schur.cmake) 补细粒度内部计时，拆分 `CPU Eliminate` / `BorderedClusterJacobiCore::UpdateValues` / H2D 拷贝 / GPU CG 的真实占比；② 若确认 `jac + Eliminate` 占 > 70%，参考 `dsolve`（Apache-2.0）思路，仅将占 99% 观测量的 `Reprojection` / `ShutterReprojection`（+ `PlaneCost` / `Depth`）做成原生 CUDA 稀疏轨迹分桶融合核，直接在 GPU 上完成线性化与 $3 \times 3$ 点消元并累加进显存 FP64 显式 Schur 矩阵 `S`、直连现有 GPU `cuSPARSE` CG（严守相机系统 `S` FP64 求解规避 §1 中 `27 mm` FP32 漂移，同时评估消费卡 1/64 FP64 算力与 GPU `atomicAdd` 确定性权衡）。
    - **远期新业务参考**：若未来拓展无 LiDAR/IMU 的纯视觉针孔照片集 3DGS 预处理，DMap 范式与 Apache-2.0 的 `dsolve`（配合 MIT 许可匹配器如 RoMa-Ω）可作为高优先级技术参考。


## 51. 全量替换 MoGe-2 与 SAM3 为 Spirula 自训 Apache-2.0 视觉模型（`geometry-base` + `masks-small`，2026-12-25）

- **背景与目标**：旧版监督引擎 MoGe-2 ViT-L（640.3 MB，需 6 张 560×560 针孔透视子图重采样与拼缝融合）与语义掩码引擎 SAM3（935.7 MB，受限 SAM License 且需手工放置 `sam3.pt`）体量沉重且存在商用许可风险。引入 [spirula-vision-models](https://github.com/harry7557558/spirula-vision-models/releases/tag/v2026.12.15)（`v2026.12.15`，Apache-2.0）的两款自训单次广角视觉模型全量替换，并彻底删除 MoGe-2 6-face CUDA 核函数与 SAM3 提示/影子/机器人减法逻辑：
  - `geometry-base.sswp`（155.8 MB，ViT-B `patch=16` + DPT + 全分辨率分支）→ `geometry` 槽位（交付 `m4.bin`）：静态 `B=1`、`1008×1008` RGB/255 单次全鱼眼直推，丢弃冗余 `rays` 通道，输出 6 路张量（`normal`/`logd`/`sky`/`see_through`/`valid`/`log_scale`）；显式分离 `geo_sky`（`p_sky >= 0.5`，供室外天空融合与室内门窗天空忽略）与 `geo_invalid`（`min(valid, 1-sky) < 0.5`，供 LAS 实心桥接与地平线下远谷判定），防止暗天花板低有效区误作天空；单帧 LAS 尺度拟合门限放宽至 `[0.20, 4.0]` 以覆盖暗涵洞低尺度并继续阻断玻璃穿洞高倍漂移。
  - `masks-small.sswp`（46.2 MB，ViT-S `patch=16` + DPT + 全分辨率分支）→ `grounding` 槽位（交付 `m3.bin`）：静态 `B=1`、`1008×1008` RGB/255 输出 9 类概率 `probs`；采用 **Option C（纯模型替换）**，仅 `person`（0）与 `sky`（3）驱动硬掩码（不接入 `vehicle`/`glass` 规避与 `StaticMasks` 冲突导致静态停放车辆被挖空），全分辨率零膨胀提取锐利天空与 `>= 0.50` 核心人物，在 `252×252` 辅助网格执行边缘操作员生长（`0.35/0.25`）、核心附着内部滞回 BFS（`>= 0.25` 仅限核心附着，防误掩静态展品）、配件桥接、封闭空隙填充与 `±2.5 s` 双边时序括号回填，合并核心人物并做 4 px 椭圆外扩。
- **引擎体积与 FP16/FP32 精度校准（RTX 4090 / TensorRT 10.13.3.9）**：
  - 构建期将 `geometry` 的 `/model/head/`、`/model/scale_head` 及输出后处理、`grounding` 的 `/model/head/` 与末尾 `Sigmoid` 固定为 FP32，骨干 ViT + DPT 在 FP16 下自动融合 Myelin FMHA：
    - `geometry.engine`：**`185.0 MB`**（较 MoGe-2 `640.3 MB` 缩减 **`71.1%`**）；PyTorch FP32 vs TRT FP16 校验（`A.jpg` / `B.jpg`）：`logd_p99 = 0.00359 / 0.00250`（`< 0.01`）、`normal_deg_p99 = 1.895° / 1.902°`（`< 2.0°`）、`sky_p99 = 0.00062 / 0.00080`、`see_through_p99 = 0.00621 / 0.00270`、`valid_p99 = 0.00012 / 0.00008`、`log_scale_abs = 0.00088 / 0.00161`（`< 0.01`）；单帧冷启 `check-models` GPU 耗时 `75.4 ms`（加载 `0.30 s`）。
    - `grounding.engine`：**`61.7 MB`**（较 SAM3 `935.7 MB` 缩减 **`93.4%`**）；PyTorch FP32 vs TRT FP16 校验：`prob_p99 = 0.00081 / 0.00049`（`< 0.02`）、`sign_flip_rate = 4.3e-5 / 3.2e-5`（`< 0.005`）；单帧冷启 `check-models` GPU 耗时 `63.3 ms`（加载 `0.21 s`）。
    - 两个视觉引擎合计体积由 **`1,576 MB` 降至 `246.7 MB`（`6.39×` 压缩）**，且 `-OnnxBundle` 支持离线冻结全部 5 个模型；旧版 `models/` 被 `check-models` 明确按 6 输出契约拒绝（退出码 `1`）。
- **代表实景端到端 A/B 回归（Batch 1 三典型场景，`output/<场景>` vs `output/<场景>-ssnet`，均通过 `geosunpre check`；Batch 2 经确认略过）**：

| 场景（图像数 / 特性） | 方案 | `masks` 墙钟 | `geometry` 估计（GPU） | `supervision` 总计 | SfM 注册 / 重投影（med / p90） / `p2p` | LAS 深度有效 / 对齐率 / `vr_med` | 法向融合（前 / 后 / p90） | 交付掩码分布 `[0 / 128 / 192 / 255]` |
| --- | --- | ---: | ---: | ---: | --- | --- | --- | --- |
| **`展厅`**（`588` / 室内+静态人形机器人） | 基线（SAM3+MoGe2） | `55.2 s` | `50.3 s` (`47.3 s`) | `54.8 s` | `588/588` / `0.828 / 1.997 px` / `4.40 mm` | `100.0%` / — / `92.7%` | `3.60° / 0.38° / 21.97°` | `30.8% / 0.0% / 0.0% / 69.2%` |
| | **`-ssnet`** | **`12.9 s` (`4.27×`)** | **`12.4 s` (`10.2 s`, `4.06×`)** | **`38.7 s` (`1.42×`)** | `588/588` / `0.841 / 2.013 px` / `4.45 mm` | `100.0%` / `100.0%` / `88.6%` | `5.30° / 0.56°` / **`14.28°`** | `31.8% / 0.0% / 0.0% / 68.2%` |
| **`友好医院`**（`594` / 室内长廊+弧形落地窗） | 基线（SAM3+MoGe2） | `56.0 s` | `61.1 s` (`51.4 s`) | `93.1 s` | `594/594` / `1.162 / 3.194 px` / `5.25 mm` | `100.0%` / — / `95.6%` | `2.41° / 0.25° / 7.23°` | `27.0% / 0.0% / 0.0% / 73.0%` |
| | **`-ssnet`** | **`12.8 s` (`4.39×`)** | **`15.7 s` (`13.0 s`, `3.88×`)** | **`36.0 s` (`2.59×`)** | `594/594` / **`1.157 / 3.182 px`** / `5.30 mm` | `100.0%` / `100.0%` / `93.6%` | `4.04° / 0.41° / 9.96°` | `27.8% / 0.0% / 0.0% / 72.2%` |
| **`涵洞`**（`832` / 洞口林间天空+暗岩洞） | 基线（SAM3+MoGe2） | `76.4 s` | `71.9 s` (`68.3 s`) | `75.5 s` | `832/832` / `0.734 / 1.810 px` / `6.49 mm` | `100.0%` / — / `97.3%` | `16.75° / 1.68° / 33.45°` | `25.0% / 0.0% / 0.0% / 75.0%` |
| | **`-ssnet`** | **`30.3 s` (`2.52×`)** | **`17.7 s` (`14.3 s`, `4.07×`)** | **`56.4 s` (`1.34×`)** | `832/832` / `0.734 / 1.810 px` / **`6.47 mm`** | `97.2%` / `97.2%` / `86.1%` | **`15.69° / 1.62°`** / `38.82°` | `24.8% / 0.1% / 12.0% / 63.1%` |

- **目视核查与结论**：
  - **速度与体积**：`masks` 提速 **`2.52×–4.39×`**，`geometry` 推理提速 **`3.88×–4.07×`**（纯 GPU 提速 **`4.6×–4.8×`**），视觉模型体积压缩 `6.39×`，且彻底消除非商用许可风险与手动下载依赖。
  - **质量与细节**：三景 SfM 均 100% 完整注册且重投影/配准与基线持平或略优；`展厅` 紧邻操作员的静态人形机器人展品保持 100% 静态无误掩码，单次全鱼眼法向消除 6-face 拼缝跳变使 p90 误差由 `21.97°` 降至 **`14.28°`**；`友好医院` 弧形玻璃幕墙窗框与暗/亮天花板法向平滑无误空洞，边缘操作员手臂召回优于 SAM3；`涵洞` 尺度下限 `[0.20, 4.0]` 使 `97.2%`（809/832，尺度 p10/p50/p90 = `0.42/0.57/0.86`）帧稳定对齐且法向误差优于基线（剩余 2.8% 为洞内极近距手电直射岩壁，安全回退为仅法向监督），同时准确检出洞口外真实树冠间隙天空（`00027`–`00070`，111 帧），洞内岩壁零误判。

## 52. 原生纯 FP64 CUDA 融合 Schur 消元 BA 引擎（`gpu_ba`）与四场景 A/B 实测（2026-12-25）

- **背景与 Step-1 热点剖析（`work/公园-ba-prof`，4,308 图 12D 卷帘 `shutter`，RTX 4090 / 16 核 CPU）**：
  - 承接 §50，在实施 GPU 求解器前对 Ceres `SchurComplementSolver` 与 `SchurEliminator` 做隔离插桩实测，定位大场景 12D BA 真实瓶颈：

| `公园` `shutter` 子阶段（4,308 图，12D） | `axis_screen`（×2） | `opt`（4.89M obs / 839k 轨 / 18 轮） | `polish`（6.17M obs / 1.045M 轨 / 13 轮） | 占 `polish` `lin` 比例 |
| --- | ---: | ---: | ---: | ---: |
| CPU 雅可比 `A` 内存 / 对称标量 `full_crs` | `191 MB` / `3.37 GB` | `2.11 GB` / `3.55 GB` | **`2.66 GB` / `5.81 GB`**（值 `3.81 GB` + 索引 `2.00 GB`） | — |
| `S` 上三角块数（密度） / 仅上三角 Block-CSR 值 | `1.545M` (16.6%) / `1.69 GB` | `1.622M` (17.5%) / `1.78 GB` | **`1.739M` (18.7%) / `1.91 GB`** | — |
| 首轮 `InitStorage` + `Eliminator::Init` + `gpu_init` | `6.4 s` × 2 | `12.17 s` | **`20.61 s`**（`full_crs` `12.28 s`） | `11.8%` |
| **稳态 `CPU Eliminate`** | `2.46 s/轮` (`24.6 s`) | `8.22 s/轮` (**`148.0 s`**) | **`10.57 s/轮` (`137.4 s`)** | **`78.5%`** |
| 稳态 `full_crs` 采集 + `3.81 GB` H2D | `0.83 s/轮` | `0.90 s/轮` (`15.3 s`) | **`0.96 s/轮` (`11.6 s`)** | `6.6%` |
| 稳态 `BCJ::UpdateValues`（CPU 311 簇 × 192） | `42 ms/轮` | `40 ms/轮` (`0.72 s`) | **`42 ms/轮` (`0.55 s`)** | **`0.3%`** |
| 稳态 `GPU CG`（cuSPARSE 标量 CSR）+ `BackSub` | `1.68 s` | `4.49 s` | **`4.19 s`** | `2.4%` |
| `lin` 合计 / `lin` 外（`build`+`jac`+`res`+`J*dx`） | `47.7 s` / `7.4 s` | **`181.1 s` / `40.4 s`** | **`175.1 s` / `45.9 s`** | `100%` |

  - 关键结论：① `CPU Eliminate` 占 `lin` 的 `78.5%`，且 `jac + build + Ceres CPU 矩阵算子` 在 `公园` 形成 `287 s` Amdahl 地板；② 对称标量 CSR 造成 `3×` 显存与带宽浪费；③ CPU `BCJ::UpdateValues` 仅 `42 ms/轮`（`0.3%`），无需重写 CUDA，直接复用 `dependencies/ceres_explicit_schur_precond.hpp` 即可。

- **方案实现（原生纯 FP64 `gpu_ba`，替代全局大场景 Ceres BA 路径并清理历史混合精度死代码）**：
  - **共享先验单一事实源**：将 12 类仅相机 AutoDiff 先验抽入 [src/sfm/optimization_internal.h](../src/sfm/optimization_internal.h)，在 [src/sfm/gpu_ba.cpp](../src/sfm/gpu_ba.cpp) 中以轻量 CPU `GpuBaPriorSubproblem` 评估（按块跨度合并哈希表查询，并与 GPU 三桶消元异步重叠执行）。
  - **纯 FP64 三桶融合消元 + 上三角 Block-CSR `S_upper`**（[src/sfm/gpu_ba_cuda.cu](../src/sfm/gpu_ba_cuda.cu)）：GPU 位图构建 `S_upper`（`1.93 GB` vs Ceres `5.81 GB`），三桶核函数（`k <= 8`、`9..32`、`> 32`）融合 4 类含点观测（`Reprojection`、`ShutterReprojection`、`Depth<7/13>`、`PlaneCost`）、Huber/Cauchy IRLS、精确四元数切导数 `-2[rotated]×`、Jacobi 列缩放、热点相机块共享内存归约与 `3×3` 点消元，零 CPU 雅可比落盘。
  - **双路径纯 FP64 GPU 线性求解与零 `J` 回代**：
    - Path 1（`schur_cols <= 6000`）：`GPU_DENSE_SCHUR`（GPU 上三角解包 + 纯 FP64 `cusolverDnDpotrf/potrs`，连续 5 次无效步数值失败时从宿主未改初值重试 Path 2 并置 `cuda_fallback_iterative = true`）。
    - Path 2（`schur_cols > 6000`）：`GPU_ITERATIVE_SCHUR`（GPU 收集约 15–20 MB 簇/边界块 D2H → CPU `BorderedClusterJacobiCore` 数值更新 → 自定义 FP64 GPU 对称 Block-CSR SpMV + `cuSPARSE`/`cuBLAS` 预条件 CG，单轮 SpMV 提速 `~2×`）。
    - 零 `J` 存储 GPU 回代 + 精确代数 `model_cost_change`（对非精确 CG 同样精确至 `< 1e-10`），配合与 Ceres `TrustRegionMinimizer` 一致的外层 LM、ambient 四元数 `gradient_max_norm` 与二次插值 Armijo 边界线搜索。
  - **死代码清理与测试**：删除 [src/sfm/optimization.cpp](../src/sfm/optimization.cpp) 不可达的约 150 行 Ceres CUDA `DENSE_SCHUR` / 混合精度晋升块与废弃字段 `mixed_precision` / `mixed_precision_fallback`；新增 4 组覆盖 6D/12D 法方程 `< 1e-10` 差分、SpMV/Cholesky/BCJ-PCG/非精确回代、端到端收敛/越界投影/负深度拒步/Path 1→2 恢复与 68 图自动调度的单测，Dev（`-Tests` 2/2 CTest PASS）与 Delivery（`-Delivery` `gs_pre.exe`）均 `/W4` 零新增警告通过。

- **四实景 A/B 回归结果（隔离输出至 `work/<场景>-gpuba*`，完整保留基线目录；RTX 4090）**：

| 场景（图数 / 特性） | 方案 | `sfm` 6 次 BA / 阶段 | `align` 联合 BA / 阶段 | `shutter` `opt` / `polish` / 阶段 | 三阶段合计（加速） | 注册 / `sfm` 重投影 / 断缝 | `readout_s` (ms) / 留出 (px) / `polish` 平面 (mm) | `cleanup` 重投影 / 平面 / 断缝 |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- |
| **`涵洞`**（`832` / 6D Dense + 12D Iter） | 基线 | `61.04 s` / `98.67 s` | `11.74 s` / `47.76 s` | `28.91 s` / `30.96 s` / `74.53 s` | `220.96 s` | `832/832` / `0.998/2.526` / `0` | `-41.615, 41.619` / `0.815/2.268` / `6.34/21.48` | `0.734/1.810` / `6.17/20.45` / `0` |
| | **`gpu_ba`** | **`11.44 s` (`5.3×`)** / `47.38 s` | **`1.50 s` (`7.8×`)** / `17.52 s` | **`1.88 s` (`15.4×`) / `2.11 s` (`14.7×`) / `12.84 s`** | **`77.74 s` (`2.84×`)** | `832/832` / `0.998/2.525` / `0` | `-41.647, 41.651` / `0.818/2.284` / `6.34/21.47` | `0.734/1.810` / `6.17/20.45` / `0` |
| **`南非展会`**（`1,073` / 6D+12D Iter） | 基线 | `74.80 s` / `116.74 s` | `28.70 s` / `83.65 s` | `59.18 s` / `65.27 s` / `149.54 s` | `349.93 s` | `1073/1073` / `1.176/2.988` / `68` | `-39.948, 39.949` / `1.069/2.871` / `3.32/17.16` | `0.876/2.013` / `3.14/14.37` / `0` |
| | **`gpu_ba`** | **`28.23 s` (`2.6×`)** / `78.07 s` | **`2.37 s` (`12.1×`)** / `16.16 s` | **`3.14 s` (`18.8×`) / `3.38 s` (`19.3×`) / `17.31 s`** | **`111.54 s` (`3.14×`)** | `1073/1073` / `1.176/2.988` / `67` | `-39.921, 39.921` / **`1.065/2.858`** / `3.32/17.15` | `0.876/2.012` / `3.14/14.39` / `0` |
| **`日本`**（`2,035` / 弯曲 SLAM） | 基线 | `120.63 s` / `204.76 s` | `46.08 s` / `159.86 s` | `66.50 s` / `62.41 s` / `372.85 s` | `737.47 s` | `2035/2035` / `1.164/3.025` / `0` | `-36.422, 36.417` / `1.048/2.962` / `11.20/61.82` | `0.813/1.940` / `9.07/52.16` / `0` |
| | **`gpu_ba`** | **`36.76 s` (`3.3×`)** / `128.40 s` | **`5.66 s` (`8.1×`)** / `40.08 s` | **`7.14 s` (`9.3×`) / `4.52 s` (`13.8×`) / `58.95 s`** | **`227.43 s` (`3.24×`)** | `2035/2035` / `1.164/3.026` / `0` | `-36.448, 36.443` / `1.053/2.972` / `11.37/`**`61.59`** | `0.814/1.941` / `9.13/`**`51.59`** / `0` |
| **`公园`**（`4,308` / 最大室外 6.17M 观测） | 基线 | `459.54 s` / `660.37 s` | `75.43 s` / `269.95 s` | `203.50 s` / `203.35 s` / `505.95 s` | `1,436.27 s` | `4308/4308` / `1.113/2.995` / `0` | `24.830, -24.822` / `0.971/2.921` / `4.74/21.85` | `0.649/1.724` / `4.50/20.74` / `0` |
| | **`gpu_ba`** | **`37.58 s` (`12.2×`)** / `214.76 s` | **`6.62 s` (`11.4×`)** / `49.33 s` | **`9.87 s` (`20.6×`) / `9.62 s` (`21.1×`) / `60.78 s`** | **`324.87 s` (`4.42×`)** | `4308/4308` / `1.113/2.995` / `0` | **`24.830, -24.822`** / `0.971/2.922` / **`4.74/21.85`** | *(同上游 `shutter` 验收)* |

- **资源与结论**：
  - **速度**：`公园`（4,308 图）`sfm + align + shutter` 全部大 BA 总耗时由 **`941.8 s` 降至 `63.7 s`（`14.8×`）**，其中 12D `opt`/`polish` 分别提速 **`20.6×`** 与 **`21.1×`**，三阶段总墙钟由 **`23.9 min` 压至 `5.4 min`**（单景节省 `18.5 min`）；中大规模场景（`涵洞`/`南非展会`/`日本`）12D BA 提速 **`9.3×–19.3×`**，6D Path 1（`涵洞`）与 Path 2 均无任何数值回退。
  - **内存与显存**：`公园` `shutter` 主机峰值 RSS 由 **`17.29 GB` 降至 `4.51 GB`（`-12.8 GB` / `3.83×`）**，GPU `S_upper` 仅占 **`1,932 MB`**（较 Ceres 对称标量 CSR `5,810 MB` 省 `3.0×`）。
  - **精度与稳定性**：四场景均 100% 完整注册、`0` 严重断缝，重投影、LAS 点到平面距离与读出时间与纯 FP64 Ceres 基线高度一致（`公园` `readout` 差 `20 ns`、`polish` 平面中位/P90 差 `0.00 mm`，`日本` `cleanup` 平面 P90 反而改善 `0.57 mm`）。

## 53. Global SfM 米制周期混叠过滤（`FilterMetricAliasPairs`）与超高压变电站 `电力` 故障根治（2026-12-25）

- **故障现象与根因定位（`work/电力`，740 图，1.12 km 轨迹，3.31 m/帧大步长）**：
  - `电力` 在 §49 切至 Global SfM 后于 `align` 阶段报错拒绝：`LAS alignment rejected: ["Supported plane error exceeds delivery limits"]`（`las_support = 57.7%`、`plane_m = 101.1 / 171.8 mm`、`657/740` 注册）。
  - 根因并非原始数据问题（ENH 31 处回访 `|dz|` 中位仅 `2.13 cm`，ECEF→ENH 最大残差 `1.28 mm`，LAS 范围与导航完全吻合），而是超高压变电站的**双级周期性空间混叠（Spatial Aliasing）**击穿了无尺度几何验证与 Global SfM Stage 2：
    1. 一级周期 `~3.6–4.0 m`（瓷柱绝缘子 + 电气柜）贴近 `step=1`（`3.31 m`），导致 6 对相邻帧视觉平移反向 `167°–178°`；
    2. 二级周期 `~13.0–13.5 m`（东西整跨；南北 `~11.0–11.5 m`）精确命中 `same_step_4`（`13.2 m`）及外观回环（`<= 20 m`），全图 `1,458/3,517` 对可评估非相邻像对存在 `>= 5 m` 周期错位（含旋转误差 `0°`、平移方向误差 `< 4°`、正深度率 `89%` 乃至零相位 `< 2°` 视差的终极伪装像对）；
    3. 所有跨跨假匹配经无尺度 5 点法 + IMU 旋转检验全部进入 `clean_pairs` 与 `Tracks` 并查集，并在 `SolveGlobalPositions` Step 2b 中（因 `SampledTrack` 未剔除 DSU 粘连脏观测且 Pass 2 `body_disp_edges` 切至红降 `CauchyLoss`）撕断连续里程计链，将 `313.1 m` 轨迹沿 X 轴压扁折叠为 `264.5 m`（`align_median_m = 35.25 m`，单步瞬移 `20.37 m`，全局尺度畸变 `1.146×`），继而导致 Stage 6 剔除 83 帧并触发 `align` 拒绝。
- **第一性原理修复（[global_sfm.h](../src/sfm/global_sfm.h)、[global_sfm.cpp](../src/sfm/global_sfm.cpp)、[reconstruction.cpp](../src/sfm/reconstruction.cpp)、[unit_tests.cpp](../tests/unit_tests.cpp)）**：
  1. **Stage 1b `FilterMetricAliasPairs`**：抽出共享 `BuildMetricOdometryData`；在 ENH 导航 + 验真 IMU 锚定 Stage 1 旋转时，先以无回环载体系位移/静止/刚体 L-R 边求取去偏航弯曲骨架 `C_odom` 与跨镜头同步累积路程 `L_ab`（漂移包络 `δ_drift = min(5.0 m, 0.50 + 0.03·L_ab)`），依次执行：① 方向一致性检验（`d_odom > 2·δ_drift && angle >= 2°`）；② 由洁净短步长相邻边构建按源像对隔离的每特征近中景（`[0.3, 50] m`、`>= 2°` 视差）局部米制深度锚点；③ 对 `d_odom > δ_drift` 的像对联合执行**局部锚定基线尺度比**（`||λ·d_vis - B_odom|| > δ_drift + 0.25·d_odom` 且 `>= 75%` 一致超界）与**零相位 3D 垂直射线距离**（`d_perp > δ_drift + 0.25·dm·sin(θ_obs) + 0.04·||v||` 且 `>= 75%` 超界、中位 `> 1.25×`），同步清空被拒像对的 `clean_pair_mask` 与 `pairs` 内点，报告记入 `sfm.json` 的 `metric_alias_filter`。
  2. **Stage 2 Step 2b 脏观测隔离**：`SampledTrack` 初始化仅保留通过 `20°` 射线门限的 `good_obs`，阻止残留 DSU 粘连离群观测污染所有路径（Path 1/2/3）的 `GlobalRayCost`。
- **单测与实景端到端 A/B 验证（保留原 `work/电力` 与 `work/小场景` 不动，独立目录全流程至 `export` + `geosunpre check`）**：
  - `.\tools\windows\build.ps1 -Tests`（Dev Release，`/W4` 零新增警告）：CTest **2/2 `[PASS]`**（新增 `GlobalSfm_PeriodicSpatialAliasingAndNegativeControls` 覆盖 `13 m` 同向压缩/零相位 `step=4` 混叠 + 反向 `step=1` 100% 剔除，以及 `3.3 m` 弯曲 SLAM 闭环、`25 cm` 孤立 POS 跳变、`300 m` 真远景高塔与 `5 cm` 畸变双目 Rig 零误杀）；`.\tools\windows\build.ps1 -Delivery`（`gs_pre.exe`）编译 `/W4` 零新增警告（`-Delivery -Tests` 仅见既有交付模型索引校验项）。

| 场景与目录 | `maf` 剔除 (`dir+scale/checked`, 耗时) | `sfm` 耗时 / `gp_med` / `seams` | `align` `scale` / `las_sup` / `plane` (`med/p90`) | `shutter` `ro` (ms) / `polish` / `plane_after` (`med/p90`) | 最终注册 / 点数 / 重投影 (`med/p90`) / 导航 (`med/p90`) | `geosunpre check` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`电力`（原失败 `work/电力`）** | 无 | `58.1 s` / `35.25 m` / `2 (0.545 m)` | 拒收（`~1.146` / `57.7%` / `101.1/171.8 mm`） | 未到达 | `657/740`（`83` 丢帧）/ 失败 | — |
| **`电力`（v1 `work/电力-aliasfix`）** | `493+383 / 4985` (`115 ms`) | `48.6 s` / `0.456 m` / `1 (12.93 m)`* | `0.99957` / `96.75%` / `6.51/70.79 mm` | `[36.14, -36.14]` / `false` / `4.65/26.85 mm` | `740/740` / `272,774` / `0.699/2.108 px` / `5.93/8.08 cm` | `passed: true` |
| **`电力`（终版 `work/电力-aliasfix-v2`）** | **`493+409 / 4985` (`62 ms`)** | **`29.0 s` / `0.426 m` / `0 (0.000 m)`** | **`0.99958` / `96.65%` / `29.98/104.4 mm`** | **`[38.22, -38.23]` / `true` / `4.18/23.34 mm`** | **`740/740 (100%)`** / `268,655` / **`0.705/2.150 px`** / **`6.15/8.24 cm`** | **`passed: true`** (`215.6M` 深度 / `281.8M` 法向) |
| **`电力`（审查收口 `work/电力-aliasfix-v3`）** | **`493+397 / 4985` (`32.6 ms`, `1.9×`)** | `31.9 s` / `0.428 m` / **`0 (0.000 m)`** | **`0.99959` / `96.65%` / `28.28/102.39 mm`** | `[36.43, -36.43]` / `false` / `4.56/25.45 mm` | **`740/740 (100%)`** / **`273,406`** / **`0.701/2.115 px`** / **`6.02/8.34 cm`** | **`passed: true`** (`215.6M` 深度 / `282.0M` 法向) |
| **`小场景`（基线 `work/小场景`）** | 无 | `12.2 s` / `0.0296 m` / `0` | `1.00112` / `98.43%` / `4.57/19.03 mm` | `[-44.40, 44.39]` / `true` / `3.24/16.44 mm` | `296/296` / `122,436` / `0.735/1.815 px` / `4.24/4.98 cm` | `passed: true` |
| **`小场景`（终版 `work/小场景-aliasfix`）** | `26+52 / 3163` (`79 ms`) | **`10.9 s` / `0.0271 m` / `0`** | `1.00116` / **`98.44%` / `4.53/18.97 mm`** | `[-44.61, 44.60]` / `true` / **`3.22/16.27 mm`** | **`296/296`** / **`123,569`** / `0.735/1.816 px` / **`4.23/4.96 cm`** | **`passed: true`** |
| **`小场景`（审查收口 `work/小场景-aliasfix-v2`）** | **`26+49 / 3163` (`38.2 ms`, `2.1×`)** | `11.3 s` / `0.0275 m` / **`0`** | `1.00116` / **`98.45%` / `4.54/18.95 mm`** | `[-44.57, 44.56]` / `true` / **`3.22/16.33 mm`** | **`296/296`** / `123,476` / `0.735/1.817 px` / **`4.23/4.96 cm`** | **`passed: true`** (`180.8M` 深度 / `212.6M` 法向) |

  - **独立代码审查与收口**：Senior Code Reviewer 审查全量 diff（`0 Critical, 5 Important, 3 Minor`），已逐条修复：Pass 2 建锚补齐 `dt <= 5/10 s` 与 `step_rank == 1` 的 `d_odom <= 8.0 m` 上界；`cum_path` 隔离单步 POS 飞点并对非参考镜头超界段按本镜头路程外延；Pass 3 改为每条独立匹配至多 1 票（防 6 个双端锚定动态特征凑齐 12 票误杀）；补齐零射线、`active_rigs` 导航飞点与入口容器尺寸防御；`C_odom` 分量求解预分桶降为 $O(N)$、Pass 2 锚点改扁平索引池（`maf` 耗时在 `电力`/`小场景` 上均提速约 **`2×`**）；单测增补 Subtest 1b–1f（单镜 IMU、无操作前置、150 m POS 飞点、跨断档 `step_rank == 1`、8 特征单票防误杀及 Step 2b `good_obs` 脏观测隔离）与 2c–2d（`1.56 m` 非偏航渐进漂移 `delta_drift(L_ab)` 与非参考镜头越界外延），Dev (`-Tests` 2/2 PASS, `9.69 s`) 与 Delivery (`gs_pre.exe`) 均 `/W4` 零警告。
  - 注*：v1 仅漏过 1 条零相位周期像对 `(113, 121)`（`p50` 视差角 `1.05° < 2°`）；v2/v3 补齐 3D 垂直射线距离校验后 `sfm` 断缝彻底清零；v3 受益于独立匹配单票防误杀，SfM 直接保留 `738/740`（`shutter` 救回 2/2 达 `740/740`），最终重投影进一步收紧至 `0.701 / 2.115 px`、导航误差 `6.02 / 8.34 cm`（`polish` 仅因单帧 `00237-R` 单图 P90 `3.31 vs 3.17 px` 保守回退，基座卷帘平面已达 `4.56 / 25.45 mm`）；原 `278..282` 约 `50 cm` 相对导航偏移经 LAS 核验属真实局部 POS 漂移（`shutter` 对 LAS 近邻 `7.64 / 20.0 cm` 显著优于强拉回导航的 `11.39 / 41.7 cm`）。
  - **未验证项**：尚未对 `日本`、`南非展会`、`公园` 等其余大型实景单独重跑端到端回归（弯曲 SLAM / 非偏航漂移 / POS 跳变零误杀已由新增合成单测覆盖），也尚未将 `output/电力-aliasfix-v3` 送入下游 `GeosunSplat` 训练。

## 54. 上球面实心白柱半透根因修复：LAS 针孔回填、全分辨率天空边与单向天空边界精修（2026-12-25）

- **问题现象与根因定位（`output/电力-aliasfix-v2/output`）**：
  - 变电站门型架白色混凝土柱体下段（贴地 `Z=[1,5)`）实心正常（`opacity p50 = 0.90–0.94`），但上段背衬亮白天空的白色混凝土柱体（`Z=[9,13)`）呈半透明玻璃态（右腿 `p50 = 0.616`、`<0.7` 占比 `60.8%`，左腿 `p50 = 0.698`、`<0.7` 占比 `50.1%`）；紧邻其上的深色金属顶接头（`Z=[13,15)`）在相同掩码比例下反升回 `0.83–0.90`。
  - 经离线 4 视角评测与逐像素排查确认：**天空盒本身与下游 `GeosunSplat` `255` 实心屏障均正常**（原生 `255` 区域上球面 `alpha < 0.5` 仅 `0.27%–0.62%`），真正诱因是“白柱撞白天空”时 `|C_fg - C_sky| ≈ 0` 导致 `192`（无强制实心屏障）区在单向不透明度衰减下发生颜色-透明度简并，而**上游 `GeosunPre` 存在三处历史遗留根因将大量有 LAS 覆盖的实心白柱/白墙错误降级为 `192` 甚至啃成 `128` 天空**：
    1. **`BuildLasSolidGrid`（[supervision.cpp](../src/geometry/supervision.cpp)）**：要求 `3×3` 全 8 邻域无空洞后叠加 `5×5` 椭圆腐蚀，把每个 1-px LAS 扫描线针孔放大为约 `20×20` 全分辨率像素的 `192` 黄色波点（`电力 00254-R` 近景白柱与 `小场景 00064-R` 白墙均成波点海），并将中远距 `8–12 m` 窄混凝土柱左右各削 `3` 监督格（`~8.3` px/侧）；同时四象限单目桥接容差 `0.12*md` 对单尺度 `geometry-base` 近景偏移过严；
    2. **`FuseGeoSkyMask` 粗网格 `5×5` 天空膨胀（[supervision.cpp](../src/geometry/supervision.cpp)）**：在 `1018×1024` 监督网格上做 `Footprint-OR` 后叠加 `5×5` 椭圆膨胀，每侧额外吞掉约 `7–9` 全分辨率像素，把 `25–45` px 宽门型架柱体两侧大部分转为 `192`（`00067-L` 右腿 `25` px 宽仅剩 `8` px `255`）；
    3. **`RefineOutdoorSkyBoundary` SAM3 时代颜色高斯 `255 -> 128`（[static_masks_sky.cpp](../src/geometry/static_masks_sky.cpp) / [static_masks.cpp](../src/geometry/static_masks.cpp)）**：在偏天空阈值 `0.35` 与 `5×5` 腐蚀 `las_interior` 下，把受光照亮白柱边/逆光白构架/中庭白混凝土天窗梁误判为 `128` 天空（`电力` 全局 `37.3M` px `255 -> 128`），且合并入开放天空连通块的 LAS 实心白墙无法被 `comp.surface` 救回。
- **第一性原理上游修复（零改动 `GeosunSplat`，拒绝在 `192` 上打实心惩罚补丁；[supervision.h](../src/geometry/supervision.h)、[supervision.cpp](../src/geometry/supervision.cpp)、[static_masks_internal.h](../src/geometry/static_masks_internal.h)、[static_masks.cpp](../src/geometry/static_masks.cpp)、[static_masks_sky.cpp](../src/geometry/static_masks_sky.cpp)、[unit_tests.cpp](../tests/unit_tests.cpp)、[docs/supervision.md](supervision.md)）**：
  1. **`BuildLasSolidGrid`**：新增非级联纯 LAS 1-px 内部针孔深度一致回填（`>= 5/8` 邻域有效 + 左右与上下四向正交夹持 `(L&R)&&(U&D)` + 同一深度面 `d_max - d_min <= max(0.15*d_min, 0.25)`，严格不填平行导线/细桁架 1-px 空气缝、玻璃窗 L 角与 25% 稀疏网格）；将 `5×5` 椭圆腐蚀替换为按典型致密面元半径（`~1.5 cm`）自适应护边（`d < 0.015 * f_eff` 近距用 `3×3` 矩形腐蚀护住玻璃窗框，`d >= 0.015 * f_eff` 中远距保留 `las_cont` 1 监督格边界不吞窄柱）；四象限单目深度一致容差放宽至 `max(0.25*md, 0.20)`（仍严格拦截穿玻璃回波）。
  2. **`FuseGeoSkyMask`（`GeoSkyFusionVersion = 5`）**：移除粗监督网格 `5×5` 天空膨胀，改为 O(1)/像素可分离全分辨率紧致天空边掩码 `BuildFullResSkyRimMask`（半径 `clamp(round(3.5 * max(W,H) / 3600), 1, 4)`，`2816–3599` 分辨率下精确 `3` px、`3600` 下 `4` px，保证 `resize_factor=2` 训练至少留存 `1` px 纯 `192` 抗锯齿过渡带而不削薄柱体）。
  3. **`static_masks` 与 `RefineOutdoorSkyBoundary`（`sky_edge_mode = "rescue_static_and_canopy_pores_v2"`）**：单字节位掩码 `las_sky_guard`（原始 `LasGuardValid = 0x01` + 经同口径 1-px 内部针孔回填、`3×3` 深度连续再经 `3×3` 腐蚀的内芯 `LasGuardInterior = 0x02`，零额外内存）；`Apply`（`RescueLasInteriorSky`）对落入开放天空连通块但被 `LasGuardInterior` 实证的 `128` 像素直接救回 `255`；边缘 GuidedFilter 改为**单向 `128 -> 255` 抢救**（继续救回细暗电线/桁架，绝不以颜色高斯啃食 `255` 白柱，且不以 1-px 原始 LAS 锚定 `p0=0` 防止在平白天空区外扩光晕）；`RefineCanopyPores` 覆盖 `sky_canopy \ sky_roi` 并受原始 `LasGuardValid == 0` 保护。
- **单测、实景掩码与下游 `GeosunSplat` 端到端 A/B 验收（基线 `*-aliasfix-v2` 全量只读保留，新结果隔离输出至 `*-solidfix-v2`）**：
  - **编译与单测**：Dev Release（`-Tests`）与 Delivery（`-Delivery` `gs_pre.exe`）均 `/W4` 零新增警告；CTest **2/2 `[PASS]`**（新增 `Supervision_LasSolidPinholeMidRangeAndFullResSkyRim` 与 `StaticMasks_SkyBoundaryProtectsWhitePillarsAndRescuesWires`，覆盖 1-px 针孔、中远距窄柱、19% 单目漂移、全分辨率天空边、白柱零啃食、细线抢救、树冠孔洞 LAS 保护与平白天无光晕回归）。
  - **实景掩码对比（`export` + `geosunpre check` 均 `passed: true`）**：
    - `电力-solidfix-v2`（740 图）：`edge_to_sky` `37.28M -> 0.126M`、`edge_to_static` `35.12M -> 43.84M`、`cleared` `5.15M -> 11.23M`、`solid_keep` `1.905B -> 2.097B`、`depth_pixels` `215.65M -> 219.11M`；`00067-L` 门型架腿宽（`y=800`）实心 `255` 由 `22/23/11/8 px` 增至 **`35/40/20/19 px`（`1.6×–2.4×`）** 且每侧精确保留 `3 px` `192` 过渡带，`00256-R`/`00249-R` 逆光白柱不再被啃成天空。
    - `小场景-solidfix-v2`（296 图）：`edge_to_sky` `961k -> 0`、`edge_to_static` `97.6k -> 69.3k`、`solid_keep` `1.483B -> 1.587B`；`00064-R` 曲面白色中庭墙波点基本清零，`00044-R` 右侧整排玻璃窗与中央树冠保持 `192` 零泄漏，且屋顶过曝白女儿墙（实测 LAS `15.7 m`）被 `LasGuardInterior` 准确救回。
  - **下游 `GeosunSplat` A/B 训练验收（`output/电力-solidfix-v2/output`，`36,000` 步全默认同配置，`10m46s`，基线 `output/电力-aliasfix-v2/output`）**：

| 指标（`电力` 同配置 36k 步，基线掩码同口径 4 视角评测 `00065/00067/00068-L, 00067-R`） | `aliasfix-v2`（基线） | `solidfix-v2`（上游根因修复后） | 变化 |
| --- | ---: | ---: | ---: |
| 左门型架上段白柱 `(-51,-62) Z=[9,13)` 不透明度 `p50` / `<0.7` / `>=0.9`（splats） | `0.698` / `50.1%` / `26.2%` (`1,701`) | **`0.894` / `28.4%` / `48.9%` (`2,380`)** | **`+0.196` / `-21.7 pp` / `+22.7 pp`** |
| 右门型架上段白柱 `(-65,-62) Z=[9,13)` 不透明度 `p50` / `<0.5` / `<0.7` / `>=0.9` | `0.616` / `32.1%` / `60.8%` / `17.6%` | **`0.894` / `12.8%` / `26.8%` / `48.9%`** | **`+0.278` / `-19.3 pp` / `-34.0 pp` / `+31.3 pp`** |
| 顶部横梁 `Z=[13,15)` splats / `p50` / `>=0.9` | `1,674` / `0.871` / `44.9%` | **`3,641` (`2.2×`) / `0.925` / `55.1%`** | **`+0.054` / `+10.2 pp`** |
| FG on black（`255+192`）上球面 `a<0.5` / `a<0.9` / `depth_absrel` / `PSNR` | `21.49%` / `37.62%` / `0.0679` / `15.04` | **`16.83%` / `29.03%` / `0.0370` / `15.15`** | **`-4.66 pp` / `-8.59 pp` / `-45.5%` / `+0.10 dB`** |
| FG on black（原生 `255`）上球面 `a<0.5` / `a<0.9` / `SSIM` | `0.42%` / `3.41%` / `0.6039` | **`0.27%` / `1.42%` / `0.6131`** | **`-36%` / `-58%` / `+0.0092`** |
| WithBG（`255+192`）`SSIM` / `depth_absrel`（天空穿透污染） | `0.6945` / `1.4270` | **`0.7097` / `0.8524`** | **`+0.0151` / `-40.3%`** |
| 4 视角新救回 `->255` 像素透天率（`rbg-rfg > 0.20`） | `16.41%–18.60%` | **`8.14%–8.91%`** | **透天率减半** |
| 训练期 `BilateralGrid drift` / EMA loss `p95` | `0.1474` / `0.3038` | **`0.1060` / `0.2992`** | **`-28%` / `-0.0046`** |

  - 视觉放大对比（`work/debug-skybox-pillars/ab_compare/`）确认：门型架上段双白柱从毛糙半透恢复为平滑实心不透明混凝土，顶部绝缘子跳线与 `00067-R` 高压导线完整度同步明显提升，且无天空盒白边晕染；未改动 `GeosunSplat`。
  - **独立代码审查与收口**：Senior Code Reviewer 审查全量 diff（`0 Critical, 4 Important, 5 Minor`），已全部闭环修复：① `BuildLasSolidGrid` 针孔回填收紧为四向正交夹持 `(has_lr && has_ud)`，彻底杜绝平行双导线/2-px 细桁架间 1-px 空气缝级联为 `255`；② `BuildLasSkyGuard` 为 `LasGuardInterior` 补齐同口径 1-px 针孔回填（`LasGuardValid` 保持原始 LAS 不变），避免过曝白墙出现 `5×5` 格天空洞；③ 同步修正 `docs/output.md`（`version = 5` 与新掩码契约）、`docs/cache.md`、`BuildFullResSkyRimMask` `INT_MAX` 夹紧与无天行早退及行尾规范；④ 单元测试增补平行双线/2-px 桁架空气缝、`BuildLasSkyGuard` 1-px 针孔、`RescueLasInteriorSky`、`sky_outer \ sky_roi` 边沿树冠孔洞以及 `2240×320` 半分辨率（`use_half == true`）生产路径全覆盖，Dev（`-Tests` 2/2 PASS）与 Delivery（`-Delivery` `gs_pre.exe`）均 `/W4` 零新增警告。
  - **未验证项**：`小场景-solidfix-v2` 已完成 `export`、`check` 与掩码视觉验收，尚未单独跑下游 `GeosunSplat` 全程训练；另有首次调试中间目录 `work/*-solidfix` 与 `output/*-solidfix` 及诊断图目录 `work/debug-skybox-pillars/` 留在本地供复核。

## 55. 全量 15 场景端到端回归（`GeosunPre 7ddc3ca` + `GeosunSplat 44ee72d28` + OSGB，2026-12-26）

- **回归范围与配置**（开发态 Release，RTX 4090 24 GB / 32 GB RAM / 44.9 GB 提交上限；总耗时 **`6h 58m`**，总占盘 `109.38 GB`，D 盘剩余 `312.26 GB`）：
  - **覆盖全部 15 个六项输入齐全实景（16,717 图）**：`室内` → `公园` 按图数从小到大串行推进；`d:\Data\装修`（500 图）因缺失必需输入 `1126_pos_ENH.txt` 跳过并登记。
  - **四阶段链路**：① `geosunpre run`（默认生产模式，成功删 `.work`、失败保 `.work`，Spirula `geometry-base` + `masks-small` 模型）→ ② `geosunpre check` → ③ `GeosunSplat --headless`（默认 `scene_policy` 全训练集、无 `--eval`、`--output-name model --export ply,sog --seed 42`）→ ④ `GeosunSplat mesh`（`--model splat/model.ply --format osgb --quality balanced`）。
  - **全部成果与脚本保留**：[work/regression-20261226/summary.md](../work/regression-20261226/summary.md) / [summary.json](../work/regression-20261226/summary.json) / [run_regression.ps1](../work/regression-20261226/run_regression.ps1)（各景均留存 `pre/`、`splat/`、`osgb/` 与完整 `logs/`）。

- **全量 15 场景端到端实测结果**：
  - **`GeosunPre` + `check`**：**`15/15` 全通过**，`16,717 / 16,717 (100.0%)` 全图注册，`visual_seams.severe_seams = 0`（15/15），卷帘 `shutter.used = true`（15/15），`LasDriftWarp` 精准仅在 2 个弯曲 SLAM 场景（`厦门室内`、`日本`）自动启用；`友好医院` 与 `电力` 的 `cleanup` 按保守门控安全回退至 `shutter` 模型。
  - **`GeosunSplat` 全训练集（PLY + SOG）**：**`15/15` 全通过**，全场景 `ModelHealth` `nan = 0`、`aspect p95 = 39.9–40.0`、零训练报错与零 OOM（覆盖至 103k 步 / `23.96M` 高斯）。
  - **`GeosunSplat mesh`（OSGB `balanced`）**：**`13/15` 通过**（涵盖最高 `11.35M` 面 / `1,333` 节点 / `2.22 GB` 的 `树林` 与 `41.8M` 采样的 `电力`），**`2/15` 失败**（`日本` 与 `公园` 均在 `extracting` 阶段 64 块 `Delaunay3d` 触发宿主机 32 GB 内存 OOM）。

| # | 场景（图数） | `Pre` 耗时 / 注册 / 重投影 (`med/p90`) | `Pre` 平面 (`med/p90`) / `warp` / 体积 | `Splat` 耗时 / 步数 / 高斯数 (`PLY / SOG`) | `OSGB` 状态与耗时 / 采样与分块 | `OSGB` 面数 / 节点 / 图集 / 体积 | 总耗时 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | ---: |
| 1 | **`室内`** (`276`) | `01:53` / `276/276` / `0.956/2.136 px` | `4.37/25.00 mm` / `F` / `1.24 GB` | `03:20` / `20k` / `1.90M` (`123/22 MB`) | **PASS** `00:22` (`5.8M` / `1b`) | `489,883` / `56` / `56` / `70.8 MB` | `05:36` |
| 2 | **`小场景`** (`296`) | `03:12` / `296/296` / `0.735/1.817 px` | `3.00/13.06 mm` / `F` / `1.36 GB` | `04:26` / `21k` / `3.61M` (`234/42 MB`) | **PASS** `01:05` (`11.7M` / `1b`) | `1,450,287` / `170` / `176` / `196.4 MB` | `08:44` |
| 3 | **`篮球场`** (`536`) | `05:54` / `536/536` / `0.607/1.627 px` | `2.74/14.31 mm` / `F` / `3.50 GB` | `07:28` / `30k` / `6.36M` (`412/74 MB`) | **PASS** `08:30` (`29.7M` / `16b`) | `8,962,776` / `984` / `1,130` / `1,604 MB` | `21:53` |
| 4 | **`生产车间`** (`560`) | `05:18` / `560/560` / `0.825/1.960 px` | `3.66/21.11 mm` / `F` / `2.50 GB` | `04:53` / `30k` / `2.90M` (`188/32 MB`) | **PASS** `00:56` (`7.5M` / `1b`) | `571,319` / `68` / `69` / `88.5 MB` | `11:09` |
| 5 | **`厦门室外`** (`566`) | `06:31` / `566/566` / `0.673/1.777 px` | `3.96/18.84 mm` / `F` / `3.06 GB` | `07:05` / `31k` / `6.76M` (`439/77 MB`) | **PASS** `07:16` (`30.0M` / `16b`) | `8,204,652` / `756` / `847` / `1,334 MB` | `20:55` |
| 6 | **`展厅`** (`588`) | `05:05` / `588/588` / `0.842/2.013 px` | `4.02/15.46 mm` / `F` / `2.61 GB` | `06:06` / `31k` / `4.00M` (`259/45 MB`) | **PASS** `01:15` (`11.5M` / `1b`) | `1,481,686` / `140` / `147` / `212.4 MB` | `12:28` |
| 7 | **`友好医院`** (`594`) | `05:39` / `594/594` / `1.156/3.179 px` | `5.05/28.76 mm` / `F` / `2.13 GB` | `06:12` / `31k` / `2.90M` (`188/34 MB`) | **PASS** `00:59` (`10.1M` / `1b`) | `844,595` / `108` / `112` / `117.8 MB` | `12:51` |
| 8 | **`树林`** (`635`) | `07:32` / `635/635` / `0.757/1.831 px` | `13.28/43.01 mm` / `F` / `5.54 GB` | `09:36` / `33k` / `7.57M` (`491/87 MB`) | **PASS** `11:11` (`34.5M` / `16b`) | `11,351,408` / `1,333` / `1,472` / `2,223 MB` | `28:21` |
| 9 | **`电力`** (`740`) | `08:19` / `740/740` / `0.701/2.115 px` | `4.94/28.98 mm` / `F` / `3.99 GB` | `10:42` / `36k` / `8.90M` (`577/97 MB`) | **PASS** `11:43` (`41.8M` / `16b`) | `8,956,897` / `925` / `986` / `1,505 MB` | `30:46` |
| 10 | **`涵洞`** (`832`) | `07:34` / `832/832` / `0.734/1.809 px` | `6.16/20.48 mm` / `F` / `3.37 GB` | `07:18` / `38k` / `4.11M` (`266/46 MB`) | **PASS** `01:50` (`12.3M` / `1b`) | `1,956,985` / `176` / `197` / `362.4 MB` | `16:44` |
| 11 | **`厦门室内`** (`878`) | `12:37` / `878/878` / `1.011/2.232 px` | `7.25/40.09 mm` / `T` / `3.66 GB` | `07:03` / `40k` / `2.98M` (`193/35 MB`) | **PASS** `01:09` (`9.3M` / `1b`) | `1,205,100` / `116` / `134` / `201.2 MB` | `20:52` |
| 12 | **`南非展会`** (`1,073`) | `09:55` / `1073/1073` / `0.887/2.030 px` | `3.11/14.07 mm` / `F` / `6.07 GB` | `11:30` / `45k` / `10.00M` (`649/113 MB`) | **PASS** `06:01` (`29.8M` / `16b`) | `3,954,867` / `291` / `322` / `467.7 MB` | `27:29` |
| 13 | **`古建筑`** (`1,438`) | `15:24` / `1438/1438` / `0.734/1.818 px` | `4.58/21.31 mm` / `F` / `7.29 GB` | `13:07` / `53k` / `7.70M` (`499/88 MB`) | **PASS** `06:30` (`32.4M` / `16b`) | `3,824,794` / `392` / `402` / `523.6 MB` | `35:06` |
| 14 | **`日本`** (`2,035`) | `23:24` / `2035/2035` / `0.807/1.936 px` | `8.74/51.51 mm` / `T` / `15.25 GB` | `27:34` / `66k` / `23.96M` (`1554/274 MB`) | **FAIL** `10:43` (`100.1M` / `64b`, blk 59 OOM) | — | `1:01:48` |
| 15 | **`公园`** (`4,308`) | `48:27` / `4308/4308` / `0.647/1.722 px` | `4.54/20.76 mm` / `F` / `30.10 GB` | `40:34` / `103k` / `23.84M` (`1546/270 MB`) | **FAIL** `13:32` (`110.6M` / `64b`, blk 54 OOM) | — | `1:42:48` |

- **2 例 OSGB 失败根因定位（`GeosunSplat` `delaunay_surface.cpp` 32 GB 宿主机 OOM）**：
  - `日本`（`23.96M` 高斯 → `100.1M` 自适应采样、`auto voxel_size=0.0150 m`）在第 59/64 块抛出 `std::bad_alloc`（`mesh_runner.cpp:294`，原 OOM 日志已归档为 [日本/logs/osgb.oom_baseline.log](../work/regression-20261226/日本/logs/osgb.oom_baseline.log)）；`公园`（`23.84M` 高斯 → `110.6M` 自适应采样、`auto voxel_size=0.0327 m`）在第 54/64 块抛出 `Out of memory during Geogram Delaunay3d triangulation`（`mesh_runner.cpp:262`，原 OOM 日志已归档为 [公园/logs/osgb.oom_baseline.log](../work/regression-20261226/公园/logs/osgb.oom_baseline.log)）。
  - 直接诱因系 `GeosunSplat/src/mesh/extraction/delaunay_surface.cpp:837,1021-1023` 在 64 块循环中跨块持续累积基于节点的 `std::unordered_set<CanonicalTet> unique_tets`（亿级采样下跨面四面体可达 1–2 亿条，单该容器即可占 10–15+ GB），叠加 110M 采样点数组（`~4.4 GB`）及块内 halo 扩至 `4×–8×`（`公园` 达 `8.042 m`、`9.64M` 输入点 / `63.87M` 四面体）时 Geogram 峰值内存，突破 32 GB 物理内存与 44.9 GB Windows 提交上限。
  - **待跟进项**：① `delaunay_surface.cpp` 内存峰值修复与 `日本`/`公园` OSGB 复跑已在 **§56** 完成闭环（全量 **15/15** 通过）；② 本次回归未执行人工目视抽检与 2D 定量评测（按要求全训练集无 `--eval`）。

## 56. 超大场景 OSGB 32 GB 宿主机 OOM 根因修复：流式分批 MarchingTets + 1-ring 锁边预简化（`GeosunSplat 1e923a18c`，2026-12-26）

- **问题与根因（承 §55）**：
  - §55 回归中 `日本`（`23.96M` 高斯 / `100.10M` 自适应采样）与 `公园`（`23.84M` 高斯 / `110.64M` 采样）在 64 块 KD-Delaunay 中分别于第 59/64 块与第 54/64 块触发 32 GB 物理内存 / 44.9 GB 提交上限 OOM。
  - 深层根因有三：① `delaunay_surface.cpp` 跨块累积基于堆节点的 `std::unordered_set<CanonicalTet> unique_tets`（`~295M` 跨面四面体单容器即占 `14–18+ GB`）；② 即使移除 `unique_tets`，直接物化 `~385M` 原始三角面与 `~194M` 割边做全局二分与 Stage 2 简化仍会超出 32 GB 宿主机内存；③ 采样后未及时释放 `h_means/h_scales/h_quats/h_opacities`（`~1.05 GB`）、每块额外保留 `owned_all_tets`（`~184 MB`）、`valid_tets` 重复拷贝、`double` 二分数组（`25 B/edge`）以及 HLOD / UV 展开后未及时释放前置全量网格均抬高内存水位。
- **方案 A 架构改动（`d:\Dev\GeosunSplat`，7 文件，无参数降质或采样硬截断）**：
  1. **严格半开 KD 划分消除 `unique_tets`（`src/mesh/extraction/delaunay_surface.hpp/.cpp`）**：归属判定前对 `ct.v[0..3]` 升序排序以保证浮点质心位级确定，半开 KD 盒构成 $\mathbb{R}^3$ 严格不重不漏划分，彻底删除 KD 与网格分块两条路径的 `unique_tets`；并行扫描接触跨面顶点的四面体计算 `local2`，消除 `owned_all_tets`；原地压缩 `batch_tets`、`CutEdgeTable` 按 `2/3 * tets` 预估容量、二分状态由 `double` 压缩至 `float`（`8 B/edge`，按需现算 `t_init`/`lo_solid`）。
  2. **有界内存流式分批提取 + 1-ring 锁边 QEM 预简化（`src/mesh/extraction/delaunay_surface.cpp`、`src/mesh/geometry/mesh_simplify.hpp/.cpp`）**：新增 `default_stream_flush_tets()` 按当前可用物理内存的 `20%`（按 `160 B/crossing_tet`，夹紧 `[8M, 35M]`）自动推导批次阈值（32 GB 机实测 `~18.7M–22.0M` tets/批）；达到阈值即触发 `flush_crossing_batch` 执行本批 MarchingTets + GPU 二分，经 `tbb::parallel_sort` 识别批次边界/非流形边并锁定 **ring-0 + ring-1** 顶点（防止锯齿状 KD 缝处内点塌缩跨越边界产生裂纹），调用新增 `simplify_mesh_absolute_error_indexed`（容差 `0.75 * max_world_err`，保留原顶点坐标与调用方锁点，不删小连通块）将原始面压减约 `5–6×` 后，按全局采样割边 `uint64_t` 键精确焊接跨批 seam 顶点入总网格并立刻释放批缓存。
  3. **全链路及时释放大宿主缓冲（`src/mesh/extraction/adaptive_extractor.cpp`、`src/mesh/mesh_pipeline.cpp`）**：采样完成后立刻清空 `h_means/h_scales/h_quats/h_opacities`、`accumulate_and_combine_occupancy` 改直读 `const float*` 消除 `q_xyz` 拷贝、HLOD 构建后立刻释放原始 `mesh`、UV 展开后释放各节点旧 `tree.nodes[ni].mesh`。
- **单测与实景 A/B + 15/15 全回归闭环验证（`scripts\build-windows-release.cmd test`：`/W4` 零新增警告，CTest `299/299` 100% PASS；基线 `树林/osgb` 与 `日本`/`公园` 原 OOM 日志 `osgb.oom_baseline.log` 均完整保留）**：
  - **新增单测（`tests/test_mesh_geometry.cpp`）**：`MeshSimplifyTest.AbsoluteErrorIndexedHonorsCallerLocksAndPreservesWatertightness` 与 `DelaunaySurfaceTest.StreamingBatchSimplifyIsWatertightAndMatchesGlobal`（覆盖 KD 无 `unique_tets` 与全局严格一致、`bisect_iters=0` 面积误差 `<2%` 且开放边为 `0`、`bisect_iters=1` 预简化与全局抛光前后均 `0` 开放边）。
  - **实景对照与大场景复跑结果**（RTX 4090 / 32 GB RAM，实时采样 `WorkingSet64` 与 `PagedMemorySize64` 峰值；[work/regression-20261226/summary.md](../work/regression-20261226/summary.md) 已刷新为 **15/15 全部通过**，D 盘剩余 `300.79 GB`）：

| 场景（目录 / 采样与跨面四面体） | 流式批次 / 原始面 → 批后 → Stage 2 | Delaunay+MT / Stage 2 / 烘焙耗时 | OSGB 总耗时（管线） | 宿主机峰值内存 (`WS / Commit`) | 最终 OSGB（面数 / 节点 / 图集 / 文件 / 体积） | 相对基线变化 |
| --- | :---: | :---: | ---: | :---: | :---: | --- |
| **`树林` 基线**（`树林/osgb`，`34.50M` pts / `101.32M` tets） | 单批 / `131.92M` → `11.68M` | `262.9 s` / `138.2 s` / `155.6 s` | `11:11` (`668.7 s`) | 未采样（历史 OOM 边缘） | `11,351,408` / `1,333` / `1,472` / `1,334f` / `2,222.8 MB` | 基线（`cleanup`: `degen 1, dup 284k, nm 415k, holes 155k`） |
| **`树林-AB` 修复后**（`_ab_tree_osgb/osgb`，`34.50M` pts / `101.32M` tets） | `4` 批 / `131.92M` → `24.41M` → `10.82M` | **`118.4 s` / `13.5 s` / `124.0 s`** | **`05:19` (`316.4 s`)** | **`5.79 / 10.40 GB`** | `10,581,301` / `1,191` / `1,328` / `1,192f` / `2,140.2 MB` | **提速 `2.11×`**（Stage 2 **`10.3×`**）；`degen 0, dup -28%, nm -19%, holes -14%` |
| **`日本` 修复后**（`日本/osgb`，`100.10M` pts / `295.63M` tets） | `14` 批 / `385.47M` → `62.77M` → `22.78M` | `732.9 s` / `37.4 s` / `387.9 s` | **`22:56` (`1370.8 s`)** | **`11.25 / 20.04 GB`** | **`23,614,676` / `2,214` / `2,452` / `2,215f` / `4,666.3 MB`** | **OOM → PASS**（`6` tiles，`777,704` 批缝顶点零裂缝焊接） |
| **`公园` 修复后**（`公园/osgb`，`110.64M` pts / `294.20M` tets） | `14` 批 / `385.13M` → `69.55M` → `26.77M` | `1237.8 s` / `39.4 s` / `680.1 s` | **`38:30` (`2300.1 s`)** | **`11.19 / 20.58 GB`** | **`27,306,662` / `2,551` / `2,770` / `2,552f` / `4,903.9 MB`** | **OOM → PASS**（`11` tiles，`450,342` 批缝顶点零裂缝焊接） |

- **独立代码审查与收口**：Senior Code Reviewer 审查全量 diff（`0 Critical, 5 Important, 8 Minor`），已全部核验并修复闭环：① 移除 `flush_crossing_batch` 仅日志形参 `batch_idx_for_log` 并为日志累加变量补齐 `[[maybe_unused]]` 与 `#include <memory>`，实测 OEM 交付态 `windows-delivery`（`gs_train.exe`，`GSPLAT_DELIVERY_MODE=ON`）`/W4` 零新增警告且 `--version` 冒烟通过；② `simplify_mesh_absolute_error_indexed` 补齐顶点有限性、面索引越界校验与 `&out_faces == &mesh.faces` 别名保护；③ `report(...)` 强制单调并将 KD 循环收在 `0.10..0.78`、批刷新前推送进度、后置二分统一 `0.82..0.96`，修复单批 KD 场景进度回跳（90%→80%）；④ 在 `crossing_tets.insert` 前立即 `del.reset()` 与扩 halo 时清空局部缓存、`result.mesh.faces` 改 `1.5×` 几何扩容避免 $O(B^2)$ 拷贝、Stage 6b 前释放 `reusable_view_sel`、批预简化前补齐取消检查；⑤ 抽取 `resolve_simplify_world_error` 单一来源（`mesh_settings.hpp`）并规范日志格式；⑥ 增补 `MeshSimplifyTest.AbsoluteErrorIndexedValidationAndSmallMeshLocks` 与 `DelaunaySurfaceTest.StreamingBatchSimplifyWithBridgeCappingPreservesSeamWelding`（覆盖 `batch_capped > 0` 下的 `compact_mesh_vertices_only(..., &vert_edge_keys)`、单/多批进度单调性与 `bisect_iters=1` 半径/面积校验），`scripts\build-windows-release.cmd test` 全量 CTest **`301 / 301`（100%）PASS**（`41.82 s`）。
- **结论与未验证项**：
  - 方案 A 将 24M 高斯 / 亿级采样超大场景的 OSGB 宿主峰值工作集压稳在 **`~11.2 GB`**（提交峰值 **`~20.0–20.6 GB`**），在 32 GB 宿主机下留出 >11 GB 物理余量与 >24 GB 提交余量；同时在中大型场景（`树林`）上因消除 `unique_tets` 堆节点与全局超大规模简化开销获得 **`2.11×`** 端到端提速，原始跨面四面体数与基线吻合度达 `99.9999%`，且拓扑清理重复面/非流形/补洞数量均低于基线。
  - **未验证项**：尚未在桌面 GUI / OSGB 浏览端人工目视抽检 `树林-AB`、`日本` 与 `公园` 导出的 `.osgb` 网格细节与接缝。

## 57. 全仓库健康度审查、四批次系统修复与 5 场景实景回归（`GeosunPre`，基准 `7ddc3ca` / `a76dce0`，2026-12-26）

- **审查维度与四批次整改概览**（跨核心管线、几何/SfM/对齐、CUDA/TensorRT、OEM 交付与打包、C++ SDK、单测与文档 7 大维度，与 `GeosunSplat` 逐项核对外部契约）：
  1. **Batch 1（P0 确定性缺陷与 I/O / SDK 健壮性）**：修复 `DeliveryScratchCleanup` 锁顺序与 `.pending` 检测（`src/app/pipeline.cpp`）、SDK 作业锁与生命周期并发缺陷（`sdk/src/geosun_sdk.cpp`）、libjpeg/libpng RAII 异常安全与 `CheckBundle` 缺失校验（`src/io/crop.cpp`、`src/io/scene.cpp`、`src/io/las.cpp`、`src/export/bundle_export.cpp`）及交付态 `index.dat` 单测门禁。
  2. **Batch 2（核心算法与 CUDA/TensorRT P1 修复）**：修复单目几何过滤、天空边缘保护、光度拟合边界、动态 LAS 过滤跨帧/同步口径、对齐与全局 SfM 数值稳健性、卷帘快门/双目救援/引导匹配及 CUDA 核（`monocular.cpp`、`static_masks_sky.cpp`、`photometric.cpp`、`dynamic_las_filter.cpp`、`alignment.cpp`、`global_sfm.cpp`、`shutter.cpp`、`rig_rescue.cpp`、`guided.cpp`、`supervision_cuda.cu`、`preprocessing_cuda.cu`、`inference_trt.cpp`、`gpu_ba_cuda.cu`、`keypoints_cuda.cu`）。
  3. **Batch 3（OEM 交付合规、反读校验与文档对齐）**：`CheckSupervisionBundle` 补齐无 sidecar 的 `.gs/c1..c2`、无条件 cropbox 与卷帘边界校验以及裁剪全局快门 `quality.json` 重算；新增 Win32 `VERSIONINFO` `2.0.0`（`cmake/version.rc.in`）与交付态 MSVC `/experimental:deterministic /pathmap:` 彻底剥离 `ceres-src` 等开发路径泄露；`package.ps1` / `tools/windows/package-sdk.ps1` 增加 ASCII + UTF-16LE 二进制脱敏门禁、`ProductVersion` 核验、`runtime/` SHA256 清单与 clean-tree 门禁；同步修正 10 处文档漂移（`README.md`、`docs/{output,cache,models,deployment}.md`、`sdk/README.md`）及模型准备脚本健壮性（`tools/models/prepare.py`、`tools/windows/prepare-models.ps1`）。
  4. **Batch 4（P2/P3 边界收口、单测模块化与 SDK 真实子进程 E2E）**：补齐 `cache.cpp` v1 头校验、`las.cpp` `.voxel-work` RAII 守卫、`LasDriftWarp` 稠密网格快速路径误差控制、多项数值/退化分支保护并清理死代码；将单体 14.5k 行 `tests/unit_tests.cpp` 拆分为 `tests/test_{common.h,main.cpp,core_io.cpp,geometry_supervision.cpp,sfm_alignment.cpp,gpu_ba_and_regressions.cpp}`（支持 `--list` / `--filter`，全部临时目录迁移 `TempDirGuard`，共 `107` 项单测）；新增 `sdk/tests/mock_worker.cpp` 与 8 项真实子进程 E2E SDK 测试（含跨实例互斥锁与非法 UTF-8 校验）。

- **5 场景实景回归对比**（输出完整留存于 `work/review-regression-20261226/<场景>/`，对照 §55 基线 `work/regression-20261226/` `v1.2.4-69-g7ddc3ca`；均执行 `geosunpre run --debug` + `geosunpre check`，总耗时 `22m 06s`，**5/5 100% 全图注册且 `check` 零错通过**）：

| 场景（图数 / 特性） | 注册 / 三维点 | 重投影 (`med/p90 px`) | 平面 (`med/p90 mm`) | 卷帘轴 / val (`px`) | 光度 holdout (`EV`) | `dyn_sync` 检出变化 | 监督深度像素 / `ply` 点数 | 耗时（相对基线） |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **`室内`**（`276` / 室内、同步、rows） | `276/276` / `76,645` (`+0`) | `0.9560 / 2.1359` | `4.93 / 23.62` | `rows` / `1.1305` | `T` / `0.0758` (`+0.0000`) | `264,357 → 283,701` (`+7.32%`) | `181.79M` / `968,151` (`-146`) | `109.9 s` (`111.4 s`) |
| **`小场景`**（`296` / 室外天空、异步、rows） | `296/296` / `123,474` (`-2`) | `0.7352 / 1.8168` | `4.54 / 18.95` | `rows` / `0.9279` | `T` / `0.0453` (`-0.0001`) | `16,296 → 26,673` (`+63.68%`) | `181.07M` (`-0.09%`) / `1,901,404` (`-160`) | `125.3 s` (`190.6 s`) |
| **`篮球场`**（`536` / 室外导线、同步、cols） | `536/536` / `133,312` (`+0`) | `0.6068 / 1.6272` | `3.99 / 19.47` | `cols` / `0.7869` | `T` / `0.0707` (`-0.0011`) | `132,131 → 174,534` (`+32.09%`) | `250.38M` (`-0.88%`) / `2,498,329` (`-68`) | `245.7 s` (`351.2 s`) |
| **`涵洞`**（`832` / 室外+暗隧、异步、rows） | `832/832` / `399,534` (`-2`) | `0.7338 / 1.8088` | `6.46 / 20.71` | `rows` / `0.8187` | `F` / `0.2186` (`-0.0082`) | `5,992 → 14,862` (`+148.03%`) | `486.84M` (`-0.17%`) / `2,049,490` (`-281`) | `319.5 s` (`448.4 s`) |
| **`厦门室内`**（`878` / 玻璃、`LasDriftWarp` 激活） | `878/878` / `187,453` (`+5`) | `1.0111 / 2.2321` | `7.42 / 48.06` | `cols` / `1.2432` | `T` / `0.0736` (`+0.0000`) | `2,418,403 → 2,726,995` (`+12.76%`) | `564.14M` (`-0.02%`) / `1,495,583` (`-190`) | `515.1 s` (`753.3 s`) |

  - **核心行为核验**：① 动态 LAS 同步过滤修复（`ALG-P1-4`）在 5 景全线召回提升 `+7.32%` 至 `+148.03%`，`ply` 点数净剔除动态鬼影 `68–281` 点；② 天空边缘回退修复使 `篮球场` `sky_edge_to_static` 下降 `2,053` px、`小场景` 下降 `17` px；③ `厦门室内` `LasDriftWarp`（`142.8 mm` 漂移）`p2p_p90` 由 `45.15 → 20.66 mm` 进一步收敛至 **`44.03 → 20.25 mm`**（`nn_p90` 由 `67.41 → 37.36 mm` 收敛至 **`65.82 → 37.06 mm`**）；④ 光度 holdout 在 `篮球场`（`-0.0011 EV`）与 `涵洞`（`-0.0082 EV`）同步微降，`篮球场` 卷帘平面 `p90` 由 `16.4035 → 16.3995 mm`；⑤ 全景重投影/平面精度与基线高度一致无回退。

- **提交前双路独立 Diff 审查与全门禁复验**：
  - 派出 2 名只读审查员分别对核心/IO/SDK/打包/文档与几何/SfM/CUDA/单测全量 diff 逐行审计，检出 **4 项 Critical、15 项 Important、11 项 Minor** 并全部修复闭环：包括 6 处 libjpeg RAII 守卫内置 `JpegError` 消除 `jpeg_destroy_*` 悬空指针、`LaunchTask` 同步失败通过 `RecordSyncErrorLocked` 记录错误并清 `launching`、卷帘 CUDA 投影 `ProjectNearestSurfels` 对 `pz <= 0` 夹紧 `s ∈ [-0.5, 0.5]`、`device_cuda.cpp` 文件作用域 `thread_local` 设备缓存同步与 `TryQueryDeviceMemory` 兜底、`LasDriftWarp` 快速路径门限收紧至 `r^2 <= 16.0`（截断误差 `<= 0.25%`）、`photometric.cpp` 双镜循环边界回退、`solvers.cpp` Cardano 重根输出、`shutter.cpp` 无穷减法 `NaN` 保护与 `polish_inputs.imu` 刷新、`package.ps1 -Delivery` 独立二进制/版本审计与 UTF-16LE 扫描等。
  - **最终实证验证**：
    - `tools\windows\build.ps1 -Tests`（常规 Release）：`/W4` 零新增告警，CTest **`2/2` PASS**（`geosunpre_unit_tests` `107` 项 `9.55 s` + `geosun_sdk_unit_tests` `1.73 s`）。
    - `tools\windows\build.ps1 -Delivery -Tests`（OEM 交付态）：`/W4` 零新增告警，CTest **`2/2` PASS**（`geosunpre_unit_tests` `107` 项 `9.75 s` + `geosun_sdk_unit_tests` 含交付态跨实例锁与 `GetResult()` 校验 `1.71 s`）。
    - 交付二进制脱敏与版本审计：`gs_pre.exe` 与 `geosun_sdk.dll` 均 `ProductVersion = 2.0.0`、`FileVersion = 2.0.0`，ASCII 与 UTF-16LE 禁用正则命中均为 **`0`**。
    - 脚本与 Python 门禁：`package.ps1` / `tools/windows/{build,package-sdk,prepare-models}.ps1` PowerShell AST 解析 `4/4` OK；`tools/models/test_ssnet_export.py`（`-B`）`3/3` OK；`geosunpre.exe check` 回读 `work/review-regression-20261226/{小场景,厦门室内}/pre` 均 `passed: true`。
  - **未验证项**：① 尚未针对本次 5 景回归产物跑下游 `GeosunSplat` 训练视觉对照；② 尚未实际执行 `package.ps1 -Delivery` 完整交付包生成（仅通过脚本 AST 解析及对 `gs_pre.exe` / `geosun_sdk.dll` 执行同口径脱敏与版本门禁验证）。

## 58. 第一性原理算法缺陷根治与系统提速专项（Phase A 算法根治 + Phase B 性能提速，2026-12-27）

本专项基于 §55 15 场景基线（[work/regression-20261226](../work/regression-20261226)）与 §57 审后主线，按“先根治算法短板（A1–A6）、再系统提速（B1–B4）”分里程碑推进；每项均要求第一性原理根因修复、TDD 单测、Dev/Delivery 双构建 `/W4` 零新增告警及独立目录实景回归验证。

### A1. 稀疏清理测距缩放不确定度口径 + 卷帘 BA 读出轴分带覆盖修复

- **根因诊断**：
  1. **`FilterSparseStructure` 固定 `5 cm` 绝对上限误杀中远景真实 LAS 支撑点**：按三角化几何关系，深度不确定度代理 `FixedCameraPositionSigma` 与最近相机距离 $d_{\min}$ 成正比（`电力` 在 $d = 20\text{–}40\text{ m}$、视差 $10^\circ$ 下理论不确定度约 $12\text{ cm}$），原固定 `0.05 m` 上限将 `电力` $10\text{–}20\text{ m}$ 的 `41%` 与 $20\text{–}40\text{ m}$ 的 `83%` 有效 LAS 支撑点误删，导致 `las_supported_track_retention` 跌至 `88.93%`（`< 90%`）而整景拒收 `cleanup`。
  2. **`StructureCoverage` 口径自相矛盾**：`FilterSparseStructure` 允许 `minimum_track_length = 2` 且 `CleanSparseStructure` 对 `retained_planes` 按 `>= 2` 计数，但 `StructureCoverage` 却硬要求 `track.size() >= 3`，导致 `友好医院` 在 3-view 点剔除 1 条离群观测后被误判为失支撑（`89.47% < 90%`），拒收 `cleanup` 而遗留全库最差重投影 `1.156 / 3.179 px`。
  3. **`SelectShutterBaTracks` 读出轴杠杆臂饥饿**：快速步幅场景（`电力`）下 `3+` 视图轨迹集中在像面中带，原策略在总观测 `>= 48` 时直接截断全部 2-view 轨迹，导致外读出带（`s` 靠近 `±0.5`）缺少有效观测约束单帧卷帘角速度 `ω`。
- **根因改造**：
  - [src/alignment/alignment.h](../src/alignment/alignment.h) / [src/alignment/alignment.cpp](../src/alignment/alignment.cpp)：引入按最近相机距离缩放的不确定度上限 `PointMaxSigmaM = max(0.05 m, 0.01 * d_min)`（`<= 5 m` 严格保持 `5 cm`、中远景 `1%` 相对精度），保持 `10 cm` LAS 支撑与 `1.5°` 视差门槛不变。
  - [src/sfm/structure.cpp](../src/sfm/structure.cpp)：`StructureCoverage` `las_supported_track_retention` 对齐 `FilterSparseStructure` 与 `retained_planes` 口径（`track.size() >= 2`）。
  - [src/sfm/shutter_internal.h](../src/sfm/shutter_internal.h) / [src/sfm/shutter.cpp](../src/sfm/shutter.cpp)：升级 `SelectShutterBaTracks` 沿读出轴分 4 带（`min_obs_per_band = 16`），优先按 3 档（Tier 0 `>= 1.5° && d >= 1.5 m`、Tier 1 `>= 1.5°` 近景、Tier 2 仅作总观测 `< 48` 兜底）补齐读出带杠杆臂；同步更新 [docs/reconstruction.md](reconstruction.md)。
  - [tests/test_sfm_alignment.cpp](../tests/test_sfm_alignment.cpp)：新增 `Shutter_SelectBaTracksCoversReadoutBands` 与 `Cleanup_RangeScaledSigmaAndTwoViewPlaneRetention`（总单测 `109` 项）。
- **验证与实景回归（[work/a1-20261227](../work/a1-20261227)，Dev & Delivery `/W4` 零新增告警、CTest 2/2 PASS、3/3 `check` PASS）**：

| 场景 | 注册 | `cleanup.used` (`LAS 留存`) | 重投影 `med/p90` (px) | 平面 `med/p90` (mm) | 备注 |
| --- | :---: | :---: | :---: | :---: | --- |
| **`友好医院`** | `594 → 594` | `F → T` (`89.47% → 93.80%`) | `1.1563/3.1795 → 1.0174/2.2281` (**`-12.0% / -29.9%`**) | `5.3/32.5 → 5.3/32.4` | `polish=T`，`check=PASS` |
| **`电力`** | `740 → 740` | `F → T` (`88.93% → 96.08%`) | `0.7005/2.1153 → 0.5577/1.5891` (**`-20.4% / -24.9%`**) | `28.1/102.0 → 6.7/70.7` (**`-76.2% / -30.7%`**) | `00237-R` 稳定，`00249-L` 主解 `2.54→1.99 px`；`polish` 仍由 `00249-L/00250-L`（高角加速 `330°/s²` + 重复绝缘子）健康护栏拦截 |
| **`展厅`**（对照） | `588 → 588` | `T → T` (`98.42%`) | `0.842/2.013 → 0.843/2.015` | 持平 | 零回退，`polish=T`，`check=PASS` |

### A2. 主动光源反平方律光度标定 + 运动模糊权重解耦（`photometric_version = 8`）

- **根因诊断**：
  1. **静态环境光假设在机载主动补光/手电筒隧道（`涵洞`）崩溃**：同一点随相机逼近/远离产生 $I \propto (d / \sqrt{\cos\alpha})^{-\gamma}$ 的距离衰减，静态反照率模型将其全部吸收为留出残差（`holdout p50 = 0.2186 EV > 0.18 EV`），导致整景 `calibrated = false`，连带关闭了 `points3D.ply` 漫反射重着色（`0%`）与 `blur_weights` 运动模糊降权。
  2. **加性镜片耀斑与室外-隧道双照度域耦合**：实景逐图与 `GeosunSplat` A/B 诊断表明，`涵洞` 机载 LED 补光灯在右镜头上角形成恒定加性耀斑（`CameraVeilingGlare`），直接对主动光交付图执行乘性 `1/vig` / `EV` / `WB` 烘焙会放大镜片耀斑、不可逆裁切室外树冠高光（`Outdoor` `photoAlign -0.92 dB`、`SSIM -0.02`），并与下游 `CameraLightGrid` 产生 `+0.35 EV` 全局增益冲突。
  3. **运动模糊权重误绑定 `photometric.calibrated`**：`ComputeMotionBlurWeights` 仅依赖静态锐度与角速度，却在 `calibrated == false` 时被整体跳过。
- **根因改造**：
  - [src/geometry/photometric.h](../src/geometry/photometric.h) / [src/geometry/photometric_internal.h](../src/geometry/photometric_internal.h) / [src/geometry/photometric_tracks.cpp](../src/geometry/photometric_tracks.cpp) / [src/geometry/photometric_solver.cpp](../src/geometry/photometric_solver.cpp) / [src/geometry/photometric.cpp](../src/geometry/photometric.cpp)：
    1. 轨迹观测记录有效光学距离 `log2_eff_dist = log2(d / sqrt(cos_inc))`；常规环境光解算后执行 `< 1 ms` 未裁剪轨迹距-亮斜率物理探针 `ProbeActiveLightSlope`（环境光场景零额外开销）。
    2. 命中主动光源后，经 `SolveActiveLightLuminanceSchur` 联合求解 `[e, vig, gamma >= 0]`（混合室外+隧道场景二次与方向光束锥 `a_rig * beam` 联合精修以防伪 `gamma` 漏入室外帧），并在 `SolveChannelSchur` 中启用**双镜共享光学暗角 + 零盘均值左右灯具/耀斑非对称项 `asym`** 及混合照度域平滑解耦（`delta_ev / delta_rg / delta_bg`，保持成对 L/R 严格一致），仅当留出集误差下降 `>= 0.015 EV` 且 `>= 5%` 时激活。
    3. 主动光交付走物理保真的 `active_light_passthrough`（无损 DCT 裁剪直通交付原图给下游 `CameraLightGrid` + `CameraVeilingGlare`，消除耀斑放大与高光裁切并使照片导出提速 `3.1×`），同时用校准后的 `(d / ref_d)^gamma` 距离补偿驱动 `srgb_cal` 完成 `points3D.ply` 去反光漫反射重着色；常规环境光场景（`active_light == false`）保持 100% 逐位一致。
  - [src/geometry/static_masks_detectors.cpp](../src/geometry/static_masks_detectors.cpp) / [src/geometry/static_masks.cpp](../src/geometry/static_masks.cpp) / [src/export/bundle_export.cpp](../src/export/bundle_export.cpp)：将 `ComputeMotionBlurWeights` 与 `kFlagHasBlurWeights` 彻底与 `photometric.calibrated` 解耦；同步升级 `CheckBundle` 区分 `images_normalized` 与 `has_blur_weights`；更新 [docs/output.md](output.md) 与 [docs/cache.md](cache.md)。
  - [tests/test_geometry_supervision.cpp](../tests/test_geometry_supervision.cpp)：新增 `Photometric_ActiveLightInverseSquareDecoupling`（覆盖纯主动光隧道、纯环境光对照、混合室外+隧道非对称光束与日光/LED 色温跃迁，总单测 `110` 项）。
- **验证与 `GeosunSplat 10k --eval` A/B（[work/a2-20261227](../work/a2-20261227)，Dev & Delivery `/W4` 零新增告警、CTest 2/2 PASS）**：
  - `小场景`（环境光对照，[work/a2-20261227/小场景-v4-ctrl](../work/a2-20261227/小场景-v4-ctrl)）：`active_light=false`、`holdout_p50=0.045285 EV`、`new_clip=0.3538%`、`depth_pixels=181,071,084`、`diffuse=87.52%`、`check=PASS`（与基线逐位一致）。
  - `涵洞`（[work/a2-20261227/涵洞-v4](../work/a2-20261227/涵洞-v4)，`check=PASS`）：`calibrated: F → T`，`holdout p50 0.2186 → 0.1403 EV`（**`-35.8%`**）、`p90 1.1745 → 0.7046 EV`（**`-40.0%`**），`gamma p10/p50/p90 = 0.132/0.919/1.410`，`regime_decoupled=true (ambient=104, active=502, delta_ev=+1.374 EV)`，`diffuse_recoloring: 0.0% → 80.16%`（`1,642,773/2,049,490` pts，`med_views=15`），`blur_atten=14`，照片导出 `38.2 s → 12.2 s`。
  - **下游 `GeosunSplat 10k --eval` A/B**（RTX 4090，seed=42，`--test-every 8 --eval-photo-align`，104 留出视图，[splat-ab-base](../work/a2-20261227/splat-ab-base) vs [splat-ab-a2v4](../work/a2-20261227/splat-ab-a2v4)）：

| 指标（`涵洞` 104 留出视图） | 基线 (`base`) | A2 终版 (`a2v4`) | 变化 |
| --- | :---: | :---: | :---: |
| Overall PSNR / Photo-Aligned PSNR | `13.5710 / 14.2422 dB` | **`14.0195 / 14.5990 dB`** | **`+0.4485 / +0.3568 dB`** |
| Diffuse PSNR / Photo-Aligned PSNR | `13.6760 / 14.2911 dB` | **`14.0360 / 14.6568 dB`** | **`+0.3600 / +0.3657 dB`** |
| Overall SSIM / Diffuse SSIM | `0.4406 / 0.4396` | **`0.4433 / 0.4410`** | **`+0.0027 / +0.0014`** |
| 前景 `R-B` 色偏 / `depth_std_p90` | `+0.0251 / 0.2099 m` | **`-0.0014 / 0.2066 m`** | **`18×` 去色偏 / `-3.3 mm`** |
| 分域 PSNR（`Tunnel L` / `Tunnel R` / `Outdoor L`） | `13.189 / 13.398 / 15.100 dB` | **`14.143 / 13.508 / 15.558 dB`** | **`+0.955 / +0.110 (+0.644 align) / +0.458 dB`** |

### A3. `LasDriftWarp` v2 局部 `SE(3)` 半空间刚体纠偏（消除长弯曲轨迹切向旋转残差）

- **根因诊断**：
  1. 原 `LasDriftWarp` v1 仅沿轨迹锚点施加纯平移位移 `drift_k = c_sfm - c_nav`。在 `日本`（1018 机架帧、弯曲漂移 `1.01 m P90 / 1.74 m max`、实测 3 轴 SLAM 弯曲角达 `4.9°`）等长户外弯曲场景中，距轨线 $5\text{–}15\text{ m}$ 的建筑立面与竹林地面仍存在 `r · sin(δθ)` 量级（`10–40 cm`）的纯旋转杠杆臂残差，导致纯平移纠偏后 `p2p_p90` 滞留在 `67.95 mm`、`nn_p90` 滞留在 `123.87 mm`。
  2. 直接从 `EvaluateLensImuConsistency` 的全轨 Markley 均值取 boresight 在不对称弯曲轨迹上存在约 `0.85°–1.0°` 全局偏置（将直行段引入虚假偏航），必须用对 SLAM 弯曲旋转完全不变的短窗运动弦 `d_nav → d_sfm` 剥离该偏置。
- **根因改造**：
  - [src/geometry/las_warp.h](../src/geometry/las_warp.h) / [src/geometry/las_warp.cpp](../src/geometry/las_warp.cpp)（`kVersion = 2`）：
    1. 新增 `RefineSharedBoresightFromChords`：利用短窗（`dt ∈ [0.3, 6.0] s`、弦长 `>= 0.8 m`）局部运动弦在体坐标系下对 SLAM 漂移旋转不敏感的几何特性，以 3-DOF `SO(3)` 切空间红降 Cauchy IRLS（`σ = 1.5°` + 弱先验正则稳住直行滚转轴）精修共享 boresight。
    2. 在 `SmoothAndIndex` 中对双镜验真局部旋转漂移 `δR = R_cam^T · B · R_body^T` 执行本征 `SO(3)` 测地 Huber-IRLS 时间平滑并按距离/位移/转角抽稀锚点；`EvaluateAnchorSlice` 在正半空间门控高斯权重下评估局部刚体位移 `dk = drift_k - (δR_k - I)(c_nav_k - p)`。
    3. `BuildFromAnchors` 执行**纯平移 vs 局部 `SE(3)` 双候选自验证**：仅当 `SE(3)` 通过全部防撕裂/P90 护栏且相比纯平移在 `p2p P90` 或 `NN P90` 净改善 `>= 3%`（另一项退化 `<= 2 mm`）或挽救纯平移失败时激活 `mode = "se3"`，否则自动退回 `translation` 或拒绝（POS-only 漂移仍被严拒）。
  - [src/geometry/supervision.cpp](../src/geometry/supervision.cpp) / [src/export/bundle_export.cpp](../src/export/bundle_export.cpp)：`LasPointCache` 可达域扩展改用 `MaxDisplacementBoundM(MaxDepth)` 覆盖旋转杠杆臂；日志与 `las_drift_warp` 报告新增 `mode`、`boresight_chord_refined`、`boresight_refine_deg`、`smooth_rot_{med,p90,max}_deg` 与双候选评测统计；更新 [docs/supervision.md](supervision.md)。
  - [tests/test_core_io.cpp](../tests/test_core_io.cpp)：新增 `LasDriftWarp_LocalSe3AndChordBoresight`（3D 弯曲街道立面+路面 `SE(3)` 验证、POS-only 拒收、含 10% 单向 `11.5°` 离群弦的 boresight 精修，总单测 `111` 项）。
- **验证与实景回归（[work/a3-20261227](../work/a3-20261227)，Dev & Delivery `/W4` 零新增告警、CTest 2/2 PASS）**：
  - `厦门室内`（纯平移弯曲对照，`rot_p90 = 0.224°`）：双候选均评测（`se3 20.69/37.25 mm` vs `translation 20.25/37.06 mm`），门控自动保持 `mode = "translation"`（`p2p_p90 44.03 → 20.25 mm`、`nn_p90 65.82 → 37.06 mm`），`check = PASS`。
  - `友好医院`（POS-only 漂移对照，`smooth_p90 = 540.1 mm`、`rot_p90 = 0.124°`）：正确拒绝（`active = false`, `p90_regressed`），`check = PASS`。
  - `日本`（[work/a3-20261227/日本/pre](../work/a3-20261227/日本/pre)，2035/2035 全注册、`check = PASS`）：
    - `boresight_chord_refined = true`（`0.856°`），直行段假偏航由 `+1.0°` 清洗至 `+0.07°`，弯曲峰值段 `δR` 与独立轨迹弦角一致到 `~0.1°`。
    - `mode = "se3"` 胜出：`p2p_med 23.16 → 15.87 mm`（对比基线 `19.20 mm` 降 **`-17.3%`**）、`p2p_p90 211.25 → 61.04 mm`（较同模型纯平移 `67.81 mm` 降 **`-10.0%`**）、`nn_p90 249.83 → 118.20 mm`（降 **`-4.4%`**），平面留存率由 `96.0%` 升至 **`99.4%`**（`2475 → 2460`）。
    - 平面 LAS 法向融合净增 **`+11.2M`**（`277.5M → 288.7M`, **`+4.04%`**），单目/LAS 法向中位夹角 `17.436° → 16.894°`（峰值弯曲帧如 `id=1268` 单帧融合法向 `+57%`、夹角 `31.59° → 23.03°`）。
  - **下游 `GeosunSplat 10k --eval` A/B**（RTX 4090，seed=42，`--test-every 8 --eval-photo-align`，255 留出视图，[splat-ab-base](../work/a3-20261227/splat-ab-base) vs [splat-ab-a3](../work/a3-20261227/splat-ab-a3)）：

| 分段（`日本` 255 留出视图） | PSNR (`base → A3`) | Aligned PSNR (`base → A3`) | Photo-Aligned PSNR | SSIM / Aligned SSIM | `align_disp_p95` (px) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **全场景（255 视图）** | `14.6913 → 14.7223` (**`+0.0310`**) | `14.8004 → 14.8324` (**`+0.0320`**) | `15.1106 → 15.1455` (**`+0.0349`**) | `+0.0030 / +0.0033` | `2.581 → 2.532` (`-0.049`) |
| 低弯曲段（`<550`, `n=131`） | `14.6800 → 14.6717` (`-0.0083`) | `14.8178 → 14.8070` (`-0.0108`) | `14.9668 → 14.9786` (`+0.0118`) | `+0.0007 / +0.0008` | `3.431 → 3.374` (`-0.058`) |
| **高弯曲段（`550..950`, `n=100`）** | `14.9166 → 14.9906` (**`+0.0740`**) | `14.9999 → 15.0786` (**`+0.0787`**) | `15.4052 → 15.4753` (**`+0.0701`**) | **`+0.0060 / +0.0064`** | `1.647 → 1.574` (`-0.074`) |
| **峰值弯曲段（`580..680`, `n=26`）** | `14.2840 → 14.3914` (**`+0.1074`**) | `14.3488 → 14.4636` (**`+0.1148`**) | `14.6479 → 14.7886` (**`+0.1407`**) | **`+0.0083 / +0.0091`** | **`1.543 → 1.344` (`-12.9%`)** |

### A4. 释放 Spirula 9 类语义 + `geometry-base` `see_through`（运动车辆/镜面卫生 + 玻璃两态保护）

- **实景探查与根因诊断**：
  1. 在 16 幅跨场景实景帧上联合探查 Spirula `masks-small` 9 类与 `geometry-base` `see_through`（零额外推理开销）发现：① `see_through` 对真实透明玻璃门窗/幕墙/透明篮板精度极高（`厦门室内` 玻璃门 `15.7%`、`厦门室外` 玻璃展厅 `8.6–8.9%`、`篮球场` 玻璃大楼/篮板 `5.65%`、`小场景` 中庭玻璃 `6.34%`），而在竹林（`0.00%`）、树林（`0.01%`）、电力（`0.00%`）几乎零误报；相反 `masks-small` 的 `glass` 会把 `南非展会` 黑反光顶棚误报为 `17.25%`。② `masks-small` 的 `vehicle` 在实景中大量命中停放展车（`厦门室外 20.25%`）、展厅壁挂无人机（`厦门室内 2.25%`）、海报拖拉机（`展厅 1.91%`）、曲面金属建筑墙（`厦门室外 00283-R`）与顶部拉丝金属雷达自遮挡外壳，因此**绝不能将 `vehicle` 默视动态**，也不能在时间合并 LAS 深度上用非凸轮廓合成质心做 `behind_cells` 自由空间检验（v1 初测暴露其误抹停放黑摩托与曲面建筑墙）。
  2. `GeosunSplat` v2 vs v3 实景消融还揭示了透明玻璃的两类物理机制：无差别清空所有 `see_through` 深度虽然净化了反光/炫光误穿，却抹掉了透过清晰透明玻璃门可见的室外真实 3D 视差（致 `厦门室内` 11 帧高玻璃视图 PSNR `-0.245 dB`）；按“排除尺度拟合 + 阻断 `rgb_blind` 眩光绕过 + 收紧双源严格一致门控（法向 `cos >= 0.70` 且 `|log(d_las / metric_depth)| <= 0.25`）”分流后，反光错层穿玻璃被拦、清晰透视视差完整保留。
- **根因改造**：
  - [src/frontend/frontend.h](../src/frontend/frontend.h) / [src/frontend/frontend.cpp](../src/frontend/frontend.cpp)：`cache/masks` 扩展为 5 级内部编码（`0` 域外/人、`64` 可移动候选 `vehicle|animal >= 0.50`、`96` 高置信镜面 `mirror >= 0.70`、`128` 天空、`255` 静态）；`ExtractFeatures` 在 `255` 与 `64` 上提特征（不饿死停放车场 SfM）而排除 `96` 镜面虚像；`check-models` 新增 `geometry_sky_share` / `geometry_see_through_share` 诊断字段。
  - [src/geometry/static_masks_internal.h](../src/geometry/static_masks_internal.h) / [src/geometry/static_masks.cpp](../src/geometry/static_masks.cpp)：新增 Pass 2.75 `JudgeMovable` 正向运动证明——在连通块主导深度带内采样 `3–7` 颗真实实测 LAS 表面点（摒弃空心质心与伪自由空间检验，限定 `area <= 15%` 与 `<= 12 m`），仅当在时间间隔 `>= 3 s` 的 `>= 5` 个独立 `0.5 m` 视角格中检出率 `< 20%`、非遮挡未检出格 `>= 5` 且 `>= 75%` 视角满足 `3×3` 最小校准 RGB 差异 `L1 >= 0.22` 时判 `"moving"` 改标 `0`（自动送入 `DynamicLasFilter` 剔除动态 LAS 残影），其余 `64`/`96` 还原 `255`；[src/export/bundle_export.cpp](../src/export/bundle_export.cpp) 与 [src/geometry/supervision.cpp](../src/geometry/supervision.cpp) 同步保护 `--no-static-masks` 路径不泄露内部编码。
  - [src/geometry/monocular.h](../src/geometry/monocular.h) / [src/geometry/monocular.cpp](../src/geometry/monocular.cpp) / [src/geometry/supervision.cpp](../src/geometry/supervision.cpp)：消费 `geometry-base` `see_through`（零额外推理耗时），在 `aligned_scale` 中排除玻璃像素，在 `verified_las_depth` 上阻断 `rgb_blind` 眩光绕过并执行严格一致门控（`cos >= 0.70` 且 `|log_r| <= 0.25`，拒收像素从 `candidate_las_pixels` 中剔除记入 `see_through_las_excluded`）；室外场景（`sky.kept == true`，`GeoSkyFusionVersion = 6`）将连通 `>= 16` 监督格的 `geo_see_through` 自动从 `255` 降级为 `192 Transition Keep`，封闭室内严格守住 `{0, 255}` 契约。同步更新 [docs/supervision.md](supervision.md) 与 [docs/cache.md](cache.md)。
  - [tests/test_geometry_supervision.cpp](../tests/test_geometry_supervision.cpp)：新增 `Grounding_MovableMirrorAndPositiveMotionJudge` 与 `Supervision_SeeThroughBlocksThroughGlassLas`（总单测 `113` 项）。
- **验证与 `GeosunSplat 10k --eval` A/B（[work/a4-20261227](../work/a4-20261227)，Dev & Delivery `/W4` 零新增告警、CTest 2/2 PASS）**：
  - 静态保护实测零误报：`厦门室外-v3` 全部停放展车（`00162-L`、`00217-R`）、黑摩托（`00107-L`）与金属外墙（`00283-R`）100% 保持静态 `255`（仅掩码 `8/1993` 块顶部自遮挡外壳，车窗与玻璃展厅降级 `192` 计 `253.1M px`，`st_excl=12.24M`，`vr_med 0.9245 → 0.9448`）；`厦门室内-v3` 全部壁挂/展台无人机 100% 保持静态 `255`，精准掩码原有梯度相干漏检的 `140` 块顶部拉丝金属雷达外壳，`blind_bypass` 降 `-54%`（`6.18M → 2.85M`），`st_excl=9.42M`，`vr_med 0.9309 → 0.9440`，严格保持 `{0, 255}` 室内契约；`篮球场` `see_through -> 192` 计 `98.1M px`、`vr_med 0.8728 → 0.8766`，3 景 `check` 全 PASS。
  - **下游 `GeosunSplat 10k --eval` A/B**（RTX 4090，seed=42，`--test-every 8 --eval-photo-align`）：

| 场景 / 分域 | PSNR (`base → A4 v3`) | Aligned PSNR | Photo-Aligned PSNR | SSIM / Aligned SSIM | `normal_angle` / `depth_std_p90` |
| --- | :---: | :---: | :---: | :---: | :---: |
| **`厦门室内` 全景（110 视图）** | `21.6298 → 21.7564` (**`+0.1266`**) | `21.7345 → 21.8655` (**`+0.1310`**) | `22.9985 → 23.1311` (**`+0.1326`**) | **`+0.0006 / +0.0005`** | `5.269° → 5.147° (-0.122°)` / `-5.0 mm` |
| ↳ `厦门室内` 高玻璃（11 视图） | `17.7738 → 17.7279` (`-0.0459`) | `17.8250 → 17.7779` (`-0.0471`) | `19.3706 → 19.3130` (`-0.0576`) | `-0.0001 / 0.0000` | **`5.404° → 4.587° (-0.817°)`** / **`-48.3 mm`** |
| ↳ `厦门室内` 低玻璃（82 视图） | `22.2124 → 22.3797` (**`+0.1673`**) | `22.3336 → 22.5074` (**`+0.1738`**) | `23.5007 → 23.6625` (**`+0.1618`**) | **`+0.0007 / +0.0007`** | `5.373° → 5.335°` / `-0.4 mm` |
| **`厦门室外` 全景（71 视图）** | `19.5440 → 19.6612` (**`+0.1171`**) | `19.6575 → 19.7867` (**`+0.1292`**) | `20.4507 → 20.4887` (**`+0.0380`**) | `-0.0002 / +0.0006` | Bias 减半 `(-0.004, 0.000, +0.002)` |
| ↳ `厦门室外` 高玻璃（35 视图） | `20.2991 → 20.4102` (**`+0.1111`**) | `20.4027 → 20.5234` (**`+0.1207`**) | `21.0951 → 21.1280` (**`+0.0329`**) | **`+0.0002 / +0.0005`** | 玻璃展厅与车窗降级 `192` |

### A5. `points3D.ply` 漫反射重着色覆盖率与精度根因修复（可见性优先采样 + 解耦漫反射深度）

- **实景漏斗诊断（[work/a5-20261227/diag_diffuse.py](../work/a5-20261227/diag_diffuse.py)、[probe_remaining.py](../work/a5-20261227/probe_remaining.py)）**：
  1. **盲目预截断 `top24`（最大瓶颈，占 `+13–26 pp` 损失）**：原 `RecolorVertexRange` 在可见性深度检测之前仅按欧氏距离预取最近 24 个候选视角；多房间/密集竹林/看台场景中顶点 25 m 内常有 `138–610` 个相机，其中 `48%–74%` 位于墙后/树后被遮挡，前 24 个未验证视角全部撞墙即直接放弃。同时预筛前向余弦 `0.1`（`84.3°`）宽于 `79°` 视场门限，浪费 `6.3%–8.8%` 配额；`25 m` 距离截断在开阔室外（`篮球场`）另丢 `~5.6 pp`。
  2. **漫反射深度与光度轨迹深度耦合（次大瓶颈，`日本` 剩余失败 `62.2%` 与 `篮球场` `56.5%` 仅超容差 `< 0.50 m`）**：原 `diffuse_views.bin`（v1）直接复用 `CleanAndDownsampleLasDepth` 在 `320` 网格上做的 `5×5` 最小腐蚀 + 块最小池化深度，且对 `srgb_cal` 施加了 `GaussianBlurF32(3,3,0.7)`；一方面在竹林/树枝/栏杆边缘形成 `20–30 cm` 宽前景膨胀阴影，另一方面在斜墙/斜地面引入最近角点深度偏置，并在跨深度双线性 RGB 插值时引入前景/背景渗色。
  3. **一刀切丢弃一致 2 视角**：无对抗半球分割时硬性拒绝全部 `obs == 2` 顶点，迫使干净双视一致顶点退回未校准原始 LAS RGB。
- **根因改造**：
  - [src/geometry/static_masks_internal.h](../src/geometry/static_masks_internal.h) / [src/geometry/static_masks_detectors.cpp](../src/geometry/static_masks_detectors.cpp) / [src/geometry/static_masks.cpp](../src/geometry/static_masks.cpp)：解耦独立 `DiffuseGridSize = 480` 网格与 `BuildDiffuseDepth`（`1024` 上仅做 `3×3` 穿透防护清理 1-px 稀疏穿透、块内取多数中值消除斜表面最近角点偏置并对强双峰边像素权重减半、量化为 `uint16` 毫米深度省 50% 深度体积），并直接校准未高斯模糊的 `Area` 降采样 `diffuse_bgr` 产出锐利 `srgb_cal`；光度标定仍沿用原 `320` 网格与 `CleanAndDownsampleLasDepth` 零扰动。
  - [src/geometry/photometric.h](../src/geometry/photometric.h) / [src/geometry/photometric_diffuse.cpp](../src/geometry/photometric_diffuse.cpp)：升级 `diffuse_views.bin` 为 `GSDV` v2（直接移除 v1 旧格式），重构 `RecolorVertexRange` 为两级空间查询（Tier-1 `<= 25 m`，Tier-2 `25–50 m` 按需触发）+ 四阶段可见性优先分层采样（最近 8 → 全角度 `~10°` 扫描 → 窄缝补扫至 12 有效视 → 远距 Tier-2 兜底，上限 24 可见视 / 256 次测试，预筛余弦收紧至 `0.18`）；连续局部面改用双线性深度插值、RGB 仅在深度一致角点子集双线性采样（仍严守 4 角点静态掩码 `weight >= 64` 零天空/行人渗色）；放行光度一致的 2 视角观测（`|Δlog2(lum)| <= 0.35 EV` 且 sRGB 均通道 L1 `<= 0.10`）。
  - [tests/test_core_io.cpp](../tests/test_core_io.cpp)：强化 `RecolorPlyDiffuse_RejectsSkyCorner`（覆盖一致/不一致 2 视角与单视角拒收），新增 `RecolorPlyDiffuse_VisibilityFirstTier2AndDiffuseDepth`（总单测 `114` 项）。同步更新 [docs/cache.md](cache.md)。
- **验证与 `GeosunSplat 10k --eval` A/B（[work/a5-20261227](../work/a5-20261227)，Dev & Delivery `/W4` 零新增告警、CTest 2/2 PASS）**：
  - 实景覆盖率与色偏净化（三景 `check` 全 PASS，后台重着色线程完全藏于监督耗时内、零额外导出墙钟开销，`厦门室内` A4 静态无人机零误报）：
    - **`日本`（2035 图，密集竹林）**：`39.33% → 70.07%`（**`+30.74 pp` / `+78.2%`**），`median_valid_views 6 → 10`，`bright(>240)` 过曝/天光渗色点 `2.31% → 1.21%`（`-47.6%`）。
    - **`篮球场`（536 图，开阔室外）**：`56.76% → 85.68%`（**`+28.92 pp` / `+50.9%`**），`median_valid_views 9 → 12`，`bright(>240)` `1.31% → 0.42%`（`-67.9%`），`dark(<10)` `0.77% → 0.34%`（`-55.8%`）。
    - **`厦门室内`（878 图，多房间展厅）**：`75.15% → 89.92%`（**`+14.77 pp` / `+19.7%`**），`median_valid_views 12 → 14`，`dark(<10)` `0.46% → 0.30%`。
  - **下游 `GeosunSplat 10k --eval` 严格单变量 A/B（`篮球场`，67 验证视图，仅 `points3D.ply` 颜色变化，seed=42）**：

| 评测迭代步 | PSNR (`A4 → A5`) | Aligned PSNR | Photo-Aligned PSNR | SSIM / Aligned SSIM | `normal_angle` / `depth_absrel` |
| --- | :---: | :---: | :---: | :---: | :---: |
| **iter 333（纯初始点云质量）** | `15.9729 → 16.3370` (**`+0.3641`**) | `15.9994 → 16.3800` (**`+0.3806`**) | — | **`+0.0166 / +0.0215`** | `36.82° → 36.21° (-0.61°)` / `-4.0%` |
| **iter 1667** | `17.1261 → 17.2368` (**`+0.1107`**) | `17.2165 → 17.3319` (**`+0.1155`**) | — | **`+0.0029 / +0.0035`** | `12.36° → 12.41°` / `-3.7%` |
| **iter 3333** | `17.8892 → 17.9638` (**`+0.0745`**) | `18.0063 → 18.0852` (**`+0.0789`**) | — | **`+0.0015 / +0.0018`** | `11.37° → 11.30°` / `-1.3%` |
| **iter 10000（终局）** | `18.3537 → 18.3600` (**`+0.0063`**) | `18.5347 → 18.5421` (**`+0.0075`**) | `19.1332 → 19.3072` (**`+0.1740`**) | **`+0.0003 / +0.0002`** | `11.71° → 11.68°` / **`0.00621 → 0.00599 (-3.5%)`** |

### A6. 极端非结构化场景稀疏 LAS 监督鲁棒性（近距尺度自验 + 偏态植被 1D 共识众数）

- **实景诊断（[work/a6-20261227/diag_a6.py](../work/a6-20261227/diag_a6.py) + 实拍图检视）**：
  1. **`涵洞` 23/832 零深度帧（`00173-R..00182-R`、`00350-R`、`00406-R..00413-R`、`00408-L..00412-L`）**：实拍为清晰明亮、无玻璃无遮挡的近距岩壁与洞底（`505k–693k` 实测 LAS 像素），仅因狭小无语义尺度先验洞穴中 `geometry-base` 绝对尺度头 `log_scale` 高估洞径至 `6–12 m`（`+1.26..+2.21`），导致真实尺度 `a = median(d_las / raw_dist) ∈ [0.11, 0.20)` 略低于硬下界 `FrameScaleMin = 0.20`，整帧被清零（丢失 `>12.7M` 有效 LAS 深度与 `>12.1M` 融合法向）。物理上 `a > 4.0`（激光远于单目）对应穿玻璃风险须严守，而 `a < 0.20`（激光严格近于单目）在具备海量实测法向与相对几何一致性时绝非穿玻璃。
  2. **`日本` 8/2035 零深度帧（`00260-L..00268-L`、`00634-R`、`00798-L`、`00800-L`、`00906-L`、`00921-R`）**：密集多层竹林/灌木中激光穿透前景叶片射向后方树干使 `d_las / raw_dist` 严重右偏双峰，朴素 `median` 被拖入两峰间低密度谷底，导致地面与主干真实集群被迫落出 `[-0.55, +0.45]` 窗口，整帧有效率跌至 `18.6%–24.8%` 触发 `0.25` 诚实门控清零。
- **根因改造（严格保留原 `MinFrameVerifiedLasRatio = 0.25` 诚实门控与 `FrameScaleMax = 4.0` 防穿玻璃上界，零放宽阈值）**：
  - [src/geometry/monocular.cpp](../src/geometry/monocular.cpp)：① 对 `a ∈ [0.05, 0.20)` 引入 `extended_closeup` 几何自验门控——仅当存在 `>= 1024` 颗非透视非致盲实测 LAS 法向确认样本（`n_las · n_geo >= 0.50`）、相对深度内点率 `>= 70%` 且对数残差 `MAD <= 0.25` 时放行；② 对 `[0.20, 4.0]` 内中位数内点率 `< 50%` 的偏态/双峰帧引入 O(N) 1D 滑动窗口共识众数（`consensus_mode`，需 `>= 4096` 内点且内点较中位数净增 `>= 15%`）锁回主导表面，在 `las_alignment` 记录 `scale_regime` / `extended_scale_*`。
  - [src/geometry/supervision.cpp](../src/geometry/supervision.cpp)：监督请求新增 `las_verification_version = 2`。同步更新 [docs/supervision.md](supervision.md)、[docs/cache.md](cache.md)、[docs/output.md](output.md)。
  - [tests/test_geometry_supervision.cpp](../tests/test_geometry_supervision.cpp)：新增 `Monocular_ExtendedCloseupScaleAndHighSupportFoliageGate` 覆盖 `extended_closeup` 正反例（含双峰塌缩/少样本/无 LAS 法向/`a > 4.0` 穿玻璃反例）、`consensus_mode` 多层穿透恢复及 `< 25%` 诚实门控守卫（总单测 `115` 项）。
- **验证与 `GeosunSplat 10k --eval` 单变量 A/B（[work/a6-20261227](../work/a6-20261227)，Dev & Delivery `/W4` 零新增告警、CTest 2/2 PASS）**：
  - **`涵洞`（832 图）**：零深度帧 **`23 → 0`**（全部 23 帧通过 `extended_closeup`，内点率 `94.1%–99.7%`，单帧有效率 `91.8%–98.3%`），有效深度 **`+12.74M px`**（`486.84M → 499.59M`），融合 LAS 法向 **`+12.16M px`**（`464.14M → 476.30M`），`check` PASS。
  - **`日本`（2035 图）**：零深度帧 **`8 → 0`**（全部 8 帧经 `consensus_mode` 恢复至 `vr = 0.287–0.415 >> 0.25`，无需放宽 0.25 门控；全场景共 `53` 帧触发 `consensus_mode`，**`53/53` 帧深度与融合法向双项严格单调递增、零退化**），有效深度 **`+2.34M px`**（`598.50M → 600.84M`），融合 LAS 法向 **`+1.78M px`**（`288.78M → 290.56M`），`check` PASS。
  - **下游 `GeosunSplat 10k --eval` 单变量 A/B（`涵洞`，seed=42，`A5 基线 vs A6`，104 验证视图）**：
    - **直接救回的零深度验证视角（`n=3`：`00179-R`、`00411-L`、`00411-R`）**：**SSIM `0.3880 → 0.4029`（`+0.0149`）**、**法向误差 `11.053° → 7.198°`（`-3.855°` / `-34.9%`）**、**深度 `absrel 0.0253 → 0.0179`（`-29.2%`）**、`depth_std_p90 -2.5 mm`（其中 `00179-R` 单帧 PSNR `+0.361 dB`、SSIM `+0.0290`、法向 `-2.66°`、`depth_absrel -38.8%`）。
    - **弯道邻域（`n=6`）**：**SSIM `+0.0078`**、**法向误差 `10.024° → 8.013°`（`-2.012°` / `-20.1%`）**、**`depth_absrel -21.3%`**；全场景（`n=104`）几何全线改善（法向 `11.40° → 11.25°`、深度 `std_p90 -2.6 mm`），全局 `Photo-Aligned PSNR` 基本持平（`-0.021 dB`，源自主灯 `CameraLightGrid` 全局近距锚点范围微移对远端 R 帧曝光的 10k SGD 扰动）。

---

## 59. Phase B 系统性能第一性原理优化（2026-12-27）

### B1. 导出阶段单遍 LAS 扫描与跨阶段 `LasSurfelCache` 复用（零重复扫盘/去重/法向估计）

- **根因诊断**：
  1. 完整冷启动导出中，`BuildStaticMasks` 先完整读取整份 LAS、执行 `LasDriftWarp`、可选 CUDA 体素去重（如 `厦门室内` 221M→56.8M）、分片与 `EstimateSurfels` PCA 法向估计，随后直接销毁 `LasSurfelCache`；紧接着 `PrepareSupervisionLasProjections` 仅因接入 `DynamicLasFilter`，再次重复整份 LAS 读取、`LasDriftWarp`、体素去重、分片与全部面元法向估计，造成整份 LAS 双倍磁盘 I/O 与 GPU 计算浪费。
  2. 在体素去重场景（`厦门室内` 221M→56.8M）下，v1 初测对体素内 GPS 跨度采用启发式时长截断（`max_t - min_t <= 1.2 s` 否则置 `NaN` 跳过动态过滤），导致站立超过 `1.2 s` 的静态/缓行行人逃逸过滤并在 `00145-L` 等帧留下漂浮鬼影面元，经 `CleanLasDepth` 擦空背后真实墙地（`-123k px`，全场景 `-0.68%`）。第一性原理根治方案为**透传每体素精确观测时间区间 `[min_t, max_t]`（`Vec2f`）**，仅当区间两端点均落入动态剔除条件时才剔除该体素：零启发式时长阈值、不合成未观测时间戳、可剔除任意驻留时长的站立行人，同时严格保住多通次静态墙地。
- **架构改造**：
  - [src/gpu/device.h](../src/gpu/device.h) / [src/gpu/supervision_kernels.h](../src/gpu/supervision_kernels.h) / [src/gpu/supervision_cuda.cu](../src/gpu/supervision_cuda.cu)：新增 `Vec2f`；`DedupVoxelCentroids` 与 `SlabSurfels` 支持透传每面元精确 `[min_t, max_t]` 区间（`VoxelAccumTimed` 48 B POD 严格保持去重重心位级一致，分片按单元格重排 1:1 写入 `las-surfel-gps.cache`）。
  - [src/geometry/dynamic_las_filter.h](../src/geometry/dynamic_las_filter.h) / [src/geometry/dynamic_las_filter.cpp](../src/geometry/dynamic_las_filter.cpp)：抽出共享点判定 `ClassifyPoint`，新增线程安全只读 `FilterPointsConst`、时钟预探 `PrepareClockModeFromRelIntervals` 与精确区间过滤 `FilterRawPointsFromRelIntervals`（静态点首次测试即短路退出）。
  - [src/io/las.h](../src/io/las.h) / [src/io/las.cpp](../src/io/las.cpp)：`LasReachData` 增加 `gpstime_file` / `gps_t0` / `has_gps_time` 及 RAII 清理；`ExportLasPly` 支持可选 `reach_point_filter` 回调即时过滤 `reach_cache` 分块（零 `io/las -> geometry` 反向依赖）。
  - [src/geometry/supervision.h](../src/geometry/supervision.h) / [src/geometry/supervision.cpp](../src/geometry/supervision.cpp) / [src/export/bundle_export.cpp](../src/export/bundle_export.cpp)：`BuildStaticMasks` 在缓存未命中时构建可复用 `LasSurfelCache`（保留 `LasReachData` 与 `las-surfel-gps.cache`）并直接移交 `ExportBundle`；`ExportBundle` 以 `std::shared_ptr<DynamicLasFilter>` 统一共享时钟状态，同步探测后立即履行 `reach_promise` 供 `ExportLasPly` 并发消费，同时在 `las_proj_job` 中调用 `ApplyDynamicFilter`（限核 `clamp(workers/3, 2, 6)` 防 CPU 争抢）按 4M 块对常驻/磁盘面元原地置哨兵 `radius = -1.f` 并仅回写变更块，完成后自动清零全部临时缓存。同步更新 [docs/supervision.md](supervision.md) 与 [docs/cache.md](cache.md)。
  - [tests/test_common.h](../tests/test_common.h) / [tests/test_geometry_supervision.cpp](../tests/test_geometry_supervision.cpp) / [tests/test_main.cpp](../tests/test_main.cpp)：新增 `Supervision_SinglePassSurfelReuseAndDynamicFilterParity`（覆盖 `DedupVoxelCentroids` 区间与无时戳位级等价、`SlabSurfels` 区间重排对齐、`gpu_resident` 与 `disk_streaming` 双模式单遍复用 + PLY + 动态过滤一致性及临时目录清空、以及 `3.0 s` 站立行人剔除 vs 多通次静态墙保真，总单测 `116` 项）。
- **验证与三实景 A/B 回归（[work/b1-20261227](../work/b1-20261227)，Dev & Delivery `/W4` 零新增告警、CTest 2/2 PASS、三景 `check = PASS`、scratch 全 `CLEAN`）**：

| 场景（点云规模 / 特性） | 方案 | 监督 LAS 投影（`las_proj`） | 动态滤波复用耗时 | `PLY + supervision` 耗时 | PLY 点数差 | 有效深度像素差（vs 基线） | 有效法向像素差 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`厦门室内`**（221M / 5mm 去重 + `LasDriftWarp`） | 基线 A5（双遍扫盘） | `119.07 s` | — | `~147 s` | `1,495,567` | `559,225,546` | `636,319,046` |
| | B1 v1（`1.2s` 截断） | `44.69 s` (`2.66×`) | `1.88 s` | `86.81 s` | `0` | `-0.6788%`（`00145-L -123k`） | `+0.0000%` |
| | **B1 v2（精确 `[min_t, max_t]`）** | **`43.58 s` (`2.73×`, `-75.5 s`)** | `4.43 s` | **`89.79 s`** | **`0`** | **`-0.1358%`**（`00145-L -8.6k`） | **`+0.0000%`** |
| **`篮球场`**（57M / 非去重室外） | 基线 / `cache-hit` | `40.05 s` | — | `56.89 s` | `2,498,329` | `246,092,052` | `336,527,402` |
| | **B1 单遍复用** | **`14.06 s` (`2.85×`, `-26.0 s`)** | `2.75 s` | **`41.72 s` (`-15.2 s`)** | **`0`** | **`-0.0021%`** | **`+0.0000%`** |
| **`日本`**（64M / 2035 图 + `LasDriftWarp` v2 `se3`） | 基线 / `cache-hit` | `161.45 s` | — | `177.49 s` | `2,490,191` | `600,841,012` | `1,237,918,751` |
| | **B1 单遍复用** | **`101.76 s` (`1.59×`, `-59.7 s`)** | `3.02 s` | **`157.35 s` (`-20.1 s`)** | `-47` | **`-0.1336%`**（仅竹叶 PCA 破平） | **`+0.0102%`** |

  - 注：`cache-hit` 回退路径在 `篮球场` 与 `日本` 均实测与 A5/A6 基线 `100.0000%` 逐像素/逐毫米一致；`日本` 复用路径中所有刚性建筑/路面/护栏表面 `< 0.5 mm` 完全一致，`-0.1336%` 仅来源于 `Slab 0/1` 起点微移在各向同性竹叶上的零均值 PCA 破平。

### B2. `RefineOutdoorSkyBoundary`（`pass3_sky`）全 CUDA 池化加速

- **根因诊断**：
  - `StaticMasks` Pass 3 期间 GPU 完全空闲，而 16 核 CPU 在每张室外图的半分辨率 ROI（`~2000×1400`）上串行执行 2 次 `DistanceTransformL2`、7 次 `BoxFilterF64`（`LocalColorStats`）、`p_prior`、`p0` 对数几率、17 次 `BoxFilterF32` + 3×3 双精度 Cramer 求逆（`GuidedFilterColor`）与树冠孔隙候选检测，产生 20+ 张临时图像反复抖动 DRAM 带宽，成为室外导出最重 CPU 热点（`篮球场` `pass3_sky = 416.9 s` CPU / `pass3 = 32.0 s` 墙钟；`日本` `pass3_sky = 943.6 s` CPU / `pass3 = 88.7 s` 墙钟）。
- **架构改造**：
  - [src/gpu/sky_refine_cuda.h](../src/gpu/sky_refine_cuda.h) / [src/gpu/sky_refine_cuda.cu](../src/gpu/sky_refine_cuda.cu) / [CMakeLists.txt](../CMakeLists.txt)：新增按显存预算自适应并发度（默认至多 3 流、按需懒扩容零逐图 `cudaMalloc`、零逐图额外 H2D/D2H）的 `SkyRefineGpuWorkspace` 与 `SkyRefineGpuPool`，在 GPU 单流内完成：① 二值列扫描 + 16×16 共享内存转置 + 100% 合并访存的精确 Felzenszwalb–Huttenlocher L2 距离变换（含 1-px 零边界与无边界两路）；② 融合掩码/种子分类与块归约早退判定；③ FP64 4× 块累加与可分离 `BoxFilterF64` 局部颜色统计；④ 融合输入乘法与尾项减法的共享内存可分离 `BoxFilterF32`（`Reflect101`）、`p0` 对数几率、支持 `allow_half_sub`（精确浮点 Area 降采样）与直推双路的 `GuidedFilterColor`（3×3 原地 FP64 Cramer 求逆）及融合 `alpha_sky` + 救回后 `mask_is_255` + `pore_cand` 计数核，仅回传紧凑 `alpha_sky` + 1 字节位标掩码供 CPU 执行极稀疏树冠孔隙连通域与全分辨率回填。
  - [src/geometry/static_masks_internal.h](../src/geometry/static_masks_internal.h) / [src/geometry/static_masks.cpp](../src/geometry/static_masks.cpp) / [src/geometry/static_masks_sky.cpp](../src/geometry/static_masks_sky.cpp)：仅在 `context.keep_sky == true` 的 Pass 3 生命周期内创建并销毁 `SkyRefineGpuPool`（室内零显存占用），统一收口 `use_half` 与 `!use_half` 两条路径并彻底删除 550+ 行重复 CPU `LocalColorStats` / `GuidedFilterColor` 实现。
  - [tests/test_geometry_supervision.cpp](../tests/test_geometry_supervision.cpp) / [tests/test_common.h](../tests/test_common.h) / [tests/test_main.cpp](../tests/test_main.cpp)：新增 `StaticMasks_SkyRefineCudaParityAndPoolConcurrency`，对照独立 CPU 参考实现校验奇数/偶数维度、直推/半采样引导滤波、备用前景种子回退、微小天空早退及 8 线程 `SkyRefineGpuPool` 并发位级确定性（总单测 `117` 项）。
- **验证与双室外实景 A/B 回归（[work/b2-20261227](../work/b2-20261227)，Dev & Delivery `/W4` 与 NVCC 零新增告警、CTest 2/2 PASS）**：

| 场景（图像数） | 方案 | `pass3_cpu(sky)` | `pass3` 墙钟 | `Export static masks` | `edge_to_sky` / `edge_to_static` | 抽样全分辨率掩码 PNG 差异 | 监督深度 / 法向像素差 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`篮球场`**（536 图） | B1（CPU 天空细化） | `416.92 s` | `32.04 s` | `60.50 s` | `958` / `1,899,375` | — | `246,086,987` / `336,527,453` |
| | **B2（CUDA 池化）** | **`62.20 s` (`6.70×`)** | **`8.39 s` (`3.82×`)** | **`31.39 s` (`-29.1 s`)** | **`958` / `1,899,380`** (`+5 / 6.43B px`) | **`0 / 504M px (0.000000%)`** | **`0` / `0`**（`check = PASS`） |
| **`日本`**（2035 图） | B1（CPU 天空细化） | `943.61 s` | `88.71 s` | `209.41 s` | `3,156` / `19,166,388` | — | — |
| | **B2（CUDA 池化）** | **`193.65 s` (`4.87×`)** | **`38.06 s` (`2.33×`, `-50.6 s`)** | **`170.54 s` (`-38.9 s`)** | **`3,156` / `19,166,377`** (`-11 / 26.37B px`) | **`0 / 531M px (0.000000%)`** | `StaticMasks` 全量完结* |

  - 注*：`日本` 在 `StaticMasks` 100% 完结并落盘后，于写交付 `images/` 阶段因 `D:` 盘剩余空间耗尽（仅剩 `1.31 GiB`）中断，中断残余 `pre.pending` 已清理；全 2035 帧 `static_masks` 产物与计时均完整留存于 [work/b2-20261227/日本/work](../work/b2-20261227/日本/work) 并实测 `99.99999996%` 像素一致。

### B3. I/O、无损内部掩码缓存、源采样匹配 JPEG 与监督导出后处理热路径优化

- **根因诊断**：
  1. 内部工作目录掩码（`cache/masks`、`cache/static_masks`、`rig_mask_{0,1}`）仅由 `GeosunPre` 内部读写，却反复用 libpng+zlib 压缩/解压 12MP 稀疏语义图，造成 `masks` 写入与 `StaticMasks` Pass 1/Pass 3 读写的无谓 CPU 开销。
  2. 实查全部 5 套实景相机原图 SOF0 头部确认均为原生 `4:2:0` 色度采样，而 `ExportNormalizedJpeg` 强制升采为 `Q=97 4:4:4`，无增量色度信息却令交付 `images/` 体积膨胀 `50%`、编解码色度 DCT 计算量翻倍；随后 `ExportSupervision` 又立即重新全分辨率解码刚刚写出的 12MP JPEG 仅用于缩放到 `1008×1008` 与 `1024` 监督网格。
  3. 解除 `photo_and_mask_wait` 后，实测暴露 `ExportSupervision` 写盘池（`result_write_wait`）成为新主导瓶颈（`日本 60.25 s`、`厦门室内 22.42 s`、`篮球场 19.01 s`）：`MorphRectImpl` 垂直列扫在 `w = 1024` 处触发 Power-of-2 L1D 缓存组冲突抖动；`BuildUpperGeoNoLasGrid` 对 12MP `full_mask` 重复执行 `DownsampleEqMaskOrRoi`；`FuseLasNormals` 5×5 邻域跨 4 个分散数组（29 MB/线程）引发 L3 抖动；`BuildPhotometricBlindMask` 与 `Resize` 分配巨型中间缓冲；`BuildFullResSkyRimMask` 全图遍历无天空行。
- **架构改造（零旧路径兼容、100% 保持交付标准 PNG 掩码与算法等价）**：
  - [src/core/image.h](../src/core/image.h) / [src/io/scene.h](../src/io/scene.h) / [src/io/scene.cpp](../src/io/scene.cpp)：新增 `ImageReadMode::ColorHalfRgb`（libjpeg-turbo 1/2 SIMD IDCT 直出 RGB）与无损单通道 RLE 内部掩码格式 `.gsmk`（魔数 `GSMK\0\0\0\1`、8 字节字宽加速编码与 `memset` 解码，严格校验维度/截断；`ImageHeader` 严格限定仅 `.gsmk` 扩展名放行，交付 `.png` 掩码不受影响）；全部内部 `cache/masks`、`cache/static_masks` 与 `rig_mask_{0,1}` 切换为 `.gsmk`（涉及 [frontend.cpp](../src/frontend/frontend.cpp)、[static_masks.cpp](../src/geometry/static_masks.cpp)、[dynamic_las_filter.cpp](../src/geometry/dynamic_las_filter.cpp)、[crop.cpp](../src/io/crop.cpp)）。
  - [src/core/image_ops.h](../src/core/image_ops.h) / [src/core/image_ops.cpp](../src/core/image_ops.cpp)：`Resize` 改为 L1/L2 行环形滑窗（~72 KB 替代 43 MB）；新增单遍读源行的 L1 缓存双目标面积降采样 `ResizeDualAreaRgbU8`（与两次 `Resize(Area)` 位级一致）；`Morph1DLine` 增 `k <= 9` 内域 AVX2 直算、`MorphRectImpl` 垂直通次全面替换为行主序扫描（`kh <= 9` AVX2 直算 + `kh > 9` 行主序 van Herk / Gil-Werman 块前后缀，消除 `w = 1024` 步长 L1 冲突）。
  - [src/io/crop.h](../src/io/crop.h) / [src/io/crop.cpp](../src/io/crop.cpp)：`ExportNormalizedJpeg` 记录并沿用源图 JPEG 色度采样因子（`4:2:0` 保 `4:2:0`、`4:4:4` 保 `4:4:4`），默认 `jpeg_quality = 95`（记入 `request.photometric_normalization` 的 `jpeg_quality = 95`、`chroma_subsampling = "source_matched"`），并在压缩前热态回调 `on_normalized_rgb`。
  - [src/geometry/supervision.h](../src/geometry/supervision.h) / [src/geometry/supervision.cpp](../src/geometry/supervision.cpp) / [src/geometry/monocular.cpp](../src/geometry/monocular.cpp) / [src/export/bundle_export.cpp](../src/export/bundle_export.cpp)：新增 `SupervisionPhotoSink` + `SupervisionPrecomputedPhotos`（RAII 清理 `.las_scratch/sup_photos.bin`），在照片归一化热态用 `ResizeDualAreaRgbU8` + 5 行滑窗 `BuildPhotometricBlindMask` 一次生成 `1008×1008` 输入与位打包致盲掩码（非归一化直通帧走 `ColorHalfRgb`）；`BuildStaticAndAllowedMasks` 复用 `raw_ignore_grid` 删除 `DownsampleEqMaskOrRoi` 12MP 冗余扫描；`FuseLasNormals` 改为 28 B 紧凑 AoS 与安全快速对数边界剪枝；`BuildFullResSkyRimMask` 按天空活跃行带剪枝；`ExportSupervision` 预建目录、每帧单次计算 `r_neg` 并将 `write_workers` 上限放宽至 `clamp(hw-2, 4, 22)`（`photo_workers` 至 16）。同步更新 [docs/cache.md](cache.md) 与 [docs/output.md](output.md)。
  - [tests/test_core_io.cpp](../tests/test_core_io.cpp) 等：新增 `CoreIo_GsmkMaskCodecAndPrecomputedSupervisionPhotos`（覆盖 `.gsmk` 编解码与伪装 `.png` 拒止、源采样匹配 JPEG、RAII 清理、`ResizeDualAreaRgbU8` 位级一致、`MorphRectImpl` U8/F32 × `k=1..15` × 3 边界模式暴力对照及 `BuildFullResSkyRimMask` 多带暴力对照；总单测 `118` 项，Dev & Delivery `/W4` 零新增告警、CTest 2/2 PASS）。
- **实景端到端速度与体积对比（[work/b3-20261227](../work/b3-20261227)，三景 `check = PASS`、scratch 全 `CLEAN`）**：

| 场景（图像数） | 方案 | `StaticMasks`（`pass3_write`） | `photos_masks` | `photo_and_mask_wait` | `result_write_wait` | `Supervision` 总耗时 | `images/` 体积 | `cache/masks` 体积 | 深度 / 法向像素差 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`厦门室内`**（878 图） | B2 (`Q=97 4:4:4`, PNG 缓存) | `106.74 s` (`8.34 s`) | `29.79 s` | `37.41 s` | `5.22 s` | `67.1 s` | `2236.3 MB` | `108.1 MB` | 基线（`PLY Δ=0`） |
| | B3 v1 (`.gsmk` + `Q=95` + PhotoPipe) | `108.06 s` (`3.45 s`) | `40.97 s` | **`0.92 s` (`40.6×`)** | `22.42 s` | `48.39 s` | **`1490.0 MB (-33.4%)`** | **`19.4 MB (-82.1%)`** | `+0.0575% / +0.0029%` |
| | **B3 完整版（+WritePool/Morph 优化）** | — (`cache-hit`) | **`34.67 s`** | **`0.67 s` (`55.8×`)** | **`7.37 s` (`-15.1 s`)** | **`37.91 s` (`1.77×`, `-29.2 s`)** | **`1490.0 MB (-33.4%)`** | **`19.4 MB`** | 与 `cache-hit` 位级一致 |
| **`篮球场`**（536 图） | B2 (`Q=97 4:4:4`, PNG 缓存) | `31.39 s` (`5.39 s`) | `26.36 s` | `26.31 s` | `0.52 s` | `41.5 s` | `2532.6 MB` | `81.1 MB` | 基线（`PLY Δ=-1`） |
| | B3 v1 | `35.44 s` (`2.31 s`) | `25.07 s` | **`0.30 s` (`88.6×`)** | `19.01 s` | `33.17 s` | **`1696.1 MB (-33.0%)`** | **`35.1 MB (-56.7%)`** | `-0.0284% / -0.0659%` |
| | **B3 完整版（+WritePool/Morph 优化）** | — (`cache-hit`) | `36.16 s`* | **`0.76 s`** | **`9.58 s` (`-9.4 s`)** | **`27.38 s` (`1.52×`, `-14.1 s`)** | **`1696.1 MB (-33.0%)`** | **`35.1 MB`** | 与 `cache-hit` 位级一致 |
| **`日本`**（2035 图） | B2 / `regression-20261226` | `170.54 s` (`24.94 s`) | — | `204.76 s` | `1.54 s` | `278.0 s` | `11102.3 MB` | — | — |
| | B3 v1 | **`146.53 s` (`11.23 s`, `-24.0 s`)** | `120.55 s` | **`2.23 s` (`91.9×`)** | `60.25 s` | `112.28 s` | **`6799.7 MB (-38.8%, -4.3 GB)`** | `145.2 MB` | 完整通过 `check` |
| | **B3 完整版（+WritePool/Morph 优化）** | — (`cache-hit`) | **`109.59 s` (`-11.0 s`)** | `9.56 s` | **`30.29 s` (`-30.0 s`)** | **`100.21 s` (`2.77×`, `-177.8 s`)** | **`6799.7 MB (-38.8%)`** | `145.2 MB` | 与 `cache-hit` 位级一致 |

  - 注*：`篮球场` B3 完整版因复用 `static_masks` 缓存触发并发全量 LAS 扫描，`photos_masks` 略受 CPU 争抢；`厦门室内` `masks` 阶段另由 `24.84 s` 降至 `18.53 s`（`-25.4%`）。
- **下游 `GeosunSplat 10k --eval` 强制验收 A/B + `--eval-only` 同真值交叉评测（`Q=95 4:2:0` vs `Q=97 4:4:4`，[work/b3-20261227/splat_ab](../work/b3-20261227/splat_ab)，`seed=42`，`test_every=8`）**：

| 场景（验证视图数） | 训练数据 / 评测真值 | 10k 墙钟 | PSNR (dB) | Aligned PSNR | Photo-Aligned PSNR | SSIM / Aligned SSIM | `normal_angle` / `depth_absrel` |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`厦门室内`**（110 视图） | `Q=97 4:4:4` 自评 | `160.58 s` | `21.6965` | `21.8073` | `23.1271` | `0.8687 / 0.8717` | `5.1378°` / `0.0096` |
| | **`Q=95 4:2:0` 自评** | **`159.51 s`** | **`21.7181 (+0.022)`** | **`21.8299 (+0.023)`** | **`23.1530 (+0.026)`** | **`0.8688 / 0.8718`** | **`5.1295°` / `0.0095`** |
| | `Q=97` PLY → `Q=97 4:4:4` GT | — | `20.9729` | `21.0726` | `22.7587` | `0.8635 / 0.8666` | `5.1378°` / `0.0096` |
| | **`Q=95 4:2:0` PLY → `Q=97 4:4:4` GT** | — | **`20.9628 (-0.010)`** | **`21.0625 (-0.010)`** | **`22.7775 (+0.019)`** | **`0.8635 / 0.8665`** | **`5.1370°` / `0.0095`** |
| **`篮球场`**（67 视图） | `Q=97 4:4:4` 自评 | `176.74 s` | `18.3387` | `18.5210` | `19.3106` | `0.5719 / 0.5852` | `11.6669°` / `0.0060` |
| | **`Q=95 4:2:0` 自评** | **`175.47 s`** | **`18.3208 (-0.018)`** | **`18.5038 (-0.017)`** | **`19.3207 (+0.010)`** | `0.5712 / 0.5846` | **`11.6635°` / `0.0060`** |
| | `Q=97` PLY → `Q=97 4:4:4` GT | — | `17.9521` | `18.1152` | `18.7598` | `0.5525 / 0.5653` | `12.3967°` / `0.0089` |
| | **`Q=95 4:2:0` PLY → `Q=97 4:4:4` GT** | — | **`17.9166 (-0.036)`** | **`18.0786 (-0.037)`** | **`18.7204 (-0.039)`** | **`0.5522 / 0.5650`** | **`12.3879°` / `0.0088`** |

  - **验收结论**：同真值（`Q=97 4:4:4`）离线交叉评测确认 `Q=95` 源采样匹配 JPEG 零视觉质量退化（PSNR 差 `-0.010.. -0.036 dB`、SSIM 差 `0.0000..-0.0003`，双景几何法向与深度误差均微幅优于基线），同时交付照片体积缩减 **`33.0%–38.8%`**（`日本` 单景直省 **`4.3 GB`**），通过 B3 强制验收门控并保留为默认导出策略。

### B4. 前端流水线、SfM 热点与全量 LAS 复核系统提速

- **根因诊断**：
  1. `cleanup` / `align` 的全量 LAS 复核 `RecheckLasSupportDistances` 沿用单线程 `ScanLas` 解包每条记录的 `gps_time`/`rgb` 与 `std::unordered_map` 链表哈希查找，221M 点云（`厦门室内`）复核需 `13.85 s`。
  2. `SfM` 启动 `LoadFeatures` 串行读取每帧 ~3.1 MB 完整特征文件（实际仅需 20 B/点像素坐标与 3 B/点颜色，97% 读取为丢弃的 float32 描述子）；`Tracks::Tracks` 在并查集合并中反复查询 `std::unordered_map`、`std::upper_bound` 并按值拷贝图像集合向量；`GuidedDensifyTracks` 单线程逐点执行 `FindGuidedMatches` 与 `RefinePoint`。
  3. 前端 `ImageReader::LoadOne` 解码 BGR 后再对 12MP 像素做 `SwapRedBlueInPlace`、`Crop` 中间拷贝与主线程 36 MB `memcpy` 进 pinned 缓冲（并顺带发现并根治 `MakeFeatures` 第 1689 行漏掉 A4 `mv == 64` 静态可移动候选的校验不一致缺陷）；`MakeMatches` 串行阻塞等待单批 `Predict` D2H 同步，且 `FeatureCache` 上限固定 `256` 并常驻宿主 3.2 MB `FeatureSet` 引发大场景重复换出与流同步停顿。
  4. **实测证伪的线性求解器假设（记录以防重复踩坑）**：在 `SolveGlobalPositions` 中实测替换 `DENSE_SCHUR + CUDA`（`<= 6000 cols`）为 `SPARSE_SCHUR (EIGEN_SPARSE)` 或 `ITERATIVE_SCHUR (SCHUR_JACOBI)` 后，因室内外回环轨迹造成高 Schur 填充，单线程 `SPARSE_SCHUR` 退化至 `89.24 s`（`6.2×` 慢）、`ITERATIVE_SCHUR` 退化至 `20.69 s`（`1.44×` 慢），证实原精确 FP64 `DENSE_SCHUR + CUDA`（`14.36 s` / `2.53 s` / `1.52 s`）已是最优求解路径，故保留原求解器并仅合入 `O(1)` 时间戳数组轨迹去重。
- **架构改造（零旧路径兼容、保持确定性输出与严格异常安全）**：
  - [src/io/las.cpp](../src/io/las.cpp)：重构 `RecheckLasSupportDistances` 为扁平开放定址 2 次幂哈希表 + CSR 连续查询索引、紧凑原始 `int32` 包围盒预剔除（`±1.5 * cell_size`）、预计算仿射矩阵 `M_scale * raw + t_local`、双缓冲异步 1M 记录原始字节流读取（仅解析 `raw[3]` + `classification`，零 `gps_time`/`rgb` 解包）、`ParallelFor`（至多 16 线程）分片扫描及全解析即刻早停。
  - [src/io/cache.h](../src/io/cache.h) / [src/io/cache.cpp](../src/io/cache.cpp) / [src/sfm/reconstruction.cpp](../src/sfm/reconstruction.cpp)：新增 `ReadFeaturePixelsAndColors`（校验魔数/版本/维度/精确文件长度后跳过描述子与检索向量），`LoadFeatures` 改为 `ParallelFor` 并行读取；`Tracks::Tracks` 全面消除 `std::unordered_map` / `std::upper_bound` / 深拷贝，改用扁平 `feat_img`、`comp_imgs`、单复用 `merged` 缓冲与扁平 `root_to_track`。
  - [src/sfm/global_sfm.cpp](../src/sfm/global_sfm.cpp) / [src/sfm/guided.cpp](../src/sfm/guided.cpp)：`SolveGlobalPositions` 轨迹去重由 $O(L^2)$ 改为 $O(1)$ 时间戳数组；`PointDescriptors::Cosine` 4 路展开；`FindGuidedMatches` 按 512 点确定性分块并行；`GuidedDensifyTracks` 去重互不相交 `(old_feat, pid)` 提案后多线程并行执行 `RefinePoint` + 重投影校验并按确定性顺序提交/回滚。
  - [src/gpu/preprocessing.h](../src/gpu/preprocessing.h) / [src/gpu/preprocessing_cuda.cu](../src/gpu/preprocessing_cuda.cu) / [src/gpu/inference.h](../src/gpu/inference.h) / [src/gpu/inference_trt.cpp](../src/gpu/inference_trt.cpp) / [src/frontend/frontend.cpp](../src/frontend/frontend.cpp)：`ImagePreprocessor` 双缓冲 `host[2]/copied[2]` + `UploadPinned`/`WaitUpload`；`Models::Predict` 支持可选 `ComputeEvent* async_done` 异步 D2H 事件；`ImageReader::LoadOne` 直出 `ColorRgb`/`ColorHalfRgb` 并在后台线程直接拷入回收页锁 `HostBuffer`；`MakeFeatures` 使用 `UploadPinned` + `in_flight_pinned` + `FeatureStreamGuard` RAII 并同步修复 `mv == 255 || mv == 64` 门控；`FeatureCache` 上传后即释放宿主 `FeatureSet` 并动态扩容至 `1024`；`MakeMatches` 双缓冲 `batch_bufs[2]` + `InFlightBatch[2]` 重叠批 `k` GPU 推理与批 `k-1` CPU 提取/入队（严格 FIFO 归档顺序）。
  - [tests/test_core_io.cpp](../tests/test_core_io.cpp) 等：新增 `CoreIo_B4RecheckLasFeaturesAndTracksParity`（覆盖 `ReadFeaturePixelsAndColors` 校验与截断报错、旋转+平移变换 LAS + 噪声/保留位 `RecheckLasSupportDistances` 暴力等价与早停、扁平 `Tracks` 冲突拒绝与合并；总单测 `119` 项，Dev & Delivery `/W4` 与 NVCC 零新增告警，CTest `2/2` PASS）。
- **三实景端到端验证（[work/final-regression-20261227](../work/final-regression-20261227)，对照 §57 [work/review-regression-20261226](../work/review-regression-20261226) 与 §55 基线，三景 `check = PASS`）**：

| 场景（图像数 / LAS） | `features` | `matches` (`wait`) | `sfm`（`cache_read` / `track` / `densify`） | `cleanup`（`recheck`） | `export` | 全流程总墙钟（相对 §57 / §55） | 注册 / 重投影 (`med/p90 px`) / 平面 `p90` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`小场景`**（296 / 24M） | `15.21 → 13.59 s` (`-10.6%`) | `18.03 → 17.72 s` (`0.16 → 0.10 s`) | `11.55 → 9.88 s` (`0.83→0.007` / `0.65→0.37` / `1.26→0.98 s`) | `4.59 → 4.05 s` (`0.90 → 0.29 s`, **`3.13×`**) | `52.04 → 46.20 s` | **`114.3 s`**（`-10.8 s` / **`1.67×`**） | `296/296` / `0.740/1.828` / `13 mm` |
| **`篮球场`**（536 / 57M） | `25.65 → 23.49 s` (`-8.4%`) | `36.57 → 36.07 s` (`0.21 → 0.08 s`) | `19.33 → 16.64 s` (`1.55→0.010` / `2.15→1.33` / `2.62→1.98 s`) | `9.19 → 6.59 s` (`3.75 → 0.99 s`, **`3.78×`**) | `117.00 → 94.45 s` | **`213.5 s`**（`-32.0 s` / **`1.65×`**） | `536/536` / `0.618/1.660` / `14 mm` |
| **`厦门室内`**（878 / 221M） | `42.26 → 38.45 s` (`-9.0%`) | `70.19 → 69.18 s` (`0.69 → 0.23 s`) | `53.71 → 45.11 s` (`2.58→0.015` / `3.60→2.25` / `5.48→3.39 s`) | `18.91 → 8.65 s` (`13.85 → 3.55 s`, **`3.90×`**) | `262.19 → 218.73 s` | **`445.1 s`**（`-69.6 s` / **`1.69×`**） | `878/878` / `1.012/2.234` / `40 mm` |

---

## 60. Phase A + Phase B 合并终态 9 场景全回归与 OEM 交付闭环验证（`v2` `41f29f3`，2026-12-27）

- **回归基线与范围**：使用合入全部 Phase A（A1–A6）与 Phase B（B1–B4）的最终 `v2` 构建（`41f29f3`，Dev & Delivery 双构建 `/W4` 与 NVCC 零新增告警、CTest `2/2` 共 `119/119` 单测 PASS），在独立目录 [work/final-regression-20261227](../work/final-regression-20261227) 上对 **9 个代表性实景**（共 `7,065` 张图像，覆盖封闭室内、室外开阔、远距电力、主动补光暗隧、多房间弯曲 SLAM、玻璃展厅、长户外 3D 弯曲竹林）执行完整端到端 `geosunpre run --debug` + `geosunpre check`，对照 §55 升级前基线（[work/regression-20261226](../work/regression-20261226)）：

| # | 场景（图数） | 端到端耗时（§55 → 终态 `v2`） | 提速比 | 注册率 | `cleanup.used` | 重投影 `med/p90` (px) | 平面 `med/p90` (mm) | `photometric` / 漫反射重着色覆盖率 | 零深度帧 | `LasDriftWarp` | 交付体积（GB） | `check` |
| :-: | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **`小场景`** (`296`) | `191 → 114 s` | **`1.67×`** | `296/296` | `T → T` | `0.735/1.817 → 0.740/1.828` | `3.0/13.1 → 3.0/13.1` | `T` / `87.5% → 98.2%` | `0 → 0` | `off` | `1.36 → 1.07` | **PASS** |
| 2 | **`展厅`** (`588`) | `305 → 208 s` | **`1.47×`** | `588/588` | `T → T` | `0.842/2.013 → 0.843/2.015` | `4.0/15.5 → 4.0/15.5` | `T` / `72.6% → 89.0%` | `0 → 0` | `off` | `2.61 → 2.06` | **PASS** |
| 3 | **`友好医院`** (`594`) | `339 → 215 s` | **`1.58×`** | `594/594` | **`F → T`** | **`1.156/3.179 → 1.017/2.229`** | `5.1/28.8 → 5.0/28.8` | `T` / `74.8% → 92.7%` | `0 → 0` | `off`（POS 拦截） | `2.13 → 1.71` | **PASS** |
| 4 | **`电力`** (`740`) | `499 → 270 s` | **`1.85×`** | `740/740` | **`F → T`** | **`0.701/2.115 → 0.558/1.589`** | **`4.9/29.0 → 4.6/27.5`** | `T` / `78.2% → 90.7%` | `0 → 0` | `off` | `3.99 → 2.96` | **PASS** |
| 5 | **`涵洞`** (`832`) | `454 → 297 s` | **`1.53×`** | `832/832` | `T → T` | `0.734/1.809 → 0.734/1.809` | `6.2/20.5 → 6.2/20.5` | **`F → T (active)`** / **`0.0% → 88.8%`** | **`23 → 0`** | `off` | `3.37 → 3.37` | **PASS** |
| 6 | **`厦门室内`** (`878`) | `757 → 445 s` | **`1.70×`** | `878/878` | `T → T` | `1.011/2.232 → 1.012/2.234` | `7.3/40.1 → 7.3/40.3` | `T` / `75.1% → 89.9%` | `0 → 0` | `translation` | `3.66 → 2.92` | **PASS** |
| 7 | **`厦门室外`** (`566`) | `391 → 236 s` | **`1.66×`** | `566/566` | `T → T` | `0.673/1.777 → 0.682/1.798` | `4.0/18.8 → 3.9/18.7` | `T` / `79.0% → 90.0%` | `0 → 0` | `off` | `3.06 → 2.37` | **PASS** |
| 8 | **`篮球场`** (`536`) | `351 → 213 s` | **`1.65×`** | `536/536` | `T → T` | `0.607/1.627 → 0.618/1.660` | `2.7/14.3 → 2.7/14.3` | `T` / `56.8% → 85.7%` | `0 → 0` | `off` | `3.50 → 2.67` | **PASS** |
| 9 | **`日本`** (`2,035`) | `1404 → 852 s` | **`1.65×`** | `2035/2035` | `T → T` | `0.807/1.936 → 0.813/1.944` | `8.7/51.5 → 8.7/51.3` | `T` / **`39.0% → 70.1%`** | **`4/8 → 0`** | **`se3`** | **`15.25 → 11.02`** | **PASS** |
| **合计** | **9 景（`7,065` 图）** | **`78m 11s → 47m 31s`** | **`1.65×`** | **`100%`** | **`9/9 T`** | 全景达标 / 双景大降 `12–30%` | 全景持平或更优 | **`9/9 T`** / 均提 `+11..+89 pp` | **`0 / 7065`** | 精确自验触发 | **`38.93 → 30.15 GB (-22.6%)`** | **`9/9 PASS`** |

- **全栈端到端下游 `GeosunSplat 10k --eval` 验收（[work/final-regression-20261227/splat_sanity_xiamen](../work/final-regression-20261227/splat_sanity_xiamen)，`厦门室内`，110 验证视图，seed=42，`153.63 s`）**：
  - `rolling_shutter_cameras = 110/110`、`PSNR = 21.7011 dB`（较升级前基线 `21.6298 dB` **`+0.0713 dB`**）、`Aligned PSNR = 21.8128 dB`（`+0.0783 dB`）、`Photo-Aligned PSNR = 23.1444 dB`（**`+0.1459 dB`**）、`SSIM = 0.8688 / Aligned SSIM = 0.8718`（`+0.0007 / +0.0006`）、`normal_angle = 5.1298°`（`-0.139°`）、`depth_absrel = 0.00947`、`solid255_alpha_lt05_frac = 2.68e-6`。
- **关键核验 hygiene**：9 景交付目录无任何残留 `.las_scratch` 或 `.pending`；`友好医院`/`电力` 恢复 `cleanup.used = T`；`涵洞` 主动光标定与 `extended_closeup` 全激活；`日本` `LasDriftWarp v2 se3` 与 `consensus_mode` 全激活且单景提速 `9m 12s`、交付直省 `4.23 GB`。
- **OEM Delivery 打包审计（clean `HEAD 4f7098f`）**：`.\package.ps1 -Delivery` 成功产出 `packages/GeosunPre-2.0.0-delivery-ampere_plus`（`2.83 GB`，零 `.pdb`、零 `docs/`、零明文 `manifest.json`，含加密 `models/index.dat` 与 5 个 `ampere_plus` 引擎）；`gs_pre.exe` 与 `geosun_sdk.dll` 均验证 `ProductVersion = 2.0.0`、`FileVersion = 2.0.0`，ASCII 与 UTF-16LE 敏感正则泄露命中均为 **`0`**；打包产物直跑 `gs_pre.exe check-models` 返回 `{"passed":true}`（`exit = 0`）。
- **产物留存与清理**：Phase A/B 过程实验目录（`work/a1..a6-20261227`、`work/b1..b4-20261227`）、`work/review-regression-20261226`、`work/final-regression-20261227/*/work` 调试缓存以及历史 `1.2.3`/`1.2.4` 旧包与备份已完成清理；终态 9 景交付成果（[work/final-regression-20261227](../work/final-regression-20261227) 的 `*/pre`、`logs` 与 `splat_sanity_xiamen`，`30.34 GB`）、§55 全量基线（`work/regression-20261226`，`120.69 GB`）、最新交付包 `packages/GeosunPre-2.0.0-delivery-ampere_plus`（`2.83 GB`）与离线五模型包 `packages/onnx-bundle-v2`（`2.07 GB`）均完整保留。

---

## 61. 监督深度/法向原生二进制压缩格式 `.gsd`/`.gsn`（`GSSUP01` + `Zstd L1` + `Oct16`，2026-12-27）

- **背景与选型实测**：§60 终态 9 景总交付 `30.15 GB` 中，`depths/`（`4.06 GB`）+ `normals/`（`6.77 GB`）占 `10.83 GB`（`35.9%`），且 PNG 编解码在 `GeosunPre` 写出与 `GeosunSplat` 训练加载两端均存在显著 CPU 瓶颈。在 4 景实景抽样（`厦门室内`/`日本`/`涵洞`/`电力` 各 40 帧，共 160 帧，MSVC Release `/O2 /arch:AVX2`）微基准中实测对比 `libpng`、`zlib-ng`、`LZ4`、`Zstd L1/L3` 与 `RGB8`/`Oct16`/`Oct20` 量化及 1D/2D 稀疏预测：
  - `zlib-ng L1` 较 `Zstd L1` 大 `30–40%` 且编解码更慢，`L3` 编码慢于 PNG `1.7–2.4×`；`LZ4` 对深度低字节与连续法向压缩率不足；`Oct20`（10+10 bit）压缩后体积 `62.7%–66.8%` 反超无损 `RGB8`（`59.9%`）；逐像素分支 2D MED 预测因分支误预测多耗时 `4–6 ms/帧` 仅换 `1–2%` 体积，均弃用。
  - 最终选定 **`GSSUP01` 统一容器**（32 字节小端头 + 64 位有效位图 + 有效像素 1D `prev_valid` ZigZag 差分 + 平面分流 + `Zstd level 1` 含内容校验和）：
    - **深度 `.gsd`（`DepthU16`，100% 位级无损）**：微基准体积 `88.20 → 43.16 MB`（`48.9%`），编码 `4.52 → 3.16 ms/f`（`1.43×`），解码 `4.59 (libpng) / 6.44 (Splat stb) → 1.00 ms/f`（`4.6× / 6.4×`）。
    - **法向 `.gsn`（`NormalOct16`，OpenCV `-Z` 居中全向八面体 2 B/px，`[0..254]²` 有效、`(127,127)=(0,0,-1)`、`(255,255)` 无效）**：由 FP32 融合法向直编无二次量化（理论均值误差 `0.337°`，p95 `0.628°`，最大 `0.945°`）；微基准体积 `153.16 → 63.61 MB`（`41.5%`），编码 `6.71 → 3.86 ms/f`（`1.74×`），解码 `4.76 (libpng) / 9.40 (Splat stb) → 1.52 ms/f`（`3.1× / 6.2×`）。
- **跨仓落地与单测**：
  - **`GeosunPre`**：[dependencies/dependencies.cmake](../dependencies/dependencies.cmake) 新增静态 `zstd_static`（`v1.5.7`）；新增 [src/io/supervision_map.h](../src/io/supervision_map.h) / [src/io/supervision_map.cpp](../src/io/supervision_map.cpp)；[src/geometry/monocular.cpp](../src/geometry/monocular.cpp)、[src/geometry/supervision.cpp](../src/geometry/supervision.cpp) 与 [src/export/bundle_export.cpp](../src/export/bundle_export.cpp) 单线切换普通态（`depths/*.gsd`、`normals/*.gsn`）与交付态（`.gs/c1/*.gsd`、`.gs/c2/*.gsn`），无 PNG 输出旁路开关，`masks/` PNG 与 `scene.dat` v2 保持不变；同步更新 [docs/output.md](output.md)、[docs/supervision.md](supervision.md)、[docs/cache.md](cache.md)、[docs/deployment.md](deployment.md)。Dev & Delivery `/W4` 零新增告警，CTest `2/2`（`120` 项单测含 `CoreIo_SupervisionMapGsdGsnCodecAndChecks`）PASS。
  - **`GeosunSplat`**：`vcpkg.json` 接入 `zstd 1.5.7`（自动部署 `zstd.dll`）；新增 `src/core/supervision_map.{hpp,cpp}`、`image_codecs` 探查/解码支持、`DepthDirCache`/`NormalDirCache` 优先发现 `.gsd`/`.gsn`（完整保留 `.png` 兼容外部数据集与历史基线）、`las_prior_sidecar` 识别 `gsd_u16_zstd_v1`、融合 CUDA 核 `launch_normal_prior_oct16_planar_to_float32_chw` 与 `PipelinedImageLoader` 热/冷路径支持（原始缓存 `LFNOCT16` 由 `3 MB` 降至 `2 MB/帧`，内存满时直存磁盘 `.gsd`/`.gsn` 零 `zlib` 重压）。Dev（`GeosunSplat.exe`，CTest `303/303` PASS 含 `SupervisionMapGsdGsnCodecDiscoveryAndLoaderParity`）与 Delivery（`gs_train.exe`）双构建零新增告警。
- **实景端到端体积、速度与校验（[work/gsup-v1-20261227](../work/gsup-v1-20261227)，对照 §60 PNG 基线 [work/final-regression-20261227](../work/final-regression-20261227)）**：

| 场景（图数 / 模式） | `depths` 体积 | `normals` 体积 | 监督图合计 | 总交付体积 | `result_write_wait` | `Export readback` | `export` / 全流程耗时 | `check` / 审计 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`厦门室内`**（878 / Dev） | `590.7 → 289.8 MB` (`49.1%`) | `720.8 → 297.1 MB` (`41.2%`) | **`1311.5 → 586.9 MB` (`-55.3%`)** | `2990.5 → 2265.9 MB` (`-24.2%`) | **`22.88 → 5.26 s` (`4.35×`)** | `2.74 → 1.91 s` | `218.7 → 191.1 s` / `445.1 → 411.8 s` | **PASS** (`1.89 s`) |
| **`篮球场`**（536 / Dev） | `330.8 → 163.6 MB` (`49.5%`) | `489.6 → 201.0 MB` (`41.0%`) | **`820.4 → 364.6 MB` (`-55.6%`)** | `2738.9 → 2283.1 MB` (`-16.6%`) | `9.76 → 7.32 s` (`1.33×`) | `1.60 → 1.14 s` | `94.5 → 87.1 s` / `213.5 → 203.9 s` | **PASS** (`1.23 s`) |
| **`小场景`**（296 / Delivery `gs_pre.exe`） | `197.0 → 96.3 MB` (`48.9%`) | `250.6 → 102.7 MB` (`41.0%`) | **`447.6 → 199.0 MB` (`-55.5%`)** | `1094.8 → 843.8 MB` (`-22.9%`) | — | — | `116.7 s`（全流程） | `.gs/c1=296 .gsd`, `.gs/c2=296 .gsn`, 0 PNG, 0 JSON, `gs_train.exe` 500 iter `13.9 s` PASS |

- **同二进制 `GeosunSplat 10k --eval` 质量门禁 A/B（`--test-every 8 --seed 42`，均使用新编译 `GeosunSplat.exe`）**：

| 场景 | 输入格式 | `PSNR` (dB) | `Aligned PSNR` | `Photo-Aligned PSNR` | `SSIM` / `Aligned SSIM` | `Normal angle` (°) | `Depth AbsRel` (mean / med) | 前 1510 iter 吞吐 (`elapsed`) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`厦门室内`**（110 验证） | PNG 基线（§60 / 本次同二进制） | `21.7011` / `21.7238` | `21.8128` / `21.8366` | `23.1444` / `23.1513` | `0.86883` / `0.87188` | `5.1298` | `0.00948` / `0.00791` | `118.0 iter/s` (`13.21 s`) |
| | **GSD + GSN (`Oct16`)** | `21.6808` | `21.7914` | `23.1363` (`-0.008..-0.015`) | **`0.86883`** / `0.87180` | `5.1409`（同 PNG GT 交叉评测 **`5.1280°`**） | `0.00958` / **`0.00787`** | **`122.6 iter/s` (`12.68 s`, `+4.2%`)** |
| **`篮球场`**（67 验证） | PNG 基线（本次同二进制） | `18.3209` | `18.5033` | `19.3227` | `0.57097` / `0.58443` | `11.6836` | `0.00624` / `0.00605` | `80.5 iter/s` (`16.36 s`) |
| | **GSD + GSN (`Oct16`)** | `18.3130` (`-0.0079`) | `18.4953` (`-0.0080`) | `19.3152` (`-0.0075`) | **`0.57107`** / **`0.58450`** | `11.6863` | **`0.00619`** / `0.00608` | `80.6 iter/s` (`16.29 s`) |

- **结论与清理**：两景质量指标均在正常运行噪声内完全持平（`厦门室内` 同 PNG GT 交叉评测法向角 `5.1280°` 略优于 PNG 基线 `5.1298°`，`SSIM` 五位小数一致；`篮球场` `SSIM`、`Depth AbsRel` 与天空透明率均略优），监督图体积稳定削减 **`55.3%–55.6%`**，`GeosunPre` 写出等待提速最高 `4.35×`、`GeosunSplat` 冷启吞吐提升 `+4.2%`，Delivery 黑盒全链路端到端验证通过，正式定型采用 **Route B（`.gsd` 无损 `DepthU16` + `.gsn` `Oct16`）**。临时微基准目录 `work/codec-bench-20261227` 已清理，端到端实景产物与 A/B 记录完整保留于 [work/gsup-v1-20261227](../work/gsup-v1-20261227)。

---

## 62. 全量 15 场景端到端回归（`GeosunPre d436fc1` + `GeosunSplat a25fc47e8` + `.gsd/.gsn` + OSGB，2026-12-27）

- **回归范围与配置**（开发态 Release，RTX 4090 24 GB / 32 GB RAM；累计耗时 **`5h 19m 47s`**，总占盘 `78.34 GB`，D 盘剩余 `374.3 GB`）：
  - **版本**：`GeosunPre 2.0.0 (v1.2.4-85-gd436fc1)`（合入 Phase A1–A6、Phase B1–B4 与 §61 原生 Zstd `.gsd/.gsn`）+ `GeosunSplat v2.0.0-dev-121-ga25fc47e8`（合入 §56 流式 MarchingTets、ProjectionUT 零溢出优化与 `.gsd/.gsn` 原生加载）。
  - **覆盖范围与同口径链路**：与 §55 完全同口径覆盖 `D:\Data` 全部 15 个六项输入齐全实景（共 `15,355` 张配准图像；`D:\Data\装修` 仍因缺少 `1126_pos_ENH.txt` 跳过），按图数从小到大依次执行 `geosunpre run` → `geosunpre check --project` → `GeosunSplat --headless --output-name model --export ply,sog --seed 42` → `GeosunSplat mesh --format osgb --quality balanced`。最后一景 `公园` 完成 `pre`/`check`/`splat` 后，按用户安排跳过其 `osgb` 阶段以便开发；部分生成的 `公园/osgb` 已清理，全部产物与脚本保留于 [work/regression-20261227](../work/regression-20261227)（含 [summary.md](../work/regression-20261227/summary.md)、[summary.json](../work/regression-20261227/summary.json) 与 [run_regression.ps1](../work/regression-20261227/run_regression.ps1)）。

- **全量端到端实测结果（对照 §55/§56 基线）**：
  - **`GeosunPre` + `check`**：**`15/15` 全通过**（`15,355/15,355` 100% 全图注册，`severe_seams = 0`，`shutter.used = true` `15/15`，`cleanup.used = true` **`15/15`** 较 §55 13/15 全面恢复，`photometric.calibrated = true` **`15/15`** 含 `涵洞` 主动光，漫反射重着色覆盖率 `70.1%–98.2%`，零深度帧 **`0/15,355`**，`LasDriftWarp` 精准仅在 `厦门室内`(`translation`) 与 `日本`(`se3`) 启用，`.gsd/.gsn` 全量 `15,355/15,355` 且零 `.work`/`.pending` 残留）；总预处理耗时 **`1h 45m 41s`**（较 §55 `2h 56m 41s` 提速 **`1.67×`**、省 **`1h 11m`**），总 `pre/` 体积 **`56.68 GB`**（较 §55 `92.21 GB` 缩减 **`-38.5%`**、直省 **`35.53 GB`**）。
  - **`GeosunSplat` 全训练集（PLY + SOG）**：**`15/15` 全通过**（总耗时 **`2h 41m 05s`**，`7.44 GB` PLY + `1.30 GB` SOG），全部 `ModelHealth` `nan = 0`、`aspect p95 = 39.9–40.0`、零 OOM。
  - **`GeosunSplat mesh`（OSGB `balanced`）**：**`14/14` 已执行全通过**（总耗时 **`52m 23s`**，`12.79 GB`，含 `日本` `23.82M` 面 / `4.62 GB` 稳压于 `11.06/20.03 GB` 峰值内存；中大型场景如 `树林`/`电力`/`篮球场`/`厦门室外`/`南非展会`/`古建筑` 均较 §55 提速 **`1.81×–2.17×`**）；仅 `公园` OSGB 按用户要求跳过（可随时以 `run_regression.ps1 -Scenes @('公园')` 断点补跑）。

| # | 场景（图数） | `Pre` 耗时 / 注册 / 重投影 (`med/p90`) | `Pre` 平面 (`med/p90`) / `warp` / `diff` / 体积 | `Splat` 耗时 / 步数 / 高斯数 (`PLY / SOG`) | `OSGB` 状态与耗时 / 采样与分块 / 峰值内存 (`WS/Commit`) | `OSGB` 面数 / 节点 / 图集 / 体积 | 总耗时 |
| :-: | --- | :---: | :---: | :---: | :---: | :---: | ---: |
| 1 | **`室内`** (`276`) | `01:43` / `276/276` / `0.956/2.136 px` | `4.35/24.97 mm` / `F` / `91.9%` / `0.74 GB` | `03:18` / `20k` / `1.90M` (`123.0/22.4 MB`) | **PASS** `00:20` (`5.8M` / `1b`, `2.08/5.57 GB`) | `487,852` / `55` / `56` / `70.1 MB` | `05:22` |
| 2 | **`小场景`** (`296`) | `02:12` / `296/296` / `0.740/1.828 px` | `2.98/13.07 mm` / `F` / `98.2%` / `0.83 GB` | `04:10` / `21k` / `3.61M` (`233.8/41.5 MB`) | **PASS** `01:02` (`11.7M` / `1b`, `4.21/7.81 GB`) | `1,492,906` / `171` / `178` / `199.9 MB` | `07:25` |
| 3 | **`篮球场`** (`536`) | `03:37` / `536/536` / `0.618/1.660 px` | `2.71/14.33 mm` / `F` / `85.7%` / `2.23 GB` | `07:09` / `30k` / `6.36M` (`412.3/74.7 MB`) | **PASS** `04:42` (`29.8M` / `16b`, `5.62/10.42 GB`) | `8,199,895` / `901` / `1,054` / `1,520.9 MB` | `15:29` |
| 4 | **`生产车间`** (`560`) | `03:30` / `560/560` / `0.825/1.960 px` | `3.66/21.14 mm` / `F` / `88.1%` / `1.57 GB` | `04:50` / `30k` / `2.90M` (`188.0/32.1 MB`) | **PASS** `00:47` (`7.5M` / `1b`, `3.64/6.29 GB`) | `579,964` / `74` / `76` / `88.7 MB` | `09:08` |
| 5 | **`厦门室外`** (`566`) | `04:12` / `566/566` / `0.682/1.798 px` | `3.89/18.75 mm` / `F` / `90.0%` / `1.92 GB` | `06:46` / `31k` / `6.77M` (`438.9/76.8 MB`) | **PASS** `03:34` (`29.9M` / `16b`, `4.89/10.30 GB`) | `7,716,220` / `708` / `816` / `1,294.8 MB` | `14:34` |
| 6 | **`展厅`** (`588`) | `03:39` / `588/588` / `0.843/2.015 px` | `4.01/15.45 mm` / `F` / `89.0%` / `1.62 GB` | `05:54` / `31k` / `4.00M` (`259.2/45.4 MB`) | **PASS** `00:53` (`11.6M` / `1b`, `3.97/8.34 GB`) | `1,468,758` / `143` / `152` / `211.8 MB` | `10:27` |
| 7 | **`友好医院`** (`594`) | `03:38` / `594/594` / `1.017/2.229 px` | `5.04/28.82 mm` / `F` / `92.7%` / `1.30 GB` | `06:21` / `31k` / `2.89M` (`187.4/33.7 MB`) | **PASS** `00:43` (`10.1M` / `1b`, `3.46/6.57 GB`) | `790,080` / `102` / `104` / `113.3 MB` | `10:44` |
| 8 | **`树林`** (`635`) | `04:23` / `635/635` / `0.770/1.850 px` | `13.20/43.05 mm` / `F` / `90.2%` / `3.29 GB` | `09:22` / `33k` / `7.57M` (`490.6/87.4 MB`) | **PASS** `05:14` (`34.7M` / `16b`, `6.08/10.31 GB`) | `10,793,664` / `1,229` / `1,370` / `2,171.5 MB` | `19:01` |
| 9 | **`电力`** (`740`) | `04:36` / `740/740` / `0.558/1.589 px` | `4.57/27.52 mm` / `F` / `90.7%` / `2.54 GB` | `10:22` / `36k` / `8.90M` (`577.1/97.3 MB`) | **PASS** `05:24` (`41.9M` / `16b`, `6.46/10.51 GB`) | `7,661,817` / `790` / `877` / `1,339.7 MB` | `20:23` |
| 10 | **`涵洞`** (`832`) | `05:14` / `832/832` / `0.734/1.809 px` | `6.16/20.48 mm` / `F` / `88.8%` / `2.57 GB` | `06:58` / `38k` / `4.11M` (`266.3/45.8 MB`) | **PASS** `01:17` (`12.4M` / `1b`, `6.01/7.87 GB`) | `1,844,543` / `157` / `179` / `335.7 MB` | `13:32` |
| 11 | **`厦门室内`** (`878`) | `07:24` / `878/878` / `1.012/2.234 px` | `7.25/40.27 mm` / `trans` / `89.9%` / `2.21 GB` | `06:57` / `40k` / `2.98M` (`193.3/34.5 MB`) | **PASS** `00:49` (`9.3M` / `1b`, `3.25/7.90 GB`) | `1,191,435` / `112` / `130` / `199.5 MB` | `15:12` |
| 12 | **`南非展会`** (`1,073`) | `06:24` / `1073/1073` / `0.894/2.043 px` | `3.09/14.08 mm` / `F` / `97.8%` / `3.82 GB` | `10:59` / `45k` / `10.00M` (`648.5/112.4 MB`) | **PASS** `03:00` (`29.9M` / `16b`, `5.38/10.21 GB`) | `3,537,655` / `299` / `323` / `433.5 MB` | `20:27` |
| 13 | **`古建筑`** (`1,438`) | `08:54` / `1438/1438` / `0.735/1.820 px` | `4.55/21.28 mm` / `F` / `94.8%` / `4.28 GB` | `12:36` / `53k` / `7.70M` (`499.3/88.0 MB`) | **PASS** `03:24` (`32.5M` / `16b`, `5.75/9.89 GB`) | `3,513,960` / `341` / `358` / `500.8 MB` | `24:58` |
| 14 | **`日本`** (`2,035`) | `14:29` / `2035/2035` / `0.813/1.944 px` | `8.70/51.31 mm` / `se3` / `70.1%` / `8.98 GB` | `24:08` / `66k` / `23.97M` (`1554.3/274.1 MB`) | **PASS** `21:13` (`100.0M` / `64b`, `11.06/20.03 GB`) | `23,823,013` / `2,218` / `2,441` / `4,617.1 MB` | `59:55` |
| 15 | **`公园`** (`4,308`) | `31:46` / `4308/4308` / `0.675/1.779 px` | `4.54/20.78 mm` / `F` / `93.6%` / `18.78 GB` | `41:14` / `103k` / `23.84M` (`1546.3/269.5 MB`) | **SKIPPED**（按用户安排跳过） | — | `1:13:10` |

- **未验证项**：① `公园` 的 OSGB 未执行（按用户要求提前终止以便开展开发）；② 本次全训练集回归不含 `--eval` 定量评测与人工目视抽检。

---

## 63. 多视角漫反射点云/分片重着色 CUDA 彻底加速与单次加载调度优化（`日本` 2035 图实景验证，2026-12-28）

- **问题根因定位**：
  - 在 `日本`（2,035 图、`diffuse_views.bin` `2,682.89 MB`、`points3D.ply` `2,490,204` 点、`init_shards` 8 瓦片 `11,228,060` 点，合计 `13.72M` 顶点）基线跑测（[output/日本](../output/日本)，`export` 阶段总耗时 `630.59 s`）中，旧实现存在四重瓶颈：① `recolor_workers` 被硬限为 `clamp(hw/4, 2, 6)`（24 核仅用 6 核），`Supervision` 结束后整机空转 `3/4` CPU；② `RecolorPlyDiffuseBuffer` 与 `RecolorInitShardsDiffuse` 各自重新从磁盘读入并构建一遍 `2.68 GB` `DiffuseContext`；③ 纯 CPU 标量逐点执行 `27/125` 桶哈希查表、排序与最坏 `256` 视角卷帘鱼眼投影；④ `init_shards` 每块 `262k` 点无缓冲 I/O 且在 `15 B ↔ 27 B` 间往返拷贝清零。
- **核心改动**：
  - **新增 CUDA 重着色引擎**（[src/gpu/diffuse_recolor_cuda.h](../src/gpu/diffuse_recolor_cuda.h)、[src/gpu/diffuse_recolor_cuda.cu](../src/gpu/diffuse_recolor_cuda.cu)，纳入 `geosunpre_base`）：按 `2.5 m` 空间子块（精确嵌套在 `25 m` `view_grid` 单元格内，消除逐点哈希查表并提升 L1/L2 局部性）切分 `128`-线程 `GpuWorkTile`；保留与原算法等价的两级 `25 m / 50 m` 可见性优先搜索（Phase 1 精确 Top-8 中心距早停、Phase 2 `20×20 = 400` 格八面体方向位图 O(1) 扫描、Phase 3 零显存快照重放补测、Phase 4 Tier-2、Phase 5 对向半球按需世界法向滤波 + 一致双视角检验 + `[25%, 65%]` 加权截断均值），卷帘迭代展开消除 `s=0` 冗余 Rodrigues 旋转及重复 `acos`；内置有界显存视图池（`min((free - reserve) * 3/4, 8 GiB)`）与 LRU 槽位换入换出。
  - **单次加载与错峰调度**（[src/geometry/photometric.h](../src/geometry/photometric.h)、[src/geometry/photometric_diffuse.cpp](../src/geometry/photometric_diffuse.cpp)、[src/export/bundle_export.cpp](../src/export/bundle_export.cpp)、[docs/output.md](output.md)）：引入 `DiffuseRecolorer` 以 8 MB 缓冲（`open()` 后调用 `pubsetbuf` 确保 MSVC 生效）+ 精确文件尺寸推导一次性连续读入 `diffuse_views.bin` 并单次上传 GPU（全常驻同步后立即释放 `2.68 GB+` 主机像素数组）；直接按 `(stride, rgb_offset)` 就地重着色 `27 B` PLY 与 `15 B` `init_shards`（消除 `buf27` 转换并配 4 MB I/O 缓冲及 `.recolor.pending` 异常清理守卫）；单次 GPU dispatch 候选表严格封顶 `16M` 条目（`<= 192 MiB`）且消除 `FloorDiv10` 负数溢出与 CUDA `NaN` 门控绕过；将重着色从后台 `initialization_job` 移至 `ExportSupervision` 释放 TRT/CUDA 显存之后单次串行执行（零显存/CPU 竞争，极端单子块超物理显存时批内聚合一次性回退全核 CPU 并在日志显式输出 `cpu_fallback` 点数）。
  - **新增单元测试**（[tests/test_core_io.cpp](../tests/test_core_io.cpp) `CoreIo_DiffuseRecolorGpuCpuRollingShutterAndPagedParity`）：覆盖三簇 22 视角（`64×64` 与 `56×48` 异构网格、Phase 1/2/3/4/5、`rs_axis=1/0` 行列卷帘、薄墙对向半球法向拆分、一致双视角、远距/`NaN`/极端坐标、`RecolorPlyFile` 与 `.recolor.pending` 清理），对比 `cpu`、`cuda` 全常驻、`cuda-paged (slots=16)` 与聚合 CPU 回退 (`slots=6`, `cpu_fallback=81`) 四模式，汇总统计完全一致、逐点 RGB 差异 `<= 2 LSB`。
- **构建、单测与 `日本` 端到端实景对照（[work/日本-recolor-cuda-r2](../work/日本-recolor-cuda-r2) / [work/日本-recolor-cuda](../work/日本-recolor-cuda) vs 基线 [output/日本](../output/日本)，RTX 4090 24 GB / 24 核）**：

| 指标 | 基线 CPU 6 核（`output/日本`） | **CUDA 单次加载终版（`work/日本-recolor-cuda-r2`）** | 变化 / 核验 |
| --- | :---: | :---: | :---: |
| `diffuse_views.bin`（`2,682.86 MB`, 2035 图）加载 + GPU 上传 | 读盘建上下文 **2 次** | **1 次，`1.53 s`**（`slots=2035` 全常驻，上传后即释放主机缓冲） | 修复 MSVC `pubsetbuf` 后再降 `4.04 → 1.53 s` |
| `points3D.ply`（`2.49M` 点）重着色 + 写盘校验 | 与监督并行 ~100 s | **`0.78 s`**（首轮 `0.43 s`） | 覆盖率 `70.121% → 70.095%`，中位视角 `10 == 10` |
| `init_shards`（8 瓦片、`11.23M` 点、`160.6 MB`）重着色 + 写盘 | ~350–400 s（阻塞主线程） | **`1.29 s`**（首轮 `1.14 s`） | 覆盖率 `69.1669% → 69.1665%`（仅差 `52/11.23M` 点），中位视角 `10 == 10` |
| 漫反射重着色总墙钟（加载 + `13.72M` 点 + 落盘） | ~450 s 量级 | **`3.59 s`** | **>120× 端到端提速** |
| `export` 阶段墙钟（注：基线 `state.json` 含冷 `static_masks`） | `630.59 s` | **`252.47 s`**（首轮 `239.76 s`，`check`: **PASS**） | 导出提速显著，零 `.pending` 残留 |
| 全量 `11,228,045` 匹配分片顶点逐点 RGB 差异 | 参考真值 | `exact=70.98%`, `<=1 LSB=83.34%`, `<=3 LSB=91.84%`, `<=5 LSB=95.33%` | 均值绝对差 **`0.917 / 255`**，均值有符号偏置 **`[-0.047, -0.050, -0.056]` LSB（零偏色）** |

- **未验证项**：本轮验证聚焦 `GeosunPre` 预处理与 `check` 回读验收，未在 `GeosunSplat` 上用 `work/日本-recolor-cuda-r2` 执行下游 3DGS 训练对比；低显存（8 GB）物理卡上的真实分页运行未实机测试（已通过 `max_gpu_view_slots_override = 16 / 6` 在单元测试中覆盖 LRU 换入换出与批内聚合 CPU 回退路径）。

---

## 64. 方案 C 单卡全链路硬件自适应性能优化：5 场景实景 A/B 回归、OEM 交付审计与文档同步（`GeosunPre 155b54f`，2026-12-29）

- **实验范围与基线**：
  - **版本**：`GeosunPre 2.0.0 (v1.2.4-102-g155b54f)`（合入 Tasks 1–9 + 6b：`HardwareProfile` + `workers/ba_workers = 0` 自适应并发、交付掩码单轨 `.gsmk` 并移除 4 个历史导出旁路开关、融合 `ComposeFullMaskAndEncodeGsmk`、`cache/features/` v2 FP16 + 动态 GPU `FeatureCache`、`CUDA::nvjpeg` 全 GPU 解码/校准/编码管线 + `RawJpegMemoryCache`、`>80%` 完整尾截断相机 JPEG 记日志 CPU 回退、零同步设备侧步进 FP64 PCG + 2 级刚体簇 SPD 粗网格预条件器 + Eisenstat–Walker 动态 forcing、`shutter polish` 并行化与单调相对早停门限）。
  - **环境**：RTX 4090 24 GB（`128 SMs`, `sm_89`, `23,036 MiB` free）/ Intel Core `i7-13700F`（`Win32_Processor`: `16C/24T`；Task 10 实测因 Win32 `sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)` off-by-one 误报 `15C/23T`, `resolved_workers = 23`, `resolved_ba_workers = 15`，已在终审修复波改为 `offsetof` 头校验并恢复 `16C/24T`, `resolved_workers = 24`, `resolved_ba_workers = 16`）/ `30.5 GiB` RAM（启动可用 `~14.6–15.5 GiB`）。
  - **独立产物目录**（全部保留在本地供后续 `GeosunSplat` 验收，`D:\Data\*`、`models\`、`work\日本` 与 `output\日本` 均未改动）：[work/perf-c-20261229](../work/perf-c-20261229)。
  - **文档同步提交**：`155b54f`（同步 `README.md`、`docs/{output,supervision,cache,deployment,reconstruction}.md`，`Select-String` 校验 4 个已删旁路开关命中为 `0`；`docs/superpowers/` 受 `.gitignore` 忽略未入库）。
  - **挂起项（按用户指令严格不触碰 `d:\Dev\GeosunSplat`）**：`GeosunSplat` Task 3（原生 `.gsmk` 掩码读取）、`厦门室内` 与 `日本` 下游 `GeosunSplat 10k --eval` 端到端画质对拍，以及 `gs_train.exe` 500-iter 冒烟均标记为 **Pending Task 3 (`GeosunSplat` `.gsmk` integration)**。

- **5 场景实景 A/B 汇总（对照 §62 `d436fc1` 与 `work\日本` `80162e4` 基线）**：

| 场景（图数） | 工况 | §62 基线 | 本轮阶段和 / 墙钟 | 较 §62 | 注册 / 重投影 (`med/p90`) | `shutter` 平面 (`med/p90`) | `warp` / 主动光 | `diff` 覆盖 / PLY 点数 | 零深度 / 严重断缝 / `check` | `nvJPEG` (`gpu_dec/cpu_dec/gpu_enc/cpu_enc`) | `cache/features` | `masks/*.gsmk` / `pre/` |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`小场景`** (`296`) | 室外异步 | `132 s` | **`100.36 s`** / `101.61 s` | **`1.32×`** | `296/296` / `0.744/1.829 px` | `3.26/16.28 mm` | `none` / `F` | `98.2%` / `1,901,378` | `0` / `0` / **PASS** | `296/0/296/0` | `464.25 MB` | `39.26 MB` / `782.13 MB` |
| **`展厅`** (`588`) | 室内同步 | `219 s` | **`180.58 s`** / `183.24 s` | **`1.21×`** | `588/588` / `0.844/2.011 px` | `4.51/20.22 mm` | `none` / `F` | `89.0%` / `1,975,127` | `0` / `0` / **PASS** | `588/0/588/0` | `922.22 MB` | `12.16 MB` / `1,607.95 MB` |
| **`涵洞`** (`832`) | 主动光直通 | `314 s` | **`273.20 s`** / `276.83 s` | **`1.15×`** | `832/832` / `0.733/1.809 px` | `6.40/21.76 mm` | `none` / `T` | `88.8%` / `2,049,571` | `0` / `0` / **PASS** | 直通（无重编码） | `1,304.91 MB` | `117.24 MB` / `2,609.64 MB` |
| **`厦门室内`** (`878`) | 221M LAS | `444 s` | **`392.06 s`** / `395.95 s` | **`1.13×`** | `878/878` / `1.014/2.237 px` | `8.45/44.20 mm` | `translation` / `F` | `89.9%` / `1,497,348` | `0` / `0` / **PASS** | `878/0/878/0` | `1,377.06 MB` | `18.39 MB` / `2,200.91 MB` |
| **`日本`** (`2,035`) | `se3` + 分片 | `869 s`（`work\日本` `981.70 s`） | **`831.19 s`** / `838.90 s` | `1.05×`（vs `981.70 s`: `1.18×`） | `2035/2035` / `0.812/1.942 px` | `9.49/67.87 mm` | `se3` / `F` | `70.0%` / `2,490,470` | `0` / `0` / **PASS** | `2034/1/2035/0`（已知尾截断 `3182/3600`） | `3,191.69 MB` | `614.88 MB` / `8,570.26 MB` |

  - 5/5 硬质量门禁全通过：`4,629/4,629` 100% 注册、`0` 严重断缝、`0/4,629` 零深度帧、`shutter.used = true` `5/5`、`cleanup.used = true` `5/5`、`photometric.calibrated = true` `5/5`、`geosunpre check` `5/5` `passed: true`、`.pending`/`.las_scratch`/`.writing` 残留 `0/0`。
  - `shutter polish.rounds` 实测：`小场景` `1` 轮（`ba=1.28 s`）、`展厅` `1` 轮（`ba=1.30 s`）、`涵洞` `1` 轮（`ba=1.91 s`）、`厦门室内` `2` 轮（`ba=2.30/2.22 s`）、`日本` `2` 轮（`r1: ba=4.74 s, merge=1.12 s, refit=0.25 s, merged=16,440, p90 67.5→49.8 mm`；`r2: ba=4.52 s, merge=0.82 s, refit=0.18 s, merged=998, p90 64.8→55.4 mm`；旧基线 `5` 轮 `51.15 s`）。

- **`日本` 分阶段耗时对照 `work\日本`（`80162e4` 基线，`981.70 s`）**：

| 阶段 | 基线 `work\日本` | 本轮 `perf-c` | 差值 | 加速比 | 达标情况与备注 |
| --- | ---: | ---: | ---: | ---: | --- |
| `masks` | `56.59 s` | **`32.62 s`** | `-23.97 s` | **`1.73×`** | 略超 `<= 30 s` 目标 `+2.62 s` |
| `features` | `90.28 s` | **`82.10 s`** | `-8.18 s` | `1.10×` | v2 FP16 落盘 `1.568 MB/img` |
| `matches` | `141.90 s` | **`136.83 s`** | `-5.07 s` | `1.04×` | 动态 GPU `FeatureCache` |
| `sfm` | `125.77 s` | **`180.20 s`** | **`+54.43 s`** | `0.70×` | **异常回退**：`gpu_ba` 总和 **`40.58 → 18.31 s`（`2.22×`）**，其中 `opt[2] principal` **`29.24 s / 30,399 CG → 9.66 s / 2,324 CG`（`3.03×`，`13.1×` 降 CG，`bcj_rho=1.243, alpha=0.874, coarse_dim=916, coarse_ready=true`）**；但 `guided_densify` **`11.91 → 70.87 s`（`+58.95 s`）** 与 `geometry_seconds` **`20.30 → 40.77 s`（`+20.47 s`）** 吞噬了全部 BA 收益 |
| `align` | `50.74 s` | **`32.26 s`** | `-18.48 s` | **`1.57×`** | 正常 |
| `shutter` | `82.00 s` | **`32.91 s`** | `-49.09 s` | **`2.49×`** | **达到 `<= 35 s` 目标**；`polish` `5 → 2` 轮 |
| `cleanup` | `19.88 s` | **`10.79 s`** | `-9.09 s` | **`1.84×`** | 正常 |
| `export` | `414.54 s` | **`323.48 s`** | `-91.06 s` | `1.28×` | 未达 `<= 160 s` 目标：`LasDriftWarp=9.97 s` + 冷 `StaticMasks=121.42 s`（`pass1=40.07 s` vs 旧 `81.0 s` **`2.02×`**、`pass3=26.47 s` vs `33.3 s`、`photo=13.67 s`、`LAS surfels` 约 `39 s`）+ `Export photos & masks=94.36 s`（与 `Supervision LAS project=74.52 s`、`PLY scan/merge=45.1 s` 重叠）+ `PLY & supervision=88.51 s`（`geo=50.28 s`、`write_wait=24.64 s`、CUDA 漫反射重着色 `3.14 s`）+ `readback=7.09 s` |
| **阶段合计** | **`981.70 s`** | **`831.19 s`** | **`-150.51 s`** | **`1.18×`** | 未达 `<= 520 s` 目标（挂起排查项见下） |

- **`output\日本` 产物与磁盘体积对拍**：
  - 质量一致：`points` `574,230 → 574,357`（`+0.02%`）、`reproj` `0.8136/1.9435 → 0.8125/1.9421 px`、`shutter.polish.plane_after_reassociated_m` `10.97/62.89 → 9.43/55.44 mm`、`points3D.ply` `2,490,159 → 2,490,470`（`+0.01%`）、漫反射重着色 `70.06% → 70.04%`（`med_views=10 == 10`）、`init_shards` `160.61 → 160.63 MB`、`depths` 总有效像素 `-0.026%`、`normals` 总有效像素 `-0.024%`（文件数 `2,035/2,035` 全齐）。
  - 体积变化：`cache/features/` **`6,244.19 → 3,191.69 MB`（`-48.9%`）**；`images/` **`6,773.61 → 5,923.59 MB`（`-850.02 MB`, `-12.5%`）**；`depths/` `588.82 → 588.67 MB`；`normals/` `1,015.37 → 1,015.16 MB`；`sparse/` `413.38 → 413.40 MB`；`masks/` **`518.41 MB (PNG) → 614.88 MB (.gsmk)`（`+96.46 MB`, `+18.6%`）**——室外复杂枝叶/4 段过渡带产生高频短游程使 4 B RLE 体积高于 deflate PNG，室内场景仍极紧凑（`展厅` `12.16 MB`、`厦门室内` `18.39 MB`）。

- **OEM 交付黑盒冒烟（`gs_pre.exe` on `小场景`）与打包审计（`packages\GeosunPre-2.0.0-perf-c-delivery-ampere_plus`）**：
  - `package.ps1 -Delivery`：通过（`gs_pre.exe` `ProductVersion == FileVersion == 2.0.0`、`nvjpeg64_12.dll` `6,171,136 B` 已打包且 `gs_pre.exe` SHA256 与构建目录一致、`0` `.pdb`、`0` `.json` 边车、`0` 禁用词命中 [ASCII & UTF-16LE 均检查 8 组模式]、`check-models` 返回 `{"passed":true}`）。
  - 黑盒端到端冒烟（强制 `--camera-calib`）：`gs_pre.exe run` 耗时 `124.47 s`（退出码 `0`），产出 `images=296`、`.gs/c0/*.gsmk=296`、`.gs/c1/*.gsd=296`、`.gs/c2/*.gsn=296`、`scene.dat=36,556 B`、`0` `.png`、`0` `.json`、`0` `.work`/`.pending` 残留；外部 `geosunpre.exe check` 回读返回 `passed: true`（`depth_pixels=177,871,754`, `normal_pixels=213,082,856`）。

- **遗留问题与后续建议**：
  1. **`日本` `sfm` 回退 `+54.43 s` 已证伪并定位为宿主并发负载抖动（排除 `RawJpegMemoryCache` 假设）**：`D:\Data\日本\Image` 原始 JPEG 合计 `5,418.9 MiB`（2,093 文件，`5,682,078,443 B`）大于 `raw_jpeg_budget = host_cache_budget_bytes / 2 = 3,967.1 MiB`（`4,159,768,576 B`），因此 `RawJpegMemoryCache` 在 `日本` 上**并未启用**。使用同一 `workers=23 / ba_workers=15` 二进制（`5737052-dirty`）在隔离目录 `work/日本-ws5-bench` 独立复测得 `sfm = 77.85 s`（`state.json` 阶段耗时 `79.37 s`，较基线 `125.77 s` 加速 **`-36.9%`**）、`guided_densify = 7.05 s`、`geometry_seconds = 20.83 s`，证实 Task 10 的 `180.20 s`（`guided_densify = 70.87 s`, `geometry_seconds = 40.77 s`）系运行期间宿主并发负载争抢所致，非代码或缓存回退。
  2. **`日本` 总耗时 `831.19 s` 与 `export` `323.48 s` 未达 `<= 520 s` / `<= 160 s` 预期**：冷 `StaticMasks`（`121.42 s`）+ `Export photos`（`94.36 s`）+ `Supervision`（`88.51 s`）+ `LasDriftWarp`（`9.97 s`）串行叠加已超 `314 s`；后续若要逼近 `520 s` 需单独攻关 `matches`（`136.8 s`）、`features`（`82.1 s`）、`StaticMasks` `LAS surfels`（`~39 s`）/`pass3`（`26.5 s`）与 `Supervision` 几何/写盘流水线。
  3. **`HardwareProfile` 在 `i7-13700F`（`16C/24T`）上曾探测为 `15C/23T`（已修复）**：根因为 `ProbeCpuTopology` 循环误用联合体 `sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)`（80 B）校验紧凑 `RelationProcessorCore` 记录（48 B），导致末核被丢弃；已在终审修复波改为 `offsetof(..., Processor)` 头尺寸校验并补充打包缓冲单测，修复后实测 `16C/24T`（`resolved_workers = 24`, `resolved_ba_workers = 16`）。
  4. **室外高频掩码 `.gsmk` 体积略高于 PNG（`日本` `+18.6%`）**：属纯 RLE 对高频边缘的固有特性（`zstd` 包裹或维持现状需结合下游加载速度权衡，待 `GeosunSplat` Task 3 后评估）。
  5. **待完成下游门禁**：**Pending Task 3 (`GeosunSplat` `.gsmk` integration)** —— `厦门室内`/`日本` `GeosunSplat 10k --eval` 与 `gs_train.exe` 500-iter 冒烟。

---

## 65. 全量 15 场景端到端 Benchmark：预处理 + 整块 (24GB) vs 分块 (8GB) 双训练与 `SupervisionWritePool` 竞态修复（2026-12-29 / 12-30）

- **Benchmark 范围、版本与口径**（RTX 4090 24 GB / `i7-13700F` 16C24T / 32 GB RAM；独立产物保留于 [work/benchmark-20261229](../work/benchmark-20261229)，含 [run_benchmark.ps1](../work/benchmark-20261229/run_benchmark.ps1)、[summary.md](../work/benchmark-20261229/summary.md) 与 [summary.json](../work/benchmark-20261229/summary.json)）：
  - **版本**：`GeosunPre 2.0.0 (v1.2.4-106-g92d1963)`（前 10 景运行于 `92d1963`，第 12–15 景及补跑的 `涵洞` 运行于含本次 `BoundedResultPool` 竞态修复的 `92d1963-dirty`）+ `GeosunSplat v2.0.0-dev-153-gb5a2a7cbd`（含原生 `.gsmk` 掩码读取、4 段过渡带天空零空间保护与分块代理尾隔离修复）。
  - **场景与流程**：覆盖 `D:\Data` 除 `装修` 外全部 **15 个场景**（共 `15,355` 张配准图），按图数升序依次执行 `geosunpre run` → `geosunpre check --project` → `GeosunSplat --headless --export ply --seed 42`（整块）→ `GeosunSplat --headless --export ply --seed 42`（分块）；无 `--eval`、不导出 `sog`/`mesh`/`osgb`、默认合并天空盒（`--export-background`），供后续人工目视对比。
  - **双训练显存口径**：
    - **整块训练（Single）**：`GSPLAT_DISABLE_PARTITION=1`（按本机 RTX 4090 24 GB 满血上限 `47.3M` 跑全场景画质天花板参照）。
    - **分块训练（Partition 8GB）**：`GSPLAT_FORCE_PARTITION=1` + `GSPLAT_VRAM_BUDGET_GB=8`（不改代码，模拟 8 GB 显卡 `target=4.0M / max=5.8M / stage1=2.2M / proxy=400k` 自动决定切块数；未超 8 GB 块阈值的小场景自然保持 `1b`）。

- **首轮发现并当场修复的并发竞态 Bug（`涵洞`）**：
  - **现象**：第 10 景 `涵洞` 在 `ExportSupervision` 结束后的回读检查抛出 `Unexpected supervision output contract`：磁盘上 832 张 `.gsd`/`.gsn` 已全部写完，但 `supervision.json -> images` 仅含 831 条（缺失第 814 号图 `R/2443-026820-699_00434-R.JPG`，日志未打印 `832/832`）。
  - **根因**：[src/geometry/supervision.cpp](../src/geometry/supervision.cpp) 原 `SupervisionWritePool::DrainAll()` 在调用 `DrainLocked()` 解锁执行 `consume()` 期间，若最后一个 worker 完成并执行 `completed_.push_back(res); --in_flight_;` 使 `in_flight_` 归零，主线程重加锁返回后立即命中 `if (in_flight_ == 0) break;` 退出，将末条已完成结果（或同窗口异常 `err_`）遗弃在 `completed_` 中。
  - **修复与验证**：将 `SupervisionWritePool` 抽为 [src/geometry/supervision.h](../src/geometry/supervision.h) 中的 `BoundedResultPool<T>`，`DrainLocked()` 改为 `while (!completed_.empty() || err_ != nullptr)` 循环、`DrainAll()` 退出条件改为 `in_flight_ == 0 && completed_.empty() && err_ == nullptr`、`Enqueue()` 改 `while` 严守有界上限；在 [tests/test_geometry_supervision.cpp](../tests/test_geometry_supervision.cpp) 新增确定性复现单测 `Supervision_WritePoolDrainAllNeverDropsLastResultOrError`（32 轮末项完成竞态 + 16 轮末项异常竞态 + 16 线程 2,000 任务压测）。Dev 构建 0 警告且 CTest `2/2`（`131/131`）全通过；Delivery 构建 0 警告且 `Supervision_WritePoolDrainAllNeverDropsLastResultOrError` 与 `geosun_sdk_unit_tests` 通过（另测出与本次无关的既有单测 `StaticMasks_SkyBoundaryProtectsWhitePillarsAndRescuesWires` 在 Delivery 下失败、Dev 下通过）。`涵洞` 清理失败残留后冷启动补跑一次性通过全部 4 阶段（且随后 4 个大场景零复现）。

- **全量 15 场景端到端实测结果（`15/15` 全阶段 PASS，总流水线耗时 `6h 20m 03s`，总占盘 `83.52 GB`，D 盘剩余 `344.9 GB`）**：
  - **`GeosunPre` + `check`（`15/15` PASS）**：`15,355/15,355`（100%）注册，`shutter.used = true` `15/15`、`cleanup.used = true` `15/15`、`photometric.calibrated = true` `15/15`（`涵洞` 主动光生效）、零深度帧 `0/15,355`、`LasDriftWarp` 精准仅在 `厦门室内`(`translation`) 与 `日本`(`se3`) 启用、零 `.work`/`.pending`/`.las_scratch` 残留；总预处理耗时 **`1h 30m 17s`**（`5,416.6 s`，较 §62 `1h 45m 41s` 再提速 **`1.17×` / 省 `15m 24s`**，较 §55 `2h 56m 41s` 提速 **`1.96×`**），总 `pre/` 体积 **`55.22 GB`**（较 §62 `56.68 GB` 降 `1.46 GB`）。
  - **`GeosunSplat` 整块（24 GB 4090，`15/15` PASS）**：总耗时 **`2h 47m 00s`**，总导出高斯 **`140.71M`**（`8.91 GB` PLY），全部 `ModelHealth` `nan = 0`、`aspect p95 = 39.9–40.0`、零 OOM；因现行 24 GB 单卡上限为 `47.3M`，`公园` 整块由 §62 的 `23.84M` 提升至 `46.73M`（`52:46`）。
  - **`GeosunSplat` 8 GB 分块（`15/15` PASS）**：总耗时 **`2h 01m 55s`**（较整块快 **`27.0%` / 省 `45m 05s`**），共切出 **`45` 块**（8 景自动多块切分：`篮球场 2b`、`厦门室外 2b`、`树林 2b`、`古建筑 2b`、`电力 3b`、`南非展会 3b`、`日本 8b`、`公园 16b`；7 景自然保持 `1b`；`has_z_split = 0`），总核心高斯 **`145.87M`** / 拼接 PLY 总高斯 **`145.93M`**（`7.61 GB` 拼接 PLY，`19.38 GB` 含 `shards/` 与 `partition_state/`）；超大场景优势显著——`日本`（`8b`）提速 `25.0%`（`23:59 → 17:59`），`公园`（`16b`）在突破 4090 单卡上限至 **`51.73M`**（`+10.7%`）的同时提速 **`28.5%`**（`52:46 → 37:44`）。

| # | 场景（图数） | `Pre` 耗时 / 重投影 (`med/p90`) / 平面 (`med/p90`) / `warp` / `diff` / 体积 | `Single (24GB)` 耗时 / 步数 / 高斯数 (`PLY`) | `Partition (8GB)` 耗时 (`S1+S2`) / 块数 / 高斯数 (`PLY`) | 总耗时 |
| :-: | --- | :---: | :---: | :---: | ---: |
| 1 | **`室内`** (`276`) | `01:23` / `0.956/2.142 px` / `5.08/32.62 mm` / `F` / `91.8%` / `0.72 GB` | `03:07` / `20k` / `1.90M` (`123.1 MB`) | `02:37` (`01:18+01:18`) / `1b` / `2.00M` (`106.6 MB`) | `07:08` |
| 2 | **`小场景`** (`296`) | `01:34` / `0.744/1.829 px` / `3.26/16.28 mm` / `F` / `98.2%` / `0.76 GB` | `04:04` / `21k` / `3.61M` (`233.9 MB`) | `02:55` (`01:18+01:36`) / `1b` / `3.56M` (`190.1 MB`) | `08:34` |
| 3 | **`篮球场`** (`536`) | `02:56` / `0.618/1.661 px` / `2.88/16.18 mm` / `F` / `85.6%` / `2.25 GB` | `06:55` / `30k` / `6.36M` (`412.3 MB`) | `04:51` (`01:18+03:30`) / **`2b`** / `6.30M` (`336.4 MB`) | `14:44` |
| 4 | **`生产车间`** (`560`) | `03:05` / `0.825/1.959 px` / `4.21/24.32 mm` / `F` / `88.1%` / `1.40 GB` | `04:32` / `30k` / `2.90M` (`188.0 MB`) | `03:21` (`01:08+02:12`) / `1b` / `2.89M` (`154.5 MB`) | `11:00` |
| 5 | **`厦门室外`** (`566`) | `03:31` / `0.681/1.794 px` / `4.31/23.15 mm` / `F` / `89.9%` / `1.94 GB` | `06:31` / `31k` / `6.75M` (`437.6 MB`) | `04:42` (`01:15+03:24`) / **`2b`** / `6.83M` (`364.8 MB`) | `14:46` |
| 6 | **`展厅`** (`588`) | `02:59` / `0.844/2.011 px` / `4.51/20.22 mm` / `F` / `89.0%` / `1.57 GB` | `05:40` / `31k` / `4.00M` (`259.3 MB`) | `04:03` (`01:17+02:45`) / `1b` / `3.94M` (`210.3 MB`) | `12:43` |
| 7 | **`友好医院`** (`594`) | `03:05` / `1.016/2.232 px` / `5.42/32.20 mm` / `F` / `92.8%` / `1.26 GB` | `05:39` / `31k` / `2.90M` (`187.8 MB`) | `04:17` (`01:31+02:45`) / `1b` / `2.92M` (`155.7 MB`) | `13:02` |
| 8 | **`树林`** (`635`) | `03:20` / `0.771/1.850 px` / `13.83/46.10 mm` / `F` / `90.2%` / `3.15 GB` | `08:36` / `33k` / `7.56M` (`490.4 MB`) | `05:43` (`01:22+04:18`) / **`2b`** / `7.34M` (`391.9 MB`) | `17:41` |
| 9 | **`电力`** (`740`) | `04:01` / `0.559/1.611 px` / `4.19/23.81 mm` / `F` / `90.5%` / `2.47 GB` | `10:06` / `36k` / `8.90M` (`577.0 MB`) | `06:28` (`01:40+04:44`) / **`3b`** / `9.62M` (`513.9 MB`) | `20:37` |
| 10 | **`涵洞`** (`832`) | `04:27` / `0.733/1.809 px` / `6.40/21.76 mm` / `F` / `88.8%` / `2.55 GB` | `06:29` / `38k` / `4.10M` (`266.2 MB`) | `04:56` (`01:20+03:35`) / `1b` / `4.11M` (`219.3 MB`) | `15:55` |
| 11 | **`厦门室内`** (`878`) | `06:28` / `1.014/2.237 px` / `8.45/44.20 mm` / `trans` / `89.9%` / `2.15 GB` | `06:45` / `40k` / `2.97M` (`192.9 MB`) | `05:08` (`01:21+03:45`) / `1b` / `2.97M` (`158.5 MB`) | `18:23` |
| 12 | **`南非展会`** (`1,073`) | `05:38` / `0.894/2.042 px` / `3.41/18.78 mm` / `F` / `97.8%` / `3.40 GB` | `10:03` / `45k` / `10.00M` (`648.5 MB`) | `07:56` (`01:15+06:36`) / **`3b`** / `9.46M` (`505.4 MB`) | `23:41` |
| 13 | **`古建筑`** (`1,438`) | `07:47` / `0.735/1.821 px` / `4.93/23.72 mm` / `F` / `95.0%` / `3.99 GB` | `11:48` / `53k` / `7.70M` (`499.0 MB`) | `09:17` (`01:32+07:40`) / **`2b`** / `7.75M` (`413.7 MB`) | `28:57` |
| 14 | **`日本`** (`2,035`) | `11:43` / `0.813/1.943 px` / `10.07/66.93 mm` / `se3` / `70.1%` / `8.35 GB` | `23:59` / `66k` / `24.35M` (`1579.1 MB`) | `17:59` (`02:10+15:40`) / **`8b`** / `24.52M` (`1309.5 MB`) | `53:48` |
| 15 | **`公园`** (`4,308`) | `28:21` / `0.674/1.777 px` / `4.83/22.26 mm` / `F` / `93.8%` / `19.26 GB` | `52:46` / `103k` / `46.73M` (`3030.2 MB`) | `37:44` (`03:31+33:57`) / **`16b`** / **`51.73M`** (`2762.9 MB`) | `01:59:05` |
| **合计** | **15 景（`15,355` 图）** | **`01:30:17`** / `check 00:52` / `15/15 PASS` / **`55.22 GB`** | **`02:47:00`** / **`140.71M`** (`8.91 GB`) | **`02:01:55`** / **`45b (8 景多块)`** / **`145.93M`** (`7.61 GB`) | **`06:20:03`** |

- **未验证项**：按需求本次不含 `--eval` 定量评测、不导出 `sog`/`mesh`/`osgb`，整块与分块 30 份 PLY 的主观清晰度、几何平整度与跨块接缝质量待人工目视验收。

---

## 66. 跨仓四簇漂浮脏点根因架构重构与 8 实景端到端验证（`古建筑` 指定视口 `Rings 0.05` 闭环 + 多场景审计，2026-12-30）

- **问题定位与四簇根因闭环**（针对 `output\古建筑\output` 自由视口 `(-10.43, 18.62, 1.85) · 视距 3.06 m · vFOV 90° · 1928×1096` 在 `53,000` 步及 `Rings 0.05` 模式下暴露的漂浮伪影，严禁阈值打补丁，从跨仓物理与数学契约根治）：
  1. **簇 1A & 1B（亭廊敞口 ~45 颗半透青白巨盘、立柱侧边 `5–15 cm` 青蓝晕边浮环 + 美人靠前纯黑减光环 + `PPISP`/`BilateralGrid` 规范简并）**：
     - **跨仓色域失配与曝光规范简并**：`GeosunPre` 在线性光空间完成光度标定（亭内向外逆光帧保留最高 `+4.99 EV` 线性残差），而下游 `GeosunSplat` 原 `PPISP` 与 `BilateralGrid` 在非线性 sRGB `[0, 1]` 域直接乘 `2^{ev}` 且无高光软肩部滚降；进一步地，首次访问对数比均值曝光初值受 Jensen 不等式（$\mathbb{E}[\log_2 M] < \log_2 \mathbb{E}[M]$）系统偏暗，且每图 `BilateralGrid` `ch0` 缺乏帧级标量自由度正交化，导致 `0.35–1.06 EV` 全局曝光滞留在训练期双边网格内、评测期禁用网格后大幅掉分（如 `00127-R` `16.83 vs 24.61 dB`、`00413-R` `10.46 vs 19.91 dB`）。
     - **`BilateralGrid` 负 EV 塌缩、`splat_obs_weight` 自消零与低不透明度 `free_space` 梯度消失**：原一阶 TV 映射 `ev_to_tv_coord` 在负端导数坍缩 `45.3×`，深度引导混合采样在半空挖出 `-6 EV` 凹坑，配合对称 `obs_weight` 掐断过亮浮盘梯度；而用经局部负 EV 压暗后的 `I_corr` 与 `I_gt` 比较残差存在循环自消零，且亭内 `+4.99 EV` 逆光跨高反差暗柱边缘的光学溢光/右截断饱和高光拉拽柱边高斯向外扩张，院外净空视角 `free_space` 对 `op = 0.04–0.20` 幽灵环又因 Sigmoid 导数 `op*(1-op)` 衰减无法清除 `Rings 0.05` 可见青环。
  2. **簇 2（檐下挂落木雕镂空封孔暗盘）**：
     - 上游 `BuildLasSolidGrid` 四象限桥接未检查中心镂空处穿透到后墙的实测激光回波（`las_depth > md + tol`），且近景相对连续容差 `0.15 * d` 在 `5.35 m` 处宽达 `0.80 m`（叠加 `rgb_blind` 过曝孔放行），将 `00470-R` 挂落区 `89.4%` 镂空像素误标为 `255 Solid Keep` 触发下游 Alpha 封孔屏障。
     - 下游 `trainer_step_loss.cpp` 硬编码 `couple_normal_alpha = true` 架空了 `value_only_geometry_grad = true`，且光栅反向核 `RasterizeToPixelsFromWorld3DGSBwd{Impl,Micro}.cuh` 仅检查 `extra_depth.value_only_normal_grad` 漏检主通道 `grad_planes.value_only_normal_grad`；同时净空违例（`in_free_space`）处未门控切断法向旋转与 `NormalFlatness` 压平梯度。
  3. **簇 3（美人靠上方坐姿行人动态残留红影与 `3D -> 2D` 掩码失配）**：
     - 上游 `DynamicLasFilter` 逐点帧局部计数中，中远距（`10–16 px`）分割漏检帧 `state == 0` 一票否决近距通次（Pass 3）高立体角动态检出（占漏网点 `96.48%`），且无前景静态深度遮挡校验（占 `3.52%`），另 `>100M` 去重区间过滤路径存在双端 `&&` 漏判；仅剔除 3D 点云后，远距通次（Pass 2–5）分割漏检帧的 2D `.gsmk` 在无遮挡坐姿红衣像素处仍保留 `255/192`，继续在美人靠右柱角驱动生成 4 颗红色浮环（`op = 0.07–0.22`）。
  4. **簇 4（右上屋脊上方 `6.10 m` 飞碟化半透暗色墨镜巨盘）**：
     - 上游将框外 `100 m` 无点云种子的灰暗建筑与框内 `23–29 m` 细枝混编为同一 `192` 频段，且 `ComputeOutOfBoxGrid` 盲目 `3×3` 腐蚀加 `FuseGeoSkyMaskInPlace` 的 `!is_rim` 豁免在框外建筑对天上沿留下 `6–7 px` 全分辨率 `192` 暗边（另封闭室内 `BuildIndoorSkyIgnoreGrid` 存在重复二次 `5×5` 椭圆腐蚀吞噬窄窗天空块）；下游 `roi_weight_map.cu` 见框内树枝高斯膨胀覆盖该射线即把权重翻转为 `1.0×`，叠加按针孔相机标定的 `max_screen_share = 0.08` 在 `180°` 鱼眼上过宽 `2.5×` 及 `gaussian_screen_share` 对低不透明度浮环缩小支撑半径，奖励枯枝吹成 `6 m` 暗盘压暗天空盒。

- **跨仓架构级改造与顺带根治的底层缺陷**：
  - **`GeosunPre`（Dev `geosunpre.exe` & Delivery `gs_pre.exe` `/W4` 零告警，CTest `2/2` 全绿）**：
    1. **三维立体角体素多通次动态滤波 + 抗行走轨迹误抹的四维活跃簇 `3D -> 2D` 同步动态掩码一致性**（[src/geometry/dynamic_las_filter.h](../src/geometry/dynamic_las_filter.h)、[src/geometry/dynamic_las_filter.cpp](../src/geometry/dynamic_las_filter.cpp)）：升级为四态掩码（`3` 为紧邻动态边缘的 1-grid-px 静态边界，`0.15×` 降权且不写入遮挡深度）+ 每帧粗网格前景静态 Z-Buffer（`4 mm` 量化 + 1 格扫描线闭合）+ 近景操作员/路人巨型剪影四向跨度投影阴影剔除（`d > 3.5 m, ±1.35 m` 阻断贴脸人影在顶梁/塔檐投下虚假 `w_dyn` 与 `occ_by_mask`）+ 64 分片无锁确定性 `6 cm` 3D 体素 `1/d^2` 立体角投票 + `<= 9.0 m` 纯静态常驻时间桶保护与远距纯静态多数帧共识过滤 + 三角不等式 `0.18 m` 坐姿晃动闭包；修复去重区间双端 `||` 判定并统一冷/热导出 `PrimeFromPackedCache`。进一步将已确认动态体素按有界空间半径（`<= 0.75 m`）与时序重叠聚类为多时段四维活跃占据簇（按精确簇级 LiDAR 命中区间及穿透净空 `CLEAR` / 近距静态 `CLEAR` 切分时段，瞬态 `< 2.5 s` 行走片段采用 `±0.75 s` 窄边界防止长走廊涂抹、多通次驻留片段桥接 `<= 180 s` 跨通次空档），在 `ExportSupervision` 中（独立于 `fuse_geo_sky`/`ignore_out_of_box` 开关强制同步写回）经 `BuildDynamicOcclusionGrid`（2 轮卷帘读出对齐 + 扫描线间隙闭合半径 + **同步帧 LiDAR 穿透净空否决**与 **`<= 5.5 m` `9×9` 高置信静态 2D 掩码否决** + `1024` 网格 `3×3` `static_las_depth` 厘米级立柱剪影与 `256×256` `2×2` 一致 `static_zbuf` 实心墙反穿墙双层前景遮挡门控）将无遮挡活跃动态投影区在 `.gsd`、`.gsn` 与交付 `.gsmk` 中同步置 `0`（较未加空间半径与同步穿透否决的中间态在 `古建筑`/`厦门室内`/`展厅` 分别剔除 `61.1%` / `79.0%` / `72.4%` 行走轨迹静态误遮像素，空椅通次 Pass 1、木雕门扇地砖与前景红柱 100% 零误遮）。
    2. **镂空穿透激光否决、室外 5 段掩码（新增 `176 Exterior Transition`）与室内单次腐蚀修复**（[src/geometry/supervision.h](../src/geometry/supervision.h)、[src/geometry/supervision.cpp](../src/geometry/supervision.cpp)、[src/export/bundle_export.cpp](../src/export/bundle_export.cpp)）：`BuildLasSolidGrid` 改为射线角分辨率自适应连续容差、非对称前景遮挡悬挑保护、`3×3` 尺度漂移不变穿透激光回波否决与 `rgb_blind` 否决；`OutOfBoxIgnoreVersion = 4` 将框外建筑/地形编码为独立字节 **`176`**（框内前景条件化 1-grid-px 保护带 + 取消 `sky_rim` 对框外建筑上沿的 `192` 回升），修复 `BuildIndoorSkyIgnoreGrid` 重复腐蚀使窄窗外天空正常置 `0` 且封闭室内严格保持 `{0, 255}`；同步升级 `CheckBundle` 与 [docs/output.md](output.md)、[docs/supervision.md](supervision.md)。
  - **`GeosunSplat`（Dev `GeosunSplat.exe` CTest `424/424` 全绿 & Delivery `gs_train.exe` 多 SM 打包零新增告警）**：
    1. **全链路线性光光度模型、`PPISP` ↔ `BilateralGrid` 有效 sRGB 单位增益流形正交化、天空盒保色去软肩部/右截断 Tobit 监督与抗右截断/反压暗 `splat_obs_weight`**：`PPISP`（`ppisp_math.cuh` / `ppisp.cu`，Checkpoint v5 兼容）升级至线性光域并带 `0.83`（`0.920 sRGB`）C1 双曲软肩部滚降，首次访问曝光初值改为线性亮度总和比估计器 `0.90 * log2(sum_gt / sum_in)` 消除高反差帧 Jensen 欠估；在 `ppisp_inverse_chw_kernel` 天空分支中以最大通道范数 `ppisp_soft_knee_linear_inv(max_c)` 保色度反解并结合 `m_lin > 0.88` 饱和高光中性去饱和（消除 8-bit 过曝天空 1–4 LSB 通道不对称经逐通道 `1/(1-y)` 奇点放大出的鲑鱼橙伪色），同时在 `BackgroundSH::backward_segment_and_ignore` 对正 EV 帧（`ev > +0.05 EV`）的 8-bit 饱和天空像素（`>= 0.96`）施加单边 Tobit 右截断门控（`pred > target` 时零梯度，防止饱和上限将明亮白天下拉发灰）；`BilateralGrid`（`ExposureChroma`）升级至线性光域并新增前景高斯-牛顿单元支撑加权 `zero_dc_per_image`（`mode_flags & 4`，在 `ppisp_active()` 时启用）：对梯度与参数同步投影，将 `ch0` 投影到与 sRGB 光度损失及 `eval_photo_align` 驻点严格匹配的单位有效 sRGB 增益流形 $\sum_{a_i > 0} a_i (2^{g_{0,i}/2.2} - 1) = 0$（3 步牛顿迭代，无支撑单元保持 `0`）、`ch1..8` 保持零加权均值，从数学结构上消除帧级标量曝光/色偏在 `BilateralGrid` 中的滞留；`ev_to_tv_coord` 改为 `[-3.5, +3.5] EV` 奇对称映射，深度引导优先 `median_depth` 结合 `16×16` 米制深度补洞；`compute_radiometric_obs_weight` 封顶正 EV 反向线性雅可比放大（`> +1.25 EV` 起按 `2^{-(ev-1.25)}` 限幅至 `<= 2.38×`），`build_residual_snr_splat_obs_weight_kernel` 同时接收 `raw_rgb` 与 `corrected_rgb`，抑制正 EV 提亮下右截断饱和高光（`max_c(gt) > 0.92`）的虚高向上拉拽，并用解析逆 Wiener 曲线解除负 EV 凹坑对宏观亮浮环（`r_max > 6/255`）的自消零庇护（`<= 6/255` 8-bit 暗噪严格保持 §48 Wiener 抑制）。
    2. **`176` 框外掩码全链路零吸引、裁剪框出口 `free_space`、三反向核一致净空空间 VJP 门控与低不透明度尾部渐近补偿**：全管线锁定 `176` 为 `0×` 光度/梯度/法向/增密/网格烘焙权重并在 `3×3` 非细线结构像素施加裁剪框出口 `d_free = t_exit - max(1.0m, 0.05*t_exit)` `1×` 净空清理；修复 `couple_normal_alpha = !value_only_geom` 与反向核 `grad_planes.value_only_normal_grad` 门控；在 `bwd_kernel`、`bwd_splat_kernel` 与 `bwd_micro_kernel` 三处反向核严格一致地于 `in_free_space` 处：① 切断法向旋转/`NormalFlatness` 与增密误差累加，② 以连续 `v_alpha = fminf(0.f, v_alpha + fs_eff)` 抵消逆光溢光驱动高斯向实测净空膨胀的空间协方差/位移负梯度（保持 `1e-5` AoS 反向位级对偶），③ 对 `opac < 0.20` 幽灵环施加有界 `0.20 / max(opac, 0.025)`（`<= 8×`）Sigmoid 尾部导数补偿以清除 `Rings 0.05` 柱边青环（`pixel_has_thin_structure` 悬空细导线豁免 `in_free_space` 不受影响）；同时在 `screen_share.cuh` 施加 `eff_opacity >= 0.35` 支撑半径下限并按 `2*f/max(W,H)` 自动归一化广角鱼眼默认 `max_screen_share`。
    3. **验证中顺带捕获并根治的两项底层运行时/光栅化缺陷**：① `CudaMemoryPool` / `cuda_event_pool` 增加 Win32 SEH 流句柄存活探针 `is_cuda_stream_handle_valid` 与死流归零回退，根治外部提前 `cudaStreamDestroy` 引发的 `0xc0000005` 析构崩溃；② `gsplat` `IntersectTile.cu` / `Intersect.cpp` 新增 `sort_by_depth_deterministic_gids`（32 位精确 IEEE-754 深度拼合规范 `gid` 破平），根治多块 `atomicAdd` 竞态与 `u24` 截断造成的跨运行非确定性抖动（200 次重复验证 100% 位级确定）。

- **`古建筑`（`1,438` 图，`53,000` 步）指定视口四簇脏点、曝光正交化与全场景定量演进**（产物目录 `D:\experiments\geosun-20261230-floater-arch\`）：
  - 上游预处理改善：美人靠坐姿动态残留在 `points3D.ply` 中由 **`283 -> 2` 颗（`-99.3%`）**，且 `dynamic_mask_consistency` 在 `1,365 / 1,438` 图上精准同步遮蔽 `1,520` 个有界四维动态簇（`48.05M` 像素，Pass 1 空椅、走廊木门地砖顶梁与前景红柱 100% 保护，远距通次坐姿红衣 100% 遮蔽）；`00465-R` 框外建筑对天剪影 `192` 泄漏像素由 **`461 -> 107 px`（`-76.8%`）**，`geosunpre check` **`passed: true`**。

| 评测维度 / 指标（`古建筑` `53,000` 步，全 `1,438` 视图） | 旧基线（`output\古建筑\output`） | 第一轮（`古建筑-53k-v3`） | 终版（`古建筑-53k-v5`） | 较基线变化 |
| --- | :---: | :---: | :---: | --- |
| **簇 1A**：亭廊敞口半透青白巨盘（视口锥内 `s_max > 0.15m`） | `7` | `0` | **`0`** | **`-100.0%`** |
| **簇 1A 细项**：前/中红柱轮廓 `[0.16..0.55m]` 空域青蓝浮环（`Rings 0.05`） | 巨盘淹没 | `8 + 1` 颗 | **`0 + 0` 颗** | **`-100.0%`（`Rings 0.05` 柱边完全干净）** |
| **簇 1B**：美人靠前底部纯黑减光巨环 | `3` | `0` | **`0`** | **`-100.0%`** |
| **簇 2**：檐下挂落木雕镂空封孔暗盘（`op > 0.5`） | `34` | `0` | **`0`** | **`-100.0%`** |
| **簇 3**：美人靠右柱角坐姿动态残留红浮环（`op > 0.03`） | `16` | `4` | **`0`** | **`-100.0%`（`RGB`/`点云`/`Rings 0.05` 全净）** |
| **簇 4**：右上屋脊上方飞碟化暗盘（`> 1.0 m` / `> 1.5 m`） | `51` / `18` | `0` / `0` | **`0` / `0`** | **`-100.0%`** |
| 全场景前景巨型高斯（`s_max > 1.0 m`，院内+亭廊 / 外围树冠） | `138` | `0 / 0` | **`0 / 0`** | **全场景 `-100.0%`** |
| **天空盒 SH3 中性色度（`horizon / zenith` 线性 RGB）** | 中性白 | 中性白 | **`(1.134, 1.129, 1.129) / (1.463, 1.504, 1.551)`** | **纯净无偏色明亮阴天白（零鲑鱼橙高光伪色）** |
| **曝光滞留 `eval_photo_gain_ev`（`mean / p50 / |ev| p95`）** | `+0.237 / +0.214 / 0.643 EV` | `+0.187 / +0.155 / 0.575 EV` | **`+0.0235 / +0.0098 / 0.1217 EV`** | **`p50` 缩减 `21.9×`（`|ev|>0.25`: `648 -> 22` 帧，`-96.6%`）** |
| **全 `1,438` 视图 Unaligned PSNR / Aligned PSNR** | `19.0825 / 19.2388 dB` | `20.1504 / 20.3514 dB` | **`22.1576 / 22.4553 dB`** | **`+3.0751 / +3.2165 dB`（较 `v3` 再升 `+2.01 / +2.10 dB`）** |
| **全 `1,438` 视图 Photo-Aligned PSNR（与 Unaligned 差值）** | `21.9830 dB` (`2.90 dB`) | `22.3572 dB` (`2.21 dB`) | **`22.3282 dB` (`0.171 dB`)** | **`+0.3452 dB`（曝光滞留缺口收敛至 `0.171 dB`）** |
| **全 `1,438` 视图 SSIM / Aligned SSIM** | `0.7454 / 0.7506` | `0.7556 / 0.7625` | **`0.7676 / 0.7759`** | **`+0.0222 / +0.0253`** |
| 法向夹角 / `depth_absrel` / `depth_std_p50` | — / `0.00612` / `40.1 mm` | `11.44°` / `0.00553` / `34.3 mm` | **`11.00°` / `0.00544` / `30.9 mm`** | **`-0.44°` / `-11.1%` / `-22.9%`** |

- **跨场景 8 实景端到端验证、OEM 交付态核验与主动质量审计**（`D:\experiments\geosun-20261230-floater-arch\`，`seed=42, test_every=8`）：

| 场景（图数 / 步数） | `Pre` 注册 / `check` | 重投影 `med/p90` (px) | 平面 `med/p90` (mm) | 漫反射覆盖率 | `PSNR` (dB) | `Aligned PSNR` | `Photo-Aligned PSNR` | `ev_p50` (EV) | `SSIM / Aligned` | 法向误差 / `Depth AbsRel` | 专项画质与边界审计 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **`古建筑-v5`** (`1438` / `53k` 全评) | `1438/1438` **PASS** | `0.735 / 1.822` | `5.82 / 26.78` | `95.0%` | **`22.1576`** (`+3.08`) | **`22.4553`** (`+3.22`) | **`22.3282`** (`+0.35`) | **`+0.0098`** | **`0.7676 / 0.7759`** | `11.00°` / `0.00544` | `Rings 0.05`/`点云`/`RGB` 四簇脏点、柱角 4 红环、柱边 ~20 青环与树冠后天空暖色偏全部清零，走廊木门地砖 `75.5M` 静态像素完整恢复；`mesh` 导出 OSGB+PLY **PASS**（`241` 节点/`273` 图集页/`2.39M` 面，零浮面） |
| **`小场景`** (`296` / `20k`) | `296/296` **PASS** | `0.743 / 1.830` | `4.55 / 18.57` | `98.2%` | **`21.4501`** | **`21.8856`** | **`22.7244`** | — | **`0.7891 / 0.7972`** | `8.40°` / `0.00696` | 近景操作员干净抹除，`giant(>1m)=0`；`.gs/c0..c2` 交付态 `check` + `gs_train.exe` 500 步导出 PLY/SOG **PASS**；M3 双分块空间分区全链路 **PASS** |
| **`厦门室内-v5`** (`878` / `10k` 对标 §61) | `878/878` **PASS** | `1.013 / 2.235` | `7.38 / 47.88` | `90.0%` | **`24.3307`** (vs §61 `21.68`, **`+2.65 dB`**) | **`24.5051`** (**`+2.71 dB`**) | **`24.5749`** (**`+1.45 dB`**) | **`-0.0048`** | **`0.8784 / 0.8822`** (`+0.0096`) | **`5.37°`** / `0.00849` | 严守 `{0, 255}` 封闭室内契约，`dynamic_mask_consistency` 较无穿透否决态削减 `79.0%` 静态误抹（`91.3M -> 19.2M` px，覆盖 `655` 图），透明玻璃门外视差清晰、零穿玻璃伪影 |
| **`展厅-v5`** (`588` / `10k`) | `588/588` **PASS** | `0.842 / 2.016` | `4.42 / 18.55` | `89.1%` | **`24.3781`** | **`24.7764`** | **`24.8970`** | **`-0.0170`** | **`0.8437 / 0.8531`** | `7.14°` / **`0.00788`** | 严守 `{0, 255}` 室内掩码契约（`0` 杂散 `128/176/192`），`dynamic_mask_consistency` 削减 `72.4%` 静态误抹（`34.5M -> 9.5M` px，覆盖 `479` 图），`depth_absrel` 再降 `7.8%` |
| **`室内-v5`** (`276` / `Pre+check`) | `276/276` **PASS** | `0.959 / 2.145` | `5.07 / 31.76` | `92.3%` | — | — | — | — | — | — | 严守 `{0, 255}` 室内掩码契约，`dynamic_mask_consistency` 削减 `58.7%` 静态误抹（`38.0M -> 15.7M` px，覆盖 `254` 图；注：3 个实景室内包中 `geometry-base` `p_sky>=0.5` 无 `>=16` 格开放窗天块，`BuildIndoorSkyIgnoreGrid` 非零门窗天空遮蔽由单测 `TestIndoorWindowSkyMaskedZeroWithoutSkyBand` 精确覆盖） |
| **`涵洞-v5`** (`832` / `10k` 对标 §58) | `832/832` **PASS** | `0.727 / 1.801` | `6.75 / 25.29` | `82.1%` | **`14.4564`** (vs §58 `14.02`, **`+0.44 dB`**) | **`14.4957`** | **`14.6558`** (`+0.06 dB`) | **`-0.0302`** | `0.4344 / 0.4271` | **`13.97°`** / **`0.02275`** | 端到端含 `dynamic_mask_consistency`（仅 `1.42M` px / `0.021%`），主动补光暗隧零紫斑回退（§48 守恒），`depth_absrel` 再降 `6.4%`；末端 `00427-L..00442-L` 背向手持雷达盲锥局部无点云空洞维持原状 |
| **`电力-v5`** (`740` / `33k` 全程) | `740/740` **PASS** | `0.560 / 1.610` | `6.73 / 69.96` | `90.5%` | **`17.0640`** (较 `v3` **`+0.21 dB`**) | **`17.3952`** (**`+0.22 dB`**) | **`17.3945`** | **`-0.1035`** | **`0.4547 / 0.4730`** | **`17.35°`** / `0.03378` | 端到端含 `dynamic_mask_consistency` 与右截断天空监督：高空 `[4.5, 18m]` 1–3 px 悬空细导线高斯保留 **`172,893` 颗**（较 `v4` `172,537` 颗 `100.2%` 完整保留，中位不透明度 `0.9114` 连续锐利）、白色电杆顶段实心零黑洞（§54 守恒）、镂空护栏未封孔 |
| **`树林`** (`635` / `30k` 全程) | `635/635` **PASS** | `0.770 / 1.848` | `20.26 / 66.98` | `90.3%` | **`16.8023`** | **`17.3119`** | **`17.0055`** | — | **`0.5280 / 0.5649`** | `22.69°` / `0.01623` | 密集松林树冠孔隙与远景 `176` 边界干净，树梢上方零暗色飞碟巨盘 |

---

## 67. 跨仓曝光锚点与斜率解耦（`s=1, b=0` + `scene.dat` v3 `residual_ev`）及薄实体前景实心保护（`古建筑` / `日本` / `涵洞` 实景闭环，2026-12-30）

- **问题根因与两轮排障教训**：
  1. **晴天 PLY 漂白 + `日本` W 型钢护栏变虚（§66 后遗症）**：§66 切线性光 + `PPISP ⊥ BilateralGrid` 正交化后，`PPISP::project_mean()` 强制全帧算术均值为 `0`，将 `日本`（深谷 `residual_ev = +2.95 EV`）与 `古建筑`（暗廊 `+4.3..+5.1 EV`）的右偏均值全局扣成负截距（`b = -1.0..-1.2 EV`），把 919 帧晴天公路拉至 `-0.90 EV`、底色 `SH0` 漂白（`>0.95` 达 `20.97%` / 图 1 周边 `29.57%`）；同时 `c379d60a7` 将 `couple_normal_alpha` 改为 `!value_only_geom`（`false`）后，双面强光比 3 mm 钢板护栏在 `SH0`-only 表达下叠加负 EV 与 `zero_dc_per_image` 跷跷板被掏空为半透明幽灵薄纱（`op_p50 = 0.173, eff_cov = 0.27–0.38`）。
  2. **中间态反例（`benchmark-20261230` 拆东墙补西墙教训）**：首轮若通过 `points3D.ply` 改按 `-pixel_ev_shift` 着色、被动光禁用 Visit-1 初始化 + 1-epoch warmup、`exposure_l1 = 0.015` 以及 `BilateralGrid` `±2.5 EV / 100×` 硬壁垒把截距 $b$ 拉回 `0`，会同步把多场景 `PPISP` 斜率 $s$ 腰斩打崩（`古建筑` 分块 Stage-1 `s = 0.328` 受 `1.39 EV` Adam 行程硬顶封死、`日本` 66k `span95` 由 `4.00 → 1.13 EV` 萎缩 `72%`、`小场景` 萎缩 `81%`），导致 `古建筑` 亭廊敞口靠 3D 视差套利长出 `117` 颗悬空黑烟漂浮点（`Z∈[1.0,2.3] d≥15cm` 达 `219` 颗），而新增的 `solid_surface_guard` 与 `exposure_bleach_reg` 均证实完全无罪。

- **终版解耦架构（方案 ①：纯物理单曝光 `s=1, b=0` + 定向实心保护）**：
  - **`GeosunPre`**：
    1. [src/geometry/photometric.h](../src/geometry/photometric.h) / [src/geometry/static_masks_detectors.cpp](../src/geometry/static_masks_detectors.cpp)：恢复被动光与主动光统一按 `reference_ev - exposure_ev` 着色（保留高光中性 WB 与 `0.92` 软拐点，升级 `kDiffuseViewsFormatVersion = 4`、`photometric_version = 9`），消除初始点云 4 EV 空间亮度撕裂。
    2. [src/geometry/photometric_solver.cpp](../src/geometry/photometric_solver.cpp) / [src/geometry/photometric.cpp](../src/geometry/photometric.cpp)：新增 `ComputeBrightSideReferenceEv`（过滤非有限值，选取 `>= 25%` 峰值密度的最亮 KDE 众数并封顶 `p10 + 0.60 EV`），被动光锚定亮侧晴天主峰（14 景离线核验：`厦门室内` `-0.53 EV`、`友好医院` `-0.62 EV` 精准回正），主动光（`涵洞`）保持原 KDE 众数不变。
    3. [src/io/scene_bundle.h](../src/io/scene_bundle.h) / [src/export/bundle_export.cpp](../src/export/bundle_export.cpp) / [docs/output.md](output.md)：`SceneBundle` 升至 `kVersion = 3`，新增 `kFlagHasPhotometricInfo` / `kFlagActiveLight` 标志位及每帧 `float residual_ev`（无效帧显式写 `NaN`，`CheckBundle` 严格回读校验）。
  - **`GeosunSplat`**：
    1. [src/io/scene_bundle.hpp](../../GeosunSplat/src/io/scene_bundle.hpp) / [src/training/trainer_step_appearance.cpp](../../GeosunSplat/src/training/trainer_step_appearance.cpp)：支持 `scene.dat` v3 `residual_ev`（兼容 v2 / 纯 COLMAP 回退 Visit-1 冷启动）；由 `kFlagHasPhotometricInfo` / `kFlagActiveLight` 门控 `CameraLightGrid` / `CameraVeilingGlare`（纯被动光关闭，主动光全开）。
    2. [src/training/components/ppisp.cpp](../../GeosunSplat/src/training/components/ppisp.cpp) / [src/training/kernels/ppisp.cu](../../GeosunSplat/src/training/kernels/ppisp.cu)：按 `residual_ev` 直接初始化 `PPISP`（`warmup = 0`，第 0 步即 `s=1, b=0`，Single 与 Partition Stage-1 彻底消除 Adam 行程上限）；`project_mean()` 升级为先验偏置零均值 `e_i -= mean_valid(e_j - prior_j)`；被动光启用温和先验中心 Charbonnier 锚定 `exposure_prior_reg = 0.006`（主动光 `0.0`，抑制长训弱连通子区斜率过冲而不阻挡坏帧吸收）+ 前景 `exposure_bleach_reg = 4.0`（跳过天空并按整图像素归一化，防负 EV 漂白）；删除过渡态废弃的 `exposure_l1` 字段与旁路。
    3. [src/training/kernels/bilateral_grid_backward.cu](../../GeosunSplat/src/training/kernels/bilateral_grid_backward.cu)：`zero_dc_per_image` 支撑权重增加 `y_w = min(y_fg, 0.50)` 限幅防局部高光主宰零均值支点，恢复宽松 TV 软边界。
    4. [src/training/kernels/depth_loss.cu](../../GeosunSplat/src/training/kernels/depth_loss.cu) / [src/training/kernels/depth_distortion_loss.cu](../../GeosunSplat/src/training/kernels/depth_distortion_loss.cu) / [src/training/rasterization/gsplat/Ops.h](../../GeosunSplat/src/training/rasterization/gsplat/Ops.h) / [RasterizeToPixelsFromWorld3DGSBwd{Impl,Micro}.cuh](../../GeosunSplat/src/training/rasterization/gsplat/RasterizeToPixelsFromWorld3DGSBwdMicro.cuh)：新增定向 `solid_surface_guard` / `solid_surface_opacity_pull`（`8%` 后开启，仅在 `Solid Keep 255` 且 `!in_free_space` 的近 LAS 穿透/严重空洞像素上对 `opac ∈ [0.03, 0.85)` 施加单向实心保护）与 `depth_distortion_loss` 穿透前景豁免，并在 `trainer.cpp` 完整纳入显存释放生命周期。

- **双仓单测与三景实测闭环（独立目录 `work/opt1-review-20261230`，对比 `work/benchmark-20261230`）**：
  - **编译与单测**：`GeosunPre` Dev & Delivery 零警告编译、CTest `2/2` PASS；`GeosunSplat` Dev（CTest `431/431` PASS）与 `windows-delivery`（`gs_train.exe`）零警告编译；旧 `scene.dat` v2 兼容 1500 步实训冒烟零 NaN PASS。
  - **`古建筑`（53k Single + 8GB Partition）**：`PPISP` 回归 `s = 1.065, b = -0.086, R² = 0.987`（Partition Stage-1 `s = 1.025, b = -0.034`）；走廊 ROI 漂浮点 `d≥40 cm` **`117 → 0`**、`Z∈[1.0,2.3] d≥15 cm` **`219 → 8`**；庭院 `>0.95` 仅 `0.478%`（零漂白）；6 视角 `hole05 = 0.0000`。
  - **`日本`（66k Single）**：`PPISP` 回归 `s = 1.130, b = -0.198, R² = 0.963`（大车阴影坏帧 `00369-L` 吸收至 `-3.17 EV`）；公路↔山谷过渡区漂浮点 `d≥40 cm` **`83,268 → 12,849`（`-84.6%`）**、`d≥100 cm` **`13,375 → 948`（`-92.9%`）**；公路 `p50 = 0.420`（`>0.95 = 8.21%` 无漂白）；W 型钢护栏 `<=10 cm` 覆盖 **`96.93%`**、`alpha p50 = 0.969`、`hole05 = 0.0000`。
  - **`涵洞`（38k Single，主动光）**：`active_light = on`、`CameraLightGrid` + `CameraVeilingGlare` 全开启，6 视角 **Aligned PSNR `11.49 → 12.52 dB`（`+1.04 dB`）**、`SSIM 0.448 → 0.502`、`hole05 = 0.0000`，洞内明亮清晰。

- **后续遗留优化项（Deferred Backlog）**：
  - **方案 ②（训练期保持物理一致 `s=1, b=0` + 导出 PLY / 查看器阶段显式暗部 Tone-Mapping）**：当前方案 ① 为纯物理单曝光 PLY，在 0 EV 裸看下比晴天暗 `4–5 EV` 的无补光灯深暗区（如 `古建筑` 暗廊深处、`日本` 深竹林谷底）按真实物理偏暗（当前已确认可接受）。后续如需让独立导出的 PLY 同时呈现“晴天不过曝 + 0 漂浮点 + 深暗廊道/谷底明亮通透”，严禁在训练期压缩 `PPISP` 斜率（必生遮光漂浮帘），应保持训练期物理守恒，仅在**导出 PLY / 查看器阶段**叠加可控暗部提亮曲线或基于邻域相机 `PPISP EV` 的 3D 空间局部影调烘焙（几何与不透明度已冻结，零漂浮风险）。
  - 另记：`日本` Partition (8GB)、`厦门室内` 下游实训及全量 15 场景回归待按需安排；`GeosunPre` 既有无关单测 `Batch4_P2EdgeCasesAndRegressions`（`DynamicLasFilter::FilterChunk` 高负载并发偶发竞态）待单独排查。
