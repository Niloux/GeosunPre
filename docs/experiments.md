# 实验记录

统一记录 GeosunPre 关键算法、配置和产物规格改动后的实测对照数据与取舍结论，便于跨对话延续上下文；只写已实际观测到的数据。

## 2026-11-22：小场景异步双鱼眼卷帘物理校验、等时长先验与走廊 Rig 约束修复

- 背景与诊断：在 `work/1122/小场景`（296 幅 `ShareUAV CM2000-2.55D` 3600×3600 异步双鱼眼，L/R 约 56 ms 交替触发）及下游 3DGS（30k + `--eval-all`）中，地砖等近景表面出现双边/模糊（如 `00071-L`）且走廊窗户及地面局部大幅错位（如 `00072-L`）。定位为两项叠加因素：
  1. 原 `ReadoutConsistency` 用同镜头约 1.6 s 相邻曝光视觉姿态差分近似瞬时角速度，在手持步行中将高频手腕抖动平均掉（`L` 解释率仅 `0.024 < 0.10`），误拒了实际有效（留出重投影中位数 `1.161 -> 0.933 px`）的卷帘模型，导致交付 `shutter.used=false`（下游 3DGS `0 / 296` 相机启用卷帘渲染）。
  2. 启用 IMU 物理校验后，BA 中 `L`/`R` 读出时间存在约 `-13 ms` 共模漂移（`readout_s = [-0.0468, +0.0223]`），导致 `polish` 时 `L` 触及 `-0.05 s` 边界失败回退；同时弱纹理走廊段 `72..78L` 在 `aligned.bin` 已有沿行进方向 `-6.3 cm` 的姿态漂移，而原有异步 `RigLink`（`σ=3 mm` + `HuberLoss(2)`）在 `6 mm` 以上即线性截断，未能将其拉回 rig 基线。
- 代码改动：
  - `src/sfm/shutter.cpp`：`ReadoutConsistency` 在 `imu_attitude.verified` 时优先使用曝光时刻 200 Hz IMU 角速度（无 IMU 时回退相邻曝光差分）并记录 `rate_source`；提取共享检查函数 `StructuralChecks`，新增在双轴卷帘均未通过时触发的全局快门 rig 回退 `GlobalRigFallback`（`ReanchorRigOutliers` + 全量轨迹/LAS 平面/二次 `RigLink` 全局快门 BA + 稳定性与平面门限）。
  - `src/sfm/optimization.h` / `src/sfm/optimization.cpp`：对同像素尺寸双镜头施加等时长读出先验 `EqualReadoutDuration`（`EqualReadoutSigma = 0.0002 s` 约束 `|τ_L| - |τ_R|`）；将异步 `RigLink` 位置先验 `AsyncRigPositionSigma` 从 `0.003 m` 收紧至 `0.001 m` 并统一取消 `RigLink` Huber 截断（采用二次残差）。
  - `src/sfm/shutter.h` / `src/app/pipeline.cpp`：补充 `ShutterCorrection::rig_refined`，使全局快门 rig 回退通过后输出修正模型至 `shutter.bin` 并保持 `shutter.used=false`（不附带 `rolling_shutter.json`）。

| 验证组 (`小场景` 30k `--eval-all`) | `shutter.used` | `readout_s` (s) | `polish` | Rig 残差 med/p90/max (cm) | 72L Rig 残差 (cm) | 3DGS PSNR / SSIM / LPIPS | 深度中位误差 (mm) | 法线误差 (°) | `00071-L` / `00072-L` PSNR | 分块行梯度 med (L / R eval px) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 基线复现 (`小场景-rs-base`) | false | — | — | — | — | 23.5275 / 0.8046 / 0.2534 | 8.2895 | 10.7159 | 23.10 / 17.52 | 2.034 / 1.263 |
| 仅 IMU 物理校验 (`小场景-rs-imu`) | true (296/296) | [-0.0468, +0.0223] | false | 0.51 / 3.07 / 6.28 | 6.28 | 24.2738 / 0.8269 / 0.2444 | 7.8899 | 10.6630 | 23.39 / 18.02 | 1.036 / 0.633 |
| 完整修复从零重建 (`小场景-fixed`) | true (296/296) | [-0.04232, +0.03851] | true | 0.33 / 0.60 / 0.85 | 0.31 | 24.3954 / 0.8314 / 0.2407 | 6.2423 | 10.6135 | 25.06 / 24.02 | 0.942 / 0.486 |

- `小场景-fixed` 附加指标：`validation_px` `1.1560 -> 0.9412`，`explained_rotation` `[0.434, 0.647]`，LAS 平面距离中位 `8.16 -> 3.86 mm` / P90 `29.31 -> 14.66 mm`，COLMAP 重投影中位 `0.7279 px` / P90 `1.7694 px`，`geosunpre check` 通过（`296 / 296` 注册）；3DGS 相对基线 239/296 视角提升，均值 `+0.868 dB`（`00072-L` `+6.50 dB`、`00073-L` `+6.23 dB`，`L71` 行梯度由 `2.08` 降至 `0.37 eval px`、`L72` 全局偏移由 `2.61` 降至 `0.07 eval px`）。
- 同步场景回归（`展厅-verify`，`--no-las-supervision` + `check`）：`588 / 588` 注册通过，COLMAP 重投影中位 `0.8890 px` / P90 `2.0693 px`（基线 `0.8898 / 2.0707 px`），`shutter.used=true`、`readout_s = [+0.02453, +0.02369]`（两镜头读出差从 `1.41 ms` 缩至 `0.84 ms`）、`polish.used=true`、`validation = 1.4325 -> 1.1537 px`，无退化。
- 边界与结论：采用。`GlobalRigFallback` 的真实生效仅发生在双轴卷帘均被拒绝且非强卷帘失真的场景（在 `小场景` 临时关闭卷帘验收测试回退路径时，因真实图像含强卷帘畸变导致全局快门 BA 违反 `per_image_stability` 而被门限安全拒绝），待后续真实全局快门或低动态场景覆盖实际命中场景。

## 2026-11-22：200 Hz IMU 相对旋转先验前移进 SfM（手眼自标定 + 已知旋转验证/PnP + BA 先验）

- **核心改动**：借鉴 Spirula `PriorSource` / `KnownRotation` 思路，在保持全局快门 SfM 不绑 L/R 刚性 rig 的前提下，将 `ReadExposureKinematics` 提供的 200 Hz POS 姿态前移进 SfM 全链路：
  1. [optimization.h](../src/sfm/optimization.h) / [optimization.cpp](../src/sfm/optimization.cpp)：新增 `RelativeRotationCost` 与 `Optimize(..., relative_rotations)`，在非卷帘 BA 中对同镜头连续曝光（`Δt <= 5 s`）施加相对旋转先验（`ImuRelativeRotationSigma = 0.5°`，`2σ Huber`）。
  2. [reconstruction.cpp](../src/sfm/reconstruction.cpp)：新增 `ImuPriorContext`（Pass 1 五点初验后各镜头独立跑 3 轮 `A X = X B` IRLS 手眼自标定；转入导航坐标系后再用注册姿态稳健四元数均值刷新视轴外参）、`VerifyPairs` Pass 2 已知旋转 2 点 RANSAC + 5-DOF 近旋转 LM 精调（救回漏配对并改判/剔除偏离先验的错配）、`Register` 已知旋转 2 点 PnP 回退与离群复核（`SolvePnPKnownRotation`），并将统计记录写入 `cache/sfm.json` 的 `imu_prior`。

### 实景对比：`小场景`（296 幅异步）与 `展厅`（588 幅同步）

两套实景全流程输出至独立目录（`work/小场景-imu-sfm-out` 与 `work/展厅-imu-sfm-out`）并保留在本地，均通过 `run.ps1 check` 校验（`passed: true`）。`小场景` 基线取同代码世代（含 `bdda234` 卷帘修复）的 `work\1122\小场景-fixed`；`展厅` 基线取 `work\1122\展厅`。

| 指标 | `小场景` 基线 (`1122/小场景-fixed`) | `小场景` IMU-SfM (`小场景-imu-sfm-out`) | `展厅` 基线 (`1122/展厅`) | `展厅` IMU-SfM (`展厅-imu-sfm-out`) |
| --- | :---: | :---: | :---: | :---: |
| 注册情况（最终交付） | `296 / 296` | `296 / 296`（`pnp_rescued=2`） | `588 / 588`（`rig_rescue=3`） | `588 / 588`（`rig_rescue=3`） |
| 手眼 / 终态视轴中位残差 (L / R) | — | `0.394° / 0.188°` → `0.580° / 0.188°` | — | `0.607° / 0.647°` → `0.607° / 0.421°` |
| Pass 2 核验（check/rescue/overrule/reject） | — | `782 / 8 / 199 / 151` | — | `2066 / 24 / 566 / 99` |
| 验证配对数 / 几何耗时 | `3,258` / `3.64 s` | `3,115` / `4.03 s` | `7,958` / `6.42 s` | `7,883` / `7.52 s` |
| `sfm` 总耗时 | `67.17 s` | **`58.84 s`**（`-12.4%`） | `127.60 s` | `141.61 s`（`+11.0%`） |
| 卷帘前点数 / 观测数 (`source_quality`) | `161,364` / `534,420` | **`166,230` / `548,115`**（`+3.0% / +2.6%`） | `206,648` / `958,662` | **`208,565` / `972,749`**（`+0.93% / +1.47%`） |
| 交付点数 / 观测数 (`quality`) | `118,837` / `404,029` | **`122,614` / `413,944`**（`+3.2% / +2.5%`） | `152,915` / `738,818` | **`154,227` / `748,355`**（`+0.86% / +1.29%`） |
| 交付长轨迹 (`tracks >= 3 / >= 8`) | `56,061` / `6,527` | **`57,300` / `6,675`** | `71,183` / `17,364` | **`71,891` / `17,630`** |
| 交付重投影 `median / p90` | `0.7279 / 1.7694 px` | **`0.7247 / 1.7625 px`** | `0.8898 / 2.0707 px` | `0.8940 / 2.0763 px` |
| 导航位置残差 `median / p90` | `0.0432 / 0.0521 m` | **`0.0421 / 0.0508 m`** | `0.0213 / 0.0367 m` | **`0.0211 / 0.0357 m`** |
| LAS 点到面 `median / p90` | `0.00747 / 0.02828 m` | **`0.00717 / 0.02703 m`** | `0.00563 / 0.01644 m` | `0.00583 / 0.01655 m` |
| 卷帘 `used` / `readout_s` | `true` / `[-0.04232, +0.03851]` | `true` / `[-0.04192, +0.03862]` | `true` / `[+0.02439, +0.02298]` | `true` / `[+0.02449, +0.02359]` |
| 卷帘留出 `before -> after` 中位 | `1.1560 -> 0.9412 px` | `1.1650 -> 0.9534 px` | `1.4319 -> 1.1525 px` | **`1.4277 -> 1.1506 px`** |

- **结论**：双场景手眼自标定稳定收敛（`0.19°–0.65°`），已知旋转二次核验精准清理了误匹配并救回 `8` / `24` 对弱纹理配对，增量注册在 `小场景` 直接救回 `2` 帧 AP3P 失败帧，双场景长轨迹与总有效观测数均稳定提升（`+1.5%–2.6%`），导航位置与重投影一致性保持或微幅改善，且完全不干扰后续 `shutter` 卷帘读出时间求解（`shutter.used=true` 稳定保留）。`展厅` 的 `00214–00216-R` 白墙帧因匹配候选中不足 24 条共视观测仍由 `shutter.rig_rescue` 完整补回。确立保留为主线默认，无需新增 CLI 开关。

## 2026-11-23：预处理导出阶段自适应生成 `trainer.json`（LFS 零改动）

- **问题与设计**：此前下游固定共用同一份 [configs/trainer.json](../configs/trainer.json)（`iterations = 30000`、`max_cap = 3000000`），未随图像规模（数百至数千张）、ROI 几何体素复杂度及训练机显存自适应调整。在**完全不修改 `LichtFeld-Studio`** 的前提下，在 `GeosunPre` 侧完成全链路自适应配置生成：
  1. [CMakeLists.txt](../CMakeLists.txt) 将 `configs/trainer.json` 内嵌编译为 `DefaultTrainerConfig`；新增 [trainer_config.h](../src/io/trainer_config.h) / [trainer_config.cpp](../src/io/trainer_config.cpp)，由 `ExportBundle` 在导出期自动生成 `<output>/trainer.json`（同步写入 `manifest.json` 的 `trainer_config` 摘要并在 `check` 中校验；存量交付包可用 `geosunpre trainer-config --output DIR [--vram-gb GB] [--trainer-config JSON]` 补生成）。
  2. **迭代步数与调度同步缩放**：按 `N_train`（已注册图像数扣除 `test_every` 留出比例）以 `550` 张为锚点幂律推导 `iterations = round_1000(clamp(base_iters * (N_train / 550)^0.6, 20000, 120000))`，并按同一比例缩放 `start_refine`、`stop_refine`、`reset_every`、`refine_every`、`morton_reorder_interval`、`sh_degree_interval`、`grow_until_iter`、`color_variance_warmup_iters`、`eval_steps` 与 `save_steps`，保持 `steps_scaler = 1.0` 避免重复缩放。
  3. **高斯上限与初始化点云协同**：取几何需求 `cap_geom = 3.0 * geom_points`（优先取 `voxel_points_before_cap`，早期记作 `roi_voxel_points_before_cap`）与视角支撑 `cap_views = 8000 * N_train` 较小值，受显存硬上限 `cap_vram = round_100k(clamp((vram_gb - 2.5) * 1800000, 4000000, 24000000))`（`8 GB -> 9.9M`、`24 GB -> 24M`）钳位并下限保护 `1.5M`，写出 `max_cap`（LFS 自动按 `grow_fraction = -1` / `shs_lr = -1` 联动）；`ExportLasPly`（[las.cpp](../src/io/las.cpp)）同步记录点数并将 PLY 封顶联动为 `min(2500000, max(100000, round(0.75 * max_cap)))`。
  4. [bundle/main.cpp](../bundle/main.cpp) 调整为训练优先加载 `<delivery>/trainer.json`，不存在时回退包内默认模板；[output.md](output.md) 已同步更新契约。

### 三场景实景验证（`RTX 4090`，`23.99 GiB` 显存，`--eval-all`，历史对照基线）

| 场景 / 方案 | `N_reg` / `N_train` | `geom_points` (`roi_voxel`) | `iterations` / `max_cap` / `ply_cap` | 训练耗时 | 裁切后 `#GS` | 采样显存 (`nvidia-smi`) | `Mask PSNR / SSIM / LPIPS` | `Aligned PSNR` | 法线角 (°) ↓ | 深度 med / p90 (mm) ↓ |
| --- | :---: | ---: | :---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `小场景` 固定上限对照 | `296` / `296` | `~845k` | `30,000 / 3,000,000 / 2,500,000` | `877.3 s` | `2,994,590` | — | `24.4838 / 0.8286 / 0.2452` | `25.8417` | `7.6668°` | `6.17 / 33.12` |
| `小场景` 自适应 | `296` / `259` | `845,322` | `20,000 / 2,100,000 / 1,575,000` | **`492.8 s`**（`-43.8%`） | `2,096,943` | `6,068 MiB`（`11,400` 步采样） | `23.8773 / 0.8122 / 0.2734` | `24.9136` | `7.9020°` | `5.9110 / 30.0103` |
| `展厅` 固定上限对照 | `588` / `588` | `~882k` | `30,000 / 3,000,000 / 2,500,000` | `899.1 s` | `2,988,447` | — | `26.1516 / 0.8486 / 0.2717` | `26.8578` | `7.6643°` | `8.1261 / 73.0369` |
| `展厅` 自适应 | `588` / `514` | `881,016` | `29,000 / 2,600,000 / 1,950,000` | **`863.9 s`**（`-3.9%`） | `2,585,606` | `9,084 MiB`（`17,300` 步采样） | `26.1391 / 0.8474 / 0.2763` | `26.8017` | `7.6382°` | `8.3586 / 64.7211` |
| `篮球场` 自适应 | `536` / `469` | `5,143,902` | `27,000 / 3,800,000 / 2,500,000` | `835.0 s` | `3,758,049` | `8,666 MiB`（`17,600` 步采样） | `19.1562 / 0.5861 / 0.3393` | `19.3709` | `13.5641°` | `9.6396 / 113.1315` |

注：未在真实 `8 GB` 物理显卡或数千张图数据集上做端到端训练压测。

## 2026-11-23：借鉴 Spirula 第一顺位轻量优化（`WriterPool` / 特征压缩 / 中间 BA 早停 / LAS 表面命中率保护）

- **核心改动**：
  1. **`masks` 固定写盘线程池与全图合成异步化**（[frontend.h](../src/frontend/frontend.h)、[frontend.cpp](../src/frontend/frontend.cpp)、[pipeline.cpp](../src/app/pipeline.cpp)）：以有界多线程池 `WriterPool`（1–8 线程，`workers` 控制）替换原 `AsyncWriter`，将全分辨率 `cv::resize` 上采样、镜头有效域合成与 PNG 写盘从主推理循环下沉至后台与 TensorRT 推理完全重叠。
  2. **SfM 建图前特征压缩**（[reconstruction.cpp](../src/sfm/reconstruction.cpp)）：在 `VerifyPairs` 之后、`Tracks` 构建之前新增 `FeatureCompaction`，剔除未出现在任何已验证匹配（及断点已绑点）中的冗余特征并重映射索引（统计写入 `cache/sfm.json` 的 `compact_features`），写盘 `incremental.bin` 断点与终局 `visual.bin` 前自动还原完整原始索引。
  3. **增量期中间 BA 松容差早停**（[optimization.h](../src/sfm/optimization.h)、[optimization.cpp](../src/sfm/optimization.cpp)、[reconstruction.cpp](../src/sfm/reconstruction.cpp)）：为 `Optimize` 增加可选 `function_tolerance`；仅在增量增长期临时 BA（每 8 帧局部 `1e-3`、导航转换/32 帧首次标定/周期及停滞全局 `5e-4`）放宽早停阈值，seed 与终局严格 BA（`1e-5` / `1e-6`）及 `shutter` 保持不变。
  4. **`align` LAS 表面命中率失位图硬保护**（[alignment.cpp](../src/alignment/alignment.cpp)）：借鉴 Spirula `5% + 20 cm` 规则新增 `CheckLasSurfaceHitRate`，在抽样未命中 `< 50%` 时自动对未命中点执行一次流式全量 LAS 复核防误删，统计记入 `cache/alignment.json` 的 `las_surface_check`。
- **已观测验证**（`.\tools\windows\build.ps1` Ninja Release `/W4` 0 错误 0 新增警告；`小场景` 296 图全流程输出至 `work/小场景-spirula-p1-out`，总耗时 `324.02 s`，`run.ps1 check` `passed: true`）：

| 指标 (`小场景` 296 图) | 基线 (`小场景-imu-sfm-out`) | 本次 (`小场景-spirula-p1-out`) |
| --- | :---: | :---: |
| `masks` 总耗时 / 主线程后处理 / 后台写盘 | — | `74.85 s` / `0.09 s` / `31.65 s`（全重叠） |
| `sfm` 特征压缩 `before -> after` | — | `909,312 -> 712,472`（`78.35%` 保留） |
| `sfm` 总耗时（中间 BA / 终局 BA） | `58.84 s` | `59.38 s`（44 次中间 `12.23 s` / 5 次终局 `30.49 s`） |
| 终局 `principal` BA 线性求解 | — | `33` 轮 `22.51 s`（线性 `13.92 s` / `8045` CG 迭代） |
| `align` `las_surface_check` | — | `296/296` 通过，`min_hit_rate = 91.25%`，`dropped = 0` |
| 最终注册 / `check` | `296 / 296` | `296 / 296`（`passed: true`） |
| 交付点数 / 观测数 | `122,614 / 413,944` | `121,670 / 419,989`（观测 `+1.46%`） |
| 交付长轨迹 (`tracks >= 3 / >= 8`) | `57,300 / 6,675` | **`57,954 / 6,903`**（`+1.1% / +3.4%`） |
| 交付重投影 `median / p90` | `0.7247 / 1.7625 px` | `0.7349 / 1.7777 px` |
| 导航位置残差 `median / p90` | `0.0421 / 0.0508 m` | `0.0436 / 0.0513 m` |
| `align` LAS 点到面 `median / p90` | `7.17 / 27.03 mm` | **`6.57 / 22.64 mm`** |
| 卷帘 `used` / `readout_s` | `true` / `[-0.04192, +0.03862]` | `true` / `[-0.04202, +0.03824]` |
| 卷帘留出 `before -> after` 中位 | `1.1650 -> 0.9534 px` | `1.1683 -> 0.9575 px` |
| `polish` 重关联 LAS 平面 `med / p90` | — | `4.04 / 13.84 mm` |

- **结论与未验证项**：采用为主线。`masks` 写盘与上采样已 100% 与 TRT 推理重叠，SfM 有效轨迹与长轨迹稳步增加、`align` 平面精度略优且卷帘/验收稳定通过；实测同时显示 `小场景` `sfm` 终局严格 BA 的线性求解（`13.92 s` / `8045` CG 迭代）为下一步 CUDA GPU BA 的主要提速空间。尚未在更大图量场景（如 `展厅` 588 图）实测增长期 BA 早停/特征压缩的耗时差异，亦未构造故意失位相机用例单独触发 `las_surface_check` 全量复核与剔除分支。

## 2026-11-24：修复参考图像离群阻断 SfM 进入导航坐标系及卷帘重锚负深度崩解（`南非展会`）

- **故障现象**：`work/南非展会.work`（1,073 幅异步双鱼眼，`L/R` 交替约 `65 ms`）在 `shutter` 阶段崩溃：`ScreenAlongAxis` 初始代价 `5.72e8`，双轴预筛与完整卷帘 BA（初始代价 `6.14e16`）均未通过，随后 `GlobalRigFallback` 抛出 `BA requires initial depth > 1e-6 (point 7, image 1039)`。
- **根因链路定位**：
  1. **主因（[reconstruction.cpp](../src/sfm/reconstruction.cpp) `to_navigation`）**：SfM 种子（`gauge_image = 73` `00078-L`、`scale_image = 77` `00080-L`）位于狭窄走廊起点（`L` 42–92 帧沿直线行进，导航横轴方差 `0.0629 < 0.09`），在进入主展厅时跨重复展位产生约 `3.55 m` 平移错位；主展厅注册图像超过九成后 `RobustSimilarity` 已识别出这 72 帧 `L` 错位簇与 `frame 197 R`（偏离 `14.39 m`），但 `to_navigation()` 因 `gauge_image`/`scale_image` 在离群集合中而永久拒绝转换，导致 `navigation_frame.used = false`，`1,073` 幅图像均未受 `NavigationGate` 与 `Position` 先验约束。`align` 中错位帧占 `6.8%` 未触发 `p90` 与 `las_surface_check`（`min_hit_rate = 0.7296`）拦截。
  2. **次因（[shutter.cpp](../src/sfm/shutter.cpp)）**：`ScreenAlongAxis` 未先运行 `ReanchorRigOutliers` 即施加无 Huber 二次 `RigLink`；`ReanchorRigOutliers` 将 79 个 rig 离群姿态拉回后产生 3,990 个负深度点，且直接对 `p.xyz` 调用无位移/正深度保护的 `RefinePoint`，将仅在错位簇内观测的点（如点 7）解算至极大距离导致 `PlaneCost` 代价爆炸（`6.14e16`）；`GlobalRigFallback` 也未筛选 `HasPositiveReferenceDepth` 即调用 `Optimize`。
- **改动**：
  - [reconstruction.cpp](../src/sfm/reconstruction.cpp)：`unregister` 同步清理 `recent`；`to_navigation` 在 `!outliers.empty()` 时校验剩余内点簇的最小数量（`>= 8`）、展开度与共享三维点支撑（`>= 24`），允许撤销含 `gauge_image`/`scale_image` 在内的离群图像并从内点中重选基线最宽的参考图像对及更新 `gauge_baseline`；外层补充停滞/全注册兜底（`allow_majority` 严格多数内点转换并重注册离群簇）。
  - [shutter.cpp](../src/sfm/shutter.cpp)：`ReanchorRigOutliers` 在临时向量上执行 `RefinePoint` 并校验有限性、位移上界（`max(5 m, 4 * max_shift)`）及全观测正深度（`z > 1e-3`）；`ScreenAlongAxis` 前置 `ReanchorRigOutliers` 并过滤 `HasPositiveShutterDepth`；`GlobalRigFallback` 仅向 `Optimize` 传入 `HasPositiveReferenceDepth` 轨迹并在优化后清理残余负深度轨迹。
- **实景验证**（`.\tools\windows\build.ps1` Ninja Release `/W4` 0 错误 0 新增警告；复用前端缓存于 `work/南非展会-navfix.work` 从 `sfm` 从头跑至 `export` 并保留于 `work/南非展会-navfix`）：

| 指标 (`南非展会` 1,073 图) | 修复前 (`work/南非展会.work`) | 修复后 (`work/南非展会-navfix.work` / `南非展会-navfix`) |
| --- | :---: | :---: |
| `sfm.navigation_frame.used` / 触发点 | `false` | `true`（`700` 图处撤销 `70` 离群，重选参考 `[445, 6]`） |
| 最终注册 / `check` | `1073/1073`（含 `73` 帧 `> 0.25 m` 错位）→ `shutter` 崩溃 | **`1073/1073`**，`geosunpre check` **`passed: true`** |
| `aligned.bin` `\|center - body_pos\|` (med / p90 / max) | max `14.3859 m`（`73` 帧 `> 0.25 m`） | `0.0745 / 0.1005 / 0.1197 m`（**`0` 帧 `> 0.25 m`**） |
| `align` `las_surface_check` 最低命中 / `joint.used` | `0.7296` / `true` | `0.8787` / `true`（位移 `31.9 / 64.8 mm`） |
| `shutter.used` / `readout_axis` / `readout_s` | 失败退出（`6.14e16` → depth 异常） | **`true`** / `rows` / `[-0.03888, +0.03822] s` |
| 卷帘留出重投影 `before -> after` (med / p90) | — | `1.2842 -> 1.0683 px` / `3.1794 -> 2.8027 px` |
| 卷帘 `explained_rotation` (L / R) / `polish` | — | `0.8481 / 0.9096`（`imu`）/ `true`（`6.69 / 18.04 mm`） |
| 交付点数 / 观测 / 重投影 `med / p90` | — | `321,218` / `1,698,452` / `0.8960 / 1.9976 px` |

- **结论**：修复确立为主线；未在 `GlobalRigFallback` 真实命中场景复测该分支。

## 2026-11-25：Ceres CUDA BA、TensorRT 动态批推理、精确 `SO(3)` 卷帘与 IMU 时差自标定、导航引导种子选对

- **改动概要**：
  1. **Ceres CUDA 混合精度 `DENSE_SCHUR` BA**（[dependencies.cmake](../dependencies/dependencies.cmake)、[optimization.cpp](../src/sfm/optimization.cpp)、[build.ps1](../tools/windows/build.ps1)）：开启 Ceres 2.2.0 `USE_CUDA=ON`（链接 `cudart`、`cublas`、`cusolver`、`cusparse` 并随 `build.ps1` 复制 6 个运行时 CUDA DLL）；对 `>= 64` 图且含可变三维点的全局 BA，在 Schur 补列数 `<= 12000` 且空闲显存满足 `>= 2 * (12 * schur_cols^2) + 512 MiB` 时启用 `DENSE_SCHUR + CUDA + use_mixed_precision_solves=true`（FP32 Cholesky + FP64 迭代精化），否则回退 `ITERATIVE_SCHUR + SCHUR_JACOBI`。
  2. **TensorRT 动态批推理**（[networks.py](../tools/models/networks.py)、[prepare.py](../tools/models/prepare.py)、[inference.cpp](../src/frontend/inference.cpp)、[frontend.cpp](../src/frontend/frontend.cpp)、[monocular.cpp](../src/geometry/monocular.cpp)、[supervision_kernels.cu](../src/geometry/supervision_kernels.cu)）：为 LoMa `matcher`（`B=1..8`, `opt=8`）与 MoGe-2 `geometry`（`B=1..8`, `opt=7`）开启动态批维度，构建独立模型包 `models-batched`（保留只读 `models/` 不变）；运行时按引擎 `MaxBatch` 与可用显存（`< 5 GiB` 收敛至 `<= 4`）自动分批。
  3. **精确 `SO(3)` 卷帘模型与曝光–IMU 时钟偏置自标定**（[model.h](../src/geometry/model.h)、[optimization.cpp](../src/sfm/optimization.cpp)、[shutter.cpp](../src/sfm/shutter.cpp)、[scene.cpp](../src/io/scene.cpp)、[monocular.cpp](../src/geometry/monocular.cpp)、[supervision_kernels.cu](../src/geometry/supervision_kernels.cu) 及下游 `LichtFeld-Studio` [rolling_shutter.cpp](../../LichtFeld-Studio/src/training/components/rolling_shutter.cpp)）：将线性一阶卷帘统一升级为精确 `SO(3)` `Exp(s[ω]×)(v - s·τ·u)` 与精确左雅可比 `-s·J·[v]×·J_l(sω)`（经中心有限差分校验 `MAX_ABS_ERR = 1.84e-7`，`MAX_REL_ERR = 1.11e-7 < 1e-6`），单轴旋转边界由 `0.05` 放宽至 `0.10` rad；并在 `shutter` 前对 `[-80, +80] ms` 自标定共享时钟偏置 `time_offset_s`。
  4. **导航展开度与 IMU 旋转感知的三级种子选对**（[reconstruction.cpp](../src/sfm/reconstruction.cpp)）：按 IMU 旋转一致性（`<= 3.0°`）、强邻域（`inliers >= 48`）数量及位置协方差横向展开度 `transverse_m` 分 Tier 2 / 1 / 0 择优。

### Ceres BA 线性求解器对比（同题复现，`ba_workers = 8`）

Ceres 2.2.0 在 `LAPACK=OFF`、`SUITESPARSE=OFF` 下，所有纯 CPU 替代求解器（`SPARSE_SCHUR`、`DENSE_SCHUR`、`CLUSTER_TRIDIAGONAL`、`CLUSTER_JACOBI`）均慢于 `ITERATIVE_SCHUR + SCHUR_JACOBI`（无 LAPACK 时 Eigen 稠密求解与无 AMD/METIS 重排的 `EIGEN_SPARSE` 在全局内参耦合块上出现严重填充/慢分解）；开启 `USE_CUDA=ON` 后 `DENSE_SCHUR (CUDA Mixed)` 在大规模场景获得显著线性求解加速且终态代价与重投影误差完全一致：

| 求解器配置 | `小场景` A (`principal`, 296 图) 总耗时 / 线性 | `小场景` B (`align`) 线性 | `小场景` C (`shutter+polish`) 线性 | `南非展会` A (`principal`, 1,073 图) 总耗时 / 线性 | `南非展会` C (`shutter+polish`) 总耗时 / 线性 |
| --- | :---: | :---: | :---: | :---: | :---: |
| `ITERATIVE_SCHUR + SCHUR_JACOBI`（基线） | `8.87 s` / `4.61 s` | `3.27 s` | `5.97 + 5.49 = 11.46 s` | `39.23 s` / `24.73 s` | `55.07+62.53=117.60 s` / `35.73+40.96=76.69 s` |
| `DENSE_SCHUR`（CPU Eigen） | `10.42 s` / `5.80 s` | `4.18 s` | `11.71 + 8.66 = 20.37 s` | — | — |
| `SPARSE_SCHUR`（CPU `EIGEN_SPARSE`） | `11.55 s` / `6.76 s` | `5.78 s` | `17.89 + 12.91 = 30.80 s` | `> 220 s`（第 9 轮中止） | — |
| `ITERATIVE_SCHUR + CLUSTER_TRIDIAGONAL` | `20.21 s` / `15.68 s` | `9.32 s` | `50.67 s`（仅 `shutter`，后中止） | — | — |
| `ITERATIVE_SCHUR + CLUSTER_JACOBI` | `29.12 s` / `24.50 s` | — | — | — | — |
| `DENSE_SCHUR`（CUDA FP64） | **`8.04 s` / `3.72 s`** | `3.51 s` | `6.28 + 4.79 = 11.07 s` | `32.64 s` / `18.33 s` | `48.42+50.27=98.69 s` / `28.19+29.66=57.85 s` |
| **`DENSE_SCHUR`（CUDA Mixed，采用）** | `9.02 s` / `4.31 s` | **`2.43 s`** | **`5.83 + 4.60 = 10.43 s`** | **`31.60 s` / `16.87 s`**（`-31.8%`） | **`44.41+45.35=89.76 s` / `23.39+23.77=47.16 s`**（`-38.5%`） |

### 三场景全流程实景对比（`models-batched`，交付保留于 `work/*-opt24`）

三套实景均通过 `geosunpre check`（`passed: true`，注册率 100%）：

| 指标 | `小场景` 基线 | `小场景-opt24` | `展厅` 基线 | `展厅-opt24` | `南非展会` 基线 | `南非展会-opt24` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `matches` 耗时 (`B=1..8`) | `25.98 s` | **`20.41 s`**（`-21.4%`） | `73.60 s` | **`51.01 s`**（`-30.7%`） | `99.78 s` | **`78.38 s`**（`-21.4%`） |
| 种子选对 / 导航入系点数 | — / `11`（`0` 撤销） | Tier 2 `spread=0.94 m` / `11`（`0` 撤销） | — / `9`（`0` 撤销） | Tier 2 `spread=1.00 m` / `10`（`0` 撤销） | — / `700`（`70` 走廊离群） | **Tier 2 `spread=2.04 m` / `133`（`0` 离群）** |
| `sfm` 终局 BA 总耗时 / 线性 | `29.08 s` / `13.43 s` | `33.09 s` / `13.90 s` | `86.71 s` / `50.02 s` | **`76.92 s` / `40.27 s`** | `156.43 s` / `86.21 s` | **`140.39 s` / `63.35 s`**（`-26.5%`） |
| `align joint` BA / 线性 | `12.53 s` / `8.10 s` | **`5.92 s` / `2.45 s`**（`-69.8%`） | `19.68 s` / `14.76 s` | **`17.87 s` / `12.30 s`** | `117.12 s` / `90.05 s` | **`29.28 s` / `14.95 s`**（**`6.0×`**） |
| IMU 时差 `time_offset_s`（视轴中位） | — | `0.0 ms`（`used=false`，`0.160°`） | — | **`-13.0 ms`**（`0.371° → 0.268°`） | — | **`-5.5 ms`**（`0.232° → 0.209°`） |
| `shutter` + `polish` BA 线性 | `6.57 + 7.64 = 14.21 s` | **`5.40 + 4.98 = 10.38 s`** | `27.61 + 41.32 = 68.93 s` | **`22.85 + 21.68 = 44.53 s`**（`-35.4%`） | `46.64 + 47.91 = 94.55 s` | **`24.50 + 24.66 = 49.16 s`**（`-48.0%`） |
| 留出重投影中位 (`before → after px`) | `1.1516 → 0.9376` | `1.1660 → 0.9421` | `1.4188 → 1.1337` | `1.4340 → 1.1528` | `1.2842 → 1.0683` | **`1.2523 → 1.0547`** |
| LAS 平面误差 `plane_after` / 重关联 (mm) | `4.25/15.38` / `4.18/14.75` | **`3.97/14.79` / `3.92/14.34`** | `5.94/17.49` / `5.90/16.81` | **`5.58/16.98` / `5.53/16.38`** | `6.83/18.41` / `6.69/18.04` | **`6.32/18.51` / `6.18/17.91`** |
| MoGe-2 `moge_estimate`（`host_s`） | `47.35 s` (`33.29 s`) | `46.68 s` (**`2.34 s`**) | `96.97 s` (`64.51 s`) | `92.41 s` (**`3.35 s`**) | `174.86 s` (`120.09 s`) | `169.17 s` (**`5.16 s`**) |
| 交付点数 / 重投影 (`med / p90 px`) | `123,021` / `0.7226 / 1.7592` | `122,597` / `0.7327 / 1.7703` | `154,185` / `0.8908 / 2.0720` | `154,243` / `0.8929 / 2.0667` | `321,218` / `0.8960 / 1.9976` | **`334,070` / `0.8741 / 1.9639`** |

- **下游验证**：`LichtFeld-Studio` `RollingShutter*` 单元测试 `8/8` 通过；`LichtFeld-Studio.exe` 加载 `work/展厅-opt24` 运行 5 步无头冒烟训练退出码 `0`（确认 `588` 相机启用行读出卷帘、加载 `588/588` 深度与法向先验及 `roi.json` 52 顶点裁切盒，训练完成）。
- **结论与未验证项**：采用全部优化为主线；注意 MoGe-2 ViT-L 批推理将主机调度等待由 `33–120 s` 压缩至 `2.3–5.2 s`，但因 RTX 4090 上单脸 ViT-L 本身已达算力饱和，端到端 `moge_estimate` 仅微降 `1%–5%`。尚未运行 `opt24` 交付包的完整 20k–41k 步 3DGS 训练对比指标，亦未在 `< 8 GB` 显存卡或超过 `1,330` 幅卷帘图的显存回退分支上实测。

## 2026-11-25：SAM3 主点居中方形 ROI、操作员手持配件桥接、边缘残缺肢体与弱阴影掩码修复

- **问题定位（基于 `展厅-opt24` 及其 `.licht` 工程）**：`展厅-opt24` 地面黑洞点位 `(1.75, 15.85, -1.03)` 上空可见近距相机中存在三类 SAM3 原始漏检（`cache/masks` 与 `cache/static_masks` 完全一致）：
  1. `00235-L`、`00236-L`、`00294-L` 中操作员手臂上的黑色腕戴手机/手表未被 `"person"` 掩膜覆盖，形成贯穿手臂的黑色未掩膜缺口（`min_lum = 0.04–0.09`），近景视角直接将黑色像素投影至展厅地面；
  2. `4000×3000` 图像含左右黑边直接压成 `1008×1008` 浪费分辨率并导致鱼眼边缘残缺裤腿/鞋（如 `00036-L`）漏检；
  3. 室内地面弱阴影（如 `00313-L` 分数 `0.34`）被 `kGroundingScore = 0.5` 拦截，且粗网格外扩仅 `3×3`（1 格）。
- **改动**：
  - [frontend.cpp](../src/frontend/frontend.cpp)：新增 `GroundingRoi` 按主点居中截取保留完整鱼眼圆上下文的方形 ROI（`4000×3000 -> 3000×3000`，`3600×3600` 保持不变）并更新 `ImageReader`/`ComposeFullMask`；将触及有效域外圈（10 格环带）的 `person` 阈值放宽至 `0.25`、`shadow` 阈值放宽至 `0.25`（保留既有人近邻 `kShadowReach=24` 与超大裁剪规则）；对 `people` 增加半径 `16` 格椭圆闭运算桥接（面积受 `8%` 有效域与 `50%` 人物面积双上限约束并针对桥接区外扩 `5` 格以包住表框）及人围封闭小空隙填充（`<= 3%` 有效域且人物边界占比 `>= 35%`）；终态 `transient` 外扩由 `3×3` 增至半径 `2` 格椭圆（`5×5`）。
  - [reconstruction.md](reconstruction.md)、[models.md](models.md)：同步更新 `masks` 阶段与 `grounding` 输入说明。
- **实景验证**（`.\tools\windows\build.ps1` Ninja Release `/W4` 0 错误 0 新增警告；全流程从零运行至独立目录 `work/展厅-maskfix.work` / `work/展厅-maskfix`，并通过 `geosunpre check`）：

| 指标 (`展厅` 588 图) | 基线 (`展厅-opt24`) | 修复后 (`展厅-maskfix`) |
| --- | :---: | :---: |
| `masks` 总耗时 | `117.41 s` | `119.69 s`（`+1.9%`） |
| `grounding` 人物 / 边缘补回 / 机器人保持 | `646` / — / `104` | **`839`** / `181` / `460` |
| `accessory_bridges` / `filled_pockets` | — | `6,833` / `147` |
| `shadows`（近邻采纳 / 裁剪 / 远距忽略） | `79` / `2` / `68` | **`300`** / `8` / `583` |
| 红框地面近距（`<2.7 m`）极暗未掩膜泄漏 (`vdark<0.22`) | `00235-L`: `7`, `00236-L`: `3` | **`00235-L`: `0`, `00236-L`: `0`** |
| `supervision` `min_distance_m <0.4m / <0.25m` / 中位 | `338 / 226` / `0.3420 m` | **`301 / 191` / `0.3895 m`** |
| 注册 / 交付点数 / 重投影 (`med / p90 px`) | `588/588` / `154,243` / `0.8930 / 2.0670` | `588/588`（`rig_rescue=0`）/ `155,187` / `0.8965 / 2.0744` |
| `align` LAS 点到面 (`med / p90 mm`) | `5.61 / 16.55` | **`5.50 / 16.40`** |
| 卷帘 `used` / 留出中位 (`px`) | `true` / `1.1528` | `true` / `1.1525` |

- **结论与未验证项**：目视抽检 `00235-L`、`00236-L`、`00294-L`、`00313-L`、`00264-L`、`00036-L` 腕表/腿鞋/人影均已完整覆盖，且 `00051-L`/`00081-L` 人形展品及展台保持静态未误杀。尚未用 `work/展厅-maskfix` 跑完下游 3DGS 全程训练以直接对比训练后的红框与路面视觉效果（另：路面大片分层主因为 MoGe-2 SSI 深度先验在展厅地板系统性偏深 `+10~+36 cm`，待下一步单独验证）。

## 2026-11-25：LAS 分面尺度对齐与三维双边网格残差细化消除 MoGe-2 SSI 地面分层

- **根因诊断（基于 `展厅-maskfix`、`points3D.bin` 与下游 `LichtFeld-Studio` `fitDepthAnchors`）**：下游 `fitDepthAnchors` 仅对每帧监督深度做一次全局仿射拟合 `a * d + b`，而 MoGe-2 90° 透视子图仅凭重叠中位比值拼接时存在显著跨面尺度漂移（`face_scales` `p1–p99 = 0.49–1.68`）与近距离地板偏深（例如 `00264-L` 在非地面 SfM 观测拟合下地面有符号中位误差 `+41.0 cm`，`411` 幅含地面视角 `P90` 达 `33.24 cm`、`p10..p90` 跨越 `[-22.34, +22.76] cm`），导致多视角监督把同一块抛光地面在三维空间拉出多层高斯片；此外极少数贴近有效域边缘的极近伪影（`00264-R` `min_d = 0.14 m`）也会压缩 16 位 SSI 动态范围。
- **改动**（保持下游 `moge2_ssi` / `uint16_png_ssi` 契约与 `LichtFeld-Studio` 零改动）：
  - [monocular.h](../src/geometry/monocular.h)、[monocular.cpp](../src/geometry/monocular.cpp)：`EncodeMogeSsiMaps` 新增可选 `las_depth` 输入，先用 5×5 局部最小抑遮挡窗口（`d <= las_min * 1.08 + 0.08`、`[0.20, 60.0] m`）清洗 LAS 投影深度；对每个高权重静态样本不少于 `256` 点的子图先求稳健尺度并在景深跨度充足且严格降差时叠加 8 轮 Cauchy IRLS 仿射对齐，再融合并由重叠中位比值补齐无 LAS 支撑子图；随后在 `[log d, x, y]` 三维双边网格（`sigma_s = max(16, max(w,h)/32)`、`sigma_r = 0.25`、阈值 `0.45` 过滤玻璃穿透）上做 2 遍保边平滑残差校准，最后按 `[0.1%, 99.9%]` 分位（下界 `0.05 m`）编码为 `[1311, 65535]` 16 位 SSI PNG。
  - [supervision.h](../src/geometry/supervision.h)、[supervision.cpp](../src/geometry/supervision.cpp)、[colmap.cpp](../src/io/colmap.cpp)：`ExportSupervision` 在加载 TensorRT 几何引擎前投影最终交付视角的 LAS 深度至 `.las_scratch/las_depths.u16` 后立即释放 LAS GPU 缓存；完整 `run` 下 `BuildStaticMasks` 将新鲜构建的 `LasSurfelCache` 移交给 `ExportSupervision` 复用，仅解析一次 LAS；`SupervisionRequest` 与 `supervision.json` 新增 `depth_alignment = "las_face_bilateral_v1"` 与 `las_file` 请求身份。
  - [supervision.md](supervision.md)、[cache.md](cache.md)、[output.md](output.md)：同步更新监督导出流程与请求字段说明。
- **实景验证**（`.\tools\windows\build.ps1` Ninja Release `/W4` 0 错误 0 新增警告；非破坏性独立 `export` 至保留目录 `work/展厅-depthfix` 与 `work/小场景-depthfix` 并均通过 `geosunpre check`，确认 `.las_scratch` 无残留）：

| 指标 | `展厅-maskfix`（纯 MoGe-2） | `展厅-depthfix`（LAS 对齐） | `小场景-opt24`（纯 MoGe-2） | `小场景-depthfix`（LAS 对齐） |
| --- | :---: | :---: | :---: | :---: |
| `geosunpre check` / 图数 | `passed: true` / `588` | **`passed: true` / `588`** | `passed: true` / `296` | **`passed: true` / `296`** |
| `PLY and supervision`（含 LAS 投影） | — | `126.70 s`（LAS `23.53 s`） | — | `63.35 s`（LAS `9.12 s`） |
| LAS 对齐子图 / 双边细化生效 | `0` / `0` | **`4116/4116`** / **`588/588`** | `0` / `0` | **`2072/2072`** / **`296/296`** |
| 对齐后相对清洁 LAS 逐像素绝对误差 `med / p90` | — | **`1.92 / 3.52 cm`** | — | **`1.28 / 4.75 cm`** |
| 非地面 SfM 仿射拟合后地面误差 `\|signed_med\| p50 / p90`（`411` 图） | `10.78 / 33.24 cm` | **`1.31 / 6.43 cm`** | — | — |
| 全图 SfM 仿射拟合后绝对误差 `p50 / p90` / 纯米制 `p50` | `00264-L` 地面 `+41.0 cm` | 地面纯米制 `-0.2 cm` | `6.20 / 17.28 cm` | **`1.95 / 5.49 cm`**（`1.92 cm`） |
| 局部对数深度梯度相关性 `p5 / p50` | — | `0.9147 / 0.9764` | — | **`0.9750 / 0.9918`** |

- **结论与未验证项**：两个室内及室外混合场景的地面/三维尺度跨视角一致性均大幅改善且完整保持边缘细节，下游 LFS 接口无需任何修改即可直接受益；`00264-L` / `00236-L` / `00292-L` 可视化核验显示地板/墙面分面尺度错位消除且建筑轮廓锐利。**未验证项**：1）尚未以 `work/展厅-depthfix` 在下游 `LichtFeld-Studio` 跑完 29,000 步 3DGS 训练以实测成图地面分层消除情况；2）本次通过独立 `export`（命中已有 `static_masks` 缓存）验证，完整从头 `run` 中由 `BuildStaticMasks` 直接移交复用 `LasSurfelCache` 的路径已通过编译与静态检查，尚未在重跑全流程时实测耗时。

## 2026-11-26：3 通道 Schur-Complement 光度标定、安全匀光匀色与双场景验证（`小场景-photov3` & `展厅-photov3`）

- **对 `2a663df` 基线（`work/1125/小场景`）与初版方案的诊断**：
  1. **旧版匀光标定不足与无审计风险**：`2a663df` 采用纯标量单通道暗角与配对帧比求解，对 `小场景`（296 图、实测全场景曝光跨越 `7.94 EV`）存在明显镜头红色通道边缘额外衰减（边缘线性增益 `L`: `R=0.695` vs `G/B≈0.80`、`R`: `R=0.671` vs `G/B≈0.79`）、走廊/中庭 `~0.55 EV` 白平衡跳变，且 `p50` 有界提亮/压暗上限过宽（`1.20 / 1.40 EV`）缺少高亮余量审计，在逆光/走廊过渡帧造成单图最高 `38.36%`（`00079-L`）新增过曝未遮蔽及 `25.46%`（`00167-L`）压暗已饱和区变灰；
  2. **高光硬截断与双曲调色偏粉**：早期在全饱和白色区域（`255`）叠加了 `R > G/B` 的逆暗角/白平衡增益并做保色调压缩（除以最大通道），使 `00162-R`、`00114-R` 门洞/天窗纯白裁切区被压偏粉；改用 `0.92` 起每通道独立双曲软拐点滚降后恢复纯正中性白；
  3. **单通道 `max(R,G,B)` 触发彩色灯带误杀（由 `展厅` 跨场景回归暴露）**：`展厅` 含高饱和蓝/青色 LED 灯槽与电子展屏（`R≈0.47–0.52, G≈0.73–0.75, B≈0.98`, `lum≈0.72`），使用 `lum || max_ch` 导致 `PhotoClip` 与闭环审计将大片灯槽墙面误判过曝并扩散至 `45%` 熔断上限（`展厅-photov2` 出现 `14` 帧熔断、`226.8M px` 过曝遮蔽）。将过曝种子/泛洪与原图饱和判定收紧为亮度联合门槛（`lum >= 0.94 && max_rgb >= 0.975`，滞后 `0.90 && 0.95`）并以通道截断 `[0, 1]` 线性亮度触发闭环审计后彻底消除。
- **改动**：
  - [photometric.h](../src/geometry/photometric.h)、[photometric.cpp](../src/geometry/photometric.cpp)、[CMakeLists.txt](../CMakeLists.txt)：新增独立多视角光度标定模块 `SolvePhotometricCalibration`（融合 LAS 0.20 m 体素法向/入射角过滤三径向带轨迹与高置信 SfM 轨迹、1 m 体素 10% 空间留出集、3 通道精确 per-track Schur 消元 Huber IRLS、二轮 `0.40 EV` 剔除、物理边界与留出增益自动降阶 `3->2->0`、per-lens 1D 时序 Huber 白平衡平滑 `±0.80 EV`）与 `PlanSafeHomogenization`（`0.30 EV` 提亮上限 + `p98` 高光余量约束、`0.80 EV` 压暗上限 + 暗部与已饱和保护、闭环过曝/压暗饱和审计回写 `post_clip_masks`）。
  - [static_masks.h](../src/geometry/static_masks.h)、[static_masks.cpp](../src/geometry/static_masks.cpp)：删除旧标量 `FitVignetting`、`SolveRelativeExposures`、`ComputeHomogenizationPlan`，接入 3 通道标定与 `post_clip_masks`，收紧多视角过曝联合门槛。
  - [crop.h](../src/io/crop.h)、[crop.cpp](../src/io/crop.cpp)、[colmap.cpp](../src/io/colmap.cpp)：升级 3 通道 KB8 逆暗角查找表与每通道 `0.92` 双曲软拐点压缩，`manifest.json` 记录 `vignetting_coeffs_rgb` 与 `version: 2`。
  - [output.md](output.md)、[cache.md](cache.md)：同步更新光度标定、匀光、软拐点与过曝掩码规则及缓存字段。
- **`小场景` 实景预处理与 `LichtFeld-Studio` 20k 步训练对比**（均在同等配置 `work\小场景-*\trainer.json`、`--headless --eval` 下完成，259 训练 / 37 留出视角，`rolling_shutter_cameras: 37/37`）：

| 方案 / 数据集 | 留出集 `lum_p50` (前→后) | 过曝遮蔽图数 / 像素 (`clip_capped`) | 新增过曝占比 `new_clip` | 20k `PSNR` | `Aligned PSNR` | `SSIM` / `Aligned` | `LPIPS` / `Aligned` | 走廊 6 视角 `PSNR` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 基线 (`1125/小场景` → `lfs-base`) | — | — | — | `22.5202` | `23.1862` | **`0.7937` / `0.8087`** | **`0.2944` / `0.2918`** | `21.3208` |
| 方案 A (`photoA`：有界匀光 max↑`0.60 EV` → `lfs-photoA`) | `0.1337 → 0.0427 EV` | `271` / `73.86M` (`0`) | `0.579%` | `23.0972` | `23.9805` | `0.7824 / 0.7996` | `0.2981 / 0.2948` | `23.7730` |
| 方案 B (`photoB`：仅去暗角+WB+EXIF → `lfs-photoB`) | `0.1337 → 0.0427 EV` | `257` / `71.48M` (`0`) | `0.653%` | `22.8537` | `23.6818` | `0.7805 / 0.7974` | `0.3014 / 0.2982` | `23.1324` |
| 收敛版 v2 (`photov2`：收紧提亮 `0.30 EV` → `lfs-photov2`) | `0.1337 → 0.0427 EV` | `264` / `59.65M` (`0`) | `0.540%` | `23.1905` | `24.0830` | `0.7837 / 0.8014` | `0.2977 / 0.2944` | **`23.9494`** |
| **终版 v3 (`photov3`：亮度联合过曝门槛 → `lfs-photov3`)** | **`0.1337 → 0.0427 EV`** | **`244` / `44.18M` (`0`)** | **`0.282%`** | **`23.2020`** (`+0.682 dB`) | **`24.1104`** (`+0.924 dB`) | `0.7840 / 0.8019` | `0.2963` / **`0.2929`** | `23.9162` (`+2.595 dB`) |

- **`展厅` 跨场景回归对比**（588/588 全注册，通过 `.\run.ps1 check`，首次全流程曾遇既有 `shutter` 阶段 Ceres `cusolverDnSpotrf` 单精度非正定瞬时数值故障，续跑一次通过）：

| 版本 | 留出集 `lum_p50` (前→后) | 跨镜头色度 `R/G` / `B/G` | 过曝遮蔽图数 / 像素 | `clip_capped` | 新增过曝 `new_clip` (最差单帧) | 监督有效像素 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `展厅-photov2`（单通道 `\|\|` 触发） | `0.1718 → 0.0741 EV` | `0.0299 / 0.0317 EV` | `566` / `226.81M` | `14` | `1.121%` (`13.68%`) | `364.81M` |
| **`展厅-photov3`（联合亮度门槛）** | **`0.1718 → 0.0741 EV`** | **`0.0300 / 0.0316 EV`** | **`412` / `50.84M`** | **`0`** | **`0.184%`** (`4.31%`) | **`397.25M`** |

- **结论与未验证项**：收敛为单一 `SafeBounded` 主线（3 通道 Schur-Complement IRLS 标定 + 时序平滑白平衡 + 有界安全像素匀光 + 每通道 `0.92` 高光软拐点 + 亮度联合过曝/闭环审计）。在 `小场景` 实测较 `work/1125/小场景` 提升 `PSNR +0.682 dB`、`Aligned PSNR +0.924 dB`、走廊 6 视角 `+2.595 dB`，几何精度亦最优（`normal_angle_deg: 16.319°` vs `16.431°`，`depth_absrel: 0.0231` vs `0.0256`）；`展厅` 目视核验 `00194-R`/`00168-R` 蓝色 LED 灯槽与屏幕均保持静态 `255` 且 `clip_capped_images == 0`。**未验证项**：尚未以 `work/展厅-photov3` 在下游 `LichtFeld-Studio` 跑完完整 29,000 步 3DGS 训练以实测该室内场景最终成图表现。

## 2026-11-27：全链路无反光纯漫反射 3DGS 重建（`weights/` 连续漫反射权重 + `RecolorPlyDiffuse` + `sh_degree=0` / `PPISP` 损失链路修复）

- **问题根因定位**：
  1. 原 `GeosunPre` 瞬态光度剔除仅在配对曝光比 `[0.50, 2.00]` 内采样且带 `grad < 0.25` 门限，跳过了大曝光差参考帧与展板文字/奖牌框线上的镜面反光，同时对阴影/高光二值置 `0` 会破坏静态展板与地面的 MoGe-2 深度/法向监督；`points3D.ply` 仍直接使用未经光度校准和反光过滤的原始 `.las` RGB；默认模板保留 `sh_degree=1` 与 `color_variance_weight=0.0`，使半透明浮层与球谐视角项在训练中拟合出吊顶灯高光、奖牌高光与残余行人影子。
  2. 原 `LichtFeld-Studio` 在开启 `use_exposure_correction` 时，将未经过 `PPISP` 曝光/白平衡校准的原始渲染 `output.image`（`raw_loss_input`）送入高权重 `gradient_residual_loss`（`weight=1.8`）及解耦后的 `SSIM` 对比度/结构项，导致大曝光跳变视角强行将未经曝光拉平的参考光影烙入静态表面；同时缺乏消费级 `weights/` 连续降权 sidecar 与无参数梯度污染的 `PPISP::backward_rgb_only_in_place` 回传通路。
- **改动**：
  - `LichtFeld-Studio`：
    - 新增 [photometric_robust_weight.hpp](../../LichtFeld-Studio/src/training/kernels/photometric_robust_weight.hpp)、[photometric_robust_weight.cu](../../LichtFeld-Studio/src/training/kernels/photometric_robust_weight.cu) 与 [photometric_weights_sidecar.hpp](../../LichtFeld-Studio/src/training/photometric_weights_sidecar.hpp) / [.cpp](../../LichtFeld-Studio/src/training/photometric_weights_sidecar.cpp)，实现 256 MiB CUDA 常驻（CPU 溢出回退）的 `weights/*.png` 双线性加载、与前景/掩码融合及在线 `8×8` 低频不对称高光/阴影残差连续降权。
    - 扩展 [ppisp.hpp](../../LichtFeld-Studio/src/training/components/ppisp.hpp) / [.cpp](../../LichtFeld-Studio/src/training/components/ppisp.cpp) 新增 `backward_rgb_only_in_place`（分配全尺寸独立暂存缓冲，不写 `PPISP` 参数梯度），并在 [trainer.hpp](../../LichtFeld-Studio/src/training/trainer.hpp) / [.cpp](../../LichtFeld-Studio/src/training/trainer.cpp) 中保留 `normal_pixel_weight` 全自信度监督的同时用连续漫反射权重加权光度/梯度/自适应密度误差图，且修复 `use_exposure_correction` 启用期间 `SSIM` 与 `gradient_residual_loss` 的 `PPISP` 对齐前向/反传回路。
    - 在 [test_mask_preprocess_fusion.cpp](../../LichtFeld-Studio/tests/test_mask_preprocess_fusion.cpp) 与 [test_ppisp_regularization.cpp](../../LichtFeld-Studio/tests/test_ppisp_regularization.cpp) 补充 GPU 权重核及 `backward_rgb_only_in_place` 有限差分单测。
  - `GeosunPre`：
    - 更新 [configs/trainer.json](../configs/trainer.json)（`"sh_degree": 0`、`"color_variance_weight": 0.05`、`"color_variance_warmup_iters": 1500`、`"exposure_correction_grid_start_iter": 3000`、`"tv_loss_weight": 20.0`）与 [trainer_config.cpp](../src/io/trainer_config.cpp)（同步按比例缩放 `exposure_correction_grid_start_iter`）。
    - 重构 [static_masks.cpp](../src/geometry/static_masks.cpp)（提升至 `PhotoGridSize=320`，删除配对 `±1 EV` 二值暗/亮掩码旧路径）：在全局 `reference_ev` 线性空间用无梯度门槛的 `5×5` 掩码归一化包络、全视角原始 `p50` 点高光判别及至多 32 个 `<=18 m` 方向分层共视邻域的加权 `q=0.35` 漫反射基准，生成包含 `sRGB>=0.06` 邻域过滤、联合 EV/感知幅度门限（避免压暗黑地毯/黑边框等暗部量化区）及去噪核膨胀的连续 Tukey 漫反射权重 `weights/{L,R}/**.JPG.png`，并将 `masks/` 严格收敛为仅人物/有效域外/真过曝裁切置 `0`；写出 `cache/static_masks/diffuse_views.bin`。
    - 在 [photometric.h](../src/geometry/photometric.h) / [photometric.cpp](../src/geometry/photometric.cpp) 新增流式分块 `RecolorPlyDiffuse`（每点至多 24 方向分层视角、LAS 深度抑遮挡、高漫反射权重过滤 `[20%, 55%]` 加权截断均值重着色 `points3D.ply`）；升级 [colmap.cpp](../src/io/colmap.cpp)（`photometric_normalization.version = 3`、`weights/` 随窗口双线性导出及 `check` 回读核验）并同步 [output.md](output.md)、[cache.md](cache.md)、[supervision.md](supervision.md)。
- **验证与实测对照**：
  - **单元测试**：`lichtfeld_tests.exe`（`MaskPreprocess*:GradientResidual*:TrainingParameters*:ArgumentParser*:PPISP*`）`273` 用例跑过 `262 PASS`、`11 SKIPPED`（仅外部数据集环境变量门控用例）、`0 FAILED`；`color_variance_tests.exe` `13/13 PASS`；`GeosunPre` `tools/windows/build.ps1` Ninja Release `/W4` `0` 错误 `0` 新增警告。
  - **预处理门限迭代**：`小场景-diffuse` 初版纯 `log2` 权重因暗部 8-bit 量化与无条件 `3×3` 腐蚀导致 `mean_static_weight = 0.7161 < 0.85`（黑窗框/暗地毯误衰减），触发重规划门限并加入感知幅度门限与去噪核膨胀后恢复至 `0.9390`。

| 预处理场景 (`geosunpre check passed: true`) | 配准 | 留出 `lum_p50` (前→后) | `mean_static_weight` | `glare_atten` / `shadow_atten` | 过曝图数 / 像素 (`capped`) | `RecolorPlyDiffuse` 重着色 | 监督有效像素 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `小场景-diffuse` (`work/小场景-diffuse`) | `296/296` | `0.1354 → 0.0455 EV` | **`0.9390`** | `3.072%` / `1.325%` | `254` / `45.79M` (`0`) | `724,314 / 846,335` (**`85.58%`**, `med_views=11`) | `208.65M` |
| `展厅-diffuse` (`work/展厅-diffuse`) | `588/588` | `0.1757 → 0.0760 EV` | **`0.9448`** | `3.269%` / `0.458%` | `461` / `58.44M` (`0`) | `625,228 / 882,717` (**`70.83%`**, `med_views=8`) | `396.65M` |

| 下游 3DGS 训练对比 (`LichtFeld-Studio --headless --eval`) | 步数 (`train/val`) | `PSNR` | `Aligned PSNR` | `SSIM` / `Aligned` | `LPIPS` / `Aligned` | `Normal (°)` / `Depth AbsRel` | `Bias_corr (R,G,B)` | 终态效果与权衡 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `小场景` 基线 (`photov3` → `lfs-photov3`) | `20k` (`259/37`) | `23.2020` | `24.1104` | `0.7840 / 0.8019` | `0.2963 / 0.2929` | — | — | `sh_degree=1`，保留少量镜面反光 |
| **`小场景-diffuse` (`work/小场景-lfs-diffuse`)** | `20k` (`259/37`) | `21.8964` | `22.4140` | `0.7841 / 0.7994` | `0.3017 / 0.2986` | `16.5851°` / `0.0161` | `(-0.020,-0.019,-0.019)` | `sh_degree=0` 移除电梯门/玻璃反光与移动阴影（结构 `SSIM` 持平，黑箱“recycle.”字体锐利） |
| `展厅` 基线 (`work/展厅` → `work/展厅-lfs-base`) | `29k` (`514/74`) | `24.9800` | `25.7375` | `0.8318 / 0.8493` | `0.2792 / 0.2752` | `15.7113°` / `0.0094` | `(+0.0023,+0.0023,+0.0029)` | `00285-L` 地面仍有行人灰影与反光斑，`00253-L`/`00277-L` 展墙含高光雾与玻璃虚影 |
| **`展厅-diffuse` (`work/展厅-lfs-diffuse`)** | `29k` (`514/74`) | `24.5014` | `25.1476` | `0.8292 / 0.8461` | `0.2836 / 0.2795` | `16.1574°` / **`0.0082`** | `(-0.0011,-0.0010,-0.0008)` | 清除地面行人灰影、白色展台/展墙高光雾与玻璃虚影，几何 `Depth AbsRel` 优 `12.8%`，汉字清晰 |

- **结论与取舍**：
  - 将交付目标收敛为纯漫反射无反光重建（`sh_degree=0` + `weights/` 连续降权 + 多视角截断均值重着色 + `color_variance=0.05` + `PPISP` 光度对齐梯度通路）后，尽管相对于仍包含实拍高光的未改动留出真值图，逐像素 `PSNR` 按预期微降 `0.48 dB`（`展厅`）至 `1.31 dB`（`小场景`），但渲染视觉上彻底消除了地面移动影子拖尾、白色展台与展墙顶灯高光雾、金属电梯门及玻璃反光虚影，`展厅` 几何深度精度 `Depth AbsRel` 从 `0.0094` 改善至 `0.0082`，色偏校正残差近乎归零（`< 0.0011`），且文字锐度与 `SSIM`（`0.8292` / `0.8461`）保持稳健。

## 2026-11-27（续）：白墙暗黄/发灰污染与 PPISP 漂移修复（高光肩区降权 + HDR DC 上界释放 + GPU 融合 PPISP 正则，`小场景-lfs-diffuse4`）

- **三层根因定位（围绕 `work/小场景-lfs-diffuse/eval_step_20000/2433-514856-679_00039-L.png` 弧形白墙脏斑）**：
  1. **`GeosunPre` 高光非线性肩区未降权**：室内走廊/大堂白墙在过曝邻近亮度下虽未触及硬裁切掩码，但已进入相机/软拐点非线性肩区（`sRGB >= 0.76`, `max_ch >= 0.82`），相对更暗多视角观测线性偏暗 `0.12+ EV`，旧版 `diffuse` 未对该肩区降权，拖低白墙参考真值与 `RecolorPlyDiffuse` 初始色。
  2. **`LichtFeld-Studio` `sh0` DC 上界锁死在 `1.0`**：[gut_regularization.cu](../../LichtFeld-Studio/src/training/kernels/gut_regularization.cu)、[adam_kernels.cuh](../../LichtFeld-Studio/src/training/rasterization/fastgs/optimizer/include/adam_kernels.cuh) 与 [kernels_backward.cuh](../../LichtFeld-Studio/src/training/rasterization/fastgs/rasterization/include/kernels_backward.cuh) 原先对 `sh0` DC 施加 `RGB ∈ [0, 1]` 软限幅；在近 `7 EV` 跨场景大曝光差下，`PPISP` 负曝光帧无法提高场景线性亮度来补偿暗曝光缩放，被迫压暗静态白墙（`diffuse` / `diffuse2` 评估残差 `Bias_corr ≈ -0.020`）。
  3. **`PPISP` 自由度规范漂移（释放 `dc_max_rgb` 后在 `diffuse3` 进一步暴露）**：缺少每帧 ZCA 色彩潜变量 `color_l2` 惩罚与 EXIF 相对曝光先验 `exposure_prior` 锚点，使对向视角形成约 `0.65 EV` 伪曝光波并在 `00039-L` 弧形白墙前贴出一层偏黄前景浮壳；同时 [ppisp.cu](../../LichtFeld-Studio/src/training/kernels/ppisp.cu) 的 `ppisp_vignetting_reg_kernel` 仅惩罚正项 `alpha > 0`，导致解锁 HDR DC 上界后 `camera 2 (R)` 暗角 `a0` 漂移至 `-0.2855`，造成 `00163-R` 从 `20.23 dB`（`d1`）跌至 `16.82 dB`（`d3`）。
- **改动**：
  - `GeosunPre`：[static_masks.cpp](../src/geometry/static_masks.cpp) 与 [photometric.cpp](../src/geometry/photometric.cpp) 新增高光非线性肩区连续降权（`PhotoShoulderMinSrgb = 0.76`、`PhotoShoulderMinMaxCh = 0.82`、`PhotoShoulderMinEvDiff = 0.35`、`PhotoShoulderMinDropEv = 0.12`、`PhotoShoulderDropC = 0.25`），并收敛终态参数（`PhotoDiffuseQuantile` `0.35 -> 0.42`、`RecolorPlyDiffuse` 截断区间 `[20%, 55%] -> [25%, 65%]`、`PhotoMinDiffuseWeight` `0.05 -> 0.0 -> 0.02`，其中 `展厅-diffuse2` 导出于 `min_w = 0.0` 版本）。
  - `LichtFeld-Studio`：
    - **HDR `dc_max_rgb` 上界释放**：[trainer.cpp](../../LichtFeld-Studio/src/training/trainer.cpp) 新增 `Trainer::refresh_dc_max_rgb()`（按 `clamp(exp2(-min_exp) * 1.15, 1.0, 8.0)` 周期刷新），同步更新 [gut_regularization.cu](../../LichtFeld-Studio/src/training/kernels/gut_regularization.cu)、[adam_kernels.cuh](../../LichtFeld-Studio/src/training/rasterization/fastgs/optimizer/include/adam_kernels.cuh)、[kernels_backward.cuh](../../LichtFeld-Studio/src/training/rasterization/fastgs/rasterization/include/kernels_backward.cuh) 及 [test_gut_regularization.cpp](../../LichtFeld-Studio/tests/test_gut_regularization.cpp)。
    - **GPU 融合 `PPISP` 正则（Schema v3）**：[ppisp.cuh](../../LichtFeld-Studio/src/training/include/lfs/kernels/ppisp.cuh) 与 [ppisp.cu](../../LichtFeld-Studio/src/training/kernels/ppisp.cu) 为 `ppisp_vignetting_reg_kernel` 增加 `vig_alpha_l2` 双向 L2 惩罚并新增 `ppisp_frame_reg_kernel` / `launch_ppisp_frame_reg`；[ppisp.hpp](../../LichtFeld-Studio/src/training/components/ppisp.hpp) / [.cpp](../../LichtFeld-Studio/src/training/components/ppisp.cpp) 将 `PPISPConfig` 升至 v3（向后兼容 v2），新增 `vig_alpha_l2`、`exposure_prior`、`color_l2`、`set_exposure_prior()`、`exposure_prior_slope()`、`exposure_prior_rms()`、`color_latent_rms()` 与梯度接口；[trainer.cpp](../../LichtFeld-Studio/src/training/trainer.cpp) 在启用 `use_exposure_correction` 时开启 `vig_alpha_l2 = 0.5f`、`exposure_prior = ppisp_exposure_from_exif ? 0.5f : 0.0f`、`color_l2 = 0.05f`，新增 `collect_ppisp_exif_evs()` 并在 `applyPPISPForEval()` 按拟合 `exposure_prior_slope()` 插值评估曝光、在断点续训时恢复先验。
    - 补充单测：[test_component_config_serialization.cpp](../../LichtFeld-Studio/tests/test_component_config_serialization.cpp)、[test_ppisp_exposure_seed.cpp](../../LichtFeld-Studio/tests/test_ppisp_exposure_seed.cpp)、[test_ppisp_regularization.cpp](../../LichtFeld-Studio/tests/test_ppisp_regularization.cpp)。
- **预处理（`geosunpre check` 均 `passed: true`）与 `小场景` 20k 下游演进对比**：

| 预处理场景 | 配准 | 留出 `lum_p50` (前→后) | `mean_static_weight` | `glare` / `shadow` / `shoulder` | 过曝图数 / 像素 (`capped`) | 无残差图数 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `小场景-diffuse3` (`work/小场景-diffuse3`) | `296/296` | `0.1354 → 0.0455` | `0.9382` | `2.535%` / `1.811%` / `0.335%` | `254` / `45.79M` (`0`) | `120/296` |
| `展厅-diffuse2` (`work/展厅-diffuse2`) | `588/588` | `0.1757 → 0.0760` | `0.9416` | `3.100%` / `0.609%` / `0.125%` | `461` / `58.44M` (`0`) | `190/588` |

| `小场景` 20k 下游方案 (`work/小场景-lfs-*`, `259/37`) | `PSNR` | `Aligned PSNR` | `SSIM` / `Aligned` | `LPIPS` / `Aligned` | `Normal (°)` / `Depth AbsRel` | `Bias_corr (R,G,B)` | 关键诊断 / 终态效果 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `小场景-lfs-diffuse` (`diffuse` 源数据) | `21.8964` | `22.4140` | `0.7841 / 0.7994` | `0.3017 / 0.2986` | `16.5851°` / `0.0161` | `(-0.020,-0.019,-0.019)` | `00039-L` 弧形白墙有暗黄脏斑 (`19.89 dB`) |
| `小场景-lfs-diffuse2`（加高光肩区降权） | `22.1448` | `22.7111` | `0.7838 / 0.7974` | `0.3015 / 0.2989` | `16.7654°` / `0.0161` | `(-0.0192,-0.0174,-0.0176)` | DC 上界仍锁在 `1.0`，全局负偏依在 |
| `小场景-lfs-diffuse3`（解锁 HDR `dc_max_rgb`） | `23.0314` | `23.8421` | `0.7867 / 0.8009` | `0.2973 / 0.2948` | `16.8987°` / `0.0157` | `(-0.0036,-0.0043,-0.0049)` | 曝光偏置清零，但 `00039-L` (`19.74 dB`) 仍有漂移壳、`00163-R` 暗角退化至 `16.82 dB` |
| **`小场景-lfs-diffuse4`（融合 `PPISP` 正则）** | **`23.3808`** | **`24.2519`** | **`0.7894 / 0.8047`** | **`0.2941 / 0.2911`** | **`16.0455°` / `0.0117`** | **`(-0.0021,-0.0029,-0.0034)`** | **`00039-L` (`21.07 dB`) 弧形白墙脏斑基本消除、`00163-R` (`19.58 dB`) 暗角退化恢复、`00175-L` (`25.42 dB`) 干净；全面超越 `photov3`** |

- **单测、约束验证与未验证项**：
  - `PPISP` 漂移收敛（`小场景-lfs-diffuse4`）：`exp_prior_slope = 0.4580`、`exp_prior_rms = 0.0028`、`color_rms = 0.0119`；`cam1 vig a0 = (-0.0030, -0.0037, -0.0018)`、`cam2 vig a0 = (0.0000, -0.0000, 0.0000)`。
  - `lichtfeld_tests.exe`（`MaskPreprocess*:PPISP*:GutRegularization*:FusedReg*`）共 `101` 用例：`96 PASSED`、`5 SKIPPED`（环境门控用例）、`0 FAILED`；`GeosunPre` `tools/windows/build.ps1` 构建及 `小场景-diffuse3` / `展厅-diffuse2` `geosunpre.exe check` 均通过（`passed: true`）。
  - **未验证项**：尚未以 `work/展厅-diffuse2` 在新版 `LichtFeld-Studio` 上跑完完整 `29,000` 步 3DGS 实景训练回归。

## 2026-11-27（续）：下游 3DGUT 启用 `supervision.json` 精确米制锚点 + 无量纲相对失真 / 中位深度 / Free-Space 抑制分层与浮壳（Route B）

- **问题诊断（基于 `{室内,展厅}.licht` 与 `work/{室内,展厅}` 对应数据集审计）**：
  1. **RANSAC 锚点污染与丢相机**：上游 `supervision.json` 已在 `las_face_bilateral_v1` 中输出精确线性编码 `[min_distance_m, max_distance_m] -> [0.02, 1.0] * 65535`，但下游仍用未遮挡稀疏点云跑 RANSAC 拟合尺度偏移；在 `展厅`（588 图）丢弃 `15` 个相机、对 LAS 偏差 `p90 = 7.72 cm`（`2m` 处）、`p99 = 34.29 cm`、带 `+1.44 cm`（`p90 +6.76 cm`）相机侧系统正偏。
  2. **原线性深度失真随距离失衡 & 纯前向深度无法压住前沿浮壳**：原 `depth_distortion_loss` 惩罚米制标准差并在 `15 cm` 处硬截断，室内典型 `3–8 m` 距离上抑制不足（`20 cm` 平面块 `p90-p10` 中位厚度 `室内 3.26 cm / 展厅 3.10 cm`），且 `10–20 cm` 相机侧存在大量高不透明度浮壳（`op > 0.3` 占 `室内 61.2% / 展厅 58.9%`、`展厅` 墙面相机侧 `>5 cm` 达 `14.2%`）。
- **核心改动（全部位于 `LichtFeld-Studio`，`GeosunPre` 与 `configs/trainer.json` 零改动，保留非 LAS 数据集原 SSI 通路）**：
  1. **精确米制锚点直读**：[las_prior_sidecar.hpp](../../LichtFeld-Studio/src/training/las_prior_sidecar.hpp) / [.cpp](../../LichtFeld-Studio/src/training/las_prior_sidecar.cpp) 解析 `las_*` 对齐且编码为 `linear_[min_d,max_d]_to_[0.02,1.0]*65535` 的每帧深度范围；[trainer.cpp](../../LichtFeld-Studio/src/training/trainer.cpp) `fitDepthAnchors` 在命中时直接构建精确 `model = 1` 锚点并跳过 RANSAC。
  2. **边界掩码死区 Huber 米制深度监督**：[depth_loss.hpp](../../LichtFeld-Studio/src/training/kernels/depth_loss.hpp) / [.cu](../../LichtFeld-Studio/src/training/kernels/depth_loss.cu) 新增 `launch_metric_depth_loss`（4 邻域 `<= 3.5%` 内点、死区 `max(1.5 cm / d, 0.8%)`、期望/中位对数深度 Huber `κ=0.05` + 4 邻域对称对数深度梯度 Huber `κ=0.03`，含 `--use_fast_math` 下 `1e-5` 梯度噪声下限）。
  3. **3DGUT 中位深度反向 + 无量纲相对失真 + Mean-Median 一致性**：[RasterizeToPixelsFromWorld3DGSFwd.cu](../../LichtFeld-Studio/src/training/rasterization/gsplat/RasterizeToPixelsFromWorld3DGSFwd.cu) / [Bwd.cu](../../LichtFeld-Studio/src/training/rasterization/gsplat/RasterizeToPixelsFromWorld3DGSBwd.cu)、[gsplat_rasterizer.cpp](../../LichtFeld-Studio/src/training/rasterization/gsplat_rasterizer.cpp) 打通 `median_ids` 与 `ExtraDepthBwd`；[depth_distortion_loss.hpp](../../LichtFeld-Studio/src/training/kernels/depth_distortion_loss.hpp) / [.cu](../../LichtFeld-Studio/src/training/kernels/depth_distortion_loss.cu) 将失真升级为以 `0.80 m` 为软化下界的无量纲相对方差 `r^2 = (s2*a - s1*s1)/s1^2`（先算分子并设 `1e-6` 阈防 `--use_fast_math` 伪方差）+ 平滑对数饱和（`τ=0.12`）+ `|log d_mean - log d_median|` Charbonnier 一致性 + `3×3` `>3.5%` 深度边缘屏蔽。
  4. **单侧 5×5 保守 Free-Space 不透明度抑制**：[depth_loss.cu](../../LichtFeld-Studio/src/training/kernels/depth_loss.cu) 新增 `launch_build_free_space_map`（5×5 局部最小 `d_free = d_min5 - max(6 cm, 4%·d_min5)`），在 3DGUT 反向核对饱和高不透明度浮壳无条件施加单向抑制梯度。
- **两轮校准与单测验证**：
  - 首轮 `v1`（`室内-lfs-metricB`，相对失真 `2×` 二次预热、`0.20^p` 衰减）因深度失真在 `p50=3.11 m / p90=6.31 m` 上弱于原线性失真且晚期 Huber 仍拉扯表面，20 cm 平面厚度未降反停在 `3.29 cm`、法线角 `11.44° -> 12.11°`；调整为 `v2`（`kDepthDistortionDepthFloor=0.80 m`、失真 `6.0×` / Mean-Median `1.5×` 线性预热至 `0.20`、米制深度 `0.05^p` 衰减与 `0.10/0.08/0.08` 权重、Free-Space 边距 `max(6 cm, 4%·d)` 与 `0.08` 权重线性预热）后重新编译。
  - `lichtfeld_tests.exe`（`LasPriorSidecar*:GsplatRasterizerTest.DepthDistortion*:GsplatRasterizerTest.MedianDepth*:GsplatRasterizerTest.FreeSpace*:GsplatRasterizerTest.MetricDepth*:GsplatRasterizerTest.RenderedSquaredDepth*`）：**`12/12 PASSED`**（`0 FAILED`，覆盖有限差分 VJP 与 `bwd_splat_kernel` / `bwd_kernel` 一致性）。

### 实景端到端对照（`RTX 4090`，成果保留于 `work/室内-lfs-metricB2` 与 `work/展厅-lfs-metricB2`）

注：`室内.licht` 与 `展厅.licht` 基线原工程在 `enable_eval=false`（全图入训）下完成；为区分口径，下表同时列出新训 `--eval` 留出测试集与 `--eval-all` 下 **同批已见训练视角（`241` / `514`）** 及全集几何指针。

| 组别 | 锚点匹配 (训) | 耗时 / 速度 (`#GS`) | 视角口径 | `PSNR` / `Aligned` | `SSIM` / `Aligned` | `LPIPS` | `Normal (°)` / `Depth AbsRel` | `off-LAS >5cm` | `10-20cm` 浮壳 (`op>0.3` / med) | `20cm` 平面厚度 `p50` (全/地顶/墙, `>3cm`) | `front>5cm` (地/墙/顶) |
| --- | :---: | :---: | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`室内` 基线 (`室内.licht`)** | RANSAC | — (`1,485,608`) | `35` 全已见 | `27.17 / 27.36` | `0.9048 / 0.9072` | `0.2786` | `11.44° / 0.0093` | `8.04%` | `1.77%` (`61.2%` / `0.516`) | `3.26 / 3.98 / 2.66 cm` (`53.3%`) | `7.2% / 7.1% / 15.9%` |
| `室内-lfs-metricB` (`v1`) | **`241/241`** | `293.6 s` / `68.1 it/s` (`1,486,108`) | `241` 已见 (`35` 留出) | `27.05 / 27.29` (`26.40 / 26.58`) | `0.9052 / 0.9082` (`0.8940`) | `0.2754` (`0.2862`) | `12.11° / 0.0073` | `7.71%` | `1.93%` (**`50.2%` / `0.305`**) | `3.29 / 3.87 / 2.66 cm` (`54.0%`) | `6.2% / 6.3% / 15.1%` |
| **`室内-lfs-metricB2` (`v2`)** | **`241/241`** | **`286.4 s` / `69.8 it/s`** (`1,482,860`) | `241` 已见 (`35` 留出) | `26.85 / 27.08` (`26.21 / 26.38`) | `0.9035 / 0.9065` (`0.8927`) | **`0.2783`** (`0.2890`) | **`11.01° / 0.0072`** (`10.98° / 0.0071`) | **`6.71%`** | **`1.56%`** (`52.1%` / `0.334`) | **`2.42 / 2.52 / 2.32 cm`** (**`41.2%`**) | **`5.1% / 5.8%`** `/ 17.3%` |
| **`展厅` 基线 (`展厅.licht`)** | RANSAC 丢 15 帧 | — (`2,574,650`) | `74` 全已见 | `26.20 / 27.05` | `0.8508 / 0.8678` | `0.2679` | `15.65° / 0.0077` | `13.03%` | `4.31%` (`58.9%` / `0.403`) | `3.10 / 2.67 / 3.55 cm` (`51.2%`) | `2.6% / 14.2% / 6.2%` |
| **`展厅-lfs-metricB2` (`v2`)** | **`514/514` (`0` 丢弃)** | `513.0 s` / `56.5 it/s` (`2,577,874`) | `514` 已见 (`74` 留出) | `26.09 / 26.87` (`24.98 / 25.73`) | **`0.8521 / 0.8689`** (`0.8273`) | **`0.2674`** (`0.2856`) | **`15.53° / 0.0072`** (`15.66° / 0.0088`) | **`10.83%`** | **`3.44%`** (**`43.8%` / `0.237`**) | **`2.97 / 2.39 / 3.49 cm`** (**`49.6%`**) | **`1.9% / 13.0%`** `/ 6.4%` |

- **结论与未验证项**：
  - Route B 在两个场景均实现 **100% 精确米制锚点加载**（零回退、解决 `展厅` 15 帧 RANSAC 丢失），且在不新增任何配置参数的前提下显著改善三维结构：`室内` 20 cm 平面中位厚度缩薄 **`25.8%`**（地面/顶面 **`-36.7%`**）、偏离 LAS `>5 cm` 高斯下降 **`16.5%`**、法线角 `11.44° -> 11.01°`、`Depth AbsRel 0.0093 -> 0.0072`；`展厅` 偏离 LAS `>5 cm` 下降 **`16.9%`**、`10–20 cm` 浮壳数量降 **`20.2%`** 且中位不透明度由 `0.403` 降至 **`0.237`**（`-41.2%`）、地面/墙面相机侧 `>5 cm` 浮壳同步收敛、全集法线（`15.53°`）、`Depth AbsRel`（`0.0072`）、同口径已见 `SSIM`/`LPIPS` 均优于基线，同口径 `Aligned PSNR` 仅微差 `0.17–0.28 dB`。
  - **未验证项**：1）针孔模型 `DepthRayGrid` 分支已在单测 `MetricDepthLossDeadbandHuberAndEdges` 通过编译与测试，尚未在真实针孔数据集做端到端训练；2）`work/室内-lfs-metricB` 与 `work/{室内,展厅}-lfs-metricB2` 已保留在本地供核验视觉成图与 `.licht` / `.ply`。

## 2026-11-28：`LichtFeld-Studio` 上游 3DGUT 通用切片移植与 PPISP 曝光梯度修复（`小场景-lfs-planA`）

- **背景与方案选择**：`upstream/master`（至 `7953aead9`）共推进 14 个提交，其中核心性能提交 `56be47617` 约 85% 面向 FastGS（针孔光栅化），且在 Lazy Adam / Morton / MRNF 稀疏折叠上与本地 3DGUT 主线存在 13 处重冲突。采用方案 A 选择性移植通用有益切片并修复本地潜伏 Bug：
  1. Cherry-pick `40cfcfb40`（#4196）：修复 Windows 大小写不敏感目录下评测 PNG 同名/大小写别名覆盖（`filename_key.hpp` / `metrics.cpp` / `test_metrics_evaluator.cpp`）；
  2. 从 `56be47617` 移植 4 项对 3DGUT 通用加速切片：`memory_arena.cu` shrink 免同步预判（`would_decommit`）、`joint_adam_codec.cuh` 小值区 5 阶 Horner 多项式（保留本地 `sr_uniform01` / `encode_us_sr`）、`morton_reorder_kernels.cu` + `morton_reorder.cpp` 连续均值采样打包与流内置换去全局 sync（保留本地 `flush_lazy_steps()`）、`ssim` + `calibration_correction` + `trainer.cpp` 预计算 `decoupled_raw_gradient` 融合；
  3. 修复本地 [ppisp.cu](../../LichtFeld-Studio/src/training/kernels/ppisp.cu#L183-L188) 中 `ppisp_backward_chw_kernel` grid-stride 循环直接将累加器 `grad_exposure_local` 传入赋值语义的 `ppisp_apply_exposure_bwd` 导致仅保留最后一轮像素梯度的 Bug（改为先写临时标量再累加）。
- **单测与构建验证**：
  - 独立编译运行 Torch 无关 GTest 回归（`52` 用例：**`51 PASSED`、`1 SKIPPED`、`0 FAILED`**），覆盖 `JointAdamCodecTest`（10/10）、`GutJointAdamBatch`（2/2）、`GutShNJointAdam`（2/2）、`GutShNJointFromColor`（1/1）、`VramMapCaches`（2/2）、`CalibrationCorrectionTest`（13/13，含新增 `precomputed` 一致性校验）、`CalibrationScoring`（5/5）、`MortonReorderTest`（13/14 passed，1 缺 `bicycle` 数据集 skipped），以及补充回归（`PPISPBackwardGridStrideAccumulatesExposureAcrossAllPixels`、`FilenameKeyRespectsCaseSensitivityFlag`、`MemoryArenaShrinkNoDecommitFastPathPreservesAllocations`）；
  - `scripts\build-windows-release.cmd` Release 构建与 `--version` 冒烟通过。
- **实景验证**（基于 `work/小场景` 跑完整 `20,000` 步 `--headless --eval --perf-bench`，输出保留于 `work/小场景-lfs-planA`；本次同时叠加了 `5e16fd7a5` Route B 精确米制锚点/相对失真/Free-Space 与本次方案 A 修复/优化）：

| 组别 (`小场景`, 259 训 / 37 测, 20k) | 锚点 / 卷帘 | 总耗时 / 稳态 (`#GS`) | 峰值显存 | `PSNR` / `Aligned` | `SSIM` / `Aligned` | `LPIPS` / `Aligned` | `Normal (°)` ↓ | `Depth AbsRel` ↓ | `Bias_corr (R,G,B)` | `00039-L` / `00163-R` / `00175-L` PSNR |
| --- | :---: | :---: | ---: | :---: | :---: | :---: | ---: | ---: | :---: | :---: |
| 基线 (`小场景-lfs-diffuse4`, RTX 4090口径) | SSI RANSAC / `37/37` | — | — | `23.3808` / `24.2519` | `0.7894` / `0.8047` | `0.2941` / `0.2911` | `16.0455°` | `0.0117` | `(-0.0021,-0.0029,-0.0034)` | `21.07` / `19.58` / `25.42` |
| **本次 (`小场景-lfs-planA`, RTX 5070 Ti)** | **`259/259` 米制** / **`37/37`** | `449.1 s` / `22.28 ms/it` (`2,063,260`) | `5,928.8 MiB` | `23.2147` / `24.0580` | `0.7862` / `0.8032` | `0.2965` / `0.2934` | **`14.6517°`** | **`0.0097`** | `(-0.0022,-0.0029,-0.0036)` | `21.00` / **`19.74`** / `25.31` |

- **结论与未验证项**：`train.log` 零警告零错误，`37/37` 评测 PNG 无碰撞导出，`PPISP` 收敛正常（`exp_prior_slope=0.4708`、`exp_prior_rms=0.0126`、`color_rms=0.0124`、`cam1 vig a0=[-0.0029,-0.0030,-0.0010]`），几何法线（`-1.39°`）与深度（`-17.1%`）显著优于原 SSI 基线且白墙/走廊目视干净。未验证项：本机未装 LibTorch，`test_metrics_evaluator.cpp` 未整套编译执行；未在跨硬件同卡对比方案 A 前后的纯吞吐微差。

---

## 2026-11-28：第一批（Wave 1）纯 C++/CUDA 端到端稳定性与性能重构验证（`小场景-opt28`）

- **实验目的**：在不改动深度学习模型权重/精度与外部输出契约的前提下，消除预处理 CPU/GPU 同步等待、重复 LAS 读取、串行三角化过滤、`O(N^2)` 检索与冗余 Ceres BA 开销，并补齐 CUDA 混合精度 BA 失败自动恢复链路，在 RTX 5070 Ti 上对比重构前基线 `work/小场景` 与本次 `work/小场景-opt28`。
- **关键改动**：
  1. `src/geometry/model.h/.cpp`：`Reconstruction::Filter` 支持多线程（`ParallelFor` 分块 1024 点，`points.size() >= 4096` 启用）及线程局部缓冲复用，消除逐点堆分配与串行 bottlenecks。
  2. `src/sfm/optimization.cpp` & `src/sfm/reconstruction.cpp`：合并 `Project`/`ProjectionJacobian`/`CameraJacobian` 为单次 `ProjectAndJacobians` 并消除冗余相机拷贝与旋转矩阵重复计算；米制模式下 2-view `Depth` 保护块收窄至 `depth < 1.0`；增加 Ceres CUDA mixed-precision 失败时 `BaSnapshot` 恢复并逐级降级至 FP64 `DENSE_SCHUR` / `ITERATIVE_SCHUR`；标定阶段在非稳定内参、未掉图、增量观测 `<= max(1, 0.0005 * obs_before)` 且前次 BA 已收敛时跳过冗余尾部固定内参 BA（仍执行完整覆盖校验）。
  3. `src/frontend/inference.h`, `src/frontend/kernels.cu`, `src/frontend/frontend.cpp`：`KeypointDetector` 持久化复用 GPU 缓冲区；`MakeMasks` 对 `roi >= 2 * grounding_size` 采用 `cv::IMREAD_REDUCED_COLOR_2` 直接半分辨率解码并等比缩放 `roi`；`CandidatePairs` 将检索相似度由 `O(N^2)` 标量循环改为 Eigen 矩阵乘法。
  4. `src/io/las.h/.cpp`, `src/alignment/alignment.cpp`, `src/sfm/structure.cpp`, `src/sfm/shutter.cpp`, `src/app/pipeline.cpp`：`ScanLas` 跨分块复用 `bytes`/`points` 向量；新增 `work/cache/las_sample.bin`（`GSLS` v1 + LAS 身份校验）供对齐、卷帘与结构清理复用。
  5. `src/geometry/supervision_kernels.h/.cu`, `monocular.cpp`, `supervision.cpp`：新增 `SolveMogeShiftsKernel` GPU 求解各视角尺度/偏移，消除 `MonocularEstimator::Estimate` 中间 `cudaStreamSynchronize` + D2H/H2D 往返；`EncodeMogeSsiMaps` 沿 readout 轴预计算旋转 LUT；移除裁剪读取时多余全图 `.clone()`。
  6. `src/geometry/photometric.cpp`, `static_masks.cpp`, `src/io/crop.h/.cpp`, `colmap.cpp`：`BuildPhotometricTracks` 改为 15 m 空间网格索引；`static_masks.json` 直接输出 `camera_nonzero_extents` 供裁剪窗口 `O(1)` 读取；`ExportNormalizedJpeg` 按镜头预构建 `rd^2` 索引 LUT 替代逐像素 `std::sqrt`；`RecolorPlyDiffuse` 移入初始化后台线程与 `ExportSupervision` 并行；`CheckBundle` 按图像 `ParallelFor` 并行校验。
- **验证命令与状态**：
  - 编译：`.\tools\windows\build.ps1`（Ninja Release，`/W4` 零错误、无新增警告）。
  - 实景全流程 + 回读检查：`.\run.ps1 run --input input\小场景 --debug --work work\小场景-opt28.work --output work\小场景-opt28; .\run.ps1 check --output work\小场景-opt28`（均 exit 0，`check` `passed: true`，`296/296` 已注册）。
- **核心对比（同卡 RTX 5070 Ti，`input/小场景` 296 张）**：

| 指标 / 阶段 | 基线 (`work/小场景`) | 优化后 (`work/小场景-opt28`) | 变化 |
| --- | :---: | :---: | :---: |
| 全流程 `state.stages` / 总计 | 无 `.work` 记录 | `312.75 s` / **`312.87 s`** | — |
| `masks` 总耗时 (`decode` + `preprocess` / GPU) | `71.46 s` (`23.70 + 13.42` / `69.79 s`) | `68.44 s` (`10.33 + 5.75` / `67.33 s`) | `decode+pre` **-56.7%**（已完全受限于 SAM3 FP16 GPU） |
| `features` / `matches` | `19.30 s` / `27.77 s` | `18.63 s` / `26.79 s` | `-3.5%` / `-3.5%` |
| **`sfm` 总耗时** (`filter` / `opts`) | `94.95 s` (`8.34 s` / `60.47 s`) | **`43.56 s`** (`0.30 s` / `29.28 s`) | **`sfm` 总计 -54.1%**（`filter` **-96.4%**，`opts` **-51.6%**） |
| `align` (`plane_med` / `p90`) | `—` (`6.01 mm` / `21.76 mm`) | `17.67 s` (`5.76 mm` / `21.30 mm`) | 精度保持甚至略优 |
| `shutter` (`val_after`) | `24.07 s` (`0.9530`) | `23.46 s` (`0.9343`) | 持平，验证误差略降 |
| `cleanup` (`las_sample` 读取 / 耗时) | `0.458 s` / `4.55 s` (`plane_after 3.96 mm`) | `0.019 s` / **`3.24 s`** (`plane_after 3.72 mm`) | `sample_seconds` **-95.9%**，`las_sample.bin` (`33.6 MiB`) 生效 |
| `export`（总计 / 裁剪窗口 / 校验回读） | `static_masks 26.82 s` + `sup 70.25 s` | `109.29 s` (`crop 0.054 s`, `readback 1.69 s`) | `RecolorPlyDiffuse`（`724,465/846,533 = 85.58%`）完全隐藏进 `70.31 s` `supervision` GPU 并行窗口 |
| 重建与导出质量 (`pts` / `reproj_med` / `p90`) | `123,316` / `0.7279` / `1.7682` | `122,659` / `0.7284` / `1.7657` | 重投影精度一致，`depth_px=208,505,899`（基线 `208,683,919`） |

- **结论与未验证项**：
  1. `sfm` 与前端解码/几何准备等 CPU+BA 瓶颈已大幅压缩（`sfm` 缩短 `-51.39 s` / `-54.1%`，`masks` 解码+预处理缩短 `-21.04 s` / `-56.7%`，`RecolorPlyDiffuse` 彻底并行掩盖），端到端剩余绝对主导耗时已清晰集中到两大 TensorRT GPU 推理引擎：**SAM3**（`67.33 s`）与 **MoGe-2**（`60.41 s`），适合作为下一波（Wave 2）优化目标（如 SAM3 BF16/FMHA、MoGe-2 分辨率与标定输入/LAS 法线协同）。
  2. **未验证项**：`小场景` 未触发 Ceres CUDA 混合精度失败，因此 `mixed_precision_fallback` / `cuda_fallback_iterative` 仅完成编译链接验证，未在极端病态场景中实测触发；未在 `展厅` / `南非展会` 等更大场景回归；未对 `work/小场景-opt28` 重跑下游 LichtFeld Studio 3DGS 训练对比渲染指标。

---

## 2026-11-28：第二批（Wave 2）TensorRT GPU 推理引擎优化（`小场景-wave2`）

- **实验目的**：攻克 Wave 1 后端到端占主导的两大 GPU 推理耗时（SAM3 `64.97 s` + MoGe-2 `55.83 s`），在独立引擎包 `work/models-wave2`（不覆盖只读 `models/`）上验证精度与端到端实测收益。
- **技术路径与关键消融发现**：
  1. **SAM3 (`grounding`)**：实测纯 BF16 与无约束 FP16 都会触发 TensorRT 10.13 Myelin 数值精度退化（`score_max = 0.928–0.971`、`mask_iou_min = 0.0`），单层消融锁定问题来自 **28 个窗口块**（`window=24`、`B=9, L=576`）和 **31 个带 `-inf` 掩码的交叉/解码 Softmax 链**，而 **10 个重型 5184-token 全局自注意力**（4 层全局 `trunk.{7,15,23,31}` + 6 层 `encoder.self_attn`）在纯 FP16 下完全稳定。改用 `PlainSelfAttention` / 预缩放 4D SDPA 取消 648 行分块并仅放开这 10 个全局自注意力融合 TensorRT FP16 `_gemm_mha_v2` FMHA，其余 59 个 Softmax 链保持 FP32。
  2. **MoGe-2 (`geometry`)**：由 `644×644`（`2116` tokens）切换至官方建议区间中的 `560×560`（`40×40 = 1600` tokens），保持 FP16 与 `B = 1..8`（`opt=7`）动态批。
- **验证命令与状态**：
  - 引擎构建与校验：`.\tools\windows\prepare-models.ps1 -Models work\models-wave2 -OnnxFrom models` + `.\run.ps1 check-models --models work\models-wave2 --image input\小场景\Image\2433-514856-623_00039-R.JPG`（均 exit 0，`check-models` `passed: true`）。
  - 实景全流程 + 回读检查：`.\run.ps1 run --input input\小场景 --models work\models-wave2 --debug --work work\小场景-wave2.work --output work\小场景-wave2; .\run.ps1 check --output work\小场景-wave2`（均 exit 0，`check` `passed: true`，`296/296` 已注册）。
- **核心对比（同卡 RTX 5070 Ti，`input/小场景` 296 张）**：

| 指标 / 阶段 | Wave 1 (`work/小场景-opt28`) | Wave 2 (`work/小场景-wave2`) | 相对 Wave 1 变化 |
| --- | :---: | :---: | :---: |
| **`grounding` 单帧延迟 / 运行显存** | `244.24 ms` / `1,743.9 MB` | **`124.50 ms`** / `1,794.4 MB` | **-49.0%**（PyTorch 参考 `IoU >= 0.9982`） |
| **`masks` 阶段总耗时 / TRT GPU 耗时** | `68.53 s` / `64.97 s` | **`38.87 s`** / **`36.14 s`** | **`-29.66 s`（-43.3%）** / `-44.4%` |
| `masks` 检测统计 & 296 图掩码一致性 | `persons=540, shadows=95, skies=132` | `persons=539, shadows=95, skies=131` | 像素一致率 **`99.934%`**，零掩码 IoU **均值 `0.9979` / 中位 `1.0000`** |
| **`geometry` (`moge_estimate` / `TRT GPU`)** | `60.41 s` / `55.83 s` | **`46.03 s`** / **`42.30 s`** | **`-14.38 s`（-23.8%）** / `-24.2%` |
| `export` 总耗时 (`sup_total` / `depth_px`) | `109.29 s` (`70.30 s` / `208,505,899`) | **`94.32 s`** (`55.86 s` / `208,444,607`) | **`-14.97 s`（-13.7%）** |
| 60 图采样监督对比（米制深度 / 法向） | 基线 (`644×644`) | `560×560` | 深度相对差中位 **`0.228%`** (`p90 2.04%`)；法向角差中位 **`1.266°`** (`p90 6.48°`) |
| 重建与配准质量 (`pts` / `reproj_med` / `p90`) | `122,659` / `0.7283` / `1.7658` | `123,528` / `0.7264` / `1.7687` | 精度等价 |
| **全流程 `state.stages` / `run` 总耗时** | `312.75 s` / `312.87 s` | **`271.63 s` / `271.75 s`** | **`-41.12 s`（-13.1%）**（相对 Wave 1 前 `~368 s` 累计约 `-96 s`） |

- **下游 LichtFeld Studio 3DGS 闭环验证**（同卡 RTX 5070 Ti，基于 `work/小场景-wave2` 运行 `20,000` 步 `--headless --eval --perf-bench`，输出保留于 `work/小场景-lfs-wave2`，对比 `work/小场景-lfs-planA`）：

| 组别 (`小场景`, 259 训 / 37 测, 20k) | 锚点 / 卷帘 | 总耗时 / 稳态 (`#GS`) | 峰值显存 | `PSNR` / `Aligned` | `SSIM` / `Aligned` | `LPIPS` / `Aligned` | `Normal (°)` ↓ | `Depth AbsRel` ↓ | `Bias_corr (R,G,B)` | `00039-L` / `00163-R` / `00175-L` PSNR |
| --- | :---: | :---: | ---: | :---: | :---: | :---: | ---: | ---: | :---: | :---: |
| 基线 (`小场景-lfs-planA`, `644×644`) | **`259/259` 米制** / **`37/37`** | `449.1 s` / `22.28 ms/it` (`2,063,260`) | `5,928.8 MiB` | `23.2147` / `24.0580` | `0.7862` / `0.8032` | `0.2965` / `0.2934` | `14.6517°` | **`0.0097`** | `(-0.0022,-0.0029,-0.0036)` | `21.00` / `19.74` / `25.31` |
| **本次 (`小场景-lfs-wave2`, `560×560` + FMHA)** | **`259/259` 米制** / **`37/37`** | **`434.8 s`** / **`21.60 ms/it`** (`2,064,355`) | `6,024.8 MiB` | `23.1319` / `23.8867` | **`0.7874`** / `0.8025` | **`0.2963`** / `0.2934` | **`14.6340°`** | `0.0107` | `(-0.0030,-0.0035,-0.0039)` | `20.96` / **`20.18`** / `25.10` |

- **结论与未验证项**：
  1. SAM3 10 层全局 FMHA + MoGe-2 `560×560` 在几乎零精度损失（掩码中位 IoU `1.0000`、米制深度差中位 `0.228%`、法向差中位 `1.266°`）下把整套 296 张实景预处理压进 **`271.75 s`**（4 分 32 秒），GPU 推理时间从 `120.80 s` 降到 `78.44 s`。
  2. 下游 LichtFeld Studio 3DGS 全量 20k 闭环训练一次跑通且零报错：`259/259` 精确米制锚点与 `37/37` 卷帘相机全部生效，`eval_step_20000` 导出 `37` 张评测 PNG；法线角略优（`14.6340°` vs `14.6517°`）、裸 `SSIM` (`0.7874`) 与 `LPIPS` (`0.2963`) 持平略优，`PSNR` 微差 `-0.08 dB`（难点视角 `00163-R` 升至 `20.18 dB`），`Depth AbsRel` 微差 `+0.0010`，训练总耗时 `434.8 s`（稳态 `21.60 ms/it`）。
  3. **未验证项**：默认 `models/` 已替换为验证通过的 `work/models-wave2` 引擎包；尚未在 `展厅`/`南非展会` 等更大场景做 Wave 1+2 预处理及下游训练回归。

---

## 2026-11-29：MoGe-2 消费校准交付图 + LAS 切平面法向 GPU 投影与稳健融合（`小场景-supv2`）

- **实验目的**：针对 Wave 2 后影响 3DGS 几何法向与暗角/走廊白墙质量的两项监督短板进行升级：
  1. **MoGe-2 改吃去暗角 + 匀光校准交付图**：此前 [supervision.cpp](../src/geometry/supervision.cpp) 直接解码未校准原始鱼眼图送入 MoGe-2，而前序导出已经把 3 通道去暗角、白平衡、有界匀光及软拐点压缩后的校准图写至 `images/`；直接读取交付图（避免重复裁剪，并记 `photo_input = "delivered_images"`）可改善暗角边缘、背光墙面及暗走廊的局部对比度与单目预测稳定性。
  2. **LAS 平面法向 GPU 投影与 MoGe-2 法向稳健融合**：`LasSurfelCache` 已在单遍解析中算出千万级 LAS 切平面法向，但此前仅保留了最近射线深度；新增 `(float_depth << 32) | normal_code` 64 位原子最小联合投影，并在局部共面且稠密的平面区域将平滑 LAS 面元法向稳健加权融合进 MoGe-2 法向（`normal_alignment = "las_surfel_robust_v1"`），同时保持边缘/植被/玻璃/稀疏区原生 MoGe-2 法向细节。
- **代码改动**：
  - [supervision_kernels.h](../src/geometry/supervision_kernels.h) / [supervision_kernels.cu](../src/geometry/supervision_kernels.cu)：参数化 `ProjectNearestSurfels<WithNormals>`，新增 `ProjectNearestWithNormals` 与 `ResolveNearestWithNormals`，将满足 `point.normal != 0 && point.radius > 0` 且非掠射（`den <= -0.15`）的读出线相机系八面体编码法向与最近射线深度打包原子求小，并允许较近非平面前景点（`ncode = 0`）干净遮挡背景法向。
  - [supervision.cpp](../src/geometry/supervision.cpp)：将 `las_depths.u16` 临时缓存升级为 `las_proj.bin`（单遍投影 16 位毫米深度 + 32 位法向编码），MoGe-2 输入改从 `output/images/` 读取已交付图像，并在 `supervision.json` 请求与结果中新增 `normal_alignment` 与 `photo_input` 字段。
  - [monocular.h](../src/geometry/monocular.h) / [monocular.cpp](../src/geometry/monocular.cpp)：在 `EncodeMogeSsiMaps`（[ApplyBilateralLasRefinement] 之后）新增 `FuseLasNormals`：仅采纳经过 5×5 抑遮挡清洗且 `d < 30 m`、深度一致 `|log(d_las / d_moge)| < 0.16`、5×5 局部共面检验（`n_in > 12`、`plane_tol = max(0.025, 0.008*d)`、角离散度 `disp < 12°`、中心一致性 `< 12°`）、非掠射且法向夹角 `< 55°` 的像素，以 `0.85` 上限平滑权重融合（统计写入 `las_normal_fusion`）。
  - [supervision.md](supervision.md)、[output.md](output.md)、[cache.md](cache.md)：同步更新监督导出流程与字段契约。
- **验证命令与状态**（均退出码 `0`，不覆盖原有 `work/小场景-wave2` 与 `work/小场景-lfs-wave2`）：
  - 编译：`.\tools\windows\build.ps1`（Ninja Release，`/W4` 0 错误、0 新增警告）。
  - 独立导出与回读：`.\run.ps1 export --work work\小场景-wave2.work --output work\小场景-supv2 --supervision-models models; .\run.ps1 check --output work\小场景-supv2`（`passed: true`，`296/296` 注册，`.las_scratch` 无残留）。
  - 下游 20k 3DGS 训练：`LichtFeld-Studio.exe --config work\小场景-supv2\trainer.json -d work\小场景-supv2 -o work\小场景-lfs-supv2 --headless --eval --perf-bench`（加载 `259/259` 精确米制深度锚点、`normal_loss_space = camera-opencv` 与 `37/37` 卷帘相机，无异常退出）。
- **监督阶段与多视角一致性对照**（`work/小场景-wave2` vs `work/小场景-supv2`，296 图）：

| 监督诊断指标 | 基线 (`小场景-wave2`) | 本次 (`小场景-supv2`) | 变化 |
| --- | :---: | :---: | :---: |
| `las_project_seconds` / 监督总耗时 | `6.57 s` / `55.86 s` | `6.92 s` / `57.88 s` | `+0.35 s` / `+2.02 s` |
| LAS 深度绝对误差 `p10 / p50 / p90 / mean` (cm) | `0.402 / 1.218 / 4.192 / 1.855` | `0.396 / 1.242 / 4.190 / 1.839` | 基本持平（均值 `-0.016 cm`） |
| LAS 法向融合覆盖率 (`fused / depth_px`, 全图 / p10 / p50 / p90) | — | **`64.71%`** (`39.9% / 61.5% / 89.7%`) | 均值权重 `p50 = 0.798` |
| 融合前/后相对 LAS 法向夹角 `p50 / p90` (°) | — | 前 `3.67° / 11.84°` → 后 `0.58°` | 稳健收敛 |
| **独立 SfM 共视点世界法向对夹角** (`3,919` 点 / `64,092` 对，`p25 / p50 / p75 / p90`) | `3.02° / 6.46° / 15.55° / 29.61°` | **`0.82° / 4.33° / 14.19° / 29.19°`** | **中位降 `33.0%`（`-2.13°`），`p25` 压至 `0.82°`** |

- **下游 LichtFeld Studio 20k 3DGS 全量对照**（同卡 RTX 5070 Ti，`259` 训 / `37` 留出，`eval_all = false`）：

| 组别 (`小场景`, 20k) | 总耗时 / 稳态 (`#GS`) | `PSNR` / `Aligned` | `SSIM` / `Aligned` | `LPIPS` / `Aligned` | `Normal (°)` ↓ | `Depth AbsRel` ↓ | `Bias_corr (R,G,B)` | `00039-L` / `00163-R` / `00175-L` PSNR |
| --- | :---: | :---: | :---: | :---: | ---: | ---: | :---: | :---: |
| 基线 (`小场景-lfs-wave2`) | `434.8 s` / `21.60 ms/it` (`2,064,355`) | `23.1319` / `23.8867` | `0.7874` / `0.8025` | `0.2963` / `0.2934` | `14.6340°` | `0.0107` | `(-0.0030,-0.0035,-0.0039)` | `20.96` / **`20.18`** / `25.10` |
| **本次 (`小场景-lfs-supv2`)** | `445.0 s` / `22.05 ms/it` (`2,066,437`) | **`23.2001`** / **`23.9553`** | **`0.7885`** / **`0.8037`** | **`0.2960`** / **`0.2931`** | **`13.9552°`** | **`0.0098`** | **`(-0.0025,-0.0031,-0.0036)`** | **`21.03`** / `20.17` / **`25.20`** |
| **相对变化（37 视角胜率）** | `+10.2 s` (`+2,082`) | **`+0.068 dB`** (`19/37`) / **`+0.069 dB`** (`21/37`) | **`+0.0011`** (`23/37`) / **`+0.0012`** (`21/37`) | **`-0.0004`** (`25/37`) / **`-0.0003`** (`24/37`) | **`-0.679°`** | **`-0.0009`** (`-8.6%`) | 全通道微降 | 暗走廊 `00151-L` **`+2.13 dB`**、`00155-R` `+0.46 dB`、`00167-L` `+0.39 dB` |

- **结论与未验证项**：
  - 确立保留为主线默认：仅增加 `2.0 s` 导出时间，显著提升了监督法向的多视角一致性（共视点世界法向中位夹角 `6.46° -> 4.33°`），并带动下游 20k 3DGS 全项几何与渲染指标全面超越 `wave2` 基线（`Normal` `-0.68°` 至 `13.955°`，`Depth AbsRel` `-8.6%` 至 `0.0098`，`PSNR/Aligned PSNR` `+0.068 dB`，`SSIM/LPIPS` 同步改善，且暗走廊与白墙视角收益突出）。
  - **未验证项**：尚未在 `展厅` / `南非展会` 等更大场景回归验证 `supv2` 覆盖率与下游训练表现；尚未对无光度校准（`--no-static-masks`）旁路下的 `delivered_images` 读取做实景导出回归。

---

## 2026-11-29：室外强重复结构大场景导航入系、碗状弯曲与 LAS 远景拟合点修复（`电力`）

- **故障现象**：`work/电力.work`（`740` 幅异步双鱼眼，室外变电站 `338 m × 162 m × 49 m`，轨迹总长 `1,116 m`，`8,070 万`点 LAS）在 `align` 阶段报错退出：`LAS alignment rejected: ["Stable surface support fraction below minimum"]`（支持率约 `22.0% < 25%`），且前置 `sfm` 仅注册 `654 / 740` 幅、`navigation_frame.used = false`。
- **根因链路定位**：
  1. **重复结构错配叠加 `to_navigation()` 死锁（[reconstruction.cpp](../src/sfm/reconstruction.cpp)）**：变电站设备每隔 `13–14 m` 周期性重复，候选配对中 `> 10 m` 占 `37.3%`；同方向过道跨 `13 m` 假回环与真实运动的相对旋转及平移方向一致，直接通过两视图验证。种子 `(122, 151)` 起步于直线过道（横向展开 `< 0.3 m`）未切入导航系，等拐弯满足展开度时错位离群图已超过 `10%`，永久卡死 `to_navigation(false)`；最终 `176 / 654` 幅（`26.9%`）错位 `13–26 m`，剩余 `478` 幅在 `338 m` 跨度上累积 `±0.25–0.40 m` 纯视觉弯曲，导致停滞兜底 `to_navigation(true)` 内点仅 `32.9% < 50%` 亦失败。
  2. **导航先验 `2σ` Huber 过窄引发大场景垂直碗状弯曲（[optimization.cpp](../src/sfm/optimization.cpp)）**：在仅启用 IMU 锚定入系后的中间对照 `work/电力-navfix.work` 中，`13–26 m` 错位完全消除（`< 0.5 m` 内点率 `67.6% -> 99.7%`），但因 `Position`（`σ = 0.03 m`）复用了重投影 `HuberLoss(2.0)`（`6 cm` 即线性截断、失去二阶刚度），`338 m` 跨度上仍被像素重投影拉出 `0.88°` 倾角与 `±0.35 m` 二次碗状弯曲（去除二次弯曲后 `dz` 中位仅 `2.7 cm`），使边缘约 `98` 幅图偏出 `0.25 m` 门限漏注册并造成终局混合精度 `cusolverDnSpotrf` 非正定失败。
  3. **室外远景高空构架点稀释 `align` 平面支持率（[alignment.cpp](../src/alignment/alignment.cpp)）**：`Align()` 原将包络盒内全部 `track >= 4` 点计入拟合分母，变电站中有 `47.4%` 的点距最近相机超过 `20 m`（P90 `70.6 m`、最远 `2,060 m`），多为无稳定 LAS 平面的高空铁塔/细构架（有效平面率仅 `1.4%–5.7%`），将近中景（`<= 20 m`，`小场景` 占 `99.7%`）的有效平面支持率腰斩至 `21.3%`。
- **代码改动**：
  - [reconstruction.cpp](../src/sfm/reconstruction.cpp)：新增 `FitImuAnchoredSimilarity`，在尚未满足 7-DOF 横向展开（含基线 `>= 1.2 m` 的 2 图种子与直线走廊）且手眼 IMU 外参通过时，锁定 3-DOF 世界旋转并在 `<= 8°` 基线方向一致性自检下求解 4-DOF 尺度与平移切入导航系（后续增长每满 8 帧补刷导航系 IMU 视轴）；增长期满 24 幅仍未入系时即允许多数内点转换，避免无 IMU 场景拖延至大尺度漂移。
  - [optimization.cpp](../src/sfm/optimization.cpp)：将 `Position` 先验改为专用 `HuberLoss(NavigationGate / NavigationSigma)`，在 `0.25 m` 合法导航门限内保持完整二次刚度。
  - [alignment.cpp](../src/alignment/alignment.cpp)：`Align()` 拟合与平面验收筛选近中景且深度精度受控的点（`min_range <= 20 m` 且 `scale * FixedCameraPositionSigma <= limits.p90_m`，不足 100 点时回退全量），并在对齐拒绝报错中附带支持率与平面残差统计。
  - [reconstruction.md](reconstruction.md)：同步更新导航入系、位置先验与 `align` 拟合选点说明。
- **实景验证**（`.\tools\windows\build.ps1` Ninja Release `/W4` 0 错误 0 新增警告；复用 `work/电力.work` 前端缓存，于独立目录 `work/电力-navfix2.work` 跑完 `sfm -> export` 并保留交付于 `work/电力-navfix2`）：

| 指标 (`电力` 740 图室外变电站) | 修复前 (`work/电力.work`) | 仅 IMU 入系 (`work/电力-navfix.work`) | 完整修复 (`work/电力-navfix2`) |
| --- | :---: | :---: | :---: |
| `sfm.navigation_frame` | `used=false` | `used=true` (`imu_anchored`, 2 图) | **`used=true` (`imu_anchored`, 2 图)** |
| SfM 注册 / `sfm` 耗时 | `654 / 740`（`176` 幅错位 `13–26 m`）/ `141.98 s` | `642 / 740`（0 幅错位，但 `dz ±0.35 m` 弯曲）/ `151.16 s` | **`690 / 740` / `120.05 s`** |
| `align` 拟合点 / 稳定平面支持率 | `~21,023` / `~22.0%`（**拒绝**） | `20,913` / `21.28%`（**拒绝**） | **`12,321` / `40.47%`**（`101` 块，**通过**） |
| `align` 点到面 `med / p90` / `joint.used` | — | `80.99 / 262.65 mm`（拒绝） | **`30.92 / 110.82 mm` / `true`** |
| `align` `las_surface_check` 最低命中 / 剔除 | — | — | `53.81%`（`690/690`）/ `0` |
| 导航位置残差 `med / p90` | `332.7 / 13,674 mm`（全局相似） | `187.8 / 399.7 mm`（碗状弯曲） | **`61.7 / 86.2 mm`** |
| 卷帘 `used` / `readout_s` / `time_offset` | — | — | **`true` / `[+0.03580, -0.03558] s` / `+5.5 ms`** |
| 卷帘 IMU 视轴 (`L/R`) / 解释率 (`L/R`) | — | — | **`0.191° / 0.180°` / `74.4% / 79.6%`** |
| `polish` 重关联 LAS 平面 `med / p90` | — | — | **`6.83 / 29.80 mm`**（`16` 步零失败收敛） |
| `rig_rescue` / 最终注册 / `check` | 失败 | 失败 | **`45/46` 救回 → `735 / 740`（`99.3%`），`passed: true`** |
| 交付点数 / 观测 / 重投影 `med / p90` | — | — | `223,194` / `642,516` / **`0.7688 / 2.1236 px`** |

- **室内回归验证（`work/小场景` vs `work/小场景-wave2`，`296/296` 全流程 + `check` `passed: true`）**：`sfm.navigation_frame` 于 `4` 幅图通过 `imu_anchored` 切入，`sfm` 耗时 `44.22 s -> 40.25 s`（全部 BA `converged=true`）；`align` 平面支持率 `80.3% -> 81.5%`、点到面 `6.27/23.82 mm -> 6.22/20.08 mm`、`joint=true`；`shutter` 保持 `used=true`、`readout_s=[-41.90, +38.06] ms`、`polish` 重关联平面 `3.83/14.71 mm -> 3.77/13.89 mm`（`15` 步收敛）；交付重投影 `0.7265/1.7687 px -> 0.7256/1.7637 px`、`tracks>=3` `58,002 -> 58,418`，全项持平略优无退化。
- **结论与未验证项**：
  - 确立为主线默认：三个独立叠加缺陷协同修复后，室外 `338 m` 强重复变电站场景从 `align` 拒绝恢复至 `735 / 740`（`99.3%`）通过 `check`，LAS 重关联平面精度达 `6.83 mm` 中位误差，MoGe-2 SSI 监督（`268,601,631` 有效像素）与 `trainer.json`（`33,000` 步、`max_cap = 5,100,000`）全部完整交付；室内 `小场景` 完整回归亦全面持平略优。
  - **未验证项**：尚未对 `展厅` / `南非展会` 复跑回归，亦未用 `work/电力-navfix2` 跑下游 3DGS 训练评测；`电力` 剩余 `5` 幅未注册图（`00238-R/L`、`00239-R/L`、`00306-R`）因双侧同时未注册或缺乏共视支撑未由 `rig_rescue` 补回。

## 2026-11-29：室外天空分离（MoGe-2 + SAM3 掩码融合）与自动 ROI（`cropbox`）端到端落地

- **已淘汰路线摘要（`roi.json` 废弃，`SkyCubemap` 已回退）**：
  - 原基于独立 `roi.json` 的旧版 ROI 方案已移除（`f782e87`），改为由 LAS 点云自动拟合并直接写入 `<output>/trainer.json` 顶层 `"cropbox"`。
  - 曾在 `LichtFeld-Studio` 验证 `SkyCubemap`（`[6, 3, 64, 64]` 可微 HDR 天空盒 + 边界衰减惩罚）以同时保留天空与前景：在 `小场景` 20k 上对比 `segbase`，`skybox-v3` 达到 `Mask PSNR 23.8794`（`vs 23.4344`）；但在强晴空、云纹、太阳耀斑与细构架的室外大场景 `电力`（33k，`work/电力-lfs-skyv4`）实测中，低频 `64×64` cubemap 无法拟合高动态晴空渐变（`mae_sky = 50.47`），`eval_fg_only` 仍在构架与太阳附近长出半透明灰白/灰紫云团及高压线白光晕，故已完整回退 `LichtFeld-Studio` 中的 `SkyCubemap` 实验代码，确立纯前景剥离主线。

### `moge-seg` 纯前景剥离对照与主线固化（`MoGe-2 + SAM3` 融合掩码 + `bg_mode: "random"` + `segment_and_ignore` `1.0`）

- **实验目的与配置**：围绕“干净前景 3DGS”目标，对 `work/电力` 掩码（735 图）分析表明 SAM3 在太阳强光、钢构架镂空与铁丝网方格中存在 `10%–26%` 漏标天空（MoGe-2 `depth == 0`）；将 `MoGe-2` 无效且高于地平线（`ray_world.z > -0.02`，避开 `0` 忽略边界）的区域从 `255` 补标为 `128`（共提升 `3.87%` 像素，`work/电力-skyv4`），恢复 `bg_mode: "random"`、`mask_mode: "segment_and_ignore"`、`mask_opacity_penalty_weight: 1.0`（配置为 `work/电力-skyv4/trainer-moge-seg.json`，输出保留于 `work/电力-lfs-moge-seg`），在 33,000 步、92 个留出验证视角上对比原 `work/电力-lfs`（18,933 步无留出）与 `work/电力-lfs-skyv4`：

| 指标（92 留出验证视角） | 原 `work/电力-lfs`（`18,933` 步，未留出，仅参考） | `work/电力-lfs-skyv4`（已回退 `skybox` / `eval_fg_only`） | `work/电力-lfs-moge-seg`（`random` + `seg 1.0`，纯黑背景） |
|---|---|---|---|
| 训练耗时 / 稳态单步 / 峰值显存 | — | `1242.210 s` / `37.37 ms/it` / `8294.8 MiB` | **`1204.597 s`** / `36.21 ms/it` / `8326.8 MiB` |
| `Mask (255)` PSNR / SSIM / LPIPS | `17.8622` / `0.4678` / `0.4608` | `16.4481 → 16.0549` / `0.3905` / `0.4757` | `15.3608` / `0.3854` / `0.4924`（逐图胜 `10/92`） |
| `Aligned` PSNR / SSIM / LPIPS | `18.1875` / `0.4831` / `0.4600` | `16.8195 → 16.4142` / `0.4124` / `0.4706` | `15.6390` / `0.4082` / `0.4873` |
| 内部纯粹前景 `255` PSNR（距 `128` `>8 px` 且距 `0` `>12 px`，`56.34M px`） | — | `16.2926 dB` | **`16.5065 dB`**（**`+0.2139 dB`**） |
| `0`-忽略区邻域 `255` PSNR（距 `0` `<=12 px`，`5.34M px`） | — | `16.0407 dB` | **`16.5899 dB`**（**`+0.5492 dB`**） |
| 天空贴边 `255` PSNR（距 `128` `<=8 px`，`10.13M px`） | — | **`12.9321 dB`** | `9.2842 dB`（`-3.6478 dB`，受纯黑背景方差影响） |
| `Normal angle` / `Depth AbsRel` | `18.4127°` / `0.0828` | `21.5067°` / `0.0788` | `23.9660°` / `0.0936` |
| `128` 天空残留均值 / `>15` / `>30` / `>50 RGB`（纯黑背景） | — | — | **`7.13`** / **`8.79%`** / **`6.66%`** / **`5.07%`** |

- **实景目视结论与 C++ 主线落地**：
  1. `128` 天空区在纯黑背景下 `mean_max_rgb = 7.13`、`>30 RGB` 仅 `6.66%`，开阔天空（`00088-R`、`00127-L`、`00242-R`、`00306-R`）残留的太阳白/灰云团、空中紫灰云团及高压线白/蓝光晕已基本**彻底清除**，内部纯粹前景（`+0.21 dB`）与 `0`-忽略邻域（`+0.55 dB`）反超 `skyv4_fg`。
  2. 已在 `GeosunPre`（[monocular.cpp](../src/geometry/monocular.cpp)、[supervision.cpp](../src/geometry/supervision.cpp)、[colmap.cpp](../src/io/colmap.cpp)）固化 `FuseMogeSkyMask`：仅在 `sky.kept == true` 的室外场景导出时启用，在 `points3D.ply` 消费完原掩码后将 MoGe-2 无效区（`w_sum == 0`、无 LAS 命中、`ray_world.z > -0.02`、避开 `0`-忽略 2 px 膨胀带）补标 `255 -> 128` 并记录 `moge_sky_fusion`；在 `work/小场景-skybase.work` 独立导出至 `work/小场景-mogesky-verify` 并通过 `run.ps1 check`（`passed: true`，`296/296`）。

### 自动 ROI 端到端落地与 `电力-lfs-moge-roi` 33,000 步实景对比（`cropbox` + `crop_to_cropbox`）

- **端到端管线改造**：
  - `LichtFeld-Studio`：补齐 JSON 顶层 `"cropbox"` / `"cropbox_rotation"` 读取校验与 CLI 覆盖优先级（[parameters.cpp](../../LichtFeld-Studio/src/core/parameters.cpp)、[argument_parser.cpp](../../LichtFeld-Studio/src/core/argument_parser.cpp)），在 [training_setup.cpp](../../LichtFeld-Studio/src/training/training_setup.cpp) `applyTrainingCropBox` 保留 GUI 手工框，并将 `fitCropBoxToParent` 的分位拟合从 `p1–p99` 改进为 `p0.1–p99.9`（`n >= 1000`）并入相机包络与 `2%`（`[1, 6] m`）自适应外扩（`171 / 171` GTest 通过）。
  - `GeosunPre`：将 `MaxVisualRangeM` 从 `250 m` 收紧至 **`60 m`**，在 [las.cpp](../src/io/las.cpp) 自动拟合 `[p0.1, p99.9] ∪ 全部已注册相机` + XY `6 m` / Z `[-2, +6] m` 水平 OBB 写入 `initialization.roi_cropbox` 与 `<output>/trainer.json`，并在 [trainer.json](../configs/trainer.json) 默认写入 `crop_to_cropbox: true`、`cropbox_growth_inside: 0.95`、`cropbox_loss_weight: 0.05`、`cropbox_lr_scale: 0.1`。`work/小场景-skybase.work` 导出至 `work/小场景-roi-verify` 与独立 `check` 均通过（`max_visual_range_m = 60.0`、`cameras_inside = 296/296`）。
- **`work/电力-lfs-moge-roi` 33,000 步实测（仅通过 `work/电力-skyv4/trainer-moge-roi.json` 传入 `"cropbox": [-244, -121, -2, 94, 16, 25]`，无任何 `--cropbox` CLI 参数）**：

| 指标（92 留出验证视角） | `work/电力-lfs-moge-seg`（无 ROI） | `work/电力-lfs-moge-roi` 裁剪前（`5.10M`） | `work/电力-lfs-moge-roi` 裁剪后（**`5,046,357` 高斯**） |
|---|---|---|---|
| 训练耗时 / 稳态单步 / 峰值显存 | `1204.597 s` / `36.21 ms/it` / `8326.8 MiB` | `1210.065 s` / `36.36 ms/it` / `8294.8 MiB` | — |
| `Mask (255)` PSNR / SSIM / LPIPS | `15.3608` / `0.3854` / `0.4924` | **`15.6757`** / **`0.3879`** / **`0.4865`**（胜 `85/92`） | `15.3680` / `0.3827` / `0.4915`（胜 `52/92`） |
| `Aligned` PSNR / SSIM / LPIPS | `15.6390` / `0.4082` / `0.4873` | **`15.9751`** / **`0.4110`** / **`0.4813`**（中位 `0.580 px`） | `15.6356` / `0.4051` / `0.4864`（中位 `0.601 px`） |
| 内部纯粹前景 `255` PSNR（`56.34M px`） | **`16.5065 dB`** | — | `16.3988 dB`（`-0.1076 dB`） |
| 天空贴边 `255` PSNR（`<=8 px`，`10.13M px`） | `9.2842 dB` | — | **`9.5687 dB`**（**`+0.2845 dB`**） |
| `0`-忽略区邻域 `255` PSNR（`<=12 px`，`5.34M px`） | `16.5899 dB` | — | **`16.5918 dB`**（`+0.0019 dB`） |
| `Normal angle` / `Depth AbsRel` | `23.9660°` / `0.0936` | `24.0306°` / `0.1056` | `23.9795°` / `0.1057` |
| `128` 天空残留均值 / `>15` / `>30` / `>50 RGB` | **`7.13`** / **`8.79%`** / **`6.66%`** / **`5.07%`** | — | `10.40` / `14.87%` / `10.55%` / `7.03%` |

- **关键观察与取舍结论**：
  1. **盒外远景彻底清零**：训练结束 `crop_to_cropbox` 自动裁掉 **`53,643`** 个盒外远景高斯（`5,100,000 → 5,046,357`），`Unmasked PSNR` 从 `7.4029` 升至 `7.5313`（裁剪前 `7.6386`），且贴边构架/电线保活改善（`00127-L` 构架更饱满、`Sky-edge 255` `+0.28 dB`）。
  2. **已知副效应与后续可选项**：因变电站围栏外的远方高压铁塔与远景建筑在 `masks/` 中仍标为 `255` 前景，当 `cropbox_growth_inside = 0.95`、`cropbox_loss_weight = 0.05` 限制盒外生长后，MRNF 会将部分细长高斯贴着裁剪盒内壁拉成横向代偿细丝并保留在箱内（`00242-R` 左侧、`00306-R` 顶部、`00031-L` 上沿），抬高侧视 `128` 天空残留统计；当前确立保留为主线默认，若后续需进一步消除内壁代偿丝，可单独对比 `cropbox_loss_weight = 0.0` 或将相机射线出盒且无 LAS 命中的超远景 `255` 置为 `0` 忽略。

---

## 2026-11-29：`电力` 当前主线从零全链路诊断基线（`GeosunPre ddc986b` + `LFS 4c6f2d77a`）

- **实验目的**：对 `input/电力`（`740` 幅异步双鱼眼、`80,703,194` 点 LAS、`1,115 m` 变电站室外闭环；原 `input/电力/ResultOut/3DGS` 系旧版 `2081e6a` 仅注册 `112/740` 图产物）使用当前主线从零重跑完整预处理与下游 3DGS 训练，定量拆解前景重建质量受限的根因。
- **验证命令与保留目录**（均退出码 `0`）：
  - 预处理与回读：`.\run.ps1 run --input "input\电力" --debug --work "work\电力-diag.work" --output "work\电力-diag"`（`813.57 s`）+ `.\run.ps1 check --output "work\电力-diag"`（`passed: true`）。
  - 下游 3DGS 训练评测：`LichtFeld-Studio.exe --config "work\电力-diag\trainer.json" -d "work\电力-diag" -o "work\电力-lfs-diag" --headless --eval --perf-bench`（`33,000` 步，`1187.76 s`，`35.75 ms/it`，峰值显存 `9,342.8 MiB`）。

| 阶段 / 口径 | 关键实测指标 |
| --- | --- |
| 预处理注册 / 几何 (`quality.json`) | **`733 / 740`**（`rig_rescue` 补回 `62/63`），重投影中位 `L 0.773 / R 0.761 px`（P90 `2.10 px`），导航误差中位 `0.0625 m`（P90 `0.0857 m`） |
| 对齐与卷帘 (`result.json`) | `align` 支持率 `39.09%`（点到面 `33.79 / 105.48 mm`），`shutter` `rows` `[+0.03267, -0.03261] s`、`polish` 平面 `6.43 / 28.13 mm`，`cleanup` 未采用（`points=220,674`） |
| 静态掩码与光度 (`static_masks.json`) | `sky.kept = true`（`edge_refined=733`），**操作员误恢复 `17,941,524 px`（`40` 帧，`57 static + 48 static_near_masked`）**；**`photometric.calibrated = false`**（holdout `0.0394 -> 0.0868 EV`，求解曝光跨越 `[-2.17, +4.40] EV`），故未生成 `weights/`、未重着色 PLY、未去暗角/WB/匀光 |
| 监督与自适应配置 (`supervision.json` / `trainer.json`) | `733/733` 米制锚点（`267,819,927` 有效像素），`moge_sky_fusion` 补标 `144.83M px`（`2.48%`）；`PLY` `2.50M` 点（体素原 `10.17M`），`cropbox = [-244.0, -120.5, -2.8, 93.8, 14.4, 23.0]`，`max_cap = 5,100,000`（裁后 **`5,060,526`**） |
| 下游 3DGS 全前景 `Mask (255)` (`92` 留出视角，`eval_step_33000`) | `PSNR 15.7242` / `Aligned 16.0819`（`0.565 px`）、`SSIM 0.3925` / `0.4178`、`LPIPS 0.4727` / `0.4674`、`Normal 23.5030°`、`Depth AbsRel 0.0758`、`92/92` 卷帘 |
| 分区域误差拆解 (`92` 留出视角，`eval_step_33000` 导出图) | 内部纯前景 `255`（`79.87%` px / `57.15%` SE）**`16.383 dB`**；天空贴边 `255`（`<=8 px`，`14.10%` px / **`38.25%` SE**）**`10.596 dB`**；`0`-忽略贴边 `255`（`6.48%` px / `6.85%` SE）`14.686 dB`；无深度监督 `255`（`12.66%` px / **`31.18%` SE**，`57.5%` 属天空 4 px 屏蔽带）**`11.014 dB`**；`128` 天空区 `mean_max_rgb=16.94`、`>30 RGB = 15.30%` |

- **已定位核心根因（按影响排序）**：
  1. **静态掩码漏标设备自遮挡且误恢复 40 帧操作员**：L 镜头左上角挂接的 UGREEN USB 接头与黑线及机壳边缘未被 `grounding` 掩蔽（L 左上象限 **`14.17%`** 区域在 `>=80%` 帧恒为 `255` 并获 `0.3 m` 近景深度），持续向前景投射悬浮黑灰伪影；同时起终点重合/末端驻留（`>=375` 帧跨度 `53–716 s`）触发 `static_masks` 静态人像恢复条件，将 `40` 帧真实操作员（`17.94M px`）由 `0` 改回 `255`。
  2. **SAM3 `shadow` 过杀大片静态地面与碎石**：强日照下围栏/设备投影及碎石区被 `shadow` 阈值 `0.25` 误标为 `0`（`2,347` 检出、`289` 裁剪，如 `00338-L` / `00242-L` / `00129-R` 掩码 `0` 占比 `35%–41%`），叠加 `bg_mode: "random"` 使局部路面/碎石失去监督并长出白雾与模糊空洞。
  3. **光度标定发散回退（`calibrated = false`）连带失效**：`1,115 m` 长闭环室外方向性照明与跨镜头稀疏连接（未引入 EXIF EV 先验）使 `SolveChannelSchur` 曝光估计漂移至 `[-2.17, +4.40] EV`（实际 EXIF 跨度仅 `1.63 EV`）并在 holdout 复核拒用，连带关闭 `weights/` 漫反射权重、去暗角/白平衡/匀光、高光耀斑屏蔽及 PLY 漫反射重着色。
  4. **采集步距过疏（中位 `3.33 m`/帧）与高频透空结构**：正常行走段（`<=374` 帧）同镜头步距中位 `3.33 m`、留出视角前后训练间隔中位 **`6.57 m`**（`PSNR` 均值仅 `15.35 dB`，最差 `00338-L` `10.58 dB`），而末端驻留段（`>=375` 帧，步距 `0.001 m`）达 `20.85 dB`（最高 `22.32 dB`）；近距铁丝网围栏（`1–2 m`）因极大视差与 `rig_rescue` 段（如 `00332..00349-R` 连续 18 帧依赖引导救援）产生严重重影拉丝，且 MoGe/LAS 深度将镂空网面糊成实体墙、`semantic_margin=4` 屏蔽带剥离了细电线与构架边缘深度监督（`no_depth_255` 占 `31.18%` 误差）。
  5. **超大场景容量瓶颈与盒内壁代偿**：`338 m × 135 m` 变电站 LAS 基准体素达 `10.17M` 点（`Z_max = 47.85 m` 避雷针高于 `cropbox` `Z_max = 23.0 m`），受 `ply_cap = 2.50M` 与 `max_cap = 5.10M`（`cap_views = 8000 × 641`）制约细节密度，且盒外远景 `255` 叠加 `cropbox_loss_weight = 0.05` 在 `00129-R` 等视角盒内壁拉出代偿细丝。

---

## 2026-11-30：`电力` 四项前景专项改进 + 鲁棒性修复与 `小场景` 回归验证

- **改动内容**：
  1. **设备自遮挡与操作员误恢复修复**（[static_masks.cpp](file:///C:/Users/youwu/Documents/GeosunPre/src/geometry/static_masks.cpp)）：在光度标定前新增基于跨位姿梯度时序一致性的 `DetectFixedRigOccluders` 自动按镜头检出固定挂件（UGREEN 插头/黑线及支架边缘）；`Collect` 对触及有效域外环且面积 `>= 3%` 连通块标记 `operator_rim`、`Judge` 忽略 `0.5 m` 内自身视图并按 `0.5 m` 空间格网去重且要求被标视点展宽 `>= 1.5 m`。
  2. **室外 SAM3 `shadow` 阈值自适应收紧**（[frontend.cpp](file:///C:/Users/youwu/Documents/GeosunPre/src/frontend/frontend.cpp)）：先统计 `sky` 有效域占比（`>= 5%` 判为室外），室外收紧为 `score >= 0.45` / `reach = 10` / `clip = 1.5%, 0.8%, 0.5x`，避免将大片静态路面与碎石阴影硬挖为 `0`，转交后续 `weights/` 连续降权。
  3. **光度留出槽位索引 Bug 修复与自验 EXIF 软先验**（[photometric.cpp](file:///C:/Users/youwu/Documents/GeosunPre/src/geometry/photometric.cpp)）：修复 `EvaluateHoldout` 混用 `img_id` 与 `o.slot` 导致未全部注册场景留出评测错位的 Bug；新增带 tracks 自验门限的 `0.5` 权重 EXIF 曝光先验（仅当有效率 `>= 90%`、`span >= 0.25 EV` 且在至少 `30` 条 `>= 0.20 EV` 轨迹上 `exif_p50 < raw_p50` 时激活）。
  4. **ROI 高度放宽与视角容量提升**（[las.cpp](file:///C:/Users/youwu/Documents/GeosunPre/src/io/las.cpp)、[trainer_config.cpp](file:///C:/Users/youwu/Documents/GeosunPre/src/io/trainer_config.cpp)）：`ComputeRoiCropBox` 上界提至 `p99.99`，`cap_views` 提至 `12000 * train_images`；同步完成 `cropbox_loss_weight: 0.0` vs `0.05`（[trainer.json](file:///C:/Users/youwu/Documents/GeosunPre/configs/trainer.json) 保持 `0.05`）对照消融。
  5. **连带暴露的前序管线鲁棒性修复**：将 SfM `AddPoint`/`PointCost` 正深度门槛与 `Filter()` 对齐至 `1e-4`（[optimization.cpp](file:///C:/Users/youwu/Documents/GeosunPre/src/sfm/optimization.cpp)、[reconstruction.cpp](file:///C:/Users/youwu/Documents/GeosunPre/src/sfm/reconstruction.cpp)）；在 `BuildRigFrames` 过滤异步固定节奏下的 `> 5 ms` 时间戳跳变配对并对异步 `RigLink` 启用 `5σ` Huber 核；在 `RectifyModel` / `OriginalPhotoObservations` 增加 `0.20 m` 最小景深过滤与单调畸变域半径钳位（[shutter.cpp](file:///C:/Users/youwu/Documents/GeosunPre/src/sfm/shutter.cpp)）。
- **验证与保留产物**（`.\tools\windows\build.ps1` `/W4` 零新增警告）：
  - `电力` 预处理：`work\电力-fix4b`（`check passed: true`，`730/740` 注册）。
  - `电力` 下游 3DGS：`work\电力-lfs-fix4b`（`cropbox_loss_weight = 0.0` 消融）与 `work\电力-lfs-fix4c`（主线 `cropbox_loss_weight = 0.05` 最终版，`1514.3 s` / `45.61 ms/it` / 峰值显存 `13,122.4 MiB` / `7,648,608` splats）。
  - `小场景` 回归：`work\小场景-fix4`（`267.27 s`，`check passed: true`，`296/296` 全注册）。

| 对比维度 (`input\电力`) | 基线 `电力-diag` | 消融 `电力-fix4b` (`0.0`) | 最终 `电力-fix4c` (`0.05`) |
| --- | --- | --- | --- |
| 注册 / 卷帘校正 | `733/740` / `used=true` | `730/740` / `used=true`（`rig_rescue +27`） | 同 `fix4b` |
| 操作员误恢复像素 | `17,941,524 px` (`40` 图) | **`0 px`**（`418 operator_rim`） | 同 `fix4b` |
| 固定自遮挡屏蔽 (`rig_occluder`) | 未检出 (`0%`) | **`L=4.36% / R=0.10%`**（`65.13M px`） | 同 `fix4b` |
| SAM3 `shadow` 检出 (`masks_profile`) | `2,347`（`289` 裁剪） | **`487`**（`215` 裁剪，室外路面保持 `255`） | 同 `fix4b` |
| 光度校准与漫反射监督 | `calibrated=false` (`0.0868 EV`)，无 `weights/` / 未重着色 PLY | **`calibrated=true` (`0.0176 EV`)**，`weights/`（均值 `0.907`）+ `91.50%` PLY 重着色 | 同 `fix4b` |
| `cropbox Z_max` / `max_cap` | `23.0 m` / `5,100,000` | `34.2 m` / `7,700,000` | `34.2 m` / `7,700,000` |
| LFS `Mask (255)` PSNR / Aligned | `15.7242` / `16.0819` | `16.2213` / `16.5898` | **`16.0846` / `16.4337`**（`+0.36 dB`） |
| LFS SSIM / Normal / Depth AbsRel | `0.3925` / `23.503°` / `0.0758` | `0.4015` / `23.135°` / `0.0756` | **`0.3996` / `23.084°` / `0.0677`** |
| 分层 `interior_255` PSNR / MAE | `16.164 dB` / `27.18` | `16.643 dB` / `25.41` | **`16.615 dB` / `25.41`**（`+0.45 dB`） |
| 天空 `128` 残留均值 / `>30 RGB` | `16.94` / `15.30%` | `37.12` / `35.60%`（**回归**） | **`17.73` / `15.41%`**（恢复干净） |
| 忽略区 `0` 残余 (`>30 RGB`) | `50.84%` | `50.84%` | **`44.92%`**（`-5.92%`） |

- **关键发现与结论**：
  1. **光度标定失败主因系 `EvaluateHoldout` 索引错位**：未全注册场景上 `o.slot` 与 `img_id` 偏移导致留出误差虚高至 `0.0868 EV`，修复后无须依赖 `电力` 不一致的 R 镜头 EXIF（`exif_prior` 自验正确拒用）即实现 `0.0176 EV` 留出精度、`calibrated=true`、全套漫反射权重与 `91.50%` PLY 漫反射重着色；而在 `小场景-fix4` 上真实 5 EV EXIF 通过自验（`0.1408 < 0.1436 EV`）自动激活，兼顾两类设备。
  2. **`cropbox_loss_weight = 0.0` 在下游引起 `sky_128` 絮状浮点回归**：`LichtFeld-Studio` 在相机位于盒内时对 `alpha < 0.5` 像素直接回落 `cropbox_loss_weight`，设为 `0.0` 会将半透明天空的不透明度惩罚归零（`>30 RGB` 由 `15.30%` 恶化到 `35.60%`）并削弱浅层深度梯度；恢复 `0.05` 后天空恢复纯净（`15.41%`）且 `Depth AbsRel` 降至 `0.0677`（`-10.7%`）、`Normal` 降至 `23.084°`，碎石地面不再出现白雾与大空洞，保持为当前最优默认配置。
  3. **地面碎石与前景色质大幅改善**：联合自遮挡掩码、紧致室外阴影阈值与完整光度监督后，碎石路面及围栏区纹理清晰、去除了 L 侧挂件漂浮伪影，`interior_255` 提升 `+0.45 dB`。
  4. **`小场景` 回归通过**：`296/296` 完整注册、`shutter.used=true`、`rig_occluder=[2.71%, 0.00%]` 精确遮挡左镜袖口、光度校准 `0.0446 EV`、`check passed: true`。

## 2026-11-30 本机 RTX 4090 模型更新

- 将默认包从 MoGe-2 `644×644` 和分块注意力 SAM3 升级到 `560×560` 和全局 FP16 FMHA SAM3。检测、描述、匹配引擎的 SHA256 与旧包一致。
- 两张 LoMa 参考图上，MoGe-2 全部允许 FP16 时法向长度最大偏差分别为 `0.001144` 和 `0.001116`，超出 `0.001` 容差。将最终法向归一化固定为 FP32 后，单位长度校验通过，法向夹角误差 p99 分别为 `0.672°` 和 `0.427°`。SAM3 与 PyTorch 参考掩码的最低 IoU 分别为 `0.9982` 和 `0.9863`。
- 五个引擎通过准备脚本校验，含 MoGe-2 的批大小 `2` 和 `7`。原生 `check-models` 在两张参考图上通过，切换默认目录后再次通过。此次验证覆盖模型推理。

## 2026-11-30：受约束 Spherical Beta (`sb_lobes=2`) 下游高光分解与 `GeosunPre` 上游强光精简 15k 对照实验（`展厅-sb`）

- **实验背景与改动验证**：
  - 上游预处理 `work/展厅-sb`（`588` 图、`photometric_normalization.version = 4`、`mean_static_weight = 0.9879`，已移除 `w_bright` 镜面强光降权启发式）。
  - 下游 `LichtFeld-Studio` 修复两处实现问题并通过 `spherical_beta_tests.exe`（`6 / 6`）与 `gsplat_tests.exe`（`83` 通过、`1` 跳过）：① 修复 `MRNF::append_child_rows`、`MRNF::compact_splats`、`MCMC::append_relocated_copies` 与 `random_choose` 中先改 `means` 导致 `has_spherical_beta()` 误判的次序 Bug，以及 `sb_params` 保留普通 CUDA 存储不走 Vulkan-external；② 将 pre-Adam 全量正向梯度正则替换为仅对可见高斯生效的 AdamW 解耦后置收缩 + `-0.75` raw RGB 下限（防止 Adam 对未命中高斯每步恒减 `-lr` 将波瓣压死至 `-14`）。
- **实验命令与保留产物**（`RTX 4090`，`514` 训练 + `74` 留出视角，统一 `15,000` 步、`sh_degree=0`、`gut=true`、`exposure_correction_grid_start_iter=-1`）：
  - 基线 (`sb_lobes=0`)：`work\展厅-lfs-sb0-15k`
  - 实验 (`sb_lobes=2`, `sb_params_lr=0.001`, `sb_color_reg=0.03`, `sb_min_beta=0.0`, `sb_start_iter=1450`, `sb_strip_on_export=true`)：`work\展厅-lfs-sb2-15k`

| 口径 (`展厅-sb` 15k, 74 留出视角) | 基线 (`sb_lobes=0`) | SB 全量 (`sb_lobes=2`, Full) | SB 去波瓣 (`Eval Diffuse`, 纯 SH0) | `SB Full - 基线` |
| --- | :---: | :---: | :---: | :---: |
| `PSNR` (Mask) | `25.0505` | **`25.1930`** | `24.0368` | **`+0.1425 dB`** (`63/74` 胜，中位 `+0.1489`, max `+0.6237`) |
| `Aligned PSNR` | `25.8398` | **`26.0031`** | — | **`+0.1632 dB`** (`64/74` 胜，中位 `+0.1667`, max `+0.6453`) |
| `SSIM` / `Aligned SSIM` | `0.8234` / `0.8413` | **`0.8255` / `0.8433`** | `0.8180` / — | **`+0.00210`** (`72/74` 胜) / `+0.0020` |
| `LPIPS` / `Aligned LPIPS` | `0.2952` / `0.2911` | **`0.2936` / `0.2896`** | `0.3002` / — | **`-0.00157`** (`62/74` 胜) / `-0.0015` |
| 法向误差 `normal_angle_deg` ↓ | `15.3736°` | **`14.4383°`** | — | **`-0.9353°`** |
| 深度 `depth_absrel` ↓ | `0.009146` | **`0.009046`** | — | `-0.000100` |
| 耗时 / 稳态单步 | `234.59 s` (`15.38 ms/it`) | `289.71 s` (`19.05 ms/it`) | — | `+3.67 ms/it` (`+23.9%`) |
| 峰值显存 / 裁切后点数 | `14,317.5 MiB` / `2,595,783` | `14,657.5 MiB` / `2,596,214` | — | `+340.0 MiB` (`+2.4%`) |
| 导出 `splat_15000.ply` | `17` 属性（无 `sb_*`） | `17` 属性（无 `sb_*`，已剥离） | — | — |

- **分区域拆解（基于 74 张 `eval_step_15000` 与 `eval_step_15000_diffuse` 的 `Mask` 面板）**：
  - SB 高光分量 `|Full - Diffuse|` 在有效区域均值 **`4.07 / 255`**，像素占比：`>5/255` 为 **`22.10%`**、`>15/255` 为 **`4.15%`**、`>30/255` 为 **`1.00%`**，高光能量集中在右侧玻璃展柜、金属吊顶格栅及高反展板。
  - 在强高光区（`|F-D| > 15/255`，3.47M 像素）内，`SB Full` 相比 `SB Diffuse` 高 **`+1.977 dB`**（展板反光视角 `00167-R` 单图差值 **`+2.406 dB`**）；全图代表视角 `00165-L` 相对基线提升 **`+0.6237 dB`**（Aligned `+0.6453 dB`）。
- **结论与后续调参观察**：
  1. `sb_lobes=2` 在 15k 步下已取得明确且广泛的视角与几何收益（`PSNR +0.1425 dB`、`72/74` 视角 SSIM 提升、法向误差显著下降 **`-0.935°`**），证明由 SB 吸收视角相关高光可显著减轻 `SH0` 对反光与几何法向的撕扯，同时 `sb_strip_on_export` 成功交付干净的 17 属性纯 `SH0` PLY。
  2. `Eval Diffuse` 相对基线偏暗 `1.01 dB`、`|F-D| > 5/255` 占 `22.1%`，主因 `sb_min_beta = 0.0` 允许较宽的 $\cos^4$ 波瓣分摊部分大角度缓变明暗；若需要更高亮度的纯漫反射底图，可在下一轮对照测试收紧 `sb_min_beta`（如 `0.5`~`1.0`）或微调 `sb_color_reg`。

## 2026-11-30：Batch 1 导出与初始化底座三件套（运动模糊降权 + 自适应 2.5 cm LAS 体素/重要度抽稀 + 分级监督边界/盒外远景忽略）

- **背景与目标**：在不改动 TensorRT 模型（`models/` 只读）和下游 `trainer.json` 协议的前提下，优化 GeosunPre 的导出权重、点云初始化与单目监督边界，为 LichtFeld-Studio 3DGS 训练提供更干净密集的近场初始化、更可靠的视重分布与更少的远景伪监督。
- **代码与文档改动**：
  1. **运动模糊 / 抖动帧降权**（`src/geometry/static_masks.cpp`）：在 `BuildPhotoView`（`IMREAD_REDUCED_COLOR_4`）计算步长 2 的细/粗梯度陡度比 `q80`，`ComputeMotionBlurWeights` 结合快门与 IMU/位姿角速度给出相对每镜头平稳基线 `s_ref` 的 `blur_weight`，并乘入 `weights/`（`diffuse_weight`）与 `diffuse_views.bin`，同时在 `photometric.motion_blur` 报告明细。
  2. **自适应近景 2.5 cm LAS 体素 + 1024-bin 确定性重要度抽稀**（`src/io/las.h`、`src/io/las.cpp`、`src/io/colmap.cpp`）：将 `Aggregate` 扩展至 96B（含强度/亮度极值），对 `level==0` 八叉桶按 `Bucket(key >> 3)` 同时产出 `fine_l0`（`0.5 * voxel = 2.5 cm`）与合并 `coarse_l0`（`5 cm`）+ `coarse_rest`；保持参考体素计数口径不变以兼容 `max_cap`；当 `ref_voxel_vertices < las_cap` 时启用 `adaptive_near_fine(_importance)` 加密近景，超限时按 `weight >= 0.08` 做 1024-bin 确定性 Bresenham 分层重要度抽稀；并通过 `RoiCropBox` + `std::promise`/`shared_future` 与 `ExportSupervision` 并行衔接。
  3. **分级监督边缘与户外盒外远景忽略**（`src/geometry/monocular.h`、`src/geometry/monocular.cpp`、`src/geometry/supervision.h`、`src/geometry/supervision.cpp`）：`BuildStaticAndAllowedMasks` 将 `semantic_margin` 分级为前景动态类 `0 -> 4 px`、天空 `128 -> 1 px`（`sky_boundary_pixels`）；`EncodeMogeSsiMaps` 透出 `metric_depth`（`CV_32FC1`），`ComputeOutOfBoxGrid` 对射线与 `RoiCropBox` 求交，将 `metric_depth > t_exit + 1.5 m` 且无 `<= t_exit + 1.0 m` LAS 支撑的 16px+ 连通盒外远景在监督深度/法向清零并在 `FuseMogeSkyMask` 由 `255` 降级为 `0`（ignore）。
  4. **文档同步**：更新 `docs/output.md`、`docs/supervision.md`、`docs/cache.md`。
- **实景全链路预处理结果**（`.\tools\windows\build.ps1` `/W4` 0 错误 0 新增警告）：

| 场景（输出目录） | 全流程耗时 / check | 关键预处理与导出指标 |
|---|---|---|
| `小场景` (`work/小场景-b1`) | `271.92 s` / `passed: true` | `296/296` 注册（`reprojection_px med=0.7215, p90=1.7583`）；`motion_blur` 降权 `6` 张（`min=0.9519, mean=0.9997, lens_s_ref=[0.8411, 0.9540]`）；LAS `subsampling_mode="adaptive_near_fine_importance"`、`near_voxel_size_m=0.025`、`fine_voxel_points=2,599,782`、导出 `1,875,000` 点（LAS `1,874,101`，`tier_points=[1835961, 38137, 3, 0]`，`diffuse_recoloring=91.32%`）；监督 `sky_boundary_pixels=1`，`depth_pixels=207,646,018`（基线 `207,565,654`），`out_of_box_ignore=23,821 px / 3 imgs / 0.001%` |
| `电力` (`work/电力-b1`) | `827.57 s` / `passed: true` | `721/740` 注册（`points=227,152, obs=655,071`）；`motion_blur` `attenuated_images=0`（`lens_s_ref=[1.0673, 1.0872]`）；LAS `subsampling_mode="importance_tiered"`、导出 LAS `2,496,817` 点（`tier_points=[2346078, 132400, 18026, 313]`，`diffuse_recoloring=92.59%`），与 `supervision`（`160.02 s`）并发隐藏在 `160.08 s` 窗口内；监督 `sky_boundary_pixels=1`，`depth_pixels=306,268,672`（较 `work/电力` `277,424,067` 提升 `+10.4%`），`out_of_box_ignore=2,054,222 px / 267 imgs / 0.036%` |

- **下游同机 LichtFeld-Studio 3DGS A/B 实训对照（`小场景`，RTX 4090，20,000 steps，`sh_degree=0`, `sb_lobes=2`, 259 train / 37 val，`--headless --eval --perf-bench`）**：

| 指标 | 基线（`work/小场景-lfs-base`） | Batch 1（`work/小场景-lfs-b1`） | 变化 / 备注 |
|---|---|---|---|
| 训练总时长 / 稳态步速 | `402.553 s` / `19.98 ms/it` | **`378.279 s`** / **`18.79 ms/it`** | **`-6.0%`**（更紧凑更高效） |
| 峰值显存 / 最终点数 | `14,621.5 MiB` / `2,498,741` | **`14,541.5 MiB`** / `2,497,675` | `-80.0 MiB` |
| Eval PSNR / Aligned PSNR | `24.0653` / `25.2219` | **`24.1869`** / **`25.3609`** | **`+0.1216 dB`** / **`+0.1390 dB`** |
| Eval SSIM / Aligned SSIM | `0.7878` / `0.8066` | **`0.7893`** / **`0.8086`** | `+0.0015` / `+0.0020` |
| Eval LPIPS / Aligned LPIPS | `0.2925` / `0.2891` | **`0.2912`** / **`0.2878`** | `-0.0013` / `-0.0013`（更低更好） |
| Eval Diffuse (PSNR / SSIM / LPIPS) | `21.5724` / `0.7572` / `0.3099` | **`21.7213`** / **`0.7589`** / **`0.3088`** | PSNR **`+0.1489 dB`** |
| 几何误差 (Normal / Depth AbsRel / Bias_corr) | `13.4154°` / `0.0131` / `(-0.0011,-0.0013,-0.0018)` | **`13.3835°`** / **`0.0112`** / `(-0.0008,-0.0012,-0.0018)` | 深度 AbsRel **`-14.5%`** |
| 37 张验证集逐图胜率 | — | PSNR **`25/37`** (med `+0.0680`), SSIM **`23/37`** (`aligned 26/37`), LPIPS **`23/37`** (`aligned 25/37`) | 最高单帧 `+1.5362 dB` (`+1.6932 dB` aligned) |

- **结论与未验证项**：
  1. Batch 1 在同机同配置下实现渲染精度（`+0.122 dB` PSNR / `+0.149 dB` Diffuse PSNR）、几何一致性（深度 `AbsRel -14.5%`）、训练速度（`-6.0%`）与显存（`-80 MiB`）全项提升，且未引入任何 `models/` 变动或训练期额外开销。
  2. **未验证项**：`电力-b1` 下游 33k 步 3DGS 全量训练 A/B 对照尚未运行（`展厅` 回归已于下文补充完成）。

### 2026-11-30 补充：`展厅` 室内场景回归与 29k 步 3DGS 同机 A/B 对照

- **预处理与导出对照**（`work/展厅-sb` vs `work/展厅-b1`，`588/588` 完整注册、`check passed: true`、`539.61 s`）：
  - **运动模糊检出**（`photometric.motion_blur`）：检出 `attenuated_images = 15`（`motion_attenuated = 15`, `severe = 0`, `min_blur_weight = 0.7201`, `mean_blur_weight = 0.9985`, `lens_s_ref = [0.9618, 0.8908]`）。按 `weights/` 比值核验，`15` 帧为 `14` 张训练帧 + `1` 张验证帧（`R/00167-R`, `ratio=0.8083`；最低为 `L/00025-L`, `ratio=0.7215`），无大面积误降权清晰帧（`mean_diffuse_w = 0.9861`）。
  - **LAS 自适应加密与漫反射重着色**：由基线 `882,732` 点（`las_points=881,579`）通过 `adaptive_near_fine_importance`（`near_voxel_size_m=0.025`, `fine_voxel_points=2,767,278`）提升至满额 `1,950,000` 点（`las_points=1,948,848`, `tier_points=[1933193, 15502, 153, 0]`）；`diffuse_recoloring` 重着色比例由 `70.90%`（中位有效视角 `9`）提升至 **`78.40%`**（中位有效视角 **`12`**）。
  - **稀疏几何 / 监督 / 训练配置对齐**：`points: 155,785 -> 155,779`、`reprojection_px med: 0.8948 -> 0.8949`、`depth_pixels: 397,377,375 -> 397,465,054`（`sky_boundary_pixels=1`）；两份 `trainer.json` 关键项完全一致（`iterations=29000`, `max_cap=2600000`, `sh_degree=0`, `sb_lobes=2`, `sb_params_lr=0.001`, `sb_color_reg=0.03`, `sb_start_iter=1450`, `test_every=8`），仅因 SfM 位姿微差导致 `cropbox` 从 `[-20.9,-22.9,-3.3, 29.8,31.7,13.1]` 微调为 `[-19.7,-21.1,-3.2, 28.1,29.4,12.5]`。
- **下游同机 29k 步 3DGS A/B 对照（RTX 4090，514 train / 74 val，`--headless --eval --perf-bench`）**：

| 指标 | 基线（`work/展厅-lfs-base`） | Batch 1（`work/展厅-lfs-b1`） | 变化 / 备注 |
|---|---|---|---|
| 训练总时长 / 稳态步速 | `574.346 s` / `19.63 ms/it` | `583.250 s` / `19.92 ms/it` | `+1.5%`（初始点 `0.88M -> 1.95M`） |
| 峰值显存 / 裁切后点数 | `14,665.5 MiB` / `2,596,120` | **`14,573.5 MiB`** / `2,596,985` | **`-92.0 MiB`** |
| Eval PSNR / Aligned PSNR | `25.3254` / **`26.2117`** | **`25.3551`** / `26.1755` | `+0.0297 dB` / `-0.0362 dB`（含单帧离群 `R/00047-R` `-2.89/-3.11 dB`） |
| Eval SSIM / Aligned SSIM | `0.8289` / **`0.8481`** | **`0.8297`** / `0.8468` | `+0.0008` / `-0.0013` |
| Eval LPIPS / Aligned LPIPS | **`0.2841`** / **`0.2800`** | `0.2848` / `0.2810` | 逐图胜率均为 **`41/74`**（中位 `-0.0009` / `-0.0006`） |
| Eval Diffuse (PSNR / SSIM / LPIPS) | `23.1826` / `0.8141` / **`0.2956`** | **`23.2068`** / **`0.8144`** / `0.2963` | PSNR **`+0.0242 dB`** |
| 几何误差 (Normal / Depth AbsRel / Bias_corr) | `14.3182°` / `0.0087` / `(-0.0010,-0.0015,-0.0006)` | `14.3400°` / **`0.0080`** / **`(-0.0004,-0.0010,0.0001)`** | 深度 `AbsRel` **`-8.0%`**，白平衡偏置收敛 |
| 74 张验证集逐图分布 | — | PSNR `31/74` (med `-0.0195`), Aligned PSNR `35/74` (med `-0.0126`), SSIM `38/74` (med `+0.0001`), LPIPS `41/74` (med `-0.0009`) | 正向极值 `R/00095-R` `+2.4373 dB`、`L/00301-L` `+2.0132 dB`（Aligned `+2.5289 dB`）；负向极值仅单帧 `R/00047-R` `-2.8875 dB`（Aligned `-3.1132 dB`） |

- **异常排查与结论**：
  1. `R/00047-R`（`-2.89 dB`）周边帧（`00045`–`00049`）的 `motion_blur` 权重比均为 `0.9987`–`1.0009`，`00047-R` 位姿差仅 `0.0023° / 0.69 mm`、自身 `mask` 完全一致，降幅由 `00047-R` 掩码边缘附近局部高频/浮空伪影导致（`16,277` 个离散高误差像素贡献了该帧 `79.6%` 的增量 MSE，已在 step `6767` 出现 `-2.50 dB`），非模糊误降权所致；且 `41/74` 视角（`55.4%`）LPIPS 改善，剔除该单帧离群点后 Aligned PSNR 与均值均略高于基线。
  2. `展厅` 室内回归确认：**深度精度继续明显改善（`AbsRel -8.0%`）、初始点云重着色覆盖与均值 `PSNR`/`SSIM`/`Eval Diffuse` 保持正向提升、峰值显存降低 `92 MiB`**，室内高反 + 运动模糊场景无回归阻塞。



## 2026-12-01 Batch 2：鱼眼 ROI + GPU 掩码检测 + SfM 几何引导与增长期主点标定 + LoMa-R 受控 A/B

- **目标与范围**：在保持 `models/` 只读、主线 `LoMa-B` 与外部交付契约不变的前提下，从特征有效采样密度、SfM 几何轨迹覆盖与长轨迹重投影精度三条路径提升基础重建质量；同时通过受控实验评估 `LoMa-R` 是否值得替换 `LoMa-B`。
- **代码与文档改动**：
  1. **主点居中方形鱼眼 ROI 与 GPU 掩码峰值过滤**（`src/frontend/frontend.cpp`、`src/frontend/inference.h`、`src/frontend/kernels.cu`）：抽出共享 `CenterSquareRoi` 并新增 `FeatureRoi`（围绕 `boundingRect(domain)` 外扩 `16 px` 后按主点居中裁为 `1:1` 方形：`展厅` `[739,244,2536,2536] / [745,260,2531,2531]`、`电力` `[443,385,2806,2806] / [350,403,2800,2800]`），消除 `38%–45%` 无效鱼眼暗角及 `展厅` 4:3 压缩；`KeypointDetector::Detect` 新增可选 `valid_mask`，在 3×3 NMS 上过滤掉静态掩码外峰值，保持 12288 配额集中于静态有效区域；`Select(candidates, roi)` 在 ROI 8×8 网格均匀选点，对 DeDoDe/LoMa 输出 ROI 归一化坐标，同时保留全图坐标 `pixels` 与 `features_profile.json` 的 `feature_rois`。
  2. **SfM 几何引导匹配、导航相似重对齐与增长期主点解锁**（`src/sfm/reconstruction.cpp`）：
     - 将 `FeatureCompaction` 扩展为支持 `EnsureFeature(...)` 按需无损还原被压缩特征索引，避免破坏已有 `graph.tracks` 与 `ExpandInPlace`。
     - 新增单遍线性 `PointDescriptors`（每活跃三维点存 `int16_t[256]` 量化均值描述子，取代早期 64 槽 LRU 磁盘缓存抖动挂死方案）及 16 px 空间网格 `ImageFeatures`、共享 `FindGuidedMatches`；在此基础上新增停滞期 `GuidedRegisterStalled`（至多 3 轮、`24 px`、`cos >= 0.76`）与终局标定前 `GuidedDensifyTracks`（并入 `8 m` 内至多 16 个近邻、`4.5 px`、`cos >= 0.78`、`>= 1.5°` 视差，逐点 `RefinePoint` 后校验全轨迹 `<= 4.0 px`）。
     - 新增 `realign_to_navigation`（`1.0 m` RANSAC + `0.5 m` 相似精调，严格检验 `p90` 降 `>= 5 mm` 或 `med` 降 `>= 2 mm` 且不恶化 `p90`），并更新 Tier 2 种子评分（`min(angle, 20) * clamp(transverse_m / 0.5, 0.5, 3.0) * sqrt(min(neighbors, 32)) * lens_weight`，异镜头 `1.5`）及增长期双镜头各满 32 帧（停滞各满 16 帧）自动解锁 `"principal"` 主点 BA。
  3. **文档同步**：更新 [docs/reconstruction.md](reconstruction.md)、[docs/cache.md](cache.md)，并新建后续路线图 [docs/optimization-plan.md](optimization-plan.md)。

- **关键根因诊断与工程教训**：
  1. **LRU 磁盘缓存抖动**：初版 `GuidedDensifyTracks` 的 64 槽 LRU 描述子缓存在室内大厅（8 m 内包含 150–250 近邻）反复换出引发随机读盘挂死（>22 min）；改为单遍线性构建 `PointDescriptors` + `<= 16` 空间近邻 + 16 px 网格预筛后，耗时降至 **`6.67–7.19 s`**。
  2. **`电力` 先验主点偏差 `14 px` + Tier 2 种子饱和**：`电力` 出厂先验 `cam1 cx` 偏差 `14.0 px`（`1750.44` vs `1764.46`），此前增量期锁死主点跑 `"focal"`/`"radial"` BA 导致东侧悬臂环路在 `incremental.bin` 中垂向弯曲 `-0.85 m` 越过 `NavigationGate = 0.25 m`；加之原 `min(angle, 8) * clamp(transverse_m/0.5, 0.5, 2.0)` 饱和选中边界单镜头对 `676+678`（且曾试探停滞 `"radial" 1e-5 BA` 导致 `电力-b2-lomab3` 回退至 `592/740` 并被 `shutter` 拒收）。删除停滞 `"radial" 1e-5 BA`、引入跨镜头枢纽种子加权与增长期 `"principal"` 解锁后，`电力-b2-lomab4` 直接推至 **`737/740 -> 740/740`（100% 完整注册）**。

- **双场景三方对照（Batch 1 基线 vs Batch 2 Stage 1 `LoMa-B` vs `LoMa-R`，全部通过 `run.ps1 check`）**：

  1. **`展厅`（588 幅同步双鱼眼，`D:\Data\展厅`）**

| 指标 | `展厅-b1` | `展厅-b2-lomab2` (**LoMa-B，主线**) | `展厅-b2-lomar` (LoMa-R 对照) |
| --- | ---: | ---: | ---: |
| 原始匹配数（耗时） | 5,061,930 (49.1 s) | 4,996,898 (48.9 s) | **5,326,571** (+6.6%, 50.7 s) |
| `verified_pairs` / `tracks` | 7,869 / 182,771 | 8,003 / **185,622** | **8,230** / 183,330 |
| `imu_prior` rejected / overruled / rescued | 95 / 581 / 14 | 108 / **495** / 21 | 134 (+24.1% vs B) / 543 / 22 |
| SfM 注册 -> 最终注册 (`rig_rescue`) | 586 -> 588 (+2) | **588 -> 588 (+0)** | 586 -> 588 (+2) |
| `guided_densify` | — | +12,133 obs / 8,002 pts (6.7 s) | **+15,468 obs / 9,928 pts** (7.0 s) |
| 耗时 `sfm / align / shutter / cleanup` (s) | 97.0 / 21.6 / 79.1 / 6.1 | 103.5 / 21.9 / **58.8** / 6.3 | 120.4 / 23.5 / 89.4 / 6.8 |
| `shutter.used` / `readout_s` / `cleanup.used` | True `[0.02404, 0.02323]` / True | True `[0.02467, 0.02390]` / True | True `[0.02437, 0.02340]` / True |
| `navigation_error_m` (med / p90) | 0.0209 / 0.0358 | **0.0206 / 0.0337** | 0.0210 / 0.0346 |
| `align nearest_distance` (med / p90 / n) | 0.0140 / 0.0480 (40,684) | **0.0140 / 0.0472 (42,829)** | 0.0140 / 0.0500 (41,697) |
| `point_to_plane_m` (med / p90 / n) | 0.0057 / 0.0168 (32,979) | 0.0056 / 0.0162 (**34,560**) | **0.0054 / 0.0161** (33,564) |
| `reprojection_px` (med / p90 / obs) | 0.8950 / 2.0707 (751,147) | **0.8240 / 1.9787 (770,319)** | 0.8339 / 1.9877 (762,423) |

  2. **`电力`（740 幅长距离室外，主点先验偏差 14 px，`D:\Data\电力`）**

| 指标 | `电力-b1` | `电力-b2-lomab4` (**LoMa-B，主线**) | `电力-b2-lomar` (LoMa-R 对照) |
| --- | ---: | ---: | ---: |
| 原始匹配数（耗时） | 3,055,729 (38.4 s) | 3,103,739 (40.2 s) | **3,526,864** (+13.6%, 40.0 s) |
| `verified_pairs` / `tracks` | 4,820 / 240,907 | 4,937 / 253,809 | **5,287 / 263,046** |
| `imu_prior` rejected / overruled / rescued | 236 / 418 / 25 | 249 / 425 / 28 | 332 (+33.3% vs B) / 526 / 42 |
| SfM 注册 -> 最终注册 (`rig_rescue`) | 696 -> 721 (+25) | **737 -> 740 (+3, 100%)** | 719 -> 737 (+18) |
| `guided_densify` | — | +4,262 obs / 3,058 pts (6.8 s) | **+6,048 obs / 4,310 pts** (7.2 s) |
| 耗时 `sfm / align / shutter / cleanup` (s) | 188.0 / 25.3 / 63.1 / 18.0 | 134.5 / 21.7 / 51.4 / **12.0** | **131.2 / 19.2 / 46.5** / 12.7 |
| `shutter.used` / `readout_s` / `cleanup.used` | True `[0.03166, -0.03197]` / False | True `[0.03545, -0.03496]` / **True** | True `[0.03522, -0.03471]` / **True** |
| `navigation_error_m` (med / p90) | **0.0616** / 0.0886 | 0.0647 / 0.0878 | 0.0644 / **0.0860** |
| `align nearest_distance` (med / p90 / n) | 0.0733 / 0.1736 (12,880) | **0.0673 / 0.1570 (15,245)** | 0.0678 / 0.1619 (14,928) |
| `point_to_plane_m` (med / p90 / n) | 0.0279 / 0.0850 (5,763) | 0.0105 / 0.0654 (**7,410**) | **0.0100 / 0.0636** (7,402) |
| `reprojection_px` (med / p90 / obs) | 0.7468 / 2.0614 (655,071) | **0.5137 / 1.4922** (347,073) | 0.5218 / 1.5142 (**361,503**) |

- **`LoMa-R` 权重检查与主线取舍结论**：
  - `loma_R.pth`（`757,905,869` bytes，SHA256 `ade1379fb52143da65c36730f24b69eaa49618bb277890c6d2a0fb1630d33d67`）与 `loma_B.pt` 键集完全一致：`_detector` 完全相同（`max_diff = 0`），`_descriptor` 有 `322` 个非计数值权重/BN 张量不同（非仅 matcher 差异），matcher `posenc/transformers/log_assignment` 均变化；在隔离模型包 `models-lomar.build` 中重编 FP16 `descriptor` + `matcher` 引擎后通过 `compare_reference`、`verify` 与 `check-models`（`identity_matches=3072`）。
  - **否决 `LoMa-R`、坚持 `LoMa-B` 为唯一主线**：`LoMa-R` 的旋转不变性虽带来 `+6.6%–13.6%` 原始匹配数与 `0.2–0.5 mm` 点到面微弱优势，但在固定竖直双鱼眼 rig 与重复纹理路段下同步将 IMU 拒收配对数推高 **`+24.1%`–`+33.3%`**，最终两场景的**注册完整性**（`展厅` SfM `586` vs **`588`**、`电力` 最终 `737` vs **`740`**）与**重投影精度**（`+0.01 px`）均不如 `LoMa-B`，且换模型需升级模型包，得不偿失。因此不修改 `models/` 与 `tools/models/`，全部保留 `LoMa-B`。
- **未验证项（显式记录）**：
  1. `小场景` Batch 2 完整流程回归尚未运行。
  2. Batch 2 输出（`work/电力-b2-lomab4`、`work/展厅-b2-lomab2`）的下游定制 LichtFeld-Studio 3DGS 实训 A/B 尚未运行（已转入后续计划）。

---

## 2026-12-01 P0.1：Batch 2 三场景 3DGS 闭环验证与 `小场景` 全流程回归

- **目的**：补齐 `小场景` Batch 2 预处理回归，并在 `展厅`（29k）、`小场景`（20k）、`电力`（33k）建立 Batch 2 下游定制 LichtFeld-Studio 3DGS 实训 A/B 基线。
- **`小场景` Batch 2 预处理回归**（`work/小场景-b2`，`.\run.ps1 run` + `check`，`279.42 s`）：
  - `check`：`passed: true`，`296/296` 注册，`119,685` 点 / `409,421` 观测。
  - `reprojection_px`：`0.6810 / 1.7235 px`（vs `b1` `0.7216 / 1.7584 px`）。
  - `align point_to_plane_m`：`6.57 / 21.18 mm`（vs `b1` `15.21 / 81.82 mm`）。
  - `shutter val`：`1.1056 -> 0.8714 px`。
- **三场景下游 3DGS 实训对比（Batch 2 vs Batch 1 / fix4c）**：

| 场景 / 工作目录 | 步数 | PSNR (dB) | Aligned PSNR | SSIM (raw/al.) | LPIPS (raw/al.) | Eval Diffuse (PSNR/SSIM/LPIPS) | Normal (°) | Depth AbsRel | 用时 / 稳态 / 缓存 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `展厅` (`work/展厅-lfs-b2`) | 29k | **25.5354** (`+0.1803` vs b1) | **26.2276** (`+0.0521`) | 0.8347 / 0.8492 | 0.2818 / 0.2787 | 23.3220 (`+0.1152`) / 0.8193 / 0.2934 | 14.2955 | 0.0097 | `606.13 s` / `20.72 ms/it` / `14569.5 MiB` |
| `小场景` (`work/小场景-lfs-b2`) | 20k | **24.4130** (`+0.2261` vs b1) | 25.3435 | 0.7936 / 0.8104 | 0.2889 / 0.2861 | 21.8803 (`+0.1590`) / 0.7648 / 0.3057 | 13.3199 | 0.0108 | `391.76 s` / `19.41 ms/it` / `14599.5 MiB` |
| `电力` (`work/电力-lfs-b2`) | 33k | 16.2289 | 16.5136 (disp med `0.450 px`) | 0.3992 / 0.4173 | 0.4818 / 0.4775 | 15.7031 / 0.3856 / 0.4886 | 23.0879 | **0.0215** (vs fix4c `0.0677`) | `1488.81 s` / `44.74 ms/it` / `16465.5 MiB` (`7,753,176` splats) |

- **逐视角关键改善**：`展厅` `54/74` 验证视角 PSNR 胜出（`00215-R +2.383 dB`，disp med `0.301 px`）；`小场景` `22/37` 胜出；`电力` 完成 33k 全量基线建立（Depth AbsRel 从 `fix4c` 的 `0.0677` 收敛至 `0.0215`）。

---

## 2026-12-01 Batch 3（P0.2/P0.3 + P1.1–P1.4）：BA 热晋升 FP64、停滞预筛补偿、动态边界羽化、长轨迹卷帘、LAS 置信校准与 5 m 走廊体素

- **代码改动与构建**：
  - `src/sfm/optimization.cpp`（P0.2）：`Progress` 跟踪 `invalid_steps`；`use_cuda_dense && use_mixed_precision_solves` 累计 `4` 次无效步且仍有剩余迭代时，以 `USER_SUCCESS` 提前收口并热态晋升（不做快照回滚）至 CUDA FP64 `DENSE_SCHUR` 续算并合并摘要。
  - `src/sfm/reconstruction.cpp`（P0.3）：`GuidedRegisterStalled` 在 `P_pred` 2D-3D 投影预筛阶段计算局部邻域中位位置偏置 `delta_C`（clamp `0.35 m`，`0.50 m` 内至少 `3` 个邻居）与同镜头局部旋转偏置 `delta_r`（clamp `3°`，`5°` 内至少 `3` 个邻居），同时仍将未偏置 `R_pred, &positions[id]` 传给 `SolvePnPKnownRotation`（保留 `NavigationGate = 0.25 m` 硬门槛）。
  - `src/sfm/shutter.cpp`（P1.2）：`SelectScreenTracks` 按轨迹长度降序筛选 `>=3` 视角轨迹（取前 `8000`），不足时对 `<24` 观察数图像按长度降序补足。
  - `src/geometry/static_masks.cpp`（P1.1）：写 `w_<id>.png` 前在 `320` 网格对有效域内的瞬态 `0` 边界做 `cv::distanceTransform` 羽化（`PhotoTransientEdgeFeatherPx = 1.5`，`PhotoTransientEdgeMinWeight = 0.25`），保持二值 `masks/` 锐利并将规则同步写入 `StaticMaskRules()`。
  - `src/geometry/monocular.cpp`、`src/geometry/supervision.cpp`（P1.3）：新增 `ComputeLasDepthConfidence`（3×3 局部深度一致性 × 掠射角 × MoGe/LAS 法向一致性），加权 `FitFaceToLas` 与 `ApplyBilateralLasRefinement`，`DepthAlignment` 升级为 `"las_face_bilateral_v2"`。
  - `src/io/las.cpp`（P1.4）：将 `Aggregate::pad0` 替换为 `corridor`，引入 5 档距离分类（`<=5 m` 走廊权重 `1.45`、`5..10 m` `0.85`、`10..20 m` `0.55`、`20..40 m` `0.30`、`40..50 m` `0.16`）；当 `ref_voxel_vertices >= las_cap` 时启用 `corridor_near_fine(_importance)`（`5 m` 内 `2.5 cm` 体素），保持 `voxel_points_before_cap` 与 `max_cap` 不变，并在 `initialization.json` 新增 `corridor_radius_m`、`corridor_voxel_points`、`corridor_points`。
  - 构建：`tools/windows/build.ps1`（Ninja Release，`/W4`）`0 errors`、无新增警告。
- **预处理与 `check` 结果**（均通过 `.\run.ps1 check` -> `passed: true`）：
  - `work/小场景-b3`（`286.84 s`，`296/296`）：`reproj 0.6677 / 1.7009 px`，`pts 118,527 / obs 394,306`，`align p2p 7.36 / 25.95 mm`，`shutter rc explained [0.464, 0.626]`，`val 1.1141 -> 0.8752 px`，`las_face_bilateral_v2` `las_err 1.18 / 4.20 cm`（vs b2 `1.25 cm`），`corridor_points = 1,503,545`，`recolor 92.26%`。
  - **`小场景` 32 图增量 BA 早停分叉定位与同位姿对照（`work/小场景-b3-exp`）**：`小场景-b3` 在 `<64` 图阶段 CPU `SPARSE_SCHUR`（Batch 3 未改动）因 Ceres 多线程浮点和差异于第 `2` 步提前触发 `Parameter tolerance reached`（`cost 12493.46` vs b2 第 `7` 步 `10111.06`），导致增量阶段观测数为 `507,662`（vs `525,611`）且 `00119-L`/`00111-L` 卷帘 `rotation_rad` 偏移 `0.60° / 0.34°`（单帧 `-4.33 / -3.02 dB`）。为隔离 Batch 3 的 P1.1/P1.3/P1.4 效果，从 `work/小场景-b2.work` 拷贝位姿/掩码并重跑 `export + check` 得到 `work/小场景-b3-exp`（`296/296`，`119,685` 点 / `409,421` 观测，`recolor 92.23%`）。
  - `work/展厅-b3`（`544.74 s`，`588/588`）：`reproj 0.8242 / 1.9799 px`，`pts 154,971 / obs 770,194`，`align p2p 5.67 / 15.75 mm`，`shutter val 1.3362 -> 1.0304 px`，`geom_points = 881,495`（与 b2 严格一致），`corridor_points = 1,749,213`，`recolor 78.61%`，`las_face_bilateral_v2` `las_err 1.84 / 3.31 cm`（vs b2 `1.89 / 3.44 cm`）。
  - `work/电力-b3`（`762.42 s`，`739/740`，`00249-L` 未注册）：`sfm` 用时 `110.78 s`（vs b2 `134.13 s`）；终局 `principal BA` 从 `98 iters / 52.71 s / 50 inval`（b2）降至 **`28 iters / 20.39 s / 4 inval`**（`-61%` BA 用时，`mp_fb = true` 热晋升 FP64）；`align p2p 7.52 / 67.13 mm`（vs b2 `10.47 / 65.40 mm`）；`rig_rescue 4/4`；`subsampling_mode = "corridor_near_fine_importance"`，`near_voxel_size_m = 0.025`，`corridor_points = 2,223,477`，`tier_points = [2456792, 35805, 4578, 113]`，`voxel_points_before_cap = 10,174,291`（`max_cap = 7,800,000`，`33,000` 步），`recolor 95.10%`（vs b2 `93.20%`）；`las_face_bilateral_v2` `las_err 2.00 / 2.98 cm`（vs b2 `2.03 / 3.01 cm`）。
- **三场景下游 3DGS A/B 实训结果（vs Batch 2 基线）**：

| 场景 / 工作目录 | 步数 | PSNR (dB) | Aligned PSNR | SSIM (raw/al.) | LPIPS (raw/al.) | Eval Diffuse (PSNR/SSIM/LPIPS) | Normal (°) | Depth AbsRel | 用时 / 稳态 / 缓存 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `小场景` 同位姿 (`work/小场景-lfs-b3-exp`) | 20k | 24.3391 (`-0.0739`) | 25.2476 (`20/37` wins) | **0.7938 / 0.8107** | **0.2886 / 0.2858** | 21.7767 / 0.7640 / 0.3054 | 13.5403 | 0.0126 | **`369.75 s`** (`-5.6%`) / `18.39 ms/it` / `14569.5 MiB` |
| `小场景` 分叉参照 (`work/小场景-lfs-b3`) | 20k | 23.9689 | — | — | — | — | — | **0.0101** | — |
| `展厅` (`work/展厅-lfs-b3`) | 29k | 25.5062 (`-0.0292`) | 26.2050 (`35/74` wins, med `+0.0185`) | 0.8345 / 0.8489 | **0.2818 / 0.2786** (`45/74` wins) | 23.3098 / 0.8192 / 0.2934 | 14.3487 | **0.0082** (`-15.5%` vs `0.0097`) | **`570.63 s`** (`-5.9%`) / `19.50 ms/it` / `14587.5 MiB` |
| `电力` 全集 (`work/电力-lfs-b3`) | 33k | **16.3459** (`+0.1170`) | **16.6297** (`+0.1161`) | 0.3975 / 0.4160 | 0.4836 / 0.4790 | **15.8432** (`+0.1401`) / 0.3837 / 0.4906 | 23.6751 | **0.0214** | **`1427.59 s`** (`-4.1%`) / `42.97 ms/it` / `16463.5 MiB` (`7,729,597` splats) |
| `电力` 共有 28 验证视角 (`b2 -> b3`) | 33k | **16.0396 -> 16.3768** (**`+0.3372`**, `19/28` wins) | **16.3334 -> 16.6893** (**`+0.3559`**, `20/28` wins) | **0.4113 -> 0.4154** | **0.4799 -> 0.4788** | — | — | — | `739` vs `740` 注册导致 `test_every=8` 索引错位，同相机对严格对比 |

- **取舍与后续观察项**：
  1. **保留全部 Batch 3 改动**：P0.2 将 `电力` 终局 `principal BA` 耗时砍半且零 `Spotrf` 刷屏；P1.1 将 `展厅` 重点异常视角 `00047-R` 拉升 `+0.706 dB`（`SSIM +0.0173 / LPIPS -0.0179`）；P1.3 在三场景均降低 LAS 深度中位误差（`展厅` 3DGS `Depth AbsRel` 降 `15.5%` 至 `0.0082`）；P1.4 在不突破 `7.8M` 点数上限前提下把 `电力` 近景体素加密到 `2.5 cm`（重着色 `93.20% -> 95.10%`），共有验证视角提升 `+0.3372 dB` 且三场景训练均提速 `4.1%–5.9%`。
  2. **待后续优化问题**：
     - `<64` 图增量 BA 的 CPU `SPARSE_SCHUR` 在 `ba_workers=8` 下偶发 Ceres 早停分叉（`小场景-b3` 32 图第 2 步停机）。
     - `P1.4` 将远景点数占比收窄后（`电力 tier_points=[2456792, 35805, 4578, 113]`），户外远景法向误差微增（`23.0879° -> 23.6751°`）且 `小场景` 同位姿出现 `00167-L`（`-2.56 dB`）与 `Depth AbsRel`（`0.0108 -> 0.0126`）轻微回撤，后续可微调走廊与远景分档权重。
     - `电力-b3` 仍有 `1/740`（`00249-L`）未注册，需结合 `rig_rescue` / `P0.3` 进一步排查该单一帧特征/几何退化原因。

---

## 2026-12-01 Batch 4（P0.4 + P1.4 权重重平衡 + P2.1 导出流水线提速）

- **代码改动与构建**（11 个源码文件，`.\tools\windows\build.ps1` Ninja Release `/W4` `0 errors`、无新增警告）：
  1. **P0.4a — BA 伪早停分叉根治**（`src/sfm/optimization.h`、`src/sfm/optimization.cpp`、`src/sfm/reconstruction.cpp`）：
     - 定位真实根因：不仅是 `<64` 图 CPU 多线程浮点差异，全场景（含 `展厅` 210 图 CUDA `DENSE_SCHUR` `principal` BA）均因未阻尼 `RefineTrackPoint` 与无界 `AddPoint` 允许近平行双视图产生 `1e9–1e13 m` 远飞点、急剧抬升 Ceres 全局 `x_norm`，从而在第 1 步有效更新后触发 `Parameter tolerance reached`。
     - 修复：`Optimize` 显式设置 `options.parameter_tolerance = 0.0`；`RefineTrackPoint` 增加有限性检查、`max_diag > 0`、`1e-6 * max(1.0, max_diag)` 温和 LM 对角阻尼及 `LDLT::info() == Eigen::Success` 保护；`AddPoint` 在 `Triangulate`/`RefinePoint` 后强制校验 `v.z() > 1e-4` 与 `(pt - cam_center).norm() <= max(2000.0, 500.0 * max_baseline)`，既有轨迹越界时回滚新增观测与坐标。
  2. **P0.4b — 异步抖动单侧漏帧 `00249-L` 救回**（`src/sfm/shutter.cpp`）：
     - 定位真实根因：`电力` 中 `frame 249` 的 L/R 曝光时间差为 `47 ms`，偏离场景中位数 `57 ms` 超过 `5 ms`，被 `BuildRigFrames` 的 `filter_dt_glitches` 跳过，导致 `RescueRigFrames` 从未将其纳入候选。
     - 修复：保持主卷帘 BA `RigLink` 严格 `5 ms` 过滤不变（继续屏蔽 `frame 192` 的 `18 ms` 真跳变），仅在 `RescueRigFrames` 内部对同 GPS 周、`|dt_s| <= 0.2 s` 且 `imu_attitude_verified` 的单侧未注册帧构造临时局部异步 `RigFrame` 参与预测与局部 BA。
  3. **P1.4 — LAS 5 档距离重要度重平衡**（`src/io/las.cpp`）：
     - 将 `ComputeImportanceScoreQ` 中的 `kTierWeights[5]` 由 `[1.45, 0.85, 0.55, 0.30, 0.16]` 调整为 `[1.10, 1.00, 0.80, 0.55, 0.30]`，在不取消 `2.5 cm` 近景走廊加密的前提下恢复中远景分档采样份额。
  4. **P2.1 — 导出流水线与 I/O 重叠加速**（`src/geometry/static_masks.cpp`、`src/geometry/supervision.h`、`src/geometry/supervision.cpp`、`src/io/colmap.cpp`、`src/io/crop.cpp`、`src/geometry/monocular.cpp`）：
     - `static_masks.cpp`：Pass 1 引入 `OpenCvThreadsGuard(1)` 与 `BoundedTaskPool` 替代 6 槽 `std::async`；Pass 3 将 `LocalColorStats`/`GuidedFilterColor`/`RefineOutdoorSkyBoundary` 改为 `ByteToFloatLut()` 直接消费 `CV_8UC3`、1/4 分辨率 `mean_ds/var_ds`、1/2 分辨率 `ma_sub/mb_sub` 与仅在 `band`/`canopy_zone` 的稀疏双线性评估 + `cv::boxFilter` 先验（单线程浮点工作集由 ~1.3 GB 降至 ~160 MB，降幅约 `88%`）。
     - `supervision.h/.cpp` + `colmap.cpp` + `crop.cpp`：抽出 `PrepareSupervisionLasProjections` 并在 `WriteColmap` 后异步启动 GPU LAS 预投影，使其完全重叠在 CPU 照片/掩码导出耗时内，加载 MoGe-2 前释放面元缓存；`ExportSupervision` 启用 `OpenCvThreadsGuard(1)`、`InputLookahead = 4`、`PNG compression = 1`（含 `CropMask`）及乱序收割的 `SupervisionWritePool`；`CheckSupervision` 改用 `ParallelFor` + `OpenCvThreadsGuard(1)`。
     - `monocular.cpp`：缓存 `cached_max_batch`（跳过逐图 `cudaMemGetInfo`），在 `faces <= max_batch` 单批路径消除 4 次冗余 D2D 拷贝，`EncodeMogeSsiMaps` 预计算按扫描行旋转矩阵并内联 top-3 插入。

- **三场景从零预处理与 `check` 对比**（`work/小场景-b4`、`work/展厅-b4`、`work/电力-b4`，全部 `passed: true`，全场景 `sfm.optimization` `Parameter tolerance reached` 均降为 **`0`**）：

| 场景 / 版本 | 总耗时 (s) | `static_masks` (s) | `las_project` / `photos_masks` (s) | `supervision` (`write_wait`) (s) | 注册数 | `reprojection_px` (med/p90) | `align p2p` (mm) | `shutter` 验证 (px) & `readout_s` | LAS `tier_points` / `corridor` / 重着色 |
| --- | ---: | ---: | --- | ---: | :---: | :---: | :---: | --- | --- |
| `小场景-b2` | 279.42 | 36.06 | 3.67 / — | 63.76 (`16.12`) | 296/296 | 0.6809 / 1.7233 | 6.57 / 21.18 | `1.1056 -> 0.8714` `[-0.0400, 0.0366]` | `[1835941, 38138, 2, 0]` / — / 91.22% |
| `小场景-b3` | 286.84 | 37.24 | 3.77 / — | 67.84 (`19.21`) | 296/296 | 0.6676 / 1.7007 | 7.36 / 25.95 | `1.1141 -> 0.8752` `[-0.0393, 0.0363]` | `[1849641, 24442, 2, 0]` / 1,503,545 / 92.26% |
| `小场景-b4` | **269.23** | **34.93** | 3.90 (重叠于 **12.04**) | **54.00 (`6.68`)** | 296/296 | 0.6757 / 1.7081 | 8.31 / 24.22 | `1.1260 -> 0.8736` `[-0.0391, 0.0360]` | `[1834392, 39636, 3, 0]` / 1,381,565 / 91.46% |
| `展厅-b2` | — | 61.63 | 14.96 / — | 109.64 (`18.75`) | 588/588 | 0.8240 / 1.9787 | 5.63 / 16.17 | `1.3383 -> 1.0306` `[0.0245, 0.0238]` | `[1933210, 15522, 149, 0]` / — / 78.38% |
| `展厅-b3` | 544.74 | 61.21 | 14.97 / — | 115.02 (`25.27`) | 588/588 | 0.8242 / 1.9799 | 5.67 / 15.75 | `1.3362 -> 1.0304` `[0.0244, 0.0236]` | `[1939770, 9034, 73, 0]` / 1,749,213 / 78.61% |
| `展厅-b4` | **490.43** | **55.73** | 15.26 (重叠于 **21.62**) | **85.01 (`7.93`)** | 588/588 | 0.8237 / 1.9794 | **5.60 / 15.76** | `1.3333 ->` **`1.0195`** `[0.0245, 0.0237]` | `[1932745, 15965, 180, 0]` / 1,661,898 / 78.39% |
| `电力-b2` | — | 191.01 | 29.81 / — | 161.07 (`10.08`) | 740/740 | 0.5137 / 1.4922 | 10.47 / 65.40 | `0.9482 -> 0.8004` `[0.0351, -0.0346]` | `[2348920, 130257, 17829, 311]` / — / 93.20% |
| `电力-b3` | 762.42 | 190.21 | 31.76 / — | 166.15 (`19.96`) | 739/740 | 0.5182 / 1.4948 | 7.52 / 67.13 | `0.9432 -> 0.8063` `[0.0098, -0.0098]` | `[2456792, 35805, 4578, 113]` / 2,223,477 / 95.10% |
| `电力-b4` | **692.33** | **149.64** (`-21.3%`) | **21.62** (重叠于 **32.58**) | **138.22 (`0.57`, `-97.1%`)** | **740/740** (`rig_rescue 3/3`) | 0.5145 / 1.4900 | **7.06** / 68.27 | `0.9386 ->` **`0.7864`** **`[0.0350, -0.0346]`** | `[2422410, 64361, 10360, 185]` / 2,083,820 / 94.75% |

> 注：`static_masks` 数值等价性验证——`电力-b4` 室外天空细化 `sky.edge_to_sky_pixels = 83,312,348`（740 图）对比 `电力-b3` `83,283,327`（739 图），差异 `+0.035%`（约对应新增救回帧 `00249-L`）；`b4` 阶段回读 `Export readback` 耗时分别为 `1.21 s` / `2.32 s` / `2.20 s`。

- **三场景下游 LichtFeld-Studio 3DGS 实训对照（RTX 4090，`--headless --eval --perf-bench`，全部 `rolling_shutter_cameras == K/N`）**：

| 场景 / 工作目录 | 步数 | PSNR (dB) | Aligned PSNR | SSIM (raw/al.) | LPIPS (raw/al.) | Eval Diffuse (PSNR/SSIM/LPIPS) | Normal (°) | Depth AbsRel | 用时 / 稳态 / 显存 / 点数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `小场景` (`work/小场景-lfs-b2`) | 20k | 24.4130 | 25.3435 | 0.7936 / 0.8104 | 0.2889 / 0.2861 | 21.8803 / 0.7648 / 0.3057 | 13.3199 | 0.0108 | `391.76 s` / `19.41 ms/it` / `14599.5 MiB` |
| `小场景` (`work/小场景-lfs-b3-exp`) | 20k | 24.3391 | 25.2476 | **0.7938 / 0.8107** | **0.2886 / 0.2858** | 21.7767 / 0.7640 / 0.3054 | 13.5404 | 0.0126 | `369.75 s` / `18.39 ms/it` / `14569.5 MiB` |
| `小场景` (`work/小场景-lfs-b4`) | 20k | 23.9736 | 25.1964 | 0.7851 / 0.8064 | 0.2924 / 0.2886 | 21.5728 / 0.7554 / 0.3098 | 13.3727 | **0.0111** | `371.40 s` / `18.46 ms/it` / `14545.5 MiB` / `2,497,598` |
| `展厅` (`work/展厅-lfs-b2`) | 29k | 25.5354 | 26.2276 | 0.8347 / 0.8492 | 0.2818 / 0.2787 | 23.3220 / 0.8193 / 0.2934 | 14.2955 | 0.0097 | `606.13 s` / `20.72 ms/it` / `14569.5 MiB` |
| `展厅` (`work/展厅-lfs-b3`) | 29k | 25.5062 | 26.2050 | 0.8345 / 0.8489 | 0.2818 / 0.2786 | 23.3098 / 0.8192 / 0.2934 | 14.3487 | **0.0082** | `570.63 s` / `19.50 ms/it` / `14587.5 MiB` |
| `展厅` (`work/展厅-lfs-b4`) | 29k | 25.4534 | 26.1488 | 0.8335 / 0.8485 | 0.2828 / 0.2793 | 23.2059 / 0.8181 / 0.2945 | **14.2945** | 0.0087 | `614.18 s` / `20.92 ms/it` / `14571.5 MiB` / `2,596,502` |
| `电力` (`work/电力-lfs-b2`, 93 val) | 33k | 16.2289 | 16.5136 | 0.3992 / 0.4173 | 0.4818 / 0.4775 | 15.7031 / 0.3856 / 0.4886 | 23.0879 | 0.0215 | `1488.81 s` / `44.74 ms/it` / `16465.5 MiB` |
| `电力` (`work/电力-lfs-b3`, 739 reg) | 33k | 16.3459 | 16.6297 | 0.3975 / 0.4160 | 0.4836 / 0.4790 | 15.8432 / 0.3837 / 0.4906 | 23.6751 | 0.0214 | `1427.59 s` / `42.97 ms/it` / `16463.5 MiB` |
| `电力` (`work/电力-lfs-b4`, 93 val) | 33k | **16.2577** (`+0.029` vs b2) | **16.5997** (`+0.086` vs b2) | 0.3943 / 0.4144 | 0.4851 / 0.4803 | 15.7403 / 0.3806 / 0.4922 | **23.3851** (`-0.290°` vs b3) | 0.0216 | `1507.01 s` / `45.31 ms/it` / `16463.5 MiB` / `7,740,724` |

- **逐图与深入分析**：
  1. **`电力` 同 93 验证集严格对照（`b2 -> b4`）**：`b4` 实现 `740/740` 完整注册且验证集 `93` 张照片名集合与 `b2` 严格一致（`rolling_shutter_cameras = 93/93`）。逐图统计：`PSNR` **`53/93` 胜出（中位 `+0.0622 dB`）**、`Aligned PSNR` **`54/93` 胜出（中位 `+0.0599 dB`）**、`SSIM` **`54/93` 胜出**、`LPIPS` `43/93` 胜出；其中 `00031-L` 单帧大幅提升 **`+2.980 dB`**（Aligned **`+3.042 dB`**），验证集位移 max 由 `b2` `24.908 px` / `b3` `25.164 px` 降至 **`18.802 px`**；仅 4 帧（如 `00381-R` raw `-2.576` / aln `-0.833 dB`、`00103-L` raw `-2.225` / aln `-0.898 dB`）拉低了全局平均 SSIM，而大部分视角均取得稳定正收益。
  2. **P1.4 权重重平衡效果验证**：`电力-b4` 将中远景 L1/L2/L3 点数相对 `b3` 恢复 `+80% / +126% / +64%` 后，`Normal (°)` 从 `b3` 的 `23.6751°` 改善至 **`23.3851°`**；`小场景` `tier_points` 恢复至 `b2` 水平（`[1834392, 39636, 3, 0]`），`00167-L` 相对 `b3-exp` 反弹 **`+2.288 dB`**（Aligned **`+2.939 dB`**），全局 `Depth AbsRel` 从 `0.0126` 恢复至 **`0.0111`**。
  3. **`小场景-b4` raw PSNR 差异归因**：手持异步强抖动场景上，从零重建带来小幅随机位姿与逐帧卷帘转角波动（全场景中位 `dC = 8.77 mm`、`dAng = 0.1115°`；差值最大帧 `00127-L` `dC = 14.66 mm`、`dRot = 0.198°` 致 raw `-3.146 dB` 而 Aligned 仅 `-0.379 dB`），并非导出或 P1.4 退化；经位姿对齐后 `Aligned PSNR` 收敛到 `25.1964 dB`。
  4. **P2.1 导出收益与可继续压缩观察**：三场景导出阶段全面提速，`电力` 总时长从 `762.42 s` 降至 **`692.33 s`**（`static_masks -21.3%`，`supervision.result_write_wait -97.1%`，`las_project 21.62 s` 100% 重叠在 `photos and masks` 内）。日志另观察到在 `电力-b4` 上 `ExportSupervision` 起始会等待 `ExportLasPly` 完成 `80.7M` 点扫描并产出 `roi_provider` 才加载 MoGe-2；若后续继续深挖导出并发，可将 `roi_provider()` 推迟到 `ComputeOutOfBoxGrid`/写盘前再等待。

- **未验证项**：
  1. 未额外基于 `work/小场景-b2.work` 冻结同位姿重跑 `-b4-exp` + `lfs-b4-exp` 对照；当前结论由从零完整全流程（含 `00167-L` 恢复 `+2.288 dB` 与 `Depth AbsRel 0.0126 -> 0.0111`）支撑。
  2. `ExportSupervision` 中延迟等待 `roi_provider()` 以与 MoGe-2 推理重叠的进一步优化未纳入本批实现。

---

### Batch 5：结构确定性 + CTest 核心单测底座 + 卷帘/IMU 物理耦合精修

- **代码改动摘要**：
  - **5.1 结构确定性与 CUDA FP64 小问题求解**：`src/sfm/shutter.cpp`（`RescueRigFrames` `raw_edges` 全字段破平排序、`cand_tracks` 改用 `std::map`）、`src/geometry/photometric.cpp`（`cands`/`seq`/`obs` 排序补充二级键）、`src/geometry/static_masks.cpp`（`clip_cand`/`samples`/`cand` 排序补充破平键）与 `src/sfm/reconstruction.cpp`（`BuildRelativeRotationPriors` 补充 `a < b`）；`src/sfm/optimization.cpp` 将 `use_mixed_precision_solves` 限制为 `schur_cols > 5000`，消除小规模标定块（`sfm.json` Step 15 `focal`，104 图、`schur_cols = 640`）FP32 混合精度导致的双轨数值分叉。
  - **5.2 CTest 核心单测底座与 `RigExtrinsic` 修复**：`CMakeLists.txt` 拆出 `geosunpre_core` 静态库与 `geosunpre_tests`（`tests/unit_tests.cpp`），`tools/windows/build.ps1 -Tests` 编译并跑 `ctest --output-on-failure`；7 项核心单测全过（`1/1`，`1.21 sec`：`CameraKB8_ProjectRayAndJacobian`、`SO3_RodriguesAndLeftJacobian`、`ShutterMotion_RoundtripAndSyntheticBA`、`RefineTrackPoint_DampingAndNearParallel`、`RigExtrinsic_SyncAndAsyncWithOutliers`、`AdaptiveTrainerConfig_ScalingAndVramCap`、`ShutterMotion_JsonRoundtrip`）。同步修复 `src/sfm/optimization.cpp` 中 `RigExtrinsic` pass-0 外参初值：改用 `5° / 0.25 m` 最高一致核心后再做 `1° / 5 cm` 收紧，避免 `15%` 极端异常帧拉偏初值 `>1°`。
  - **5.3 卷帘与 IMU 物理耦合精修**：`ReadExposureKinematics` 支持动态读出半窗 `half_window_s[2]`（`[5, 25] ms`）；`Optimize` / `ImuShutterRotation` 支持按镜头配置 `imu_shutter_sigma[2]`；`PolishAcceptedShutter` 基于去畸变后位姿重估严格共享 `EstimateImuTimeOffset`、按 `0.5 * |readout[c]|` 重采读出窗运动学、按高解释率（`>= 0.40` 且样本 `>= 20`）残差 MAD 收紧 `imu_shutter_sigma`（`[0.04°, 0.15°]`），并在 polish BA 后调用 `UpdateImageVelocity` 刷新终态速度供 `RectifyModel` 使用。

- **`小场景` 确定性复跑验证（同前端缓存从零执行 `sfm -> align -> shutter`，`work/小场景-b5-fp64` vs `work/小场景-b5-fp64-det`）**：

| 阶段文件 | 修复前最大平移漂移 (`use_mixed_precision_solves=true`) | 修复后 `dC` med / p90 / max (`schur_cols <= 5000` 纯 FP64) | 修复后 `dAng` |
| --- | --- | --- | --- |
| `visual.bin` | `27.091 mm` | `0.000 / 0.000 / 0.000 mm` | `0.0000°` |
| `aligned.bin` | `4.517 mm` | `0.001 / 0.004 / 0.005 mm` | `0.0000°` |
| `shutter.bin` | `2.562 mm` | `0.000 / 0.000 / 0.001 mm` | `0.0000°` |

- **`小场景` 共享单时差 vs `per_lens` 独立时差消融（RTX 5070 Ti，20k 步）**：

| 方案 / 目录 | 预处理指标（重投影 / val / readouts / 时差修正） | PSNR (dB) | Aligned PSNR | SSIM (raw/al.) | LPIPS (raw/al.) | Eval Diffuse |
| --- | --- | --- | --- | --- | --- | --- |
| `per_lens`（否决：`小场景-b5-fp64` / `lfs-b5`） | `0.6757 / 1.7076 px`，`val 1.1230 -> 0.8735 px`，`[-0.04126, 0.03774] s`，`[5.5, 0.0] ms` | `23.8258` | `25.1196` | `0.7824 / 0.8057` | `0.2946 / 0.2901` | `21.4916 / 0.7527 / 0.3116` |
| **`shared`（保留：`小场景-b5-shared` / `lfs-b5-shared`）** | `0.6743 / 1.7081 px`，`val 1.1230 -> 0.8690 px`，`[-0.04096, 0.03750] s`，`offset used=false` | **`23.8700`** | **`25.1655`** | **`0.7833 / 0.8070`** | **`0.2931 / 0.2888`** | **`21.5189 / 0.7534 / 0.3104`** |

- **三场景预处理实测与 `check` 回读验收（Batch 5 定稿）**：

| 场景 / 目录 | 耗时 | 注册 / 观测 / 点数 | 重投影 med/p90 (`px`) | LAS `p2p` / `plane_after` (`mm`) | Shutter 关键读出参数与 `check` |
| --- | --- | --- | --- | --- | --- |
| `小场景` (`work/小场景-b5-shared`) | `123.87 s`（`shutter->export`，复用 `b5-fp64` 确定性 `align`；从零全流程 `b5-fp64` `282.28 s`） | `296/296` / `403,329` / `120,553` | `0.6743 / 1.7081` | `9.42 / 27.50` \| `4.42 / 15.95`（reassoc `4.36 / 15.31`） | `val 1.1230 -> 0.8690 px`，`half_window=[19.46, 18.02] ms`，`sigma=[0.15, 0.15]°`，`offset used=false`，`check=true` |
| `展厅` (`work/展厅-b5`) | `594.35 s`（从零全流程） | `588/588`（`rig_rescue 2/2`） / `773,190` / `156,276` | `0.8243 / 1.9757` | `5.68 / 17.06` \| `5.53 / 16.80`（reassoc `5.48 / 16.07`） | `val 1.3299 -> 1.0127 px`，`readout=[0.02467, 0.02380] s`，`explained=[0.9602, 0.9512]`，`half_window=[12.20, 11.81] ms`，`sigma=[0.0753, 0.0773]°`，`offset=-13.5 ms (0.340°->0.249°)`，`recolor 78.40%`，`check=true` |
| `电力` (`work/电力-b5`) | `766.55 s`（从零全流程） | `740/740`（`rig_rescue 6/6`） / `346,799` / `113,783` | `0.5133 / 1.4871` | `6.62 / 62.32` \| `5.28 / 23.46`（reassoc `5.06 / 21.70`） | `val 0.9417 -> 0.7905 px`，`readout=[0.03568, -0.03518] s`，`explained=[0.8318, 0.8362]`，`half_window=[17.70, 17.51] ms`，`sigma=[0.15, 0.15]°`，`offset=5.5 ms (0.144°->0.103°)`，`recolor 94.76%`（`2368968/2500000`），`check=true` |

- **三场景下游 LichtFeld-Studio 3DGS 实训对照（注：Batch 5 运行于 `RTX 5070 Ti 16275 MB`，Batch 4 基线运行于 `RTX 4090 23.99 GiB`；耗时/`ms/it`/显存不可跨卡直接横比，`configs/trainer.json` 冻结一致，`rolling_shutter_cameras == K/N`）**：

| 场景 / 工作目录 | 步数 | PSNR (dB) | Aligned PSNR | SSIM (raw/al.) | LPIPS (raw/al.) | Eval Diffuse (PSNR/SSIM/LPIPS) | Normal (°) | Depth AbsRel | 用时 / 稳态 / 显存 / 点数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `小场景` (`work/小场景-lfs-b4`, RTX 4090) | 20k | 23.9736 | 25.1964 | 0.7851 / 0.8064 | 0.2924 / 0.2886 | 21.5728 / 0.7554 / 0.3098 | 13.3727 | 0.0111 | `371.40 s` / `18.46 ms/it` / `14545.5 MiB` / `2,497,598` |
| `小场景` (`work/小场景-lfs-b5-shared`, RTX 5070 Ti) | 20k | 23.8700 | 25.1655 (`-0.031`) | 0.7833 / **0.8070** | 0.2931 / 0.2888 | 21.5189 / 0.7534 / 0.3104 | 13.4014 | 0.0123 | `578.67 s` / `28.75 ms/it` / `6638.8 MiB` / `2,496,000` |
| `展厅` (`work/展厅-lfs-b4`, RTX 4090) | 29k | 25.4534 | 26.1488 | 0.8335 / 0.8485 | 0.2828 / 0.2793 | 23.2059 / 0.8181 / 0.2945 | 14.2945 | 0.0087 | `614.18 s` / `20.92 ms/it` / `14571.5 MiB` / `2,596,502` |
| `展厅` (`work/展厅-lfs-b5`, RTX 5070 Ti) | 29k | 25.4240 | **26.1919** (`+0.043`) | 0.8318 / **0.8487** | 0.2833 / 0.2797 | **23.2413** / 0.8167 / 0.2949 | 14.3008 | 0.0097 | `906.24 s` / `31.05 ms/it` / `8130.8 MiB` / `2,596,816` |
| `电力` (`work/电力-lfs-b4`, RTX 4090, 93 val) | 33k | 16.2577 | 16.5997 | 0.3943 / 0.4144 | 0.4851 / 0.4803 | 15.7403 / 0.3806 / 0.4922 | 23.3851 | 0.0216 | `1507.01 s` / `45.31 ms/it` / `16463.5 MiB` / `7,740,724` |
| `电力` (`work/电力-lfs-b5`, RTX 5070 Ti, 93 val) | 33k | **16.4069** (`+0.149`) | **16.6715** (`+0.072`) | **0.4047 / 0.4219** | **0.4797 / 0.4756** | **15.8713 / 0.3903 / 0.4866** | 23.5378 | 0.0237 | `1892.25 s` / `57.11 ms/it` / `13559.8 MiB` / `7,746,678` |

- **关键结论**：
  1. **确定性与单元测试底座达标**：消除容器/排序破平漏洞并把 `schur_cols <= 5000` 切回纯 FP64 后，多阶段复跑归零到亚微米/零角度级；CTest `7/7` 单测在 `1.21 s` 内覆盖核心几何与刚体配准逻辑，并顺手消除了 `RigExtrinsic` 在高异常率下的初值偏差。
  2. **动态读出窗 + 共享单时差重估有效提升多场景精度**：`展厅` 通过 `polish` 共享时差重估（`-13.5 ms`）与 `MAD` 收紧 `sigma`（`[0.0753°, 0.0773°]`）将 `Aligned PSNR` 推高至 `26.1919 dB`（`displacement med 0.303 px / max 4.709 px`，`Eval Diffuse +0.035 dB`）；`电力` 在共享 `+5.5 ms` 重估与动窗运动学协同下，raw PSNR 提升 **`+0.149 dB`**、`Aligned PSNR` 提升 **`+0.072 dB`**（`16.6715 dB` 创 Batch 2–5 新高）、`SSIM` 提升 **`+0.0104 / +0.0075`**（验证集最大位移由 `18.802 px` 降至 **`15.485 px`**）、`Eval Diffuse +0.131 dB`。
  3. **物理约束边界确认**：异步双鱼眼硬件在 `RigLink` 强外参耦合下必须严格保持共享单一 IMU 时差；`per_lens` 独立时差已正式归档为否决方案。

- **未验证项**：
  1. 未针对 `Batch 6` 目标的“原图 7×7 局部亚像素轨迹精化”或 `configs/trainer.json` 漫反射/颜色正则开展实验（按规划留待 Batch 6 / Batch 7 依次验证）。

---

### 架构基础重构（2026-12-01）：跨平台 / Slang 预备与轻依赖单向 DAG 分层

- **改动概要**：
  1. **Layer 0 `src/core/`**：新建 `build_info.h`、`runtime.{h,cpp}`（`DynamicLibrary`、`WorkLock`、`PathContains`、`PlatformLibraryPath`、`SrgbToLin`，收拢 `_WIN32`/`<Windows.h>`/`<psapi.h>` 并提供 POSIX 分支）与零 OpenCV 的 `image.{h,cpp}`（`PixelType`、`ImageReadMode`、`ImageView`、`Image`、`ResizeWeights`）；提供内部桥接 `image_cv.h`（`ToCvType`、`ViewCvMat`、`FromCvMat`、`AsCvMat`、`AsCvMatConst`、`ToCvMat`、`OpenCvThreadsGuard`）供尚未重写为 Slang/纯 C++ 的 `.cpp` 使用，删除旧 `src/app/runtime.{h,cpp}` 与 `src/app/build_info.h`。
  2. **Layer 1 `src/gpu/`**：新建不透明 GPU 接缝 `device.h`（`Vec3i`/`Vec3f`/`alignas(16) Vec4f`/`Vec3d`、`ComputeStream`/`ComputeEvent`/`DeviceBuffer`/`HostBuffer`、`Copy*`/`Memset*`/`QueryDeviceMemory`/`GpuInfo`）与 `device_cuda.{h,cpp}`；将推理与内核迁入 `gpu/inference.h`、`gpu/inference_trt.cpp`（复用 `DynamicLibrary` + `PlatformLibraryPath`）、`gpu/keypoints_cuda.cu`、`gpu/preprocessing.h`、`gpu/preprocessing_cuda.cu`、`gpu/supervision_kernels.h`、`gpu/supervision_cuda.cu`（含向量布局 `static_assert`），删除旧 `frontend/{inference.*,kernels.cu,preprocessing.*}` 与 `geometry/supervision_kernels.*`。
  3. **Layer 2+ 去 OpenCV 头文件与 SfM 拆分**：清除全部公共头文件中对 `opencv2/`/`cv::` 的暴露；`src/sfm/shutter.cpp` 拆为 `shutter_internal.h` + `shutter.cpp`（1,303 行）+ `rig_rescue.cpp`（963 行）；`src/sfm/reconstruction.cpp` 拆为零 OpenCV 的 `sfm_internal.h` + `verification.cpp`（1,151 行）+ `guided.cpp`（608 行，零 OpenCV）+ `reconstruction.cpp`（1,668 行）；`CMakeLists.txt` 改为条件 `if(MSVC)`/`if(WIN32)` 与 `$<$<PLATFORM_ID:Linux>:dl>`；`tests/unit_tests.cpp` 扩充至 11 项（新增 `CoreImage_CreateViewAndCvRoundtrip`、`CorePlatform_PathContainsAndSrgbToLin`、`GpuDevice_BufferStreamCopyRoundtrip`、`CameraMask_PureCoreImageOutput`）。

- **工程与实景零回归验证**：
  - **7 项红线边界审计**：`opencv2/` 头文件（除 `image_cv.h`）、`cuda_runtime` 头文件（除 `device_cuda.h`）、`src/gpu/` 外直接 CUDA 调用、`inference_trt.cpp` 外 `nvinfer1::`、允许列表外 `_WIN32`/`Windows.h`/`psapi.h`、非 `app/` 引用 `app/`、`io/`/`geometry/` 引用 `frontend/` 全部 **`0` 违规**。
  - **构建、单测与模型自检**：`.\tools\windows\build.ps1 -Tests` Ninja Release `/W4` **0 错误、0 新增警告**；`geosunpre_tests.exe` **11/11 `[PASS]`**（`1.48 sec`）；`geosunpre check-models --models models` 5 个 TensorRT 引擎加载与推理通过（`identity_matches: 3072`、`geometry_valid_pixels: 306937`、`"passed": true`）。
  - **`小场景` 端到端比对（`work/小场景-arch` 复用 `work/小场景-b5-shared.work` 前端缓存，运行 `sfm -> align -> shutter -> cleanup -> export -> check`）**：

| 对比维度 | `work/小场景-b5-shared`（重构前定稿） | `work/小场景-arch`（重构后实测） | 差异 / 状态 |
| --- | --- | --- | --- |
| `visual.bin` | `296/296`，`171,985` 点 | `296/296`，`171,985` 点 | `dC_max = 0.000039 mm`，`dAng_max = 0.000007°` |
| `aligned.bin` / `p2p` | `296/296`，`9.4201 / 27.4991 mm` | `296/296`，`9.4201 / 27.4981 mm` | `dC_max = 0.002107 mm`，`dAng_max = 0.000013°` |
| `shutter.bin` / `readout_s` | `[-0.0409623, +0.0375023] s`，`plane_after 4.4234/15.9505` | `[-0.0409625, +0.0375025] s`，`plane_after 4.4227/15.9503` | `dC_max = 0.010659 mm`，`dAng_max = 0.000131°`（`polish 4.3640/15.3120 mm`） |
| 交付稀疏点数 / 观测数 | `120,553` / `403,329` | `120,552` / `403,327` | `-1` 阈值边界点（`geosunpre check passed: true`） |
| 交付重投影 `med / p90` | `0.674342 / 1.708241 px` | `0.674335 / 1.708237 px` | 等价（`-0.000007 px`） |
| 监督体素 / 图像 | `207,690,048 px` / `296` | `207,665,407 px` / `296` | `-0.012%`（`check passed: true`） |

- **未验证项**：
  1. 本机仅完成 Windows Ninja + MSVC + CUDA 12.8 构建与运行验证；POSIX/Linux 分支（GCC/Clang 与 `dlopen`/`flock`）尚未在 Linux 环境原生编译验证。

---

### 彻底移除 OpenCV 依赖（2026-12-02）：独立轻量编解码 + 纯 C++ 图像算子 + 纯 Eigen 几何求解

- **改动概要**：
  1. **依赖瘦身与构建系统**（[dependencies.cmake](../dependencies/dependencies.cmake)、[CMakeLists.txt](../CMakeLists.txt)）：彻底移除 `OpenCV 4.12.0`（`opencv_core`/`imgproc`/`imgcodecs`/`calib3d`）；改用 `zlib 1.3.1`（`zlibstatic` + `ZLIB::ZLIB` alias）+ `libpng 1.6.44`（`png_static`）+ `libjpeg-turbo 3.0.4`（因上游禁止 `add_subdirectory()`，改用 `ExternalProject_Add` 构建并导入 `jpeg-static`）。
  2. **纯 C++17 图像算子与独立编解码**（[image.h](../src/core/image.h)、[image_ops.h](../src/core/image_ops.h)、[image_ops.cpp](../src/core/image_ops.cpp)、[scene.cpp](../src/io/scene.cpp)、[crop.cpp](../src/io/crop.cpp)）：
     - 删除 `src/core/image_cv.h`（去除全部 `AsCvMat`/`FromCvMat`/`OpenCvThreadsGuard`）。
     - 在 `image_ops.{h,cpp}` 实现 `CountNonZero`、`BoundingRect`、`FindNonZero`、`Crop`、`CopyMakeBorder`、`ReduceMaxCols`/`ReduceMaxRows`、`SplitChannels`、`SwapRedBlue*`、`BgrToGray`、`Resize`（`Nearest`/`Linear`/精确面积重叠权重 `Area`）、`Erode`/`Dilate`/`MorphClose`（$O(WH)$ 单调队列矩形滑窗 + 与 OpenCV `MORPH_ELLIPSE` `cvRound` 严格一致的 `std::nearbyint` 椭圆核）、`ConnectedComponentsWithStats`（4/8 连通 + 面积/外接框/质心）、`BoxFilterF32`/`F64`、`GaussianBlurF32`、`Sobel3x3F32`、`MagnitudeF32` 与 Felzenszwalb–Huttenlocher 两遍精确 $O(WH)$ `DistanceTransformL2`。
     - `scene.cpp` 与 `crop.cpp` 迁移至原生 `libjpeg-turbo`（`JCS_EXT_BGR`/`JCS_GRAYSCALE`/`scale_denom=2,4`）+ `libpng`（U8 1/3 通道及大端交换 U16 16-bit PNG）。
  3. **纯双精度 Eigen 几何求解与全业务迁移**（[solvers.h](../src/geometry/solvers.h)、[solvers.cpp](../src/geometry/solvers.cpp)、[verification.cpp](../src/sfm/verification.cpp)、[reconstruction.cpp](../src/sfm/reconstruction.cpp)、[frontend.cpp](../src/frontend/frontend.cpp)、[monocular.cpp](../src/geometry/monocular.cpp)、[photometric.cpp](../src/geometry/photometric.cpp)、[supervision.cpp](../src/geometry/supervision.cpp)、[static_masks.cpp](../src/geometry/static_masks.cpp)、[main.cpp](../src/app/main.cpp)）：实现基于单位视线射线的 Persson–Nordberg Lambda Twist `SolveP3P` 与 4 候选射线中点手性 `RecoverEssentialPose`，彻底摆脱广角鱼眼投影失真对透视像素解算器的依赖。
  4. **单测扩展与首轮核查修复**：`tests/unit_tests.cpp` 扩展至 **13 项**（`CoreImage_CodecJpegPng16BitRoundtrip`、`CoreImageOps_ResizeMorphCcBoxSobelDistance` 含 5×5 椭圆 17 像素核校验、`Solvers_LambdaTwistP3PAndRecoverPose` 校验 >100° 广角旋转/平移误差 `< 1e-8`）。首轮全流程 `work/小场景-noopencv`（`277.86 s`, `296/296` 通过 `check`）中发现 `MorphEllipseU8` 原先使用 `std::floor` 使 5×5 椭圆缩水为 13 像素并导致 `joint` 因位移 p90 `0.1049 m > 0.100 m` 拒绝对齐、预对齐 `p2p = 13.93 mm`；同时发现 `frontend.cpp` `clipped_shadows` 遗漏计数。修正为 `std::nearbyint` 并补齐计数后重跑 `work/小场景-noopencv-v2` 完全收敛。

- **工程审计、单测与从零端到端实景验证（`小场景` 296 图）**：
  - **零 OpenCV 与 7 项边界审计**：扫描 `src/`、`tests/`、`CMakeLists.txt`、`dependencies/dependencies.cmake`，OpenCV 头文件/类型/宏/链接库残留 **`0`**（仅保留 `supervision.cpp` JSON 契约字符串字面量 `"opencv_camera"`）；7 项跨层接缝违规 **`0`**。
  - **构建与单测**：`.\tools\windows\build.ps1 -Tests` Ninja Release `/W4` **0 错误、0 新增警告**；`geosunpre_tests.exe` **13/13 `[PASS]`**（`1.49 sec`）；`geosunpre check-models` `"passed": true`（`identity_matches: 3072`）。
  - **从零全流程实景对比（`input\小场景` -> `work\小场景-noopencv-v2` vs `work\小场景-b5-shared` / `work\小场景-arch`）**：

| 指标 | `work/小场景-b5-shared` (OpenCV 基线) | `work/小场景-arch` (架构重构) | `work/小场景-noopencv-v2` (零 OpenCV) |
| --- | :---: | :---: | :---: |
| 从零总耗时 / `shutter` 阶段耗时 | `282.28 s` (`b5-fp64`) | — | **`257.23 s`** / **`13.30 s`** (`shutter`) |
| 最终注册数 / `geosunpre check` | `296/296` / `passed: true` | `296/296` / `passed: true` | **`296/296` / `passed: true`** |
| SAM3 语义统计 (`persons / rim / shadows / clipped / skies / bridges / pockets`) | `539 / 117 / 90 / 30 / 131 / 4124 / 23` | `539 / 117 / 90 / 30 / 131 / 4124 / 23` | **`539 / 117 / 90 / 30 / 131 / 4124 / 23`**（完全一致） |
| 交付稀疏点数 / 观测数 | `120,553` / `403,329` | `120,552` / `403,327` | `119,908` / **`415,614`** |
| 交付重投影 `median / p90 (px)` | `0.67434 / 1.70824` | `0.67433 / 1.70824` | `0.68949 / 1.73262` |
| `align` LAS `point_to_plane_m` `med / p90 (mm)` / `joint` | `9.42 / 27.50` / `accepted` | `9.42 / 27.50` / `accepted` | **`6.09 / 20.56` / `accepted`** |
| `shutter.plane_after_m` `med / p90 (mm)` | `4.42 / 15.95` | `4.42 / 15.95` | **`3.88 / 14.25`** |
| 监督有效深度像素 / `sky_promoted` | `207,690,048` / `734` | `207,665,407` / `734` | `207,573,134` / `550` |

- **未验证项**：
  1. 本次仅完成 Windows + MSVC + Ninja + CUDA 12.8 构筑与 `小场景` 从零端到端回归，尚未跑 `展厅`/`电力` 实景及 Linux 原生编译与下游 3DGS 训练对比；`crop.cpp` 在 MSVC 下存在既有的 `JpegError`/`_setjmp` 警告（`C4324`/`C4611`，`scene.cpp` 同源写法亦产生该提示）。

