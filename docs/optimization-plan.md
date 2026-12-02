# GeosunPre 后续优化路线图

本文档仅维护当前主线基线快照、待推进批次（Batch 6–7）及已否决方向，避免重复试错；已完成的 Batch 1–5、架构分层与零 OpenCV 改造均已合并进主线与外部契约文档，详见 [experiments.md](experiments.md)。

## 当前基线（Batch 5 + 架构分层 + 零 OpenCV）

- **单主线模型包**：保持 `LoMa-B` + `DaD` + `MoGe-2` + `SAM3`（[models.md](models.md) 与 `models/` 不变）。
- **已合入主线能力（Batch 1–5）**：
  - 前端与 SfM：`FeatureRoi` 主点居中方形鱼眼 ROI + GPU 掩码峰值过滤、200 Hz IMU 手眼自标定与已知旋转验证/PnP/BA 先验、`realign_to_navigation` + 跨镜头枢纽种子 + 增长期 `"principal"` 解锁、停滞期 `GuidedRegisterStalled`（带局部偏置预筛）、单遍线性 `PointDescriptors` 驱动的 `GuidedDensifyTracks`、BA 伪早停根治（`parameter_tolerance=0` + `RefineTrackPoint` 阻尼 + `AddPoint` 距离界）、异步单侧抖动帧 `rig_rescue`、动态读出窗 + 共享单 IMU 时差重估与 MAD 收紧，以及 `schur_cols <= 5000` 纯 FP64 / 容器破平强确定性。
  - 导出与监督：运动模糊/抖动帧连续降权、自适应 2.5 cm 近景/5 m 走廊 LAS 体素与 5 档重要度抽稀、3 通道 Schur-Complement 光度校准与连续漫反射权重（`weights/`）、MoGe-2 室外天空融合 + 盒外远景忽略、LAS 平面法向与几何置信加权双边对齐（`las_face_bilateral_v2` / `las_surfel_robust_v1`）、以及异步 `las_project` + 稀疏局部引导滤波流水线提速。
- **架构与零 OpenCV 底座**：单向分层 `src/core/`（纯 C++17 `image_ops` + `runtime`）→ `src/gpu/`（不透明计算/TensorRT 接缝）→ 业务层；依赖切换为 `zlib 1.3.1` + `libpng 1.6.44` + `libjpeg-turbo 3.0.4`，几何求解使用纯双精度 Eigen `SolveP3P`（Lambda Twist）与 `RecoverEssentialPose`，`tests/unit_tests.cpp` 覆盖 13 项 CTest 单元测试。
- **三场景基准数据**：见 [experiments.md](experiments.md)（`小场景` `296/296`、`展厅` `588/588`、`电力` `740/740`）。

---

## 后续演进路线

> 约束边界：Batch 6 期间保持 `configs/trainer.json`、TensorRT `models/` 与下游 `LichtFeld-Studio` 冻结，确保预处理改动与 3DGS A/B 归因纯净。

### Batch 6（下一批）：全分辨率亚像素轨迹精化 + LAS 约束收口

- **6.1 原图 7×7 局部亚像素轨迹精化**：接入 `sfm` 终局 `principal BA` 前（`GuidedDensifyTracks` 之后），在不改变 `cache/features` 格式的前提下，对活跃多视角轨迹在原始图像上做归一化灰度/梯度局部亚像素对齐（限制位移 `<= 2 px`，严格降差且跨视一致采纳，预算 `+15–30 s`），突破 `1536` 推理分辨率的像素定位底噪。
- **6.2 LAS 几何约束刚度与对齐收口**：结合 Batch 5 实测继续核查 `align`/`shutter` 平面约束与主点自由度对位姿稳定性的影响。

### Batch 7（后续储备与可选跨仓项）

- **7.1 `configs/trainer.json` 独立调参批次**：针对 `Eval Diffuse` 偏暗问题评估 `sb_min_beta` / `sb_color_reg`，以及室内/室外分场景训练参数自适应。
- **7.2 吞吐深挖与大场景/低显存压测**：`ExportSupervision` 延迟等待 `roi_provider()` 与 MoGe-2 推理重叠、`static_masks` 与重复 LAS 扫盘优化、`> 1330` 图超大场景（超越 CUDA `DENSE_SCHUR` `schur_cols <= 12000`）BA 扩展与 `8 GB` 物理显存端到端验证。
- **7.3 室外薄结构/天空边缘与可选跨仓评估**：大步距室外场景天空贴边/细电线/镂空围栏监督策略及潜在跨仓接口评估。

### 长期准入门槛：前端特征/匹配模型演进（P2.2）

- 若未来评估更新的关键点/描述子/匹配器模型（或针对鱼眼畸变微调版本），必须满足：
  1. 构建**独立隔离模型包**对比，禁止直接覆盖 `models/`；
  2. 在 `展厅`（同步高反室内）+ `电力`（室外重复纹理）+ `小场景`（异步强抖动）三套代表场景上同时检验 `imu_prior.pairs_rejected`、SfM/最终注册数、重投影与 LAS 对齐精度，再由下游 3DGS 决定是否切换单一主线。

---

## 已验证否决方向（不再重复投入）

| 否决方案 | 实测现象与结论 |
| --- | --- |
| 用 `LoMa-R` 替换 `LoMa-B` | `loma_R.pth` 变更了 `_descriptor` 322 个非计数参数及全部 matcher 权重；虽增加 `+6.6%–13.6%` 原始匹配，但在竖直双鱼眼 rig 与重复纹理路段将 IMU 拒收配对抬高 `+24.1%–33.3%`，两场景注册完整性（`588->586` SfM、`740->737` 最终）与重投影（`+0.01 px`）均弱于 `LoMa-B`，结论否决 |
| `GuidedDensifyTracks` 使用 64 槽 LRU 磁盘特征缓存 | 在 `展厅` 8 m 邻域含 150–250 图时缓存失效抖动，触发随机读盘导致运行 >22 min 挂死；已由单遍线性 `PointDescriptors` + `<= 16` 近邻取代（耗时 `6.7–7.2 s`） |
| 增量停滞时在锁死主点下连续执行 `1e-5` 严格 `"radial"` BA | 在主点先验偏差场景（`电力` `14 px`）加剧悬臂弯曲并破坏 `shutter` `per_image_validation` 验收，回退至 `592/740`；应直接解锁 `"principal"` BA |
| 异步双镜头允许独立 `per_lens` IMU 时差 | 双镜头与 IMU 共享同一硬件时钟；放开独立 `per_lens` 时差会在 `RigLink` 强外参耦合下引入虚假 L/R 时差错位（如 `小场景` `[5.5, 0.0] ms`），导致部分帧（如 `00119-L`/`00111-L`）卷帘读出角被压扁并拉低 3DGS 指标（`PSNR 23.8258 -> 23.8700 dB`、`Aligned 25.1196 -> 25.1655 dB` 退回共享单时差即恢复）；结论严格保持共享单时差 `EstimateImuTimeOffset` |
