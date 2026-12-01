# GeosunPre 后续优化路线图

本文档基于 Batch 1（导出侧）与 Batch 2（前端 ROI + SfM 几何引导 + 主点标定；`LoMa-B` vs `LoMa-R` A/B）的已验证结论，整理下一步优先级清晰的演进计划与已否决方向，避免重复试错。

## 当前基线（Batch 1 + Batch 2 完成态）

- **单主线模型包**：保持 `LoMa-B` + `DaD` + `MoGe-2` + `SAM3`（[models.md](models.md) 与 `models/` 不变）。
- **已验证能力**：
  - 导出侧：运动模糊/抖动帧连续降权、自适应 2.5 cm 近景 LAS 体素与确定性重要度抽稀、分级监督边界（动态 `4 px` / 天空 `1 px`）与室外盒外远景忽略；`小场景` 20k 3DGS PSNR `+0.122 dB` / 深度 AbsRel `-14.5%` / 耗时 `-6.0%`，`展厅` 29k 3DGS 深度 AbsRel `-8.0%` / 峰值显存 `-92 MiB`。
  - 重建侧：`FeatureRoi` 主点居中方形鱼眼 ROI + GPU 掩码峰值过滤、`realign_to_navigation` + 跨镜头枢纽种子 + 增长期 `"principal"` 解锁、停滞期 `GuidedRegisterStalled` 与单遍线性 `PointDescriptors` 驱动的 `GuidedDensifyTracks`；`电力` 从 `721/740` 提升至 **`740/740`** 完整注册且 `point_to_plane_m` 中位数由 `2.79 cm` 降至 **`1.05 cm`**、`展厅` 在 SfM 内即达 **`588/588`**（`reprojection_px` `0.895 -> 0.824 px`）。

---

## P0：近期高确定性收敛项

### [已完成] P0.1 补齐 Batch 2 验证闭环
- **内容**：
  1. `小场景-b2` 从零完整回归通过 `check`（`296/296`，`reprojection_px 0.6810 / 1.7235 px`，`align p2p 6.57 / 21.18 mm`，`shutter val 1.1056 -> 0.8714 px`）。
  2. 完成下游定制 LichtFeld-Studio 3DGS A/B：`展厅-lfs-b2`（29k，`25.5354 dB`，`+0.1803 dB`）、`小场景-lfs-b2`（20k，`24.4130 dB`，`+0.2261 dB`）、`电力-lfs-b2`（33k 基线，`16.2289 dB`，`Depth AbsRel 0.0215`），结果已写入 [experiments.md](experiments.md)。

### [已完成] P0.2 大规模终局 `BA principal` CUDA Cholesky 数值稳定性优化
- **改动**：在 `src/sfm/optimization.cpp` 中为 `Progress` 增加 `invalid_steps` 计数；`use_cuda_dense && use_mixed_precision_solves` 累计 `4` 次无效步且仍有剩余迭代时以 `USER_SUCCESS` 提前收口并热态晋升至 CUDA FP64 `DENSE_SCHUR` 续算，同时合并两阶段摘要。
- **验证结果**：`电力-b3` 终局 `principal BA` 从 `98 iters / 52.71 s / 50 inval` 降至 `28 iters / 20.39 s / 4 inval`（`-61%` BA 用时，`mp_fb = true`），零 `Spotrf` 刷屏失败，通过 `check`。

### [已完成] P0.3 `GuidedRegisterStalled` 邻域局部偏置预筛补偿
- **改动**：在 `src/sfm/reconstruction.cpp` 中为 `GuidedRegisterStalled` 的 `P_pred` 2D-3D 投影预筛引入局部邻域中位位置偏置 `delta_C`（clamp `0.35 m`，`0.50 m` 内至少 `3` 邻）与同镜头局部旋转偏置 `delta_r`（clamp `3°`，`5°` 内至少 `3` 邻），同时传给 `SolvePnPKnownRotation` 的仍为未偏置 `R_pred` 与 `positions[id]`，完整保留 `NavigationGate = 0.25 m` 硬门限。
- **验证结果**：三场景均通过 `check`（`小场景 296/296`、`展厅 588/588`、`电力 739/740`，`rig_rescue 4/4`）。

### P0.4 `<64` 图增量 BA `SPARSE_SCHUR` 早停分叉稳定性（新增观察项）
- **现状依据**：Batch 3 验证中，`小场景-b3` 在 `<64` 图增量 BA 阶段（CPU `SPARSE_SCHUR`，`ba_workers=8`）因 Ceres 多线程浮点和差异于第 `2` 步提前触发 `Parameter tolerance reached`（`cost 12493.46` vs b2 第 `7` 步 `10111.06`），导致最终观测数偏少（`507,662` vs `525,611`）与单帧卷帘角偏移（`00119-L / 00111-L`）。
- **改动方向**：排查 `<64` 图小规模 BA 的 Ceres 线程数与 `parameter_tolerance` 收敛稳定性，消除偶发 2 步早停分叉；同时针对 `电力-b3` 单一未注册帧 `00249-L` 排查其特征/几何退化原因。

---

## P1：中期直击 3DGS 重建质量上限

### [已完成] P1.1 光度校准边缘羽化与残差异常抑制
- **改动**：在 `src/geometry/static_masks.cpp` 中保留二值 `masks/` 锐利截断的同时，对写盘前的 `w_<id>.png`（`320` 网格）有效域内瞬态 `0` 边界执行 `cv::distanceTransform` 羽化（`PhotoTransientEdgeFeatherPx = 1.5`，`PhotoTransientEdgeMinWeight = 0.25`），并将规则同步写入 `StaticMaskRules()`。
- **验证结果**：`展厅-lfs-b3` 重点负向离群帧 `R/00047-R` 提升 `+0.706 dB`（`SSIM +0.0173 / LPIPS -0.0179`）。

### [已完成] P1.2 卷帘 `shutter` 轨迹抽样与长轨迹利用验证
- **改动**：在 `src/sfm/shutter.cpp` 的 `SelectScreenTracks` 中按轨迹长度降序筛选 `>=3` 视角轨迹（取前 `8000`），不足时对 `<24` 观察数图像按长度降序补足。
- **验证结果**：三场景卷帘校验指标正常收敛（`小场景` `1.1141 -> 0.8752 px`、`展厅` `1.3362 -> 1.0304 px`），全部通过 `check`。

### [已完成] P1.3 MoGe-2 SSI 监督细结构与高反表面保护
- **改动**：在 `src/geometry/monocular.cpp` 与 `src/geometry/supervision.cpp` 中新增 `ComputeLasDepthConfidence`（3×3 局部深度一致性 × 掠射角 × MoGe/LAS 法向一致性），加权 `FitFaceToLas` 与 `ApplyBilateralLasRefinement`，`DepthAlignment` 升级为 `"las_face_bilateral_v2"`。
- **验证结果**：三场景 LAS 深度中位绝对误差全面下降（`小场景 1.25 -> 1.18 cm`、`展厅 1.89 -> 1.84 cm`、`电力 2.03 -> 2.00 cm`），`展厅` 3DGS `Depth AbsRel` 降低 `15.5%`（`0.0097 -> 0.0082`）。

### [已完成] P1.4 大场景距离分段 LAS 近景自适应体素
- **改动**：在 `src/io/las.cpp` 中以 `corridor` 替换 `Aggregate::pad0`，采用 5 档距离分类（`<=5 m` 走廊权重 `1.45`，其余至 `50 m` 依次 `0.85/0.55/0.30/0.16`）；`ref_voxel_vertices >= las_cap` 时自动启用 `corridor_near_fine(_importance)`（`5 m` 内 `2.5 cm`），并在 `initialization.json` 导出 `corridor_*` 字段（不突破 `voxel_points_before_cap` 与 `max_cap`）。
- **验证结果**：`电力-b3` 从 `5 cm` 切换为 `2.5 cm` 走廊加密（`corridor_points = 2,223,477`，重着色 `93.20% -> 95.10%`），下游 3DGS 全集 `+0.1170 dB`（共有 28 验证视角 **`+0.3372 dB`**，`19/28` 胜出），三场景训练均提速 `4.1%–5.9%`。
- **后续微调项**：在保持近景加密收益的同时微调走廊与远景分档权重（`电力 tier_points=[2456792, 35805, 4578, 113]`），缓解 `电力` `Normal (°)` 微增（`23.09° -> 23.68°`）及 `小场景` 同位姿单帧 `00167-L` / `Depth AbsRel`（`0.0108 -> 0.0126`）回撤。

---

## P2：长期吞吐与模型演进

### P2.1 `export` 阶段流水线与 I/O 重叠加速
- **现状依据**：Batch 2 中 `电力` 与 `展厅` 的 `sfm` 已缩至 `103–134 s`，当前总耗时最大头已转移至 `export`（`展厅 200 s`、`电力 394 s`，其中 `Export static masks` 与 `ExportSupervision` 占约 85%）。
- **改动方向**：优化 `static_masks` 导出编码与 `ExportSupervision` 的图像解码/TensorRT batch 吞吐与读写并行，在不改数值输出的前提下压缩导出时间。

### P2.2 前端特征/匹配模型的演进准入门槛
- 若未来评估更新的关键点/描述子/匹配器模型（或针对鱼眼畸变微调版本），必须满足：
  1. 按 Batch 2 Stage 2 规范构建**独立隔离模型包**对比，禁止直接覆盖 `models/`；
  2. 在 `展厅`（同步高反室内）+ `电力`（室外重复纹理）+ `小场景`（异步强抖动）三套代表场景上同时检验 `imu_prior.pairs_rejected`、SfM/最终注册数、重投影与 LAS 对齐精度，再由下游 3DGS 决定是否切换单一主线。

---

## 已验证否决方向（不再重复投入）

| 否决方案 | 实测现象与结论 |
| --- | --- |
| 用 `LoMa-R` 替换 `LoMa-B` | `loma_R.pth` 变更了 `_descriptor` 322 个非计数参数及全部 matcher 权重；虽增加 `+6.6%–13.6%` 原始匹配，但在竖直双鱼眼 rig 与重复纹理路段将 IMU 拒收配对抬高 `+24.1%–33.3%`，两场景注册完整性（`588->586` SfM、`740->737` 最终）与重投影（`+0.01 px`）均弱于 `LoMa-B`，结论否决 |
| `GuidedDensifyTracks` 使用 64 槽 LRU 磁盘特征缓存 | 在 `展厅` 8 m 邻域含 150–250 图时缓存失效抖动，触发随机读盘导致运行 >22 min 挂死；已由单遍线性 `PointDescriptors` + `<= 16` 近邻取代（耗时 `6.7–7.2 s`） |
| 增量停滞时在锁死主点下连续执行 `1e-5` 严格 `"radial"` BA | 在主点先验偏差场景（`电力` `14 px`）加剧悬臂弯曲并破坏 `shutter` `per_image_validation` 验收，回退至 `592/740`；应直接解锁 `"principal"` BA |
