# GeosunPre 后续优化路线图

本文档基于 Batch 1（导出侧）与 Batch 2（前端 ROI + SfM 几何引导 + 主点标定；`LoMa-B` vs `LoMa-R` A/B）的已验证结论，整理下一步优先级清晰的演进计划与已否决方向，避免重复试错。

## 当前基线（Batch 1 + Batch 2 完成态）

- **单主线模型包**：保持 `LoMa-B` + `DaD` + `MoGe-2` + `SAM3`（[models.md](models.md) 与 `models/` 不变）。
- **已验证能力**：
  - 导出侧：运动模糊/抖动帧连续降权、自适应 2.5 cm 近景 LAS 体素与确定性重要度抽稀、分级监督边界（动态 `4 px` / 天空 `1 px`）与室外盒外远景忽略；`小场景` 20k 3DGS PSNR `+0.122 dB` / 深度 AbsRel `-14.5%` / 耗时 `-6.0%`，`展厅` 29k 3DGS 深度 AbsRel `-8.0%` / 峰值显存 `-92 MiB`。
  - 重建侧：`FeatureRoi` 主点居中方形鱼眼 ROI + GPU 掩码峰值过滤、`realign_to_navigation` + 跨镜头枢纽种子 + 增长期 `"principal"` 解锁、停滞期 `GuidedRegisterStalled` 与单遍线性 `PointDescriptors` 驱动的 `GuidedDensifyTracks`；`电力` 从 `721/740` 提升至 **`740/740`** 完整注册且 `point_to_plane_m` 中位数由 `2.79 cm` 降至 **`1.05 cm`**、`展厅` 在 SfM 内即达 **`588/588`**（`reprojection_px` `0.895 -> 0.824 px`）。

---

## P0：近期高确定性收敛项

### P0.1 补齐 Batch 2 验证闭环
- **内容**：
  1. 对 `小场景` 运行一次从零完整回归（对照 [experiments.md](experiments.md) 的 `小场景-b1`），确认异步手持场景无回退。
  2. 使用固定同机对比条件跑下游定制 LichtFeld-Studio 3DGS A/B：`电力-b2-lomab4` vs `电力-b1`（33k 步）及 `展厅-b2-lomab2` vs `展厅-b1`（29k 步），重点评估 `电力` 新增 19 帧及高精度主点/位姿对远景道路 PSNR 与深度 AbsRel 的收益。
- **验收标准**：`小场景` 保持 `296/296` 通过 `check`；3DGS A/B 结果追加至 `docs/experiments.md`。

### P0.2 大规模终局 `BA principal` CUDA Cholesky 数值稳定性优化
- **现状依据**：在 `电力-b2-lomab4` 终局 `calibrate("principal", 150)`（`737 imgs, 712,133 obs`）中，Ceres 混合精度 CUDA `DENSE_SCHUR` 连续触发约 25 次 `cusolverDnSpotrf numerical failure`（虽然最终迭代 98 轮以 `FUNCTION_TOLERANCE` 收敛，耗时达 `52.7 s`）。
- **改动方向**：
  - 在 `src/sfm/optimization.cpp` 中为全局 `principal` / 含内参 BA 优化内参尺度 conditioning 或缩短混合精度 Cholesky 连续失败回退阈值，使多次 `Spotrf` 失败时提前从当前最优快照切换至 FP64 `DENSE_SCHUR`（保持高精度与更短收敛时间）。
- **验证方式**：在同一 `电力` 缓存工作目录下对比 `stage=sfm` 的终局 `principal` BA 耗时、迭代次数与最终 `result.json` 几何指标，并确认无新增 `cusolverDnSpotrf` 刷屏失败。

### P0.3 `GuidedRegisterStalled` 邻域局部偏置预筛补偿
- **现状依据**：在 `电力` 悬臂路段的离线诊断中，未注册前沿帧在本地邻域存在 `0.15–0.25 m` 的局部 SfM–导航漂移；`GuidedRegisterStalled` 直接用未补偿 `NavigationPositions` + `IMU` 投影会导致部分近距离 3D 点的 2D 投影落出 `24 px` 搜索窗。
- **改动方向**：
  - 在生成 `FindGuidedMatches` 预测投影位姿前，从距离或时间最近且残差受控的已注册邻域取局部位置/旋转残差中位数作为**仅用于投影选点预筛**的中心补偿（最终 `SolvePnPKnownRotation` 的 `NavigationGate = 0.25 m` 硬门限保持不变，不放松任何几何约束）。
- **验证方式**：在双镜头同时欠特征的困难路段对比 `guided_rescue.registered_images` 与 `check` 验收结果。

---

## P1：中期直击 3DGS 重建质量上限

### P1.1 光度校准边缘羽化与残差异常抑制
- **现状依据**：`展厅` batch-1 3DGS A/B 排查显示，验证集唯一明显负向离群帧 `R/00047-R`（`-2.89 dB`）的非对齐高频误差高度集中于静态掩码边缘附近，而非运动模糊或位姿偏差。
- **改动方向**：
  - 评估在 `BuildStaticAndAllowedMasks` / `weights/` 中对动态前景边缘保留更平滑的梯度权重过渡，减少监督硬截断处的高斯漂浮物。
  - 在光度校准阶段统计每图块内空间残差偏度，定位强局部高反或遮挡造成的帧内曝光漂移。

### P1.2 卷帘 `shutter` 轨迹抽样与长轨迹利用验证
- **改动方向**：Batch 2 通过 `GuidedDensifyTracks` 补进了更多宽基线、高视差长轨迹（`展厅 +12k obs`、`电力 +4.2k obs`）；评估在 `shutter.cpp` 中优先将多视图长轨迹纳入 `pool/8000` 读出时间与 `polish` 精调采样，观察 `validation_after_px`、`readout_consistency` 与下游 3DGS 锐度变化。

### P1.3 MoGe-2 SSI 监督细结构与高反表面保护
- **改动方向**：针对电力线、支架杆件及展厅高反玻璃/金属面：
  - 在 `las_face_bilateral_v1` 对齐与 90° 透视子图融合中按视角/法向置信度与 LAS 局部点密度加权，避免薄物体背景穿透污染前景色/法向监督。

### P1.4 大场景距离分段 LAS 近景自适应体素
- **现状依据**：目前仅在 `ref_voxel_vertices < las_cap` 时开启 `2.5 cm` 近景加密，导致 `电力` 等大场景因超出 `2.5M` 预算全程回落至 `5 cm` `importance_tiered`。
- **改动方向**：研究在满额 `ply_cap = 2.5M` 预算内对近相机走廊区域（如距最近相机 `< 6–8 m` 的高视线权重表面）优先分配更细体素、同时略放宽极远景体素步长，提升近景道路与设施初始化细节。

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
