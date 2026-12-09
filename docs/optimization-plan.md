# GeosunPre 后续优化路线图

本文档仅维护当前主线基线快照、待推进批次及已否决方向，避免重复试错；已完成的架构全面自研与瘦身重构（Batch 1–5，2026-12-08）及前期能力演进均已合并进主线与外部契约文档，详见 [experiments.md](experiments.md)；关于 `LichtFeld-Studio` SLAM/LiDAR 与 `spirula-studio` SfM 的上游源码对照调研及对应吸收路线见 [upstream-research-2026-12.md](upstream-research-2026-12.md)。

## 当前基线（全面自研重构 Batch 1–5 + 4 段掩码与训练器首轮 Quick Wins 完成）

- **单主线模型包**：保持 `LoMa-B` + `DaD` + `MoGe-2` + `SAM3`（[models.md](models.md) 与 `models/` 不变）。
- **已合入主线能力**：
  - 前端与 SfM：`FeatureRoi` 主点居中方形鱼眼 ROI + GPU 掩码峰值过滤、200 Hz IMU 手眼自标定与已知旋转验证/PnP/BA 先验、`realign_to_navigation` + 跨镜头枢纽种子 + 增长期 `"principal"` 解锁、停滞期 `GuidedRegisterStalled`（带局部偏置预筛）、单遍线性 `PointDescriptors` 驱动的 `GuidedDensifyTracks`、BA 伪早停根治（`parameter_tolerance=0` + `RefineTrackPoint` 阻尼 + `AddPoint` 距离界）、异步单侧抖动帧 `rig_rescue`、动态读出窗 + 共享单 IMU 时差重估与 MAD 收紧，以及 `schur_cols <= 6000` 纯 FP64 / 容器破平强确定性。
  - 导出与监督：运动模糊/抖动帧连续降权、自适应 2.5 cm 近景/5 m 走廊 LAS 体素与 5 档重要度抽稀、3 通道 Schur-Complement 光度校准、帧级运动模糊标量权重（v7，移除 `weights/` PNG 与启发式 `clip_mask`）、MoGe-2 天空 `5×5` 腐蚀融合 + 盒外远景忽略 + 4 段实心/过渡前景掩码（`255`/`192`/`128`/`0` + `kFlagHasSolidMaskBand`）、LAS 平面法向与几何置信加权双边对齐（`las_face_bilateral_v2` / `las_surfel_robust_v1`）、以及异步 `las_project` + 稀疏局部引导滤波流水线提速。
- **架构与零 OpenCV 五层底座**：
  - `GeosunPre` 为严格 5 层单向 CMake 静态库 DAG（`geosunpre_base -> geosunpre_model -> geosunpre_io -> geosunpre_stages -> geosunpre_app`），全仓 `71` 个源文件跨层上行 `#include` 与头文件环均为 `0`；拆分 `colmap` / `export/bundle_export`、`photometric*`、`static_masks*`；合并 `alignment` 双处 27 邻域空间哈希复核为 `RecheckLasSupportDistances`，并以 `LasReachData`（`las-coordinates.cache` + `las-rgb.cache`）打通 `LasSurfelCache` 到 `ExportLasPly` 的单遍 LAS 共享与 RAII 自动清理；全链路支持 `--gpu` / `GEOSUN_GPU_DEVICE` / SDK `GEOSUN_SDK_FLAG_EXPLICIT_GPU` 多卡选择。
  - `scene.dat` 升级至 v2（魔数 `GSB1`、`version = 2`），删除 `configs/trainer.json` 模板与 `trainer-config` 旁路命令，调优基线统一固化为 `GeosunSplat` 默认值，训练策略与自适应上限收敛至 `GeosunSplat` 运行时 `scene_policy`。
  - `GeosunSplat` 完成 `LFS` 遗留模块清理、参数单一真源收口、`Trainer` 职责拆分、Spherical Beta 漫反射/高光分离调优（`sb_start_iter=300`、`sb_min_beta=0.25`、`sb_color_reg=0.15`、`sb_chroma_reg=0.6`）、4 段统一 Skybox 实心 Alpha 屏障，以及上游调研第一步 Quick Wins（`#4414` 无轨迹点云保底、`#4404` MRNF 视角自适应半衰期、`#485` BT-SSIM 1-bit 掩码缓存、`#4401` GUT `value_only_geometry_grad=true` 常驻开启），CTest **48/48** 通过。
  - 依赖采用 `zlib 1.3.1` + `libpng 1.6.44` + `libjpeg-turbo 3.0.4`，几何求解使用纯双精度 Eigen `SolveP3P` 与 `RecoverEssentialPose`，`tests/unit_tests.cpp` 覆盖 **23 项** CTest 单元测试（含 `LasReachCache_BitExactPlyParity`、`LasRecheck_MatchesBruteForce`、`ColmapIO_BinaryRoundtrip`、`GpuSelection_AutoAndInvalidIndex`）。
- **三场景基准数据**：见 [experiments.md](experiments.md)（`小场景` `296/296`、`展厅` `588/588`、`电力` `740/740`）。

---

## 后续演进路线

> 约束边界：在需要纯净 A/B 归因的阶段保持 `GeosunSplat` 训练默认值与 TensorRT `models/` 冻结。

### Batch 6（下一批）：全分辨率亚像素轨迹精化 + LAS 约束收口

- **6.1 原图 7×7 局部亚像素轨迹精化**：接入 `sfm` 终局 `principal BA` 前（`GuidedDensifyTracks` 之后），在不改变 `cache/features` 格式的前提下，对活跃多视角轨迹在原始图像上做归一化灰度/梯度局部亚像素对齐（限制位移 `<= 2 px`，严格降差且跨视一致采纳，预算 `+15–30 s`），突破 `1536` 推理分辨率的像素定位底噪。
- **6.2 LAS 几何约束刚度与对齐收口**：结合 Batch 5 实测继续核查 `align`/`shutter` 平面约束与主点自由度对位姿稳定性的影响。

### Batch 7（后续储备与可选跨仓项）

- **7.1 `GeosunSplat` 实景定量复核与曝光边界实验**：针对已落地的 SB 参数调优（`sb_min_beta=0.25` / `sb_color_reg=0.15` / `sb_chroma_reg=0.6`）与第一步 Quick Wins 补齐实景 `Eval Diffuse` 及测试集定量对照，并按需评估室内/室外分场景参数自适应、Spirula `censor_clipped` 高光下界及 LFS 暗部审查 Hinge。
- **7.2 吞吐深挖与大场景/低显存压测**：（`ExportSupervision` 延迟等待 `roi_provider()` 与 `LasSurfelCache`→`ExportLasPly` 共享可达域点集 / `alignment` 合并 `RecheckLasSupportDistances` 去重 LAS 扫盘已完成）；保留 `> 1330` 图超大场景（超越 CUDA `DENSE_SCHUR` `schur_cols <= 12000`）BA 扩展与 `8 GB` 物理显存端到端验证。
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
