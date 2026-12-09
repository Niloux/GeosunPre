# 上游深度调研与演进对照（2026-12-09）

> 本文档固化 2026-12-09 对 `LichtFeld-Studio`（LFS）近期 SLAM/LiDAR 演进及 `spirula-studio`（Spirula）长期 SfM 与近期优化的源码级调研结论、取舍红线与分阶段落地计划；后续每项落地的定量 A/B 结果统一追加记录在 [experiments.md](experiments.md)。

---

## 一、调研基线版本

| 仓库 | 本地目录 | 对比/同步状态 | 核心新增/考察范围 |
| --- | --- | --- | --- |
| **`LichtFeld-Studio` (`upstream/master`)** | `d:/Dev/GeosunSplat` (`master` = `96dc561c0`) | `upstream/master` = `004449bdb`（未合并，已选择性吸收第一步 Quick Wins） | 自共同祖先 `aa9391f80` 起 `+116 commits`（`#4325`–`#4434`）：原生 `src/slam/` 与 `src/training/lidar/` |
| **`spirula-studio` (`master`)** | `d:/Dev/spirula-studio` | 已快进至 `origin/master` `3b2e25c7`（原 `9195f170` `+42 commits`） | 长期原生 Vulkan+Slang `src/sfm/` 体系及近期 `#464`–`#507` / `8e7878b5` / `ba5be55f` |
| **`GeosunPre` (`main`)** | `d:/Dev/GeosunPre` | `275f1a1` | 5 层无环 DAG、零 OpenCV、4 段实心/过渡掩码、`scene.dat` v2、SDK 1.2.1 |

---

## 二、LFS 官方 SLAM（`src/slam/`）与 `--profile lidar`（`src/training/lidar/`）

LFS 与 `GeosunPre` 同走原生 C++23/CUDA（`Eigen3` / `FFmpeg` / `TBB` / `zstd` / 内嵌 `PopSIFT` / 原生 CUDA `MoGe-3`），零 OpenCV、零 LibTorch：

1. **视觉-惯性 SLAM 主线**
   - **三线程追踪与终局优化**：前台逐帧追踪（`#4430` 无 GPS 时增加视觉空间近邻匹配防重访双层墙），后台分离局部建图（`max_local_ba_keyframes = 14`）与 `PlaceDatabase` Sim(3) 回环；`finish()` 执行共视补边、有预算 Eigen Schur BA，以及 **Stage 3D `retriangulateAndFilterMap()`**（`#4430`–`#4432`：锁定位姿内参做宽基线 GPU SIFT + GN 重三角化）。
   - **统一 N 相机 Rig 与共享 GPU 服务**：支持多视频池、`N >= 1` 同步刚性 Rig（`#4423`）、子图并行追踪与 Sim(3)/SE(3) 融合（`#4422`）、双鱼眼自标定（`rig_self_calibration`）；`SlamGpuService`（`#4421`）以 RAII 租约复用 PopSIFT 与 MoGe-3（`kMaxBatch = 4`）。
2. **LiDAR-Inertial-Visual SLAM 主线（Tersus MVP-S1，与我方采集硬件高度同构）**
   - **标定与 18-DoF IESKF**：读取 `info/calibration.json` 出厂 `R/t_imu_lidar`、`R/t_cam_lidar` 与双 `OPENCV_FISHEYE`；`#4434` 在 IESKF 中补充五重护栏——静止重力锁、平移信息矩阵特征值比 `< 0.08` 走廊退化抑制、冷静 IMU 窗口倾角软锚定、`||ba|| <= 0.6`、新息门控拒收（`1.5 m` / `0.50 rad`）与单步速度限幅。
   - **增量面元图与 2-Pass 回环**：0.40 m 增量面元图 + 三阶段零重叠着色云（近景 3.5 cm、真远景 8.0 cm）；`loop_closure` 走粗/精面元 ICP（含平移最小特征值退化门控）+ 全局重力拉平 + Cauchy 6-DoF PGO，若 `max_pg_corr > 0.15 m` 触发二轮回环再拉平。
   - **面元约束 Visual-LiDAR BA（`visual_lidar_refinement.cpp`）**：先在 `[-80, +80] ms` / `±8 ms` 上做 1D 时间偏置搜索，再用 Split-Schur 鱼眼 BA 联合优化外参、正则化内参与 Huber 点到面残差（`#4419` 修复单观测污染 Schur 补问题），导出远景高置信点作为 Zone-B `visual_points`。
3. **面向 3DGS 的 Handoff、MoGe-3 与 `--profile lidar`**
   - **MoGe-3 与选帧**：全仓替换为 `Ruicheng/moge-3-vitl`（MIT，与我方 [models.md](models.md) 所用 MoGe 源码提交 `74fbce05` 同源），单目深度排空提速 12×（~5 s）；`colmap_export` 采用 2 px 步进 Laplacian-RMS 与局部模糊谷值剔除选帧；`AutoDynamicMasker` 在 `#4434` 中默认改回关闭。
   - **`--profile lidar` 训练管线**：**强绑定 `gut = false; undistort = true;`（FastGS 针孔去畸变）**，配套四大 CUDA LiDAR 模块（`LidarPriorProjector`、`lidar_solid_field`、`lidar_support_shell`、`lidar_freespace_carving` 含 `+1.5/+3.0 m` 虚拟抬高 360° 扫掠），并附带多项通用改进：**`value_only_geometry_grad`**（`#4401`）、**MRNF 大场景视角自适应半衰期**（`#4404`）、**`#4414` 无轨迹点云保护**、**`#4396` 天空盒外裁剪** 与 **暗部审查 Hinge**（`3.5/255 ~ 8.0/255`）。

---

## 三、Spirula Studio 的 SfM（`src/sfm/`）与近期 42 Commits 亮点

Spirula 采用原生 **Vulkan + Slang** SfM（零 Ceres/OpenCV/PyTorch），`sfm-design.md`（D1–D79）记录了详尽数值决策与反例：

1. **前端、配对与广义 Rig**
   - Vulkan DP4A SIFT + 可插拔 `aliked`/`lightglue`/`loma-*`/`flexglue`，GPU 预筛配对 + `PairExpansion`（按 `bridge > weak(度<12) > 二跳支撑` 有预算补边）+ 建图前未匹配特征压缩。
   - `ransacRigPnP` 最小三点优先单镜采样，不足再走 40 行 `GP3P`；`sfm-rig-constraints.md` 明确警示**双鱼眼异步抽帧非刚体不可强加 Rig 约束**。
2. **轻量 SLAM 前导通道（`src/sfm/slam/`，`8e7878b5`）**
   - ~800 fps CPU（640 px 灰度）金字塔 KLT + `ChunkBundle`（跨块传递 `5×5` 镜头信息矩阵）+ `InertialAlign`（实测帧时钟存在 `-136..+80 ppm` 线性漂移，切换原生时间戳后尺度精度达 0.4%）+ `Gaps`/`Slips` 断链桥接与尺度崩塌回拨。
3. **三种建图路线与 GPU/CPU 双栈 BA（`src/sfm/ba/`）**
   - **建图路线**：Incremental（层级 Sim(3) 装配 + 序列前沿投票）、Bottom-Up（48 图原子 + 12 图重叠，实测放大到 96 图诱发静默折叠并已回退）、实验性 Global SfM（旋转平均 + GPU 隐式 Schur 全局位置）。
   - **GPU/CPU BA 数值工程**：隐式因式分解 `A_cp = Jc^T Jp`（省 2×–2.7× 显存）；**轨迹连续帧粗空间预条件隐式 Schur PCG**（4,194 图 7.87M 观测 Dense `93.6 s / 8.39 GB` → CG **`2.6 s / 3.16 GB`** 且 7 位有效数字一致，6,281 图 `4.36 GB` 不 OOM）；**`jac32_`**（雅可比 FP32、代价与归约 FP64，省 ~40% 显存而代价差 `2e-6`，同时实测拒绝纯 FP32）；Windows 0.25 s TDR 分片 + 5 s 检查点切 CPU；`#490` 优化 CPU Auto Dense/CG 阈值（4,683 图建图 -20%）；`#464`（`LensPrior.h`）在终局逐图放开鱼眼内参时用白化观测 Gram $H=wC(C+A/64)^{-1}C$ 拉回弱支撑自由度。
4. **近期 42 Commits 非 SfM 高价值项**
   - `ba5be55f` & `32910723`：`censor_clipped`（`>= 0.98` 高光单向下界 + 过曝晕环向下拉力降至 5%）与暗部高阶 SH 相对步长保护 DC；
   - `#485`（`5f9b420b`）：模糊容忍 SSIM 反向 shared-memory 1-bit/像素掩码缓存（CUDA 全训提速 ~3%）；
   - `#497`（`8e9748ef`）：Marigold VAE 行分带流式执行与按请求规划 Arena；
   - `#503` / `#469`：3DGUT 全景极点修复、CUDA Spherical Beta 与 NVIDIA 621.47 驱动 FMA 重排修复（`footprint_lens_trust`）；
   - 注：Spirula `#476`（depth/normal bilagrid tile 归约）对 `GeosunSplat` 默认路径收益为零（`GeosunSplat` 无深度双边网格，且 `use_normal_bilateral_grid` 默认 `false`）。

---

## 四、我方既有护城河与已具备能力盘点

对照我方现有实现，以下核心能力**已领先或已内置**，不重复投入：
* 原生双鱼眼 3DGUT + `SO(3)` 卷帘快门 + 同步/异步 `RigLink`（[reconstruction.md](reconstruction.md)）；
* 导出期含去卷帘补偿的 LAS + MoGe-2 3D 双边深度与 5×5 共面法向融合（[supervision.md](supervision.md)）及 4 段实心/过渡 Skybox 屏障；
* 3 通道 Schur 光度校准与逐镜 EXIF 检验；
* `GeosunSplat` 已内置 PPISP `sparse_frame_adam`（`ppisp.cpp`）、像素级过曝掩蔽 `--loss-saturation-threshold` 与仅惩罚秩 `< 2` 针状体的 `erank_reg`（对 2D 扁平盘零惩罚，与平面度门控 `flat_init` 相容）；
* `GeosunPre` 的 SAM3 TensorRT 引擎已固化 4 个提示词单次前向 `[4, 20, 288, 288]` 批处理输出。

---

## 五、分级吸收清单与绝不照搬红线

### 1. `GeosunSplat` 训练侧（第一步：零契约变动 Quick Wins + 后续 A/B）

| 优先级 | 来源 | 改造内容与精准落点 |
| :---: | :--- | :--- |
| **P0（第一步）** | **LFS `#4414`** | 补齐 `colmap.cpp` `has_track_data` 检查与 `colmap_loader.cpp` 无轨迹点云回退加载 `points3D.ply` 逻辑，防止 `min_track_length > 0` 清空外部点云。 |
| **P0（第一步）** | **LFS `#4404`** | 将 `mrnf_retire.cpp` 固定 `800.0f` 半衰期改为 `max(800.0, 0.75 * views)` 并在 `views > 1000` 时延后 `min_retire_iter`，解决 `日本`（1,891 图）等超大场景远端表面误淘汰。 |
| **P1（第一步）** | **Spirula `#485`** | 为默认开启的 `ssim.cu` `blurTolerantForwardCUDA`/`blurTolerantBackwardCUDA` 增加 shared-memory 1-bit/像素掩码缓存，消除 3 通道重复读取全局掩码。 |
| **P1（第一步）** | **LFS `#4401`** | 在 GUT 反向核（`RasterizeToPixelsFromWorld3DGSBwd.cu`、`GeometryFeatures.cu`、`gsplat_rasterizer.cpp`、`trainer_step_loss.cpp`）提供 `--value-only-geometry-grad` 并**设为默认常驻开启**（`--no-value-only-geometry-grad` 可显式关闭回退），切断外部深度/法向对 `v_alpha`/透射率的梯度回传以防先验诱导雾层，同时**完整保留 `depth_distortion` 的 `s1/s2/alpha` 耦合梯度**。 |
| **P1（第二步 A/B）** | **Spirula `ba5be55f` + LFS `#4400`** | 在 `GeosunSplat` 默认关闭 `train_crf` 条件下，探索 `0.98` 高光单向下界 + 晕环降权（对应 `日本` 7 EV 过曝）与暗部单向上界 Hinge（`3.5/255 ~ 8.0/255`）。 |
| **P2** | **LFS `#4396` / Spirula `32910723`** | `prune_outside_skybox`（无 cropbox 时球壳外裁剪）、平面度门控 `flat_init` 与 Batch 7.1 `Eval Diffuse` 暗部 SB 步长调优。 |

### 2. `GeosunPre` 预处理侧（对齐 [optimization-plan.md](optimization-plan.md) Batch 6 & 7）

| 优先级 | 来源 | 对口瓶颈与落地方案 |
| :---: | :--- | :--- |
| **P1（Batch 6.2）** | **LFS `#4434`** | 在 `align`/`shutter` LAS 平面约束中检验局部 3×3 平移信息矩阵特征值比（参考 `0.08`），弱约束走廊轴自动降权，防止贴墙段拉弯双目基线。 |
| **P1（Batch 7.2）** | **Spirula `src/sfm/ba/`** | 先量化 `日本` 等 `> 1,330` 图（超 CUDA `DENSE_SCHUR` `schur_cols <= 12000` 上限）场景 Ceres `ITERATIVE_SCHUR` 耗时，按需在 CUDA 复刻隐式 `A_cp` + 连续帧粗空间 PCG + `jac32_` 混合存储（FP64 归约）+ TDR 分片。 |
| **P1（Batch 7.3 / P2.2）** | **LFS `#4331`** | 按 P2.2 隔离门槛构建 `MoGe-3 ViT-L`（MIT）独立 TensorRT 包，在 `展厅`/`电力`/`小场景` 实测细结构、天空融合与法向精度后再决定是否替代 `MoGe-2`。 |
| **P2** | **Spirula `#464` / `PairExpansion` / LFS `#4431`** | 终局放开主点/畸变时用白化观测 Gram 正则约束弱支撑鱼眼边缘；`sfm_repair_rounds` 改 `bridge > weak` 补边；2-px Laplacian-RMS 校验 `blur_weight`；长时采集增设晶振时钟线性漂移诊断。 |

### 3. 明确**绝不照搬**的 5 条红线
1. **绝不照搬 LFS `--profile lidar` 的 `gut=false; undistort=true` 针孔路线**：去畸变会裁切 160° 鱼眼并丧失逐行卷帘建模，违背 `GeosunSplat` 纯 3DGUT 单底座。
2. **绝不将 LFS `LidarPriorProjector`/`lidar_solid_field`/`lidar_support_shell` 直接接到现有 `points3D.ply`**：我方 `points3D.ply` 混入视觉补点、按视距 5 档抽稀且写出零法向（[output.md](output.md)），直接接入依赖均匀纯激光密集点云的 `4×4×4`/kNN 雕刻核会把抽稀墙面误杀挖洞（如未来要引入 3D 支撑壳或虚拟抬高 360° 扫掠，必须先拆分 `points3D_visual.ply` 并适配体素尺度或由 `LasSurfelCache` 导出紧凑体素壳）。
3. **绝不照搬 LFS `#4400` 耦合 Rig 位姿精化或全局快门 `GP3P` Rig 强绑定**：前者与 GUT 互斥，后者在我方 `56–65 ms` 异步错拍与卷帘数据上已实证会压扁 `readout_s` 并丢注册。
4. **绝不用 PopSIFT 在线 SLAM、KLT 前导或 CPU 帧差 `AutoDynamicMasker` 替代 `DaD + LoMa-B` + `200 Hz POS/LAS` + `SAM3 4-band`**：当前特征定位瓶颈在 `1536` 分辨率底噪（Batch 6.1 亚像素精化更对症），且 `AutoDynamicMasker` 在 LFS `#4434` 已默认关闭。
5. **绝不引入 Vulkan Slang 跨栈、实验性 Global SfM 或 96 图大原子分块**（NVIDIA 交付保单一 CUDA/TRT 栈；后两者存在静默折叠风险）。

---

## 六、三阶段实施计划与战略重点

1. **第一步（代码与单测已完成，待实景 A/B）—— `GeosunSplat` 零契约 Quick Wins**：
   已在 `GeosunSplat` 提交 `96dc561c0` 落地 `#4414` 无轨迹点云保底、`#4404` MRNF 大场景视角自适应半衰期、`#485` 模糊容忍 SSIM 1-bit 掩码缓存、`#4401` GUT `--value-only-geometry-grad`（默认常驻开启，`--no-value-only-geometry-grad` 可关闭），并通过 CTest 48/48 全量单测与 GUI Release 编译冒烟；随后在 `展厅` / `电力` / `日本` 补齐实景 A/B 并记入 [experiments.md](experiments.md)。
2. **第二步 —— `GeosunPre` Batch 6 收口**：
   推进 Batch 6.1 原图 7×7 亚像素轨迹精化与 Batch 6.2 走廊平移特征值退化检测/白化 Gram 正则；同期在 `GeosunSplat` 评估 Spirula 高光 `censor_clipped` 与暗部审查 Hinge。
3. **第三步 —— Batch 7 与物理源头闭环**：
   隔离评估 `MoGe-3 ViT-L` 与 `> 1,330` 图 CUDA 隐式 Schur 粗空间 PCG；同时持续推动 [upstream-requirements.md](upstream-requirements.md) `[P0]` 快门参数/时间同步/联锁曝光与 `[P1]` LAS 多回波和强度字段落地——物理源头闭环仍是整个链路最高杠杆。
