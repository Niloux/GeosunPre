# COLMAP 与 PLY 交付

交付直接位于 `--output` 根目录，下游定制 `GeosunSplat` 训练的数据路径即为该目录。

```text
OUTPUT/
  images/{L,R}/**.JPG
  masks/{L,R}/**.JPG.png       # 交付态（GEOSUN_DELIVERY_MODE）改存于 .gs/c0
  depths/{L,R}/**.JPG.png       # 默认生成，--no-las-supervision 省略（交付态位于 .gs/c1）
  normals/{L,R}/**.JPG.png      # 默认生成，--no-las-supervision 省略（交付态位于 .gs/c2）
  sparse/0/{cameras,images,points3D,rigs,frames}.bin
  sparse/0/points3D.ply
  scene.dat                     # GSB1 v2 二进制场景包（ROI 裁剪框、点云统计、卷帘、深度范围与模糊权重）
  manifest.json                 # 以下明文 JSON 边车在交付态（GEOSUN_DELIVERY_MODE）省略
  quality.json
  initialization.json
  supervision.json              # 默认生成，--no-las-supervision 省略
  # masks 默认为持续人物及表面/室内天空误检改回静态、并经室外 MoGe-2 天空融合后的掩码；--no-static-masks 时为 SAM3 掩码
  rolling_shutter.json          # 卷帘校正被采用时生成
  result.json                   # 各阶段报告，与工作目录 result.json 相同，不参与 check
```

COLMAP 小端二进制，`OPENCV_FISHEYE` 模型编号 5、8 个参数。相机 ID 1、2；每幅图像独立 frame，使用镜头对应的一传感器 rig。内部索引从 0 开始；仅导出已注册照片，按原输入顺序将图像/frame ID 连续重编号为 1 到注册数量，轨迹中的图像引用同步转换，内部缓存编号保持不变。

位姿 world-to-camera，COLMAP 四元数顺序 `w x y z`。图像名相对于 images，保留原图名、鱼眼畸变与全部特征编号；几何坐标只随可选有效域裁剪平移（不做去畸变或重采样），当静态掩码完成全局光度校准时，交付图像在物理线性空间执行 3 通道 KB8 径向暗角去除、3 通道白平衡对齐、安全界限内曝光拉齐与高光过曝通道软拐点压缩（`0.92` 起双曲滚降）并以 Q=97 RGB JPEG（4:4:4）写出，同时剥离过时原图 EXIF `APP1`（保留 ICC/XMP 等非 EXIF 段，残余相对曝光 `residual_ev` 仅记录在 `manifest.json` 供诊断；`--no-static-masks` 或 `--no-las-supervision` 时保持无损原图/DCT 裁剪）。图像名统一为 `镜头/文件名`（如 `L/xxx.JPG`）。卷帘快门校正被采用时，位姿为读出中线时刻的参考位姿，并附 `rolling_shutter.json`，见下节。点轨迹与图像引用相互一致，无三维点的特征用 uint64 最大值。下游须支持原生鱼眼模型。

points3D.bin 的 error 为最终所选模型在该点全部观测上的平均重投影距离，单位像素；联合优化后重新计算，交付回读时验证。

相机和稀疏点已在局部 LAS 坐标（局部 LAS 即输入坐标，ECEF LAS 和绝对 ENH LAS 为其转换后的导航 ENH 局部坐标，见[输入约定](input.md)），下游不再应用配准变换。`points3D.bin` 是清理并验证后的视觉稀疏点及轨迹（保持纯 LAS 锚定口径）；`points3D.ply` 保留已注册相机 50 m 视锥范围内的有效 LAS 点，按到最近相机的距离分 5 档视距权重体素均值采样（参考基准体素默认 0.05 m：5 m 内近景走廊与 5–10 m 基准均为 1×、20 m 内 2×、40 m 内 4×、50 m 内 8×；当参考体素总点数低于 LAS 上限时自动将 10 m 内全部细化至 `0.5×` 即 `2.5 cm`（`adaptive_near_fine(_importance)`），当参考体素总点数达到或超过 LAS 上限时自动仅将 5 m 内近景走廊细化至 `2.5 cm` 而 5–10 m 保持 `5 cm`（`corridor_near_fine(_importance)`）），同时基于最终 PLY 的 `[p0.1, p99.99]` 高度分位与 `[p0.1, p99.9]` 平面分位包络及全部已注册相机中心自动拟合水平定向 ROI 裁剪框（XY 外扩 `6 m`、`Z` 向下 `2 m` / 向上 `6 m`，仅在平面面积相对轴对齐缩减超 `10%` 时保留偏航角 `rotation_deg = [0, 0, yaw]`），将 `roi_cropbox` 写入 `initialization.json` 与 `scene.dat`（v2），供下游 `GeosunSplat` `scene_policy` 自动注入裁剪框（配合 `GeosunSplat` 默认的 `cropbox_growth_inside: 0.95`、`cropbox_loss_weight: 0.05`、`cropbox_lr_scale: 0.1`、`crop_to_cropbox: true`）；选定体素点数超过 `max_points` 时按 `1024` 桶分层几何/纹理重要度（结合 5 档距相机权重 `[1.10, 1.00, 0.80, 0.55, 0.30]`、体素内高度差及亮度极差，桶权下限 `0.08`）确定性抽稀，并在 `initialization.json` 保持记录基准参考体素数 `voxel_points_before_cap`、实际近距体素尺寸 `near_voxel_size_m`、`fine_voxel_points`、`corridor_radius_m`、`corridor_voxel_points`、`corridor_points`、`subsampling_mode`、`tier_points`、`points` 与 `max_points`（默认按视角规模与参考体素规模估算并在 250 万点以内封顶）。当静态掩码完成全局光度校准并生成 `cache/static_masks/diffuse_views.bin` 时，`ExportLasPly` 采用三维相机空间哈希格与并行 128 桶确定性归并，并将 27 字节二进制顶点直接保留在内存中交由 `RecolorPlyDiffuseBuffer`（省去未着色中间 PLY 的冗余写盘与回读），在 25 m 方向分层共视邻域（至多 24 视角、局部平滑斜率自适应非对称 LAS 深度遮挡门控——遮挡侧 `max(5 cm, 0.03*d) + 0.5*step_d` / 前景侧 `max(10 cm, 0.05*d) + 0.5*step_d`、对向半空间观测按低错位误差侧自动分群并仅对此类顶点按需计算局部深度平面世界法向做一致性滤波、以及高反光/阴影连续权重 `>= 64` 过滤）上按 `[25%, 65%]` 加权截断均值逐点重着色为校准去反光漫反射 sRGB（`initialization.color = "calibrated_multi_view_diffuse_srgb"`，并在 `initialization.diffuse_recoloring` 记录重着色比率与中位有效视角数；不足 3 视角的点保留原色）后一次性原子写出最终 `points3D.ply`。文件为二进制小端，每点 float32 XYZ、零法向量 XYZ、uint8 RGB，共 27 字节。PLY 与相机同一坐标，`initialization.coordinate_frame` 为 `input_las_xyz`、`ecef_to_navigation_enh` 或 `enh_to_navigation_enh`。LAS 头部范围（ECEF / 绝对 ENH LAS 为转换后范围）的坐标绝对值须不超过 16777 m，使 float32 舍入不超过 1 mm，否则明确报错。下游需明确选择此 PLY 初始化 3DGS。

掩码为与交付照片同尺寸的单通道 PNG：室外 4 段语义为实心前景 `255`（`Solid Keep`，由 3×3 深度连续过滤并经 5×5 椭圆腐蚀的 LAS 实心区或下球面 `ray_world.z < -0.05` 锁定，避开 `-0.35 < ray_world.z < -0.05` 无 LAS 的 MoGe 无效区与远距谷地 `metric_depth > max(0.50 * t_exit, 8 m)`、天空 5×5 膨胀带及盒外忽略区）、过渡前景 `192`（`Transition Keep`，含天际线过渡带、细电线、树冠、远距无 LAS 谷地及无 LAS 命中的高层区域，在统一 Skybox 上按光度拟合）、天空 `128`、人物及有效域外 `0`（封闭室内与未启用天空融合时仍保持静态 `255` / `0`）。SAM3 grounding 在按主点居中的方形鱼眼 ROI 上决定人物与天空：person、robot、sky 主检测分数 ≥ 0.5 时有效，触及有效域外圈（10 格环带）的 person 与 robot 放宽至 ≥ 0.25；人物检测有一半以上被分数不低于它的机器人检测覆盖时视为人形展品，保持静态；对人物执行半径 16 格椭圆闭运算桥接手臂穿戴配件（受 8% 有效域与 50% 人物面积约束并局部外扩 5 格）及填充人物围合的封闭小空隙（`<= 3%` 有效域且人物边界占比 `>= 35%`）；按 `sky` 并集占有效域比例（`>= 5%` 为室外）切换影子规则：室内采用阈值 ≥ 0.25、邻近 16 格且超整格网 5%（或超 2% 且超人物 1.5 倍）裁剪；室外收紧为阈值 ≥ 0.45、邻近 10 格且超整格网 1.5%（或超 0.8% 且超人物 0.5 倍）裁剪（`masks_profile.json` 记录 `shadows_clipped`），避免硬掩掉静态路面阴影而将扩展移动阴影交由后续连续漫反射权重处理；远离人物的家具和展品阴影保持静态；人物与影子的并集经半径 2 格椭圆（5×5）外扩后放大到原图。天空为 sky 检测掩码的并集，不外扩，放大到原图后在有效域内置 128，人物与影子优先置 0。监督导出前，持续出现的人物及天空误检会在同一份面元缓存的 1024 长边网格单遍最近 LAS 深度投影（无累加与法向混合缓冲）上重新核验并置回静态 255，并同步执行每镜头固定自遮挡物（如 UGREEN USB 插头/线缆或支架边缘）跨运动位姿时序梯度一致性检出与掩码屏蔽（`--no-static-masks` 或 `--no-las-supervision` 时不做，交付的是上述 SAM3 掩码）：
- 人物/影子静态恢复与固定自遮挡屏蔽：每个人物/影子连通块（面积不少于 16 个 1024 长边网格像素；若触及有效域内圈环带且面积占该镜头有效域 `>= 0.5%` 则记为 `operator_rim` 禁止恢复）取其 LAS 点的世界坐标中位数作为位置，忽略自身 0.5 m 内视图并将观测相机按 0.5 m 空间网格去重后统计在该处标为 0 的视点格占比、时间跨度与被标视点空间展开距离（`>= 1.5 m`）；比例不低于 0.2、跨度不低于 40 s 且至少 8 个不同视点格能看到时视为静态（画框、海报里的人物，一直坐着不动的人），块内 0 置回 255（静止段重复曝光不满足空间展开门槛，操作员保持被遮）。静态块 8% 图宽内若有继续被遮的块，它也保持被遮（影子跟随所属人物）。在进入光度标定前，另按每镜头选取相距至少 0.8 m（不足 12 帧时回退 0.4 m）的至多 48 幅已注册帧在 320 格网统计梯度时序一致性（`||mean(∇I)|| / (mean(||∇I||) + 0.03) >= 0.62` 且 `mean(||∇I||) >= 0.028`），抽取贴近有效域边界的封闭小腔（单块 `<= 6%`）与边缘粘连带（总量超 `15%` 熔断）作为该镜头固定 rig 自遮挡 `rig_masks`，同步剔除出光度样本、漫反射权重与最终输出掩码（置 `0`）。
- 天空误检与室内识别（配合 `GeosunSplat` 默认统一的 `segment_and_ignore`）：
  1. 连通块表面核验：将每幅图未侵蚀的 `128` 区域缩放到 1024 网格后求 8 连通块；面积不少于 16 且包围盒宽高均大于 4 像素的块，用 5×5 椭圆核（零边界）向内腐蚀 2 像素以隔开树梢与屋檐 LAS 飞散点；若腐蚀核仍有至少 16 像素、其中有效 LAS 深度像素不少于 12 个且占比不低于 50%，判为实体表面，将该块外扩 1 格后在原图交 `128` 置回 255。
  2. 场景级封闭室内回退与室外 MoGe-2 天空补充：剔除实体表面块后，统计其余天空像素占该镜头未腐蚀有效域面积不低于 0.5% 的已注册照片数 `images_with_open_sky`；若不足 `min(8, ceil(注册照片数 / 2))` 幅或不足已注册照片的 5%，判为封闭室内场景（`sky.kept = false`），将全部已注册照片掩码中的剩余 `128` 均置回 255，覆盖无 LAS 回波的镜面/亚克力灯箱，并同步恢复该处的 MoGe 深度与法向监督；室外场景（`sky.kept = true`）则保留剩余真实天空 `128` 供训练施加不透明度惩罚，当原图最长边超过 `2200 px` 时以半分辨率（`ColorHalf`）解码并在 ROI 内执行色彩局部引导滤波细化及枝叶天孔清理后回写原图可行域（保持与全分辨率相同的引导滤波等效半径，并对 `5×5` 腐蚀后的 LAS 实体内核与非可行域严格硬锁），在 `sky` 中记录 `edge_refined_images`、`edge_to_sky_pixels` 与 `edge_to_static_pixels`。随后在监督导出阶段，对 `sky.kept == true` 的室外交付，复用 MoGe-2 原始无效区（`w_sum == 0`、无 LAS 射线命中、`ray_world.z > -0.02`、避开监督网格 `0`-忽略区 2 px 膨胀带，并先对候选 `moge_sky_grid` 做 `5×5` 椭圆腐蚀以防低分辨率漏掩吞噬 1–2 px 细电线）在单一阶段直接升采样并仅将交付 `masks/` 中原 `255` 补标为 `128`（严守原有 `0` 与 `128`，补齐强光耀斑及构架大镂空处 SAM3 漏标天空；统计写入 `supervision.json` 的 `moge_sky_fusion`）；并在生成初始化 `roi_cropbox` 时同步将对齐后 MoGe-2 深度越出 `roi_cropbox` 出射面 `1.5 m` 以上且无 `<= t_exit + 1.0 m` 盒内 LAS 命中的超远景连通块（面积 `>= 16` 监督格）从 `255` 置为 `0`（不改写既有 `128` 天空与 `0`，统计写入 `supervision.json` 的 `out_of_box_ignore`；封闭/半室内场景在 `sky.kept == false` 且开启静态掩码与 PLY 时同样执行上述盒外忽略，并叠加经 2 px `0` 保护带与 `5×5` 椭圆腐蚀的上球面无 LAS 的 MoGe-2 无效天空区映射为 `0`，严格保持 `{0, 255}` 且不写出 `128/192`、不置位 `kFlagHasSolidMaskBand`）；接着在同一网格按 3×3 深度连续且 5×5 椭圆腐蚀后的 LAS 实心区或下球面（`ray_world.z < -0.05`，但对 `-0.35 < ray_world.z < -0.05` 且无原始 LAS 命中的 MoGe 无效区或远距谷地 `metric_depth > max(0.50 * t_exit, 8 m)` 不强升实心，以避免裁剪盒边缘山谷裂缝）并剔除天空 5×5 膨胀带与盒外忽略区，直接将交付掩码中的原 `255` 细分为实心 `255`（`Solid Keep`）与过渡 `192`（`Transition Keep`，同步统计 `solid_keep_pixels` 与 `transition_keep_pixels` 并在 `scene.dat` 置位 `kFlagHasSolidMaskBand`，不再使用 `masks_fused` 临时目录）。
- 多视角光度校准、有界匀光与运动模糊帧级标量权重（v7，`manifest.json -> images[].blur_weight`）：在 320 长边网格上结合经过 5×5 抑遮挡清洗的 LAS 射线深度，执行多视角光度标定、安全匀光规划与单帧运动模糊/失焦降权（不再输出启发式过曝硬屏蔽、多视角阴影/肩部衰减及 `weights/` PNG）：
  1. **3 通道 Schur-Complement 光度标定、分镜头 EXIF 自验先验、曝光时序平滑与有界源头匀光**：融合带法向/入射角筛选的 LAS 表面 0.20 m 体素轨迹（三径向带分层采样）与高置信静态 SfM 3D 点轨迹（`reproj < 2.0 px`、`sRGB 0.12–0.76` 平滑中灰区），按 1 m 世界坐标体素确定性划分 10% 空间块留出集（`holdout`）。先并行读取输入 JPEG 的 EXIF 曝光参数 `log2(t/N^2 * ISO)`，并**按左右镜头独立核验**：当单镜头有效率 `>= 90%`、`p95 - p5 >= 0.25 EV` 且在至少 30 条同镜头训练轨迹（EXIF 跨度 `>= 0.20 EV`）上拟合线性亮度响应斜率 $\alpha_c \in [0.50, 1.20]$ 后使中位残差严格小于原始亮度的 `0.95×` 时，仅对该镜头激活权重 `0.5` 的软 EXIF 曝光先验（防止第二镜头复用或独立 AE 导致全局被拒或误锚）；其余镜头施加弱全局阻尼 `1e-2` 并为双镜头同镜相邻帧（`dt <= 2.5 s`）加入 Huber 时序曝光平滑（权重 `0.25`、`delta = 0.15 EV`）。对 R/G/B 三个物理线性通道独立执行精确 per-track Schur 消元 Huber IRLS（二轮外点剔除 `0.40 EV` 并在 Pass 2 重建连通分量、对剔除后仍脱离主分量的孤立帧按同镜头最近有效邻域时序桥接，消除离群帧 `0 - med` 跳变）联合求解每镜头 3 阶 KB8 径向暗角多项式（`exp2` 基，物理边界 `[0.40, 1.05]` 与留出集增益校验自动降阶 `3 -> 2 -> 0`）与每帧相对曝光；随后按亮度加权分解每帧 EV，并对两镜头 `log2(R/G)`、`log2(B/G)` 分别做 1D 时序 Huber 平滑（`dt <= 2.5 s`、`±0.80 EV` 限幅、保持中性灰亮度不变）。接着以全场景 EV 的 1D 高斯 KDE 众数 `reference_ev` 为目标，在静态像素余量与分布约束下规划安全像素匀光迁移量 `pixel_ev_shift`（提亮不超过 `0.30 EV` 且受 `p98` 线性 `0.92` 高光余量限制；压暗不超过 `0.80 EV` 且满足 `p50 >= 0.30`、`p10 >= 0.06` 及高亮饱和像素 `lum >= 0.94 && max_rgb >= 0.975` 占比 `0.5%–2.0%` 线性降额），并记录 `new_clip_rate` / `darkened_sat_rate` 诊断统计（不再反向改写 `masks/`）。导出阶段在物理线性空间执行去 3 通道暗角、3 通道白平衡、`-pixel_ev_shift` 匀光及 `0.92` 起双曲软拐点压缩并以 Q=97 4:4:4 RGB JPEG 写出，同时剥离过时原图 EXIF `APP1`（保留 ICC/XMP 等非 EXIF 段，残余 `residual_ev` 仅记录在 `manifest.json` 供诊断，不再伪造合成 EXIF 注入下游；`manifest.images` 同步记录 `residual_ev`、`raw_relative_ev`、`pixel_ev_shift`、`wb_gains` 与 `blur_weight`）。
  2. **仅运动模糊帧级标量权重与无误判静止 `255` 掩码（高光/阴影交由下游 SB 与在线光度适配处理）**：离线阶段不再写入任何启发式过曝硬掩码 `clip_mask` 到 `masks/`（`masks/` 的 `0` 仅来自人物、有效域外与出射面外超远景忽略区），也不再做多视角 `w_dark`（阴影）与 `w_shoulder`（高光肩部）降权、`1.5 px` 掩码边界羽化或冗余 `weights/` 图像生成，避免把静物阴影或砾石路面压黑、造成三维点表面收敛饥饿或浪费磁盘/解码开销。运动模糊/严重失焦降权基于 1/4 原图静态边缘锐度相对同镜头平静中位 `s_ref` 与转动角速度联合判定（转动 `> 25°/s` 且相对锐度 `< 0.85` 线性平滑降至最低 `0.20`，或绝对失焦 `< 0.55` 平滑降至最低 `0.15`），作为每帧标量 `blur_weight` 直接记录在 `manifest.json -> images[].blur_weight`（`request.photometric_normalization.version = 7`，`photometric_weights.storage = "manifest_scalar"`）；内部 `cache/static_masks/diffuse_views.bin` 仍保留用于 `points3D.ply` 漫反射重着色；下游 `GeosunSplat` 默认训练参数采用纯漫反射单一路线，默认启用 `"sh_degree": 0`、`"sh_degree_interval": 1000`、`"sb_lobes": 2`、`"sb_params_lr": 0.0025`、`"sb_color_reg": 0.15`、`"sb_chroma_reg": 0.6`、`"sb_min_beta": 0.25`、`"sb_start_iter": 300`、`"sb_strip_on_export": true`、`"value_only_geometry_grad": true`（GUT 默认切断外部深度/法向对 `alpha`/透射率的梯度回传，完整保留 `depth_distortion` 耦合梯度）、`"bg_mode": "skybox"`、`"use_exposure_correction": true`、`"exposure_correction_grid_start_iter": 1000`、`"ppisp_exposure_from_exif": false` 与 `"color_variance_weight": 0.05`（走“源头安全匀光 + 帧级模糊标量降权 + 下游零初值 PPISP/双边残差网格”单一路线）。结果统计写入 `photometric`（`vignetting_*`、`holdout`、`exposure`、`white_balance`、`homogenization`、`motion_blur`、`diffuse_weights`、`seconds`）。

以上规则与 `sky`、`photometric` 统计一并写入 `cache/static_masks.json`。因此同一画面在不同视图中不会被一部分遮、一部分不遮，交付的掩码和深度、法向监督用同一份掩码。SfM 只提取 255 区域；有效域按初始标定冻结。

深度和法向监督默认在导出阶段生成，采用 LAS 尺度与平面法向协同对齐的 MoGe-2 SSI 监督（`source = "moge2_ssi"`、`depth_source = "moge2_ssi"`、`depth_alignment = "las_face_bilateral_v2"`、`depth_encoding = "linear_[min_d,max_d]_to_[0.02,1.0]*65535"`、`normal_source = "moge2_normals"`、`normal_alignment = "las_surfel_robust_v1"`、`photo_input = "delivered_images"`）；`run` 与独立 `export` 均可用 `--no-las-supervision` 关闭监督（并跳过静态掩码核验）。监督图默认最长边 1024（`--supervision-max-size`，128–4096），不放大原图，相机内参按输出尺寸缩放。深度是尺度偏移不变（SSI）沿视线距离，uint16 灰度 PNG（`depth_format = "uint16_png_ssi"`、`depth_type = "ray_distance"`），0 表示无效，有效像素按 `[0.1%, 99.9%]` 抗极端离群后的 `[min_d, max_d]` 线性映射到 `[0.02, 1.0] * 65535`（`[1311, 65535]`）。法向是 OpenCV 相机坐标下朝向相机的单位向量（`normal_frame = "opencv_camera"`），RGB 为 `round(127.5*(n+1))`，`(0, 0, 0)` 表示无效。`GeosunSplat` 读取 `supervision.json`（或交付态 `scene.dat`）后自动关闭内置单目重复推理并将相机法向空间设为 `camera-opencv`；当命中 `depth_alignment = "las_*"` 与 `depth_encoding = "linear_[min_d,max_d]_to_[0.02,1.0]*65535"` 时，直接按每帧 `[min_distance_m, max_distance_m]` 构造精确米制锚点跳过 RANSAC 拟合，并在 3DGUT 路径启用边界掩码死区 Huber 米制深度、无量纲相对深度失真与 5×5 保守 Free-Space 抑制（非 LAS 对齐包仍保持原 `ssi` RANSAC 通路）；沿视线深度须用其 GUT 光栅化（`--gut`，`GeosunSplat` 默认已开启）训练；图像仍保留原始鱼眼畸变。

静态掩码核验与监督预投影共用单遍最近 LAS 面元投影（不读取初始化 PLY，不单独输出原始 LAS 深度/法向图）：在 LAS 扫描期按已注册相机中心包络向外扩 `65.535 m + 2.5 m` 预裁剪超出任何相机有效射程的点；当保留点数超出 GPU 显存预算与 1 亿面元上限时，仅在完成 `LasReachData` 共享之后对副本点云执行 `{5 mm, 7.5 mm, 10 mm}` 自适应体素重心 CUDA 去重以装入显存常驻缓存，再用相机相对 `FP32` 核函数与 4 槽 pinned host 异步写盘将投影深度与法向写入 `.las_scratch/las_proj.bin`。导出阶段在 `WriteColmap` 完成后即提前异步启动初始化 PLY 导出与 `PrepareSupervisionLasProjections`，与 CPU 侧照片（预计算 `VignettingMap` + 16 行 JPEG 批处理）及掩码（低压缩快滤波 PNG）并发重叠，写入 `.las_scratch/las_proj.bin` 后立即释放 GPU 面元缓存再启动 MoGe-2 推理（输入端由有界多线程以 `ColorRgb` + 浮点可分离 `Resize` 预加载）。`--supervision-cache-mb` 设置该 LAS 面元缓存的 GPU 上限（默认 4096 MiB，1–8192），实际预算不超过空闲显存的四分之一，超出预算时以紧凑文件双缓冲上传。

MoGe-2 监督导出流程：每个镜头按监督图相机规划一组 560×560 的方形 90° 透视子图（160° 鱼眼通常为 1 张前向加一圈倾斜 50° 共 6–7 张，每条有效视线离某张子图边缘至少 5°）；`lenses` 的 `plan` 记录该组规划。直接读取已写出的交付图 `images/`（含去暗角、白平衡、有界匀光与高光软拐点压缩），先在 CPU 按面积缩小到子图中心像素密度的 2 倍，再在 GPU 核函数中双线性重采样到各子图；卷帘快门交付下按每幅照片的读出转角 `ω` 对每个子图像素做 3 步不动点去卷帘反向映射，直接抽取对齐参考姿态 `s = 0` 的透视子图消除转身切线错位。MoGe-2 按引擎支持的最大动态批大小（默认 `B = 1..8`，低显存收敛至 `<= 4`）分批推理，在 64×64 网格上按已知焦距恢复 z 偏移并换算成沿视线距离与子图法向，随后结合 3×3 局部深度相干性与 LAS/MoGe 法向及入射角一致性计算逐像素几何置信度，各子图对经过 5×5 局部最小抑遮挡穿透清洗后的 LAS 深度做置信度加权的稳健尺度与 Cauchy IRLS 仿射对齐（至少 256 个有效样本，优先使用高置信样本估初值），缺乏足够 LAS 支撑的子图回退重叠区中位比值，加权混合射线距离与单位法向，并在 `[log d, x, y]` 三维双边网格上按几何置信度加权对对数残差做保边平滑校准（剔除玻璃穿透与严重离群点），在卷帘快门下将融合法向旋回像素读出线相机系（`normal_estimator` 记为 `moge2_faces_readout_line`，全局快门为 `moge2_faces`），接着在稠密局部共面且深度一致的 LAS 区域（5×5 共面检验与多道稳健门控，最高权重 `0.85`）将平滑后的 LAS 面元法向稳健融合进 MoGe-2 法向，确保法向朝向相机。

最终在交付掩码细分为实心/过渡前先应用静态前景 `255`（排除天空 `128`、动态人物/有效域外/盒外超远景 `0`）、可选 `--supervision-mask-dir` 排除掩码以及 `--supervision-boundary`（默认 4 个监督图像素，1–32；`128` 天空区收紧为 `min(boundary, 1)`）膨胀边界屏蔽区：屏蔽区及 MoGe-2 无效像素在 `depths/` 置 `0`、在 `normals/` 置 `(0, 0, 0)`；之后交付 `masks/` 再将静态前景 `255` 细分为实心 `255` 与过渡 `192`。原照片保持不变；整包须同时具有有效深度与有效法向像素。几何引擎取自 `--supervision-models` 的模型包；未指定时 `run` 用 `--models`，否则用默认模型目录，缺少 `geometry` 引擎时在解析参数阶段即报错。

`supervision.json` 记录 `source = "moge2_ssi"`、`depth_source = "moge2_ssi"`、`depth_alignment = "las_face_bilateral_v2"`、`depth_encoding = "linear_[min_d,max_d]_to_[0.02,1.0]*65535"`、`normal_source = "moge2_normals"`、`normal_alignment = "las_surfel_robust_v1"`、`photo_input = "delivered_images"`、`depth_format = "uint16_png_ssi"`、`depth_type = "ray_distance"`、`normal_format = "rgb8_png"`、`normal_frame = "opencv_camera"`、`normal_estimator`、`semantic_margin_pixels`、`photometric_weights`、`geometry_model`（模型包、引擎 SHA256 与文件身份、来源、子图尺寸、token 数）、`lenses`、逐图字节数/有效像素/距离范围/分面尺度和偏移及 `las_alignment`、`las_normal_fusion`、`moge_sky_fusion`（室外启用时）、`out_of_box_ignore`（开启静态掩码且启用 PLY 时）统计、`inference` 与 `timing`；请求身份包含 `max_size`、`boundary_pixels`、`rolling_shutter`、`depth_alignment`、`normal_alignment`、`photo_input`、`las_file`、几何引擎身份、静态掩码（含室外 MoGe-2 天空融合标记）与额外排除掩码元数据（以及裁剪窗口）。

manifest 的 request.supervision 记录监督请求身份。supervision 字段与 `supervision.json` 相同，保存按已注册照片原顺序排列的尺寸、文件字节数及有效像素数量。`check` 逐图回读，核对 `supervision.json` 合同字段、类型、尺寸、身份、有效像素数量、SSI 深度编码范围（非零像素 `>= 1311`）、法向单位长度及其对应有效深度（`has_normal => has_depth`）。关闭监督时不生成这些字段和文件。

manifest 保存请求、已注册图像身份、文件大小、初始化参数；启用静态掩码时另含 `static_masks`（保存 `cache/static_masks.json` 中除逐连通块明细 `component_rows` 之外的统计与规则摘要，包括 `sky` 字段）。卷帘校正被采用时 request 另含 `rolling_shutter`：`cache/shutter.json` 的文件身份与 `photos: "original"`。图像条目的 image_index 是原输入的 0 起始索引。quality 保存所选模型拟合验收和限值。省略 PLY 时不生成 initialization.json，清单中的 initialization 为 null。

manifest 和 quality 的 registration 保存 complete、selected_images、registered_images，以及 unregistered_images 名单（image_index、name、0 起始 camera）。默认首次停滞就处理已注册部分；可配置 `sfm_repair_rounds=1` 或 `2`，在补匹配轮数用完后处理已注册部分。子集收尾还会排除末尾标定可靠支撑不足的曝光，其原始索引和支撑记录保存在 sfm.calibration_selection。只有通过支撑检查的已注册照片参与后续优化、几何验收及配准；原有验收门限不变。quality.images 保留全部输入的顺序与 registered 标记，未注册条目的观测数为 0、误差统计为空。quality.passed 表示已重建部分通过验收，不表示全部照片注册成功；check 同时返回 registration。

quality.calibration 保存两镜头的初始与最终内参、主点偏移，以及每 20° 入射角区间的重投影误差。角度按初始标定计算，便于比较镜头中心与边缘；这些统计是拟合诊断，不代表独立精度。

quality.track_lengths 保存有效三维点的轨迹长度数量、中位数和 P90，tracks_at_least_3、tracks_at_least_8 保存至少 3、8 次观测的点数，便于结合每图观测数及 occupied_cells 比较配对策略的覆盖。

`result.json` 的 joint 保存联合优化候选的完整质量、点位移统计、逐图退化明细、各项接受条件及 failed_checks；候选被拒绝时保留所选原模型，验收阈值不因诊断而放宽。

默认在 LAS 对齐后执行卷帘快门校正和独立稀疏点清理，再导出最终所选模型。`result.json` 的 alignment、joint、sfm 是各阶段原报告；shutter 保存读出时间、读出转动与平移统计、`imu_attitude`（含曝光–IMU 时钟偏置自标定 `time_offset`）、各镜头读出一致性、留出误差、同组 LAS 平面误差、观测换算位移、各项检查及 used；cleanup 单独保存稀疏点清理与验收。配置 `"rolling_shutter": false` 时 shutter.enabled=false。quality 与 navigation_error_m 更新为最终模型统计。

清理候选未通过时保留清理前的模型，未采用原因明确记录。允许清理最多 1% 的已注册照片，且每镜头至少保留 98%、可靠 LAS 支撑轨迹至少保留 90%；最终照片名单以交付 registration 为准。清理不改变相机内参和位姿，也不改变 LAS 初始化 PLY。

同级 `.pending` 中完成写入及回读后重命名发布。同一请求的完整包可复用，不同请求拒绝覆盖。`check --output` 只依赖交付包，检查结构、引用、尺寸、光度归一化图不含残留 EXIF 曝光标签（`!ReadJpegExifEv`）、PLY 和几何拟合，不代表独立精度或渲染效果。

`manifest.json` 的 `project` 记录选中的 PCC `.pro` 文件名（使用 `--camera-calib` 时为空字符串）。`check --output DIR --project FILE.pro`（可给路径，按文件名比较）同时核对交付包是否来自指定解算项目。

格式依据：[COLMAP output format](https://colmap.github.io/format.html)。

## 卷帘快门交付

卷帘校正被采用的模型交付原图与原掩码（默认按有效域无损裁剪），特征坐标为交付图像像素，位姿为参考位姿；`rolling_shutter.json` 给出每幅照片的读出运动。按全局快门读取时视图间仍有卷帘偏差，下游须使用该文件（`GeosunSplat` 在 `--gut` 且未开启 undistort 时按卷帘相机训练，否则告警并按全局快门处理）。照片不做重采样：读出平移的像素偏移随深度变化，按 LAS 距离重采样会在近处动态物体和 LAS 空洞处错位。points3D.bin 的 error、quality.json 与 `check` 均按卷帘投影计算；监督导出的 90° 透视子图先按读出转角去卷帘采样至参考姿态 `s = 0`，融合后的法向再旋回各像素自身的读出线相机系。supervision.json 的 projection 为 `rolling_shutter_readout_line`，normal_estimator 为 `moge2_faces_readout_line`。

`rolling_shutter.json` 是卷帘交付的相机接口：

```text
readout_axis   "rows" 或 "columns"，两镜头共用
cameras        [{camera_id, readout_s}]，readout_s 为整帧读出时间（秒），符号表示读出先后
images         [{image_id, camera_id, name, rotation_rad[3], velocity_m_s[3], translation_m[3]}]，与 images.bin 的 ID 一致；读取时 camera_id 可省略，存在即须与 images.bin 相符
```

读出比例 `s = (c - N/2)/N`，c 为像素沿读出轴的坐标（左上像素中心为 0.5），N 为该轴的图像尺寸。参考位姿为 images.bin 的 world-to-camera `R, t`（s = 0）。三维点 X 在读出比例 s 处的相机坐标为 `p(s) = Exp(s[rotation_rad]×)(R X + t - s·translation_m)`，`translation_m = readout_s · velocity_m_s`；rotation_rad、velocity_m_s、translation_m 均在 OpenCV 参考相机坐标中，rotation_rad 与 translation_m 对应整帧读出（每轴角分量优化上界 `0.10` rad）。X 的像素 x 满足 `x = fisheye(p(s(x)))`，从 s = 0 起不动点迭代 3–4 次即收敛；同文件 `model` 字段为 `"SO(3) rolling shutter about the reference pose"`，`result.json` 中 `shutter.imu_attitude.time_offset` 记录曝光–IMU 时钟偏置自标定详情。

## 有效域裁剪交付

`run` 与 `export` 默认把每个镜头的照片、掩码与模型裁到该镜头有效域的外接窗口；`--no-crop-valid-domain` 交付整幅原图。裁剪使下游少处理鱼眼圆外恒为 0 的像素。窗口取该镜头全部已注册照片静态掩码非零像素的外接框，四周各留 16 px（不超出原图）；左上角对齐照片 JPEG 的 MCU 网格。关闭静态掩码或监督时，照片按 DCT 系数无损裁剪、不重新编码并原样保留 EXIF（EXIF 中记录的像素尺寸不改写）；默认启用静态掩码且全局光度校准通过时，在裁剪窗口内于物理线性空间完成去暗角、白平衡、安全匀光与 `0.92` 软拐点压缩并以 Q=97 4:4:4 RGB JPEG 写出，同时剥离过时原图 EXIF `APP1`（保留 ICC/XMP 等非 EXIF 段，残余 `residual_ev` 仅记录在 `manifest.json` 供诊断）。掩码按窗口精确裁剪，帧级运动模糊标量 `blur_weight` 随 `manifest.json` 写出。窗口沿读出轴以图像中心对称，读出比例只按 `N'/N` 缩放（N、N' 为裁剪前后沿读出轴的尺寸）：`rolling_shutter.json` 的 `rotation_rad`、`translation_m` 与 `readout_s` 同乘 `N'/N`，`velocity_m_s` 与参考位姿不变，交付在裁剪后图像上按同一公式 `s = (c - N/2)/N` 使用。

`cameras.bin` 的宽高为窗口尺寸，主点减去窗口原点，畸变参数不变；`images.bin` 的特征坐标减去窗口原点，`points3D.bin` 的 error 按裁剪后的投影重新计算。深度、法向监督按裁剪后的相机生成，静态及额外排除掩码先裁到窗口再缩放到监督图；监督图像素只有在其原图面积内全部有效时才有效（对无效像素做面积缩放，结果须严格为 0）。`manifest.json` 的 request 另含 `crop`（`mode: "valid_domain"` 与两镜头窗口），监督请求另含 `crop_windows`，因此裁剪与未裁剪交付不会被视为同一请求。`check` 对裁剪交付按同样规则回读。

## 下游训练与评测核验契约

结合下游 `GeosunSplat` 默认训练参数（`OptimizationParameters::mrnf_defaults()`），评测与交付核验须遵守以下三项契约：

1. **全视角评测与数据集切分（`eval_all`）**：
   - `GeosunSplat` 默认 `"eval_all": false`、`"test_every": 8`（训练期按每 8 张抽样 1 张作为 `test` 留出集，评估留出视角泛化；开启评测时按 `eval_steps` 执行）。
   - 执行离线全视角评测或全量拟合复核时，须显式开启 `--eval-all`（等价 `"eval_all": true`）：全部已注册视角同时用于训练与评测，`per_image_metrics.json` 中各视图 `"split"` 统一记为 `"train"`，不保留 `test` 留出集，也不对留出相机执行额外姿态重拟合；因此 `--eval-all` 指标反映全场景拟合度，不代表留出泛化精度。
2. **静态前景计分（keep 带 `255` / `192`，`segment_and_ignore`）**：
   - 交付 `masks/` 与 `GeosunSplat` 默认 `"mask_mode": "segment_and_ignore"` 约定统一的四段单通道语义：`255`（`> 224`）为实心前景（`Solid Keep`，满光度权重 + 统一实心 Alpha 缺口铰链屏障与 5×5 孔洞边缘增密扩散，光滑区配合多视角表面后可见性抑制）、`192`（`160 < v <= 224`）为过渡前景（`Transition Keep`，满光度权重、无正/反不透明度强惩罚，在统一 Skybox 上拟合）、`128`（`128 <= v <= 160`）为开放天空（`segment`，配合 `"bg_mode": "skybox"`：室外训练天空球并在启用 `--export-background-variants` 时输出合并背景的 `*_with_background.{ply,sog}`；封闭室内无 `128` 像素时自动退化为 `closed_black` `[0.0, 0.0, 0.0]`）、`0`（`< 128`）为动态人物、固定自遮挡、有效域外与盒外超远景（`ignore`）。
   - 主评测指标（`PSNR`、`SSIM`、`LPIPS`、`FLIP` 及前景色偏 `bias` / `bias_corr`）在 `segment_and_ignore` 下**对 `keep` 前景带（`255` 实心与 `192` 过渡，内部按 uint8 `> 160` 即 `kMaskKeepByteMin` 或浮点 `> 160.5/255` 即 `kMaskKeepMin` 分类）计分**，`128` 天空与 `0` 忽略均不计入前景指标；如需分项查看全图或被遮挡区表现，须配合 `--eval-mask-report mask,unmasked,inverted` 输出对照集合。
   - 该计分口径在所有掩码来源上必须一致：数据集内建 sidecar `masks/`、RGBA `alpha`（`"use_alpha_as_mask": true`）以及离线显式 `--eval-mask masks:<folder>` 在 `segment_and_ignore` 模式下均不得退化为 `mask_threshold = 0.5` 的普通二值化（避免将 `128/255` 天空误纳入 keep，导致过曝天空原图与透明黑底渲染计算 MSE 而引起显著负色偏与 PSNR 失真）。
3. **卷帘快门日志与指标核验**：
   - 当交付包存在 `rolling_shutter.json` 时，下游 `GeosunSplat` 须在初始化与每次评测输出中显式可核验卷帘启用状态：
     - **初始化日志**：满足 `"gut": true` 且 `"undistort": false` 时记录 `Rolling shutter: <N> cameras render with the {row|column} readout motion from rolling_shutter.json`；若条件不满足则明确告警并按全局快门处理。
     - **评测输出**：每次有效评测统计实际激活卷帘渲染的相机数 `rolling_shutter_cameras`（要求 GUT 启用、相机附带卷帘参数、非 `undistort` 针孔网格、非 `EQUIRECTANGULAR` 且读出轴渲染尺寸 `> 1`，并在 `"undistort": true` 且 `"eval_space": "distorted"` 原生 GUT 评测路径保持透传），同时写入运行日志（`Eval: rolling shutter active for <K> / <N> cameras` 与汇总 `EvalMetrics::to_string()` 中的 `rolling_shutter_cameras: K/N`）及 `metrics_report.txt` 中的 `Rolling shutter cameras: K / N`（`metrics.csv` 与 `per_image_metrics.json` 保持既有结构不变）。
     - **核验准则**：按 `GeosunSplat` 默认口径（`"gut": true`、`"undistort": false`、`"eval_space": "distorted"`）评测含 `rolling_shutter.json` 的交付包时，须核验 `K == N > 0`；未附带 `rolling_shutter.json`、关闭 `--gut` 或在去畸变空间评测时则应为 `K == 0`。

## 二进制场景包（`scene.dat` v2）与下游自适应策略

导出编排（[bundle_export.cpp](../src/export/bundle_export.cpp)）在写出 `sparse/0` 与监督产物后，同步写入带 FNV-1a-64 校验的二进制 `scene.dat`（魔数 `GSB1`、v2，定义见 [scene_bundle.h](../src/io/scene_bundle.h)）；`GeosunPre` 不再生成 `<output>/trainer.json`，也不再保留 `trainer-config` 旁路命令，训练超参数与自适应上限统一由 `GeosunSplat` 在加载数据集时通过运行时 `scene_policy` 以 `GeosunSplat` 内置调优默认值（`mrnf_defaults()`，GUI / headless / 交付构建同源）为基线，结合 `scene.dat` 与当前 GPU 总显存动态推导：

- **写入 `scene.dat` 的场景与相机元数据**：`flags`（含 `kFlagHasCropbox`、`kFlagHasSolidMaskBand` 等 14 个能力标志位）、`registered_images`、`selected_images`、`init_point_count`、`geom_point_count`（抽稀前 `voxel_points_before_cap`）、可选定向 `roi_cropbox`（`cropbox_min`、`cropbox_max`、`cropbox_yaw_deg`）、卷帘开关与 L/R `readout_s`、每张已注册图像的 `camera_index`、相对路径名、`depth_range [min_distance_m, max_distance_m]` 与帧级光度权重 `blur_weight`。
- **训练器侧 `scene_policy` 运行时推导**：下游 `GeosunSplat` 按 `registered_images` 与 `test_every` 计算 `N_train`，按 `(N_train / 550)^0.6` 缩放 `iterations` 与细化/重排序/评估步数调度，按 `geom_point_count`、视角数与本机空闲/总显存推导 `max_cap`，并在启用裁剪盒时自动注入定向 `cropbox`；`scene.dat` 未声明监督或掩码时分别关闭深度/法向损失与掩码训练。
- **交付态脱敏与独立复训**：在 `GEOSUN_DELIVERY_MODE` 下，交付包移除 `manifest.json`、`quality.json`、`initialization.json`、`supervision.json`、`rolling_shutter.json` 等明文 JSON 边车，并将 `masks/`、`depths/`、`normals/` 存入 `.gs/c0..c2`；已导出的交付包可直接脱离 `work/` 多次复用于独立训练。

## OSGB 模型交付（`geosun_sdk_start_mesh`）

OSGB 是 3DGS 训练之后**独立可选**的一步：由 SDK 的 `geosun_sdk_start_mesh(model, dataset, output, options)` 触发，或由 `geosun_sdk_start_pipeline_with_mesh(...)` 在训练发布后接着执行；与 `export_format`（`ply` / `sog`）无关，也不属于 `dataset/` 数据集契约。可在已有预处理 + 训练产物时单独补跑，不重新训练。

- **输入**：`model` 必须是可还原的高斯模型——高斯 splat `.ply`（头部含 `opacity` / `scale_0` / `rot_0`）或 `.sog`；普通点云或网格 PLY 会被同步拒绝（`GEOSUN_ERR_INVALID_ARGUMENT`），否则训练器只会按点云重新初始化一个模型。`.resume` 检查点由训练器自身支持、SDK 原样透传，但不作为交付契约（客户流程不使用续训检查点），未做验证。`dataset` 为训练该模型的数据集目录（须含 `scene.dat`、`images/`、`sparse/0/cameras.bin`），用于取相机位姿与照片烘焙纹理。
- **交付目录**（`<output>` 只落下 `osgb/` 与 `logs/`；重建过程中的网格 PLY 是训练器中间产物，留在 `.mesh.pending` 并在发布后删除）：

```text
<output>/
  osgb/
    Model.osgb            # 根节点，列出全部顶层瓦片
    Data/
      Tile_+000_+000/
        Tile_+000_+000_L16_00.osgb   # 各层级，最粗在前、最细在后
        ...
        Tile_+000_+000_L21_00.osgb
        Tile_+000_+000.osgb          # 与最粗层级同内容，供 DasViewer 按文件夹导入
      Tile_+000_+001/ ...
  logs/
    sdk.log               # SDK 编排与校验
    mesh.log              # 训练器全部阶段输出
```

- **瓦片与层级**：单个瓦片按约 `800,000` 面切分（`kOsgbTileFaces`），每个瓦片内部再按 `lod_levels` 生成多级细节，层级文件按 `L<序号>_<分片>` 命名，末级另存一份以瓦片目录名为名的副本。实测（`work/篮球场-sdk124-verify`，536 视角）为 `128` 瓦片 × `6` 层级 = `768` 层级文件、`897` 个 `.osgb`、约 `1.79 GB`。
- **纹理**：`texture_size` 为纹理页边长（默认 `4096`，允许 `256..8192`）；`texel_size` 为表面纹素尺寸（`0` 时取 `0.25 ×` 体素尺寸自动推导）；`texture_sharpen` 为纹理页反锐化强度（默认 `0.5`，`< 0` 沿用训练器默认）；`lod_levels` 默认 `6`（`1..8`）。
- **坐标系**：模型位于数据集自身坐标系（与 `images.bin` 位姿同系），训练器不再写 `metadata.xml`，产物因此不带任何地理参考；需要真实地理坐标时由宿主按 `scene.dat` 的 `roi_cropbox` 与外部地理配准信息自行生成 SRS 侧车并在查看器中应用。
- **结果读取**：`geosun_sdk_get_osgb_result` 返回 `osgb_dir`、`mesh_vertices`、`mesh_faces`、`tiles`、`level_files`、`views`。
- **错误与取消**：内存不足映射为 `GEOSUN_ERR_INSUFFICIENT_MEMORY`（训练器 `lfs::Error[ResourceExhausted/...]`，jsonl 无 `failed` 事件时回退扫描 `logs/mesh.log` 尾部）；其余失败为 `GEOSUN_ERR_EXPORT_FAILED`，阶段名见 `GeosunTaskStatus::stage_name`。训练器 mesh 子命令不响应取消事件，`geosun_sdk_cancel` 会强杀子进程并清理 `.mesh.pending`，`<output>/osgb` 不会出现半成品。
