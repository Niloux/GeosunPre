# 深度与法向监督

`run` 的导出阶段及独立 `export` 默认采用**LAS 尺度与平面法向协同对齐的 MoGe-2 SSI 监督**（`moge2_ssi`，`depth_alignment = "las_face_bilateral_v2"`、`normal_alignment = "las_surfel_robust_v1"`、`photo_input = "delivered_images"`）：基于 MoGe-2 ViT-L normal 几何引擎消费已导出的校准交付图 `images/`（去暗角/白平衡/有界匀光与软拐点压缩），输出尺度偏移不变（SSI）的 16 位相对射线距离图（`depth_source = "moge2_ssi"`、`depth_format = "uint16_png_ssi"`、`depth_type = "ray_distance"`）与 OpenCV 相机系朝向相机的密集法向图（`normal_source = "moge2_normals"`、`normal_frame = "opencv_camera"`），并借由单遍投影的 LAS 射线距离与局部平整面元法向消弭跨子图尺度漂移、近地面系统偏深及平面区域法向噪点。`--no-las-supervision` 关闭监督（并跳过静态掩码核验）。已有调试工作目录可以直接导出到新目录，无需重跑重建：

```powershell
.\run.ps1 export --work "work/场景" --output "D:/成果/场景-supervised"
```

改变导出选项时使用新交付目录。续跑已有无监督交付时，可指定新 `--output`，或加 `--no-las-supervision` 复用原包。

## 导出流程与编码约定

1. **LAS 射线深度与面元法向预投影及缓存复用**：在加载 TensorRT 几何引擎前，沿最终交付相机与有效读出运动执行单遍 GPU 最近 LAS 面元深度与相机系法向投影（将 32 位深度与 32 位八面体法向编码打包为 64 位原子最小键，仅对具备平面法向且邻域完备 `radius > 0`、非掠射 `den <= -0.15` 的面元写入法向，静态掩码重算时直接复用同一份 `LasSurfelCache`），并在构建相机可达域索引时同步写出紧致 `LasReachData`（`las-coordinates.cache` + `las-rgb.cache`）供并行 `ExportLasPly` 消费以省去第二次整盘读取 LAS；待写入 `.las_scratch/las_proj.bin` 临时缓存后立即释放 LAS GPU 缓存，PLY 导出完成即由 RAII 自动清理临时点云缓存，再启动 MoGe-2 推理。`--supervision-cache-mb` 设置该 LAS 面元缓存的 GPU 上限（默认 4096 MiB，1–8192），实际预算不超过空闲显存的四分之一，超出预算时以紧凑文件双缓冲上传。
2. **透视子图规划与 GPU 重采样**：按监督图相机规划覆盖完整 160° 有效鱼眼视场的 560×560 方形 90° 透视子图（160° 鱼眼通常为 1 张前向加一圈倾斜 50° 共 6–7 张，每条有效视线距子图边缘至少 5°）。直接读取已写出的交付图 `images/`（当光度校准启用时即完成 3 通道去暗角、白平衡、有界匀光与软拐点压缩的校准图），先按面积缩小到子图中心像素密度的 2 倍，再在 GPU 核函数中双线性重采样到各子图；卷帘快门交付下按每幅照片的读出转角 `ω` 对每个子图像素做 3 步不动点去卷帘反向映射，抽取对齐参考姿态 `s = 0` 的透视子图。
3. **MoGe-2 推理、逐子图 LAS 对齐、三维双边细化与 LAS 平面法向融合**：MoGe-2 按引擎动态批大小（默认 `B = 1..8`，低显存按 `< 5 GiB -> <= 4`、`< 2 GiB -> <= 2`、`< 1 GiB -> 1` 阶梯降批，TensorRT 工作区按实际输入形状分配）分批推理得到 `points`、`normal`、`mask` 与 `metric_scale`，在 64×64 网格上用已知子图焦距恢复 z 偏移并换算为沿视线距离与参考相机系单位法向（强制朝向相机，并在卷帘快门下将融合法向旋回各像素自身的读出线相机系）。对投影 LAS 深度先经 5×5 局部最小抑遮挡清洗（`d <= mmin * 1.06 + 0.02`，剔除透过前景点隙或镜面漏出的背景穿透点），并逐像素计算几何置信度（综合 3×3 局部深度相干支持数、LAS 面元掠射角与 MoGe/LAS 法向余弦一致性，对孤立细结构边缘飞散点与玻璃/强反穿透点连续降权至 `0.05..1.0`）；随后分面优先以高置信采样（`>= 0.25`）与 LAS 做稳健尺度和必要时置信度与相对误差加权的 Cauchy IRLS 仿射对齐（至少 256 个静态高权重采样；仅在景深跨度充足且明显降差时采用仿射偏移，其余无足够 LAS 支撑的子图回退重叠区中位比值），加权混合到监督网格；再在 `[log d, x, y]` 三维双边网格上按几何置信度加权对对数残差做两遍保边平滑校正（正方向玻璃/镜面穿透阈值恒为 `0.45`，首遍允许高置信 `>= 0.25` 密集前景 LAS 按负门限 `0.85` 拉回 MoGe 偏深过冲，次遍收紧回 `±0.45`，无 LAS 区域平滑衰减回 0）。随后在 `d < 30 m`、深度相对差 `|log(d_las / d_moge)| < 0.16`、5×5 局部共面检验（至少 `13` 邻域内点且角离散度 `< 12°`）、非掠射与法向夹角 `< 55°` 门控下，以最高权重 `0.85` 将局部平滑 LAS 平面法向稳健加权融合进 MoGe-2 法向（保留非平面细节、玻璃与稀疏区原生 MoGe-2 法向），最后按静态允许像素的 `[0.1%, 99.9%]` 分位夹紧 `[min_d, max_d]` 避免极近边角伪影压缩 16 位编码动态范围。
4. **语义掩码与分级边界屏蔽（含室外 MoGe-2 天空融合与盒外远景忽略）**：将静态掩码与可选 `--supervision-mask-dir` 额外排除掩码拆分为 `0`（动态人物、额外排除与有效域外）和 `128`（天空）两路缩放到监督网格（区域内全足迹均为 `255` 才为静态），再执行分级边界膨胀：`0` 忽略区保持 `--supervision-boundary`（默认 4 个监督图像素，1–32）膨胀以防止动态人影边缘深度泄漏；`128` 天空区收紧为 `min(boundary, 1)`（默认 1 个监督图像素）以完整保留高空电线、钢构架与屋檐边缘监督，屏蔽区在 `depths/` 写为 `0`、在 `normals/` 写为 `(0, 0, 0)`。若静态掩码未关闭且场景为保留开放天空的室外场景（`static_masks.sky.kept == true`），同时将 MoGe-2 推理阶段因多面均无效（`w_sum == 0`）、无 LAS 射线命中、参考光线位于地平线上方（`ray_world.z > -0.02`）且避开 `0` 忽略区在监督网格膨胀 2 px 保护带的区域先经 `5×5` 椭圆腐蚀（保护 1–2 px 细电线）再升采样回交付图并仅将 `255` 补标为 `128`（严守原有 `0` 与 `128`，封闭室内 `sky.kept == false` 及 `--no-static-masks` 不触发）；当同时生成初始化 `roi_cropbox` 时，对对齐后 MoGe-2 深度穿过 `roi_cropbox` 出射面 `> 1.5 m` 且无 `<= t_exit + 1.0 m` 盒内 LAS 命中的超远景连通块（面积 `>= 16` 监督格），同步在监督输出与交付掩码中将原 `255` 置为 `0`（忽略，避免裁剪盒内壁拉出代偿细丝）；随后在同一网格上结合 3×3 深度连续并经 5×5 椭圆腐蚀的 LAS 实心区与下球面（`ray_world.z < -0.05`），剔除天空 5×5 膨胀带与盒外忽略区，将交付掩码中的 `255` 细分为 `255`（`Solid Keep`）与 `192`（`Transition Keep`，无 LAS 命中的高层建筑、树冠与细线由统一 Skybox 光度拟合），并在 `scene.dat` 置位 `kFlagHasSolidMaskBand`。
5. **SSI 深度与法向 PNG 编码**：
   - `depths/`：16 位单通道 PNG，`0` 表示无效；对有效允许像素上的对齐后射线距离按 `[min_d, max_d]` 线性映射到 `[0.02, 1.0] * 65535` 并截断至 `[1311, 65535]`（`depth_encoding = "linear_[min_d,max_d]_to_[0.02,1.0]*65535"`，每帧 `min_distance_m` / `max_distance_m` 同步写入 `supervision.json`，供下游还原精确米制射线距离）。
   - `normals/`：8 位三通道 RGB PNG，OpenCV 相机坐标系朝向相机，编码为 `round(127.5 * (n + 1))`，无效像素为 `(0, 0, 0)`。

几何引擎取自 `--supervision-models` 的模型包；未指定时 `run` 用 `--models`，否则用默认模型目录。`--supervision-max-size` 调整最长边（默认 1024 px，128–4096，不放大原图）。静态掩码核验与监督深度投影共用一次 LAS 解析，并在导出默认开启监督与 PLY 时将该次扫描产出的相机可达域点集与 RGB（`LasReachData`）直接递交给 `ExportLasPly`，在 TensorRT 推理前释放 LAS GPU 与临时点云缓存，且两者的投影批大小均按当前相机实际图像数、160 张上限与空闲显存四分之一（封顶 1 GiB / 2 GiB）动态收缩；`--supervision-cache-mb` 设置该 LAS 缓存的 GPU 上限，默认 4096 MiB（1–8192，且不超过空闲显存四分之一）。

几何过滤不识别玻璃材质。可用 `--supervision-mask-dir DIR` 追加仅影响几何监督的排除掩码：按 `DIR/{L,R}/**.JPG.png` 保存原图尺寸灰度 PNG，仅 255 保留；未提供文件的照片沿用原静态区域。不同排除掩码使用新交付目录。

## 下游训练与核验

`GeosunSplat` 以交付目录为数据路径，直接读取 `depths/`、`normals/`、`manifest.json`（`images[].blur_weight` 帧级运动模糊权重）和 `supervision.json`：识别到 `depth_format = "uint16_png_ssi"`、`depth_type = "ray_distance"` 与 `normal_frame = "opencv_camera"` 后，关闭 `depth_auto_generate` 与 `normal_auto_generate` 并将 `normal_loss_space` 设为 `camera-opencv`（若为 `auto`）；若同时命中 `depth_alignment = "las_*"` 与 `depth_encoding = "linear_[min_d,max_d]_to_[0.02,1.0]*65535"`，则直接按每帧 `[min_distance_m, max_distance_m]` 构造精确米制锚点（跳过 RANSAC 拟合），并在 3DGUT 路径启用边界掩码死区 Huber 米制深度、无量纲相对深度失真与 5×5 保守 Free-Space 抑制（非 LAS 对齐的 SSI 包仍保持原 `ssi` 拟合通路；显式指定的非默认选择保持不变）。离线光度权重（运动模糊降权）叠加下游延迟对称在线离群保护仅缩放光度与梯度残差权重，自适应密度误差图仅采用离线权重，法向与深度监督保留完整 `masks/` 权重。训练侧采用纯漫反射单一路线，启用仅训练期存在的 Spherical Beta 高光波瓣（`sh_degree = 0`、`sh_degree_interval = 1000`、`sb_lobes = 2`、`sb_params_lr = 0.0025`、`sb_start_iter = 300` 按迭代比例缩放、`sb_color_reg = 0.15`、`sb_chroma_reg = 0.6`、`sb_min_beta = 0.25`、`sb_strip_on_export = true`、`value_only_geometry_grad = true` 默认切断外部深度/法向对 `alpha`/透射率的梯度回传并完整保留 `depth_distortion` 耦合梯度、`bg_mode = "skybox"`、`use_exposure_correction = true`、`exposure_correction_grid_start_iter = 1000`、`ppisp_exposure_from_exif = false`，走“源头安全匀光 + 下游零初值 PPISP/按迭代缩放双边残差网格”单一路线），使非朗伯高光归因到视角相关 SB 波瓣，最终导出时剥离 SB 得到纯漫反射 `SH0` 资产。深度是沿视线距离，只有 GUT 光栅化按鱼眼视线渲染，训练须开启 `--gut`（`GeosunSplat` 默认已开启 `--gut`），否则 `GeosunSplat` 告警且离轴处深度监督有偏。`GeosunSplat` 默认统一使用 `mask_mode = "segment_and_ignore"`：室外保留的 `128` 施加天空不透明度惩罚，`192` 过渡前景保持满光度监督与统一 Skybox 合成且无正/反不透明度强惩罚，`255` 实心前景施加显式实心 Alpha 对数屏障与 MRNF 误差图增密闭环，并忽略 `0`；封闭室内经静态掩码将 `128` 全部改回 `255` 后仅含 `{255, 0}`，避免室内灯箱或天花被挖空。`supervision.json` 记录每图有效像素、子图规划、生成参数（含 `sky_boundary_pixels`）及文件身份，`check` 会逐图回读校验，且在触发室外天空融合时与 `manifest.request.supervision` 同步记录 `moge_sky_fusion`（含 `min_world_ray_z`、`ignore_margin_grid_px`、`images_promoted`、`promoted_pixels`、`solid_keep_pixels`、`transition_keep_pixels` 与 `promoted_ratio`）及 `out_of_box_ignore`（室外且启用 PLY 时）摘要。

在 `GeosunSplat` 中以交付目录试训示例：

```powershell
.\GeosunSplat.exe --headless -d "交付目录" -o "训练输出"
```
