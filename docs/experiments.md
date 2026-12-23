# 实验记录

统一记录 GeosunPre 关键算法、配置和产物规格改动后的实测对照数据与取舍结论，便于跨对话延续上下文；只写已实际观测到的数据。（Batch 1–4 及更早历史过程记录已合入主线与契约文档，完整明细留存于 Git 历史。）

---

## 1. 当前三场景主线基线（Batch 5，2026-12-01）

- **基线范围**：覆盖结构确定性修复（容器/排序破平 + `schur_cols <= 5000` 纯 FP64 求解）、CTest 核心单测与 `RigExtrinsic` 鲁棒初值修复、动态读出半窗 `half_window_s[2]` + 共享 IMU 时差重估与 MAD 自适应 `imu_shutter_sigma`。
- **`小场景` 确定性复跑验证**（同前端缓存从零执行 `sfm -> align -> shutter`，`work/小场景-b5-fp64` vs `work/小场景-b5-fp64-det`）：

| 阶段文件 | 修复前最大平移漂移 (`use_mixed_precision_solves=true`) | 修复后 `dC` med / p90 / max (`schur_cols <= 5000` 纯 FP64) | 修复后 `dAng` |
| --- | --- | --- | --- |
| `visual.bin` | `27.091 mm` | `0.000 / 0.000 / 0.000 mm` | `0.0000°` |
| `aligned.bin` | `4.517 mm` | `0.001 / 0.004 / 0.005 mm` | `0.0000°` |
| `shutter.bin` | `2.562 mm` | `0.000 / 0.000 / 0.001 mm` | `0.0000°` |

- **三场景预处理实测与 `check` 回读验收（Batch 5 定稿）**：

| 场景 / 目录 | 耗时 | 注册 / 观测 / 点数 | 重投影 med/p90 (`px`) | LAS `p2p` / `plane_after` (`mm`) | Shutter 关键读出参数与 `check` |
| --- | --- | --- | --- | --- | --- |
| `小场景` (`work/小场景-b5-shared`) | `123.87 s`（`shutter->export`，复用 `b5-fp64` 确定性 `align`；从零全流程 `b5-fp64` `282.28 s`） | `296/296` / `403,329` / `120,553` | `0.6743 / 1.7081` | `9.42 / 27.50` \| `4.42 / 15.95`（reassoc `4.36 / 15.31`） | `val 1.1230 -> 0.8690 px`，`half_window=[19.46, 18.02] ms`，`sigma=[0.15, 0.15]°`，`offset used=false`，`check=true` |
| `展厅` (`work/展厅-b5`) | `594.35 s`（从零全流程） | `588/588`（`rig_rescue 2/2`） / `773,190` / `156,276` | `0.8243 / 1.9757` | `5.68 / 17.06` \| `5.53 / 16.80`（reassoc `5.48 / 16.07`） | `val 1.3299 -> 1.0127 px`，`readout=[0.02467, 0.02380] s`，`explained=[0.9602, 0.9512]`，`half_window=[12.20, 11.81] ms`，`sigma=[0.0753, 0.0773]°`，`offset=-13.5 ms (0.340°->0.249°)`，`recolor 78.40%`，`check=true` |
| `电力` (`work/电力-b5`) | `766.55 s`（从零全流程） | `740/740`（`rig_rescue 6/6`） / `346,799` / `113,783` | `0.5133 / 1.4871` | `6.62 / 62.32` \| `5.28 / 23.46`（reassoc `5.06 / 21.70`） | `val 0.9417 -> 0.7905 px`，`readout=[0.03568, -0.03518] s`，`explained=[0.8318, 0.8362]`，`half_window=[17.70, 17.51] ms`，`sigma=[0.15, 0.15]°`，`offset=5.5 ms (0.144°->0.103°)`，`recolor 94.76%`（`2368968/2500000`），`check=true` |

- **三场景下游 LichtFeld-Studio 3DGS 实训对照**（注：Batch 5 运行于 `RTX 5070 Ti 16275 MB`，Batch 4 对照运行于 `RTX 4090 23.99 GiB`；耗时/`ms/it`/显存不可跨卡直接横比，`configs/trainer.json` 冻结一致，`rolling_shutter_cameras == K/N`）：

| 场景 / 工作目录 | 步数 | PSNR (dB) | Aligned PSNR | SSIM (raw/al.) | LPIPS (raw/al.) | Eval Diffuse (PSNR/SSIM/LPIPS) | Normal (°) | Depth AbsRel | 用时 / 稳态 / 显存 / 点数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `小场景` (`work/小场景-lfs-b4`, RTX 4090) | 20k | 23.9736 | 25.1964 | 0.7851 / 0.8064 | 0.2924 / 0.2886 | 21.5728 / 0.7554 / 0.3098 | 13.3727 | 0.0111 | `371.40 s` / `18.46 ms/it` / `14545.5 MiB` / `2,497,598` |
| `小场景` (`work/小场景-lfs-b5-shared`, RTX 5070 Ti) | 20k | 23.8700 | 25.1655 (`-0.031`) | 0.7833 / **0.8070** | 0.2931 / 0.2888 | 21.5189 / 0.7534 / 0.3104 | 13.4014 | 0.0123 | `578.67 s` / `28.75 ms/it` / `6638.8 MiB` / `2,496,000` |
| `展厅` (`work/展厅-lfs-b4`, RTX 4090) | 29k | 25.4534 | 26.1488 | 0.8335 / 0.8485 | 0.2828 / 0.2793 | 23.2059 / 0.8181 / 0.2945 | 14.2945 | 0.0087 | `614.18 s` / `20.92 ms/it` / `14571.5 MiB` / `2,596,502` |
| `展厅` (`work/展厅-lfs-b5`, RTX 5070 Ti) | 29k | 25.4240 | **26.1919** (`+0.043`) | 0.8318 / **0.8487** | 0.2833 / 0.2797 | **23.2413** / 0.8167 / 0.2949 | 14.3008 | 0.0097 | `906.24 s` / `31.05 ms/it` / `8130.8 MiB` / `2,596,816` |
| `电力` (`work/电力-lfs-b4`, RTX 4090, 93 val) | 33k | 16.2577 | 16.5997 | 0.3943 / 0.4144 | 0.4851 / 0.4803 | 15.7403 / 0.3806 / 0.4922 | 23.3851 | 0.0216 | `1507.01 s` / `45.31 ms/it` / `16463.5 MiB` / `7,740,724` |
| `电力` (`work/电力-lfs-b5`, RTX 5070 Ti, 93 val) | 33k | **16.4069** (`+0.149`) | **16.6715** (`+0.072`) | **0.4047 / 0.4219** | **0.4797 / 0.4756** | **15.8713 / 0.3903 / 0.4866** | 23.5378 | 0.0237 | `1892.25 s` / `57.11 ms/it` / `13559.8 MiB` / `7,746,678` |

- **关键结论**：消除离散排序破平漏洞并把 `schur_cols <= 5000` 切回纯 FP64 后，多阶段复跑归零至亚微米/零角度级；动态读出窗 + 共享单时差重估使 `展厅` `Aligned PSNR` 达到 `26.1919 dB`，`电力` raw PSNR 提升 `+0.149 dB`、`Aligned PSNR` 提升 `+0.072 dB`（`16.6715 dB`）、验证集最大位移由 `18.802 px` 降至 `15.485 px`。

---

## 2. 架构分层与彻底移除 OpenCV 零回归验证（2026-12-01～12-02）

- **改动概要**（commits `f7a3cc5`、`6721ed1`）：
  1. **单向 DAG 分层与大文件拆分**：建立 `src/core/`（`build_info.h`、`runtime.{h,cpp}`、`image.{h,cpp}`、`image_ops.{h,cpp}`）→ `src/gpu/`（`device.h`/`device_cuda.{h,cpp}`、`inference.h`/`inference_trt.cpp`、CUDA 内核）→ 业务层的单向依赖；`shutter` 拆分为 `shutter_internal.h` + `shutter.cpp` + `rig_rescue.cpp`，`reconstruction` 拆分为 `sfm_internal.h` + `verification.cpp` + `guided.cpp` + `reconstruction.cpp`。
  2. **彻底移除 OpenCV 4.12**：[dependencies.cmake](../dependencies/dependencies.cmake) 与 [CMakeLists.txt](../CMakeLists.txt) 替换为 `zlib 1.3.1` + `libpng 1.6.44` + `libjpeg-turbo 3.0.4`（`ExternalProject_Add` + `jpeg-static`）；删除 `src/core/image_cv.h`；`image_ops.{h,cpp}` 实现轻量图像算子与 Felzenszwalb–Huttenlocher 两遍 `DistanceTransformL2`；`src/geometry/solvers.{h,cpp}` 实现纯双精度 Eigen Lambda Twist `SolveP3P` 与 4 候选射线中点手性 `RecoverEssentialPose`。
- **工程审计、单测与从零端到端实景验证**：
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

- **未验证项**：尚未跑 `展厅`/`电力` 零 OpenCV 实景全流程、Linux 原生编译（GCC/Clang + `dlopen`/`flock`）与零 OpenCV 下游 3DGS 训练对比；`crop.cpp` 在 MSVC 下存在既有的 `JpegError`/`_setjmp` 警告（`C4324`/`C4611`，`scene.cpp` 同源写法亦产生该提示）。

---

## 3. 关键消融与否决参考（跨批次防复测索引）

### 3.1 `LoMa-R` vs `LoMa-B` 受控 A/B（Batch 2，2026-12-01）

- 在隔离模型包中编译 `loma_R.pth`（`_detector` 相同，`_descriptor` 322 个权重/BN 张量及 matcher 均不同）并对比三场景两代表：
  - `展厅`（588 图）：`LoMa-R` 原始匹配 `+6.6%`（`5,326,571` vs `4,996,898`），但 IMU 拒收配对 **`134 (+24.1%)` vs `108`**，SfM 注册 `586` vs **`588`**，重投影 `0.8339 / 1.9877 px` vs **`0.8240 / 1.9787 px`**。
  - `电力`（740 图）：`LoMa-R` 原始匹配 `+13.6%`（`3,526,864` vs `3,103,739`），但 IMU 拒收配对 **`332 (+33.3%)` vs `249`**，最终注册 `737` vs **`740`**，重投影 `0.5218 / 1.5142 px` vs **`0.5137 / 1.4922 px`**。
- **结论**：否决 `LoMa-R`，保留 `LoMa-B` 为唯一主线。

### 3.2 异步双鱼眼 `per_lens` vs 共享单 IMU 时差消融（Batch 5，2026-12-01，`小场景` 20k，RTX 5070 Ti）

| 方案 / 目录 | 预处理指标（重投影 / val / readouts / 时差修正） | PSNR (dB) | Aligned PSNR | SSIM (raw/al.) | LPIPS (raw/al.) | Eval Diffuse |
| --- | --- | --- | --- | --- | --- | --- |
| `per_lens`（否决：`小场景-b5-fp64` / `lfs-b5`） | `0.6757 / 1.7076 px`，`val 1.1230 -> 0.8735 px`，`[-0.04126, 0.03774] s`，`[5.5, 0.0] ms` | `23.8258` | `25.1196` | `0.7824 / 0.8057` | `0.2946 / 0.2901` | `21.4916 / 0.7527 / 0.3116` |
| **`shared`（保留：`小场景-b5-shared` / `lfs-b5-shared`）** | `0.6743 / 1.7081 px`，`val 1.1230 -> 0.8690 px`，`[-0.04096, 0.03750] s`，`offset used=false` | **`23.8700`** | **`25.1655`** | **`0.7833 / 0.8070`** | **`0.2931 / 0.2888`** | **`21.5189 / 0.7534 / 0.3104`** |

- **结论**：双镜头与 IMU 共享同一硬件时钟，必须严格保持单一共享时差 `EstimateImuTimeOffset`。

### 3.3 `Spherical Beta` (`sb_lobes=2`) 高光分解与 `Eval Diffuse` 观察（2026-11-30，`展厅-sb` 15k，RTX 4090）

- 对比 `sb_lobes=0` 基线（`25.0505 dB`，法向 `15.3736°`）：`sb_lobes=2`（`sb_min_beta=0.0`，`sb_color_reg=0.03`）全量渲染 `PSNR` **`25.1930 dB`**（`+0.1425 dB`，`63/74` 胜）、法向误差 **`14.4383°`**（`-0.9353°`）、强高光区（`|Full - Diffuse| > 15/255`，3.47M 像素）提升 **`+1.977 dB`**。
- **遗留调参观察（对应 Batch 7.1）**：`Eval Diffuse`（`24.0368 dB`）相对基线偏暗 `1.01 dB`、`|Full - Diffuse| > 5/255` 占有效区 `22.10%`，主因 `sb_min_beta = 0.0` 允许较宽的 $\cos^4$ 波瓣分摊大角度缓变明暗；后续独立调参批次可验证收紧 `sb_min_beta`（如 `0.5`~`1.0`）或微调 `sb_color_reg`。

---

## 4. LAS 对齐验收解耦（纯自然林地 `debug` 场景验证，2026-12-03）

- **问题根因与改动**：原 `Acceptance()`（[src/alignment/alignment.cpp](../src/alignment/alignment.cpp)）用要求严格局部平面的 `supported_fit_fraction` 核验 `las_support_fraction = 0.25`，导致纯松林植被场景 `D:\Data\debug`（635 图）在 93.7% 近邻拟合点距 LAS `<= 0.30 m`、7-DoF 满秩收敛且平面残差 `2.22 cm / 6.59 cm` 的情况下，仅因 72% 拟合点落在非平面树冠/灌草上（`supported_fit_fraction = 0.2242`）被误拒。改为在 `EvaluateAlignmentAcceptance()`（[src/alignment/alignment.h](../src/alignment/alignment.h)）中将**几何无关 LAS 近邻贴合率**（`distance <= las_p90_m` 满足 `las_support_fraction`，`las_supported_fit_*`）与**稳定平面约束支撑**（`>= 100` 点、空间瓦片覆盖、平面残差 `las_median_m / las_p90_m` 与分区 P90 门限）解耦核验；新增 `Alignment_AcceptanceDecoupledSupport` 单测。
- **构建与单测**：`.\tools\windows\build.ps1 -Tests` Ninja Release `/W4` **0 错误、0 新增警告**；`geosunpre_tests.exe` **14/14 `[PASS]`**（`ctest` `2.79 sec`）。
- **`D:\Data\debug` 从零全流程实景验证**（`work/debug-las-accept` + `work/debug-las-accept.work`）：
  - **总耗时 / 阶段**：`1018.40 s`（`prepare 0.54 s`、`masks 85.37 s`、`features 151.58 s`、`matches 48.29 s`、`sfm 147.95 s`、`align 17.62 s`、`shutter 80.06 s`、`cleanup 8.41 s`、`export 477.75 s`），`635/635` 全量注册。
  - **`align` 指标**：`similarity_rank = 7`，`las_supported_fit_fraction = 0.9484`（`41,381 / 43,632`，`234` 瓦片），`supported_fit_fraction = 0.2239`（`9,769 / 43,632`，`119` 瓦片），`nearest_distance med/p90 = 0.0616 / 0.2002 m`，`point_to_plane_m med/p90 = 0.0204 / 0.0663 m`；`las_surface_check` `min_hit_rate = 0.8448`（零误删）；`joint.used = true`（`2,838` 相干约束，重投影 P90 `2.8407 -> 2.8344 px`）。
  - **后续阶段与 `check` 回读**：`shutter` 因 `rows` 尝试未过 `per_image_validation`、全局 rig 回退未过 `per_image_stability` 而保守保留 `aligned` 模型（`shutter.used = false`）；`cleanup.used = true`（`343,168 -> 168,344` 点、`500,218` 观测，重投影 `0.9233 / 1.9724 px`，`plane_after med/p90 = 17.70 / 50.46 mm`）；漫反射 PLY 重着色 `79.64%`（`1,990,939 / 2,500,000`）；`geosunpre check` **`passed: true`**（`635` 图、监督有效像素 `419,106,983`）。
- **未验证项**：本轮未对既有 `小场景` / `展厅` / `篮球场` 重跑回归，亦未对 `debug-las-accept` 跑下游 3DGS 训练。

---

## 5. 光度标定独立镜片 EXIF 与无锚定帧修复验证（`D:\Data\日本` 实景，2026-12-04）

- **改动概要**：[src/geometry/photometric.cpp](../src/geometry/photometric.cpp) 与 [docs/output.md](../docs/output.md) 将 EXIF 先验验证改为按镜头独立拟合线性响应斜率 `alpha_c`（过滤复制/失配副镜头 EXIF 的否决与干扰）、新增同镜头短时距（`<= 2.5 s`）Huber 平滑与无 EXIF 镜头的全局弱阻尼（`1e-2`）、Pass 1 修剪后重算连通分量并将无约束孤立帧按同镜头时序插值桥接（移至 `vig_order` 降阶后避免被覆盖），同时修正零初始差异场景下 `holdout_ok` 的严格 `<` 阈值；[tests/unit_tests.cpp](../tests/unit_tests.cpp) 新增 `Photometric_UntiedAndPerLensExif` 单测（15/15 `[PASS]`）。
- **`D:\Data\日本` 从零全流程实景对比**（`work/日本` 基线 vs `work/日本-expfix` + `work/日本-expfix.work`，总耗时 `2514.14 s`，`geosunpre check` **`passed: true`**）：

| 指标 | `work/日本` (基线) | `work/日本-expfix` (修复后) | 变化 |
| --- | :---: | :---: | :---: |
| 注册图像 / 稀疏点 / 观测数 | `1813/2035` / — / — | `1891/2035` / `413,122` / `1,554,207` | `+78` 图，`reproj 0.9507 / 2.0594 px` |
| `exif_prior.active` / `per_camera_active` | `false` / — | **`true` / `[true, false]`**（`alpha=[0.7256, 0.5]`） | 主镜 `L` 激活（`raw 0.1781 -> exif 0.1494 EV`），副镜 `R` 正确拒收 |
| `raw_relative_ev` 范围 / 跨度 (`EV`) | `[-5.253, +3.972]` / `9.225` | **`[-3.922, +3.420]` / `7.341`** | 跨度收窄 **`-1.884 EV`** |
| 无约束 `+3.562 EV` 重复尖峰帧数 | `6`（`00069-L` / `00228-L` / `00247-L` / `00271-L` 等） | **`0`** | 尖峰完全消除 |
| 同帧 `\|L - R\|` (`raw_relative_ev`) `p50 / p95 / max` | `0.585 / 1.834 / 7.099` (`>2 EV`: `29/903`) | **`0.522 / 1.530 / 2.401`** (`>2 EV`: `10/935`) | 最大 `\|L-R\|` 由 `7.10` 降至 `2.40 EV`（剩余匹配实拍 AE 亮度差） |
| 关键问题帧 `calibrated_ev` 残差 (`00029-R`, `00069-L`, `00228-L`, `00247-L`) | `-4.155`, `+3.405`, `+3.405`, `+3.405` | **`-0.463`**, **`+0.273`**, **`+0.422`**, **`-0.638`** | `00029-R` 收敛近零，`L` 孤立帧不再跳变 |
| `holdout` `lum_after p50 / p90 / edge (EV)` | `0.1178 / 0.6869 / 0.0818` | **`0.1148 / 0.6723 / 0.0768`** | 全项改善 |
| `homogenization.new_clip_rate` / 最坏帧过曝率 | `0.001345` / `0.0251` | **`0.000550` / `0.0153`** | 新过曝像素率降低 **`-59%`** |
| 零残差帧数 (`exact_zero_residual_images`) | `182` (`10.0%`) | **`405`** (`21.4%`) | `+122%` |

- **未验证项**：尚未用新导出的 `work/日本-expfix` 与重编后的 `LichtFeld-Studio.exe` 重新执行下游 3DGS 训练及 GT Compare 画面核验。

---

## 6. 电力的 3DGUT 卷帘修复与地面补点对照（2026-12-05）

- LFS Windows Release 在 RTX 5070 Ti 上，将卷帘投影与前向、反向统一到归一化的四元数插值。合成 CUDA 回归在 Release 快速数学下，短旋转的射线原点最大误差由 6.08 mm 降为 0.039 mm。第 467 张相机用原检查点复渲，周期条纹消失。全局快门的 RGB、Alpha、深度和法向均逐值一致。
- 三个续训方案都从电力原检查点的第 24,403 步开始，使用同一份 740 图交付、33,000 步调度和 780 万高斯预算，到第 26,403 步取样。补点方案使用多视角低覆盖与实测 LAS 平面共同支持的 251 个种子，定向替换局部高斯并清零相应优化器动量。保护方案复用 LFS 的冻结范围将种子保持在 LAS 表面。

| 第 467 张右侧碎石区 | Alpha 小于 0.5 的占比 | 对齐深度绝对误差 P90 |
| --- | ---: | ---: |
| 原检查点，修复卷帘后重渲 | 24.39% | 5.48 cm |
| 仅修卷帘，续训 2,000 步 | 27.21% | 5.66 cm |
| LAS 补点随模型优化，续训 2,000 步 | 24.23% | 4.92 cm |
| LAS 补点保留，续训 2,000 步 | **4.93%** | **3.72 cm** |

- 保留补点方案通过了本轮右侧碎石区低 Alpha 占比低于 10% 的门限。相邻右镜头第 465 张同区域由 8.39% 降至 0.92%，第 469 张的重叠左侧碎石区由 10.70% 降至 3.98%。第 467 张路缘深度误差 P90 为 2.43 cm，同期基线为 2.47 cm。新检查点回读保留 251 个冻结高斯与 780 万活跃高斯。
- 保护方案保存于 [work/电力-lfs-ground-anchored-26403](../work/电力-lfs-ground-anchored-26403)，目录含检查点、重叠视角区域指标、对照图及补点行。两份对照位于 [仅修卷帘](../work/电力-lfs-rolling-fix-26403) 和 [不保护补点](../work/电力-lfs-ground-seeds-26403)。保护范围会触发 LFS 跳过 Morton 重排。本轮验证覆盖抽查的训练视角与 2,000 步续训。
- RGB 局部复渲中仍能看到碎石细纹理偏软，本轮验收以地面覆盖、深度误差和路缘复核为准。

---

## 7. 光度瘦身（v6：去启发式硬裁切与阴影/肩部降权，仅留运动模糊权重）（2026-12-05）

- **改动动机与范围**：基于电力场景 `00239-L` 掩码与训练日志核查，原 v5 在 `masks/` 中写入启发式 `clip_mask` / `post_clip_masks` 会对高亮白色变电站立柱挖出圆形黑洞，且多视角 `w_dark` / `w_shoulder` 与 `1.5 px` 羽化会把静止阴影和碎石路面压暗为黑斑并导致表面收敛饥饿。本轮将 [photometric.h](../src/geometry/photometric.h)、[photometric.cpp](../src/geometry/photometric.cpp)、[static_masks.cpp](../src/geometry/static_masks.cpp) 与 [colmap.cpp](../src/io/colmap.cpp) 升级为 `version = 6`，保留 3 通道 Schur-Complement 光度标定、有界源头匀光、校准漫反射 `points3D.ply` 重着色与 `weights/` 逐帧 `blur_weight`（`mask == 0` 处同步置 `0`），移除 `clip_mask`、`post_clip_masks`、`w_dark`、`w_shoulder` 与瞬态边界羽化；同步更新 [output.md](output.md)、[cache.md](cache.md)、[supervision.md](supervision.md)。
- **构建与全流程实景对照**（`.\tools\windows\build.ps1` Ninja Release `/W4` 无新增警告；`input\电力` 全量输出至 [work/电力-blur-weights](../work/电力-blur-weights)，共 `842.44 s`，`740/740` 全注册，`geosunpre check` **`passed: true`**）：

| 指标 | `work/电力` (v5 基线) | `work/电力-blur-weights` (v6 瘦身) | 变化 |
| --- | :---: | :---: | :---: |
| `clipped_images` / `clipped_pixels` | `420` / `25,102,509` | **已移除 (`0`)** | 消除白色设备立柱与路面误挖空 |
| `diffuse_weights.static_grid_pixels` | `21,087,740` | **`21,292,008`** | 静态权重网格恢复 **`+204,268`** 格 |
| `shadow_attenuated` / `shoulder_attenuated` | `649,426` (`3.08%`) / `18,634` (`0.09%`) | **已移除 (`0`)** | `mean_static_weight` `0.9582 -> 1.0000` |
| `holdout` `lum_after p50 / p90 (EV)` | `0.0146 / 0.2064` | **`0.0146 / 0.2060`** | 源头匀光一致性保持 |
| `motion_blur.mean_blur_weight` / `attenuated` | `1.0000` / `0` | **`1.0000` / `0`** | 保留逐帧模糊保护通路 |
| 光度阶段耗时 (`photometric.seconds`) | `10.23 s` | **`3.01 s`** | **`-70.6%`** |

- **样本复核与未验证项**：目视抽查 [00239-L masks](../work/电力-blur-weights/masks/L/2446-444322-671_00239-L.JPG.png) 与 [00239-L weights](../work/电力-blur-weights/weights/L/2446-444322-671_00239-L.JPG.png)，白色设备立柱与前景路面均完整保留为 `255`，仅有效域外与设备/人员遮挡为 `0`；尚未使用 [work/电力-blur-weights](../work/电力-blur-weights) 重新执行下游 `LichtFeld-Slim.exe` 训练对比。

---

## 8. `展厅` 3DGS 训练伪影根因定位与 `LichtFeld-Studio` P0/P1 修复验证（2026-12-06）

- **问题现象与根因定位**（对照 `work/展厅/output/checkpoint.resume` iter `10119`、588 帧相机/深度先验及 `spirula-studio` 同数据集无伪影运行 [train_20261206173339.log](../work/展厅/logs/train_20261206173339.log)）：
  1. **P0 `_step_blend_peak` Use-After-Clear 致命 Bug**：在 89.4% 非回读/非精炼步中，`MRNF::fold_blend_peak()` 先于 `AdamOptimizer::step()` 将 `_step_blend_peak` 原地写零；叠加深度/法向监督触发 `skip_ray_depth_step()` 后，`Means`/`Rotation`/`Scaling` 以 `allow_lazy=1, check_grad_for_active=0` 跳过更新且不触发 `zero_grad()`，导致几何连续 9 步冻结（`checkpoint.resume` 全部 10,157 个 `joint_bounds` 块实测 `means/scaling/rotation` `max(|u|)=2.15–2.17`，精确等于 `sh0/opacity/sb` `4.96–4.97` 衰减 8 步 `0.90045^8=0.4322`），而 `Opacity`/`Sh0`/`SbParams` 以 10 倍频过拟合到旧几何，且 `erank_reg`/`scale_reg` 有效强度衰减 `10×–31.7×`。
  2. **P0 鱼眼径向排序 vs 针孔 `z_cam` 排序翻转**：`ProjectionUT3DGSFused.cu` 在鱼眼训练中按 `||mean_c||` 排序，使吊顶/墙后拉长高斯（`#2002241`, `#2032899`, `#2223009`）在训练视角下隐藏在白墙后（`0%` 暴露），但在针孔 `z_cam` 查看器下于 `64.4%–74.9%` 视角穿墙弹出；改用与 `spirula-studio` `z^4 + (1/512)(x^2+y^2)^2` 等价的 1 次齐次无溢出公式 `cull_depth * (cz^4 + (1/512)s2^2)^(1/4)` 后与 `z_cam` 一致率达 `99.1%–100%`。
  3. **P1 `screen_share` 5 重失效 & `keep-covered` 保护过宽 & 缺失 GUT `opacity_reg`**：`LichtFeld-Studio` 已有的 3D 角半径 `gaussian_screen_share` 全仓零调用（GUT 路径误用 2D 框面积）、`mrnf.cpp` 门控在 `grow_until_iter` 后才开启、默认上限 `0.586511` 过松、三轴均匀 Hinge 伤薄轴且 MRNF 缺失硬裁切与超尺寸长轴分裂；同时 `mrnf_covered_factor_kernel` 豁免了死高斯、超角半径及针状高斯（`s1/s2 > 4`）并削弱 `scale_decay`，且 `opacity_reg=0` 无法压制墙后饱和高斯。
- **代码改动（`LichtFeld-Studio`）与实景验证**（保留 `work/展厅/output` 原封不动，新跑同 10,119 步至 [work/展厅-fix-verify](../work/展厅-fix-verify)，`max_cap=2.6M`, `bg_mode="skybox"`, `max_screen_share=0.30`, `screen_share_penalty=1.0`, `opacity_reg=0.005`，`216.3 s`）：

| 指标（`iter = 10119`，同 588 帧 `work/展厅`） | 基线 (`work/展厅/output`) | 修复后 (`work/展厅-fix-verify`) | 变化 |
| --- | :---: | :---: | :---: |
| 全局 `s_max_max` / `s_max_p95` / `s_max_p99` (`m`) | `5.0163 / 0.0839 / 0.1886` | **`0.9935 / 0.0712 / 0.1457`** | 最大尺度 `-80.2%` |
| 全局 `s1 > 0.3 / 0.5 / 1.0 / 2.0 m` 数量 | `8,956 / 2,170 / 214 / 26` | **`2,458 / 230 / 0 / 0`** | `>0.5m` **`-89.4%`**，`>1m` **归零** |
| 全局实心巨型高斯 (`s1 > 0.5m & op > 0.35`) | `1,130` | **`55`** | **`-95.1%`** |
| 左侧伪影白墙区 (`r=2m / 3m`) `s1 > 0.5m` | `21 / 99` | **`0 / 0`** | 彻底清除 |
| 右侧伪影白墙区 (`r=2m / 3m`) `s1 > 0.5m` / `>1m` | `31 / 83` (`5 / 18`) | **`1 / 6`** (**`0 / 0`**，`op>0.35` 为 `0`) | 彻底清除 |
| `train_diagnostics` `photo` / 588 帧损失 `p50 / p90 / max` | `0.0792` / `0.1089 / 0.1436 / 0.2661` | **`0.0750` / `0.0996 / 0.1300 / 0.2101`** | 光度拟合同步改善 |
| 针孔 `z_cam` 同视角白墙渲染对比 | [baseline_pinhole.png](../work/展厅-fix-verify/baseline_pinhole.png)（两处暗斑/条纹） | [fixed_pinhole.png](../work/展厅-fix-verify/fixed_pinhole.png)（白墙洁净无伪影） | 伪影完全消除 |

- **未验证项**：本轮验证跑至 `10,119` 步（未跑满 `29,000` 步与保留测试集 `PSNR/SSIM/LPIPS` 评估）；尚未验证修复后对室外大场景（`小场景` / `电力`）的指标回归；已同步将 `max_screen_share=0.3`、`screen_share_penalty=1.0`、`opacity_reg=0.005` 更新至 `configs/trainer.json`。

---

## 9. `展厅` 清晰度根因定位后 `GeosunPre` 四项核心修复与实景对照（2026-12-07）

- **改动概要**：
  1. **修复 LAS 法向融合索引越界与 180° 翻转**（[src/geometry/monocular.cpp](../src/geometry/monocular.cpp)）：`FuseLasNormals` 将 `rays_ptr[i]` 修正为 3 通道交错索引 `rays_ptr + 3 * i`，消除大面积负方向误判与 `301,276` 像素法向翻转。
  2. **修复金属板深度清洗、仿射对齐与两遍非对称双边细化**（[src/geometry/monocular.cpp](../src/geometry/monocular.cpp)）：`CleanLasDepth` 收紧为 `d <= mmin * 1.06f + 0.02f` 切除近距镜面穿透尾；`FitFaceToLas` 改用相对误差加权 Cauchy IRLS 并放宽偏移护栏至 `min(2.0, 0.85 * las_p50)`；`ApplyBilateralLasRefinement` 改为两遍校验（正方向玻璃/镜面穿透保持 `0.45` 拦截，首遍允许高置信 `>= 0.25` 密集前景按 `0.85` 拉回 MoGe 偏深过冲，次遍收紧至 `±0.45`）。
  3. **修复卷帘快门估计偏差与左右劈裂**（[src/sfm/optimization.cpp](../src/sfm/optimization.cpp)、[src/io/scene.h](../src/io/scene.h)、[src/io/scene.cpp](../src/io/scene.cpp)、[src/sfm/shutter.cpp](../src/sfm/shutter.cpp)）：`EqualReadoutDuration` 标准差按 `1/sqrt(N)` 缩放；`rig_shutter_loss` Huber 门限放宽至 `10`；CUDA FP64 Schur 维度阈值提至 `6000`；新增 `SelectShutterBaTracks`（优先 3+ 视图轨迹、仅对不足 `48` 观测图像补充 2-view）与 `RefitExcludedShutterTracks`，且主卷帘 BA 与 `polish` 收敛容差收紧为 `1e-7`；新增 `EstimateImuOmegaTimeOffset` 在 `[offset - 20 ms, offset + 20 ms]` 自标定共享角速率采样时差（`-15%` 与 `-0.02°` 严格门控）。
  4. **修复 `enable_eval=false` 误扣训练帧数**（[src/io/trainer_config.cpp](../src/io/trainer_config.cpp)）：仅在 `enable_eval && !eval_all` 时扣除 `test_every` 验证帧；同步更新 [docs/supervision.md](supervision.md)、[docs/reconstruction.md](reconstruction.md) 与 [tests/unit_tests.cpp](../tests/unit_tests.cpp)。
- **构建与单测**：`.\tools\windows\build.ps1 -Tests` Ninja Release `/W4` **0 错误、0 新增警告**；`geosunpre_tests.exe` **17/17 `[PASS]`**（`1.81 sec`）。
- **`D:\Data\展厅` 从零全流程实景对比**（保留 [work/展厅](../work/展厅) 基线不变，新输出至 [work/展厅-prefixed](../work/展厅-prefixed) + `work/展厅-prefixed.work`，总耗时 `576.77 s`，`588/588` 全量注册，`geosunpre check` **`passed: true`**）：

| 指标 | 基线 (`work/展厅`) | 修复后 (`work/展厅-prefixed`) | 变化 |
| --- | :---: | :---: | :---: |
| 全集 `normals/` 180° 翻转像素数（`n·ray > +0.25`） | `301,276 / 408.7M`（`417` 图） | **`0 / 408.7M`** | **彻底归零** |
| `las_normal_fusion` 融合率 `p50 / p10` | `10.57% / 1.54%` | **`73.05% / 56.52%`** | **`+62.5 pp`** |
| 融合后法向中位夹角（全集 `p50`） | `3.08°` | **`0.85°`** | **`-72.4%`** |
| 全集 `las_median_abs_err_m` `p50 / p90` | `18.76 / 33.80 mm` | **`13.51 / 25.81 mm`** | **`-28.0% / -23.6%`** |
| 主金牌 `118-R` / `119-R` 深度穿透中位 & 法向 | `+11.0 / +15.5 mm`，`10.2° / 8.7°` | **`+5.9 / +9.2 mm`，`4.3° / 6.1°`** | 穿透与法向显著收敛 |
| 红框牌匾 `273-R` / `274-R` 深度穿透中位（`p90`）& 法向 | `+100.2 (+226.7) / +30.9 (+78.2) mm`，`15.7° / 9.4°` | **`+23.1 (+92.4) / -7.4 (+33.9) mm`，`3.6° / 2.1°`** | `273-R` 穿透降 **`77%`**、法向降 **`77%`** |
| 卷帘 `readout_s` (`L / R`) 与左右劈裂 | `24.658 / 23.782 ms`（差 `0.876 ms`） | **`24.541 / 24.528 ms`（差 `0.013 ms`）** | 劈裂缩小 **`98.5%`** |
| 卷帘 `explained_rotation` (`L / R`) | `0.9520 / 0.9420` | **`0.9682 / 0.9641`** | 双镜物理一致性提升 |
| 留出重投影 `validation_after_px` / LAS `plane_after` | `1.0183 / 2.9744 px` \| `5.48 / 16.07 mm` | **`1.0139 / 2.9758 px` \| `5.44 / 15.74 mm`** | 精度稳中有升 |
| `trainer.json` `train_images` / `iterations` | `514 / 29,000` | **`588 / 31,000`** | 全帧数调度恢复 |

- **观察与下游验证**：`polish.omega_time_offset` 在 `-5.5 ms` 处检出角速率 RMS 改善（`0.1405° -> 0.1230°`，`-12.5%` / `-0.0175°`），因保守触发门限（`-15%` 且 `-0.02°`）未介入；尚未运行 `小场景`/`电力` 回归。随后完成 `GeosunSplat` MRNF 修复（`growth_exchange` 开关与 `blend_peak` + `NEED > 1` 淘汰排序、`use_edge_map` 按覆盖度与单高斯可见视角数归一化），经实景 `work/展厅-prefixed` 联合试训验证效果满意，已将 `configs/trainer.json` 默认值切回 `"growth_exchange": true`。

---

## 10. 室外 Skybox 前景-天空交界污染根因定位与四层解耦修复（`篮球场` 对照，2026-12-07）

- **回归归因**：非 `refactor(slim)` 瘦身重构失误，而是重构后为解决路面/人行道 alpha 空洞及防自锁（`b4b0dc58d`、`cdbbb9cdc`）在 `SegmentAndIgnore` + `Skybox` 下恢复随机背景与 `keep_unrendered_in_roi = true`，叠加早期 `mask_keep_segment_band = true`、Lanczos-2/最近邻错配、禁用 `sky_nullspace_reg` 及 `GeosunPre` 初始漫反射点云带天色所致的四重耦合；原 2D 窄带 `sky_boundary_radius = 4 px` 在多视角下会被 `d >= 5 px` 随机背景区穿透（`00283-L` 中 `93.7%` 边界天空高斯在他视角暴露于 `d >= 5 px`）。
- **四层改动概要**：
  1. **`GeosunSplat` 层 1（仰角+天色似然背景切换与 ROI 门控）**：在 [background_sh.hpp](../../GeosunSplat/src/training/kernels/background_sh.hpp)、[background_sh.cu](../../GeosunSplat/src/training/kernels/background_sh.cu)、[components/background_sh.hpp](../../GeosunSplat/src/training/components/background_sh.hpp) 与 [components/background_sh.cpp](../../GeosunSplat/src/training/components/background_sh.cpp) 新增 `launch_background_sh_apply_kept_mask` / `BackgroundSH::apply_kept_background`，仅对上半球（`el > 0.02`）且贴近当前外观映射后 `Skybox(ray)`（`rms <= 0.18` 或过曝中性亮天空回退）的未渲染 `255` 像素切回 Skybox 并标记 `skybox_sky_like_kept_mask_`，在 [roi_weight_map.hpp](../../GeosunSplat/src/training/kernels/roi_weight_map.hpp)、[roi_weight_map.cu](../../GeosunSplat/src/training/kernels/roi_weight_map.cu) 与 [trainer.cpp](../../GeosunSplat/src/training/trainer.cpp) 中通过 `unrendered_exclude_mask` 对此类像素关闭 `keep_unrendered_in_roi` 20× 放大；下球面路面与近边细枝维持原有保护。
  2. **`GeosunSplat` 层 2（阻断跨带混色与 `0` 忽略带天色填充）**：在 [lanczos_resize.cu](../../GeosunSplat/src/core/cuda/lanczos_resize/lanczos_resize.cu) `resize_mask_nearest_kernel` 中将降采样时同时包含 `128` 与 `255` 的混合源块降级为 `0`（Ignore）；在 [masked_image_fill.cu](../../GeosunSplat/src/io/cuda/masked_image_fill.cu) 将 `keep` 拆分为前景 `2` 与天空 `1`，`0` 像素优先复制最近 `255` 前景色而非更近的 `128` 天空色。
  3. **`GeosunSplat` 层 3（恢复 `sky_nullspace_reg`）**：在 [trainer.cpp](../../GeosunSplat/src/training/trainer.cpp) 移除 `!has_segment_sky_mask` 限制，并在 `SegmentAndIgnore` + `Skybox` 下于 `1500..4500` 步斜坡启用 `sky_nullspace_reg`（MRNF 默认 `0.025`）。
  4. **`GeosunPre` 层 4（清理初始点云边界天色预污染）**：在 [src/geometry/static_masks.cpp](../src/geometry/static_masks.cpp) 回写 `diffuse_weight` 时对任意含非静态（`0` 或 `128`）占 `>= 32/255` 的粗网格单元同步置 `0`（并在 `StaticMaskRules()` 新增 `diffuse_non_keep_max_area`）；在 [src/geometry/photometric.cpp](../src/geometry/photometric.cpp) `RecolorPlyDiffuse` 要求双线性 2×2 四角 `weight >= 64` 才参与采样。
- **构建与单测**：
  - `GeosunPre`：`.\tools\windows\build.ps1 -Jobs 4 -Tests` Ninja Release `/W4` **0 新增警告**，`geosunpre_unit_tests` **18/18 `[PASS]`**（含新增 `RecolorPlyDiffuse_RejectsSkyCorner`）。
  - `GeosunSplat`：`geosunsplat_tests` **23/23 `[PASS]`**（含新增 4 项 `SkyboxBoundaryTest`），`scripts\build-windows-release.cmd` Release 编译 **0 新增警告**且 `--version` 正常。
- **`work/篮球场` 实景无头对照（复用现有交付，保留基线目录不变，新输出至 [work/篮球场-skyfix-6000](../work/篮球场-skyfix-6000)）**：

| 指标 | 基线（`work/篮球场/output/checkpoint.resume`，`iter=4145` 30k 调度；日志 `6010` 步） | 修复后（`work/篮球场-skyfix-6000`，`iter=6000` 6k 调度） | 变化 |
| --- | :---: | :---: | :---: |
| 训练速度 & `sky_nullspace_reg` | ~`20–26 it/s`；禁用 | **`27.8 it/s`**；`iter=1501` 激活 (`0.025`) | 无速度回退 |
| `mask` loss（`iter 4010 / 4510 / 6000~6010`） | `0.0022 / 0.0022 / 0.0016` | **`0.0006 / 0.0005 / 0.0005`** | **下降 `~3×–4×`** |
| `pre_crop` `outside_cropbox` / `scale_max max` | `178,463 (2.8%)` / `9.4886 m`（4145） | **`130,128 (2.0%)` / `7.6488 m`** | **`-27.1%` / `-19.4%`** |
| 盒内高空天空色高斯（`z >= 15 m`，`op>0.15,L>0.80,C<0.18`） | `53,401 / 127,459 (41.90%)` | **`29,961 / 113,698 (26.35%)`** | **总数 `-43.9%`** |
| `00033-L` 天空色高斯（`sky128 / d1 / d2-4 / d5-8`） | `2.9% / 7.7% / 14.9% / 14.1%` | **`1.1% / 1.5% / 5.1% / 4.3%`** | **`d1..d8` 占比降 `66%–81%`** |
| `00089-L` 天空色高斯（`sky128 / d1 / d2-4 / d5-8`） | `39.8% / 28.1% / 25.1% / 19.0%` | **`7.7% / 8.5% / 8.7% / 5.4%`** | **全面下降 `65%–81%`** |
| `00283-L` 天空色高斯（`sky128 / d1 / d2-4 / d5-8`） | `47.8% / 25.6% / 22.4% / 18.8%` | **`19.4% / 7.1% / 5.4% / 4.1%`** | **`d1..d8` 占比降 `72%–78%`** |
| 回归守卫：下球面路面 4×4 覆盖（`00033 / 00089 / 00283-L`） | `41.0% / 67.8% / 74.4%` | **`45.3% / 71.4% / 80.6%`** | **无路面空洞复发** |
| 回归守卫：上球面亮墙足迹覆盖（`00033 / 00283-L`） | `60.8% / 77.7%` | **`59.7% / 74.8%`** | 亮建筑壁面保持完整 |

- **收口优化与 [work/电力](../work/电力) 端到端实测验证（2026-12-07）**：
  - `GeosunSplat` 跟进提交 `a59a29dbf`：为 [lanczos_resize.hpp](../../GeosunSplat/src/core/cuda/lanczos_resize/lanczos_resize.hpp) / [lanczos_resize.cu](../../GeosunSplat/src/core/cuda/lanczos_resize/lanczos_resize.cu) `resize_mask_nearest` 新增 `suppress_mixed_sky_keep` 隔离开关，并在 [cuda_renderer.cpp](../../GeosunSplat/src/gui/cuda_renderer.cpp) 将 GUI 掩码预览重采样与 `SegmentAndIgnore` 模式对齐；在 [trainer.hpp](../../GeosunSplat/src/training/trainer.hpp) / [trainer.cpp](../../GeosunSplat/src/training/trainer.cpp) 新增 `skybox_sky_like_kept_valid_` 以复用 `skybox_sky_like_kept_mask_` 显存；`geosunsplat_tests` **23/23 `[PASS]`**，`scripts\build-windows-release.cmd` Release 编译 **0 新增警告**且冒烟通过。
  - `GeosunPre`（`59c7f7b`）跑通 `input/电力 -> work/电力` 全流程：`geosunpre check` **`passed: true`**，`740/740` 全注册，重投影 `median 0.5188 / p90 1.4916 px`，卷帘留出验证 `0.9421 -> 0.7631 px`，LAS 对齐 `passed: true`（`las_supported_fit_fraction 97.70%`，点到面 `median 8.6 mm`），光度留出 `p50 0.0247 -> 0.0149 EV`、`p90 0.4171 -> 0.2003 EV`，监督像素 `316,894,589`（`invalid_depth = 0`，`invalid_normal_rgb = [0, 0, 0]`，`moge_sky_fusion` `+2.33%`），抽样 74 张掩码严格三值（`other = 0`，`Ignore 30.25% / Sky 25.13% / Keep 44.62%`）。
  - **层 4 实测效果**（`diffuse_non_keep_max_area = 32` + 4 角点双线性门控）：`diffuse_recoloring` 完成 `2,312,340 / 2,500,000`（**`92.49%`**，`fallback_points = 187,660`，`median_valid_views = 9`），较历史基线 `94.76%` 合理回落 `-2.27%`；交付 `points3D.ply` 较原始 `电力线.las` 分高度天色（`sky_like`）占比变化为 `Z [-20, 2) m: 5.75% -> 0.91%`、`[2, 6) m: 31.07% -> 4.51%`、`[6, 10) m: 33.93% -> 14.90%`、`[10, 15) m: 50.77% -> 29.16%`，`Z >= 15 m`（`1,615` 点，占 `0.065%`）按预期保留原始 LAS 回退着色。
  - **下游 `GeosunSplat` 遥测记录**（[work/电力/output](../work/电力/output)，停于 `iter = 17,580 / 36,000`，`max_cap = 8,900,000`，目测效果良好，模型文件未保存）：`non_finite = 0`，`outside_cropbox = 63,246 (0.71%)`，不透明度 `p10/p50/p90 = 0.127 / 0.539 / 0.919`，`mask_reg 0.0261 -> 0.00148`，`photo 0.5378 -> 0.2363`，`depth 0.0426 -> 0.0030`，740 张相机损失 `min 0.2094 / p50 0.3170 / p90 0.3858 / max 0.5280`。
- **未验证项**：`篮球场`（使用重编 `GeosunPre` 新交付）及 `电力` 场景均尚未保存跑满全调度的检查点/PLY 并执行留出视角 `PSNR/SSIM/LPIPS` 定量对照。

---

## 11. SDK 1.2.1 工程级黑盒化与实景对照（`展厅`，2026-12-08）

- **目标**：在不改变 `GeosunPre` / `GeosunSplat` 开发态行为与 C ABI v1 契约的前提下，新增编译期交付模式（`GEOSUN_DELIVERY_MODE` / `GSPLAT_DELIVERY_MODE`）对对外 SDK 包、运行时日志、中间产物及导出 `.ply`/`.sog` 进行全面脱敏与黑盒化，并保持预处理生成的 `dataset/` 可独立复用于 `StartTraining`。
- **核心改动**：
  1. **共享二进制元数据包与隐蔽目录**：在 [scene_bundle.h](../src/io/scene_bundle.h) 与 [scene_bundle.hpp](../../GeosunSplat/src/io/include/io/scene_bundle.hpp) 定义带 FNV-1a-64 校验的 `GSB1` 格式 `scene.dat`，整合推荐迭代数、`max_cap`、`cropbox`/旋转、卷帘、metric 深度范围与模糊权重；交付态移除 7 份明文 JSON 边车，并将 masks/depths/normals 目录改为 `.gs/c0`、`.gs/c1`、`.gs/c2`。
  2. **配置编译期内嵌与推理索引混淆**：`GeosunSplat` 通过 `GenerateEmbeddedTrainerConfig.cmake` 在配置期将 `configs/trainer.json` 生成 C++ 构造器内嵌；`GeosunPre` 交付包将引擎重命名为 `m0.bin..m4.bin` 并生成 XOR + FNV-1a `"GSM1"` `models/index.dat`，移除 `docs/`、`licenses/`、`LICENSE*`、`THIRD_PARTY_LICENSES.md`、`package.json`、`manifest.json`、`README.md` 与 `.pdb`。
  3. **可执行程序、日志与导出脱敏**：交付态命名为 `gs_pre.exe` 与 `gs_train.exe`，禁用 `Log(...)` / `LOG_INFO/DEBUG/WARN/TRACE/PERF/TIMER*` 并屏蔽源文件路径、ANSI 转义、配置 CLI 开关（如 `--config`/`--strategy`）与 `.ply`/`.sog` 溯源元数据（`.sog` `asset.generator = "Geosun 3DGS"`）；SDK 临时 IPC 文件（相机标定 JSON、JSONL 进度）移入 `%TEMP%` 并用 RAII 清理，结束时删除 `geosun_sdk.lock`，移除 `logs/runtime/` 与 `effective_trainer.json`。
- **验证与实景对照（`D:\Data\展厅`，`31000` 步全调度）**：
  - **单测与构建**：`GeosunPre` dev 与 `-Delivery` 下 `geosunpre_unit_tests` + `geosun_sdk_unit_tests` 均 **2/2 `[PASS]`**；`GeosunSplat` dev `geosunsplat_tests` **24/24 `[PASS]`**。
  - **包体与二进制审计**（[Geosun-3DGS-SDK-1.2.1-Windows-x64](../packages/Geosun-3DGS-SDK-1.2.1-Windows-x64)）：禁用文件数 **0**；对 `bin/geosun_sdk.dll`、`runtime/preprocess/gs_pre.exe`、`runtime/trainer/bin/gs_train.exe` 扫描 `LichtFeld`、`GPL-3.0`/`GPLv3`、`moge-2`/`moge2`、`facebook/sam3`、`dinov2`、`supervision.json`、`rolling_shutter.json`、`trainer.json`、`effective_trainer`、`last_session.json`、`las_face_bilateral`、`geosunsplat_provenance` 均 **0 命中**。
  - **实景全流程对比**：

| 项目 | SDK `1.2.0`（[work/展厅-sdk-1.2.0](../work/展厅-sdk-1.2.0)） | SDK `1.2.1`（[work/展厅-sdk-1.2.1](../work/展厅-sdk-1.2.1)） |
| --- | :---: | :---: |
| `dataset/` 明文 JSON 数 | 7 个边车 JSON | **0**（仅 `images/`、`sparse/0/`、`scene.dat`、`.gs/c0..c2`） |
| `logs/` 目录内容 | 含 `Launch:`、`effective_trainer.json`、`runtime/` 等 | 仅中性 `sdk.log`、`preprocess.log`、`train.log` |
| `splats.ply` 高斯基元 / 体积 | `2,598,234` / `176,680,582 B`（含 `comment geosunsplat_provenance`） | **`2,598,054` / `176,668,089 B`**（无 `provenance` 注释） |
| `splats.sog` `meta.json` / 体积 | `29,076,258 B`（含 `Geosun Splat` + provenance） | **`29,143,973 B`**（`generator: "Geosun 3DGS"`，无 provenance） |
| 独立 `StartTraining` 复用（`--iter 500`） | — | [work/展厅-sdk-1.2.1-retrain-smoke](../work/展厅-sdk-1.2.1-retrain-smoke) **19 s 完成（`2,599,692` 高斯）** |

---

## 12. GeosunPre + GeosunSplat 全面自研与架构瘦身重构（Batch 1–4，2026-12-08）

- **目标**：消除 `GeosunPre` 与 `GeosunSplat` 跨仓契约冗余、系统性清理 `LichtFeld Studio`（`LFS`）遗留非核心代码，并将 `GeosunPre` 演进为无头文件环、严格五层单向构建依赖且减少重复 LAS 扫盘的高内聚架构。
- **核心改动**：
  1. **Batch 1（跨仓稳定性与契约修复）**：修复两仓构建、边界校验与契约衔接问题。
  2. **Batch 2（`scene.dat` v2 与训练策略下沉）**：将 `scene.dat` 升级为 v2（魔数 `GSB1`，`version = 2`），`GeosunPre` 停止在交付目录生成 `<output>/trainer.json` 与 `trainer-config` 旁路命令，训练步数缩放、`max_cap` 预算与 `cropbox` 注入收敛至 `GeosunSplat` 运行时 `scene_policy`。
  3. **Batch 3（`GeosunSplat` 深度瘦身，去掉 LFS 遗留依赖）**：清理 `event_bridge`、`LocalizationManager`、`training/control`、`ServerConfig`/`RenderPathConfig`/Python hooks、Vulkan exportable barriers/fences 及多边形裁切等非核心代码；[scene.hpp](../../GeosunSplat/src/core/include/core/scene.hpp) 与 [scene.cpp](../../GeosunSplat/src/core/scene.cpp) 精简至 **`297` 行**与 **`1,386` 行**。
  4. **Batch 4（`GeosunPre` 五层 DAG、拆分单文件与合并 LAS 扫盘）**：
     - **打破头文件环与五层 CMake DAG**：在 [CMakeLists.txt](../CMakeLists.txt) 建立 `geosunpre_base -> geosunpre_model -> geosunpre_io -> geosunpre_stages -> geosunpre_app` 严格五层静态库（移除重复 `src/frontend/frontend.cpp` 条目）；`WriteModel`/`ReadModel` 下沉至 [cache.h](../src/io/cache.h)，`ModelRegistration`/`ModelQuality` 移至 [scene.h](../src/io/scene.h)，卷帘数学与约束结构体归入 [model.h](../src/geometry/model.h)（同步删除 [shutter.cpp](../src/sfm/shutter.cpp) 残留重复定义 `ShutterError`）。全仓 `71` 个源文件跨层上行 `#include` 与头文件环均已清零（`0 / 0`）。
     - **大文件职责拆分**：[colmap.cpp](../src/io/colmap.cpp)（**`337` 行**）仅保留纯 COLMAP/卷帘二进制 I/O，导出编排迁至 [bundle_export.cpp](../src/export/bundle_export.cpp)（**`728` 行**）；`photometric.cpp` 拆为 `photometric_internal.h`（**`207`**）、`photometric.cpp`（**`797`**）、`photometric_tracks.cpp`（**`343`**）、`photometric_solver.cpp`（**`555`**）、`photometric_diffuse.cpp`（**`459`**）；`static_masks.cpp` 拆为 `static_masks_internal.h`（**`262`**）、`static_masks.cpp`（**`697`**）、`static_masks_sky.cpp`（**`553`**）、`static_masks_detectors.cpp`（**`611`**）。
     - **合并重复 LAS 磁盘扫描**：在 [las.h](../src/io/las.h) 与 [las.cpp](../src/io/las.cpp) 抽取 `RecheckLasSupportDistances`，合并 [alignment.cpp](../src/alignment/alignment.cpp) 中两处 27 邻域空间哈希 `ScanLas` 复核；新增 `LasReachData` RAII 缓存（`las-coordinates.cache` + `las-rgb.cache`）打通 [supervision.cpp](../src/geometry/supervision.cpp) `LasPointCache` 与 `ExportLasPly` 的单遍相机可达域共享，待 `ExportLasPly` 读取完毕即自动清理临时文件与空目录。
     - **新增单元测试**：在 [tests/unit_tests.cpp](../tests/unit_tests.cpp) 新增 `LasReachCache_BitExactPlyParity`、`LasRecheck_MatchesBruteForce`、`ColmapIO_BinaryRoundtrip`（单元测试总数增至 **`22` 项**）。
- **验证结果**：
  - **`GeosunPre` 头文件环与分层检查**：`71` 个源文件检查，跨层上行依赖 **`0`**，头文件环 **`0`**。
  - **`GeosunPre` Standard（Ninja `/W4`）**：零新增 `/W4` 警告，`CTest` **2/2 `[PASS]`**（`geosunpre_unit_tests` `0.99 s`、`geosun_sdk_unit_tests` `0.02 s`），直接运行 `geosunpre_tests.exe` **22/22 `[PASS]`**（含 `LasReachCache_BitExactPlyParity` 逐字节校验通过）。
  - **`GeosunPre` Delivery（`GEOSUN_DELIVERY_MODE=1`，Ninja `/W4`）**：零新增 `/W4` 警告，`CTest` **2/2 `[PASS]`**（`geosunpre_unit_tests` `0.82 s`、`geosun_sdk_unit_tests` `0.01 s`），`geosunpre_tests.exe` **22/22 `[PASS]`**。
  - **`GeosunSplat`（`build-tests`）**：`CTest` **31/31 `[PASS]`**（`2.43 s`）。
- **未验证项**：本轮重构仅完成编译、五层链接、DAG/环路检查与双仓单元测试回归；尚未使用实景数据重新运行 `GeosunPre` 端到端全流程（含真实 `LasReachData` 跨线程并发共享）及下游 `GeosunSplat` 联合试训。

---

## 13. 多卡调度、参数归一化与 Trainer 拆分（Batch 5，2026-12-08）

- **改动范围与设计决策**：
  1. **全链路多卡设备选择与零硬编码 `device 0`**：
     - **`GeosunPre`**：在 [device.h](file:///d:/Dev/GeosunPre/src/gpu/device.h) 与 [device_cuda.cpp](file:///d:/Dev/GeosunPre/src/gpu/device_cuda.cpp) 新增 `CudaDeviceSelection`、`ParseGpuDeviceArg`、`SelectCudaDevice`、`SelectCudaDeviceFromArgs`、`ActiveCudaDevice`、`EnsureCudaDeviceOnCurrentThread`，先通过 `cudaGetDeviceProperties` 探测并自动选优或按显式 `--gpu` / `GEOSUN_GPU_DEVICE` 绑定单卡后再调用 `cudaSetDevice`；`GpuInfo()` 按当前激活卡返回 `device_index` 与 `device_count`。[inference_trt.cpp](file:///d:/Dev/GeosunPre/src/gpu/inference_trt.cpp)、[pipeline.cpp](file:///d:/Dev/GeosunPre/src/app/pipeline.cpp) 与 [main.cpp](file:///d:/Dev/GeosunPre/src/app/main.cpp) 统一接入 `--gpu` 参数并替换工作线程 `cudaSetDevice(0)`。
     - **`geosun_sdk`**：在 [geosun_sdk.h](file:///d:/Dev/GeosunPre/sdk/include/geosun_sdk.h)、[geosun_sdk.hpp](file:///d:/Dev/GeosunPre/sdk/include/geosun_sdk.hpp) 与 [geosun_sdk.cpp](file:///d:/Dev/GeosunPre/sdk/src/geosun_sdk.cpp) 新增 `GEOSUN_SDK_FLAG_EXPLICIT_GPU`、`flags`、`gpu_device_index` 及 `Client::Create(..., std::optional<int32_t> gpu_device)`，通过 `offsetof(GeosunSdkConfig, flags)` 校验保持旧版结构体向后兼容，并向 `geosunpre`/`gs_pre` 与 `GeosunSplat`/`gs_train` 透传 `--gpu`。
     - **`GeosunSplat`**：新增 [cuda_device.hpp](file:///d:/Dev/GeosunSplat/src/core/include/core/cuda_device.hpp)（38 行）与 [cuda_device.cpp](file:///d:/Dev/GeosunSplat/src/core/cuda_device.cpp)（202 行），统一接入 `--gpu` / `GSPLAT_GPU_DEVICE` 并清除全仓硬编码 `device 0`（覆盖 [runtime_context.cpp](file:///d:/Dev/GeosunSplat/src/app/runtime_context.cpp)、[headless_runner.cpp](file:///d:/Dev/GeosunSplat/src/app/headless_runner.cpp)、[gui_entry.cpp](file:///d:/Dev/GeosunSplat/src/app/gui_entry.cpp)、[d3d11_host.cpp](file:///d:/Dev/GeosunSplat/src/gui/d3d11_host.cpp)、[training_session.cpp](file:///d:/Dev/GeosunSplat/src/gui/training_session.cpp)、[cli_parser.cpp](file:///d:/Dev/GeosunSplat/src/app/cli_parser.cpp) 等）。
  2. **参数单一真源与 GUI/Headless 归一化对齐**：
     - 将 MRNF 自动启发式公式收口到 `OptimizationParameters::auto_mrnf_shs_lr` 与 `OptimizationParameters::auto_mrnf_grow_fraction`（[parameters.hpp](file:///d:/Dev/GeosunSplat/src/core/include/core/parameters.hpp) 750 行、[parameters.cpp](file:///d:/Dev/GeosunSplat/src/core/parameters.cpp) 1,803 行），移除 [params_panel.cpp](file:///d:/Dev/GeosunSplat/src/gui/params_panel.cpp)（1,933 行）重复实现 `estimateMrnfShsLr` / `estimateMrnfGrowFraction`，并清理未引用的旧版子命令参数结构/枚举（`LodBuilder`、`RadExportMode`、`ConvertParameters`、`Mesh2SplatParameters`、`PreprocessOutputMode`、`InferenceBackend`、`PreprocessParameters`、`BatchJobItem`、`BatchTrainingParameters`、`VideoMaskParameters`、`read_batch_training_parameters_from_json`，全仓 `src/` 与 `tests/` 检索均归 0）。
     - 在 [runtime_context.hpp](file:///d:/Dev/GeosunSplat/src/app/include/app/runtime_context.hpp) 与 [runtime_context.cpp](file:///d:/Dev/GeosunSplat/src/app/runtime_context.cpp) 新增 `normalize_loaded_training_parameters`，消除加载 `--config` / `--strategy` 时的隐式 `gut = true` / `pose_opt = false` 覆盖，并在 [cli_parser.cpp](file:///d:/Dev/GeosunSplat/src/app/cli_parser.cpp) 同步 `opt.bg_modulation = (opt.bg_mode == BackgroundMode::Modulation)`。
  3. **`Trainer` 与 `train_step()` 职责拆分**：
     - 将 `trainer.cpp` 从 **10,374 行**拆分至 **4,766 行**（`trainer.hpp` **1,113 行**），新增共享上下文与内联辅助头文件 [trainer_step_internal.hpp](file:///d:/Dev/GeosunSplat/src/training/trainer_step_internal.hpp)（**611 行**）及 5 个专职 `.cpp` 并注册至 [CMakeLists.txt](file:///d:/Dev/GeosunSplat/src/training/CMakeLists.txt)：[trainer_oom_policy.cpp](file:///d:/Dev/GeosunSplat/src/training/trainer_oom_policy.cpp)（**128 行**）、[trainer_step_render.cpp](file:///d:/Dev/GeosunSplat/src/training/trainer_step_render.cpp)（**644 行**）、[trainer_step_appearance.cpp](file:///d:/Dev/GeosunSplat/src/training/trainer_step_appearance.cpp)（**1,115 行**）、[trainer_step_loss.cpp](file:///d:/Dev/GeosunSplat/src/training/trainer_step_loss.cpp)（**2,505 行**）、[trainer_step_densify.cpp](file:///d:/Dev/GeosunSplat/src/training/trainer_step_densify.cpp)（**986 行**），并在 `trainer.hpp` 提供 `TrainerOomPolicyTestAccess`。
  4. **微场景 E2E 与双仓回归测试扩展**：
     - `GeosunSplat` 新增 [test_micro_scene_e2e.cpp](file:///d:/Dev/GeosunSplat/tests/test_micro_scene_e2e.cpp)（`MicroSceneE2E.FullTrainResumeAndExportRoundTrip`、`MicroSceneE2E.StandardAndDeliveryPolicyAndStepParity`、`Batch5UnitTests.OomPolicyMrnfAutoAndGpuSelection`）。
     - `GeosunPre` 在 [unit_tests.cpp](file:///d:/Dev/GeosunPre/tests/unit_tests.cpp) 新增 `GpuSelection_AutoAndInvalidIndex`（第 23 项），并在 [sdk_tests.cpp](file:///d:/Dev/GeosunPre/sdk/tests/sdk_tests.cpp) 新增 `offsetof(GeosunSdkConfig, flags)` 旧版结构体、显式 GPU `0`、负数 GPU 与未知 flag 校验用例。
- **静态审计与验证结果**：
  - **静态 `device 0` 审计**：`d:\Dev\GeosunPre\src` 与 `d:\Dev\GeosunSplat\src` 均 **0 命中**。
  - **`GeosunSplat` `build-tests`**：`34/34 PASSED (100%, 3.01 s)`，一侧代码 0 编译警告。
  - **`GeosunSplat` GUI Release（`build-windows-release`）**：编译通过（修改文件 0 警告），`GeosunSplat.exe --version` 输出 `Geosun Splat v0.1.0-dev-250-g617688ed4-dirty (617688ed4)`，`--headless --help` 显示 `--gpu=[index]`。
  - **`GeosunSplat` Delivery（`build-delivery`，在 `cli_parser.cpp` L331 `#ifdef GSPLAT_DELIVERY_MODE` 末次修复后验证）**：编译通过，`gs_train.exe --version` 输出 `Geosun 3DGS`，`gs_train.exe --help` 列出 `--gpu <index>`，`gs_train.exe --gpu 999` 返回退出码 `1` 并报错 `Error: Requested GPU device index 999 is out of range (available: 0..0)`。
  - **`GeosunPre` Standard（Ninja `/W4`）**：一侧代码 0 `/W4` 警告，`CTest` **2/2 `[PASS]`**（`geosunpre_unit_tests` `1.25 s`、`geosun_sdk_unit_tests` `0.02 s`，总计 `1.28 s`），`geosunpre_tests.exe` **23/23 `[PASS]`**；`geosunpre.exe info` 输出 `"device_count": 1`、`"device_index": 0`（`NVIDIA GeForce RTX 4090`），`geosunpre.exe info --gpu 999` 退出码 `1`（`geosunpre: CUDA device index 999 out of range (available: 0..0)`）。
  - **`GeosunPre` Delivery（`GEOSUN_DELIVERY_MODE=1`，Ninja `/W4`）**：一侧代码 0 `/W4` 警告，`CTest` **2/2 `[PASS]`**（`geosunpre_unit_tests` `2.79 s`、`geosun_sdk_unit_tests` `0.06 s`，总计 `2.89 s`），`geosunpre_tests.exe` **23/23 `[PASS]`**。
- **未验证项**：
  - 当前测试机为单卡环境（`NVIDIA GeForce RTX 4090`，`device_count: 1`），因此多卡物理设备（`device_count >= 2`）下的非 `0` 号卡亲和执行仅覆盖了参数解析与越界拒绝，尚未在物理多卡主机实测。
  - `cli_parser.cpp` 第 331 行（位于 `#ifdef GSPLAT_DELIVERY_MODE` 分支内）的末次修复在 `build-tests`（34/34）与 `build-windows-release` 之后完成并由 `build-delivery` 直接验证。
  - 尚未在真实外业双鱼眼+LAS 实景数据集上重新运行 `GeosunPre -> GeosunSplat` 全流程联合试训（本轮以 6 视角合成微场景完成训练/续训/导出及配置策略一致性闭环测试）。


---

## 14. `scene.dat` 新数据集训练慢且质量差：基线参数回退缺陷（`展厅`，2026-12-08）

- **现象**：旧版（含 `trainer.json`）数据集在新版 `GeosunSplat` 训练正常；新版（`scene.dat`、无 `trainer.json`）数据集训练速度降至约 1/2–1/3，质量差、深度不对。
- **定位（`work/展厅old` vs `work/展厅new`）**：
  - 两份数据产物一致：`scene.dat` 解码后每帧 `depth_min/max` 与 `supervision.json` 中 `min/max_distance_m` 误差 `< 2e-6 m`，卷帘/模糊权重/裁剪框均完整，`flags=0x1ffd`。
  - 根因在训练器：GUI `TrainingSession::applyDatasetAutoConfig` 与非交付 CLI 在 `scene.dat` 分支以 `default_training_parameters()`（`mrnf_defaults`）为基线，模板 `configs/trainer.json` 只在 `GSPLAT_DELIVERY_MODE` 构建中内嵌。新数据集因此丢失整套调优参数：`use_depth_loss/use_normal_loss=false`（日志 `depth maps present but unused`）、`mask_mode=none`、`resize_factor=1`（全分辨率 `2544x2584`）、`sh_degree=3`、无 skybox/SB、裁剪盒 `growth_inside=0`。
  - 实训日志对比（RTX 5070 Ti，iter≈1000–4000）：旧数据 `64→41 it/s`、损失含 depth/normal；新数据（修复前）`29→19 it/s`、只有 photo 损失。
- **修复（方案 A：调优参数固化为 `GeosunSplat` 唯一默认值，移除跨仓库模板）**：
  1. **训练器默认值统一**：将原 `configs/trainer.json` 的调优参数直接写入 `GeosunSplat` [parameters.hpp](../../GeosunSplat/src/core/include/core/parameters.hpp)（`DatasetConfig::resize_factor = 2`）与 [parameters.cpp](../../GeosunSplat/src/core/parameters.cpp)（`OptimizationParameters::mrnf_defaults()` 启用 `gut=true`、`max_cap=3000000`、`sh_degree=0`、`sh_degree_interval=1000`、`sb_lobes=2`、`sb_strip_on_export=true`、`bg_mode=Skybox`、`mask_mode=SegmentAndIgnore`、`use_depth_loss=true`、`use_normal_loss=true`、`depth_distortion_weight=0.05`、`opacity_reg=0.005`、`color_variance_weight=0.05`、`color_variance_warmup_iters=1500`、`exposure_correction_grid_start_iter=500`、`crop_to_cropbox=true`、`cropbox_loss_weight=0.05`、`cropbox_growth_inside=0.95`）；同步清理 [cli_parser.cpp](../../GeosunSplat/src/app/cli_parser.cpp) 与 [runtime_context.cpp](../../GeosunSplat/src/app/runtime_context.cpp) 中旧的局部默认覆盖，保证 GUI / headless / 交付构建同源。
  2. **自适应与缺省保护**：`scene_policy`（[scene_policy.cpp](../../GeosunSplat/src/io/scene_policy.cpp)）继续按 `scene.dat` 与本机显存自适应推算 `iterations`、`max_cap` 与 `cropbox`，并在 `scene.dat` 未声明掩码（`kFlagHasMasks == 0`）时自动将 `mask_mode` 回落为 `None`（与原有无监督关闭深度/法向损失一致）。
  3. **移除跨仓库模板与内嵌生成器**：删除 `GeosunPre/configs/trainer.json`、`GeosunSplat/cmake/GenerateEmbeddedTrainerConfig.cmake` 及 [CMakeLists.txt](../../GeosunSplat/CMakeLists.txt)、[package-windows-trainer.cmd](../../GeosunSplat/scripts/package-windows-trainer.cmd)、[package-windows-trainer.ps1](../../GeosunSplat/scripts/package-windows-trainer.ps1)、[geosun_sdk.cpp](../sdk/src/geosun_sdk.cpp)、[package-sdk.ps1](../tools/windows/package-sdk.ps1) 中的模板依赖，同步更新 `README.md` 与 `docs/`。
  4. **回归测试**：更新 `CliAndParamsTest.ExportOptionsJsonCliAndValidation`、`MicroSceneE2E.StandardAndDeliveryPolicyAndStepParity`，并新增 `MicroSceneE2E.SceneBundleDatasetTrainsFromTunedDefaults`。
- **验证**：
  - `GeosunSplat` `build-windows-release` 编译通过；`build-tests` CTest **35/35 通过**。
  - `GeosunPre` `build.ps1 -Tests` 编译通过，CTest **2/2 通过**（`geosunpre_unit_tests` + `geosun_sdk_unit_tests`）。
  - 实景全程验证 `GeosunSplat --headless -d work/展厅new -o work/展厅new-trainfix2` 跑满 **31,000 / 31,000 步**完成（`Training completed successfully`）：深度（`las_metric` 588/588 米制锚点）、法向（`camera-opencv`）、`segment_and_ignore` 掩码、`1272x1292` 分辨率、`sh=0`、SB（1550 步激活）、`max_cap=2,600,000` 与裁剪盒（保留 `2,597,695 / 2,599,023` 高斯）全部按预期生效；训练速度 `57→78→45–63 it/s`，终点 `iter=31000` 汇总 `loss=0.0767`（`photo=0.0607`, `grad=0.0115`, `depth=0.0003`, `norm=0.0003`），`58.7 it/s`，`Train camera EMA loss p50=0.0746`。
- **未验证项**：未在本次验证命令中附加 `--export ply` 做导出后保留测试集定量评测；交付模式（`GSPLAT_DELIVERY_MODE=ON`）未单独重编验证。


---

## 15. 非光度一致与随动补光场景通用防飘浮方案（`涵洞` + `展厅`，2026-12-09，`GeosunSplat` commit `c1e95b1f3`）

- **问题背景与根因**：
  - 暗光涵洞等设备随动补光场景打破了 3DGS 的静态光度一致性假设（近距主动光强衰减、单侧镜头局部杂散眩光、洞口内外大动态范围），叠加初始点云 `points3D.ply` 中存在距相机极近的 LAS 幽灵叠层，导致优化器用空中黑色/模糊大高斯团块拟合明暗差异与眩光，并在洞口与岔路口形成飘浮遮挡；同期排查出 `GeosunSplat` 原有管线存在四项通用机制缺陷：
    1. **外观解耦不足**：`use_exposure_correction` 旧实现仅依赖默认 `1000` 步才启用的逐帧 `BilateralGrid`（AdaGrad 在多图集中收敛缓慢），缺少每物理相机主动光场与加性镜头杂散光建模；log-EV 平方 TV 会拉平深暗洞口衰减；天空盒背景与前景耦合进同一空间网格，造成暗洞透出灰块。
    2. **相机前端大高斯失控**：GUT 剔除吞没相机的极近前端高斯时不写入 `_max_screen_share`，导致裁剪失效；而 `oversize_inds` 允许低不透明（`op >= 0.05`）、未渲染或严重超限大高斯继续参与分裂，把飘浮大饼倍增为成百上千悬浮子点。
    3. **空域自盲与梯度力量失衡**：`build_free_space_map_kernel` 用渲染中位深度 `d_ref = min(d_min, d_med)` 保底时，当高不透明飘浮块满足 `d_med / d_min > 0.65`（例如位于洞口平滑岩壁前方 `1.1–1.2 m`）会自盲为 `0` 梯度；同时传统 `free_space` 固定权重（`0.08–0.20 / HW`）弱于暗色漂浮块的 L1 光度梯度（`~0.44 / HW`）。
    4. **初始工程约束**：初版用绝对米制（`3–6 cm` / `15–40 cm`）门控宽漂浮物且未持久化新增外观场，存在跨尺度泛化与 `.resume` 断点续训一致性风险（已在同批次收口为 `Phase 4f` 修复）。

- **改动清单（[GeosunSplat](../../GeosunSplat) commit `c1e95b1f3`，共 `39` 个文件，未改动 `GeosunPre` 代码）**：
  1. **物理成像解耦与前景/天空盒分离**（[trainer_step_appearance.cpp](../../GeosunSplat/src/training/trainer_step_appearance.cpp)、[trainer_step_loss.cpp](../../GeosunSplat/src/training/trainer_step_loss.cpp)、[camera_veiling_glare.hpp](../../GeosunSplat/src/training/components/camera_veiling_glare.hpp)、[camera_veiling_glare.cpp](../../GeosunSplat/src/training/components/camera_veiling_glare.cpp)、[camera_veiling_glare.cu](../../GeosunSplat/src/training/kernels/camera_veiling_glare.cu)、[bilateral_grid_tv.cu](../../GeosunSplat/src/training/kernels/bilateral_grid_tv.cu)、[ppisp.cpp](../../GeosunSplat/src/training/components/ppisp.cpp)、[parameters.hpp](../../GeosunSplat/src/core/include/core/parameters.hpp)、[parameters.cpp](../../GeosunSplat/src/core/parameters.cpp)）：
     - 将成像模型拆分为 `I_obs = g_cam(u,v,d) * g_img(u,v,d) * I_fg + V_cam(u,v) + T * I_skybox`：每物理相机 `16x16x8` 深度引导主动光场 `CameraLightGrid`（`anchor_mid_depth_gauge`）、每物理相机 `32x32` 稀疏非负 `CameraVeilingGlare`（粗到细调度在 `grid_start / 4` 先行启动，`l1=0.38, tau=0.06, tv=0.04`）、以及逐帧残差 `BilateralGrid`。
     - 启用对称 $C^1$ 线性增益空间 $2^{\text{EV}}$ Charbonnier TV、`PerImageAdam` / `PerFrameAdam` 自适应步长、前景/天空盒精确 Alpha 链式梯度分离（`launch_accumulate_bg_alpha_grad_correction`），并将 `exposure_correction_grid_start_iter` 默认值由 `1000` 提前至 `200`。
  2. **`.resume` Checkpoint 持久化与旧版兼容**（[checkpoint.hpp](../../GeosunSplat/src/training/checkpoint.hpp)、[checkpoint.cpp](../../GeosunSplat/src/training/checkpoint.cpp)、[trainer.hpp](../../GeosunSplat/src/training/trainer.hpp)、[trainer.cpp](../../GeosunSplat/src/training/trainer.cpp)、[training_session.cpp](../../GeosunSplat/src/app/training_session.cpp)）：
     - 为 `CameraVeilingGlare` 实现 72 字节 v1 小端增量配置 schema 与张量/Adam 矩/每相机步数序列化；以有界尾随块 `CAMERA_LIGHT_GRID_TAG`（`"LFCL"`）与 `CAMERA_VEILING_GLARE_TAG`（`"LFVG"`）挂载保存/恢复，并在事务 commit 边界前预构造回退状态；读取缺失或损坏尾随块的旧 checkpoint 时安全重置为零/恒等态。
  3. **相机自由空间与屏占比闭环控制**（[mrnf.cpp](../../GeosunSplat/src/training/strategies/mrnf.cpp)、[mrnf_kernels.cu](../../GeosunSplat/src/training/kernels/mrnf_kernels.cu)、[densification_kernels.cu](../../GeosunSplat/src/training/kernels/densification_kernels.cu)、[gsplat_rasterizer.cpp](../../GeosunSplat/src/training/rasterization/gsplat_rasterizer.cpp)）：
     - 新增由相机位置与初始化点云 `d10` 自动推导的胶囊自由空间裁剪包络（`MRNF::build_camera_free_space_envelope`，含穿透复核与无米制常数约束）。
     - 新增 `launch_accumulate_culled_front_screen_share` 补录 GUT 裁剪的相机前端大高斯；2 轴缩放裁剪 + post-clip 残差衰减持续保留至终训阶段；收紧 `oversize_inds` 分裂门控为 `op >= 0.25`、`share <= 2 * max_screen_share` 且 `_refine_weight_max > 0`。
  4. **宏观空域解除自盲与无量纲视角投影雕刻**（[depth_loss.cu](../../GeosunSplat/src/training/kernels/depth_loss.cu)、[Ops.h](../../GeosunSplat/src/training/rasterization/gsplat/Ops.h)、[RasterizeToPixelsFromWorld3DGSBwd.cu](../../GeosunSplat/src/training/rasterization/gsplat/RasterizeToPixelsFromWorld3DGSBwd.cu)）：
     - 在 `build_free_space_map_kernel`（仅 `metric_exact` 启用）的 `gross_air_violation` 增加宏观间隙条款 `dm < 0.75 * d_min && (d_min - dm) > 0.85 m`（仍须满足 5×5 平滑块 + 11×11 十字一致，保护细线与深度跳变边缘）。
     - 在 `Ops.h` 与反向光栅化 warp/subtile 双路径实现严格**无量纲**的 `free_space_mid_scale`（条件中位数）与 `free_space_effective_weight`：按投影角半宽 `s_mid / t_hit`（`<= 0.015 rad` 细线/远枝维持 `1x`，`>= 0.035 rad` 宽悬浮块平滑升至 `10x`）与相对空域间隙 `(fs_lim - depth) / fs_lim`（`12%–32%`）调制。
  5. **构建与单测覆盖**（[test_phase1_photometric.cpp](../../GeosunSplat/tests/test_phase1_photometric.cpp)、[test_spherical_beta.cpp](../../GeosunSplat/tests/test_spherical_beta.cpp)）：
     - `geosunsplat_tests` **62 / 62 通过（7.48 s，0 警告）**，覆盖眩光收敛、前景 Alpha 梯度、GUT 前端屏占比、2 轴裁剪衰减、`10x/0.1x` 尺度不变性以及 `CameraLightGrid` / `CameraVeilingGlare` `.resume` 往返持久化与旧版兼容。
     - `GeosunSplat.exe` Release 构建零警告通过，`--version` 与 `--headless --help` 冒烟正常。

- **实景 10k 对照验证（RTX 4090，均保留于独立 `output-phase*` 目录）**：

  - **`展厅`（静态室内均匀光照回归，`74` val）**：

| 版本目录 | PSNR (dB) | Aligned PSNR | SSIM (raw/al.) | Bias (raw) | Normal (°) | Depth AbsRel | CameraVeilingGlare Step 10000 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `展厅/output-phase1` | `22.9675` | `23.2213` | `0.8321 / 0.8403` | `(-0.0013,-0.0013,-0.0013)` | `14.6062` | `0.0089` | — |
| `展厅/output-phase3b` | `22.9475` | `23.2064` | `0.8308 / 0.8388` | `(0.0031, 0.0040, 0.0045)` | `14.4467` | `0.0098` | — |
| `展厅/output-phase4d` | `22.9677` | `23.2144` | `0.8304 / 0.8386` | `(0.0065, 0.0075, 0.0080)` | `14.3671` | `0.0096` | `active=0.0%, max=0.0008` |
| `展厅/output-phase4e`（米制雕刻） | **`22.9961`** | **`23.2407`** | **`0.8309 / 0.8392`** | `(0.0061, 0.0070, 0.0075)` | `14.3766` | `0.0098` | `active=0.0%, max=0.0003` (`nan=0`) |
| **`展厅/output-phase4f`（无量纲最终版）** | `22.9338` | `23.1790` | `0.8300 / 0.8382` | `(0.0060, 0.0070, 0.0076)` | **`14.3341`** | `0.0098` | `active=0.0%, max=0.0005` (`nan=0`) |

  - **`涵洞`（尾段岔路口 `ApprNE` + 全洞几何/眩光统计，`614` train）**：

| 版本目录 | `ApprNE` `mouth_air` | `curt` (`tot/>=15cm`) | `air_pan` (`dsfm>15cm`, `op>.1/.05`) | `dlas>0.15&op>0.1` | `ApprNE sh>.3/.5/==1` | 全场景 `d_cam<0.70` / `sh>.3/.5/==1` | `CameraVeilingGlare` (`slot 0` / `slot 1 max`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `涵洞/output-phase3b` | `0` | `85 / 18` | `51 / 74` | `199` | `166 / 3 / 0` | `96` \| `788 / 38 / 8` | — |
| `涵洞/output-phase4d` | `3` (`42.9cm, op=0.70`) | `287 / 38` | `50 / 85` | `124` | `207 / 8 / 4` | `110` \| `603 / 8 / 4` | `0.0538 / 0.3162` |
| `涵洞/output-phase4e` | **`0`** | `20 / 0` | `42 / 49` | `180` | `122 / 0 / 0` | `120` \| `487 / 0 / 0` | `0.0561 / 0.3072` |
| **`涵洞/output-phase4f`** | **`0`** | **`5 / 0`** | **`31 / 40`** | **`108`** | **`98 / 1 / 0`** | **`67` \| `422 / 1 / 0`** | `0.0555 / 0.3077` (`scale_max max=0.7981 m`, `nan=0`) |

  - **结论**：岔路口洞口黑色飘浮阻挡块（`mouth_air`）、幽灵墙分裂（`curt: 287 -> 5`）、吞没相机超大饼（`sh==1: 46 -> 0`）、洞深灰天球漏洞与右上橙色镜头耀斑雾均已有效消除，同时在静态室内基准 `展厅` 保持零回归（`PSNR 22.9338`、`Normal 14.3341°`、`Glare active=0.0%`）。

- **遗留项与未验证项**：
  1. `涵洞` 尾段岔路右上角顶棚边肩（`pos ≈ (-40.88, -19.68, 2.52)`、`d_sfm ≈ 0.16–0.24 m`）及正下方作业人员遮罩对应地面仍有少量局部薄雾状模糊片；洞深拐弯未观测盲区透出平滑灰天球色。
  2. 上游 `涵洞/sparse/0/points3D.ply` 本身在 `[-41.05,-40.65]x[-21.2,-20.0]x[1.5,3.0]` 存在距相机最近 `7 mm` 的 LAS 幽灵叠层（压低了 `00245/00246` 附近 `d10` 胶囊半径），本次仅在 `GeosunSplat` 侧削除了绝大多数悬浮子点，`GeosunPre` 侧的 LAS 幽灵墙过滤/去重未作修改。
  3. `depth_loss.cu` 中 `build_free_space_map_kernel` 的 `0.85 m` 宏观空域门槛与 `0.10 m` 基础容限仍为米制常量（仅 `metric_exact` 模式启用）；室外大面积强反光玻璃幕墙或带米制深度的远距稀疏树冠场景尚未实测回归。
  4. 本轮实景验证为 `10k` 步 headless 对照，尚未运行 `涵洞` 完整 `30k/32k` 终训与 GUI 漫游验收；`CameraLightGrid` / `CameraVeilingGlare` 的 `.resume` 持久化目前仅通过内存流单元测试，尚未在真实长训中途执行 `.resume` 断点恢复实测；`GSPLAT_DELIVERY_MODE=ON` 交付版尚未在本批之后重编验证。

---

## 16. `export` 阶段性能瓶颈诊断与全链路优化（Batch 1–4，2026-12-11）

- **问题背景与瓶颈定位**：
  - 大规模双鱼眼 + 超高密度 LAS 场景（如 635–878 张图 + 24M–221M 点云）在 `export` 阶段存在多处 CPU/GPU/磁盘串行瓶颈：
    1. **编解码与缩放依赖未吃满 SIMD/多核**：`libjpeg-turbo` 未找到 NASM（`WITH_SIMD=OFF`）、`zlib 1.3.1` 无 AVX2、工程缺少 Release `/arch:AVX2`、`ImageCodec` 单行扫描与完整 RGB→BGR→RGB 往返转换、PNG 低压缩级别未切换 `PNG_FILTER_NONE/SUB`；`ExportNormalizedJpeg` 每图重复全分辨率 KB8 LUT 插值；`image_ops.cpp` `Resize(Area/Linear)` 每像素重算权重并多次 `double` 乘除。
    2. **串行流水与冗余磁盘往返**：室外天空融合先写 `masks/` 再写 `masks_fused/` 与二次交换；`BoundedInputLoader` 缺位导致 MoGe 监督 `photo_and_mask_wait_seconds` 高达 `40–51 s`；`initialization_job` 晚于 `photos_and_masks` 启动；`ExportLasPly` 单线程读/分桶与写盘后，`RecolorPlyDiffuse` 又重新整盘读取与回写 `points3D.ply`。
    3. **超大 LAS 显存溢出与同步回传**：当可达域 LAS 超过 `LasPointCache` 显存预算（如 `厦门室内` 221.1M 点）时退回 `las-surfels.cache` 磁盘流式反复 H2D 上传，`SlabSurfels` 按 slab 数量倍增全文件扫盘，且逐图 `cudaMemcpy` + 同步写 `las_proj.bin` 拖慢到 `131.95 s`。
    4. **室外全分辨率天空边缘引导滤波**：`RefineOutdoorSkyBoundary` 对高分辨率图做全图色彩统计与引导滤波。

- **实施清单（Batch 1–3 核心改动，严格保持精度与无回退，策略 B 不合并双遍历而依赖 P1.1 + P2.3 掩盖 `las_proj`）**：
  1. **Batch 1（P0：SIMD 依赖、图像编解码、Resize、直写掩码与流水重排）**：
     - [dependencies/dependencies.cmake](../dependencies/dependencies.cmake) 与 [CMakeLists.txt](../CMakeLists.txt)：自动定位本地 `nasm.exe` 启用 `libjpeg-turbo` `WITH_SIMD=1`；将 `zlib 1.3.1` 替换为开启 AVX2/AVX512 的 `zlib-ng 2.2.4`（`ZLIB_COMPAT=ON`）；为 `geosunpre_*` 与 `ceres` 开启 Release `/arch:AVX2`（匹配 Eigen 对齐 ABI）。
     - [src/core/image.h](../src/core/image.h)、[src/io/scene.cpp](../src/io/scene.cpp)、[src/io/crop.h](../src/io/crop.h)、[src/io/crop.cpp](../src/io/crop.cpp)、[src/core/image_ops.cpp](../src/core/image_ops.cpp)：新增 `ImageReadMode::ColorRgb`、16 行批量 JPEG 扫描线、低压缩 PNG 自适应快速滤波器（`PNG_FILTER_NONE/SUB`）、`JpegMcuSize` 头直解析、按镜头预计算 `VignettingMap` 以及 `AxisWeightTable` 平面浮点可分离 `Resize`。
     - [src/io/scene_bundle.h](../src/io/scene_bundle.h)、[src/geometry/supervision.h](../src/geometry/supervision.h)、[src/geometry/supervision.cpp](../src/geometry/supervision.cpp)、[src/export/bundle_export.cpp](../src/export/bundle_export.cpp)：取消 `masks_fused` 二次写盘，合并可分离足迹 OR 降采样 `DownsampleMaskAnyOr` 直接生成最终语义掩码；上线 `BoundedInputLoader` 预读线程池喂给 MoGe；在 `WriteColmap` 完成后即提前发射异步 `initialization_job` 并将 `roi_provider` 延迟到需要时触发。
  2. **Batch 2（P1：GPU 投影并发、异步 D2H、池化内存、并行 PLY 与内存重着色）**：
     - [src/gpu/supervision_kernels.h](../src/gpu/supervision_kernels.h)、[src/gpu/supervision_cuda.cu](../src/gpu/supervision_cuda.cu)、[src/geometry/supervision.cpp](../src/geometry/supervision.cpp)：将 `Projection` 与 `ProjectNearestSurfels` 转为相机相对 `FP32` 并用 read-before-`atomicMin` 减少全局原子冲突；`SlabSurfels` 增加单元排序确定性压缩；`LasPointCache` 多 slab 单遍 32 组缓冲分区；`PrepareSupervisionLasProjections` 采用 4 槽 pinned host + 独立后台写盘线程异步输出 `las_proj.bin`；`SampleMogeFacesKernel` / `BuildMogeFaceEstimatesKernel` 内核转为 `FP32`。
     - [src/geometry/monocular.h](../src/geometry/monocular.h)、[src/geometry/monocular.cpp](../src/geometry/monocular.cpp)、[src/gpu/inference_trt.cpp](../src/gpu/inference_trt.cpp)：池化 MoGe 输出 pinned 内存（`OutputPool`）与 CUDA 事件对（`free_events`）。
     - [src/io/las.h](../src/io/las.h)、[src/io/las.cpp](../src/io/las.cpp)、[src/geometry/photometric.h](../src/geometry/photometric.h)、[src/geometry/photometric_diffuse.cpp](../src/geometry/photometric_diffuse.cpp)、[src/export/bundle_export.cpp](../src/export/bundle_export.cpp)：`ExportLasPly` 引入相机三维网格粗筛、切片并行与 128 桶确定性归并（保比特一致）；新增 `RecolorPlyDiffuseBuffer`（25 m 网格优化、thread-local scratch、sRGB LUT）直接接收内存 27B 顶点缓冲并一次性发布 `points3D.ply`。
  3. **Batch 3（P2.1 半分辨率天空边缘细化 + P2.3 自适应 GPU 体素重心去重）**：
     - [src/geometry/static_masks_sky.cpp](../src/geometry/static_masks_sky.cpp)：`max(width, height) > 2200` 时以 `ColorHalf` 解码并在半分辨率 ROI 内用等效半径与 `allow_half_sub=false` 引导滤波细化，回写原图并严格保持可行域及 LAS 内核硬锁。
     - [src/gpu/supervision_kernels.h](../src/gpu/supervision_kernels.h)、[src/gpu/supervision_cuda.cu](../src/gpu/supervision_cuda.cu)、[src/geometry/supervision.cpp](../src/geometry/supervision.cpp)：新增 `DedupVoxelCentroids`（63-bit 格网基数排序 + CUB `ReduceByKey` 精确整数重心）；仅在 `LasReachData` 已履行之后且 `count_ > min(budget / sizeof(Surfel), 100M)` 时用 `{5 mm, 7.5 mm, 10 mm}` 试探并生成全量常驻 GPU 的副本去重面元（不动 `las-coordinates.cache`）。

- **构建与测试验证（Batch 4 Step 1–2）**：
  - **新增 7 项回归单测**（[tests/unit_tests.cpp](../tests/unit_tests.cpp)）：`ImageCodec_ColorRgbAndFastPngFilter`、`Crop_JpegMcuHeaderMatchesLibjpeg`、`Crop_VignettingMapMatchesLut`、`Supervision_FootprintOrMatchesAreaResize`、`LasPly_ParallelAndInMemoryRecolorParity`、`SupervisionGpu_Fp32ProjectNearestParity`、`SupervisionGpu_DedupVoxelCentroids`。
  - **双模式构建校验**：`build\ninja`（Standard）与 `build\ninja-delivery`（Delivery）`CMakeCache.txt` 均确认 `WITH_SIMD:BOOL=ON` 与 `ZLIB_COMPAT:BOOL=ON`（`zlib-ng 2.2.4`），零 `/W4` 新增警告，双预设 `CTest` 均 **2/2 `[PASS]`**（Standard `1.87 s`，Delivery `3.06 s`）。

- **实景端到端基准与精度对齐（`geosunpre check` 均 `passed: true`）**：

| 场景与对比目录 | `static_masks` | `photos & masks` | `las_proj` | `moge` (`gpu` / `in_wait`) | **`export` 总耗时** | 结论 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| `树林` 基线（[work/树林](../work/树林)） | `142.3 s` | `29.3 s` | `6.8 s` | `80.3 s`（`63.7 s` / `51.3 s`） | `~335 s` | 635 图 / 24.0M LAS |
| **`树林` 优化**（[work/树林-export-opt](../work/树林-export-opt)） | **`89.6 s`**（`Export 92.1 s`） | **`25.6 s`**（含并发重叠） | **`17.6 s`**（异步掩盖） | **`64.3 s`**（`60.5 s` / **`0.70 s`**） | **`193.59 s`**（**`-42.2%`**） | `in_wait` 降 `98.6%` |
| `厦门室内` 基线（[work/厦门室内](../work/厦门室内)） | `197.0 s` | `33.3 s` | `132.0 s` | `122.0 s`（`89.7 s` / `40.6 s`） | `~510 s` | 878 图 / 221.1M LAS |
| **`厦门室内` 优化**（[work/厦门室内-export-opt](../work/厦门室内-export-opt)） | **`82.6 s`**（`Export 112.6 s`） | **`27.0 s`**（含并发重叠） | **`25.2 s`**（**`-80.9%`**） | **`92.4 s`**（`86.5 s` / **`0.59 s`**） | **`295.43 s`**（**`-42.1%`**） | 5mm 去重 `221.1M -> 49.6M`，GPU 全常驻 |

- **精度与产物一致性对照**：
  - **`树林`（室外带天空融合）**：
    - `points3D.ply` 顶点数 **`2,500,000 -> 2,500,000`（`+0.0000%`）**，`xyz` 零差异，`mean abs RGB diff = [1.08, 0.97, 1.50] / 255`，漫反射重着色比率 `78.46% -> 78.49%`。
    - 监督总有效像素 `420,547,937 -> 420,722,706`（**`+0.0416%`**）；LAS 对齐有效像素 `+0.0538%`、中位深度绝对误差 `0.1794 -> 0.1803 m`（`+0.50%`）、对齐后中位法向角误差 `5.991° -> 6.017°`（`+0.43%`）。
    - 均匀抽样 13/635 张交付掩码四类语义占比变化：`255: +0.0066%`、`192: +0.0085%`、`128: -0.0173%`、`0: +0.0022%`（远低于 `1.5%` 阈值）。
  - **`厦门室内`（221.1M 超大室内 LAS）**：
    - 自适应 5mm CUDA 体素重心去重：`221,111,219 -> 49,608,315` 点（`48,512,944` 带有效法向，2 slabs 全常驻 GPU `resident_`）。
    - `points3D.ply` 顶点数 `1,455,680 -> 1,455,703`（`+0.0016%`，重着色比率 `82.53% -> 82.44%`，两遍重建位姿微差所致）。
    - 监督有效深度像素 `635,872,901 -> 635,934,580`（**`+0.0097%`**），中位深度误差 `0.00947 -> 0.00959 m`（`+0.13 mm`）；**去重反而消除了密扫条带内部点距不均造成的 PCA 退化**，有效 LAS 法向像素数由 `263.6M` 增至 **`445.3M`（`+68.92%`）**，对齐后中位法向角误差由 `0.765°` 降至 **`0.573°`（`-25.16%`）**。
  - **策略 B（P2.2）验证结论**：`厦门室内` 中 `las_project_seconds = 25.23 s < Export photos and masks = 26.99 s`，`las_proj` 已完整隐藏在照片与掩码导出窗口内且无额外阻塞，**无需合并二次 LAS 投影（不改动 `ValidDomainCrop` 语义）**。
- **补充优化：`SupervisionWritePool` CPU 核/算法追赶（[work/厦门室内-export-opt2](../work/厦门室内-export-opt2)，2026-12-11）**：
  - **定位与改动**：`opt1` 暴露出 `result_write_wait_seconds = 50.52 s`（占后置等待 100%），瓶颈实为 `EncodeMogeSsiMaps` 的 CPU 算力滞后而非 PNG 写盘，包括 `Quantile` 按值复制/多次排序、3D 双边迭代重复计算 `std::log`、卷帘逐像素 7 面 `double` 投影与重复解码 LAS 法向，以及 24 线程 CPU 上 `write_workers` 被封顶 10 线程却给 `load_workers` 分配了 10 线程。
  - 在 [src/geometry/camera.cpp](../src/geometry/camera.cpp)、[src/geometry/monocular.h](../src/geometry/monocular.h)、[src/geometry/monocular.cpp](../src/geometry/monocular.cpp)、[src/geometry/supervision.cpp](../src/geometry/supervision.cpp) 与 [src/export/bundle_export.cpp](../src/export/bundle_export.cpp) 实施原地多分子分位数 `QuantilesInPlace`（取消向量拷贝并将右半段二次 `nth_element` 改为 `min_element`）、双边滤波 `log_merged`/`log_las` 预计算、卷帘 `float` 矩阵 + 无 FOV 除法预剔除、室内 `!allowed_ptr && !fuse_sky` 跳过、`DecodeOctahedralNormal` 单次解码共享、融合早退预门控，并将线程配额重平衡为 `write_workers = clamp(hw - 4, 4, 16)`、`load_workers = clamp(hw / 4, 4, 6)`、`ply_workers/recolor_workers = clamp(hw / 4, 2, 6)`。
  - **验证（复用 `work\厦门室内-export-opt.work` 独立 `export`，Standard 与 Delivery `CTest` 均 2/2 `[PASS]`，零新增 `/W4` 警告，`geosunpre check` `passed: true`）**：
    - `result_write_wait_seconds`：**`50.52 s -> 1.38 s`**（**-97.3%**）；`supervision.seconds`：**`151.19 s -> 96.50 s`**（**-54.69 s / -36.2%**），全 878 帧均匀以 `~105 ms/img` 贴合 GPU `moge_estimate_seconds`（`89.53 s`），`photo_and_mask_wait_seconds = 0.52 s`（无退回）。
    - **精度零回退**：对比 `work\厦门室内-export-opt`，`depth_pixels` **`635,934,580 -> 635,934,580`（0 差异）**、`las_normal_pixels` `445,275,682 -> 445,275,864`（`+0.00004%`）、`med_d_err` `0.009591 -> 0.009592 m`（`+0.001 mm`）、`med_n_after` `0.572837° -> 0.572666°`（`-0.03%`），`points3D.ply` 顶点数 `1,455,703` 与重着色点数 `1,200,106` 完全一致。
- **未验证项**：`厦门室内` 全量端到端 `run` 尚未在本补充后再次整跑一遍，但按未变阶段累加估算全 `export` 可从 `295.4 s` 进一步降至 `~241 s`（相对原始 `~510 s` 累计约 `-53%`）；`树林` / `厦门室内` 新产物尚未交付下游 `GeosunSplat` 进行 3DGS 训练对照。

## 17. 统一前景实心方案（室内+室外）、多视角表面后可见性与跨场景回归（`unified-v2`，2026-12-11）

- **问题现象（基于 [work/厦门室内-export-opt2](../work/厦门室内-export-opt2)）**：
  1. **黑色背景偷懒空洞**：封闭室内场景（`static_masks.sky.kept = false`）长期以 `[0,0,0]` 恒黑背景训练，导致 `344L` 展板黑字等暗区被优化器偷懒用 `alpha < 1` 的空洞充黑（高不透明暗高斯 `lum < 0.12 & op > 0.5` 仅 `68,510` 颗），且室外含天空盒场景在 `255` 前景区域同样存在边缘或暗部不实心倾向。
  2. **镜面反光诱导物理世界外幽灵点**：光滑地面（`z ≈ -0.25m`）与发光墙面等镜面反射区在展厅地下（纯展厅 `u <= 0` 下 `z < -0.5m` 达 `195` 颗、`RegB` LED 倒影条带达 `191` 颗 / 最低 `-1.46m`）、墙外（`RegA=20`、`RegC=28`）及天花板上方（`z > +3.05m` 达 `409` 颗）长出物理世界不存在的 `SH0` 虚拟镜像，且绕过 `sb_strip_on_export`。
- **演进定位与副作用根因（`v1 -> v7 -> unified-v1 -> unified-v2`）**：
  - **`v1`（初版单视角表面后惩罚）**：虽大幅削减 `RegB`（`191 -> 78`）与 `RegA/RegC`（`-> 0`），但在 GUI 实测中暴露出两类副作用：（a）玻璃大门（`00060-R: 0.1144 -> 0.1584`、`00454-L: 0.1075 -> 0.1436`）因 MoGe 估计玻璃面约 `2m` 而把门外真实树木/建筑当成“墙后幽灵”误杀（门外 `u > 3.72m` 点数由 `185,679` 暴跌至 `8,604`）；（b）立柱、圆柱展台等双面立体的正反面发生互杀，`opacity_p50` 由 `0.460` 跌至 `0.321`、`mask_reg` 暴涨 4 倍（`0.00015 -> 0.00061`）。
  - **`v2 / v3`（仅 `2-tier med_ok` + 弱惩罚）**：在 [depth_loss.cu](../../GeosunSplat/src/training/kernels/depth_loss.cu) 引入 `med_ok`（`d_med <= d_max + max(0.50m, 0.35*d_max)`）保住了玻璃外场景，但将背面抑制降弱后无法对抗反射幽灵（纯展厅 `sub<-0.5` 反弹至 `116`）。
  - **`v4 / v5`（裸 M1+M3 对照消融）**：因 `RefineRowSnapshot` 在 `post_backward` 之前调用 `MRNF::for_each_gaussian_row()` 意外清空了每步暂存缓存，使表面后抑制未激活，正好验证仅纯色随机背景 + Beta 感知 SB 无法抑制反光幽灵（`RegB = 379`、`sub<-0.5 = 399`）。
  - **`v6`（连续质量证据开启，仅正门限记正面）**：展厅深层幽灵被彻底清零（`sub<-0.8 = 0`），但玻璃视角（`!med_ok`）与锐利边缘（`!behind_smooth`）因 `bk_lim == 0` 无法累计 `step_front`，导致玻璃外真实室外景物被剪空（`u>3.72` 跌至 `2` 颗、`00060-R = 0.1554`）。
  - **`v7`（模块 1 封闭纯色随机背景 + 模块 2 三态多视角 `front/back` EMA + 模块 3 Beta 感知 SB）**：在 `厦门室内` 全面超越基线（`loss 0.06127`、`sub<-0.8 = 0`、门外 `193,388` 保留），但仍依赖封闭室内纯色背景特例（室外地面不实问题未统一覆盖），且审查发现 `v_alpha` 空间推斥导致 `outside_cropbox_pre = 1,783` 等工程缺陷。
  - **`unified-v1`（移除模块 1，强屏障 `-log(a) + 1.5*(sqrt(1-a+0.01)-0.1)` + 抑制 `op > 0.85` 衰减）**：在 `厦门室内` 40k 严重回退（`loss 0.06265`、`mask_reg 0.000186`、`op_p50 0.635`、`giant 1,678`、`outside_cropbox_pre = 106`）。根因在于 `sqrt(1-a+0.01)` 的负梯度峰值恰位于 **`a = 1.0` 已实心表面**（`12.75×` 基线斜率），叠加关闭 `op > 0.85` 概率衰减锁死膨胀大饼。
- **最终方案（`unified-v2`，全量位于 `GeosunSplat` + `GeosunPre` 半室内忽略解耦）**：
  1. **移除封闭室内纯色背景特例，改为室内+室外统一前景实心信号**：
     - 彻底删除 `GeosunSplat` 中的 `camera_veiling_glare` / `skybox_solid_bg_` / `bg_solid_separate` 封闭室内随机纯色背景路径（零旁路开关）。
     - 在 [mask_preprocess.cu](../../GeosunSplat/src/training/kernels/mask_preprocess.cu)、[mask_preprocess.hpp](../../GeosunSplat/src/training/kernels/mask_preprocess.hpp) 与 [trainer_step_loss.cpp](../../GeosunSplat/src/training/trainer_step_loss.cpp) 保持原版 `mrnf_decay_kernel` 与 `solid_scale = 0.10`，并将屏障替换为**仅在 `a < 0.98` 缺口区触发的 C1 二次铰链** `-log(a) + 5.0 * max(0, 0.98 - a)^2`（线性夹紧于 `0.05`，且 `a >= 0.98` 时额外梯度严格为零，消除已实心大饼膨胀）；保留 `add_solid_alpha_error_kernel` 中 2D `5×5` 仅 `solid` 像素孔洞边缘增密扩散（邻域 `ndef > 0.15`，权重 `0.75 / 0.40`），打破 `a ≈ 0` 死锁而不波及 `0 / 128 / 192` 语义区。
  2. **多视角表面后可见性机制（三态编码 + EMA 证据）与全量工程修复**：
     - [depth_loss.cu](../../GeosunSplat/src/training/kernels/depth_loss.cu) / [depth_loss.hpp](../../GeosunSplat/src/training/kernels/depth_loss.hpp) / [trainer_step_loss.cpp](../../GeosunSplat/src/training/trainer_step_loss.cpp)：`behind_surface_limit` 采用三态编码——`> 0`（光滑 `Solid Keep > 224` 且通过 `2-tier med_ok`，开启惩罚并累计正面/背面质量）、`-1.0f`（合法 `Keep > 160` 但属于 `!med_ok` 玻璃视角 / `!behind_smooth` 锐边 / `192` 过渡带，零惩罚但仍将正面穿透光记入 `step_front`）、`0.0f`（忽略/天空/未渲染空洞，中性）；清理局部遮蔽常数，拆分 `solid_override_u8` 仅服务 `solid_ok` 而不妨碍室外 3 段掩码上半球 `Keep` 的 `-1.0f` 正面记账；`behind_distrust_buffers()` 惰性分配并与 `resolved_total_iterations()` / `normal_supervision_started` / `metric_exact` 锚点绑定，调整 `behind_weight` 上限至 `0.80f`，修正 `Bool` 与 `UInt8` 掩码标记。
     - [RasterizeToPixelsFromWorld3DGSBwd.cu](../../GeosunSplat/src/training/rasterization/gsplat/RasterizeToPixelsFromWorld3DGSBwd.cu)（per-pixel 与 subtile 双反向核）：移除 `v_alpha += bk_eff * T` 空间推斥改为纯不透明度梯度 `v_opacity += T * vis * bk_eff`（消除 `v7` 的 `outside_cropbox = 1,783 -> 0` 坐标漂移）；前墙封严增加 `in_front_surface_band = (fs_lim <= 0) || (depth >= fs_lim)` 门控以防误抬自由空间漂浮物；`suppress_ghost_meta` 收紧至 `is_behind_surface && ((behind_distrust != nullptr) ? (bk_kill_scale > 0.75f) : true)`。
     - [mrnf_retire.cpp](../../GeosunSplat/src/training/strategies/mrnf_retire.cpp)、[mrnf_retire_kernels.cu](../../GeosunSplat/src/training/kernels/mrnf_retire_kernels.cu)、[mrnf.cpp](../../GeosunSplat/src/training/strategies/mrnf.cpp)：双核一致累计连续 `step_front` / `step_back` 混合权重并采用对称 EMA 衰减 `0.92 / 0.92 / 0.85` + `log1pf` 质量压缩 + `obs_w = min(stot / 0.05, 1.0)`；修复空视角密集核 fallback；在 `stop_refine` 折叠并释放全部 6 个 `_behind_*` 张量；移除 `[4000, 6000)` 同步调试日志；补全 `publish_vram_attribution()` 与非连续 fallback 修剪；升级 `.resume` `TRAILING_STATE_VERSION = 3` 向后兼容读写；并在 [gsplat_rasterizer.cpp](../../GeosunSplat/src/training/rasterization/gsplat_rasterizer.cpp) 补充 `bg_color.sync_to_stream(fwd_stream)`。
  3. **保留 Beta 感知 `Spherical Beta` 色度衰减**：[gut_regularization.cu](../../GeosunSplat/src/training/kernels/gut_regularization.cu) 与 [adam_sb_joint.cu](../../GeosunSplat/src/training/optimizer/cuda/src/adam_sb_joint.cu) 同步应用 `eff_chroma_decay = chroma_decay * expf(-0.75f * fmaxf(lobe_beta, 0.0f))`。
  4. **评测指标增强与射线表缓存**：[metrics.hpp](../../GeosunSplat/src/training/metrics/metrics.hpp) 与 [metrics.cpp](../../GeosunSplat/src/training/metrics/metrics.cpp) 新增 `solid255_alpha_lt09_frac` 及上下半球分拆指标 `lt05_lower/upper`、`lt09_lower/upper`；初版评估因每像素 CPU 迭代调用 `sky::camera_ray` 导致 `涵洞` 评测阶段平添 `+59.4 s`（总耗时 `526.8 s > 1.10×`），改为按物理内参（含 `max 8` 上界）缓存归一化射线表 `[H, W, 3]` 查表点积后，`涵洞` 总耗时回落至 **`478.2 s`（`1.049×`）**。
  5. **上游 `GeosunPre` 半室内越框与无 LAS 天空忽略解耦**：
     - [bundle_export.cpp](../src/export/bundle_export.cpp)、[supervision.h](../src/geometry/supervision.h)、[supervision.cpp](../src/geometry/supervision.cpp)、[supervision.md](supervision.md)、[output.md](output.md)：将 `options.ignore_out_of_box` 从 `fuse_moge_sky` 解耦并在室内/半室内场景叠加连通域过滤的无 LAS 上半球 `moge_invalid` 忽略（[BuildIndoorSkyIgnoreGrid](../src/geometry/supervision.cpp) + [ApplyIndoorOutOfBoxGridToMask](../src/geometry/supervision.cpp)），严格保留 `{0, 255}` 掩码与 `closed-black` 锁定（不设 `kFlagHasSolidMaskBand`）。
     - 复用 [work/厦门室内-export-opt.work](../work/厦门室内-export-opt.work) 独立导出至 [work/厦门室内-semi-indoor](../work/厦门室内-semi-indoor)：`geosunpre check` 返回 **`passed: true`**（878 图、`depth_pixels = 635,934,580`），采样掩码严格 `{0, 255}`、`static_masks.sky.kept = false`、`scene.dat` 未置 `kFlagHasSolidMaskBand`；因该景大门实为**封闭玻璃幕墙**（含 LAS 回波与 MoGe 玻璃面有限深度，且门外庭院整体位于 `45.4m × 35.5m × 14.6m` 大 ROI 框内），`out_of_box_ignore.ignored_pixels = 0` 属物理自洽且未误伤室内顶棚（故跳过重复 3DGS 训练）。

- **构建、单测与交付防泄漏校验**：
  - `GeosunSplat`（MSVC x64 UTF-8 `/W4`）：`build-tests` **`84/84 (100% PASS)`**（含三态门控、`RefineRowSnapshot` 生命周期及双核对比回归单测）；`build-windows-release\GeosunSplat.exe` 零编译警告通过，`--version` / `--headless --help` 冒烟正常；`build-delivery\gs_train.exe` 零编译警告通过，`--help` 防泄漏检查 **`LEAKED_COUNT=0`**。
  - `GeosunPre`：`tools/windows/build.ps1` Ninja Release 零新增 `/W4` 警告通过，`ctest` **`2/2 (100% PASS)`**（含 `Supervision_IndoorOutOfBoxMapsStaticOnlyToIgnore`）。

- **实景验证 1：`work/厦门室内-export-opt2` 全流程演进对照（均 40,000 步；纯展厅指标按 `-39.64°` 旋转系 `u <= 0.0` 排除玻璃门外室外景物）**：

| 版本目录 | `loss` / `photo` | `mask_reg` / `op_p50` | `outside_cropbox_pre` | `giant` (`>1m`) | `00060-R` / `00454-L` / `00344-L` | `dark op>0.5` | 门外 `u>3.72` | 纯展厅 `RegB` (`z<-0.6`) | `sub<-0.5` / `<-0.8` | `ceil>3.05` (`>3.2`) | `nonLAS` | 耗时 (`it/s`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`base`**（`output`） | `0.06146 / 0.05002` | `0.00015 / 0.460` | `0` | `489 (80)` | `0.11442 / 0.10751 / 0.04222` | `68,510` | `185,679` | `191 (75)` | `195 / 24` | `409 (11)` | `273` | `554.6s (81.1)` |
| `v1`（`output-solid-behind`） | `0.06559 / 0.05374` | `0.00061 / 0.321` | `—` | `—` | `0.15843 / 0.14359 / 0.04213` | `135,269` | `8,604` | `78 (46)` | `92 / 31` | `69 (0)` | `41` | `671.0s (70.1)` |
| `v3`（`...-v3`, 弱惩罚） | `0.06134 / 0.04993` | `0.00007 / 0.479` | `—` | `—` | `0.11335 / 0.10806 / 0.04215` | `101,385` | `196,106` | `129 (66)` | `116 / 24` | `191 (0)` | `194` | `568.7s (76.4)` |
| `v5`（`...-v5`, 纯 M1+M3 消融） | `0.06124 / 0.04980` | `0.00007 / 0.454` | `—` | `—` | `0.11144 / 0.10625 / 0.04215` | `103,599` | `200,254` | `379 (195)` | `399 / 82` | `300 (2)` | `523` | `613.2s (71.3)` |
| `v6`（`...-v6`, 缺玻璃 `-1` 标记） | `0.06213 / 0.05086` | `0.00007 / 0.404` | `—` | `1 (—)` | `0.15540 / 0.14447 / 0.04177` | `111,613` | `2` | `156 (3)` | `72 / 0` | `228 (1)` | `122` | `583.9s (73.6)` |
| `v7`（`output-solid-behind-v7`） | `0.06127 / 0.04982` | `0.00007 / 0.452` | `1,783` | `929 (144)` | `0.11317 / 0.10665 / 0.04182` | `104,176` | `193,388` | `111 (5)` | `49 / 0` | `256 (0)` | `165` | `572.1s (76.2)` |
| `unified-v1`（`output-unified-v1`，失败） | `0.06265 / 0.05084` | `0.00019 / 0.635` | `106` | `1,678 (428)` | `0.12416 / 0.11184 / 0.04255` | `—`（未导出 PLY） | `—` | `—` | `—` | `—` | `—` | `608.3s (70.7)` |
| **`unified-v2`**（[output-unified-v2](../work/厦门室内-export-opt2/output-unified-v2)） | `0.06150 / 0.05006` | `0.00012 / 0.459` | **`0`** | **`559 (82)`** | `0.11441 / 0.10789 / 0.04199` | `71,148` | `184,619` | **`89 (16)`** | `64 / 3` | **`344 (0)`** | `224` | `574.5s (76.3)` |

  - **3 视角离线 `--eval-only` 空洞与保真对比**（`v7` vs `unified-v2`）：
    - `00344-L`（黑字展板）：`v7` PSNR **`25.9477`** / SSIM `0.9390` / `lt05 = 0.000000` / `lt09 = 0.000017` -> **`unified-v2`** PSNR **`26.9619 dB（+1.01 dB）`** / SSIM **`0.9405`** / **`lt05 = 0.000000`（0 空洞）** / **`lt09 = 0.000339`（99.966% 像素 α ≥ 0.9）**。
    - `00454-L`（玻璃大门）：`v7` PSNR `15.0673` / `depth_std_p90 = 0.3621 m` / `lt05 = 0.000000` -> **`unified-v2`** PSNR **`15.0769`** / `depth_std_p90 = 0.2857 m（-21%）` / `lt05 = 0.000009` / `lt09 = 0.002698`。
    - `00060-R`（玻璃大门）：`v7` PSNR `15.2453` / `lt05 = 0.000035` / `lt09 = 0.000734` -> **`unified-v2`** PSNR `15.1308` / `lt05 = 0.000051` / `lt09 = 0.006223`。

- **实景验证 2：`GeosunEval` 5 场景全量回归**（统一保存于 `D:\Dev\GeosunEval\nightly_runs\2026-12-11-unified-v2\`）：

| 场景 | 基线来源 | Verdict / 状态 | `PSNR` (dB) | `FLIP` | `solid255 lt05` (`worst5`) | `solid255 lt05` (`lo / up`) | `solid255 lt09` (`lo / up`) | `giant` (`post`) | `sog_fg drop` | 耗时 / 显存 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`篮球场`**（室外, 54 视角） | `2026-12-10/base_篮球场` | **`KEEP`** (5 改善, 0 回归) | `14.205 -> 14.672` (**`+0.467*`**, 100% 胜) | `0.3801 -> 0.3732` (**`-0.0068*`**) | `0.01129 -> 0.00741` (**`-0.0039*`**, `0.0253`) | `0.00087 / 0.02961` | `0.04755` (`0.0311 / 0.1018`) | `7252 -> 9401` (`<2x`) | `0.0092` | `744.1s (1.075x) / 5626 MiB` |
| **`涵洞`**（封闭, 60 视角） | `2026-12-10-followup/cand_涵洞` (`00974b659`) | `NOISE_EQUIV` (0 回归, 0 红线) | `13.864 -> 13.930` (**`+0.066*`**, 90% 胜) | `0.5036 -> 0.5023` (**`-0.0013*`**) | `0.00339 -> 0.00048` (**`-0.0029*`**, `0.0021`) | `0.00047 / 0.00048` | `0.07127` (`0.0784 / 0.0635`) | `351 -> 456` (`<=500`) | `0.0616` | `478.2s (1.049x) / 3807 MiB (-329)` |
| **`展厅`**（室内, 60 视角） | `2026-12-10-followup/cand_展厅` (`00974b659`) | `NOISE_EQUIV` (0 回归, 0 红线) | `22.596 -> 22.590` (`-0.006`, 等效) | `0.2454 -> 0.2455` (`+0.0001`) | `0.00055 -> 0.00024` (**`-56%`**, `0.0027`) | `0.00010 / 0.00035` | `0.00762` (`0.0048 / 0.0093`) | `1706 -> 1821` (`1.07x`) | `0.0432` | `487.4s (1.027x) / 3565 MiB (-163)` |
| **`树林`**（室外密林, 66 视角） | 无配对基线（绝对指标） | 视觉无疏稀（Track A / BG 合格） | Track A `15.015` \| `eval_ply 11.027` \| `sog_bg 14.908` | Track A `0.4213` \| `ply 0.4940` \| `bg 0.4108` | Track A **`0.01431`** (`0.0257`) \| `ply 0.03860` (`0.1072`) \| `bg 0.00779` (`0.0270`) | Track A `0.00505 / 0.06344` \| `ply 0.03312 / 0.06781` | Track A `0.11825` (`0.0903 / 0.2610`) | `2842 (>1m=586)` | `0.0074` | `885.4s / 6195 MiB` |
| **`小场景`**（室外中庭, 30 视角） | 无配对基线（绝对指标） | **全项达标** (`pre_oob=0`) | `ply 17.155` \| `sog_bg 19.209` | `ply 0.3051` \| `bg 0.2939` | `ply 0.00270` (`0.0100`) \| `bg 0.00012` (`0.0005`) | `ply 0.00058 / 0.00650` | `ply 0.01305` (`0.0129 / 0.0124`) | `1887 (>1m=128)` | `-0.0035` | `372.0s / 3933 MiB` |

  - **`树林` Track B `eval_ply` 差异拆解**：`D:\Dev\GeosunEval\nightly_runs\2026-12-11-unified-v2\cand_树林\worst3_树林.png` 目检显示前景树干、针叶树冠与草地地面密实锐利、无树冠误剪；Track B 裸 `eval_ply` 的 `solid255_alpha_lt05 = 0.03860 / worst5 = 0.1072` 源于 `post_crop` 裁除了 `112,936 (1.5%)` 颗位于 LAS 框外远林天际线的树冠/林缘点（裁切前的 Track A 为 `0.01431 / worst5 = 0.02570`，叠加天球背景 `eval_sog_bg` 后为 `0.00779 / worst5 = 0.02697`、`upper = 0.0`）。

- **遗留项与未验证项**：
  1. 尚未在 `GeosunSplat.exe` GUI 视口中人工目检 `unified-v2` 的 `344L` Alpha 通道、白色方柱、展台及玻璃大门动态视效（所有演化对照目录 [work/厦门室内-export-opt2](../work/厦门室内-export-opt2) 及 [work/厦门室内-semi-indoor](../work/厦门室内-semi-indoor) 均保留在本地）。
  2. `树林` 与 `小场景` 在 `nightly_runs/2026-12-10` 缺少 `00974b659` 改动前同构基线，仅完成绝对红线与视觉核查（`normal_flip_gt90_frac` 分别为 `0.00644`、`0.00764`）。
  3. `GeosunPre` 半室内越框与无 LAS `moge_invalid` 忽略仅在封闭玻璃幕墙的 `厦门室内-semi-indoor` 完成零误伤校验，尚未在真正敞开大门、室外天空直连无 LAS 回波的半室内实景上触发实测。

## 18. 夜间黄金基线 P0 红线根治：Phase 1-v8 + Phase 2-v2 全量回归与演进复盘（2026-12-13～12-14）

- **背景与 3 项 P0 红线根因（基于 `baseline-v2-2026-12-12`，`fb4543a` + `4d88ce351`）**：
  1. **`电力` SOG+Skybox 导出掉点（`sog_bg_psnr_drop_db = 0.3791 > 0.35 dB`）**：未去中心化大跨度坐标下 `log_transform` 量化跨度被 Skybox 极值点拉宽，叠加 SOG 码本量化偏差与向下截断误差；通过确定性分位数码本初始化 + 最近取整 + 收紧 Skybox 包络在标准 SOG 格式内压降近半。
  2. **`树林` 裁框后远山谷地断层（`h05 = 0.0386 > 0.03`，`worst5 = 0.1078 > 0.10`）**：[supervision.cpp](../src/geometry/supervision.cpp) `FuseMogeSkyMask()` 将框外无 LAS 支撑且俯仰角 `< -0.05` 的远景强升为 `255 (Solid Keep)`，导致框外依赖体素点在 `CropBox` 裁切后直接露出黑洞；通过 `RayExitObbDistance` + `IsDistantNoLasBelowHorizon` 将框外/远距无 LAS 缓斜向下谷地保持在 `192 (Transition Keep)` 后从源头消除。
  3. **`电力` 穿孔遮挡与掠射近景路面空洞（`h05 = 0.0778 > 0.03`，`worst5 = 0.2327 > 0.10`）**：3D 反投影实证表明重灾区在 `iter = 0` 具备充足地面 LAS 点，根因是射线穿透绿铁丝网等穿孔结构或操作员 `mask == 0` 盲区时，2D 表面深度/法向/方差/深度失真梯度误伤后排真实地面，且低掠射角真实地面缺少多视角平面保底；最终由 **Phase 1-v8 + Phase 2-v2** 通用双阶段方案协同根治，全程不引入任何场景硬编码规则。

- **最终合入方案与工程验证（`GeosunPre` `79b0d83`；`GeosunSplat` `4f44a6b90` + `e37c4e9c0`）**：
  1. **SOG/Skybox 量化与极小尺度数值防护**（`GeosunSplat` `4f44a6b90`）：确定性分位数 SOG 码本初始化与最近取整、收紧 Skybox 半径，同时在 [Utils.cuh](../../GeosunSplat/src/training/rasterization/gsplat/Utils.cuh) 的 `quat_scale_to_preci_half_vjp` 钳位 `fmaxf(scale, 1e-12f)` 根除极小尺度 `1/scale²` 溢出 `Inf -> NaN` 崩溃。
  2. **Phase 1-v8 遮挡后景梯度防火墙与多视角验证**（`GeosunSplat` `e37c4e9c0`）：
     - [Ops.h](../../GeosunSplat/src/training/rasterization/gsplat/Ops.h) 与 [depth_loss.cu](../../GeosunSplat/src/training/kernels/depth_loss.cu) 对 `prior_surface_depth` 采用带符号编码（`255`/未屏蔽像素为正值 `dc`，`192` 过渡区为负值 `-dc`）；`build_free_space_map_kernel` 对光滑玻璃/穿孔透射像素（`solid_ok && behind_smooth && has_d_med && !med_ok`）发出 `-2.0f` 哨兵（`kBehindGlassSentinel = -1.5f`），由 [depth_distortion_loss.cu](../../GeosunSplat/src/training/kernels/depth_distortion_loss.cu) `depth_distortion_kernel` 像素级跳过 `< -1.5f` 并清零 4 通道梯度（零 `v_render_a` 泄漏）。
     - [RasterizeToPixelsFromWorld3DGSBwd.cu](../../GeosunSplat/src/training/rasterization/gsplat/RasterizeToPixelsFromWorld3DGSBwd.cu) 逐像素/子瓦片双核对称计算 `detach_behind_prior = extra_depth.has_behind_surface() && is_behind_prior && splat_in_roi && ((T < kBehindPriorOccludedMaxT) || (bk_lim < kBehindGlassSentinel))`（`kBehindPriorOccludedMaxT = 0.25f`，且 `is_behind_prior` 要求 `d_prior > 0.f` 从而对 `192` 恒为假），仅切断被遮挡后景的 `v_d_vo`、`v_med`、`v_normal`、`depth_distortion` 位置梯度（`kDepthChannel` / `kDepthSqChannel`）与 `color_variance`（`v_rgb` + `v_alpha`，同时继续为前排更新 `cv_buf` / `s_cv_buf`）；光度 RGB、`alpha_grad`、加密、`kEdgeScoring` 与非玻璃像素 `depth_distortion v_alpha` 保持全速激活。`bk_back` 证据要求 `T >= kBehindEvidenceMinT`（`0.15f`），`bk_confirm` 使用 `fabsf(d_prior)`，[mrnf_retire_kernels.cu](../../GeosunSplat/src/training/kernels/mrnf_retire_kernels.cu) 设 `kFrontConfirmMinStepMass = 0.08f`。
  3. **Phase 2-v2 `GrazingSurfelPrior` 掠射平面先验**（`GeosunSplat` `e37c4e9c0`）：在 [grazing_surfel_prior.cpp](../../GeosunSplat/src/training/components/grazing_surfel_prior.cpp) 与 [grazing_surfel_kernels.cu](../../GeosunSplat/src/training/kernels/grazing_surfel_kernels.cu) 基于 `points3D` 构建 `0.25 m` 体素平面面元并累计多视角掠射角观测（`cos < 0.35 / 0.15`），在不冻结坏点的前提下保护低掠射角真实地面/墙面（实测激活：`电力` `123,038` surfels / `27,093` 掠射 / `2,989` 强掠射；`展厅` `19,331 / 1,795 / 232`；`厦门室内` `10,161 / 241 / 127`；`树林` `9,122 / 831`）。
  4. **GeosunPre 地平线外远景 `192` 护栏**（`GeosunPre` `79b0d83`）：在 [supervision.cpp](../src/geometry/supervision.cpp) 实现 `IsDistantNoLasBelowHorizon()`，并于 [unit_tests.cpp](../tests/unit_tests.cpp) 补充 `Supervision_OutdoorBelowHorizonNoLasValleyGuard`。
  5. **编译与单测验收**：`geosunsplat_tests` **93/93 PASS**（Release `/W4` + NVCC 无新增警告）；`geosunpre_tests` **32/32 PASS** + `geosun_sdk_unit_tests` PASS（Ninja Release `/W4` 无新增警告）。

- **5 场景全量回归对照（vs `baseline-v2-2026-12-12`，产物保留于 `D:\Dev\GeosunEval\nightly_runs\phase1v8-phase2v2-{dianli,shulin,indoor}`）**：

| 场景 | 状态 (`基线 -> 当前`) | 改善 / 回归 / 红线 | `PSNR` (`PA-PSNR`) | `SSIM` | `FLIP` | `LPIPS` | `SOG` 跌落 (`bg` / `fg`) | `h05` | `w5` | `h09` | `norm°` | `std90` (m) | `giant05` (`g10`) | 耗时 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`电力`** | `REDLINE -> IMPROVED` | `8` 改善 / `0` 回归 / `0` 红线 | `15.691 -> 16.070` (`16.094 -> 16.711`) | `0.4200 -> 0.4275` | `0.3742 -> 0.3667` | `0.4613 -> 0.4597` | `bg 0.3791 -> 0.2113` | **`0.0778 -> 0.0188` (`-75.8%`)** | **`0.2327 -> 0.0635` (`-72.7%`)** | `0.2928 -> 0.1470` | **`30.45 -> 22.14` (`-8.31°`)** | `0.972 -> 0.909` | `20453 -> 21610` (`3850 -> 3970`) | `928.4` (`949.8`) |
| **`树林`** | `REDLINE -> IMPROVED` | `2` 改善 / `0` 回归 / `0` 红线 | `14.908 -> 14.802` (`15.239 -> 15.187`) | `0.3851 -> 0.3835` | `0.4104 -> 0.4158` | `0.4120 -> 0.4134` | `bg -0.0005 -> 0.0022` | **`0.0386 -> 0.0290` (`-24.9%`)** | `0.1078 -> 0.0608` | `0.1555 -> 0.1397` | **`31.31 -> 31.31` (`-0.004°`)** | `2.629 -> 2.665` (`+1.4%`) | `2890 -> 2835` (`602 -> 639`) | `949.0` (`922.0`) |
| **`涵洞`** | `PASS -> IMPROVED` | `1` 改善 / `0` 回归 / `0` 红线 | `13.949 -> 13.944` (`14.539 -> 14.529`) | `0.4488 -> 0.4489` | `0.5014 -> 0.5015` | `0.5307 -> 0.5312` | `fg 0.0611 -> 0.0166` | `0.00061 -> 0.00033` | `0.00347 -> 0.00107` | **`0.0718 -> 0.0649`** | `25.06 -> 25.27` | `0.1188 -> 0.1501`（不显著） | `441 -> 693` (`21 -> 45`) | `519.4` (`508.4`) |
| **`展厅`** | `PASS -> PASS` | `0` 改善 / `0` 回归 / `0` 红线 | `22.574 -> 22.520` (`24.025 -> 23.965`) | `0.8317 -> 0.8309` | `0.2457 -> 0.2465` | `0.2925 -> 0.2934` | `fg 0.0384 -> 0.0117` | `0.00052 -> 0.00056` | `0.00603 -> 0.00642` | `0.00803 -> 0.00634` | `15.68 -> 15.75` | `0.0882 -> 0.0965` | `1807 -> 2168` (`202 -> 348`) | `535.4` (`523.7`) |
| **`厦门室内`** | `PASS -> PASS` | `0`（统计上 `PSNR/PA/FLIP` 显著微升） / `0` 回归 / `0` 红线 | `21.400 -> 21.431` (`23.394 -> 23.424`) | `0.8663 -> 0.8663` | `0.2812 -> 0.2802` | `0.3374 -> 0.3374` | `fg -0.0019 -> 0.0002` | `8.9e-7 -> 6.1e-7` | `1.06e-5 -> 8.8e-6` | `0.00162 -> 0.00161` | `11.47 -> 11.45` | `0.0607 -> 0.1130`（不显著） | `651 -> 1293` (`126 -> 295`) | `684.4` (`664.6`) |

  - **局部波动与视觉核查**：
    - `涵洞 std90`（`0.1188 -> 0.1501 m`，配对 `ci95_low = -0.027` 不显著）：`+0.0263 m` 集中于洞口外灌木单一块 `00043/44/45 L+R`，洞内岩壁锐利无雾团。
    - `厦门室内 std90`（`0.0607 -> 0.1130 m`，配对 `ci95_low = -0.0466` 不显著）：增量来自外望玻璃大门块 `00039/40/41-R`（`+1.00 ~ +1.70 m`）与 `00445/446/447-L`（`+0.09 ~ +0.12 m`），系 `-2.0f` 哨兵刻意使玻璃门外庭院树木不被深度失真拉至玻璃平面；同时全场景 `PSNR +0.032*`（胜率 `72.2%`）、`PA-PSNR +0.030*`、`FLIP -0.0010*` 显著提升。
    - 5 场景 `diag_*.png` 及 `厦门室内` 玻璃大门/展台视角（`00041-R`、`00213-R`）完成目检：`电力` 柱子上段完全实心无天空透底（`sky128 = 0.0065` vs 基线 `0.0061`）、铁丝网与路缘后方地面大面积闭合；`树林`/`涵洞`/`展厅`/`厦门室内` 干净无新增伪影。

- **跨轮消融与已证伪方向索引（`fix-v2..v10` / `phase1-v1..v7` 避坑备忘）**：
  1. **强行扩增 `scene_policy` 容量上限（`smoke-dianli-10k`）**：将 `max_cap` 由 `8.9M` 提至 `12.7M` 致峰值显存 `1.28×`、SOG 体积 `1.50×` 越过 `1.15×` 护栏，且 10k 步 `h05` 仍高达 `0.1166 (w5=0.3539)`，纯扩预算无法解决表面被监督误杀问题。
  2. **按位姿聚类降权与过窄 Skybox（`fix-v2/v3`）**：位姿降权 `w=2/6` 导致 `电力` `PSNR -0.214 dB`、`SSIM 0.3901`、`LPIPS 0.4893` 而 `h05` 仍 `0.072–0.076`；`Skybox 1.5×` 损伤远景光度、`2.5×` 回拉使 `sog_bg` 反弹至 `0.3571 dB`。
  3. **仅用 `prior_consistency_weight_` 清零穿透权重（`fix-v3`）**：`电力` `std90` 由 `0.972 m` 恶化至 `1.032 m`，表面竖直偏转未改善（`h05=0.0724`）。
  4. **MRNF 全局宽松大球保底保护（`fix-v4..v7`）**：提高 `MRNF_KEEP_COVERED_SIZE_FACTOR`（`1.25f/1.0f`）、压低死峰阈值与加长豁免期会强行兜住针叶冠层与高空浮球，导致 `树林` `norm°` 稳定回归 `+0.80° ~ +3.24°`。
  5. **全局双峰隔离或 `T < 0.25` 切断非玻璃像素 `depth_distortion v_alpha`（`fix-v8`、`phase1-v6/v7`）**：`fix-v8` `detach_bimodal_dist` 与 `phase1-v6/v7` 对非玻璃像素切断 `depth_distortion` 的不透明度梯度，均使双峰/漂浮大球失去抑制，导致 `树林 std90 +10.5%..+12.5%`、`g10` 扩增至 `2.5×`、`FLIP +0.0083..+0.0105`、`LPIPS +0.0084..+0.0162` 及 `sog_bg` 掉点 `0.20–0.36 dB`；仅切断深度/法向/方差及位置梯度并保留非玻璃像素 `v_alpha` 压缩方能兼顾两者。
  6. **重权重面积归一化 `erank_reg = 0.05`（`fix-v9`）**：强行拉厚最小半轴、压缩主面尺度，造成 `电力`/`树林` 高频清晰度同步劣化（`LPIPS` 同幅回归 **`+0.0114`**，`树林 norm° +2.01°`）。
  7. **`fix-v10` 阻断 `_renders` 累计叠加低观测免置换**：低透明度衰减点因 `_renders < MRNF_GHOST_MIN_RENDERS` 逃过置换与中期清理，形成 `825.7k`（`电力`）僵死占位池直至 `36k` 终局才删光，诱发 `电力 FLIP +0.0108` 回归与 `h05/worst5` 反弹至 `0.0548 / 0.1814`。
  8. **光栅反向切分 `s_photo_dot/s_dist_dot` 及未区分 `192`/早停门控（`phase1-v1..v4`）**：在 `RasterizeToPixelsFromWorld3DGSBwd.cu` 内切分透射率累积点积会引入 `v_render_a` 泄漏，诱发柱子上段天空透底（`UP05 = 9.84%`）；同时若不对 `192` 过渡区做负符号 `-dc` 区分或不将 `detach_behind_prior` 门控在 `has_behind_surface()` 启动之后，会诱发 `树林 norm° +0.82°..+1.00°` 回归，而冻结被遮挡区 RGB/加密梯度则会令 `涵洞` / `树林` 大球倍增。


---

## 19. 超大场景性能诊断与全链路优化（`公园` 4,308 图 / 454.7M LAS，2026-12-14）

- **测试场景与硬件**：`D:\Data\公园`（4,308 张双鱼眼图，`2154 L + 2154 R`；`公园.las` 15.46 GB / 454,715,330 点）；Intel i7-13700F（16 核 24 线程）、32 GB RAM、NVIDIA GeForce RTX 4090（24 GB VRAM）。
- **基线瓶颈画像（`work/公园-baseline` 与 `work/公园-ba-bench`，基线提交 `a4e343b`）**：
  1. **超大规模全局 BA 严重退化（`sfm` 2,536.6 s、`align` >1,500 s 未收敛）**：`4,308 > 4096` 触发 `use_explicit_schur_complement = false` 退回隐式 CPU CG，导致 `sfm` 6 次大型 BA 占 2,046.8 s（单次 `BA principal 4308` 达 1,265.1 s），`align` 联合 BA 单轮 ~95 s 反复失效步滞留；同时 538 次局部 BA 与 `Filter` 全量扫描 ~1.5M 点、`GuidedDensifyTracks` 单线程读特征耗时 51.0 s。
  2. **前端 CPU 串行拖累 TRT GPU 流水（`masks` 433.9 s、`features` 275.4 s、`matches` 279.3 s）**：`masks` 主线程串行 `GroundingMaskCoarse` 占 49.4 s；`features` 主线程 `static_bin`/`Resize` 与后处理占 ~97 s；`matches` 的 `CandidatePairs` 为读 4.5 MB 检索向量全量扫描 15 GB 特征文件耗时 27.4 s。
  3. **导出阶段 GPU 面元溢出、单相机反复读 VRAM 与 CPU/PLY 冗余扫描（`export` 1,777.6 s）**：`LasPointCache` 10 mm 去重后仍余 359.6M 面元（`sizeof(Surfel)=20 B`，占 7.19 GB / 6.70 GiB），超出默认 `min(4096 MiB, free/4)` 退回磁盘流式上传；`ProjectNearestSurfels` 逐相机读全量面元（两遍累计读取 ~62.0 TB VRAM）；`StaticMasks` Pass 3 重复 4,308 次 12 MP 线性缩放 `rig_masks` 并对 71% 无静态候选图执行无效 `Label`，`RefineOutdoorSkyBoundary` 每图分配 96 MB 全分辨率中间缓冲并执行千万次 `std::floor`；`ExportLasPly::classify` 在 51 m 网格中对每格 1,500+ 相机执行完整旋转投影。
  4. **已证伪/否决方向**：对 4,308 图大环路公园尝试 `SPARSE_SCHUR (EIGEN_SPARSE)` 单线程 AMD+LDLT 填充爆炸（首轮内存涨至 15.25 GB 且 >2 min 未返回），改用 CUDA Explicit Schur CG（<300 MB 显存，单轮 ~6 s）；在 16 核 32 GB 机上将 `export` `workers` 提至 24、`write_workers` 提至 20 引发并发争抢并饿死 `ExportLasPly`（导致 `公园-opt` `result_write_wait` 暴涨至 416.2 s），回归 16 线程上限后恢复平衡。

- **实施清单（保持 `models/` 只读、默认配置不变，精度零退化）**：
  1. **CUDA Explicit Schur CG 与增量 SfM 优化**（[dependencies/ceres-schur.cmake](../dependencies/ceres-schur.cmake)、[src/sfm/optimization.cpp](../src/sfm/optimization.cpp)、[src/geometry/model.h](../src/geometry/model.h)、[src/geometry/model.cpp](../src/geometry/model.cpp)、[src/sfm/reconstruction.cpp](../src/sfm/reconstruction.cpp)、[src/sfm/guided.cpp](../src/sfm/guided.cpp)）：
     - 在 Ceres 2.2.0 `schur_complement_solver.cc` 内以**零头文件/ABI 改动**的状态表补丁实现 FP64 `CudaSparseMatrix`（cuSPARSE SpMV）+ `CudaVector` GPU CG（`num_rows >= 512` 且满足保守显存预算时启用，自动回退 CPU CG；`ceres-schur.cmake` 仅在源变更时写回以保持 CMake 配置幂等），移除 `used_images.size() <= 4096` 截断。
     - 局部 BA 按 `variable_images` 直接从 `images[id].points` 收集关联点（含越界点 ID 边界校验）；新增 `Reconstruction::FilterSubset` 替代 538 次全模型扫描；新增 `reg_neighbors` 边界计数跳过无已注册邻居的候选检查；`GuidedDensifyTracks` 引入并行特征预读池、`PointDescriptors` 批量并行加载量化及 8 m 空间网格。
  2. **前端流水并行化与直读检索向量**（[src/io/cache.h](../src/io/cache.h)、[src/io/cache.cpp](../src/io/cache.cpp)、[src/frontend/frontend.cpp](../src/frontend/frontend.cpp)）：
     - 新增 `ReadFeatureRetrieval` 校验文件头与总字节数后直接 `seekg` 读取 1 KB 检索向量；`CandidatePairs` 引入并行检索加载 + 20 m 三维空间哈希 + 并行排序 + 确定性顺序插入；`ImageReader` 改用有界线程池并前移 `features` 掩码缩放；`MakeMasks` `GroundingMaskCoarse` 与 `MakeFeatures` 描述子归约下沉至异步 `WriterPool`；空闲显存 `>= 6 GiB` 时 `FeatureCache` LRU 由 96 扩至 256。
  3. **导出阶段 GPU/CPU 零精度损失加速**（[src/core/image_ops.cpp](../src/core/image_ops.cpp)、[src/gpu/supervision_cuda.cu](../src/gpu/supervision_cuda.cu)、[src/geometry/supervision.h](../src/geometry/supervision.h)、[src/geometry/supervision.cpp](../src/geometry/supervision.cpp)、[src/geometry/static_masks.cpp](../src/geometry/static_masks.cpp)、[src/geometry/static_masks_sky.cpp](../src/geometry/static_masks_sky.cpp)、[src/io/las.cpp](../src/io/las.cpp)、[src/export/bundle_export.cpp](../src/export/bundle_export.cpp)）：
     - `LasPointCache` 保持去重面元数不变，抽离 `LasResidentBudgetBytes` / `EvaluateLasSlabPlan` 在法向分片前决策 GPU 常驻并在 `cache_mb >= 4096` 时允许 `resident_` 显存上限扩至 `min(free*60%, free-3 GiB)`（使 6.70 GiB / 359.6M 面元全常驻 GPU）；若常驻后剩余显存 `< 2 GiB`、任一直方图桶超过 `own_capacity`，或多分片阶段出现 `own + halo > capacity` 溢出，均自动释放 `resident_`、重查显存并回退双缓冲磁盘流式上传重试。`ProjectLasDepths` 改为双缓冲 pinned 异步 D2H（含异常安全 `StreamSyncGuard`）；`ProjectNearestSurfels` 升级为 `kProjectCamTile = 32` 共享内存多相机分块核 + `int64` 防溢出瓦片原始整数 AABB 剔除 + `pz <= 0` 前置裁剪 + 惰性法向解码（VRAM 读取降至 1/32，严格比特一致）。
     - `SeparableBoxFilter` 引入类型化无分支水平内环与外提 `MapIndex`；`StaticMasks` 引入 `CameraSpatialGrid`、`rig_full_masks[2]` 预计算、对无 `"static"` 候选图跳过 `Label`、行首尾扫描替代双遍全图 `ReduceMax`；`RefineOutdoorSkyBoundary` 消除 96 MB/图全分辨率临时缓冲与重复 `std::floor`、`FuseMogeSkyMask` 增加按行非零跳过；`ExportLasPly::classify` 引入 `10 m / 20 m / 50 m` 三级相机网格 + 中心优先 + 平方距离早拒与分级即时退出。

- **编译、单测与端到端实景回归（中间实验目录验证后已清理，终版保留于 [work/公园-opt4-out](../work/公园-opt4-out) 等交付目录）**：
  - **双模式构建与单测**：Ninja Release（`build/ninja`）与 Delivery（`build/ninja-delivery`）均在 `/W4` 与 NVCC 下零新增警告通过；新增 7 项回归单测（`Cache_ReadFeatureRetrievalParityAndErrors`、`CoreImageOps_BoxFilterReferenceParityAndEdgeCases`、`Model_FilterSubsetMatchesFullFilter`、`Optimization_LocalVariableImagesFastPointLookup`、`SupervisionGpu_TiledMultiCameraParity`、`Ceres_ExplicitSchurCudaParity`（含 6-DOF 位姿 + 4-DOF 内参混合非方分块与多轮 CSR 值复用校验）、`Supervision_LasCachePlanAndFallback`（覆盖 `< 2 GiB`、`max_bin > own_capacity` 显存回退规划及实测 GPU 常驻/磁盘流式双模式构造）），双模式 `geosunpre_tests` 均为 **39/39 `[PASS]`**，`CTest` **2/2 `[PASS]`**。
  - **实景全流程性能对照（`D:\Data\公园`，4,308 图 / 454.7M LAS）**：

| 阶段 | 基线（`a4e343b`：`公园-baseline` + `公园-ba-bench`） | 优化后（`公园-opt` 全流程 + `公园-opt2` 独立 `export`） | 提速 / 降幅 | 说明 |
| --- | :---: | :---: | :---: | --- |
| `prepare` | `3.58 s` | `3.62 s` | `1.00×` | |
| `masks` | `433.85 s` | **`397.17 s`** | **`-36.7 s (-8.5%)`** | 逼近 TRT GPU 下限 `387.4 s` |
| `features` | `275.41 s` | **`201.42 s`** | **`-74.0 s (-26.9%)`** | 逼近 TRT GPU 下限 `162.8 s` |
| `matches` | `279.28 s` | **`259.04 s`** | **`-20.2 s (-7.2%)`** | 逼近 TRT GPU 下限 `239.8 s` |
| `sfm` | `2,536.63 s` (42.3 m) | **`804.26 s` (13.4 m)** | **`3.15× (-1,732.4 s)`** | `filter` `35.1->4.5 s`，`guided_densify` `51.0->19.9 s` |
| `align` | **`>1,500 s`（iter 20 仍滞留）** | **`171.31 s` (2.9 m)** | **`>8.8× (-1,329+ s)`** | 同 7 位代价收敛 |
| `shutter` | `654.26 s`（`ba-bench` 已含 CUDA CG） | **`487.00 s` (8.1 m)** | **`-167.3 s (-25.6% vs ba-bench)`** | 基线无 CUDA CG 预估 `>2,000 s` |
| `cleanup` | `71.33 s` | `73.96 s` | `1.04×` | |
| `export` | `1,777.59 s`（`ba-bench` 未优化导出） | **`1,680 s`（`opt2`；`opt` 2,003.8 s）** | **`-97.6 s (-5.5% vs ba-bench)`** | `static_masks` `798.1->634.8 s (-20.5%)`、`las_project` `351.2->231.3 s (-34.1%)`、`PLY+sup` `817.2->734.8 s`（`opt2` 期间 D 盘已累写 170 GB、SLC 缓存耗尽导致 `photos&masks` 由 `139.5->274.4 s` 抵消了部分磁盘写收益） |
| **总计（可比口径）** | **`>7,532 s` (>125.5 min)** | **`4,078 s` (68.0 min)** | **`>1.85× (-3,454+ s)`** | 扣除 TRT 不可压缩 GPU 下限 `~1,254 s`，**非 TRT 耗时由 `>6,278 s` 降至 `2,824 s`（`-55%+` / `>2.2×`）** |

  - **精度与回读一致性校验**：
    - `masks`（`persons=28,026`、`rim=9,173`、`shadows=6,959`、`skies=4,721`、`images_with_sky=4,250`）与 `matches`（`pairs=52,404`、`navigation_added_pairs=4,192`、`pair_degree={min:19, med:22, p90:32}`）与基线 **100% 比特一致**。
    - `sfm` 注册 `4,308 / 4,308`（`verified_pairs = 50,509` 完全一致），重投影中位/P90 `1.0572 / 2.8510 -> 1.0568 / 2.8516 px`。
    - 终态模型（`ba-bench` vs `opt`）：稀疏点/观测 `1,048,908 / 4,182,915 -> 1,049,812 / 4,189,409`，重投影中位/P90 `0.6025 / 1.6304 -> 0.6024 / 1.6303 px`，导航中位/P90 `30.25 / 58.93 -> 29.19 / 56.60 mm`，LAS 平面中位/P90 `5.82 / 27.33 -> 5.82 / 27.31 mm`，卷帘读出时间 `[+24.729, -24.726] -> [+24.762, -24.759] ms`（差 33 µs）。
    - `export`（`opt` vs `opt2`）：初始化 PLY 接收 `454,614,883`、剔除 `100,447`、体素前 `59,910,301`、`2,500,000` 顶点及 `roi_cropbox` **完全比特一致**；`geosunpre check` 对 `work/公园-opt-out` 与 `work/公园-opt2-out` 均返回 **`passed: true`**（退出码 `0`）。
  - **终版代码实景全链路与显存回退回归（`D:\Data\小场景`，296 图 / 13.23M LAS）**：
    - 全 9 阶段实跑（`work/小场景-opt-reg` -> `work/小场景-opt-reg-out`）：总耗时 **`205.87 s`**（`prepare 0.20 s` / `masks 29.12 s` / `features 15.48 s` / `matches 18.62 s` / `sfm 36.71 s` / `align 10.27 s` / `shutter 23.48 s` / `cleanup 4.24 s` / `export 66.60 s`），`296/296` 注册（`118,958` 点、`408,532` 观测，重投影中位/P90 `0.6776 / 1.7163 px`）；`LasPointCache` 走 GPU 常驻（`13,227,196` 面元、`1` 分片、`GPU cache`，`las_project = 2.88 s`），`geosunpre check` 返回 **`passed: true`**（`depth_pixels = normal_pixels = 215,111,769`，逐图 LAS 深度中位误差 `9.031 mm`，融合法向中位残差 `0.582°`）。
    - 复用同一工作目录运行 `--stage export --supervision-cache-mb 1 --debug`（输出至 `work/小场景-opt-reg-stream-out`，`49.77 s`）：实测触发 10 mm 体素去重（`13,227,196 -> 8,285,574`）并回退双缓冲磁盘流式上传（`compact file with double-buffered upload`，`las_project = 8.27 s`），`geosunpre check` 返回 **`passed: true`**（`depth_pixels = normal_pixels = 215,111,770`）；`sparse/0/points3D.ply`（`1,903,174` 顶点、`1,748,082` 重着色）、`cameras.bin`、`images.bin`、`points3D.bin` 与 `initialization.json` 均与 GPU 常驻版 **100% SHA-256 比特一致**，逐图 LAS 深度中位误差 `8.865 mm`、融合法向中位残差 `0.562°`。终版增加 `LasPointCache` halo 溢出重试后复跑 `--stage export` 至 `work/小场景-opt-reg-v2-out`（`45.99 s`），`geosunpre check` 返回 `passed: true`，且 `scene.dat` 与全部稀疏/PLY/JSON 交付产物与 `小场景-opt-reg-out` **100% SHA-256 比特一致**。
- **剩余主要瓶颈与未验证项**：
  1. `models/` 固化 TensorRT 引擎（`grounding`/`detector`/`descriptor` `batch=1`，`matcher`/`geometry` `max_batch=8`）GPU 推理下限合计 `~1,254 s (20.9 min)`，不改动模型前提下已基本贴底。
  2. 大型 BA 每轮线性求解剩余 `~5.5 s` 位于 Ceres CPU `SchurEliminator`（`Eliminate` + `BackSubstitute` 仅占 `ba_workers=8`），GPU CG 本体仅占 `~0.6 s/iter`。
  3. 454.7M 点级场景在 `export` 阶段仍面临单盘并发写入压力（`las_proj.bin` ~27 GB + 128 桶分片 + 4,308 交付图/掩码）；终版鲁棒性修补后已完成 `小场景` 全 9 阶段 + `--supervision-cache-mb 1` + 复验 `export` 回归及 Release/Delivery 双模式 39/39 单测，但尚未在终版代码上从 `prepare` 重跑超大场景 `公园` 全 9 阶段，也未运行 Delivery 二进制 `gs_pre.exe` 实景全流程或交付 `GeosunSplat` 做下游 3DGS 训练评测。

---

## 20. 第二轮剩余瓶颈深度优化：`SchurEliminator` 加速、`ExportLasPly` 去阻塞与 `las_proj.bin` 稀疏打包（2026-12-14）

- **优化动机**：延续第 19 节剩余瓶颈分析，重点消除三类非 TensorRT 可压缩耗时：
  1. **大型 BA CPU `SchurEliminator` 与锁竞争**：`公园` 4,308 图 BA 在 `SchurEliminator::Eliminate` 中存在 ~3,000 万次 `std::unordered_map::find()` 块查找、全局热参数块（`cam0`/`cam1`/`rig`）互斥锁争抢、按全局 `buffer_size_` 过量清零，以及串行 Schur-Jacobi 预条件子抽取与偏保守的 `ba_workers=8`。
  2. **导出阶段 `ExportLasPly` GPU 空转阻塞（`result_write_wait_seconds = 251.70 s`）**：16 个写出线程调用 `get_roi()` 阻塞于 `ExportLasPly`；原实现受限于 `100 万` 点 chunk 排序归约（96 B × 4.55 亿次）、128 桶文件并发写、`limit = 1.5M` 触发外部 `-run-*.bin` 二次归并、`MaxPlyPoints` 后仍计算与溢出 8,600+ 万 `FineMid` 顶点、以及 `16M` `ScoredVertex` 内存上限过早落盘，导致 RTX 4090 MoGe-2 空转等待约 4.2 分钟。
  3. **单盘并发写入与 12 MP 无效内存分配**：`las_proj.bin` 未压缩约 27.1 GB 与 PLY/照片写盘争抢 SSD；`StaticMasks` Pass 1/2/3 与 `GuidedFilterCoefficients` / 冠层微孔循环频繁分配释放 12 MP `VirtualAlloc` 缓冲。

- **实施清单**：
  1. **Ceres `SchurEliminator` / 预条件子与默认 `ba_workers=16`**（[dependencies/ceres-schur.cmake](../dependencies/ceres-schur.cmake)、[src/sfm/optimization.cpp](../src/sfm/optimization.cpp)、[configs/default.json](../configs/default.json)、[docs/cache.md](../docs/cache.md)、[docs/reconstruction.md](../docs/reconstruction.md)）：
     - 保持 Ceres 2.2.0 头文件/类 ABI 零改动，`ceres-schur.cmake` 新增补丁：`schur_complement_solver.cc` 并行抽取 Schur-Jacobi 对角块；`schur_eliminator_impl.h`（通过 `_ceres_elim_dirty` 幂等补丁）新增 `schur_fast_detail`，对 `chunks >= 1024` 一次性构建栈上平滑 `{col, CellInfo*}` CSR 查找表替代哈希查找、按 chunk 实际布局精确清零 `buffer`、并在最多 `kMaxHot = 8` 个热点全局块（采样超过 `>= 5%` chunks 出现）上使用无锁 per-thread TLS 缓冲并在 `ParallelFor` 后按确定性 `thread_id` 顺序归约。
     - `configs/default.json` 将 `ba_workers` 由 `8` 调优至 `16`（`optimization.cpp` 按 `[1, hardware_concurrency()]` 运行时夹紧）。
  2. **`ExportLasPly` 哈希桶归约、去外部归并与消除 GPU 等候**（[src/io/las.cpp](../src/io/las.cpp)、[src/export/bundle_export.cpp](../src/export/bundle_export.cpp)）：
     - `ScanLas` 缓冲提至 `8 MiB` / `1M` chunk；`reach_cache` 读取扩至 `4M` chunk 双缓冲后台读线程（`4 MiB` `pubsetbuf` + RAII 异常安全 `ReaderJoinGuard`），并把 `slice_tables` 与 `SliceResult` 容器提到 `process_chunk` 外部跨块复用。
     - `ExportLasPly::process_chunk` 以可复用开放寻址 `LocalAggTable`（60% 负载因子、Fibonacci 哈希、就地累加）取代 `std::vector<Aggregate>` + `std::sort`；分桶由 `128` 扩至 `kPlyBuckets = 256`（`128 KiB/bucket = 32 MiB` 缓冲 + 并行写出）。
     - `MergeBucket` 单跑上限 `limit` 由 `1.5M` 提至 `3.0M`（`merge_workers <= 4` 控峰值内存 ≤ `1.15 GiB`，消除 454.7M 场景外部 `-run-*.bin` 排序 I/O）并采用 `4096`-record `BufferedRunReader`；`kMaxInMemScoredVertices` 由 `16M` 提至 `64M`；一旦全局 `coarse_l0_seen >= MaxPlyPoints`（`use_fine_all` 数学上恒为假）即跳过无用的 `FineMid` 计分与落盘而保持 `fine_voxel_points` 精确统计；并输出 `LAS PLY timing: scan/bucket_write/merge/subsample/roi`。
     - `bundle_export.cpp` 将 `ply_workers` 调整为 `clamp(hw/3, 4, 8)`、`photo_workers` 上限为 `min(workers-4, 10)`。
  3. **`las_proj.bin` 稀疏位图压缩与 `LasPointCache` 读写融合**（[src/geometry/supervision.h](../src/geometry/supervision.h)、[src/geometry/supervision.cpp](../src/geometry/supervision.cpp)）：
     - 新增无损稀疏位图编解码 `PackLasProjectionRecord` / `UnpackLasProjectionRecord`（按有效深度像素 bitmask 稀疏写出深度与 32 位八面体法向，读取端用 `Ctz64` / `PopCount64` 校验精确字节数与置位数后解包）；`ProjectLasDepthsAndNormals` 写槽增至 `kWriterSlots = 8`，`PrepareSupervisionLasProjections` 使用 `16 MiB` `pubsetbuf`，`BoundedInputLoader` 改用 per-thread 可复用 `packed_buf` + `4 MiB` `pubsetbuf`。
     - `LasPointCache::StreamSurfelChunks` 对相邻连续有交集的 GPU 常驻面元段合并至多 `32,000,000` 面元/次发射；`reach` 写出/读入采用 `4 MiB` `pubsetbuf`，去重散列分组由 `32` 扩至 `64`（`256 KiB` 缓冲）。
  4. **`StaticMasks` 融合谓词降采样、就地导向滤波与微孔零堆分配**（[src/geometry/static_masks_internal.h](../src/geometry/static_masks_internal.h)、[src/geometry/static_masks.cpp](../src/geometry/static_masks.cpp)、[src/geometry/static_masks_detectors.cpp](../src/geometry/static_masks_detectors.cpp)、[src/geometry/static_masks_sky.cpp](../src/geometry/static_masks_sky.cpp)）：
     - 新增 `SampleMaskPredicateNearest` 与 `DownsampleMaskPredicateArea` 消除 Pass 1/2/3 与 `BuildPhotoView` 中多张 12 MP 中间掩码缓冲；`GuidedFilterCoefficients` 改为单张 `prod` 复写 + 就地 `SubMulInPlaceF32` 消除 22 次 `12 MB` `F32` 堆分配/图；抽出无堆分配 `RefineCanopyPores`（可复用补丁 + 可分离 `DilateBinaryRect`）统一全分辨率与半分辨率天窗冠层微孔修补，并在日志与 `manifest.json` 记录 `pass1`/`pass2`/`rig`/`photometric`/`pass3`/`pass3_cpu(read/sky/write)`/`diffuse_write` 子阶段耗时。

- **验证、性能对照与回归结论**：
  - **双模式构建与单元测试**（[tests/unit_tests.cpp](../tests/unit_tests.cpp)）：升级 `Ceres_ExplicitSchurCudaParity`（`kPts=1200` 触发 `chunks >= 1024` 平滑表、热块 TLS、并行预条件子与多线程复现性校验），新增 `Supervision_LasProjSparsePackParity`、`Las_ExportLasPlyHashReduceParity`、`StaticMasks_FusedDownsampleParity`。Release（`build/ninja`）与 Delivery（`build/ninja-delivery`）带 `-Configure -Tests` 均 **0 新增 `/W4`/NVCC 警告**，双模式 `geosunpre_tests.exe` **`42/42 [PASS]`**、`CTest` **`2/2 [PASS]`**。
  - **超大场景 `D:\Data\公园` 实测对照（4,308 图 / 454.7M LAS）**：
    - `align` `ba_workers` 扫描（`work/公园-opt3-ba8`、`work/公园-opt3-ba12`、`work/公园-opt3-ba16` vs Round 1 `work/公园-opt`）：`linear_solver_seconds` 由 `76.88 s` 依次降至 **`58.43 s` (`ba8`, -24.0%)**、**`52.90 s` (`ba12`, -31.2%)**、**`50.28 s` (`ba16`, -34.6%)**，阶段耗时由 `171.31 s` 降至 **`124.26 s` (`-27.5%`)**，`Final cost = 10479589.186565` vs `10479589.186539`（11 位有效数字一致）。
    - `shutter` 卷帘阶段（`work/公园-opt3-shutter` vs `work/公园-opt`）：阶段总耗时由 `487.00 s` 降至 **`399.51 s` (`-87.5 s / -18.0%`)**；主卷帘 BA `linear_solver_seconds` 由 `137.02 s` 降至 **`104.59 s` (`-23.7%`)**，`polish` `linear_solver_seconds` 由 `115.66 s` 降至 **`85.53 s` (`-26.0%`)**，预筛 `axis_screen` 由 `34.97 s` 降至 **`27.92 s`**；读出时长 `readout_s = [+24.76223, -24.75928] ms`（差 0.03 µs），留出重投影中位 `0.8961 px`、LAS 平面中位 `5.39 mm` 基本一致。
    - 独立无 `static_masks` 缓存 `export`（`work/公园-opt2-out` -> `work/公园-opt3-out` -> [work/公园-opt4-out](../work/公园-opt4-out)）：

| `export` 子阶段 / 指标 | Round 1 (`公园-opt2-out`) | Round 2 (`公园-opt3-out`) | Round 2B (`公园-opt4-out`) | vs `opt2` 变化（vs 基线） |
| --- | :---: | :---: | :---: | --- |
| `Export static masks` | `634.76 s` | `566.90 s` (`pass3 312.02s`) | **`553.43 s`** (`pass3 273.32s`) | **`-81.3 s (-12.8%)`**（`-30.7%` vs `798.1 s`） |
| `Supervision LAS projection` | `231.28 s` | `242.29 s` | **`151.76 s`** | **`-79.5 s (-34.4%)`**（`-56.8%` vs `351.2 s`） |
| `Export photos and masks` | `274.42 s` | `309.94 s` | `305.23 s` | 与 `ExportLasPly` 及 454.7M LAS 并发写共享磁盘 |
| `Export PLY and supervision` | `734.84 s` | `722.40 s` | **`512.89 s`** | **`-222.0 s (-30.2%)`**（`scan 315.3s / merge 33.0s / sub 1.8s`） |
| `result_write_wait_seconds` (GPU 阻塞等待) | `251.70 s` | `238.77 s` | **`34.51 s`** | **`-217.2 s (-86.3%)`** |
| `moge_estimate_seconds` | `464.00 s` | `461.15 s` | `449.94 s` | GPU 推理本体，几乎无等待 |
| **`export` 合计** | `~1,680 s` | `~1,620 s` | **`1,390.95 s (23.2 m)`** | **`-289 s (-17.2%)`**（`-21.8%` vs 基线 `1,777.6 s`） |

    - `公园-opt4-out` `geosunpre check` 返回 **`passed: true`**（`4308/4308` 注册、`1,049,812` 点、`4,189,409` 观测、`depth_pixels = normal_pixels = 2,726,493,527`）；PLY `accepted_records = 454,614,883`、`culled_out_of_view = 100,447`、`voxel_points_before_cap = 59,910,301`、`fine_voxel_points = 148,530,692`、`corridor_voxel_points = 62,124,671`、`2,500,000` 顶点（`67,500,235 B`）与 `opt2` **100% 精确一致**，`roi_cropbox` 一致（`cameras_inside=4308`, `points_inside_ratio=0.99908`）。
    - **累计全流程可比耗时（`D:\Data\公园`）**：以已重测阶段替换（`prepare 3.62s + masks 397.17s + features 201.42s + matches 259.04s + sfm 804.26s(R1) + align 124.26s + shutter 399.51s + cleanup 73.96s + export 1,390.95s`）共计 **`3,654 s (60.9 min)`**，较初始基线 `>7,532 s (>125.5 min)` **总加速 `>2.06× (-3,878+ s)`**；扣除只读 TRT GPU 推理下限（`~1,240–1,254 s`），**非 TRT 耗时由 `>6,278 s` 降至 `~2,400 s`（净降 `>61.8%` / `>2.62×`）**。
  - **小场景 `D:\Data\小场景` 实测回归（296 图 / 13.23M LAS）**：
    - 终版 Round 2 全 9 阶段实跑（`work/小场景-opt3` -> `work/小场景-opt3-out`）由 `205.87 s` 降至 **`185.38 s` (-10.0%)**（`sfm 30.38s / align 9.69s / shutter 18.21s (-22.4%) / export 59.03s`），`geosunpre check` 返回 `passed: true`（`296/296`、`118,958` 点、`408,532` 观测、`1,903,174` PLY 顶点一致、`depth_pixels = normal_pixels = 215,111,752`）。
    - Round 2B 后增量 `export` 回归（`work/小场景-opt4-exp` -> [work/小场景-opt4-out](../work/小场景-opt4-out)）：`Export static masks = 13.08 s`（`pass3 2.81s`）、`LAS PLY timing: scan=1.72s, merge=0.71s, subsample=0.06s, roi=0.10s`、`Export PLY and supervision = 38.91 s`、`edge refined = 81 images (+322546 sky, +67116 static)` 及 PLY 体素指标与 `opt3` **完全一致**，`geosunpre check` 返回 **`passed: true`**。
  - **跨场景全 9 阶段从零端到端回归（`展厅` + `树林` + `厦门室内`，2026-12-15，均返回 `geosunpre check` `passed: true`）**：

| 场景（覆盖分支） | 历史参考耗时 | 本轮从零 9 阶段实测（保留本地） | 注册 / 点云 / 重投影（`median / p90`） | `export`（`static_masks` / `las_proj` / `write_wait`） | 关键特性与精度校验 |
| --- | --- | --- | --- | --- | --- |
| `展厅`（室内、`sky_kept=false`、`rig=sync`、`1.00 GB` LAS） | 全流程 `576.77 s`（[第 9 节](#9-展厅清晰度根因定位后-geosunpre-四项核心修复与实景对照2026-12-07)，`work/展厅-prefixed`） | **`404.97 s`**（**-29.8%**，[work/展厅-reg-out](../work/展厅-reg-out)） | `588/588` / `153,552` 点 / `0.8202 / 1.9810 px` | **`105.92 s`**（`19.11 s` / `14.17 s` / `0.74 s`） | `readout=[24.556, 24.543] ms`（差 `15 µs`）、`val_after=1.0137 px`、`plane_after=5.50 mm`、`depth_err p50=13.44 mm`、`norm p50=0.851°`、`PLY 1,983,364`（`78.61%` 重着色） |
| `树林`（室外冠层、`sky_kept=true`、`rig=async`、`24.0M` LAS） | 仅 `export`：基线 `~335 s` / `树林-export-opt` `193.59 s`（第 16 节） | 全流程 **`415.17 s`**；`export` **`149.30 s`**（**-55.4% vs 基线**，**-22.9% vs opt**，[work/树林-reg-out](../work/树林-reg-out)） | `635/635` / `168,345` 点 / `0.9220 / 1.9694 px` | **`149.30 s`**（`53.06 s`（`pass3 34.23s`） / `11.82 s` / `0.61 s`） | `shutter` 触发 `GlobalRigFallback`（`used=false`）、`PLY 2,500,000`（`78.43%` 重着色）、`depth_px=420,300,775`、`depth_err p50=180.14 mm`、`norm p50=6.072°` |
| `厦门室内`（室内大 LAS `221.1M` -> `49.6M` 5mm 去重、`rig_rescue`） | 仅 `export`：基线 `~510 s` / `厦门室内-export-opt` `295.43 s`（第 16 节） | 全流程 **`863.78 s`**；`export` **`248.91 s`**（**-51.2% vs 基线**，**-15.7% vs opt**，[work/厦门室内-reg-out](../work/厦门室内-reg-out)） | `878/878`（`rig_rescue 11/11`） / `169,217` 点 / `0.9968 / 2.1973 px` | **`248.91 s`**（`65.24 s` / `51.81 s` / `20.46 s`，PLY `scan 71.40s / merge 4.73s`） | 2 slabs GPU 常驻、`readout=[+22.930, -22.932] ms`、`plane_after=10.76 mm`、`PLY 1,455,725`（`82.41%` 重着色）、`depth_px=635,911,219`、`depth_err p50=9.68 mm`、`norm p50=0.575°` |
- **未验证项与剩余自然瓶颈**：
  1. 当前剩余主要 CPU/GPU 耗时已分布至 TRT 引擎（`~1,240 s`，受 `models/` 只读约束）与 `StaticMasks` `pass3` 半分辨率天空导向滤波 / `pass1`（4,004 图单卡多核合计 `pass3_cpu(sky=3149.5s, read=721.7s, write=85.5s)` 墙钟 `273.3 s`）；单盘 SSD 在并发写 `Export photos and masks` + `ExportLasPly` 时仍占主要 I/O 上限。
  2. `sfm` 阶段（受新 `ba_workers=16` 与 `SchurEliminator` 加速）及从 `prepare` 到 `export` 的连续全量 9 阶段尚未在 Round 2B 终版上重跑超大场景 `公园`，也尚未对 Delivery 二进制 `gs_pre.exe` 运行全流程实测或将 `公园-opt4-out` 交付 `GeosunSplat` 做下游 3DGS 训练对比。

---

## 21. 非刚性 LAS 下游自身 bug 修复与方案收敛（`厦门室内`，2026-12-15）

- **问题定性与架构取舍**：
  - `D:\Data\厦门室内\ResultOut\1.las` 存在前厅与背厅约 `~21 cm` 的 SLAM 内部非刚性块体错位。经实验验证与 Code Review 后，正式**否决并完全撤回“通过 SfM 在 `GeosunPre` 内反向时序变形 LAS（`LasTimeWarp`）”**——不为上游 LAS 误差在下游做失真兜底（避免撕厚锐利交叉通次 LAS 墙体并破坏下游结构清理）；代码库**仅保留并加固以下三项自身设计缺陷修复**：
  1. **漫反射重着色单侧半球分群与局部平滑自适应容差（[photometric_diffuse.cpp](../src/geometry/photometric_diffuse.cpp)）**：
     - 在 `DiffuseContext` 中仅按镜头预存 `~2 MB` 射线查表（使用 `Camera::Radius` 域预检免逐像素 `try/catch`），消除大场景 GB 级常驻法向内存与单线程耗时；遮挡/前景深度容差随 1 像素局部平滑步长自适应（`occ >= max(5 cm, 0.03*d) + 0.5*step_d`、`fg >= max(10 cm, 0.05*d) + 0.5*step_d`）；当存在对向半空间观测（`min dot(dir_a, dir_b) < -0.25`）时按低错位误差侧加权分割并**按需计算**局部深度平面主导法向一致性（`dot >= 0.25`），消除薄墙背侧蓝光透染。
  2. **`GrazingSurfelPrior` 自由空间穿透拒绝与防早洞误杀（`GeosunSplat`：[grazing_surfel_kernels.hpp](../../GeosunSplat/src/training/kernels/grazing_surfel_kernels.hpp)、[grazing_surfel_kernels.cu](../../GeosunSplat/src/training/kernels/grazing_surfel_kernels.cu)、[grazing_surfel_prior.cpp](../../GeosunSplat/src/training/components/grazing_surfel_prior.cpp)、[trainer_step_loss.cpp](../../GeosunSplat/src/training/trainer_step_loss.cpp)、[trainer_step_densify.cpp](../../GeosunSplat/src/training/trainer_step_densify.cpp)）**：
     - 对被相机先验深度平滑区域穿透的幽灵面元累计 `free_rejects`，并用统一函数 `compute_surfel_trust_weight` 对正则权重做平滑衰减（`free_rejects == nullptr` 保持 `1.0`）；当 `prior_surface_depth` 已命中（`hit_by_prior`）时跳过 `rendered_median_depth` 拒判，`rendered_median_depth` 拒判须同时满足 `rendered_alpha >= 0.85` 且在 `iter >= 3 * grazing_surfel_start_iter_` 后才开启。
  3. **鱼眼边缘操作员语义区域生长、双边时序括号填补与并发 `MakeMasks`（[frontend.h](../src/frontend/frontend.h)、[frontend.cpp](../src/frontend/frontend.cpp)、[static_masks_internal.h](../src/geometry/static_masks_internal.h)）**：
     - 新增 `GrowRimPeopleFromSemantic`（在鱼眼外圈环带结合 `sem_person` logits 按 `hi=2.0 / lo=-0.5` 受控生长且排除实检 `robot` 实例）与 `ApplyRimTemporalFill`（按相机滑窗执行 `dt <= 2.5 s` 双边括号填补，移除 `rim_curr` 全空时的单侧邻帧扩散）；把 `GroundingMaskCoarse` 卸载回 `coarse_pool` 并发执行恢复吞吐；`OperatorRimMinShare` 设为 `0.012`。

- **验证记录**：
  - `厦门室内` 全流程对比（[work/厦门室内-fix-v3-out](../work/厦门室内-fix-v3-out)，该次运行中时序变形未激活，等价于仅开启三项自身 bug 修复的预处理输出）：总耗时 **`811.55 s`**（基线 `863.78 s`，`masks 80.54 s`、`export 198.36 s`），`878/878` 全注册，`geosunpre check` **`passed: true`**，`cleanup.used = True`（重投影 `0.9935 / 2.1980 px`），`points3D.ply` `1,455,705` 点、`Diffuse PLY` 重着色率 **`76.31%`**，`rig_occluder` 占比 **`[1.17%, 2.04%]`**。
  - **未验证项**：彻底撤回 `LasTimeWarp` 源码后已重建与全量单测并回读 `check`（详见下文命令行核验），但未再次从零重跑 `厦门室内`、`小场景`、`展厅`、`树林`、`公园`，也未以 [work/厦门室内-fix-v3-out](file:///D:/Dev/GeosunPre/work/厦门室内-fix-v3-out) 重新运行 40k 步 `GeosunSplat` 实训或编译 `GEOSUN_DELIVERY_MODE=1`。

---

## 22. `GeosunSplat` 深度/法向监督正则精简重构与强反光室内验证（`室内`，2026-12-16）

- **问题根因（高权重斜向条纹彩斑 vs 低权重地下/墙后漂浮）**：
  - 对 [work/室内](../work/室内) 下历史基线（`w=0.05` 16k `.resume` 与 `w=0.01` 20k `.resume`）及 Meridian 3D 亚克力字主墙（拟合平面中心 `[5.938, -5.924, 0.885]`、外法向 `[-0.4104, -0.9119, 0.0]`）与大厅反光瓷砖地板剖析发现：
    1. 默认 `depth_distortion_weight = 0.05`（实际核内 `6x=0.30`）在低仰角斜视凸字边缘时触发强非线性斜向“百叶窗”切分（Meridian 墙上 `ang > 35° & s > 2 cm` 大斜片达 **`2.009 m²`**），叠加 `adam_sb_joint.cu` / `gut_regularization.cu` 中高 `beta` 色度惩罚豁免（`exp(-0.75 * beta)`），使斜射面 SB 波瓣分裂成青/品红彩条；此外 `free_space`/`behind_surface` 曾隐式耦合于 `depth_distortion_weight > 0` 且存在 `d_med_capped` 退让与宽松确认带（`0.20 m / 0.15`），导致 `w=0.01` 地下及墙后失控生长。
    2. 在 `v1` 实测（`output-geom-refactor-20k`）中，Meridian 墙斜片与墙后均被压至近零，但大厅地板下（`z < -1.50 m`）反光点却反增至 `5,438` 个（`337.4 m²`）。逐射线追踪与 `.resume` 内部张量解剖确认 `behind_surface` 存在四处漏洞致 `99.7%` 地下反光点 `behind_distrust == 0.000`：
       - **缺失深度（`target_depth == 0`）在实心 `255` 像素上仍输出 `-1.0`** 并计入 `bk_front_sum`；
       - **Channel A 玻璃哨兵（`-2.0`）未要求高透射率 `T >= 0.50`**，强反光瓷砖 3%–11% 视角下 `d_med > med_glass_limit` 误触 `-2.0` 反灌 `bk_front_sum`（`front_ema = 0.40..1.39` vs `back_ema = 0.003..0.025`）；
       - **`kBehindEvidenceMinT = 0.15` 过高**，透射率 `T ∈ [0.02, 0.15)` 的轻微地下泄漏长期零记录；
       - **冷启动前表面封口死锁**：`behind_distrust == 0` 时完全关闭 `s_behind_buf` 前表面不透明度封口增量，地板维持半透（`v1` `solid255_alpha_lt09_frac = 0.004057`），`00071-R` 等视角 `d_med` 被下拉至 `5.80 m`（而先验为 `2.45 m`）。

- **架构改动清单（纯 `GeosunSplat` 下游收敛，零破坏 `GeosunPre` 契约）**：
  1. **解耦与收紧占据边界 + 修复强反光地板四处漏洞**（[trainer_step_loss.cpp](../../GeosunSplat/src/training/trainer_step_loss.cpp)、[depth_loss.cu](../../GeosunSplat/src/training/kernels/depth_loss.cu)、[Ops.h](../../GeosunSplat/src/training/rasterization/gsplat/Ops.h)、[RasterizeToPixelsFromWorld3DGSBwd.cu](../../GeosunSplat/src/training/rasterization/gsplat/RasterizeToPixelsFromWorld3DGSBwd.cu)）：
     - `free_space`（`0.08 * ramp_fs`）与 `behind_surface`（`0.80 * ramp_fs`）解耦于 `depth_distortion_weight`；移除 `d_med_capped` 自退让；`kBehindAbsMarginM / RelMargin` 收紧至 `0.06 m / 0.035`，`kBehindPriorAbsMarginM / RelMargin` 收紧至 `0.08 m / 0.05`，`kBehindFrontConfirmAbsTolM / RelTol` 收紧至 `0.05 m / 0.03`（灰带 `(d_prior + front_tol, bk_lim]` 弃权）；
     - 实心 `mask == 255` 且无有效深度像素改输出 `0.0`（弃权）；`kBehindEvidenceMinT` 降至 `0.02f`；Channel A `-2.0` 记 `bk_front` 增设 `T >= kBehindFrontConfirmMinT (0.50f)` 门控；Pixel/Subtile 双后向核在任一 `depth > bk_lim` 穿透时使用 `seal_scale = fmaxf(bk_kill_scale, kBehindFrontSealMinScale=0.50f)` 无条件推高实心前表面不透明度。
  2. **全角度 `GrazingSurfelPrior` 厚度引导与冗余项裁剪**（[grazing_surfel_kernels.hpp](../../GeosunSplat/src/training/kernels/grazing_surfel_kernels.hpp)、[grazing_surfel_kernels.cu](../../GeosunSplat/src/training/kernels/grazing_surfel_kernels.cu)、[parameters.hpp](../../GeosunSplat/src/core/include/core/parameters.hpp)、[parameters.cpp](../../GeosunSplat/src/core/parameters.cpp) 等）：
     - 新增 `front_thick_scale = 0.35f` 仅驱动全角度法向厚度 σₙ（`4 mm` 底线）与四元数对齐，协方差/透明/贴面仍严格限定掠射角；
     - 默认 `depth_distortion_weight = 0.01f`、`normal_consistency_weight = 0.0f`；彻底删除 `normal_prior_depth_loss` 与未使用的 `depth_coherence_reg`；移除 SB `expf(-0.75f * pos_beta)` 色度衰减豁免（[adam_sb_joint.cu](../../GeosunSplat/src/training/optimizer/cuda/src/adam_sb_joint.cu)、[gut_regularization.cu](../../GeosunSplat/src/training/kernels/gut_regularization.cu)）。

- **20,000 步实景对照表（`室内`，276 相机，`2544x2552` @ `resize_factor=2`）**：

| 指标 | 基线 `w=0.05` (`16,142` 步 `.resume`) | 基线 `w=0.01` (`20,000` 步 `.resume`) | 重构 `v1` (`20,000` 步 `.ply`) | **重构 `v2` (`20,000` 步 `.ply`)** |
| --- | --- | --- | --- | --- |
| 漫反射 `--eval-only` PSNR / 对齐 PSNR | `23.8776` / `23.9902`（含 SB `24.1366`） | `24.3525` / `24.4679`（含 SB `24.6700`） | `23.9609` / `24.0663` | **`24.0705`** / **`24.1812`** |
| 漫反射 SSIM / 对齐 SSIM | `0.8969` / `0.8981` | `0.9013` / `0.9027` | `0.8982` / `0.8993` | **`0.8982`** / **`0.8995`** |
| 法向角误差 `normal_angle_deg` / `depth_absrel` | `10.7984°` / `0.0059` | `12.1923°` / `0.0080` | `10.0139°` / `0.0075` | **`10.2743°`** / **`0.0061`** |
| 实心表面漏洞 `solid255_alpha_lt09_frac` | `0.000810` | `0.000152` | `0.004057` | **`0.000717`** |
| 大厅地下漂浮（`hall z < -1.50` 点数 / 面积 / `s>0.5` 巨型） | `2,063` / `43.9 m²` / `7` | `6,122` / `291.0 m²` / `137` | `5,438` / `337.4 m²` / `209` | **`177`** / **`16.0 m²`** / **`12`** |
| 全域地下 `z < -1.30`（点数 / 面积） | `4,089` / `78.8 m²` | `9,073` / `460.0 m²` | `7,080` / `544.9 m²` | **`286`** / **`22.2 m²`** |
| Meridian 主墙近背 `[-0.15,-0.06)` / 深背 `[-0.80,-0.15)` | `54` (`0.770 m²`) / `1` (`0.023 m²`) | `105` (`1.058 m²`) / `192` (`7.256 m²`) | `15` (`0.063 m²`) / `2` (`0.115 m²`) | **`2` (`0.017 m²`)** / **`0` (`0.000 m²`)** |
| Meridian 主墙斜向碎片（`ang>35° & s>2cm`）/ 法向中位角 | `1,775` (`2.009 m²`) / `23.8°` | `2,372` (`2.758 m²`) / `26.6°` | `709` (`0.243 m²`) / `22.4°` | **`795` (`0.274 m²`)** / **`21.7°`** |
| 斜视角渲染青/品红彩斑像素占比 | `1.20%`（含 SB）/ `0.96%`（漫反射） | `1.03%`（含 SB） | — | **`0.05%`**（条纹与彩晕消除） |
| 地板强反光射线 `d_med`（`00071-R` / `00038-L`） | `2.44 m` / `4.97 m`（先验 `2.45 / 4.91`） | — | `5.80 m` / `8.97 m`（击穿） | **`2.45 m` / `4.87 m`（锁定先验）** |

- **验证与留存产物**：
  - 单测：`geosunsplat_tests` **97/97 全部通过（100%，12.93s）**，MSVC `/W4` + CUDA 零新增警告；`scripts/build-windows-release.cmd` 构建 [GeosunSplat.exe](../../GeosunSplat/build-windows-release/GeosunSplat.exe) 通过 CLI 冒烟校验。
  - 本地保留成果：[work/室内/output-geom-refactor-20k](../work/室内/output-geom-refactor-20k)（v1 基线对照）与 [work/室内/output-geom-refactor-v2-20k](../work/室内/output-geom-refactor-v2-20k)（v2 终版 `splat_20000.ply`，1,497,525 点），原始 `work/室内/output/` 保持只读未动。

---

## 23. Novel View 墙顶暗条纹弹窗根因定位与双向治理（方案 C-1 + 方案 A，`室内`，2026-12-16）

- **问题现象与排除**：
  - 在 `GeosunSplat` GUI（`Pinhole, FOV 90°`）加载 `v2-20k` `splat_20000.ply` 后，平视海报墙上沿锐利干净，但抬高视角并向下俯仰旋转后，白墙上沿渗出约 `15–25 cm` 的斜向深棕灰模糊条纹（帧耗时同步从 `1.6 ms` 升至 `5.5 ms`）。
  - 平面拟合排查确认**并非法线问题**：白墙顶带（$z \in [1.50, 1.76]\text{ m}$）法向中位偏差角 `20.1°`、$>45^\circ$ 占比 `20.9%`（均优于墙体中部 `24.0° / 29.8%`），厚度中位数 `0.69 mm`；肇事深色高斯自身亦极薄且贴墙（`6°–21°`）。
- **真因定位（渲染侧 `z_cam` 排序翻转 × 几何侧内凹暗面长条拖尾）**：
  1. **渲染侧诱因**：[ProjectionUT3DGSFused.cu](../../GeosunSplat/src/training/rasterization/gsplat/ProjectionUT3DGSFused.cu) 在 Pinhole 下以视平面 Z `mean_c.z` 排序（Fisheye 原先也通过 `z^4 + (1/512)s^2` 向 `z_cam` 靠拢）。白墙板在 $z = 1.757\text{ m}$ 处比上方哑光黑墙凸出 `8–12 cm`；当镜头向下俯仰 $\theta \approx 35^\circ$ 时，$\Delta z_{\text{cam}} = +0.09\cos\theta - 0.20\sin\theta = -0.040 < 0$，导致物理在白墙后 `10 cm` 的黑墙高斯在 `z_cam` 排序中翻至白墙前方。
  2. **几何侧帮凶**：上方内凹低纹理黑墙生长出 `32–47` 个大尺度微斜竖长条高斯（$s_{\max} = 8\sim 22.4\text{ cm}$，中位 `12.2 cm`），其 $2\sigma$ 下半尾翼向下垂入白墙背后 `20–35 cm`（可达 $z \approx 1.40\text{ m}$）；因其上半截为真实可见表面，`behind_surface` 不会误杀，而默认 `max_screen_share = 0.30f` 在 `1.6 m` 处允许高达 `~26 cm` 的高斯存在（仅极少数点位触发）。
- **双向改动（`GeosunSplat`）**：
  1. **方案 C-1（产物级，兼容任意第三方 `z_cam` 查看器）**：将 [parameters.hpp](../../GeosunSplat/src/core/include/core/parameters.hpp) 与 [parameters.cpp](../../GeosunSplat/src/core/parameters.cpp) 默认 `max_screen_share` 从 `0.30f` 收紧至 **`0.08f`**（$1.6\text{ m}$ 处自动约束到 $s_{\max} \lesssim 7.7\text{–}8.7\text{ cm}$），并新增单测 `CliAndParamsTest.MaxScreenShareDefaultIs008`。
  2. **方案 A（渲染侧根治视角旋转翻转）**：在 [ProjectionUT3DGSFused.cu](../../GeosunSplat/src/training/rasterization/gsplat/ProjectionUT3DGSFused.cu) 中保留 Pinhole 近/远裁剪 `cull_depth = mean_c.z`，但将 Pinhole 与 Fisheye 的 `sort_depth` 统一改为严格旋转不变的相机中心欧氏距离 `glm::length(mean_c)`（移除 Fisheye `z^4 + (1/512)s^2` 近似），新增 CUDA 单测 `Phase1PerfTest.RadialSortDepthIsRotationInvariantForPinholeAndFisheye`。
- **实景对照（`室内` 20,000 步，`v2-20k` `0.30` vs [output-c1-ss008-20k](../work/室内/output-c1-ss008-20k) `0.08`）**：
  - 墙顶内凹暗条最大 `s_max`：`22.39 cm -> 8.69 cm`（`>8 cm` 数量 `32 -> 11`）；在强制按 `z_cam` 俯仰 `35°` 渲染测试中，变暗像素（`>0.08` / `>0.15`）从 `85 / 20` 降至 **`19 / 1`**（最大亮度跌落 `0.332 -> 0.182`），海报区长斜条纹完全消除（统一为 `r_center` 排序后进一步归零，`max_drop = 0.031`）。
  - 全局巨型高斯（`s_max > 0.5m` / `> 1.0m`）：`125 / 26 -> 47 / 0`（`s_max` 最大 `204.6 cm -> 72.1 cm`）；吊顶（`z > 1.75m`）`p95` 从 `10.71 cm` 降至 `8.15 cm`。
  - 大厅地下漂浮（`z < -1.50m`）：`172 (14.26 m², 10 giants) -> 7 (1.19 m², 0 giants)`（**-96%**）；全局 `z < -1.30m`：`284 (21.11 m²) -> 61 (4.66 m²)`（**-78%**）；Meridian 主墙近/深背清零（`0 / 0`）。
  - 漫反射 `--eval-only`：`PSNR 24.0087`（对齐 `24.1193`，vs `24.0705 / 24.1812`）、`SSIM 0.8974`（对齐 `0.8988`）、`normal_angle_deg = 10.4405°`、`depth_absrel = 0.0059`、`solid255_alpha_lt09_frac = 0.000922`（顶部 `<0.5` 为 `0.000000`，低纹理区无空洞）。
- **验证与留存产物**：
  - 单元测试：`geosunsplat_tests` **99/99 全部通过（100%，13.68 s）**，修改文件零新增 `/W4` 警告；`scripts/build-windows-release.cmd` 构建 [GeosunSplat.exe](../../GeosunSplat/build-windows-release/GeosunSplat.exe) 并通过 `--version` / `--headless --help` 冒烟校验。
  - 本地保留成果：[work/室内/output-c1-ss008-20k](../work/室内/output-c1-ss008-20k)（`splat_20000.ply`，`1,497,117` 点）。

---

## 23.5. SDK 1.2.4 Delivery 打包堆损坏 (`0xC0000374`) 定位修复与 `室内` 全流程验证（2026-12-16）

- **问题现象**：使用 `-Delivery` 模式重新打包 `Geosun-3DGS-SDK-1.2.4-Windows-x64` 并运行 `D:\Data\室内` 端到端测试时，预处理 9 步全部成功，但在 `gs_train.exe` `Loading scene` 阶段触发堆损坏退出（exit code `3221226356` / `0xC0000374`）。
- **对照排查与根因定位**：
  - 复测历史产物与构建矩阵（同一 `pre_data` 输入）：
    - 12 月 9 日旧 Delivery 包（`GeosunSplat-Trainer-delivery-20261209-113648`）与 `build-delivery`（`00974b659`）：**正常通过**（`EXIT=0`）。
    - `1.2.3` SDK 包（`Geosun-3DGS-SDK-1.2.3-Windows-x64`）与 12 月 15 日 `1.2.4` Trainer 包（`GeosunSplat-Trainer-delivery-20261215-103252`）：**复现相同崩溃**（`-1073740940` / `0xC0000374`）。
    - 非 Delivery 构建（`GSPLAT_DELIVERY_MODE=OFF`，无论 `BUILD_CUDA_PTX_ONLY=OFF` 或 `ON`）：**均正常通过**（`EXIT=0`）。
  - 在 `00974b659` 到 `1.2.3`（`576a3d201`）之间的提交演进后，[GeosunSplat/CMakeLists.txt](../../GeosunSplat/CMakeLists.txt#L118-L120) 原有的全局 `add_compile_definitions(GSPLAT_DELIVERY_MODE=1)` 在 `BUILD_CUDA_PTX_ONLY=ON` 下向 `nvcc` 传递该宏时会触发 `Trainer::initialize` / `MRNF::set_training_dataset` 附近的堆损坏。经核查，全仓 `.cu`/`.cuh` 均未直接使用 `GSPLAT_DELIVERY_MODE`、`logger.hpp` 或 `LOG_INFO`/`LOG_DEBUG`。
- **修复与验证**：
  - 将 [GeosunSplat/CMakeLists.txt](../../GeosunSplat/CMakeLists.txt#L118-L120) 改为 `add_compile_definitions($<$<COMPILE_LANGUAGE:CXX>:GSPLAT_DELIVERY_MODE=1>)`，仅对 C++ 编译单元启用交付模式宏。
  - 修复后 `gs_train.exe` 在普通运行与 Windows 调试堆（`DebugActiveProcess`）下均通过 `pre_data` 校验（`EXIT=0`）。
  - 重新打包 [Geosun-3DGS-SDK-1.2.4-Windows-x64](../packages/Geosun-3DGS-SDK-1.2.4-Windows-x64)（`.zip` `3,475,964,302` 字节，SHA256 `138cb5c8e0633f3f26c49dc6b686894b3ddc14d0aa607c1076221755d84eae60`），通过 `check-models`、`gs_train.exe --version` 与 `geosun_sdk_example.exe smoke`（`Geosun SDK v1.2.4 ABI=1`）。
  - 使用包内 `examples/cpp_host` 对 `D:\Data\室内` 运行完整 `pipeline`（`--format both`，总耗时 `7m52s`，退出码 `0`，输出保留于 `work/indoor-1.2.4-sdk-test/final_output`）：`completed_iterations = 20000`，导出 `splats.ply`（`101,629,545 B`，`1,494,546` gaussians）与 `splats.sog`（`18,556,055 B`，`1,494,546` gaussians）。

---

## 24. `GeosunPre` v3 + `GeosunSplat 2.0` 自研主线重构、GUI 修复与 `小场景` 初轮验收（2026-12-16）

- **架构与契约里程碑**：
  1. **`GeosunPre` `scene.dat` (`GSB1` v3) + 单文件索引包 `supervision.pack` (`GSPK` v1)**：退除 `.gs/c0..c2` 与松散监督 PNG（保留 `--debug` 兼容），`src/io/scene_bundle.h` 与 `GeosunSplat` 保持 SHA-256 比特一致；`GeosunPre` 构建 `0` `/W4` 新增警告、`CTest` **2/2 (`45/45` 单测)** 通过；[work/小场景-v3-pack](../work/小场景-v3-pack)（`296/296` 注册、`geosunpre check` `"passed": true`）交付体积由 `1,198` 文件 / `2.13 GB` 压降至 **`310` 文件 / `1.44 GB`**（`supervision.pack` `498.7 MB`）。
  2. **`GeosunSplat 2.0` 全面纯净重构（脱耦 LFS / GPL / `nvImageCodec`）**：建立 `geosun::splat` 纯净主线（仅保留 3DGUT 鱼眼/针孔 + `SO(3)` 卷帘 + `MRNF` + `SkyboxSH` + 4 阶段物理外观链 + Graphite Win32/D3D11 查看器），`windows-release`、`windows-headless`、`windows-delivery`（`gs_train.exe`）与 `build-tests` 全 4 预设 **`0` `/W4` 警告**，`CTest` **27/27 PASS（`2.89s`）**。
  3. **Wave 2.9 工作室级 GUI 与视角控制修复**：修复 [gui_entry.cpp](../../GeosunSplat/src/gui/gui_entry.cpp) 与 [viewport_stage.cpp](../../GeosunSplat/src/gui/viewport_stage.cpp) 未每帧调用 `nav.update(dt)` 导致的滚轮缩放/归位动画/坐标轴点击冻结问题；重构双列 `ImGuiTable` 对齐的 Graphite [params_panel.cpp](../../GeosunSplat/src/gui/params_panel.cpp)（解决中文标签裁切并恢复配置导入导出/搜索/预设/仅改筛选）；调整默认 `60°` 透视、`[p08, p92]` 去离群自动框选、打开 `.ply`/`.sog` 自动切至“视口与场景”并补齐朝上方向、漫游速度与相机跳转控制；[GeosunSplat.exe](../../GeosunSplat/build-windows-release/GeosunSplat.exe) 已完成重编。
  4. **Wave 2.8 训练质量与稳定性加固**：在 `raster_forward/backward` 输出 `frame_screen_share` 与 `splat_touched` 掩码并将正则严格门控于当帧可见点；修复 `MrnfController::morton_reorder` 全部 6 个窗内累加器置换、分裂/淘汰集合重叠及切向分裂不透明度减半；`JointAdamOptimizer` `QuantGroup` 升级至 `int16/uint16`；`init_opacity` 调整为 `0.35`、`dc_reg = 0.0f`，并对 SB 波瓣作破对称初始化。

- **`小场景` 端到端实测对比（`work/小场景-v3-pack` -> [work/小场景-splat2-out](../work/小场景-splat2-out)，`test_every=8` 留出 `37` val，`max_cap=2,511,600`，`19,093` 步，`RTX 5070 Ti 16275 MB`）**：

| 版本与输出目录 | 总耗时 / 均速 (`ms/it`) | 稳态干净视角核耗时 / 尖峰 | 峰值显存 | 终态点数 / `mean_opac` | 5k / 10k / 15k / 终态 漫反射 Eval PSNR (SSIM) |
| --- | :---: | :---: | :---: | :---: | --- |
| 历史基线 (`work/小场景-lfs-b5-shared`, `20k` 步) | `578.67 s` / `28.75 ms/it` | — | `6,638.8 MiB` | `2,496,000` / — | 终态 **`21.5189 dB`** (`0.7534`) |
| **本轮初版 (`work/小场景-splat2-out`, `19,093` 步)** | `1334.70 s` / `69.9 ms/it` | `12.78–28.87 ms/it` / **`67.61–146.47 ms/it`** | **`4,811–4,867 MiB`（`-26.7%`）** | `2,443,062` / **`0.452`** | `18.1884 (0.6754)` -> `17.9908 (0.6881)` -> `17.4282 (0.6835)` -> **`17.0280 dB (0.6729)`** |

  - 产物已保留于 [work/小场景-splat2-out](../work/小场景-splat2-out)：`splats.ply`（`166,128,633 B`）、`splats.sog`（`20,012,999 B`）、`splats_with_background.ply`（`166,267,897 B`）、`splats_with_background.sog`（`19,091,333 B`）、`train.log`、`train_progress.jsonl`，全程 **`0` CUDA 运行错误**，`mean_rgb = (0.539, 0.495, 0.471)`。

- **下一阶段待优化清单（跨会话演进依据，已定位根因）**：
  1. **数据预取与主线程同步气泡（消除 GPU 空等、拉满利用率）**：[frame_prefetcher.cu](../../GeosunSplat/src/io/frame_prefetcher.cu) 中 `upload_to_ring` 与 [nvjpeg_decoder.cu](../../GeosunSplat/src/io/nvjpeg_decoder.cu) 的 `decode_memory`（含 `3500×3500` CPU Huffman 解码与内部 `cudaStreamSynchronize`）仍在训练主线程同步执行，且默认流存在隐式等待；下轮应将 JPEG 解码、`PinnedBuffer` 拷贝与 H2D 上传彻底下沉到多槽异步 GPU 预取线程/已解码缓存，并在 `Trainer` 使用独立 `cudaStreamNonBlocking` 流实现解码与核函数完全重叠。
  2. **鱼眼边缘/近距 UT 协方差爆炸尖峰与显存分配抖动（消除 `68–146 ms/it` 帧耗尖峰）**：[raster_forward.cu](../../GeosunSplat/src/engine/raster/raster_forward.cu) 的 `project_count_kernel` 在点跨越 `max_theta` 或贴近相机时回退至 `alpha = 0.05f`（协方差放大 `1/0.05² = 400×`），产生覆盖全图上万个 Tile 的伪椭圆，导致单线程循环空等与 `raster_bwd` 飙升至 `103.51 ms`；下轮需在 `project_count_kernel` 加入 3D 球锥角半径对 2D 包围框的几何裁剪上限，同时把 [mrnf_controller.cu](../../GeosunSplat/src/engine/density/mrnf_controller.cu) 的每 163 步临时 `GpuBuffer` 改为持久缓冲，并将损失标量回读改为异步固定内存写入。
  3. **物理外观链 Pre-Adam 眩光稀疏子梯度与远景锚定（消除 `Diffuse Eval` 随训练下降的 `~4.5 dB` 退化）**：日志显示训练中带外观的 `photo` loss 已收敛至 `0.0427–0.0904`，`SSIM` 于 `10k` 步升至 `0.6881`，但剥离外观的 `Diffuse Eval PSNR` 却从 `18.19 -> 17.03 dB` 持续下滑——根因是 [physical_appearance_chain.cu](../../GeosunSplat/src/engine/appearance/physical_appearance_chain.cu) 的 `adam_prox_glare_kernel` 在 Adam 归一化后才减 `w_l1 = 0.38 < 1.0`（弱负残差被 Adam 放大成 `-1.0` 仍能突破阈值累积全图正眩光偏置），且 `light_grid_reg_kernel` 远景 `0 EV` 约束被除以 `256` 过弱，使外观网格替代 `SH0` 吸收了全局/区域亮度；下轮需改为**梯度的 Pre-Adam 真实残差 L1 子梯度门控**并强化远景 `0 EV` 柔和锚定，对齐历史 `>= 21.5 dB` 漫反射评测指标。

---

## 25. `GeosunSplat 2.0` 训练 Bugs 修复、速度翻倍（`2.07×`）与 GUI 流畅度优化（2026-12-17）

- **训练质量与稳定性关键修复**（`GeosunSplat`）：
  1. **训练/验证划分与外观插值修复**：[trainer.cpp](../../GeosunSplat/src/engine/trainer.cpp) 将按 `uid % test_every` 划分（导致交替排列的 `L/R` 相机中仅单目入选验证集）改为按 `(image_path, uid)` 排序后均匀按 `rank % test_every` 采样，并同步在 `evaluate()` 中按 `(image_path, uid)` 与 `camera_id` 插值 `exposure_ev` 与 `color_offset`。
  2. **物理外观链与监督深度对齐**：[physical_appearance_chain.cu](../../GeosunSplat/src/engine/appearance/physical_appearance_chain.cu) 与 [trainer.cpp](../../GeosunSplat/src/engine/trainer.cpp) 接入 GT `depth_u16`、`mean ± 2*std` 两阶段 GPU 自动深度范围估计、零均值/中景光网格强制正则及 `base_bilat` 自适应学习率对齐（同时关闭与体素/光栅正则冲突的 3×3 `color_variance_weight`）。
  3. **SSIM 亮度/结构梯度解耦与天空靶向**：[photometric_losses.cu](../../GeosunSplat/src/engine/losses/photometric_losses.cu) 在 `ssim_forward_pass_kernel` / `ssim_backward_gather_kernel` 中将亮度项与对比度-结构项分离（分别回传至校色后与校色前缓冲），并对 `MaskBand::Sky` 天空 L1 目标做帧曝光反演；[grazing_surfel_prior.cu](../../GeosunSplat/src/engine/losses/grazing_surfel_prior.cu) 对齐分段线性 `opacity_reg` 与 `log_scales` `scale_reg`。
- **训练吞吐与帧内延迟尖峰消除**：
  - [frame_prefetcher.cu](../../GeosunSplat/src/io/frame_prefetcher.cu) 增加已解码 `supervision.pack` 内存缓存并复用异步槽位；[raster_forward.cu](../../GeosunSplat/src/engine/raster/raster_forward.cu) 与 [raster_backward.cu](../../GeosunSplat/src/engine/raster/raster_backward.cu) 在 `project_count_kernel` 加入 3D 球锥角半径包围框上限抑制鱼眼 `alpha=0.05` 协方差爆炸，并将反向光栅重组为 1 warp/8×8 sub-tile 按 `tile_order` 降序调度、仅压缩存在监督的活跃像素；[mrnf_controller.cu](../../GeosunSplat/src/engine/density/mrnf_controller.cu) 消除临时分配与不必要同步。
- **`小场景`（`work/小场景-v3-pack`, 296 图 / `37` val / `19,093` 步, RTX 5070 Ti）实测对照**：

| 版本与输出目录 | 总耗时 / 相对加速 | `[Perf]` 峰值稳态采样 (`ms/it`) | 5k -> 10k -> 15k -> 终态 Diffuse Eval PSNR | 终态 `Full(PPISP)` PSNR / SSIM / bias | 终态 `PhotoAligned` / 活跃点数 |
| --- | :---: | :---: | --- | :---: | :---: |
| `master` 历史参考 (`work/小场景-lfs-b5-shared`, 20k) | `578.67 s` (`28.75 ms/it`) | — | 终态 `21.5189 dB` (`SSIM 0.7534`) | `23.8700 dB` / `0.7833` / — | `25.1655 dB` / `2,496,000` |
| 优化前基线 (`work/小场景-splat2-out`, 19,093) | `1334.70 s` (`1.00×`) | 尖峰 `67.61–146.47 ms/it` | `18.1884 -> 17.9908 -> 17.4282 -> 17.0280 dB` | `SSIM 0.6729` (Diffuse `mean_psnr`) | — / `2,443,062` |
| 阶段迭代 `opt` -> `opt4` -> `opt5` | `327.54 s` -> `291.19 s` -> `292.66 s` | — | Diffuse `19.4567 -> 20.6318 -> 19.9552 dB` | — | — / `2.50–2.51M` |
| **终版实测 (`work/小场景-splat2-opt6`, 19,093)** | **`279.41 s` (`2.07×` vs `master`, `4.78×` vs 基线)** | 采样 `8.36–20.72 ms/it` (max `20.72`) | **`20.8410 -> 21.0935 -> 21.1302 -> 21.1631 dB`** (`SSIM 0.7413`, `L1 0.0584`, `bias -0.0322`) | **`22.6596 dB` / `0.7673` / `-0.0115`** | **`21.6875 dB` / `2,510,703`** |

  - `opt6` 产物留存于 [work/小场景-splat2-opt6](../work/小场景-splat2-opt6)：`splats.ply`（`170,728,221 B`）、`splats.sog`（`30,863,139 B`）、`splats_with_background.ply`（`170,867,485 B`）、`splats_with_background.sog`（`30,059,465 B`）；外观诊断 `exp_ev(std=0.3202, max=1.2862)`、`bilat(mean=+0.0000, max_abs=1.0021)`。
- **GUI 交互与并发渲染优化**：
  - [d3d11_host.cpp](../../GeosunSplat/src/gui/d3d11_host.cpp)、[viewport_stage.cpp](../../GeosunSplat/src/gui/viewport_stage.cpp) 与 [image_compare.cpp](../../GeosunSplat/src/gui/image_compare.cpp) 将 `CudaD3D11Texture` 改为“只增不减”底层纹理分配配合视口子矩形与 `uvMaxX/uvMaxY` 采样，消除拖拽缩放纹理重建卡顿。
  - [viewer_admission.hpp](../../GeosunSplat/src/base/viewer_admission.hpp) 与 [cuda_renderer.cpp](../../GeosunSplat/src/gui/cuda_renderer.cpp) 将渲染工作入队与训练读写锁分离（避免持锁等待 `cudaStreamSynchronize`），同时按视图请求周期做准入预测；[gui_entry.cpp](../../GeosunSplat/src/gui/gui_entry.cpp) 与 [sidebar_panel.cpp](../../GeosunSplat/src/gui/sidebar_panel.cpp) 补充训练中关闭二次确认、标题栏进度、`IsAnyItemActive()` 快捷键保护与输出目录状态 1 Hz 缓存。
  - 合成并发拖拽微基准（`gui_drag_bench.exe`, 50k 高斯 / 60 次 `1280x720 <-> 768x432` 切换并发 120 步 `step_frame`）：`alloc_after_warmup=1`、`final_allocs=1`，单帧延迟 **`P50=0.84 ms`、`P95=2.27 ms`、`Max=2.98 ms`**。
- **验证与留存产物**：
  - 构建与单测：`windows-release`、`windows-headless`、`windows-delivery` 与 `build-tests` 全 4 预设 MSVC `/W4` + CUDA 零警告，`ctest` **`49/49`（100%，`10.36 s`）**。
  - 室内闭合黑边冒烟（将既有 [work/厦门室内](../work/厦门室内) 导出至只读新增 [work/厦门室内-v3-pack](../work/厦门室内-v3-pack) 后试训 `1,000` 步至 [work/厦门室内-splat2-smoke](../work/厦门室内-splat2-smoke)，`skybox=closed` / `has_background=false`，`878` 图 / `110` val）：耗时 **`12.99 s`**（`[Perf]` `11.56–15.89 ms/it`），终态 `1,521,149` 点、`Diffuse(PPISP) 21.4876 dB` (`SSIM 0.8001`)、`Full(PPISP) 21.6632 dB`、`PhotoAligned 22.3042 dB`，零报错。
  - **未验证项**：桌面交互式 GUI 手动拖拽体验实测（微基准已覆盖渲染并发路径，桌面窗口交互未直接人工键鼠操作）、`work/厦门室内-v3-pack` 完整 20k 步训练，以及当前 `Full(PPISP)` 较 `master` 尚余约 `1.21 dB`（`Diffuse` 约 `0.36 dB`）画质差距的进一步窄化。

---

## 26. 双主线深度审查与 Wave 0–2 综合优化回归（`GeosunSplat` + `GeosunPre`，2026-12-17）

- **审查范围与实施概要**：围绕“算子性能与数值稳定（前向→反向）”与“几何收敛与拓扑演化（损失/正则→梯度→致密化）”双主线完成端到端源码审查，并分三批落地 Wave 0–2 改动 + 双路独立 Code Review 收口修复：
  1. **Wave 0（P0 正确性与硬契约）**：修复 `geometry_losses.cu` / `raster_backward.cu` 防火墙商法则配对（保留耦合 `v_dc`/`v_dm2`，仅截断外部 value-only `v_dvo`/`v_med`/`v_nc`）、`prior_surface_depth` Transition 负号约定与 `free_space` 死区门控；`frame_prefetcher.cu` 2× 掩码降采样升级为 4-bit 分层规则；修复 `raster_forward_splitk_reduce_kernel` 跨 chunk `stop_chunk` 边界重放与 `T_peak_prefix` $O(C)$ 早停；修复 `--eval-only` 加载 `.ply`/`.sog` 误开 SB/未训 Skybox（`厦门室内-splat2-smoke/splats.ply` 评测由 `20.4452 -> 20.9828 dB`, **`+0.5376 dB`**）与 `sog_io.cu` `antialias=false`；预计算 `cam.max_theta`。
  2. **Wave 1（数值稳定、几何先验与续训一致性）**：相机空间 UT `project_cam0_point_rs`、鱼眼边缘 `alpha=0.05` 软夹紧、近距各向异性特征值独立夹紧（保短轴厚度防 `+inf`）、`ellipse_band_x_span` `_rn` 确定性；`mrnf_controller.cu` 严格单轴 Rank-1 分裂（$k_{\max}\ge 0.50$、$|dl|\le s_{\text{child}}$、单峰中心密度 $\ge e^{-0.5}$）与 `compute_active_aabb_kernel` `isfinite` 守卫；`grazing_surfel_prior.cu` 移除 `kMaxNbr=128` 截断改 27 邻格 FP64 移位 PCA + `free_mask`/原始 LAS 参考云初始化，SB 颜色衰减高 $\beta$ 豁免下限收紧至 `0.25`；`geometry_losses.cu` 边缘感知双线性深度采样、`physical_appearance_chain.cu` 动态 `z_ref_coord` 硬规范切片与 `Ignore/Sky` 过滤；`headless_runner.cpp` 续训恢复 `ckpt->config`（保留 CLI 覆盖与数据集模态门控）与 `cropbox`；`GeosunPre/src/geometry/supervision.cpp` 在 OOB/室内天空掩码清零后按保留像素重算 `min/max_distance_m` 与 `depth_u16`（全清零置 `0.0`）。
  3. **Wave 2 + Code Review 收口（算子占用率、热点融合、瞬态显存回收与 `inv_oma` 合并）**：
     - 前向 `SharedFwdSplat` 瘦身（`64/76/88 B`）+ `Carveout=100` + 全局快门 `o_g` 预计算 + `bg_rgb` 零拷贝 + `tile_sort_temp` 复用，`sm_120` 占用率由 `33.3%` 升至 **`62.5%`**（推理 `41.7% -> 75.0%`）；
     - 反向 `BackwardSmem<HasNormal, HasExtraDepth>` 特化（`rs_o_w[8][3]` + `__half` `pix_A_after`/`pix_T_final`、`8448 -> 7328/6048/5280 B`）、`MipFilter` 编译期特化、全局快门 `G_M += g_ml * gs_do` 循环外提，以及内循环 4 处 `__fdiv_rn(..., one_m_alpha)` 合并为单次 `inv_oma = __fdiv_rn(1.0f, one_m_alpha)` 乘法，`sm_120` 占用率 `<1,1,0>` `20.8% -> 25.0%`（`<1,0,0>` `29.2%`、`<0,0,0>` `33.3%`，全架构光栅核 `STACK=0`）；
     - `SkyboxSH::accumulate_grad` 零梯度 warp 早退、SB 衰减融合进 `JointAdamOptimizer` 寄存器、消除反向双 `atomicAdd` 改由 `post_step_density_update_kernel` 单次折叠 `frame_blend_weight`；
     - 回收 `JointAdamOptimizer`（`-100 B/splat`）、`GrazingSurfelPrior`（`-29 B/splat`，短接局部回退避免 OOM 边界重复分配）与 `MrnfController`（`-101 B/splat` `release_transient_scratch`）合计 **`~230 B/splat`** 常驻瞬态显存；`PhaseArena` 按 `chunk_bytes`（32 MiB）分段映射 VMM 并改为 `do_morton`（或 `morton=0` 时每 1000 步）`trim_excess(512 MB)`；`scene_policy.cpp` 校准为单调预留与 `600 B/splat` / `2560 MiB`。

- **构建、单测与实景回归对照（RTX 5070 Ti 16275 MB）**：
  - **单测与构建**：`GeosunSplat` `geosunsplat_tests` **`73/73`（100%）**、`windows-release` 0 警告且 `--version`/`--headless --help` 冒烟通过；`GeosunPre` Ninja Release `/W4` 0 新增警告、`CTest` **`2/2`（100%）**。
  - **`小场景`（`work/小场景-v3-pack`, 296 图 / `37` val / `19,093` 步）实景对照**（产物保留于 [work/小场景-splat2-wave02](../work/小场景-splat2-wave02)；注：`opt6` 运行于 `Anchored-MRNF v2` 敏感度统计合入前的 `8b838e299`，`wave02` 含 Anchored-MRNF v2 前景活跃像素保活）：

| 版本与输出目录 | 总耗时 / `[Perf]` 拆解（`iter=5000` / `iter=15000`） | 终态 Diffuse(PPISP) PSNR / SSIM / L1 | 终态 `Full(PPISP)` PSNR / SSIM | 终态 `PhotoAligned` | 终态 `active` / `op<0.01` / `op_mean` / `smax_max` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `master` 历史参考 (`小场景-lfs-b5-shared`, 20k) | `578.67 s` (`28.75 ms/it`, 显存 `6,639 MiB`) | `21.5189 dB` / `0.7534` / — | `23.8700 dB` / `0.7833` | `25.1655 dB` | `2,496,000` / — / — / — |
| `opt6` 基线 (`work/小场景-splat2-opt6`, 19,093) | `279.41 s` (`fwd 2.28/3.46`, `bwd 2.97/3.29`, `opt 0.77/0.70`) | `21.1631 dB` / `0.7413` / `0.0584` | `22.6596 dB` / `0.7673` | `21.6875 dB` | `2,510,703` / `2.3%` / `0.551` / `2.0648 m` |
| 审查前 (`work/小场景-splat2-wave02`, 19,093) | `348.86 s` (`fwd 1.59/2.46`, `bwd 4.66/4.60`, `opt 0.64/0.46`) | `21.5537 dB` / `0.7631` / `0.0558` | `23.0019 dB` / `0.7873` | `22.0913 dB` | `2,507,601` / `0.0%` / `0.715` / `1.1268 m` |
| **终版收口 (`work/小场景-splat2-wave02-postrev`, 19,093)** | **`338.42 s`**（**峰值显存 `5,230 MiB`**，`-21.2%` vs `master`；`fwd 1.57/2.64`，`bwd 4.44/4.37`，`opt 0.63/0.49`） | **`21.5352 dB` (`+0.37 dB`) / `0.7629` (`+0.022`) / `0.0558`** | **`22.9891 dB` (`+0.33 dB`) / `0.7870` (`+0.020`)** | **`22.0714 dB` (`+0.38 dB`)** | `2,507,651` / **`0.0%`** / **`0.715`** / **`1.0846 m` (`-47.5%`)** |

  - **独立 `--eval-only` 导出校验**（[work/小场景-splat2-wave02-postrev](../work/小场景-splat2-wave02-postrev)，37 留出视角，对比训练终态 `Raw PSNR = 19.0130 dB / SSIM = 0.7385`）：
    - `splats_with_background.ply`：**`19.0171 dB / SSIM 0.7385`**（与训练终态 `Raw` 严密对齐，差 `0.004 dB`）；
    - `splats_with_background.sog`：**`19.0099 dB / SSIM 0.7379`**（与 `.ply` 偏差仅 `0.007 dB`）；
    - 前景 `splats.ply`：`17.7034 dB / SSIM 0.7267` vs `splats.sog`：`17.7101 dB / SSIM 0.7262`。
  - **`厦门室内` 闭合室内 1,000 步冒烟与审查后 `inv_oma` 复测**（`work/厦门室内-v3-pack`, 878 图 / `110` val / `max_cap=3M`, `skybox=closed`）：
    - 审查前（[work/厦门室内-splat2-wave02-smoke](../work/厦门室内-splat2-wave02-smoke)）：`15.73 s`、`peak_vram = 4,803 MiB`、`iter 250/500 raster_bwd = 7.14 / 8.37 ms`、`Diffuse(PPISP) 21.4825 dB` (`SSIM 0.8036`)、`PhotoAligned 22.3248 dB`；
    - 审查收口含单次 `inv_oma` 优化后（[work/厦门室内-splat2-wave02-postrev](../work/厦门室内-splat2-wave02-postrev)）：**`15.14 s`**、`peak_vram = 4,806 MiB`、`iter 250/500 raster_bwd = 6.19 / 7.36 ms`（**反向核再降 `-12.1% ~ -13.3%`**）、`Diffuse(PPISP) 21.4845 dB` (`SSIM 0.8036`)、`Full(PPISP) 21.6481 dB`、`PhotoAligned 22.3244 dB`、`op<0.01 = 0.0%`、`smax_max = 0.6334 m`（`MRNF CropROI` 清理 `4,407` 盒外点）。
- **未验证项**：`GeosunPre` 的 S-3 深度重量化尚未重跑 `export` 实景校验；Wave 3（`GeosunPre` 预导出 `points3D.ply` 法线）尚未启动。

---

## 27. 新视角法线错乱与俯视掠射空洞根因修复（`GeosunSplat` Batch 1 + `GeosunPre` Batch 2，2026-12-17）

- **问题根因定位**（`work/小场景-v3-pack/output` 3D 几何取证）：
  1. 排除位姿/内参/卷帘快门问题（COLMAP 重投影 `0.642 / 0.743 px`、65 视角 LAS 地面正射锐利无重影、`GeosunPre` 监督法向误差 `0.11°–2.7°`）；
  2. **`GeosunSplat 2.0` 三处核心退化（Batch 1）**：① `GrazingSurfelPrior` 改为 per-splat 且所有权重稀释 `200×–300×`、`tau_n` 放大 `10×`、丢弃投影厚度 $\sigma_n$ 展平力矩，且用高斯自身歪斜法线算视角导致自锁 `is_grazing=false`；② MRNF `growth_exchange` 纯按像素色差敏感度 `sens_ema` 淘汰，在低纹理灰砖掠射走廊（$dc \approx 0$ 且 $T_{\text{fin}} \approx 0$）吞噬主表面高斯（`RedBox-Left` 密度跌至 `0.89× LAS`、`5 cm` 空网格 `18.0%`）；③ `GeometryLossRunner` 按整图 `W*H` 归一化而非有效前景像素数（鱼眼黑边稀释约 `0.6×`）。
  3. **`GeosunPre` 近景立面掩码缺陷（Batch 2）**：[src/geometry/supervision.cpp](../src/geometry/supervision.cpp) `FuseMogeSkyMask` 仅用原始稀疏 `las_depth` `3×3` 全满连续 + `Erode(5×5)` 判定地平线以上实心区，导致近景垂直白墙因单像素 LAS 投影空隙被放大成 `7×7` 洞、`42.4%` 像素误降级为 `192 (Transition)`。
- **改动概要与单测**：
  - **Batch 1 (`GeosunSplat`)**：[grazing_surfel_prior.{hpp,cu}](../../GeosunSplat/src/engine/losses/grazing_surfel_prior.cu) 重建 `0.25 m` FP64 平面 LAS 体素哈希表 + 真法线 `update_observability` + `2×2×2` 动态查询 + 完整 4 项物理正则（$\sigma_n$ 展平力矩、切向覆盖下限 $b_\perp \ge r_{\text{cov}}$ 及隐式求导防大长宽比 FP32 抵消、透明度下限、`20 mm` 贴面约束，且非裁剪盒场景下屏蔽可靠 LAS 墙面免受 `sky_nullspace_reg` 误压透明）；[mrnf_controller.{hpp,cu}](../../GeosunSplat/src/engine/density/mrnf_controller.cu) 增加前景 `area_ema_`（优先 `transition_total_weight_accum`）并将置换键改为同量纲 `peak_blend * sqrt(min(mean_area, 2.0)) + sqrt(mean_sens)`（`k_views ∈ [1,4]`、`need >= 1.0`）；[geometry_losses.{hpp,cu}](../../GeosunSplat/src/engine/losses/geometry_losses.cu) 接入 `photo_loss_.valid_count_dev()` 有效前景归一化。`windows-release`/`windows-headless`/`windows-delivery`/`build-tests` 全零警告，CTest **`109/109`（100%，含 7 项新增 TDD/Review 回归单测）**。
  - **Batch 2 (`GeosunPre`)**：[src/geometry/supervision.{h,cpp}](../src/geometry/supervision.cpp) 抽出 `BuildLasSolidGrid`（`MogeSkyFusionVersion = 3`），在保留既有 `las_eroded` 基础上，叠加对齐 `metric_depth`（`3×3` 平滑 + `3×3` 腐蚀）且在物理半径 `4.5 cm`（`[2, 8]` 监督格）不含中心行列的严格不相交四象限均被深度一致 LAS 命中包围（每象限 `>= min_q`、`r<=3` 时 `1`、`r>=4` 时 `max(2, r^2/16)`，且总填充率 `>= 20%`）的近景实心面桥接，同时严格隔离玻璃窗、细线、树冠与无 LAS 远景；同步更新 [docs/supervision.md](supervision.md)、[docs/output.md](output.md)、[docs/cache.md](cache.md) 与 `Supervision_LasSolidBridgesCloseWallsGuardsGlassAndFoliage` 单测。Ninja Release `/W4` 0 新增警告，`CTest` **`2/2`（100%）**；复用 `work/小场景` 导出至 [work/小场景-v3-pack-wallfix](../work/小场景-v3-pack-wallfix)（`53.9 s`，`Solid` `79.24% -> 93.78%`）与审查收口版 [work/小场景-v3-pack-wallfix-rev](../work/小场景-v3-pack-wallfix-rev)（`53.6 s`，`geosunpre check` `passed: true`，`ver=3`，`Solid = 93.33%` / `Transition = 6.67%`，收紧玻璃/细线边界 `0.45%` 同时保留白墙桥接；下游 `GeosunSplat` 1,000 步冒烟 [work/小场景-v3-pack-wallfix-rev-smoke](../work/小场景-v3-pack-wallfix-rev-smoke) `15.87 s` 零警告通过）。
- **实景全流程对照（`小场景`，19,093 步，RTX 5070 Ti，统一在原始 `v3-pack` 37 留出视角掩码下评测）**：

| 版本与输出目录 | 用时 / `sb_amp` | `RedBox-Left` 俯视 `a<0.95` / `a<0.50` / 法线 med | `FG_Floor` / `Mid_Floor` 俯视 `a<0.95` | `WhiteWall(5cm)` 法线 `med/p90` | Eval `Full` / `Diffuse` PSNR / `LPIPS` | Eval `Alpha` / `Depth MAE` / `AbsRel` / `FloaterGap` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| 修复前基线 (`work/小场景-v3-pack/output`) | `445 s` / `0.0898` | `26.45%` / `0.31%` / `35.1°` | `2.93%` / `7.02%` | `26.3° / 59.7°` | `22.714` / `21.226 dB` / `0.3951` | `0.9943` / `0.1281 m` / `0.0430` / `0.0358 m` |
| Batch 1 (`work/小场景-v3-pack-geomfix2`) | **`402.6 s`** / **`0.0750`** | `0.85%` / **`0.00%`** / `13.0°` | `1.29%` / `5.86%` | `20.5° / 40.4°` | **`22.715`** / `21.133 dB` / **`0.3869`** | `0.9938` / `0.1242 m` / **`0.0411`** / `0.0314 m` |
| **Batch 1+2 (`work/小场景-v3-pack-wallfix-splat`)** | `413.8 s` / `0.0751` | **`0.66%`** / **`0.00%`** / **`12.8°`** | **`1.03%`** / **`3.80%`** | **`19.7° / 40.0°`** | `22.659` / `21.079 dB` / `0.3872` | **`0.9944`** / **`0.1240 m`** / **`0.0411`** / **`0.0311 m`** |

- **室内回归（`work/厦门室内-v3-pack` 1,000 步 -> [work/厦门室内-v3-pack-geomfix2-smoke](../work/厦门室内-v3-pack-geomfix2-smoke)）**：`Diffuse PSNR` `21.4845 -> 21.5617 dB`（`+0.077 dB`），`Full PSNR` `21.6481 -> 21.7369 dB`（`+0.089 dB`），`PhotoAligned` `22.3244 -> 22.3751 dB`，无穿墙/反射退化。
- **未验证项**：尚未跑 `厦门室内-v3-pack` 完整步数训练，亦未在其他大场景（如 `展厅`/`电力`）复跑 Batch 2 导出与下游训练。

---

## 28. `小场景` 庭院地砖双层重影根因修复（`RigLink` 杠杆臂 + 离群重锚/LAS 平面中心 + 卷帘迭代轨迹合并，2026-12-18）

- **问题现象与四重根因定位**（`work/小场景-v3-pack-wallfix/output` 红框灰砖庭院与 `00090-L` 区域）：
  1. **上游全局快门 SfM 悬臂漂移引发轨迹断裂**：`85L..93L` 在全局快门 SfM 期间局部漂移最高 `-10.1 cm Z / 1.27°`，超过 `CompleteTracks` 4.5 px 阈值，导致 `93L ↔ 94L` 共享三维点跌至 `0`、`85L..93L ↔ 85R..93R` 同帧共享点全部为 `0`（分裂成两套独立三维点）；
  2. **`RigLink` 世界原点杠杆臂耦合缺陷**（[src/sfm/optimization.cpp](../src/sfm/optimization.cpp)）：原残差 `t_R - R_ext t_L_tilde - t_ext` 展开含 `-(R_R - R_ext R_L_tilde) C_R`，在 `||C_R|| ≈ 15–17 m` 时仅需 `0.06°` 旋转差即可凭空制造 `18 mm` 虚假平移残差，令 Ceres 将 `90L`/`93L` 真实 `18.6–24.0 mm` 位姿误差抵消至 `< 5 mm` 残差，未能拉回偏移帧；
  3. **`ReanchorRigOutliers` 半截重锚与 `training_planes` 漂移中心覆写**（[src/sfm/shutter.cpp](../src/sfm/shutter.cpp)）：`ReanchorRigOutliers` 对位置离群帧在 `err_rot <= 1.5°` 时保留了漂移旋转（`0.94°–1.27°`）；同时 `CorrectRollingShutter` 将 `inputs.training_planes.back().center` 覆写为 `aligned.bin` 中已漂移 `-29..-54 mm` 的视觉点坐标，在 `CorrectAlongAxis` BA 中把重锚后的 `86L..93L` 重新拉低；
  4. **`shutter` 阶段缺少卷帘轨迹合并**：卷帘与刚性 Rig 对齐合拢全局快门漂移后，从未在卷帘投影模型下统一已分裂的重复三维点，导致两套地砖点云并存并在 3DGS 训练中烤出双层伸缩缝与双层砖缝（`93L vs 94L` 地砖正射错位 `3.79 cm`、`90L vs 94L` `3.60 cm`、`86R vs 86L` `2.86 cm`）。
- **无补丁根治改动与单测**（`GeosunPre`，`0` `/W4` 新增警告，CTest **`2/2`（`geosunpre_unit_tests 50/50` + `geosun_sdk_unit_tests`）**）：
  1. [src/sfm/optimization.cpp](../src/sfm/optimization.cpp)：将 `RigLink::operator()` 与 `RigExtrinsic` 统一重构为严格 `SE(3)` 世界原点平移不变的相机中心基线残差 `R_R (c_L_tilde - c_R) - t_ext`（`c_L_tilde = ΔR_w^T (c_L - Δt_w)`），同步统一 [src/sfm/shutter.cpp](../src/sfm/shutter.cpp) `PredictCompanionPose`；
  2. [src/sfm/shutter.cpp](../src/sfm/shutter.cpp)：`ReanchorRigOutliers` 改为全 6 自由度重锚；移除 `inputs.training_planes` 漂移点中心覆写，并在 `CorrectAlongAxis` 发生重锚时基于重锚后点云重新关联训练集真实 LAS 平面（保持留出集隔离）；
  3. [src/sfm/shutter_internal.h](../src/sfm/shutter_internal.h) / [src/sfm/shutter.cpp](../src/sfm/shutter.cpp)：新增确定性 `MergeShutterTracks`（扫描 `cache/matches.bin`、9.0 px 卷帘交叉重投影预筛、无图像冲突并查集聚类、`RefineShutterPoint` 并行重拟合与全观测正深度 + 4.5 px 严格校验），在 `PolishAcceptedShutter` 中构建 `MergeShutterTracks ↔ Polish BA` 迭代不动点循环（最多 6 轮、追加轮 `< 16` 点早停，统计写入 `polish.track_merge`）；
  4. [tests/unit_tests.cpp](../tests/unit_tests.cpp)：新增 `RigLink_WorldOriginTranslationInvariance`（原点 vs `+(120,-250,45) m` 下异步 Rig + `-25 mm` 悬臂扰动与 `0.20°` 旋转抖动验证 `< 1e-5 m` 严格平移不变性与 `< 3 mm` 恢复）与 `Shutter_MergeSplitTracksRespectsConflictAndReprojGate`（覆盖合法合并、`PreGatePx`/`VerifyGatePx` 门控、图像冲突拒绝、`workers=0` 夹紧与确定性及缺失归档抛错），并同步更新 [docs/reconstruction.md](reconstruction.md)。
  5. **独立 Code Review 收口加固**：`ReanchorRigOutliers` 同步刷新受影响点 `p.error`（非正深度置 `INFINITY`）并在 `ScreenAlongAxis`/`CorrectAlongAxis` 同步旋转重锚帧 `motion.velocity`；`GlobalRigFallback` 重锚后同样重关联真实 LAS 平面；`MergeShutterTracks` 缺失 `cache/matches.bin` 明确抛错、`PolishAcceptedShutter` 复用单次 `MatchArchiveIndex` 并按文件偏移顺序读盘、早停同步裁剪 `all_tracks` 计数；`StructuralChecks` 单图 `per_image_stability` 以 `min(source_p90, full_p90)` 托底（避免 `00092-L`/`00093-L` 断轨 2-view 虚低原值 `1.896/1.927 px` 在缝合回归正常多视图误差 `2.197/2.260 px` 时误拒 `polish`）。收口版在 [work/小场景-rigfix-rev2.work](../work/小场景-rigfix-rev2.work) 复核通过（`shutter` `46.25 s`，`polish.used=true`，`4,054` 点合并，`val_after 0.8645/2.4108 px`，`plane_after 3.58/14.16 mm` / 重关联 `3.49/13.12 mm`）。
- **实景验证对照**：
  - **`小场景` 几何与正射地砖对齐**（复用 `work/小场景` 前置缓存运行 `shutter -> cleanup -> export` + `check`，产物留存于 [work/小场景-rigfix-final](../work/小场景-rigfix-final)，`geosunpre check` `passed: true`，`296/296` 注册，`115,987` 点，`414,908` 观测；`shutter` `47.90 s`、6 轮轨迹合并收敛 `3503 -> 301 -> 159 -> 62 -> 21 -> 7` 合计合并 `4,053` 重复点）：
    - 轨迹缝合：`93L ↔ 94L` 共享三维点 `0 -> 96`；`85L..93L ↔ 85R..93R` 同帧共享点 `[0×9] -> [44, 49, 37, 34, 29, 27, 25, 28, 13]`；
    - 庭院精确卷帘正射地砖互相关错位（20 cm 局部 LAS 高程面，基线 `work/小场景-v3-pack-wallfix` vs `work/小场景-rigfix-final`）：`93L vs 94L` `3.79 -> 0.18 cm`（**-95.3%**）、`90L vs 94L` `3.60 -> 0.39 cm`（**-89.2%**）、`90L vs 130L`（反向通次）`2.86 -> 0.72 cm`（**-74.8%**）、`86L vs 130L` `4.68 -> 0.41 cm`（**-91.2%**）、`87L vs 130L` `2.53 -> 0.02 cm`（**-99.2%**）、`85R vs 90L` `2.84 -> 0.10 cm`（**-96.5%**）、同帧 `86R vs 86L` `2.86 -> 0.40 cm`、`87R vs 87L` `2.92 -> 0.29 cm`；
    - 留出验证与平面拟合：`val_after` `0.8747 / 2.4114 -> 0.8646 / 2.4105 px`，`plane_after` `3.67 / 14.03 -> 3.57 / 14.16 mm`；全场景 8×8 网格系统畸变残差中位仅 `0.087 px (L) / 0.137 px (R)`，单图均值平移中位 `0.022 px`（最大 `0.075 px`）。
  - **下游 `GeosunSplat` 全量 19,093 步实训与视觉验证**（[work/小场景-rigfix-final/output](../work/小场景-rigfix-final/output)，RTX 5070 Ti，默认 `scene_policy`，37 留出视角）：

| 对比项 | 耗时 / 活跃高斯 | `Full(PPISP)` PSNR / SSIM | `Diffuse(PPISP)` PSNR / SSIM / L1 | `PhotoAligned` / `LPIPS` / `DISTS` | `Depth` MAE / AbsRel / RMSE / FloaterGap | 庭院关键留出视角 (`00087-R` / `00095-R` / `00090-L`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| 基线 (`work/小场景-v3-pack-wallfix-splat`) | `413.8 s` / `2,510,077` | `22.6585 dB` / `0.7776` | `21.0790 dB` / `0.7483` / `0.0588` | `21.6352 dB` / `0.3872` / `0.1456` | `0.1374 m` / `0.0410` / `0.5631 m` / `0.0370 m` | `23.60 dB (0.792)` / `21.29 dB (0.763)` / `19.41 dB (0.703)` |
| **修复后 (`work/小场景-rigfix-final/output`)** | **`397.7 s`** / `2,509,445` | **`22.7732 dB (+0.115)` / `0.7817`** | **`21.1603 dB (+0.081)` / `0.7525` / `0.0585`** | **`21.7374 dB (+0.102)` / `0.3840` / `0.1427`** | **`0.1349 m` / `0.0396` / `0.5573 m` / `0.0361 m`** | **`24.38 dB (+0.78, 0.811)` / `21.64 dB (+0.36, 0.784)` / `19.51 dB (+0.10, 0.717)`** |

  - 同视角透视与正射俯视 3DGS PLY 渲染目检确认：红框内双层伸缩缝与双层地砖网格已完全消除，恢复为清晰单层锐利砖缝。
  - **跨场景回归（`厦门室内`，878 图同步 Rig，列读出，38 幅离群重锚 + `rig_rescue 10/10`，产物留存于 [work/厦门室内-rigfix.work](../work/厦门室内-rigfix.work)）**：`shutter`（`214.76 s`，4 轮合并 `3312 -> 202 -> 33 -> 13` 合计 `3,560` 重复点）与 `cleanup`（`17.01 s`）均验收通过；`polish.used` 由 `false`（基线未通过）转为 **`true`**，`plane_after` 由 `15.10 / 54.58 mm` 降至 **`11.07 / 47.06 mm`**，`val_after` `1.2410 / 3.4809 -> 1.2394 / 3.4776 px`，同步 Rig 位置误差 `p99 15.42 -> 12.12 mm`、`max 22.93 -> 17.22 mm`，L/R 读出时间差 `2.9 µs -> 0.15 µs`。
- **关于下游“标定矫正”（`calibration_correction`）调研结论**：
  - `GeosunSplat 2.0` 有意移除了旧版 LFS 的逐图 `9×9` 2D 三次样条像素级形变场（162 DoF/图，`train_config.def:3`）。经本轮 `GeosunPre` 物理建模与优化修复后，`小场景` 镜头系统畸变残差仅 `0.09–0.14 px`、单图均值漂移 `0.022 px`，已无系统标定误差可供 2D 橡皮筋形变场修补；且对周期性砖缝 `3.5–4.0 cm`（12–15 px）错位，局部线性化 2D 形变场易落入局部极小并破坏 3D 极线与 LAS 深度/法向监督一致性。结论：**不建议重新引入 2D `9×9` 像素级形变场**；若后续面向非刚性 SLAM/LAS 局部块偏移（如大跨度无闭环室内）或无 IMU 手持场景确有微调需求，应优先在下游引入**强正则、小界限、零均值约束的 6-DoF `SE(3)` 位姿微调**而非 2D 网格形变。
- **未验证项**：尚未对 `展厅`、`电力`、`树林` 重跑 `shutter` 回归，亦未重跑 `小场景` 从 `prepare` 起始的全量零缓存重建与 `gs_pre.exe` 交付包冒烟校验。

---

## 29. 全 10 场景 2.0 实景预处理基线审查、`DetectFixedRigOccluders` 8× Sobel 单位尺度修复与 SfM 停滞导航门限诊断（2026-12-18）

- **全 10 场景基线审查摘要（`v2` `940640c`，RTX 5070 Ti，输出留存于 `output/<场景>`，总计 `35.62 GB`）**：
  - `室内`、`小场景`、`篮球场`、`厦门室外`、`展厅`、`树林`、`电力`、`涵洞`、`厦门室内`、`古建筑原始数据` 全部 10 场景完成端到端 9 阶段预处理并通过 `geosunpre check`（`passed: true`）；`9/10` 场景 100% 全注册（`6,567 / 6,785` 帧，`rig_rescue 15/15`），`10/10` 通过卷帘快门校正与 `polish`（累计合并 `60,541` 重复点，L/R 读出差 `0.0001–0.0179 ms`），`supervision.pack` 抽检 `281,370,063` 法向像素 `0` 翻转、`0` 无效深度（`< 1311`）。
  - 审查识别出两类问题并做根因取证与零补丁取舍：
    1. **真正算法尺度漏洞 — `DetectFixedRigOccluders` 未除 3×3 Sobel 核权重和 `8.0`**（[src/geometry/static_masks_detectors.cpp](../src/geometry/static_masks_detectors.cpp)）：`Sobel3x3F32` 输出未归一化 3×3 卷积（斜率 1 → 幅值 8，光度深度/轨迹梯度门限沿用原口径故保持全局不变），而 `DetectFixedRigOccluders` 直接将未除 `8` 的幅值与按单位像素尺度设定的 `RigMinGradNorm = 0.028` / `RigCohEps = 0.03` 比较，导致有效梯度下限缩至 `0.0035`/px（不足 1 个灰度级），把 `室内` 顶部暗天花板平滑亮度渐变误判为固定自遮挡（`L 2.86% / R 7.96%`，`72.9M px`）并在 `厦门室内` / `电力 R` 边缘产生微弱误掩。
    2. **上游 SLAM/LAS 故障（明确拒绝打场景补丁）— `涵洞` `614/832` 部分注册与 4.23% 洞口天空**：顶视切片证实源 `涵洞.las` 在 `00332..00335` 隧道段存在 `0.7–1.0 m` 双层错位鬼影墙、`POS_ENH` 速度突跳；严格维持 `NavigationGate = 0.25 m` 与 `SkySceneMinImageShare = 0.05` 不放宽，仅补充停滞期只读可观测性诊断，使同类上游 POS/SLAM 跳变一目了然。

- **实施改动与单测**：
  1. [src/geometry/static_masks_internal.h](../src/geometry/static_masks_internal.h)、[src/geometry/static_masks_detectors.cpp](../src/geometry/static_masks_detectors.cpp)、[src/geometry/static_masks.cpp](../src/geometry/static_masks.cpp)：在 `DetectFixedRigOccluders` 内将 `1/8` 折叠入 `inv_n = 1.0f / (8.0f * float(selected.size()))`，校准单位梯度尺度阈值 `RigMinGradNorm = 0.025f`、`RigCohEps = 0.012f`（`RigMinGradCoh = 0.62f` 不变），并在 `StaticMaskRules()` 显式导出 `rig_coh_eps` 以触发缓存与请求身份刷新；不修改全局 `Sobel3x3F32`。
  2. [src/sfm/sfm_internal.h](../src/sfm/sfm_internal.h)、[src/sfm/reconstruction.cpp](../src/sfm/reconstruction.cpp)：抽出只读 `EstimateImagePose`（`Register` 复用以保证注册决策与 IMU 计数逐比特一致）与 `DiagnoseStallNavigationGate`（为 `SolvePnPKnownRotation` 增加可选 `out_inliers`/`out_cells` 输出），仅在 SfM 停滞时对 `>= 24` 对应边界未注册帧执行无导航门限只读视觉复核，在 `cache/sfm.json` 写入 `stall_diagnostics`（含 `frontier_candidates`、`navigation_gate_rejected_images`、`navigation_gate_error_m.{min,median,p90,max}` 及 `rejected_samples`）并在存在门限拦截时输出摘要日志；正常全注册零额外开销。
  3. 同步更新 [docs/output.md](output.md)、[docs/cache.md](cache.md)、[docs/reconstruction.md](reconstruction.md)，并于 [tests/unit_tests.cpp](../tests/unit_tests.cpp) 新增 `StaticMasks_RigOccluderUnitSobelScale` 与 `Sfm_StallDiagnosticsNavigationGate`；Ninja Release `/W4` 零新增警告，`CTest` **`2/2`（`geosunpre_unit_tests 52/52` + `geosun_sdk_unit_tests`）** 全通过。

- **3 场景全流程实景验证对照（产物保留于 `work/`，原 `output/` 只读未改动，全部通过 `geosunpre check`）**：

| 场景与对比目录 | 注册数 | `rig_occluder.mask_share` (`L / R`) | `rig` 屏蔽像素 | `Pack Solid%` / `PLY` 重着色率 | `SfM stall_diagnostics` | 核验结论 |
| --- | :---: | :---: | :---: | :---: | --- | --- |
| **`室内`** 基线 (`output/室内`) -> 修复 (`work/室内-rigsobel`) | `276/276` -> `276/276` | `[2.86%, 7.96%]` -> **`[0.00%, 0.00%]`** | `72.91M` -> **`0`** | `69.85% -> 73.91%` / `83.02% -> 84.30%` | `stalled=false`, `nav_rej=0` | 拼图目检确认顶部吊顶、风口与灯带 100% 恢复实心及深度/法向监督，0 告警 |
| **`电力`** 基线 (`output/电力`) -> 修复 (`work/电力-rigsobel`) | `740/740` -> `740/740` | `[4.86%, 0.74%]` -> **`[4.50%, 0.00%]`** | `72.43M` -> **`64.89M`** | `36.22% -> 36.33%` / `89.82% -> 89.84%` | `stalled=true (2, rig_rescue 2/2)`, `nav_rej=0` | 拼图目检确认 L 镜头 UGREEN USB 插头/线缆精准掩蔽，R 镜头 0.74% 误掩清零，SfM 2 漏帧无导航误报 |
| **`涵洞`** 基线 (`output/涵洞`) -> 修复 (`work/涵洞-navdiag`) | **`614/832` -> `614/832`** | `[0.00%, 0.00%]` -> `[0.00%, 0.00%]` | `0` -> `0` | 相同（`468.94M` 有效深度像素） | **`47/75` 边界帧被 `NavigationGate` 拦截**，`nav_err` `min=0.403 / med=1.927 / max=1.958 m` | 注册边界零放宽，精准定位 `00334 (0.403 m) -> 00336 (0.719 m) -> 回程 00364..00386 (1.92–1.96 m)` 上游 SLAM 跳变 |

- **未验证项**：其余 7 场景（含 `厦门室内`、`小场景`）仅完成 20 镜头离线仿真校验（`sim_rig_20cam.py`），未重跑全流程；尚未对 `work/室内-rigsobel` 交付下游 `GeosunSplat` 训练对比，亦未编译运行 `GEOSUN_DELIVERY_MODE=1` 交付态二进制。

---

## 30. 监督深度跨面耦合、LAS 缺失穿洞拦截与清理前视觉 SfM 漂移仲裁（`las_sfm_coupled_bilateral_v3`，2026-12-18）

- **问题根因与设计目标**（仅修复 `GeosunPre` 上游监督缺陷，不改原始 `points3D.ply`、不改 `SceneBundle v3` / `supervision.pack` 二进制格式、不改下游 `GeosunSplat`）：
  1. **`展厅` 前台弧面 LAS 缺失区凹陷**：① 原 `ComputeLasDepthConfidence` 对法向夹角 `>= 60°`（`cos < 0.50`）残留 `0.15` 保底置信度，导致透过前台 LAS 空洞漏射到后方地板/墙体的背景回波仍拖凹前景监督；② 原 `EncodeMogeSsiMaps` 逐子图独立拟合仿射参数 `(a_f, b_f)`，无重叠连续约束，空洞接缝处相邻子图偏移差高达 `48 cm`；③ 原 `CleanLasDepth` 仅局部 `5×5` 最小过滤，无法拦截与前景法向近似平行的背墙/底座大块穿透。
  2. **`厦门室内` 非刚性漂移 LAS 导致双层墙/浮字撕裂**：大厅 `ORIGIN` 墙等区域原始 LAS 相对多视角视觉 SfM 存在 `15–18 cm` 局部非刚性漂移，而 `cleanup` 阶段按 `> 10 cm` 剔除了漂移区视觉点，导出阶段仅凭 `cleaned.bin` 与漂移 LAS 校准 MoGe-2，将 `91.7%` 墙面监督锁死在漂移 LAS 平面，与 RGB 光度视差（视觉 SfM 平面）正面冲突。
- **核心算法改动与独立审查收口**（`v2` 提交 `f10195a..8c7601b`）：
  1. **多面重叠耦合仿射对齐与孤立分量弃权**（[src/geometry/monocular.cpp](../src/geometry/monocular.cpp) `FitFacesCoupled`）：联合 `2F×2F` Cauchy IRLS（`Eigen::LDLT`）同时求解各子图 `(a_f, b_f)` 并施加相邻子图重叠区软连续耦合项，支持跨重叠连通分量汇集 `>= 32` 个米制锚点（含单面 `< 32` 的弱锚定子图）；仅当整个连通分量米制锚点 `< 32` 时弃权，并严格同步将 `depth_u16` 与 `normal_oct16`/`normal_rgb` 置 `0`（遵守 `has_normal => has_depth` 交付包契约）。
  2. **无保底法向置信度与四轴对向夹逼穿洞拦截**（[src/geometry/monocular.cpp](../src/geometry/monocular.cpp) `ComputeLasDepthConfidence` / `RejectLasHolePenetration` / `FuseLasNormals`）：法向夹角 `>= 60°` 直接归零（取消 `0.15` 保底）；在 MoGe 自身连续表面边上沿 `L↔R`、`U↔D`、`TL↔BR`、`TR↔BL` 四轴执行有界深度感知单向传播（`step = 0.25/max(w,h) + 0.35*|Δlog d_moge|`、步数上限 `max(48, max(w,h)/8)`、相干前景边缘种子重置 `step_cnt = 0`）并取同轴对向最大值、四轴最小值构成夹逼包络 `r_env`，精准拦截空洞内平行背墙穿透（`r > thr && r - r_env > thr`，`thr = max(0.09, 0.06/d)`），同时在数学上规避单调远景压缩（实测初版无界 `min`-DP 在 `展厅` 远室误杀 `10–21%` 引发 `-2.3 m` 塌陷，改四轴夹逼后完全消除）；`FuseLasNormals` 补齐 `las_conf >= 0.10` 门控。
  3. **清理前同半球视觉 SfM 深度锚点与直视三维双边漂移仲裁**（[src/geometry/supervision.cpp](../src/geometry/supervision.cpp) `BuildVisualSfmDepthAnchors`、[src/geometry/monocular.cpp](../src/geometry/monocular.cpp) `SuppressDriftedLas`、[src/export/bundle_export.cpp](../src/export/bundle_export.cpp)）：在 `cleanup.used == true` 时读取清理前 `work/cache/<cleanup.source_model>.bin` 并按值移入 `ExportSupervision`、提取完毕立即 `reset()` 释放峰值内存；按纯视觉指标筛选三角化点并区分本帧直视（`is_direct = 1`）与近距共视（`<= 1.5 m`、`>= 20` 共享轨迹），结合同观测半球约束（`cos >= 0.50`）、KB8 半视场折返防护、精确卷帘投影与 worker 池化稀疏 `5×5` z-buffer 生成锚点；`SuppressDriftedLas` 仅使用无遮挡直视锚点在 `(x, y, log d_moge)` 空间估计相干漂移场（`s_ct 0.75..2.0`、`coh 0.72..0.88`、`4..8 cm` 门限与 `|δ| <= 0.35` 玻璃豁免），双边细化中按 `1 - las_conf` 缩放 SfM 单元权并过滤健康前景 LAS 背后的遮挡共视 SfM 点（初版 `3.0 m` 共视与无条件 `16×` 权曾在 `展厅` 误抑 `2.9%` 像素并拉偏白柱 `+50 cm`，加固后 `drift_sup` 降 `37×` 至 `0.08%`、白柱误差归零）；对齐标识升级为 `depth_alignment = "las_sfm_coupled_bilateral_v3"`（交付态 `p_align_v3`）。
  4. **构建、单测与交付审计**：Ninja Release `/W4` 0 新增警告，`CTest` **`2/2`（100%，含跨面耦合/弃权 pack 契约/长壁 `step_cnt` 重置/四轴穿洞/远景压缩/SfM 漂移仲裁/薄墙背侧拦截等新增 TDD 回归单测）**；`build.ps1 -Delivery` 编译 `gs_pre.exe` 与 `geosun_sdk.dll` 0 新增警告，二进制字符串审计 `las_sfm_coupled_bilateral` / `las_face_bilateral` / `moge2` / `MoGe-2` / `visual SfM` / `pre-cleanup` 全部 `0` 命中；同步更新 [docs/supervision.md](supervision.md) 与 [docs/output.md](output.md)。

- **双实景端到端预处理与下游 `GeosunSplat` 零改动试训对照**（RTX 5070 Ti，`output/` 基线只读未改动，实验产物均留存于 `work/`；注：两场景均基于提交 `93d07c6` 导出并在 `8c7601b` 完成审查收口，两场景 `unanchored_abstained = 0`）：
  1. **`GeosunPre` 监督导出对比（均通过 `geosunpre check` `passed: true`）**：

| 场景与对比目录 | `depth_alignment` | `las_med_err` (`p50 / p90`) | `face_overlap` `p50` | `pen_rej` | `drift_sup` | `sfm_anchors` (`耗时`) | 关键几何对比 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **`展厅`** 基线 ([output/展厅](../output/展厅)) | `las_face_bilateral_v2` | `1.34 / 2.52 cm` | — | `0` | `0` | `0` | Top-18 前台视角 `hole_dx med = +3.74 cm`（`>6 cm` `6/18`），`cam 491` `f4/f5` 偏移差 `48 cm` |
| **`展厅` 修复** ([work/展厅-supfix2](../work/展厅-supfix2)) | `las_sfm_coupled_bilateral_v3` | **`1.13 / 2.21 cm`** | `3.49%` | `7.34M` (`1.80%`) | `0.32M` (`0.08%`) | `2.11M` (`0.36 s`) | Top-18 `hole_dx med = +3.01 cm`（`>6 cm` `4/18`），`cam 491` 偏移差缩至 `26 cm`，全图稳定度 `0.28 cm` |
| **`厦门室内`** 基线 ([output/厦门室内](../output/厦门室内)) | `las_face_bilateral_v2` | `0.97 / 1.82 cm` | — | `0` | `0` | `0` | `ORIGIN` 墙全 65 视角 `SupDepth` `91.7%` 锁在 LAS（仅 `0.8%` 在视觉 SfM 面）；旧版 `rig_occluder` 误掩 `43.4M` 边缘像素 |
| **`厦门室内` 修复** ([work/厦门室内-supfix](../work/厦门室内-supfix)) | `las_sfm_coupled_bilateral_v3` | **`0.82 / 1.55 cm`** | `2.90%` | `2.91M` (`0.45%`) | `4.56M` (`0.71%`) | `2.29M` (`0.46 s`) | `ORIGIN` 墙 `SupDepth` 视觉 SfM 面占比 `0.8% -> 38.6%`（**`48×`**，`uid=864` `+1.7 -> +13.2 cm`、`id=33` `+17.1 cm`）；无漂移西侧 `uid=200/500` `drift_sup = 0` |

  2. **下游 `GeosunSplat` 默认参数试训对比**：

| 场景与训练输出目录 | 步数 / 评测视角 | `Full(PPISP)` PSNR / SSIM | `Diffuse(PPISP)` PSNR / SSIM | `LPIPS` / `DISTS` | `Hole<0.95` / `Depth AbsRel` / `FloaterGap` | 目标缺陷局部 3DGS 几何指标 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| **`展厅`** 基线 ([output/展厅/output](../output/展厅/output)) | `28,806` / `588 (all)` | `25.8657 dB` / `0.8615` | `24.5233 dB` / `0.8472` | `0.3293` / `0.1165` | `2.21%` / `0.0863` / `0.0184 m` | 前台中心空洞带 `Y∈[13.8,14.0)` `>6 cm` 占 `8.7%`（`p90 +5.84 cm`）；`128` 个精确 LAS 空格网 `p90 +3.27 cm` / `max +6.29 cm` |
| **`展厅` 修复** ([work/展厅-supfix2/output](../work/展厅-supfix2/output)) | `31,227` / `588 (all)` | **`25.9685 dB (+0.103)` / `0.8629`** | **`24.6014 dB (+0.078)` / `0.8483`** | **`0.3277` / `0.1156`** | **`1.79%` / `0.0819` / `0.0172 m`** | 同中心带 `>6 cm` 降至 **`2.0%`（`-4.3×`**，`p90 +4.37 cm`）；`128` 空格网 **`p90 +2.76 cm` / `max +4.76 cm`**；完好侧翼稳定 |
| **`厦门室内`** 基线 ([output/厦门室内/output](../output/厦门室内/output)) | `36,654` / `110 (val)` | `24.5640 dB` / `0.8634`（旧掩码） | `23.7093 dB` / `0.8549`（旧掩码） | `0.4277` / `0.1536` | `0.60%` / `0.1251` / `0.0152 m` | `ORIGIN` 墙 3DGS 视觉面占比 `13.5%`（不透明度占比 `6.7%`），`[+4,+8)cm` LAS 峰 `43.8%`；无漂移西北参考墙 `p50 +9.5 cm, w=7.5 cm` |
| **`厦门室内` 修复** ([work/厦门室内-supfix/output](../work/厦门室内-supfix/output)) | `36,654` / `110 (val)` | `24.3184 dB` / `0.8627`（含恢复的 `43.4M` 边缘像素） | `23.5092 dB` / `0.8542`（新全量掩码） | `0.4284` / `0.1540` | **`0.55%`** / `0.1311` / **`0.0149 m`** | `ORIGIN` 墙 3DGS 视觉面占比升至 **`26.4%`**（不透明度占比 **`17.2%`, `2.6×`**），`[+4,+8)cm` LAS 峰降至 `29.9%`；西北参考墙 **`p50 +9.4 cm, w=7.7 cm`**（零退化） |

- **实证结论与边界说明**：
  1. **`展厅`（同掩码、同 `1,983,364` PLY 点纯监督对比）**：所有全局画质与几何指标同步提升，前台弧面严重凹陷（`>6 cm`）削减 `4.3×`；由于白色弧面本身近乎无纹理且原始 `points3D.ply` 在 `224/352` 格网内完全无初始点，残余约 `1.5–2.5 cm` 浅弧度属无初始点大跨度低纹理面的固有下限。
  2. **`厦门室内`（含 §29 恢复 `43.4M` 误掩边缘像素及重跑 SfM `2.05 mm` 相机位姿差）**：观测到 `ORIGIN` 特征的视角（如 `id=27..33`、`uid=861/864`、`uid=3/8/10`）监督深度已全部对齐视觉 SfM 平面，无漂移西侧参考墙零退化；但 `3DGS` 尚未完全塌缩为单层，根因有二：① 近距离贴墙白墙视角（`id=830..838`, `d = 0.88–1.4 m`）画面内几乎无直视 SfM 特征，逐帧直视仲裁无法感知该白墙与相邻帧已检出的漂移面为同一表面；② 未修改的 `points3D.ply` 仍在漂移 LAS 面初始化了 `5,282` 个点，且 `GeosunSplat` `GrazingSurfelPrior` 对其施加 `20 mm` 贴面约束。若后续需彻底消除严重非刚性 LAS 漂移双层墙，需进一步引入跨视角 3D 空间漂移表面传递与初始化 PLY/面元先验协同过滤。
- **未验证项**：① 审查收口提交 `8c7601b`（含 `normal_oct16` 弃权同步清零、边缘种子 `step_cnt` 重置、分量汇集锚点与 worker 缓冲池复用）仅通过 `CTest 2/2` 与 `-Delivery` 审计验证，未重跑 `展厅-supfix2` / `厦门室内-supfix` 的二次 `export` 与下游二次试训（两实景 `unanchored_abstained = 0`，核心行为与 `93d07c6` 一致）；② 尚未在室外大场景（如 `电力`、`小场景`）实跑 `las_sfm_coupled_bilateral_v3` 回归。

---

## 31. `展厅` 无 LAS 低纹理曲面残余法向凹坑根因定位与 `GeosunSplat` 几何感知 MRNF 协同修复（2026-12-18）

- **复检取证与负向原型结论（排除上游盲目法向积分补丁）**：
  1. 在 §30 `work/展厅-supfix2` 中，精确卷帘反投影复核近距前台正视视角（`cam 491/487/37`，`d = 1.33–1.66 m`）显示上游 `SupDepth` 空洞区中位误差已压至 `+1.08 ~ +2.03 cm`、`SupNormal` 中位角误差仅 `4.0°`（背景穿洞已 100% 拦截）。
  2. **上游离线原型的负向实证**：在 `cam 491` 上测试了无上边界夹逼的法向引导深度积分（screened-Poisson，`lam_las=1.0, lam_prior=1e-4`），结果前台顶部凹陷反而由 `+1.50 cm` 恶化至 **`+7.74 cm`**（`p90` `+3.42 -> +11.50 cm`）——根因是白弧面上方黑色凹槽切断上沿连通性形成悬臂，MoGe-2 上沿 `6.8°` 系统俯仰偏置经 `0.25 m` 无锚定积分被线性放大。因此**明确放弃在上游添加无夹逼法向积分补丁**，不改动 `GeosunPre` 几何产物。
  3. **下游 `GeosunSplat` 三处架构缺口取证**（直接解剖 `work/展厅-supfix2/output/checkpoint.gsckpt` 前台弧面 `1,429` 个高斯）：① `pixel_error_map` 仅含光度 L1/SSIM/Laplacian 与 Alpha 缺口，纯白无纹理曲面一旦不透明即 `err ≈ 0.003`，MRNF 对 `35°–88°` 错向与 `+4 cm` 凹陷大面片完全盲区；② `normal_loss_weight = 0.005`（`norm = 0.0002` vs `photo = 0.052`）在无 `GrazingSurfelPrior` 的 LAS 空洞内力矩过弱，难以对抗光度/深度协方差梯度；③ 无 LAS 面元区域缺乏胖球扁平先验（`erank_reg` 仅罚细针不罚三维胖球），`normal_loss` 对 `log_scales[k_min]` 无梯度，空洞内残存 `12` 个 `2.4–3.3 cm` 胖球（总弧面 `54` 个）导致短轴 `k_min` 跳变与块状青色法线凹坑。

- **实施改动（`GeosunSplat` `v2`，零新增警告，CTest `124/124` 100% PASS）**：
  1. **几何感知死区 MRNF 误差图**（[geometry_losses.{hpp,cu}](../../GeosunSplat/src/engine/losses/geometry_losses.cu)、[trainer.cpp](../../GeosunSplat/src/engine/trainer.cpp)）：`GeometryLossOutput` 新增可选 `pixel_error_map`（零额外显存/光栅原子开销），在 `Solid && !boundary_deadzone && a >= 0.50 && iter >= normal_start_iter` 区域将超出死区的法向余弦残差（`> 20°` 即 `0.0603`、`w = 0.06`）与对数深度残差（`> max(3.0 cm, 2.0%)`、截断 `0.15`、`w = 0.25 * sqrt(metric_decay)`）按 `roi_w` 累加至 `pixel_error_map`；完好平面/曲面死区内严格为 `0`，不抢占细节或植被预算。
  2. **分层法向对齐权重校准**（[train_config.def](../../GeosunSplat/src/model/train_config.def)、[geometry_losses.{hpp,cu}](../../GeosunSplat/src/engine/losses/geometry_losses.cu)）：默认 `normal_loss_weight` 由 `0.005` 调至 `0.015`（`3×`），并对 `MaskBand::Transition` 施加 `transition_normal_scale = 0.25` 衰减（保持 `0.00375` 低权重保护树叶/细线）。
  3. **无 LAS 实心胖球延迟单向 `s_min` 扁平化**（[grazing_surfel_prior.{hpp,cu}](../../GeosunSplat/src/engine/losses/grazing_surfel_prior.cu)、[mrnf_controller.hpp](../../GeosunSplat/src/engine/density/mrnf_controller.hpp)、[trainer.cpp](../../GeosunSplat/src/engine/trainer.cpp)）：仅在 `GrazingSurfelPrior` 未覆盖且开启法向监督时，延迟至 `normal_start_iter + 500` 启动并经 `1500` 步线性爬坡（避免法向未对齐前沿随机轴压薄产生针孔），对不透明实心胖球（`s_min > max(8 mm, 0.45 * s_mid)`、`op ∈ [0.25, 0.55]`、以 `trans_frac_ema` 与 `frame_transition_weight / frame_fg_weight` 严格豁免 `Transition` 与纯 `Sky`）仅向 `v_log_scales[k_min]` 施加正收缩梯度（`solid_blob_flat_weight = 0.6`），不动切向尺度 `s_mid/s_max`。
  4. **单测与多预设构建**：新增 `GeometryLossFeedsDeadzonedSolidDefectsIntoPixelErrorMap` 与 `UncoveredSolidBlobFlatteningShrinksOnlySMinAndExemptsTransitionAndCovered`（含有限差分梯度检验、延迟启停与 `Transition`/`Sky`/已覆盖面元豁免校验）；`build-tests`、`windows-release`、`windows-headless`、`windows-delivery` 全预设零警告通过。

- **`展厅` 实景两轮迭代对比（同输入 `work/展厅-supfix2`，正视机位 `(1.71, 14.02, -0.83)` 逐像素反投影对比解析曲面，产物全部留存本地）**：

| 版本与输出目录 | 步数 / 耗时 | 缺失核心区 `VOID_PIX` `dx` (`med / p90`) | `VOID_PIX` 法向误差 (`med / p90 / >15°`) | 整弧面 `HULL_PIX` `dx p90` / `>15°` | 全场 `s_min p90` / `s_max p90` / `op_mean` | 备注与取舍 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| 原基线 ([output/展厅/output](../output/展厅/output)) | `28,806` | `+0.85 / +2.45 cm` | `5.0° / 13.5° / 7.7%` | `+2.01 cm` / `3.4%` | — | 顶部明显红/黄凹坑与法线块状青斑 |
| §30 上游基线 ([work/展厅-supfix2/output](../work/展厅-supfix2/output)) | `31,227` (`1356s` 含eval) | `+0.88 / +2.16 cm` | `5.8° / 17.0° / 14.2%` | `+1.83 cm` / `5.7%` | `0.241 cm` / `3.08 cm` / `0.761` | 缺下游几何 MRNF，顶部仍残留青色凹斑 |
| V1 初版 ([work/展厅-supfix2/output-geommrnf](../work/展厅-supfix2/output-geommrnf)) | `31,227` (`1447s` 含eval) | **`+0.38 / +1.14 cm`** | **`4.1°`** / `11.7°` / **`3.7%`** | `+1.84 cm` / **`2.7%`** | `0.199 cm` / `3.18 cm` / `0.753` | 空洞凹坑消除（588视角 `Full 25.935`, `Hole<0.95 2.11%`）；但 `iter=588` 提前压薄 `4 mm` 导致全场 `s_min p90` 收缩与针孔 `+0.32%` |
| **V2 终版 ([work/展厅-supfix2/output-geommrnf-v2](../work/展厅-supfix2/output-geommrnf-v2))** | `28,806` (`568s` 无eval) | **`+0.45 / +1.43 cm` (`-49% / -34%`)** | `5.4°` / **`10.9°`** / **`4.7%` (`-67%`)** | **`+1.72 cm`** / `4.2%` | **`0.243 cm`** / `3.13 cm` / `0.755` | 延迟至 `normal_start+500` + `8 mm` 下限，消除凹坑与法线青斑且全场 `s_min p90` 完整恢复至基线水平 |

- **未验证项**：① 应用户要求 V2 未跑中途/全量 `--enable-eval`，故 V2 暂无 588 视角 `PSNR/SSIM/Hole<0.95` 数值（V1 实测 `Full PSNR 25.9346 dB` 较 §30 仅差 `0.034 dB`、仍高于原基线 `+0.069 dB`，且 V2 已通过延迟启动与 `8 mm` 下限修复 V1 全场 `s_min` 过扁原因）；② 尚未在室外植被/细线场景（`小场景` / `电力` / `树林`）复跑 V2 回归训练；③ `厦门室内` 漂移双层墙问题暂缓，待 `展厅` 视觉验收后按既定规划推进。

---

## 32. 路线 B 监督与自洽压实架构重构：稀疏实测深度 + 开口穿洞/共面漂移过滤 + 渲染中位深度自洽封孔（2026-12-19）

- **重构动机与阶段边界**：
  - §30/§31 在旧稠密 MoGe 深度 + 外部 `behind_surface` + `GrazingSurfelPrior` 框架下仍存在根本冲突：`展厅` 空洞处单目脑补深度误差高达 `+7.65/+13.31 cm`，而 `厦门室内` `ORIGIN` 墙非刚性 LAS 漂移（`15–18 cm`）被外部 `behind_surface` 与近墙无特征视角的未抑制漂移 LAS 锁成双层重影墙。
  - 本轮为 **Phase 1（监督 + 自洽压实架构重构）**，不动初始化 `points3D.ply` 选点与重着色（留待 Phase 2），在 `GeosunPre` 与 `GeosunSplat` `v2` 上以单一零场景特判默认方案同时彻底解决 `展厅`（反光烤漆弧面 LAS 缺失）与 `厦门室内`（非刚性 LAS 漂移双层墙）。

- **上游 `GeosunPre` 核心改动（`SceneBundle` v4 + `monocular.cpp`，`/W4` 0 警告，`CTest 2/2` PASS）**：
  1. **稀疏实测深度与解耦法向（v1 基线 `9705286`）**：升级 `SceneBundle` v4（置位 `kFlagSparseObservedDepth`），废弃 MoGe 3D 双边深度填补，仅导出通过检验的原始 LAS 射线深度与可靠视觉 SfM 锚点（空洞与漂移抑制区严格置 `0`）；法向与深度彻底解绑，全前景导出 OpenCV 相机系稠密单位法向（`las_conf >= 0.25` 平面区融合 LAS 法向）。
  2. **八向开口穿洞拦截 + LAS 表面连续性保护（`RejectLasHolePenetration`）**：步长扩至 `max(64, max(w, h) / 3)`，在追踪对向夹逼 `r_bracket` 的同时追踪 8 方向最小前 4 值 `r_top4[4]` 以拦截大面积触边开口反光穿洞（桌面/天窗），并在 `scan_ray` 内引入 LAS 表面连续性状态（`gap <= 3` 且 `|Δr| <= 0.07`、`Δlog_las` 连续）严格保护远墙单调透视压缩不误脱附。实景 [work/展厅-routeb-v2](../work/展厅-routeb-v2)（`check` 通过 `588/588`）：`00100-L`/`00040-L`/`00041-L` 桌面穿洞分别削减 **`-91.8%` / `-95.0%` / `-79.6%`**，侧视漏射视角 `>=10 px` 从 **`6 → 0`**；前台 6 分区实测深度误差压至亚厘米级（`BOT_LEFT -0.43 cm`、`BOT_VOID -0.09 cm`、`BOT_RGHT -0.16 cm`、`TOP_LEFT -0.11 cm`、`TOP_VOID 0.0%` 全空零污染、`TOP_RGHT -0.38 cm`）。
  3. **共面测地线墙面漂移传播（`SuppressDriftedLas`）**：在原三维双边直视 SfM 漂移检出（`local_sup >= 0.70`）之后，以确认漂移点为种子执行 8 邻域共面测地线 BFS（最大距离 `max(96, max(w, h) / 2)`），遇 `clean_barrier`、MoGe/LAS 深度跳变、局部法向折痕（`n_p·n_q <= 0.96`）或相对种子平面累计偏转 `> 25.8°`（`n_seed·n_q <= 0.90`）即像素级硬停。实景 [work/厦门室内-routeb-v3](../work/厦门室内-routeb-v3)（`check` 通过 `878/878`，总深度像素 `-3.36%`）：`ORIGIN` 整面漂移墙（含无纹理 `LEFT_BLANK`/`RIGHT_BLANK`）未遮挡正视残余漂移 LAS 降至 **`1.5%`**，并在 90° 奖杯墙/天花/座椅/地面处像素级硬停，无漂移 `NW_REF` 与 `SE_HALL` 100% 零误伤。

- **下游 `GeosunSplat` 核心改动与关键 A/B 实证（全 4 预设 0 警告，`CTest 130/130` PASS）**：
  1. **负向 A/B 实证并彻底删除 Layer 2b（`depth_normal_weight`）**：实测 0%-LAS 空洞区 raw MoGe 法向存在 `+6°..+10°` 系统俯仰偏置；强开 Layer 2b（`v3: 0.012 / 3° / 70%`）导致**两场景同步恶化**——`展厅` `VOID_PIX` 由 `+2.01/+3.70 cm`（`11.5°`）退化至 `+2.89/+4.49 cm`（`17.8°`），`厦门室内` `LEFT_BLANK p10` 退化至 `-2.0 cm` 且在“有限公司”下方鼓出圆形伪包；关闭 Layer 2b（`NO2B` / `v4`）两场景立即全面改善（`厦门室内` 圆形鼓包消失、`LEFT_BLANK p10` `-2.0 → +9.7 cm`、`frontLAS 2.9% → 2.3%`）。因此永久删除 Layer 2b 全部代码、CLI 与 GUI 控件，仅保留解耦 **Layer 2a（`n_r <-> n_gt`, `0.015`, `60%→100%` 至 `0.25×`）** 与 **Layer 2c（原生鱼眼/SO(3) 卷帘 `n_r <-> sg(n_d^exp(s=2))`, `0.005`, 单表面一致性门控）**。
  2. **发现光面虚像反射双壳根因并建立 Layer 3c 渲染中位深度自洽实心封孔**：在 `NO2B`/`v4`（上游深度已达亚厘米级 `-0.16 cm`）上解剖发现，移除外部 `behind_surface` 后，烤漆曲面在台体内部 `+5..+25 cm` 长出 **`298` 个高不透明度虚像反射面片（`op p50 = 0.96, smax = 3.01 cm`）** 并伴随 `3.1%` 针孔穿透至台背 `+172 cm`，被对称 `depth_distortion` 将前壳整体向后拖凹 `+1.5..+2.5 cm`。为此新增**零 `depth_u16` 依赖的 Layer 3c 自洽实心封孔**（[geometry_losses.{hpp,cu}](../../GeosunSplat/src/engine/losses/geometry_losses.cu)、[raster_backward.cu](../../GeosunSplat/src/engine/raster/raster_backward.cu)）：延迟至 `30%` 启动（让漂移墙前 30% 自由塌缩）、`30%→45%` 爬坡至 `behind_surface_weight = 0.60` 常驻至 100%，仅在 3×3 全 `Solid` 且渲染 `median_depth` 连续无剪影跳变（`<= max(5%, 4 cm)`、`a >= 0.85`）处发射 `bk_lim = d_med_max + max(4 cm, 3% d_med)`，在 `raster_backward` 内执行最小化背面漏射能量 $\sum_{\tau > \text{bk\_lim}} w_j$ 的精确解析不透明度梯度（压制内部鬼影 + 反推前壳封孔），并将被遮挡背面贡献排除出 `g_fg_w` / `g_err` / `g_sens` / `g_blend_peak` / `g_vnc`（零新增 MRNF 持久 EMA 状态）。
  3. **其余 Layer 1 / Layer 3 收敛配置**：Layer 1 稀疏红降 Cauchy 深度（`c = 0.035`，`8 mm / 0.5%` 死区，`w_exp = 0.25 / w_med = 0.20`，`0%→50%` 余弦退至 `0.0`）+ 保守早期 `free_space`（安全留距 `max(0.25 m, 12% d_min_nbr)`、`8%→35%` 退场）；`depth_distortion_weight = 0.010`（`1.5×` 后期）；`SplatRegularizer` `solid_opacity_entropy_weight = 0.0018`（`upward_fg_floor = 0.05`）、`solid_flat_weight = 0.6`（`1.5 mm / 0.20 * s_mid / tau = 5 mm`）、`opacity_reg` / `MRNF Phase 5` 实心保底 `0.08 / 0.05`。

- **双压力实景全版本对照（均不跑 `--enable-eval`，所有实验产物保留于 `work/`，最终 `v5` 使用完全相同默认参数零场景开关）**：
  1. **`展厅`（前台光面弧面 LAS 缺失，正视机位 `(1.71, 14.02, -0.83)` 解析曲面逐像素评测）**：

| 版本与输出目录 | 耗时 | `TOP_VOID` 0%-LAS 洞 (`exp / med`) | `VOID_PIX` `dx` (`med / p90`) | `VOID_PIX` 法向 (`p50 / p90 / >15°`) | `HULL_PIX` `dx` (`med / p90`) & `nErr` | 内部虚像 `INNER[5,25)` | 全场 `op_mean` / `s_max p90` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `GEOM-V2` ([work/展厅-supfix2/output-geommrnf-v2](../work/展厅-supfix2/output-geommrnf-v2)) | `568 s` | `+1.69 / +2.65 cm` | `+1.23 / +2.37 cm` | `4.9° / 16.8° / 14.0%` | `+0.76/+1.78 cm` · `4.2°/14.7° (9.5%)` | `10` | `0.755` / `3.13 cm` |
| `DIR1` ([work/展厅-supfix2/output-dir1](../work/展厅-supfix2/output-dir1)) | — | `+1.02 / +2.17 cm` | `+0.98 / +1.92 cm` | `4.5° / 15.2° / 10.6%` | `+0.63/+1.48 cm` · `4.2°/12.3° (4.8%)` | `18` | `0.669` / `3.30 cm` |
| `ROUTEB-v2` ([work/展厅-routeb-v2/output](../work/展厅-routeb-v2/output)) | — | — | `+2.01 / +3.70 cm` | `5.7° / 11.5° / 3.5%` | `+1.52/+3.25 cm` | — | `0.688` |
| `ROUTEB-v3` (2b=0.012, [output-v3](../work/展厅-routeb-v2/output-v3)) | — | — | `+2.89 / +4.49 cm` | `9.5° / 17.8° / 19.1%` | `+1.75/+3.66 cm` | — | `0.705` |
| `NO2B` (2b=0, 无3c, [output-no2b](../work/展厅-routeb-v2/output-no2b)) | — | `+0.92 / +3.40 cm` | `+1.97 / +3.67 cm` | `5.8° / 13.4° / 7.7%` | `+1.48/+3.30 cm` · `5.7°/12.5° (5.5%)` | **`298`** | `0.705` / `3.63 cm` |
| **`ROUTEB-v5` (终版, [work/展厅-routeb-v2/output-v5](../work/展厅-routeb-v2/output-v5))** | **`517 s`** | **`+0.04 / +1.10 cm` (`med -0.04`)** | **`+0.52 / +1.51 cm`** | **`4.0° / 8.2° / 0.6%`** | **`+0.47/+1.82 cm` (`med +0.32/+1.49`) · `4.7°/10.1° (2.3%)`** | **`0`** | **`0.791` / `3.13 cm`** |

  2. **`厦门室内`（`ORIGIN` 前台背景墙 15–18 cm 非刚性 LAS 漂移）**：

| 版本与输出目录 | 耗时 | 漂移前层 `frontLAS[+4,+8)` | 视觉真墙 `VIS[+12,+24)` (`op%`) | 墙背残渣 `back[-8,-4)` | `ORIGIN CENTER` `v` (`p50 / p90`) | `LEFT_BLANK` `v` (`p10/p50/p90`, 宽) | `NW_REF` / `SE_HALL` 宽 | 全场 `op_mean` / `s_max p90` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SUPFIX` ([work/厦门室内-supfix/output](../work/厦门室内-supfix/output)) | — | `29.9%` | `26.4%` (`17.2%`) | `366` | `+8.7 / +18.0 cm` | `+5.6/+7.3/+8.7` (`3.1`, 锁漂移) | `7.7 / 17.7 cm` | `0.652` / `3.27 cm` |
| `DIR1` ([work/厦门室内-supfix/output-dir1](../work/厦门室内-supfix/output-dir1)) | — | `14.7%` | `44.3%` | `659` | `+11.9 / +19.8 cm` | `+8.1 cm` (`2.5`, 锁漂移) | — | `0.499` |
| `ROUTEB-v3` (2b=0.012, [work/厦门室内-routeb-v3/output](../work/厦门室内-routeb-v3/output)) | — | `2.9%` | `55.7%` (`54.9%`) | `454` | `+18.1 / +20.3 cm` | `-2.0/+11.9/+16.6` (`18.6`, 鼓包) | `11.6 / 17.5 cm` | `0.540` / `4.22 cm` |
| `ROUTEB-v4` (2b=0, 无3c, [output-v4](../work/厦门室内-routeb-v3/output-v4)) | `659 s` | `2.3%` | `58.9%` (`59.4%`) | `362` | `+17.3 / +20.1 cm` | `+9.7/+16.4/+23.9` (`14.2`) | `11.6 / 17.4 cm` | `0.538` / `4.22 cm` |
| **`ROUTEB-v5` (终版, [work/厦门室内-routeb-v3/output-v5](../work/厦门室内-routeb-v3/output-v5))** | **`666 s`** | **`0.1%` (`-300×`)** | **`78.8%` (`79.4%`)** | **`98` (`-3.7×`)** | **`+19.2 / +20.6 cm` (`1.4 cm` 薄)** | **`+10.6/+13.6/+17.4` (`6.8 cm`)** | **`9.4 / 17.5 cm`** | **`0.677` / `3.57 cm`** |

- **实证结论与未验证项**：
  - **结论**：`展厅` 空洞核心 `TOP_VOID` 压至 `+0.04/+1.10 cm`、法线 `>15°` 仅 `0.6%`、内部虚像面片归零；`厦门室内` `ORIGIN` 漂移前层从 `29.9%` 清零至 `0.1%`、视觉真墙占比达 `78.8%`（文字完全锐利无重影）、墙背残渣降 `3.7×`、全场 `op_mean` 恢复至 `0.677`。
  - **未验证项**：① 依用户指令暂未跑室外场景（`厦门室外` / `电力` / `树林` 等含树叶、电线、玻璃、开放天空）的路线 B v5 端到端回归；② 本轮未跑 `--enable-eval` 留出集 `PSNR/SSIM/LPIPS` 评测；③ Phase 2 初始化 `points3D.ply` 漂移点剔除与空洞点云策略尚未实施（`ORIGIN LEFT_BLANK` 残余 `+13.6 cm` 浅过渡源于纯白无纹理墙面上初始化的漂移 LAS 白点）；④ 删除死代码 Layer 2b 后仅复核编译与全套 `130/130` 单元测试（因 v5 训练时 `depth_normal_weight` 默认即为 `0.0`，数值等价未重跑训练）。

---

## 33. 锚定单目稠密深度、初始化点云多视角净化与单向面积压雾（`v5mono` 双仓重构，2026-12-19）

- **动机与前置消融结论（排除“零深度 / 强塑性 / 纯 SfM 初始化”三条旁路）**：
  - 针对 §32 路线 B（`v5`）中稀疏 LAS GT 深度图残缺破碎、大厅空旷地面漂浮雾团（图 2）、白墙错位双层字（图 1）与墙角孤立碎块（图 3），先后在 `厦门室内` 完成四组定向消融（统一导出的 `.ply` 110 留出视角 `--eval-only`）：
    1. `nodepth`（关闭深度/自由空间/背面封孔）：`PA-PSNR 23.725 -> 24.065 dB`、`Hole<95% 1.371% -> 0.684%`，证实稀疏脏 LAS 深度确实拖累画质，但无深度约束下漂浮雾团与错位仍残留；
    2. `plasticity`（激进调大 `means_lr` / 降 `init_opacity` 强塑性）：虽然 `Raw PSNR` 略升，但 `PA-PSNR` 回落至 `23.945 dB`（`uid=0` 跌 `-1.55 dB`、`Hole<95%` 升至 `3.43%`），证明“光靠提位置学习率治不住脏初始化”；
    3. `sfminit`（放弃 LAS 仅用视觉 SfM 点云初始化）：`PA-PSNR` 跌至 `23.459 dB`、`LPIPS` 恶化至 `0.4521`，且低纹理走廊地板抬升形成 `44 cm` 漂浮地面；
    4. 结合对 LFS `--profile sfm` 的调研，最终收敛到三支柱无补丁方案：**上游稠密锚定单目深度（SfM 主锚 + LAS 兜底）+ 上游 `points3D.ply` 多视角可见性净化与 SfM 优先合并 + 下游原生鱼眼 `DepthAnchor` 锚定 SSI 深度监督与单向面积压雾**（详见已归档至 Git 历史的设计规格 `docs/superpowers/specs/2026-12-19-anchored-mono-depth-and-clean-init-design.md`）。

- **双仓核心改动与全预设编译/单测验证**：
  1. **支柱 1（`GeosunPre` 稠密锚定 MoGe-2 深度与保守法向融合）**：
     - [src/io/scene_bundle.h](../src/io/scene_bundle.h)：bit 17 由 `kFlagSparseObservedDepth` 更名为 `kFlagAnchoredMonoDepth`（同步至 `GeosunSplat`）；
     - [src/geometry/monocular.{h,cpp}](../src/geometry/monocular.cpp)、[src/geometry/supervision.{h,cpp}](../src/geometry/supervision.cpp)、[src/export/bundle_export.cpp](../src/export/bundle_export.cpp)：删除路线 B 脆弱启发式（`RejectLasHolePenetration` / `SuppressDriftedLas` / `AssembleObservedDepth`）；`FitFacesCoupled` 改为视觉 SfM 主导（`4×` 权）+ 无有效法向 LAS 降权（`w_norm = 0.15`）+ 健壮 LAS 尺度兜底；将耦合校准后的**稠密 `merged` 深度**直接量化写入 `depth_u16`（`source = moge2_anchored_v5`，`depth_alignment = sfm_las_coupled_irls_v1`）；`FuseLasNormals` 增加深度一致性门控 `|log(d_las / merged)| < 0.08`，阻断漂移/穿洞 LAS 法向污染。同步更新 [docs/output.md](output.md) 与 [docs/supervision.md](supervision.md)。
  2. **支柱 2（`GeosunPre` `points3D.ply` 多视角自由空间/动态净化 + SfM 优先合并）**：
     - [src/geometry/photometric.h](../src/geometry/photometric.h)、[src/geometry/photometric_diffuse.cpp](../src/geometry/photometric_diffuse.cpp)、[src/geometry/supervision.cpp](../src/geometry/supervision.cpp)：在 `ExportSupervision` 边生成紧凑 320px 边安全最小深度缓存 `MonoDepth320Cache`（`2 mm` uint16 + `65535` 域内动态 `kMaskIgnore` 哨兵，严格不触碰 `kMaskSky=128`）；`CleanMergeAndRecolorPlyBuffer` 对原始 LAS 采样点执行两阶段净化——规则 1（多视角自由空间雕刻 `n_carve >= 3 && n_carve >= 2 * n_support` + 动态孤立点清除 `n_support == 0 && n_ignore >= 2`）与规则 2（无条件合入高质量视觉 SfM 点并抑制其 `< 6 cm` 重复 LAS 及沿视线 `<= 30 cm` / 侧向 `< 8 cm` 漂移 LAS 壳），最后统一多视角漫反射重着色并在 `initialization.json` 记录 `las_visibility_cleaning`。
     - `GeosunPre` 构建验证：`tools/windows/build.ps1 -Tests` 与 `-Delivery -Tests` 均 **0 新增 `/W4` 警告**，`geosunpre_unit_tests` 与 `geosun_sdk_unit_tests` 全通过。
  3. **支柱 3（`GeosunSplat` 删除旧封孔/双极熵 + 启动 `DepthAnchor` 锚定 SSI 深度 + 单向面积压雾）**：
     - [src/io/colmap_reader.{hpp,cpp}](../../GeosunSplat/src/io/colmap_reader.cpp)：随 `points3D.ply` 同步加载 `sparse/0/points3D.bin` 至 `ColmapDataset::sfm_points_xyz`；
     - [src/engine/raster/{raster_api.hpp,raster_math.cuh,raster_backward.cu}](../../GeosunSplat/src/engine/raster/raster_backward.cu)：删除 `free_space_*` / `behind_surface_*` / `HasExtraDepth`（8→4 模板实例）/ `pix_behind_buf` / `g_opac_dir`；
     - [src/engine/losses/geometry_losses.{hpp,cu}](../../GeosunSplat/src/engine/losses/geometry_losses.cu)、[src/engine/trainer.{hpp,cpp}](../../GeosunSplat/src/engine/trainer.cpp)：启动期并行拟合每帧原生鱼眼/针孔 `DepthAnchor`（4×4 前景 z-buffer 防穿墙 + 确定性 LMedS + 2 轮 MAD 截断逆深度最小二乘，`< 64` 样本或低相关自动回退 Identity `{a=1, b=0}`）；Layer 1 替换为两阶段固定参考统计 + 边保护平滑采样的逆深度 Geman-McClure + 4 邻域空间梯度对齐（跳过 `> 5%` 跳变、`uint16` 半步量化死区、严格 `value_only_geometry_grad = true` 零 `v_alpha`、`1.0 -> 0.10×` 指数衰减，`depth_loss_weight = 1.0`）；
     - [src/engine/losses/splat_regularizer.{hpp,cu}](../../GeosunSplat/src/engine/losses/splat_regularizer.cu)、[src/model/train_config.def](../../GeosunSplat/src/model/train_config.def)、[src/gui/{params_panel,outliner_panel}.cpp](../../GeosunSplat/src/gui/params_panel.cpp)：双极 `solid_opacity_entropy` 替换为 LFS 单向面积放大压雾 `vis_opacity_entropy_weight = 0.90`（仅作用于 `Solid && op < 0.30`，`op >= 0.30` / `Transition` / `Sky` 严格为 `0`，`10%→25%` 爬坡、`stop_refine` 后 `0.20×`），温和塑性调整 `opacity_reg = 0.002`、`means_lr = 4.5e-5`、`init_opacity = 0.25`、`peak_blend_ = 0.25`。
     - `GeosunSplat` 全 4 预设验证：`build-tests` **`129/129`（100% PASS）**、`windows-release` / `windows-headless` / `windows-delivery`（`gs_train.exe` 无内部开关泄漏）全零警告通过。

- **双室内实景端到端全流程对照（零缓存从 `prepare` 重跑，均通过 `geosunpre check`，产物保留于 `work/`，统一导出的 `.ply` `--eval-only` 评测）**：
  1. **`GeosunPre` 预处理与 `points3D.ply` 净化统计**：

| 场景与输出目录 | 预处理耗时 / 注册 | `Depth / Normal` 覆盖 / `seam_med` / `sfm_anchors` | `points3D.ply` 净化（输入 LAS → 自由空间 / 动态 / 近 SfM 抑制 → 留 LAS + 并 SfM = 终态） | `DepthAnchor` 启动拟合 |
| --- | :---: | :---: | :---: | :---: |
| **`厦门室内-v5mono`** ([work/厦门室内-v5mono](../work/厦门室内-v5mono)) | `955 s` / `878/878` | `99.96%` (`642.5M/642.7M`, `1.43 GB`) · `3.08%` · `med 2,372` (`2.13M`) | `1,455,725` → `-59,808` / `-40,712` / `-1,017,667` → `337,538 + 167,028` = **`504,566`** (`68.4%` 重着色) | `648/768` (`84.4%`, `a=0.999, b=-0.0021, corr=0.995`, `1.74 s`) |
| **`展厅-v5mono`** ([work/展厅-v5mono](../work/展厅-v5mono)) | `572 s` / `588/588` | `99.98%` (`407.9M/407.9M`, `0.94 GB`) · `3.53%` · `med 3,253` (`1.89M`) | `1,983,364` → `-29,441` / `-18,603` / `-1,009,248` → `926,072 + 150,593` = **`1,076,665`** (`70.1%` 重着色) | `501/514` (`97.5%`, `a=1.004, b=-0.0041, corr=0.995`, `1.24 s`) |

  2. **`厦门室内` 五组对照（110 留出视角导出 `.ply` `--eval-only`，训练 `36,654` 步 / `731 s`）**：

| 版本 | 活跃高斯 | `Raw PSNR` | `PA-PSNR` | `SSIM` | `FLIP` | `LPIPS` | `DISTS` | `Hole<95%` (`<50%`) | `Alpha` | 关键诊断视角 `uid=0 / 419 / 464` `PA-PSNR` (`SSIM`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v5` (路线 B) | `2,974,647` | `21.272` | `23.725` | `0.8486` | `0.2834` | `0.4445` | `0.1621` | `1.371%` (`0.001%`) | `0.9967` | `20.10 (.795) / 24.99 (.881) / 25.30 (.950)` |
| `nodepth` | `2,965,466` | `21.464` | `24.065` | `0.8530` | `0.2800` | `0.4388` | `0.1561` | `0.684%` (`0.000%`) | `0.9978` | `20.27 (.798) / 25.10 (.883) / 24.91 (.949)` |
| `plasticity` | `2,921,930` | `21.828` | `23.945` | `0.8552` | `0.2671` | `0.4382` | `0.1565` | `0.608%` (`0.002%`) | `0.9979` | `18.72 (.788) / 25.09 (.882) / 24.02 (.942)` |
| `sfminit` | `2,954,646` | `21.994` | `23.459` | `0.8497` | `0.2553` | `0.4521` | `0.1634` | `0.739%` (`0.006%`) | `0.9975` | `19.82 (.787) / 24.96 (.881) / 24.90 (.951)` |
| **`v5mono`** ([output](../work/厦门室内-v5mono/output)) | **`1,857,461` (`-38%`)** | **`22.023` (`+0.751`)** | **`24.308` (`+0.583`)** | **`0.8586` (`+0.010`)** | `0.2640` (`-0.019`) | **`0.4365`** | `0.1570` | **`0.075%` (`-18×`, `0.000%`)** | **`0.9996`** | **`20.37 (.811) / 25.41 (.894) / 25.38 (.953)`** |

  - 逐视角胜率（`v5mono` vs `v5` / `nodepth` / `sfminit`）：`PA-PSNR` **`105/110`**（中位 `+0.575 dB`）/ **`93/110`**（中位 `+0.228 dB`）/ **`107/110`**（中位 `+0.810 dB`）；`SSIM` **`104/110`** / **`100/110`** / **`102/110`**；`Hole<95%` **`109/110`** / **`108/110`** / **`109/110`**；图 2 走廊开放空间 `X∈[-10,-4], Y∈[-5.5,-2.5], Z∈[0.05,0.70]`（`op > 0.05`）中空雾团高斯 **`0`** 个，地板高程 `z_p50 = -0.250 m`（紧贴真实地面 `-0.24 m`，彻底无 `sfminit` 的 `44 cm` 漂浮地面）。

  3. **`展厅` 三组对照（74 留出视角导出 `.ply` `--eval-only`，训练 `28,806` 步 / `543 s`）**：

| 版本 | 活跃高斯 | `Raw PSNR` | `PA-PSNR` | `SSIM` | `FLIP` | `LPIPS` | `DISTS` | `Hole<95%` (`<50%`) | `Alpha` | 逐视角胜率（`v5mono` 胜出） |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `v5` (路线 B) | `2,995,794` | `22.252` | `24.117` | `0.8207` | `0.2581` | `0.3604` | `0.1301` | `4.337%` (`0.018%`) | `0.9912` | `Raw 69/74 · PA 69/74 (+0.501) · SSIM 67/74 · FLIP 61/74 · Hole95 74/74` |
| `nodepth` | `2,995,453` | `22.501` | `24.469` | `0.8259` | `0.2540` | **`0.3531`** | **`0.1251`** | `2.605%` (`0.011%`) | `0.9941` | `Raw 60/74 · PA 59/74 (+0.150) · SSIM 50/74 · FLIP 48/74 · Hole95 73/74` |
| **`v5mono`** ([output](../work/展厅-v5mono/output)) | **`2,074,486` (`-31%`)** | **`22.918` (`+0.666`)** | **`24.642` (`+0.525`)** | **`0.8276` (`+0.007`)** | **`0.2459` (`-0.012`)** | `0.3650` | `0.1284` | **`0.204%` (`-21×`, `0.005%`)** | **`0.9990`** | `op_mean = 0.657`, `op<0.01 = 0.0%`, `CropROI removed 0` |

- **实证结论与未验证项**：
  - **结论**：双室内场景以**减少 `31%–38%` 高斯数量**（由 `scene_policy` 随净化后 `points3D.ply` 自适应收紧 `max_cap`）全面超越所有 `3.0M` 基线：`Raw PSNR` `+0.67 ~ +0.75 dB`、`PA-PSNR` `+0.53 ~ +0.58 dB`（vs `v5`）且较 `nodepth` 再胜 `+0.17 ~ +0.24 dB`、`Hole<95%` 暴降 **`18×–21×`**（`0.075% / 0.204%`），且上游单目深度图彻底恢复稠密平滑（`cov 99.96%–99.98%`）。注：`展厅` `LPIPS` 略高 `0.005–0.012` 与 `max_cap` 自动从 `3.0M` 缩至 `2.07M` 减少高频微面片预算有关，若目检发现高频细节不足可后续复核 `scene_policy` 容量推导系数。
  - **未验证项**：① 依用户指令暂未跑室外场景（`小场景` / `电力` / `树林`）的 `v5mono` 4-Band / `Sky` / `Transition` 回归验证；② 两个室内场景最终 `.ply`（[work/厦门室内-v5mono/output/厦门室内.ply](../work/厦门室内-v5mono/output/厦门室内.ply)、[work/展厅-v5mono/output/展厅.ply](../work/展厅-v5mono/output/展厅.ply)）尚待用户在 GUI 3D 视口目检 `ORIGIN` 墙、走廊地面、墙角与展厅前台弧面。

## 34. 仅 `GeosunSplat` 恢复 `v1.2.4` 平整化与清脏机制（`v124fix`，2026-12-19）

- **动机**：§33 `v5mono` 在 2D 指标大幅领先，但用户 GUI 3D 目检发现平面仍有波浪起伏、局部脏点未清干净。对重构前 `v1.2.4` 做双仓只读审计后，依用户指示先**不改 `GeosunPre`、不改 `GrazingSurfelPrior`**，直接在 `GeosunSplat` 侧恢复 6 项核心机制，并在已导出的 `work/厦门室内-v5mono` 与 `work/展厅-v5mono` 上直接对照验证（结果写入独立 `output-v124fix/`，保留原 `output/` 供双盲目检）。

- **`GeosunSplat` 6 项核心改动与构建/单测验证**：
  1. **自适应相机走廊胶囊**（[src/engine/density/mrnf_controller.cu](../../GeosunSplat/src/engine/density/mrnf_controller.cu)、[src/engine/trainer.cpp](../../GeosunSplat/src/engine/trainer.cpp)）：去掉 `0.15 m` 硬帽（`camera_capsule_radius_m = 0.0f`），恢复 `min(0.55*d10, 0.85*d5, 1.50*median_d10)`（`d5 < 0.06 m` 禁用防削贴墙站）、`4*max(r_i, r_j)` 最近+反向连边、`<= 4` 初始点占用校验与 `0.60×` 缩容兜底（同时将碰撞端点的残留站球上限同步约束至 `<= 0.60*r`，杜绝门框处端球鼓出穿墙），并在 `FinalCleanup` 启用胶囊清理；
  2. **光栅器内 `ColorVarianceLoss (0.05)`**（[src/engine/raster/{raster_api.hpp,raster_backward.cu}](../../GeosunSplat/src/engine/raster/raster_backward.cu)、[src/model/train_config.def](../../GeosunSplat/src/model/train_config.def)、[src/gui/params_panel.cpp](../../GeosunSplat/src/gui/params_panel.cpp)）：复用反传 SMEM 代数并入 `u_i`/`pix_S`（零额外全局显存、零额外 `pix_cv_buf`），`1500` 步线性预热，压制与背景色不一致的浮游脏点；
  3. **恢复 `v1.2.4` L1/开方 `depth_distortion` + 连续对数-T `median_depth`**（[src/engine/raster/{raster_forward.cu,raster_backward.cu}](../../GeosunSplat/src/engine/raster/raster_forward.cu)、[src/engine/losses/geometry_losses.{hpp,cu}](../../GeosunSplat/src/engine/losses/geometry_losses.cu)）：前向常规与 Split-K 均改为连续对数透射率插值 `median_depth` 并补齐前后 2 面片加权反传；恢复 `rho = sqrt(var/max(e,0.8)^2 + 0.002^2)` 对数饱和 + `0.5%` log-Charbonnier `mean-median` + `alpha > 0.50` + 先验深度 3×3 `3.5%` 跳变门控；
  4. **收回 `means_lr` 与初始尺度上限**（[src/model/gaussian_model.{hpp,cu}](../../GeosunSplat/src/model/gaussian_model.cu)、[src/engine/optim/joint_adam_optimizer.{hpp,cu}](../../GeosunSplat/src/engine/optim/joint_adam_optimizer.cu)）：`means_lr` 改回 `2.17871e-5 * median_scene_size`（中心 80% `p10..p90` 中位轴跨度，两场景约 `16 m` → 初始步长 `~3.5e-4`，衰减终值 `2e-7`）；初始尺度上限从 `10.0 m` 改回 `0.1 * median_scene_size`；
  5. **取消 `Solid` 不透明豁免并恢复常规清脏节奏**（[src/engine/losses/splat_regularizer.cu](../../GeosunSplat/src/engine/losses/splat_regularizer.cu)、[src/engine/density/mrnf_controller.{hpp,cu}](../../GeosunSplat/src/engine/density/mrnf_controller.cu)）：`opacity_reg = 0.005` 全局均等；`opacity_decay = 0.004*(1-t)` 全局均等（仅放过 `>= 6× median` 巨大背衬面片）；`scale_decay` 全量生效；恢复 `v1.2.4` `retire_lowest_reach`（`1.5%` 线性递减至 `grow_until`）与 `exchange_share = 0.05`；恢复 `FinalCleanup` 无条件 `op < 0.04` / `world_oversize` / `scale_collapse` 清理及精修期 `PolishClip` 屏占比截断；
  6. **关掉波浪烤入项并收紧 Anchored-SSI 深度监督**（[src/engine/losses/geometry_losses.{hpp,cu}](../../GeosunSplat/src/engine/losses/geometry_losses.cu)）：默认关闭 `normal_consistency_weight = 0.0`（不再用 `sg(n_d)` 反烤法向）与 `normal_error_map_weight = 0.0`（不再向 MRNF 灌入法向分裂误差）；去掉整图 `0.5*std_d` 过度稀释，改用标定相对逆深度 Geman-McClure（`c_rel = max(0.05, 0.015*d)`、`c_grad = 0.03`、`w_exp=0.20`、`w_grad=0.16`、`depth_late_floor=0.05`），并补回直接 `median_depth` 监督（`w_med = 0.16`，`iter >= normal_start_iter` 且 `alpha >= 0.50` 生效）。
  - **全预设编译与单测**：`build-tests` **`132/132`（100% PASS）**（新增 3 项 TDD 单测覆盖连续对数-T `median_depth` + `ColorVarianceLoss` 有限差分、`FinalCleanup` 无条件清理 + `PolishClip`、直接 `median_depth` 监督梯度）；`windows-release`、`windows-headless`、`windows-delivery` 均**零警告**构建并冒烟通过（`gs_train.exe` 拒绝 `--color-variance-weight`）。

- **双室内实景对照（同份 `v5mono` 数据集，默认参数重训，导出 `.ply` `--eval-only` 与 3D 几何探针）**：
  1. **2D 留出评测指标对照**：

| 场景 / 版本 | 活跃高斯 / 耗时 | `Raw PSNR` | `PA-PSNR` | `SSIM` | `FLIP` | `LPIPS` | `DISTS` | `Hole<95%` | `Alpha` | 逐视角胜率（`v124fix` vs `v5` / `v5mono`） |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| 厦门 `v5` (路线 B) | `2,974,647` | `21.272` | `23.725` | `0.8486` | `0.2834` | `0.4445` | `0.1621` | `1.371%` | `0.9967` | — |
| 厦门 `nodepth` | `2,965,466` | `21.464` | `24.065` | `0.8530` | `0.2800` | `0.4388` | **`0.1561`** | `0.684%` | `0.9978` | — |
| 厦门 `v5mono` | `1,857,461` / `731 s` | **`22.023`** | **`24.308`** | **`0.8586`** | **`0.2640`** | **`0.4365`** | `0.1570` | **`0.075%`** | **`0.9996`** | — |
| **厦门 `v124fix`** ([output-v124fix](../work/厦门室内-v5mono/output-v124fix)) | `1,859,468` / `782 s` | `21.853` (`-0.17`) | `24.130` (`-0.18`) | `0.8573` | `0.2679` | `0.4429` | `0.1603` | `0.124%` | `0.9990` | vs `v5`: PA `100/110` (`+0.37 dB`), SSIM `104/110`；vs `v5mono`: PA `9/110`（走廊平墙 `uid=464` `+0.52 dB -> 25.90`；首帧 `uid=0` `-0.70 dB`） |
| 展厅 `v5` (路线 B) | `2,995,794` | `22.252` | `24.117` | `0.8207` | `0.2581` | `0.3604` | `0.1301` | `4.337%` | `0.9912` | — |
| 展厅 `nodepth` | `2,995,453` | `22.501` | `24.469` | `0.8259` | `0.2540` | **`0.3531`** | **`0.1251`** | `2.605%` | `0.9941` | — |
| 展厅 `v5mono` | `2,074,486` / `543 s` | **`22.918`** | **`24.642`** | **`0.8276`** | **`0.2459`** | `0.3650` | `0.1284` | **`0.204%`** | **`0.9990`** | — |
| **展厅 `v124fix`** ([output-v124fix](../work/展厅-v5mono/output-v124fix)) | `2,075,189` / `607 s` | `22.757` (`-0.16`) | `24.512` (`-0.13`) | `0.8214` | `0.2495` | `0.3843` | `0.1321` | `0.659%` | `0.9977` | vs `v5`: PA `69/74` (`+0.39 dB`), Hole95 `74/74`；vs `v5mono`: PA `15/74`（首帧 `uid=0` `-1.60 dB`） |

  2. **3D 平面平整度与脏点清理探针（导出 `.ply` 实测，0.5 m 格网中位厚度）**：

| 场景 / 版本 | 地板局部 `IQR` / `p90-p10` | 天花板局部 `IQR` / `p90-p10`（全局 `IQR`） | 面片厚度 `smin_p90` / `smax_max` | `op_mean` / `op < 0.15` / `op >= 0.80` | 训练期累计清理（`cap` 胶囊 / 低触达 `dz` 回收） |
| --- | :---: | :---: | :---: | :---: | :---: |
| 厦门 `v5mono` | `46.9 mm` / `97.3 mm` | `37.4 mm` / `81.4 mm` (`63.7 mm`) | `0.6 mm` / `1.53 m` | `0.586` / `11.49%` / `37.0%` | `cap=44` / `dz=17,274` |
| **厦门 `v124fix`** | **`31.2 mm (-33.5%)` / `64.2 mm (-34.0%)`** | **`23.0 mm (-38.5%)` / `44.0 mm (-46.0%)`** (**`45.2 mm`**) | **`0.4 mm` / `1.08 m`** | `0.532` / **`9.06%`** / `22.1%` | **`cap=83 (1.9×)` / `dz=445,739 (26×)`** |
| 展厅 `v5mono` | `22.4 mm` / `49.7 mm` | `35.4 mm` / `93.0 mm` (`106.3 mm`) | `1.8 mm` / `1.68 m` | `0.657` / `4.78%` / `42.0%` | `cap=10` / `dz=16,936` |
| **展厅 `v124fix`** | **`17.4 mm (-22.3%)` / `35.1 mm (-29.4%)`** | **`33.3 mm` / `82.2 mm (-11.6%)`** (**`101.7 mm`**) | **`1.2 mm` / `1.33 m`** | `0.622` / **`3.06% (-36%)`** / `32.1%` | **`cap=68 (6.8×)` / `dz=482,167 (28×)`** |

- **分析与后续决策点**：
  - **3D 几何平整度与清脏收益显著**：两场景地板、天花板局部厚度 `p90-p10` 同步下降 **`12%–46%`**（厦门天花板从 `81.4 mm` 压至 `44.0 mm`、地板从 `97.3 mm` 压至 `64.2 mm`；展厅地板从 `49.7 mm` 压至 `35.1 mm`），面片更薄（`smin_p90` 均 `-33%`）、低不透明雾点占比更低（展厅 `op<0.15` 降 `-36%`）、胶囊与低触达回收显著活跃。
  - **2D 指标轻微回吐的原因**：全局 `opacity_reg = 0.005`（`2.5×`）叠加全局 `opacity_decay` 与高频 `retire_lowest_reach`（累计淘汰 `446k–482k`），把 `op >= 0.80` 实体占比拉低了 `10–15 pt`、边缘/首帧（`uid=0`）`Hole<95%` 略升，同时 `means_lr` 收回约一半（`~3.5e-4`）导致高频细节 `LPIPS` 略软。
  - **未验证项**：① 室外场景（`小场景` / `电力` / `树林`）暂未运行；② 新产物 [work/厦门室内-v5mono/output-v124fix/厦门室内.ply](../work/厦门室内-v5mono/output-v124fix/厦门室内.ply) 与 [work/展厅-v5mono/output-v124fix/展厅.ply](../work/展厅-v5mono/output-v124fix/展厅.ply) 待用户在 GUI 3D 视口与原 `output/*.ply` 并排目检，确认平面平整度与干净度达标后，再决定是否回调 `opacity_reg` / `retire_lowest_reach` 以追回 2D 锐度或继续推进上游 `GeosunPre` 修正。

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
