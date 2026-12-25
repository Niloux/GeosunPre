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

## 21. SDK 独立 mesh 阶段（第一期）：`StartMesh` / OSGB 交付与失败映射（2026-12-15）

- **目标与取舍**：OSGB 是高斯训练之后独立可选的一步，不并入 `export_format`（`ply` / `sog` 同级），也不改 `GeosunTaskResult` / `GeosunTrainOptions` / `GeosunPreprocessInput` 布局（`struct_size` 严格相等校验，追加字段会让旧宿主换新 DLL 直接 `INVALID_ARGUMENT`）。因此只新增枚举值、结构体与函数，`GEOSUN_SDK_ABI_VERSION` 由 `1` 升到 `2`（向后兼容）。第二期的 `start_pipeline_with_mesh` 本轮不做。
- **接口**（[sdk/include/geosun_sdk.h](../sdk/include/geosun_sdk.h)）：新增 `GEOSUN_STAGE_MESH = 6`、`GEOSUN_ERR_INSUFFICIENT_MEMORY = 13`、`GeosunMeshOptions{texel_size, texture_size, lod_levels, texture_sharpen}`、`GeosunOsgbResult{osgb_dir, mesh_vertices, mesh_faces, tiles, level_files, views}`、`geosun_sdk_start_mesh(inst, model, dataset, output, options)`、`geosun_sdk_get_osgb_result(inst, out)`；C++ 封装对应 `StartMesh` / `GetOsgbResult`，`examples/cpp_host` 增加 `mesh` 子命令。
- **实现要点**（[sdk/src/geosun_sdk.cpp](../sdk/src/geosun_sdk.cpp)）：`TaskKind::Mesh` 复用 `RunManagedProcess` 起 `gs_train.exe mesh <model> -d <dataset> -o <.mesh.pending/mesh.ply> --osgb <.mesh.pending/osgb> --progress-file`，解析 `stage_start` / `stage_done` / `failed` / `completed` 映射到 `GEOSUN_STAGE_MESH` 的 `stage_index` 与 `stage_name`；`completed` 后校验 PLY 头与 OSGB 目录非空，再 `MoveFileRetry` 把 OSGB 搬到 `<output>/osgb`。**网格 PLY 只作为训练器中间产物留在 `.mesh.pending` 并在发布后删除**，`output/` 只交付 `osgb/` 与 `logs/`。启动前同步校验：模型存在、dataset 合法（`scene.dat` + `images` + `sparse/0/cameras.bin`）、`dataset_dir` 与 `output_dir` 不重叠、`osgb` 路径长度预算、磁盘余量（`max(4 GiB, 4 × 模型大小)`）、mesh 参数范围、`output/osgb` 未被占用。训练器无 `--cancel-event`，取消走强杀进程。
- **模型格式硬约束**：训练器只在 `.ply` 满足 `opacity` / `scale_0` / `rot_0` 属性时按高斯 splat 还原模型（与 `is_gaussian_splat_ply` 同判据），否则会把该文件当成初始化点云**重新训练一个模型**。SDK 因此同步拒绝非高斯 PLY（普通点云/网格）并提示可接受的 `splats.ply` / `.sog`，避免静默产出错误内容。`.resume` 检查点由训练器支持、SDK 原样透传，但不列入交付契约（客户流程不用续训检查点）。
- **内存失败映射验证**：
  1. `texture_ram_preflight`（`GeosunSplat/src/training/splat_mesh.cpp`）与 `extract_splat_mesh` 的 `std::bad_alloc` 兜底都在 `try` 内，会写 `{"type":"failed","stage":X,"error":e.what()}`，`e.what()` 首行为 `lfs::Error[ResourceExhausted/Core] severity=...`，SDK 按 `ResourceExhausted` / `Not enough RAM` / `bad_alloc` 精确映射 `GEOSUN_ERR_INSUFFICIENT_MEMORY`。
  2. **实测缺口**：模型不存在等早期失败只输出 stderr（`[error] The model file does not exist: ...`）+ 退出码 1，**完全不生成 jsonl**，因此失败分类在 jsonl 无 `failed` 事件时回退读取 `logs/mesh.log` 尾部 64 KiB 再判定。
- **实跑验证**（`work/篮球场-sdk124-verify/pre` 数据集 + 同一训练产物，保留本地）：

| 模型输入 | 耗时 | 网格 | OSGB 产物 | 说明 |
| --- | :---: | --- | --- | --- |
| `splat_30000.ply`（高斯 PLY） | `1,140 s`（16:11:21→16:30:21） | 4,972,000 顶点 / 9,990,260 面 / 536 视角 | `work/篮球场-sdk124-sdkmesh/osgb`：898 文件、1.79 GB、128 瓦片 / 768 层级文件 | 该轮为“仍发布 mesh.ply”的旧行为，用于对照训练器直跑 |
| `splat_30000.sog` | `1,124 s`（16:31:03→16:49:47） | 4,968,143 顶点 / 9,985,019 面 / 536 视角 | `work/篮球场-sdk124-sdkmesh-sog/osgb`：898 文件、1.79 GB、128 瓦片 / 768 层级文件 | 新一轮产物目录**只有 `osgb/` 与 `logs/`**，无 `mesh.ply` |

  - 两次阶段事件序列一致：`Tetrahedralizing → Sampling views → Coloring → Reducing faces → Coloring → Unwrapping → Reading the photos → Baking texture → completed`，`GetResult().state = SUCCEEDED`、`error_code = 0`；`.sog` 与 `.ply` 输入网格面数差 `0.05%`（SOG 量化误差），瓦片/层级结构完全相同。
  - 非高斯输入（上一轮产出的网格 `mesh.ply`）调 `StartMesh` 同步返回 `GEOSUN_ERR_INVALID_ARGUMENT`，不再静默重建模型。
- **构建与单测**：`build.ps1 -Delivery` 零新增 `/W4` 警告；`geosun_sdk_unit_tests` **PASS**（新增空指针、缺模型、非高斯 PLY、越界 `texture_size` 四条同步断言）。`geosunpre_unit_tests` 的 `SupervisionGpu_TiledMultiCameraParity`（`ProjectNearestWithNormals` 位一致）在本轮之前即失败，与本改动无关（未触碰 supervision 代码）。
- **取消路径实测**（`work/篮球场-sdk124-mesh-cancel`，`cancel-mesh --cancel-after-stage Coloring`）：`gs_train mesh` 跑到 `Coloring` 时 `Cancel()` → `state = CANCELLED`、`error_code = 10`（`GEOSUN_ERR_CANCELLED`）、`failed_stage = MESH`、`failed_stage_name = Coloring`，`osgb_dir` 为空、`tiles = level_files = 0`。目录侧核对：`.mesh.pending` 已删除、`osgb/` 不存在、`logs/geosun_sdk.lock` 已释放，`logs/sdk.log` 记录 `Terminating worker job on cancellation`，无 `gs_train.exe` 残留。结论：强杀子进程后输出目录确实无半成品，原先“取消清理未验证”一项已闭环。
- **第二期实现**（`geosun_sdk_start_pipeline_with_mesh`）：`TaskKind::PipelineWithMesh` 复用同一条 `ExecuteTask`，预处理、训练、PUBLISH 与第一期完全一致，发布完前景 splat 后接着跑 mesh 阶段，模型取刚发布的 `splats.ply`（缺失时回退 `splats.sog`），数据集取 `<output>/dataset`。内部以 `RunsPreprocess` / `PublishesDatasetSubdir` / `RunsMesh` 三个谓词取代原先散落的 `kind == Pipeline` 判断；`ValidateOutputPathBudget` 对同时要 dataset 与 osgb 的任务做并集校验；`HasAnyExistingFile` 仅在带模型的任务里额外把 `osgb` 计为占用标记（保持 `StartPipeline` 的既有判定不变）；磁盘余量额外加 4 GiB。ABI 保持 `2`（只新增函数，无结构体变化）。
- **第二期端到端实跑**（`work/篮球场-sdk124-pipeline-mesh`，`--iter 3000`，保留本地）：16:59:15 启动 → 17:22:31 完成（预处理 + 3000 迭代训练 + mesh，共 23 分钟），`state = SUCCEEDED`、`error_code = 0`、`completed_iterations = 3000`。阶段事件按 `step_1..step_9 → loading → training → exporting → publish → prepare → Tetrahedralizing → … → Baking texture → completed` 顺序推进，即训练发布后自动进入 mesh。产物：`dataset/`、`splats.ply`（5,951,203 高斯）、`splats_with_background.ply`（5,958,131）、`osgb/`（898 文件 / 1.305 GB / 128 瓦片 / 768 层级文件）、`logs/{sdk,preprocess,train,mesh}.log`；网格 3,813,261 顶点 / 7,657,995 面 / 536 视角。目录中无 `.mesh.pending` 残留、无 `mesh.ply`，与 `docs/output.md` 的 OSGB 章节描述一致。
- **交付包重打与包内验证**（`packages/Geosun-3DGS-SDK-1.2.4-Windows-x64`，ABI 2）：
  - 修掉 `tools/windows/package-sdk.ps1` 里 `abi_version` 硬编码为 `1` 的问题，改为从 `geosun_sdk.h` 的 `GEOSUN_SDK_ABI_VERSION` 解析；重打后 `sdk.json` 为 `version=1.2.4`、`abi_version=2`，`zip` 与 `zip.sha256` 同步刷新。
  - `run-pipeline.ps1` 是宿主侧一键脚本，不随包交付：脚本源固定为 `sdk/run-pipeline.ps1`，`package-sdk.ps1` 不再复制它（此前是手工塞进包内，重打即丢失）。
  - 包内验证不复用本地 build 目录：用包内 `examples/cpp_host` + 包内 `geosun_sdk.lib` 重新编译消费端程序（POST_BUILD 自动带出包内 DLL），再由包内 `runtime` 执行 `pipeline-mesh --iter 3000`，输出到 `work/篮球场-sdk124-pkgcheck`。17:37:38 启动 → 18:16:36 完成（39 分钟），`state = SUCCEEDED`、`error_code = 0`、`completed_iterations = 3000`；产物 `dataset/`、`splats.ply`（5,950,618 高斯）、`splats_with_background.ply`（5,957,546）、`osgb/`（898 文件 / 1.305 GB / 128 瓦片 / 768 层级文件），网格 3,820,094 顶点 / 7,672,450 面 / 536 视角，无 `.mesh.pending` 与 `mesh.ply` 残留。
- **`metadata.xml` 下线后的重打包与默认参数实跑**（2026-12-16）：
  - 训练器侧 `write_splat_mesh_osgb` 不再写 `metadata.xml`（只留 `Model.osgb` + `Data/`），SRS 侧车改由调用方生成。SDK 代码无需改动：它不引用该文件，发布只做整目录搬运，`tiles` / `level_files` 来自 `completed` 事件。
  - 重打训练器包 `GeosunSplat-1.2.4-delivery-Windows-x64-r2`（`gs_train.exe` 哈希 `2052CE54…`，原 `91B72EF8…`），再用它重打 SDK 包；`sdk.json` 仍为 `abi_version=2`，`zip` 3305.8 MB、sha256 `8da97710b203284d35ae91a683c58c0b63582a9e7e503e7969e82bfc9dba7a14`。
  - 新包在 `D:\库闵凡3dgs实验数据\友好医院\友好医院` 上按**默认参数**跑 `pipeline-mesh`（不传 `--iter`、不传任何 mesh 参数），输出 `work/友好医院-default`：14:04:15 → 14:25:56（21 分钟 41 秒），`state = SUCCEEDED`、`error_code = 0`、`completed_iterations = 30000`、`has_background = false`；546 张注册图像，`splats.ply` 1,990,990 高斯；网格 199,843 顶点 / 396,610 面 / 546 视角；`osgb/` 4 瓦片 × 6 层级 = 24 层级文件、共 29 个文件、0.119 GB，确认**无 `metadata.xml`**、无 `mesh.ply`、无 `.mesh.pending`。
  - 默认迭代数确认由 `scene_policy` 依预处理结果推导：`30000 × (546/550)^0.6 ≈ 29,868` → 取整 1000 得 `30000`，与 `logs/train.log` 的 `Training started (30000 iterations)` 一致；SDK 仅在调用方显式给非 0 值时才透传 `--iter` / `--max-cap`。
- **合并上游后的默认参数跨场景验证**（2026-12-16，`gs_pre` `E6463233…` / `gs_train` `FFE9B918…` / SDK zip sha256 `eb0c9c39…`）：包内 `examples/cpp_host` 现场编译，包内 `runtime` 跑 `pipeline-mesh`，两场景都不传 `--iter` 与任何 mesh 参数，全部 `state = SUCCEEDED`、`error_code = 0`、`osgb/` 无 `metadata.xml`、无 `mesh.ply` 与 `.mesh.pending` 残留。
  - `work/友好医院-default-merged`（546 图 / LAS 1.6 GB）：15:44:17 → 16:29:13（44 分 56 秒），自适应 `30000` 迭代、`has_background = false`，`splats.ply` 1,990,556 高斯；网格 195,748 顶点 / 388,060 面 / 549 视角；`osgb/` 4 瓦片 × 6 层级、29 文件 / 0.117 GB。同一场景上一版（`gs_pre` 未含漫反射重着色修复）为 21 分 41 秒、199,843 顶点 / 396,610 面 / 546 视角、0.119 GB，差异来自上游修复增加的计算量与重建结果的自然波动，非回归。
  - `work/古建筑-default`（`Image` 平铺目录 / LAS 1.6 GB / L-R 异步错拍约 56 ms）：17:27:23 → 18:34:49（67 分 26 秒），自适应 `53000` 迭代、`has_background = true`，前景 `splats.ply` 7,788,290 高斯、`splats_with_background.ply` 7,795,212 高斯；网格 2,260,673 顶点 / 4,515,269 面 / 1,438 视角；`osgb/` 64 瓦片 × 6 层级、449 文件 / 1.055 GB。
- **训练器网格清理策略升级后的跨场景对比**（2026-12-17，训练器 `961bc54dc`，`gs_train.exe` sha256 `126b5a02…`）：
  - 改动（`GeosunSplat`）：`SplatMeshSettings` 新增 `unobserved_patch_area = 0`（按 6 体素² 推导）、`unobserved_patch_edges = 50`、`unobserved_patch_points = 3`，`isolated_component_neighbor_radius` 由 `8` 改为 `5`；`mesh_face_view_score` 增加 `min_points` 入参与 `visible` 输出（可见性判定与打分分离）；小连通分量剔除由「小且远离主表面」改为「不构成场景构件时按所处位置分级」，未观测面片由「无一视图采到」改为「面积与边数双门限」，两者在细化网格上共用一次共享边扫描，并在其后补一次填充后再清理。`mesh --help` 的 `--isolated-neighbor-radius` 默认值同步改为 `5`（原先仍印 `8`）。
  - 验证口径：只跑 mesh 阶段（同一 `splats.ply` + 同一 `dataset`，不传任何 mesh 参数），避开重跑预处理与训练，直接对照网格与 OSGB 产物。

| 场景（输出目录） | 版本 | 顶点 / 面 | 视角 | 瓦片 / 层级文件 | OSGB 文件数 / 体积 | 网格耗时 |
| --- | --- | --- | --- | --- | --- | --- |
| `友好医院`（`work/友好医院-meshverify` vs `work/友好医院-default-merged`） | 旧 `FFE9B918…` → 新 `126b5a02…` | `195,748 / 388,060` → `178,470 / 350,741`（`-8.8% / -9.6%`） | `549 → 549` | `4 / 24 → 4 / 24` | `29 / 0.117 GB` → `29 / 0.101 GB`（`-13.7%`） | `102.8 s → 93.6 s` |
| `古建筑`（`work/古建筑-meshverify` vs `work/古建筑-default`） | 旧 `FFE9B918…` → 新 `126b5a02…` | `2,260,673 / 4,515,269` → `2,179,732 / 4,295,306`（`-3.6% / -4.9%`） | `1,438 → 1,438` | `64 / 384 → 64 / 384` | `449 / 1.055 GB` → `449 / 0.868 GB`（`-17.7%`） | `— → 364.1 s` |

  - 两次都是「面数小幅下降、OSGB 体积明显下降、瓦片与层级结构不变」，`osgb/` 仍无 `metadata.xml`，`completed` 事件字段（`vertices` / `faces` / `views` / `seconds` / `osgb` / `tiles` / `level_files`）与 SDK 解析契约一致，`headless_runner.cpp` 未改动；新增参数均有默认值，SDK 不传参即走默认，ABI 仍为 `2`。
  - 口径说明：古建筑这次喂的是 `splats_with_background.ply`，而 SDK `pipeline-mesh` 实际取前景 `splats.ply`（`geosun_sdk.cpp` 中优先 `format == "ply" && !with_background`，缺失才回退 `.sog`），两者相差 6,922 个背景高斯；友好医院两侧都是 `splats.ply`，完全对齐。
  - 交付包：训练器包覆盖重打（`GeosunSplat-1.2.4-delivery-Windows-x64`，zip sha256 `4573aac7…`），SDK 包同步重打为 `abi_version = 2`、`zip` 3,466,753,261 B、sha256 `dcadb91c…`，`gs_pre.exe` 仍为 `E6463233…`。
- **未验证项**：
  1. `.resume` 输入不作为契约：客户流程不使用续训检查点，SDK 只做原样透传，未实跑验证（后续若确需支持再补样本）。
  2. 内存不足失败只做了静态映射验证（`ResourceExhausted` 正则与 stderr 兜底），未构造真实 OOM 场景复现。
---

## 22. 非刚性 LAS 下游自身 bug 修复与方案收敛（`厦门室内`，2026-12-15）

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

## 23. `GeosunSplat` 深度/法向监督正则精简重构与强反光室内验证（`室内`，2026-12-16）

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

## 24. Novel View 墙顶暗条纹弹窗根因定位与双向治理（方案 C-1 + 方案 A，`室内`，2026-12-16）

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

## 25. SDK 1.2.4 Delivery 打包堆损坏 (`0xC0000374`) 定位修复与 `室内` 全流程验证（2026-12-16）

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

## 26. `normal_consistency_weight` 推导、门控与实效验证（`友好医院`，2026-12-21）

- **改动**：`scene_policy` 依 `scene.dat` 的 `kFlagHasNormals` / `kFlagHasSupervision` 推导 `normal_consistency_weight = 0.03`（无监督数据保持 `0.0`）；`parameters.hpp` 裸默认值仍为 `0.0`，GUI 与单测行为不变；`ScenePolicyOptions` 新增 `explicit_normal_consistency_weight`，显式给出时以指定值为准。
- **推导验证**：`友好医院` `pre` 的 `scene.dat` 头部 `flags = 0x1FFD`（bit11 `kFlagHasNormals`、bit12 `kFlagHasSupervision` 均为 1），推导值确为 `0.03`。
- **总闸确认**：入口 `default_training_parameters()` 调用 `OptimizationParameters::mrnf_defaults()`，其中 `use_depth_loss` / `use_normal_loss` 均为 `true`（`parameters.hpp` 里的 `false` 只是裸默认，被入口基线覆盖），因此 `normal_supervision_active()` 在第 8% 迭代后返回 `true`。
- **实效验证**（同一 `pre`、1500–2000 步、仅切换推导常量）：

| 组 | 高斯数 | `opacity.p50` | `scale.s_max_p50` |
| --- | --- | --- | --- |
| `0.03` 组（两次重跑） | 1,998,451 / 1,998,353 | 0.2612 / 0.2622 | 0.019724 / 0.019676 |
| `0.0` 组（两次重跑） | 1,998,415 / 1,998,450 | 0.2689 / 0.2678 | 0.019335 / 0.019368 |
| 放大到 `5.0` | 1,997,925 | 0.2343 | 0.018155 |

- **结论**：运行间噪声约 `op_p50 ±0.0005`、`s_max_p50 ±2.5e-5`；`0.03` 相对 `0.0` 的差异为 `0.0071`（约 7 倍噪声）与 `3.7e-4`（约 15 倍噪声），放大到 `5.0` 后扩大到 `0.027` / `1.6e-3`（27 / 65 倍噪声）。该项**确实参与训练**，作用方向是压低不透明度中位数与最大尺度中位数。
- **耗时**：`0.03` 25.7 / 25.5 ms/iter，`0.0` 25.4 / 27.6 ms/iter，差异在噪声内——法向/深度渲染本就为 `normal_loss` 完成，一致性项只复用已有张量并增加一个逐像素核。
- **误判订正**：曾据 `parameters.hpp` 的裸默认 `use_normal_loss = false` 判断该项不生效，实际入口被 `mrnf_defaults()` 覆盖；另在 `trainer_step_loss.cpp` 插入的探针位于本配置未执行的分支，无输出不能作为“未生效”的依据。
- **附带澄清**：`work/友好医院-ncw003`（169,123 顶点 / 334,337 面 / 0.099 GB）与 `work/友好医院-meshverify4`（179,995 / 354,090 / 0.1018 GB）的面数与体积差异混杂了预处理版本差异与网格跨视图颜色/页面找平改动，不能单独归因于该权重。

---

## 27. 分块训练接入 SDK 主流程（`篮球场原始数据`，2026-12-22）

- **目标**：相机数超阈值时由 `gs_train` 自动转入 `partition-train`，且不破坏 SDK 既有的进度/取消/产物契约。
- **契约归属**：分块派生的子进程完全静默（不接 `--progress-file` / `--cancel-event` / `--skip-export-on-cancel`），由父进程独占宿主契约——发 `loading`→`training`→`merge`→`export` 阶段事件、tail 各块 `progress.jsonl` 折算全局进度、持有取消事件并在中断时终止当前块后发 `failed{cancelled}` 并返回 130、最后只发一条 `completed`。
- **背景变体**：每块加 `--export-background-variants` 写出 `splats_with_background.ply`，父进程按区域归属二次合并成唯一天空壳（不是按块叠加），再转 `.sog`；`completed` 中带 `with_background=true` 的 ply/sog 条目。缺该产物会让 SDK 发布校验直接失败，故必须合并而非丢弃。
- **mesh 去重**：分块自带 `mesh_after_merge`，与 SDK 训练后的 `gs_train mesh` 重复；检测到宿主契约（`--progress-file` / `--cancel-event`）且传了 `--partition-mesh*` 时直接报错退出（返回 2），不静默忽略。
- **踩坑**：交付态数据集把 mask/深度/法向存进 `.gs/c0|c1|c2`，分块准备阶段原先只镜像明文 `masks/`、`depths/`、`normals/`，导致每块缺监督、训练初始化即失败；`prepare.cpp` 现镜像 `.gs`（硬链接，不额外占盘），区域掩码也写进 `.gs/c0`。
- **全流程实测**（`packages/Geosun-3DGS-SDK-1.2.4-Windows-x64-20261222b` + `pipeline-mesh` + 原始 `.pro`/`Image`/`pos`/`pos_ENH`/`las`，输出 `work/sdk-e2e-lanqiu-20261222b`，退出码 `0`）：

| 阶段 | 耗时 | 产出 |
| --- | --- | --- |
| 预处理 | 6m09s | `dataset/`，536 相机（`.gs` 三组各 536 文件） |
| 分块训练（2 块，全局预算 42705） | 21m00s | `splats.ply` 584.5 MB（9,011,849 高斯）、`splats_with_background.ply` 584.9 MB（9,018,888 高斯，天空壳 +7,039） |
| mesh | 17m59s | `osgb/` 128 瓦片 / 768 层级文件 / 1.38 GB，4,625,905 顶点 / 9,044,526 面 |
| 合计 | 46m19s | `completed_iterations = 30000`，`has_background = true` |

- **迭代预算口径**：每块 `iterations = max(50 × 本块帧数, round(30000 × 本块帧数 / 536))`；本块帧数含 `ring_fraction=0.1` 借来的邻块帧，两块为 400 / 363，故合计 `42705`（≈ `30000 × 763/536`）大于整场景基准。`completed_iterations` 仍报整场景基准 30000，与单次训练语义一致。
- **清理**：成功/失败/取消均删除 `_partition_tmp_*`（数据集根下，`running.lock` 判活）；宿主被强杀时由 SDK 失败路径删除整个 `.dataset.pending` 一并收掉；两者同时被强杀或断电时靠下次同目录运行的启动扫描兜底，不接受为此增加常驻看守进程。
- **阈值**：测试期 `kAutoPartitionCameraThreshold = 500`，全流程通过后按计划改回 `1500`，重打 `GeosunSplat-1.2.4-delivery-20261222c` 与 `Geosun-3DGS-SDK-1.2.4-Windows-x64-20261222c`（536 相机因此走单次训练，强制分块需显式 `partition-train`）。
- **未做**：块级 checkpoint 复用（中断即所有块重训）、SDK 侧显式「允许分块」开关、单次训练与 2 块的同场景 A/B（时间/显存/接缝）。

---

## 28. 公园场景：阈值 1500 下的分块训练、mesh 挂起排查与单次路径回归（`公园场景`，2026-12-23）

- **分块训练**（`packages/Geosun-3DGS-SDK-1.2.4-Windows-x64-20261222c` + `pipeline-mesh`，输入 `公园场景` 的 `.pro`/`Image`/`pos`/`pos_ENH`/`las`）：
  - 预处理注册 **1841** 相机，命中 `1841 cameras > auto-partition threshold 1500`，切 **5 块**（`max_images=500`），迭代 34250 / 29900 / 27750 / 28950 / 24050，合计 **144900**（≈ 整场景基准 × 含环帧数占比）。
  - 训练 18:33:02→19:43:37（**70 分 35 秒**，exit 0），产物 `splats.ply` 1656.2 MB / **25,539,664** 高斯、`splats_with_background.ply` 1656.7 MB / **25,547,453** 高斯（天空壳 +7,789），scratch 自动清理。
- **mesh 挂起（未复现）**：该次 mesh 阶段在 `Unwrapping` 起点停死 13 小时——CPU 增量 0、33 线程全等待（27 `Wait,UserRequest` + 5 `Wait,Unknown`）、GPU 13%、显存 12.7 GB。用同一份 `splats.ply`、同一份数据集、同一组 SDK 参数复跑，网格在 **1 小时 40 分 45 秒**内正常完成（四面体化 10 s、采样 12m34s、上色 1m08s、减面 4m46s、读照片 13m47s、解包 42m54s、烘焙 25m25s），退出码 0。**结论：不是数据必然触发，也不是确定性死锁，属不可复现的瞬时阻塞**；交付上按「允许失败、不允许无限挂起」处理（无进展超时方案待定，本次未实现）。
- **排查中发现的交付缺陷（未修，仅记录）**：交付构建把 `LOG_INFO` 编译为空（`logger.hpp` 中 `GSPLAT_DELIVERY_MODE` 只保留 `LOG_ERROR`/`LOG_CRITICAL`/`LOG_DELIVERY`），网格链路的每块/每级解包耗时、`log_phase_mem` 内存快照、xatlas 危险输入告警（非数值顶点、重复顶点面）在交付包中**全部不可见**，导致现场只能看到阶段标签。
- **单次路径回归**：同一包里对 536 相机的篮球场跑 `train --format both`，**不触发分块**，直接 `Training started (30000 iterations)`，产出四件套（`splats.ply` 410.6 MB、`splats.sog` 74.3 MB、`splats_with_background.ply` 411.1 MB、`splats_with_background.sog` 73.4 MB），`completed_iterations=30000`、`has_background=true`、无 pending/scratch 残留。结论：阈值 1500 下 ≤1500 相机与改动前行为一致。
- **资源峰值（下一步治理的起点）**：`Sampling views` 阶段显存峰值 **22.4 / 24.5 GB**、进程 RSS 24 GB、系统提交 43 GB；`Baking texture` 显存 17.2 GB、RSS 12.6 GB；`Unwrapping` RSS 5–13 GB。目标交付基线为 **12 GB 显存 / 24 GB 内存**，当前采样阶段直接超出，需要在采样与烘焙两处降低峰值。

---

## 29. 公园场景 mesh 内存治理第一轮：四项改动实测（`公园场景`，2026-12-23）

- **输入**：`work/sdk-e2e-park-20261222c/splats.ply`（25,539,664 高斯）+ 同目录 `dataset`（1841 相机）；对照为同输入旧跑 `work/meshmem-park`，本轮为 `work/meshmem-abc`。
- **四项改动**（`GeosunSplat` `splat_mesh.cpp` / `adaptive_sample.*` / `headless_runner.cpp`）：
  1. **点云去 double 中间数组**：法向参与运算后只保留单精度副本，`cam_pts` 仍为 double。
  2. **`evaluate_occ` 分段 D2H**：下载按 `kDownloadChunk = 1<<23` 元素分块，不再申请整幅 `sample × view` 大小的宿主缓冲。
  3. **采样属性降精度**：`carve / solid / closest` 改 `__half`、`view_count` 改 `unsigned short`（写入时夹到 ±60000）。
  4. **mesh 阶段释放 Trainer**：`run_headless_mesh` 取到 model/cameras 后即 `release_trainer()`，仅 checkpoint 恢复路径保留。
- **阶段峰值对照**（MB，RSS / PrivateUsage / GPU used）：

| 阶段 | 旧 `meshmem-park` | 新 `meshmem-abc` | Δ（RSS / priv / GPU） |
| --- | --- | --- | --- |
| setup_trainer | 878 / 6840 / 6824 | 876 / 6833 / 6824 | −2 / −7 / 0 |
| mesh_start | 876 / 6832 / 6824 | 877 / 6833 / 6802 | +1 / +1 / −22（tracked 2360 → **84**） |
| sample_begin | 3673 / 12075 / 9480 | 3482 / 9489 / 7090 | −191 / −2586 / **−2390** |
| sample_view0 | 4911 / 19555 / 15702 | 4719 / 15877 / 12224 | −192 / −3678 / **−3478** |
| sample_cloud | 4469 / 19988 / 16576 | 4277 / 16278 / 13066 | −192 / **−3710** / **−3510** |
| before_simplify | 12768 / 22764 / 8206 | 12192 / 19889 / 5908 | −576 / −2875 / −2298 |
| after_simplify | 4982 / 12241 / — | 4405 / 9359 / 5908 | −577 / −2882 |
| mesh_done | 4699 / 12565 / — | 4798 / 10397 / 6652 | +99 / −2168 |
| after_unwrap | 7174 / 14687 / 8534 | 6592 / 11806 / 6236 | −582 / −2881 / −2298 |
| tex_start | 7205 / 13800 / 7384 | 6623 / 10923 / 5086 | −582 / −2877 / −2298 |
| tex_views | 11214 / 20358 / 10134 | 9266 / 15960 / 7740 | −1948 / −4398 / −2394 |
| tex_plan | 8763 / 16332 / 8566 | 6819 / 12001 / 6236 | −1944 / −4331 / −2330 |
| tex_leveling | 11475 / 19194 / 8566 | 9538 / 14871 / 6236 | −1937 / −4323 / −2330 |
| tex_batch_0 | 12584 / 24835 / 12822 | 11985 / 21621 / 10428 | −599 / −3214 / −2394 |
| tex_batch_4 | 13638 / 25969 / 12886 | 13052 / 23027 / 10492 | −586 / −2942 / −2394 |
| tex_batch_7 | 14884 / 27350 / 12982 | 14310 / 24189 / 10460 | −574 / −3161 / −2522 |
| tex_batch_8 | 15365 / 26602 / 11766 | 14769 / 23164 / 9116 | −596 / −3438 / −2650 |
| tex_done | 14877 / 25884 / 11766 | 14281 / 22674 / 9116 | −596 / −3210 / −2650 |
| after_texture | 10496 / 21351 / 11766 | 9911 / 18153 / 9116 | −585 / −3198 / −2650 |
| **全程峰值** | **15365 / 27350 / 16576** | **14769 / 24189 / 13066** | **−596 / −3161 / −3510** |

- **逐项归因**：`sample_begin` 这条探针正好在样本属性数组已分配、尚未投票时，只有改动 3 生效，GPU 9480 → 7090（−2390 MB，理论 154.7M × 9 属性 × 2 B + `view_count` 2 B ≈ 3.1 GB）；改动 4 的硬读数是 tracked 2360 → 84 MB，但机械表只降 22 MB（释放块被 caching allocator 缓存），其收益体现为 Adam 一阶矩不再与采样/烘焙叠加；改动 1+2 共同构成宿主私有内存下降（`sample_view0/sample_cloud` priv −3.7 GB，其中分段 D2H 占主要部分，两者未做单点隔离）。
- **产物一致性**：**690,509,926 texel / 47,267 页 / 89.8% 被看到 / 94.9% 取本面自身像素**（旧 `690.5M / 47,250 / 89.7%`）；`mesh.ply` 14,328,751 顶点 / 28,465,920 面；`osgb` 512 瓦片 / 3072 层级文件。页面与 texel 规模在页边界重排范围内一致，几何与纹理质量指标无退化。
- **烘焙段峰值构成**（LEDGER 实测）：几何缓冲 3.03 GB 常量（vertices 744 + normals 744 + uvs 496 + uv_source 248 + faces 459 + colors 186 + face_error 153）；**页 JPEG 累积 264 → 2642 MB（逐批单调增长，是烘焙段 priv 爬升的唯一单调项）**；mask 缓存 1434 MB（批间常量）；每批 GPU 缓冲 `splat_mesh` 4163 MB（52 B/texel × 80M texel 批）。`kPageBytesPerTexel = 0.6` 的预检估算相对实测 **4.01 B/页 texel（4.47 B/被看到 texel）** 偏低约 6.7 倍，需按实测修正。
- **未做**：烘焙段降峰（页 JPEG 落盘、批内再分块、mask 缓存缩容）尚未实施；交付构建未重打。

---

## 30. mesh 内存治理第二轮：烘焙页落盘（篮球场对照，2026-12-23）

- **改动**：烘焙页不再留在 RAM，改为编码后即写入输出目录旁的 scratch 文件（`PageStore`，`splat_mesh.cpp`），导出时按页回读（ply 与 osgb 两处）；`kPageBytesPerTexel` 由 `0.6` 改为 `1.0`，语义改为「scratch 预估占盘上限」，从 RAM 预检里移除；预检日志增打 scratch 路径与卷剩余空间。
- **对照场景**：篮球场（`work/lanqiu-single-c/splats.ply` + `work/lanqiu-ds-c`，536 相机、6,332,244 高斯），输出 `work/lanqiu-spill`。选它是因为旧公园数据集（`work/sdk-e2e-park-20261222c`）已删、公园原始数据又换了源（见下方「输入变更」），同输入 A/B 只能在篮球场上做。
- **阶段峰值**（MB，RAM / priv / GPU；页 ledger 为本轮 scratch 累计字节）：

| 阶段 | RAM / priv / GPU | 页 ledger |
| --- | --- | --- |
| mesh_start | 881 / 2555 / 2560 | — |
| sample_cloud | 1915 / 6331 / 5294 | — |
| before_simplify | 3680 / 6880 / 3320 | — |
| after_simplify | 1461 / 3711 / 3320 | — |
| after_unwrap | 2257 / 4759 / 3578 | 0 |
| tex_start | 2213 / 4363 / 3020 | 0 |
| tex_plan | 2304 / 5081 / 3642 | 0 |
| tex_batch_0 | 4361 / 11346 / 7770 | 255 MB |
| tex_batch_2 | 4433 / 11149 / 7706 | 675 MB |
| tex_batch_3 | 4436 / **11413** / 7706 | 905 MB |
| tex_batch_4 | 4050 / 7141 / 3898 | 923 MB |
| tex_done | 3948 / 7039 / 3898 | 923 MB |
| **全程峰值** | **4441 / 11413 / 7770** | **923 MB（磁盘）** |

- **结论**：页从 255 → 923 MB 的全程增长不再进入 priv（`tex_batch_0..3` 稳定在 11.1–11.4 GB），priv 峰值与页总量脱钩，§29 里「页是烘焙段唯一单调项」的问题已消除；预检按新口径报「约 5.1 GB RAM + 1.7 GB scratch」，实测 scratch 923 MB（`1.0 B/页 texel` 相对实测 `0.51 B/页 texel` 保守约 2 倍）。
- **产物一致性**：`mesh.ply` 4,656,472 顶点 / 9,057,289 面、536 视图；`osgb` 128 瓦片 / 768 层级文件；12,133 页 / 322,141,129 texel，89.5% 被看到、94.6% 取本面自身像素。相对 §27 同场景（4,625,905 / 9,044,526、128/768）顶点 +0.66%、面 +0.14%，瓦片与层级一致，差异在自动 texel 与采样 half 夹取（±60000）范围内。
- **发现并修复的交付缺陷**：首次跑完导出后 `work/lanqiu-spill` 残留 `geosunsplat-mesh-pages-*.bin` 923.2 MB——`teardown_and_exit()` 走 `flush_and_exit`，栈上的 `SplatMesh` 不被销毁，`PageStore` 析构永不执行。改为导出读完后显式 `release_mesh_pages()`（删除失败打 `LOG_WARN`，不再静默）。该修复后的复跑在解包段（tile 106/128）以 `0xC0000005` 崩溃，当时并行跑着交付构建与打包（内存压力）；尚未在无并发负载下复验，改用交付包 E2E 一并验证。
- **输入变更（影响后续可比性）**：公园原始数据 `D:\库闵凡3dgs实验数据\公园场景`（1841 对）已废弃并删除，改用 `D:\库闵凡3dgs实验数据\Project_job3-11181144\Project_job3-11181144`（`公园.pro` + `Image\L,R` 各 2197 张、按 `0000~0004` 分子目录、`公园_CameraPos_C2E.txt`/`_pos.txt`/`_pos_ENH.txt`、`ResultOut\公园.las`；另有 `Image\M` 24840 张不参与重建）。相机计数单位是**单张影像**（L、R 各算一台），实际注册 4308 台、11 块（见 §31），不是按 2197 对估算的 5 块；产物规模大于旧基线，**不能与 §28/§29 的 1841 相机数字直接横比**。

---

## 31. 交付包端到端回归：篮球场 + 公园新数据（页落盘内存治理验收，2026-12-23～12-24）

- **验收对象**：`packages/Geosun-3DGS-SDK-1.2.4-Windows-x64-20261223`（含 `c248f6f1a` 页落盘与 `67fbd934f` scratch 释放），宿主 `geosun_sdk_example.exe`，`--runtime-root` 指向该包 `runtime`；两场均走 `pipeline-mesh`（预处理 → 训练 → mesh）。
- **篮球场单次路径**（`work/sdk-e2e-lanqiu-20261223`，536 相机，不触发分块）：train `30000` 迭代 exit 0，四件套 410.5 / 74.3 / 411.0 / 73.4 MB，`6,330,083` / `6,337,011` 高斯（天空壳 +6,928）；mesh exit 0，`4,639,654` 顶点 / `9,028,327` 面 / 536 视图，128 瓦片 / 768 层级文件，`osgb` 897 文件；`geosunsplat-mesh-pages-*` 与 `*.pending` 残留均为 **0**（§30 的 scratch 泄漏缺陷在交付构建上确认已修）。
- **公园新数据全流程**（`work/sdk-e2e-park-20261223`，`公园.pro` + `Image\L,R` 各 2197 张）：

| 阶段 | 实测 |
| --- | --- |
| 预处理 | `4734.8 s`（步 1–9：`3.8 / 604.2 / 331.3 / 419.1 / 817.9 / 193.8 / 424.2 / 71.1 / 1859.6 s`），注册 **4308 / 4394** 张影像（98.0%） |
| 分块训练 | `4308 cameras > auto-partition threshold 1500` → **11 块**，迭代 `31350 / 34350 / 26400 / 27250 / 25300 / 29050 / 22300 / 20250 / 16650 / 14450 / 15550`，合计 **262,900**；`5678.8 s`（1 小时 34 分 39 秒），11 块全部 exit 0 |
| mesh | `11,353 s`（3 小时 09 分）：四面体化 10 s、采样 22m27s、上色 2m37s、减面 5m49s、读照片 31m22s、二次上色+减面 3m18s、解包 43m01s、烘焙 **2h17m54s**、osgb 导出 2m35s |
| 合计 | `25,390 s`（7 小时 03 分）|

- **产物**：`splats.ply` 2185.1 MB / **33,695,029** 高斯、`splats_with_background.ply` 2185.6 MB / **33,702,831**（天空壳 +7,802）、`splats.sog` 384.6 MB、`splats_with_background.sog` 376.9 MB；`mesh.ply` **18,081,091** 顶点 / **36,144,279** 面 / **4308** 视图；`osgb` 512 瓦片 / 3072 层级文件（3585 个 `.osgb`、7049.4 MB）。`dataset` 31.5 GB（`images` 4308 张 21.7 GB、`.gs` 12924 文件 9.4 GB、`sparse` 450.8 MB）。
- **残留与清理**：`geosunsplat-mesh-pages-*` **0**、`*.pending` **0**、`.dataset.pending` 分块 scratch 已由 `[partition] removed scratch` 删除；输出根目录只剩 `dataset` / `logs` / `osgb` 与四件套。
- **内存侧的局限（本轮未取得公园峰值）**：交付构建把 `LOG_INFO` 编译为空（§28 已记录），`MEM [`/`LEDGER [` 探针在交付包内不可见，因此公园这次**没有直接峰值读数**，direct 峰值仍以 §30 篮球场诊断构建为准（全程 4441 / 11413 / 7770 MB，页 ledger 923 MB 全落盘）。间接论据：公园面数 36.14M 是篮球场 9.06M 的 **4.0 倍**，按 §30 实测 `0.51 B/页 texel` 与同比例 texel 量估算，烘焙页 scratch 应在 **3.5 GB 量级**——若仍留 RAM，烘焙段 priv 会从篮球场的 11.4 GB 抬到 ~15 GB；本次在 24 GB 卡上完整跑完、无 OOM、无 scratch 残留，说明页落盘在 4 倍规模下仍把内存与页总量解耦。
- **质量侧可比性**：公园输入已换代（§30「输入变更」），**没有同输入的旧基线可做 A/B**；本轮公园只能确认功能性不退化（98.0% 注册、四件套齐备、几何/瓦片规模与 28–36M 面量级自洽、无残留）。真正的数值对照仍是篮球场：§30 同场景相对 §27 顶点 +0.66% / 面 +0.14%，瓦片与层级完全一致。
- **观察项（未修）**：每个训练 worker 结束后固定打印 3 行 `cuDevicePrimaryCtxRelease failed: 4`（篮球场单次路径同样出现，退出码均为 0），属既有的 CUDA 主上下文释放提示，不影响产物；交付构建的阶段耗时与页/texel 统计仍不可见（需诊断构建才能取数）。

---

## 32. 分块触发条件评估：相机数 vs 高斯预算（讨论结论，代码未改，2026-12-24）

- **现状**：自动分块只看相机数（`main.cpp` 读 `images.bin` 计数，阈值 `kAutoPartitionCameraThreshold = 1500`）；高斯预算由 `scene_policy` 独立推导，与分块判定无耦合：`max_cap = clamp(min(3×geom_point_count, 12000×训练图数, cap_vram), 1.5M, cap_vram)`，`cap_vram = clamp((VRAM−2.5)×1.8M, 4M, 24M)`。
- **代入本轮两次 E2E 的 `scene.dat` 头部实测值**：

| 场景 | registered | geom_point_count | 3×geom / 12000×训练图 / cap_vram | max_cap |
| --- | --- | --- | --- | --- |
| 公园（§31） | 4308 | 59,916,187 | 179.7M / 45.2M（训练图 ~3769，`test_every=8` 扣评估帧）/ 24M | **24M** |
| 篮球场（§31） | 536 | —（未留存） | — / 6.43M / 24M | **6.43M**（`cap_views` 撞顶） |

- **结论一（否决拟议的双条件）**：拟改为「>1500 图 **且** 预算 >15M」。图数 >1500 时 `cap_views ≥ 18M > 15M`，且本线 `geom_point_count` 来自 LAS、恒为亿级（公园 59.9M），`3×geom` 从不参与 min，因此该条件与现状**等价**；唯一新增分支是 `geom < 500 万点` 或显存 <10.8 GB 的主机，而后者恰是更该分块的机器，AND 会把它放成单次训练，方向相反。**不改**。
- **结论二（15M 缺乏依据）**：按 §1 LFS 实测斜率（7.7M 高斯 → 16.5 GB / 13.6 GB 总占用，约 2 GB/百万高斯，含渲染与评估缓冲），15M ≈ 30 GB，24 GB 卡放不下；要定「单次安全线」必须先 `GSPLAT_NO_AUTO_PARTITION=1` 强制单次实测，不能拍数。
- **结论三（减少块数的正解不在触发条件）**：真正控制切碎程度的是 `max_images`（现 500，公园 4308 图 → 11 块）。提到 800–1000 预计降到 5–6 块，代价是每块预算 `max_cap × share × budget_scale(2.0)` 变大、显存更紧；另注：公园合并后 33.7M 高斯 > 单次预算 24M，正是分块侧 `budget_scale = 2.0` 放大的结果，横比预算时须扣掉这一项。
- **未做**：触发条件与 `cap_vram` 保持现状。`max_images` 默认值随后由应用层 `500` 改为 `600`（与 `tools/partition` 库默认对齐，GeosunSplat `f63c652f8`），据此重打了 `GeosunSplat-1.2.4-delivery-20261224` 与 `Geosun-3DGS-SDK-1.2.4-Windows-x64-20261224`；**块数的实际变化与每块显存尚未实测**（按 4308 图估算约 8 块，原 11 块）。