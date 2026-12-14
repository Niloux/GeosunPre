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

