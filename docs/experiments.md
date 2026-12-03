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

## 5. 彻底移除 TensorRT 与自研原生 CUDA 算子层及内核微优化（`feat/native-cuda-nn`，2026-12-03）

- **改动概要**：
  1. **自研 `sm_80+` CUDA 算子层与 `.gsw` 权重格式**（[src/nn/](../src/nn/)，仅链接 `CUDA::cudart`）：实现 `mma.sync` Tensor Core GEMM、FlashAttention、Conv2d/ConvTranspose2d、Norm/Resize/GridSample/RoPE/DualSoftmaxMatch/TopKRows 及 SAM3 框相对位置偏置/正弦编码/精修算子；自定义 64 字节对齐二进制权重格式 `.gsw`（魔数 `"GSW1"`）。
  2. **5 模型原生前向与完全去 TensorRT**：原生 C++ 实现 `DaD`、`DeDoDe-G`、`LoMa`、`MoGe-2 ViT-L` 与 `SAM 3` 前向，以 [inference_cuda.cpp](../src/gpu/inference_cuda.cpp) 替换并删除 `inference_trt.cpp`；删除 `tools/models/prepare.py`、TensorRT 头文件依赖与 `DynamicLibrary`，新增 [export_gsw.py](../tools/models/export_gsw.py) 并更新打包与契约文档（5 模型 `.gsw` 总计约 `2,256 MiB`）。
  3. **Pass 1 + Pass 2 原生 CUDA 内核与混合精度流水优化**：
     - [gemm.cu](../src/nn/gemm.cu)：双缓冲 `cp.async` + XOR-swizzle `ldmatrix` `GemmTcF16FastKernel`（`128×128×32` / `64×64×32`，融合 `row_bias`/`ldc`/向量化写回）、`128×128×8` `GemmFp32FastKernel`，以及 `Gemm()` 中混合 `F32`/`F16` 输入自动转 `F16` 进入 Tensor Core 路径。
     - [attention.cu](../src/nn/attention.cu)：寄存器常驻 `FlashAttention-2`（零共享内存 `P` 矩阵、`sKpm` 早跳、对 `kD <= 96` 启用 `cp.async` 双缓冲预取 `K/V`）与 `expf` 在线 softmax。
     - [conv.cu](../src/nn/conv.cu) / [elementwise.cu](../src/nn/elementwise.cu)：SMEM 切片 `DepthwiseConv5x5Kernel`、`1×1` 混合 `F32`/`F16` batched `GemmIntoStrided`、`Im2ColChunk3DKernel`（去 64 位除法）、`256 MiB` scratch 上限、`ConvTranspose2d` 转置权重 + 非重叠直写融合 `Col2ImNonOverlapBiasActKernel`；256 线程单遍 `LayerNormFastKernel`、`SplitQkv`（含 RoPE）、`MergeHeads` 与 32 列合并访存 `DualSoftmaxMatch`。
     - 模型激活流水：DINOv2、SAM 3（含 trunk、FPN、DETR enc/dec `ca_img`/`el.ca`/`seg_ca_`）、DaD、DeDoDe-G、ConvRefiner 与 MoGe 卷积/反卷积内部特征采用 `FP16`，残差流与关键几何/匹配头保持 `FP32`（`LoMa` 保持 `F32` 线性与 FFN 中间层以保证与 PyTorch `idx_diffs=0/3072`）。
- **零 TensorRT 审计、构建、并发与单测**：
  - **残留审计**：扫描 `src/`、`tests/`、`CMakeLists.txt`、`dependencies/dependencies.cmake`、`tools/`、`package.ps1`，`NvInfer|nvinfer|tensorrt|inference_trt|\.engine` 匹配 **`0`**。
  - **构建与单测**：`.\tools\windows\build.ps1 -Tests`（Ninja Release `/W4` + nvcc）**0 错误、0 新增警告**；`ctest` `geosunpre_unit_tests` **`1/1 Passed (4.83 sec)`**（含 `Nn_FastKernelsParity`）。
  - **共享内存并发校验**：`compute-sanitizer --tool racecheck --print-level error .\build\ninja\bin\geosunpre_tests.exe` 返回 **`RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`**。
- **5 模型 PyTorch FP32 对齐与空载 RTX 4090 优化前后实测**（`geosunpre_nn_parity.exe --models .cache\models-gsw`，`ALL PHASE 2 + 3 PARITY CHECKS PASSED`）：

| 模型 | 权重大小 | 优化后实测精度对齐指标 | 优化前耗时 / 峰值 Arena | 优化后耗时 / 峰值 Arena |
| --- | :---: | --- | --- | --- |
| `detector` | `12.71 MiB` | `1536×1152` `rel_l2=0.000190`；`1152×1536` `0.000188`；`1536×1536` `0.000197` | `87.06` / `86.02` / `116.71 ms`；`3066.61 MiB` | **`30.56` / `30.03` / `40.09 ms`**（`2.85–2.91×`）；`1541.11 MiB`（`1536²` `2054.81 MiB`） |
| `descriptor` | `628.41 MiB` | `N=3072` `rel_l2=0.001654`；动态 `N=32/127` `max_abs_diff=0` | `204.77 ms`；`2949.81 MiB` | **`70.20 ms`**（**`2.92×`**）；`2479.43 MiB` |
| `matcher` | `21.83 MiB` | `idx_diffs=0/3072`，`conf_rel_l2=0.002157`（`full`: `0.002431`），padding/identity/B=2 通过 | `35.28 ms`（`B=2`: `50.71 ms`）；`225.75 MiB` | **`14.79 ms`**（`full`: `20.01 ms`，`B=2`: **`26.04 ms`**，**`1.95–2.39×`**）；`192.75 MiB` |
| `geometry` | `639.32 MiB` | `A/B`：`log_depth_p99=0.000384 / 0.000178`，`normal_deg_p99=0.0739° / 0.0785°`，`mask_p99=8.25e-5 / 0.000136`，`scale=0.000223 / 0.000554` | `118.31 / 117.37 ms`（`B=2`: `231.41 ms`，`B=7`: `831.31 ms` / `3356.99 MiB`） | **`46.30 / 46.83 ms`**（`B=2`: **`86.79 ms`**，`B=7`: **`297.01 ms`** / `3927.44 MiB`，**`2.56–2.80×`**） |
| `grounding` | `954.09 MiB` | `A/B`：`score_max=0.001758 / 0.001270`，`mask_iou_min=0.999957 / 0.999954`，`detections=21 / 16`，`sem_rel_l2=0.003734 / 0.001397` | `509.04 / 530.72 ms`；`2731.94 MiB` | **`170.21 / 169.77 ms`**（**`2.99–3.13×`**）；`2635.73 MiB` |

- **CLI 与运行时自检**：`geosunpre.exe check-models --models .cache\models-gsw --image ...0015_A.jpg` 返回 **`"passed": true`**（RTX 4090 CC `[8, 9]`、`identity_matches: 3072`、`geometry_valid_pixels: 220683`、`grounding_detections: {"person": 20, "robot": 0, "shadow": 0, "sky": 1}`）。
- **从零全流程实景对照（`D:\Data\小场景`：`work/小场景-noopencv-v2` TRT 基线 vs `work/小场景-native-cuda-v1` 初版 vs `work/小场景-native-cuda-v3` Pass 2 优化）**：
  - `v3` 阶段耗时明细：`prepare 0.20 s`、`masks 53.50 s`（`grounding` GPU **`48.86 s`** vs `v1` `150.02 s`，`write 72s`）、`features 59.93 s`（`detector 12.03 s` + `descriptor 21.20 s` vs `v1` `34.93 + 60.90 s`）、`matches 55.26 s`（`461` 批 GPU **`52.41 s`** vs `v1` `84.58 s`）、`sfm 41.30 s`、`align 13.39 s`、`shutter 27.83 s`、`cleanup 4.37 s`、`export 178.90 s`（含 `Export static masks 57.12 s`、`supervision 106.87 s` / `moge_estimate` **`96.46 s`** vs `v1` `251.21 s`）。（注：Pass 1 中间态 `work/小场景-native-cuda-v2` 总耗时 `472.33 s`，`check` 通过，本地保留。）

| 指标 | `work/小场景-noopencv-v2` (TensorRT 基线) | `work/小场景-native-cuda-v1` (初版原生 CUDA) | `work/小场景-native-cuda-v3` (优化后原生 CUDA) |
| --- | :---: | :---: | :---: |
| 从零总耗时 | `257.23 s` | `807.00 s` | **`434.71 s`**（相对初版 **`1.86×`**） |
| 4 模型推理主要耗时（GPU/阶段） | — | `grounding 150.0 s` / `det+desc 95.8 s` / `matcher 84.6 s` / `moge 251.2 s` | **`48.9 s`** / **`33.2 s`** / **`52.4 s`** / **`96.5 s`** |
| 注册图像数 / `geosunpre check` | `296/296` / `passed: true` | `296/296` / `passed: true` | **`296/296` / `passed: true`** |
| SAM3 语义统计 (`persons / rim / shadows / clipped / skies / bridges / pockets`) | `539 / 117 / 90 / 30 / 131 / 4124 / 23` | `537 / 113 / 89 / 30 / 131 / 4143 / 24` | `537 / 113 / 89 / 30 / 131 / 4141 / 24` |
| 交付稀疏点数 / 观测数 | `119,908` / `415,614` | `117,729` / `402,445` | **`119,876` / `417,690`** |
| 交付重投影 `median / p90 (px)` | `0.68949 / 1.73262` | **`0.67713 / 1.71473`** | `0.69201 / 1.73787` |
| `align` LAS `point_to_plane_m` `med / p90 (mm)` / `joint` | `6.09 / 20.56` / `accepted` | `6.88 / 21.67` / `accepted` | **`6.00 / 19.51` / `accepted`**（`nearest 19.01 / 54.52 mm`） |
| `shutter` `val (before -> after px)` / `plane_after_m` (`mm`) | `3.88 / 14.25` (`cleanup`) | `1.1080 -> 0.8757` / `3.82 / 13.03` | `1.1333 -> 0.8955` / **`3.83 / 13.18`**（`readout=[-0.04070, 0.03664] s`） |
| PLY 漫反射重着色 / 监督有效深度像素 / `sky_promoted` | `207,573,134` / `550` | `91.38%` / `207,615,939` / `542` | **`91.46%`** (`1,714,883/1.875M`) / **`207,733,733`** / `733` |

- **结论与未验证项**：两轮 CUDA 内核与半精度流水优化使 5 模型单次前向相对初版提速 `1.95–3.13×`，`D:\Data\小场景` 从零端到端耗时由 `807.00 s` 降至 **`434.71 s`**（`-372.29 s`，`grounding`/`detector`/`descriptor`/`moge` GPU 阶段降幅均达 `2.6–3.1×`，剩余占比以图像解码/磁盘写盘/`Export static masks`/`SfM+Shutter BA` 为主），全部 296/296 注册、LAS 对齐精度与 `check` 回读与 TRT 基线持平甚至局部更优。尚未验证 `展厅` / `电力` 实景全流程、`小场景-native-cuda-v3` 下游 3DGS 训练、`package.ps1` 实包产出与 Linux 原生编译。
