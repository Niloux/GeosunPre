# GPU 模型契约

固定 TensorRT 10.13.3.9，支持通过 `--gpu INDEX` 或环境变量 `GEOSUN_GPU_DEVICE` / `GSPLAT_GPU_DEVICE` 选择 CUDA 设备（未指定时自动选取算力 ≥ 8.0 的最优 GPU）；按阶段加载释放模型，主程序直接调用 C++ API。运行库为 `models/runtime/nvinfer_10.dll`，运行包不包含 ONNX parser、builder resource、Python 或原始权重。

## 默认准备流程

在项目根目录执行：

```powershell
.\run.ps1 prepare-models
```

默认向 `models/` 准备五个引擎，检测器支持动态宽高，不需要指定原图分辨率。匹配器主干为 FP16，Softmax、Reduce 和 Normalization 层，以及最终投影、相似度和匹配评分保留 FP32，所有浮点输入输出保持 float32；geometry（Spirula `geometry-base.sswp`，ViT-B `patch=16` + DPT + 全分辨率分支，Apache-2.0）默认允许 FP16 内部计算并固定解码头与 `scale_head` 为 FP32，输入为静态 `B=1`、`1008×1008` 单次全鱼眼/letterbox RGB/255 图像，直接输出 6 路原始前向张量（剔除冗余 `rays` 通道，使用精标鱼眼射线）；grounding（Spirula `masks-small.sswp`，ViT-S `patch=16` + DPT + 全分辨率分支，Apache-2.0）同样采用静态 `B=1`、`1008×1008` RGB/255 输入，输出 9 类像素概率图 `probs`。全部 5 个模型的权重均自动从固定版本下载并按 SHA256 校验，无需手动申请检查点。`run.ps1` 使用本机引擎，`package.ps1` 自动生成或复用跨 GPU 的交付引擎。

首次准备下载固定权重、导出 ONNX 并构建 TensorRT 引擎；完整且兼容的模型包在真实推理校验后复用。同 GPU 上更换照片分辨率、横竖方向或宽高比不需要重建模型（`geometry` 与 `grounding` 在输入宽高比 `> 1.05` 时自动居中填充中灰 `(128,128,128)` letterbox 并在解码期按内容矩形裁回）。更换 GPU、模型协议或精度时需指定新的输出目录。

## 模型接口

`manifest.json`：`tensorrt`=`10.13.3.9`、`gpu`、`hardware_compatibility`、`matcher_precision`、`matcher_score_precision`、`geometry_precision`（默认 `fp16`）、`grounding_precision`（默认 `fp16`）、`matcher_max_batch`（默认 `8`）、`detector_profile`、`descriptor_size`、`max_features`=3072、`descriptor_dimension`=256、`geometry_size`=1008、`geometry_source`（model、release `v2026.12.15`、license `Apache-2.0`、`weight_sha256`）、`grounding_size`=1008、`grounding_classes`=`["person","vehicle","animal","sky","water","glass","mirror","screen","valid"]`、`grounding_source`（model、release `v2026.12.15`、license `Apache-2.0`、`weight_sha256`）与 `models`。各模型记录 `inputs`/`outputs` 名称数组、参考 `shapes` 与引擎 `sha256`；检测器 `shapes` 为 `[1,3,-1,-1]`，matcher 第一维为动态批大小 `-1`（profile `min=1, opt=8, max=8`），geometry 与 grounding 为静态 `[1,3,1008,1008]`。`matcher_score_precision` 记录最终评分精度，默认 FP16 主干搭配 FP32 评分。`hardware_compatibility` 为 `none` 或 `ampere_plus`；`gpu` 始终记录构建 GPU。

`detector_profile` 按 `[宽,高]` 记录 `min=[16,16]`、`opt=[1152,1536]`、`max=[1536,1536]`。`opt` 只用于 TensorRT 编译优化，不限制原图尺寸。

| 引擎 | 输入 | 输出 |
| --- | --- | --- |
| detector | `image` float32 `[1,3,H,W]` RGB/255 | `logits` float32 `[1,1,H,W]` |
| descriptor | `image` float32 `[1,3,784,784]`；`keypoints` `[1,N,2]` | `descriptors` float32 `[1,N,256]` |
| matcher | `ka`/`kb` float32 `[B,3072,2]`；`da`/`db` `[B,3072,256]`；`mask_a`/`mask_b` float32 `[B,3072]` | `matches` int32 `[B,3072]`；`confidence` float32 `[B,3072]` |
| geometry | `image` float32 `[1,3,1008,1008]` RGB/255（近方直缩 / 宽图灰边 letterbox） | `normal` float32 `[1,1008,1008,3]`（单位 OpenCV 法向）；`logd` `[1,1008,1008]`；`sky` `[1,1008,1008]`；`see_through` `[1,1008,1008]`；`valid` `[1,1008,1008]`；`log_scale` `[1]` |
| grounding | `image` float32 `[1,3,1008,1008]` RGB/255（主点居中方形鱼眼 ROI，宽图灰边 letterbox） | `probs` float32 `[1,9,1008,1008]`（9 类 sigmoid 概率：`person`/`vehicle`/`animal`/`sky`/`water`/`glass`/`mirror`/`screen`/`valid`） |

`geometry` 与 `grounding` 均基于 `tools/models/ssnet.py` 精确解析 Spirula 格式 3 `.sswp`（zstd 压缩）权重导出：骨干为 `patch=16` ViT（`63×63 = 3969` 个 patch token 与 5 个不旋转前缀 token：`cls` + 4 `storage_tokens`），使用 `vit.rope_embed.periods` 2D 分半 RoPE 及显式 4D `plain_attention` 使 TensorRT Myelin 自动融合 FP16 FMHA；`geometry` 导出时对原始法向通道按残差约定 `(nx, ny, nz - 1.0)` 归一化为 HWC 单位向量，丢弃未使用的 `rays` 通道并在 TensorRT 构建时固定 `/model/head/`、`/model/scale_head` 及输出后处理为 FP32；`grounding` 固定 `/model/head/` 与末尾 `Sigmoid` 为 FP32，以 `person`（0）与 `sky`（3）驱动硬掩码，`vehicle`/`animal`（1/2）写入可移动候选 `64` 经 `StaticMasks` 多点表面正向运动证明判定，`mirror`（6）写入 `96` 屏蔽 SfM 镜面虚像，其余类别保留在引擎输出与 `check-models` 诊断报告中（透明玻璃两态保护交由 `geometry-base` `see_through` 通道处理）。

检测最长边缩放到 1536，各边向下取 8 的倍数；3000×4000 输入对应 W=1152、H=1536，4000×3000 对应 W=1536、H=1152，1920×1080 对应 W=1536、H=864，均使用同一引擎。范围约束作用于缩放后的检测输入，原图无需限制为这些尺寸；短边缩放后小于 16 时明确报错。原图与 `.pro` 标定尺寸仍须一致。

检测和描述使用双三次预处理，避免重复模型内归一化。GPU 实现使用 22 位整数系数，横向和纵向各自舍入并截断为 uint8，再按原规则归一化。

检测输出稠密 logits，原生 CUDA 执行 3×3 NMS，选最多 12288 个候选，用温度 0.5 的局部 softmax 修正子像素。有效域和语义筛选后，用 8×8 网格配额和置信度选最多 3072 个。归一化关键点 `(2x/W-1,2y/H-1)`。

描述采样为双线性 grid_sample、align_corners=false，描述数量动态。匹配保留互为最大值且置信度>0.1 的对应，未匹配为 -1。实际数量 32–3072、Na/Nb 可不同；张量补零到 3072，有效前缀掩码为 1，其余为 0。自注意力、交叉注意力及双 softmax 均屏蔽补齐项，补齐项不改变有效特征的数学归一化。仅保存实际前缀结果。TensorRT 执行上下文采用 `kUSER_MANAGED` 策略并在每次输入形状变化后通过 `updateDeviceMemorySizeForShapes()` 按实际形状分配/复用激活工作区（避免首次 `B = 1` 或小尺寸推理按最大 profile 预占显存）；matcher 在运行时通过引擎 profile 查询最大支持批大小 `MaxBatch`（可用显存低于 5 GiB 时收敛至不超过 4，静态旧包退回 1）；构建与 `check-models` 均包含 matcher `B = 2` 动态批一致性与形状校验。名称及类型须与表格一致。

固定权重来源：

- [LoMa](https://github.com/davnords/LoMa/tree/8fb59c458f2a2ef44314f462467b229c27786bf0)：LoMaB、DeDoDe-G。
- [DaD](https://github.com/Parskatt/dad/releases/tag/v0.1.0) 检测器。
- [DINOv2](https://github.com/facebookresearch/dinov2)：ViT-L/14。
- [spirula-vision-models](https://github.com/harry7557558/spirula-vision-models/releases/tag/v2026.12.15)（`v2026.12.15`，Apache-2.0，许可文件见 `dependencies/licenses/spirula-vision-models.txt`）：
  - `geometry-base.sswp`（155.8 MB），SHA256 `a31e9b75d768f1090abd5570541ca3a6339dde5b7a6e9ba75f4b01a120054dd8`。
  - `masks-small.sswp`（46.2 MB），SHA256 `3f1e9b65abfbe493df284b7079071b42ca46851c9228e402eda47d84f874ccb1`。

需要手动导出 ONNX 或指定引擎参数时，可调用 `tools/windows/prepare-models.ps1`。它默认生成针对构建 GPU 的引擎。

## ONNX 发布包

权重→ONNX 与 GPU 无关，只需在开发机做一次；ONNX→引擎随 GPU 变化。将前者冻结为完整五模型发布包，其他机器构建引擎时不再下载任何权重或源码：

```powershell
.\tools\windows\prepare-models.ps1 -OnnxBundle packages/onnx-bundle-v2
.\tools\windows\prepare-models.ps1 -Models models/other-gpu -OnnxFrom packages/onnx-bundle-v2
```

`-OnnxBundle` 总是从固定权重重新导出全部五个模型（`detector`、`descriptor`、`matcher`、`geometry`、`grounding`），不接受 `-Models`、`-OnnxFrom`、`-MatcherPrecision`、`-GeometryPrecision`、`-HardwareCompatibility`；输出目录已存在时报错。包内含 `onnx/` 五个单文件 ONNX、`references/` 导出时的 PyTorch 输入输出、`images/` 两张验证照片及 `onnx-bundle.json`（来源版本、检测器范围、max_features、`geometry_size`、`grounding_size`、`grounding_classes` 及全部文件 SHA256）。作为 `-OnnxFrom` 的发布包保持只读。导出同样经 `.pending` 目录校验后发布。

`-OnnxFrom` 指向发布包时先校验清单与全部 SHA256，默认用包内照片验证，并用包内参考数据完成全部五模型的 PyTorch/TensorRT 逐模型精度比对，门限与首次导出相同。构建仍需项目内 Python、PyTorch 与 TensorRT 环境，但完全离线且无需原始权重。

## 自定义参数

按目标设备或精度调整准备参数，使用新目录：

```powershell
.\tools\windows\prepare-models.ps1 -Models models/other-gpu -OnnxFrom models
.\tools\windows\prepare-models.ps1 -Images "D:/照片/A.JPG","D:/照片/B.JPG"
```

- `-Models`：输出目录，默认 `models`。完整且兼容的包检查清单、引擎 SHA256、推理 DLL 与真实推理后复用，不重建；GPU、动态范围、匹配精度、模型输出契约或校验值不符时报错，应指定新目录。
- `-OnnxFrom`：可传已有模型目录、`onnx/` 目录或五模型 `-OnnxBundle` 发布包。五个单文件 ONNX 的名称、float32 输入与输出契约必须与当前协议一致；发现旧协议（如 4 输出 `geometry.onnx` 或 4 输出 `grounding.onnx`）时明确拒绝或从固定权重重新导出。
- `-HardwareCompatibility`：`none`（默认）或 `ampere_plus`。`none` 引擎只用于构建 GPU 同型号；`ampere_plus` 使用 TensorRT AMPERE_PLUS 兼容级别，一套引擎可在任意算力 ≥ 8.0 的 GPU（RTX 30/40/50、A 系列等）上运行，代价是部分优化策略不可用。构建 GPU 本身须算力 ≥ 8.0。修改级别时使用新目录，并在真实场景比较耗时与几何质量。
- `-MatcherPrecision`：`fp16`（默认）、`fp32` 或 `tf32`，用于显式调整匹配引擎的计算精度。TF32 允许 Tensor Core 矩阵乘法。模型清单保存该选择。修改精度时使用新目录，并用真实场景检查最终几何质量。
- `-GeometryPrecision`：`fp16`（默认）或 `fp32`，用于选择 `geometry` 引擎的内部计算精度。FP16 模式下，`/model/head/`、`/model/scale_head` 及输出单位归一化与 sigmoid 固定为 FP32，浮点输入输出保持 float32，模型清单记录所选精度。
- `grounding` 默认 `grounding_precision = "fp16"`，主干 ViT 与 DPT 在 FP16 下融合 FMHA，`/model/head/` 与输出 `Sigmoid` 固定为 FP32（静态 `B=1` 引擎约 62 MB，单帧推理 ~20–63 ms）。
- 当 `-OnnxFrom` 指向同 GPU、TensorRT 版本的完整模型包时，复用接口、精度及校验值匹配的引擎。matcher 或 geometry 精度变化时重建对应引擎。有 PyTorch 参考输出时：
  - matcher：匹配索引必须完全一致，置信度相对 L2 误差在 FP16 下 < 1%，在 FP32 和 TF32 下 < 0.5%。
  - geometry：在两张验证照片上比较 PyTorch FP32 与 TensorRT：`logd` 差 p99 < 0.01、法向夹角 p99 在 FP16 下 < 2°（FP32 下 < 1°）、`sky` / `see_through` / `valid` 概率差 p99 < 0.02、`log_scale` 绝对差在 FP16 下 < 0.01（FP32 下 < 0.005）。
  - grounding：在两张验证照片上比较 PyTorch FP32 与 TensorRT：9 类 `probs` 差 p99 < 0.02，且 `0.5` 阈值翻转率（`sign_flip_rate`）< 0.5%。
- `-Images`：两张真实验证照片；默认使用固定 LoMa 源码包中的 `0015_A.jpg` / `0015_B.jpg`。验证包括检测器动态宽高及边界、五模型有限输出及形状、描述子数量 32 / 127 / 3072、匹配有效数量不等、补零值变化不影响有效结果、同图匹配。

使用自定义目录时，运行指定 `--models`，打包指定 `-Models`。复用 ONNX 可以省去权重导出；更换 GPU 时仍需在目标 GPU 上重新构建并校验引擎。

更换场景尺寸无需重编译。使用新模型时另建 work。

## 缓存与校验

脚本自动准备项目内 uv（下载前强制校验固定 SHA256）、Python 3.11.13、PyTorch 2.8.0（CUDA 12.8 索引，搭配 `nvidia-cuda-runtime-cu12==12.9.79`）、ONNX、zstandard 与 TensorRT，均缓存于 `.cache/model-prepare/`，不修改系统 Python。首次需要联网；缓存完整后可离线准备与校验。

新模型在同级 `目录.pending/` 中准备，通过验证且 Python 进程退出后，由 PowerShell 改名为目标目录，避免进程中的 Windows 文件占用阻止发布。中断后相同请求复用已完成的 ONNX 和引擎；已有完整清单的 `.pending` 包重新校验后直接发布。参数或导出脚本变化时拒绝混用未完成目录。保留原始权重、已有模型和运行成果。新目录包含清单、`engines/`、`runtime/`、`onnx/` 与 `preparation.json`；打包仅携带运行资源。

DaD 的 ImageNet 归一化留在检测图内；描述图不增加归一化，并固定 784×784 对应的 DINO 位置编码。匹配图在自注意力、交叉注意力和双 softmax 中屏蔽补齐项。检测与描述引擎允许 FP16 内部计算，匹配与几何引擎精度由准备参数确定；所有浮点输入输出保持 float32。原生 `check-models --models MODELS --image FILE` 依次运行检测、描述和匹配，检查形状、有限值与同图匹配；再运行 6 输出 `geometry`，检查契约、形状、有限值、单位法向、`[0, 1]` 概率范围、`log_scale` 范围及内容区 `valid >= 0.5` 过半；再运行 9 类 `grounding`，检查契约、`[1, 9, 1008, 1008]` 形状、有限值、概率范围、`valid` 均值 ≥ 0.5 并报告 9 类内容占比 `grounding_class_shares`。运行时明确拒绝不匹配当前 6 输出 `geometry` / 9 类 `grounding` 契约的旧模型包、与当前 GPU 型号不匹配的 `none` 模型包，以及算力低于 8.0 的 GPU 加载 `ampere_plus` 模型包。
