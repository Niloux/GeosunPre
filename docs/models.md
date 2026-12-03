# GPU 模型契约

主程序使用自研原生 C++17/CUDA 算子层（`src/nn/`，链接 `CUDA::cudart` 和 `CUDA::cublasLt`，要求 NVIDIA GPU 算力 ≥ 8.0 / `sm_80+`），按阶段在 GPU 0 上加载并释放自定义 64 字节对齐二进制权重文件 `.gsw`（魔数 `"GSW1"`）。运行包不包含 TensorRT、`nvinfer_10.dll`、ONNX、Python 或原始 PyTorch 检查点，也不再按 GPU 型号单独编译引擎——同一套 `.gsw` 权重包可在任意算力 ≥ 8.0 的显卡上直接运行。

## 默认准备流程

在项目根目录执行：

```powershell
.\run.ps1 prepare-models sam3.pt
```

默认向 `models/` 导出 `weights/{detector,descriptor,matcher,geometry,grounding}.gsw` 五个原生权重文件与 `manifest.json`（总计约 `2.26 GiB`）。运行与验证原则：

- **统一精度策略**：主干卷积、线性层与 FlashAttention 在 `sm_80+` 上以 FP16 Tensor Core（`mma.sync`）执行；Softmax、LayerNorm/GroupNorm、RoPE、双 Softmax 匹配/评分、MoGe 单位法向归一化与尺度/深度重映射、SAM3 相对位置偏置（box RPB）/框精修/语义头及全部模型对外 float32 输入输出保持 FP32。
- **检测器动态分辨率**：`detector` 原生支持动态宽高，无需针对原图分辨率重建模型。
- **DINOv2 自注意力**。MoGe-2 和 DeDoDe-G 的骨干直接读取按 token 排列的 FP16 QKV。每个线程块的 128 个查询共享同一组 K/V 分块，结果按 token 写入，供下一次线性投影直接读取。
- **MoGe-2 geometry**：固定 560×560 方形透视图和 1600 个 ViT token。解码器在加载时重排 3×3 和转置卷积权重，neck 与三个输出头之间传递 NHWC 特征。3×3 复制边界卷积在共享内存中复用输入窗口，以 FP16 操作数做 FP32 累加，并在写出时完成偏置、ReLU 或残差相加。偏移恢复与 LAS 尺度和法向协同对齐由原生监督导出完成。
- **SAM3 grounding**：掩码阶段检测 `["person","shadow","robot","sky"]` 四类前景；检查点 [facebook/sam3](https://huggingface.co/facebook/sam3) 需在 Hugging Face 登录申请。首次准备时传入 `sam3.pt` 路径，按 SHA256 校验后复制到 `.cache/model-prepare/source/sam3.pt`，后续可省略。

首次准备下载固定上游权重并离线打包为 `.gsw`；导出目标已存在时明确拒绝覆盖。更换显卡型号、调整输入照片分辨率、横竖方向或宽高比均无需重新准备模型；修改模型协议、权重格式或固定提示词时须指定新的输出目录。

## 模型接口

`manifest.json` 关键字段：

- `runtime = "native_cuda_gsw_v1"`、`format = "gsw1"`、`min_compute_capability = [8, 0]`
- `detector_profile`（按 `[宽, 高]` 记录 `min = [16, 16]`、`opt = [1152, 1536]`、`max = [1536, 1536]`；`opt` 仅用于基准尺寸参考，不限制原图尺寸）
- `descriptor_size = [784, 784]`、`max_features = 3072`、`descriptor_dimension = 256`
- `matcher_max_batch = 8`、`geometry_max_batch = 8`
- `geometry_size = 560`、`geometry_tokens = 1600`、`geometry_source`（MoGe 提交、模型名与 revision）
- `grounding_size = 1008`、`grounding_mask_size = 288`、`grounding_prompts = ["person","shadow","robot","sky"]`、`grounding_top_k = 20`、`grounding_source`（模型名、`sam3_commit` 与检查点 SHA256）
- `models.<name>`：记录 `file`（`weights/<name>.gsw`）、`inputs`/`outputs` 名称数组、输入参考 `shapes`（`-1` 表示动态维度）及 `.gsw` 文件 SHA256。

| 模型 | 权重文件 | 输入 | 输出 |
| --- | --- | --- | --- |
| detector | `weights/detector.gsw` | `image` float32 `[1,3,H,W]` RGB/255 | `logits` float32 `[1,1,H,W]` |
| descriptor | `weights/descriptor.gsw` | `image` float32 `[1,3,784,784]`；`keypoints` `[1,N,2]` | `descriptors` float32 `[1,N,256]` |
| matcher | `weights/matcher.gsw` | `ka`/`kb` float32 `[B,3072,2]`；`da`/`db` `[B,3072,256]`；`mask_a`/`mask_b` float32 `[B,3072]` | `matches` int32 `[B,3072]`；`confidence` float32 `[B,3072]` |
| geometry | `weights/geometry.gsw` | `image` float32 `[B,3,560,560]` RGB/255 | `points` float32 `[B,560,560,3]`；`normal` float32 `[B,560,560,3]`；`mask` float32 `[B,560,560]`；`metric_scale` float32 `[B]` |
| grounding | `weights/grounding.gsw` | `image` float32 `[1,3,1008,1008]`（主点居中方形鱼眼 ROI 缩放，RGB/127.5−1） | `scores` float32 `[4,20]`；`boxes` float32 `[4,20,4]`；`masks` float32 `[4,20,288,288]`；`semantic` float32 `[4,1,288,288]` |

关键推理约定：

- **grounding**：四个提示 `person`、`shadow`、`robot`、`sky` 的文本特征在导出时固化进 `grounding.gsw`，运行时不含文本编码器；改提示须重新导出到新模型目录。每个提示输出按联合分数（查询分数乘存在分数）降序的前 20 个查询：分数、归一化 cxcywh 框、实例掩码 logits 及语义 logits。导出时将 ViT 2D 旋转位置编码拆解为实数旋转对供原生 `ApplyRopePaired` 执行；DETR encoder/trunk 全局自注意力与解码交叉注意力分别在 FP16 FlashAttention 与 FP32 框偏置/精修链路下运行，并在 `mask_predictor` 前仅收集 top-20 查询以减少显存与计算量。
- **detector 与特征采样**：检测最长边缩放到 1536，各边向下取 8 的倍数（如 3000×4000 → `W=1152, H=1536`；4000×3000 → `W=1536, H=1152`；1920×1080 → `W=1536, H=864`）；短边缩放后小于 16 时明确报错。检测和描述预处理使用 GPU 22 位整数双三次插值（横向与纵向各自舍入截断为 uint8），检测内含 ImageNet 归一化，描述图不重复归一化并固定 784×784 的 DINO 位置编码。
- **关键点、描述与动态批处理**：检测输出稠密 logits 后，原生 CUDA 执行 3×3 NMS（最多 12288 个候选）与温度 0.5 局部 softmax 子像素修正，经有效域与语义筛选及 8×8 网格配额选最多 3072 个归一化关键点 `(2x/W-1, 2y/H-1)`。描述支持动态数量（`32–3072`），使用双线性 `grid_sample`（`align_corners=false`）。匹配保留互为最大值且置信度 `> 0.1` 的对应（未匹配 `-1`），补齐位 `mask=0` 在注意力与双 softmax 中屏蔽且仅写回有效前缀。`matcher` 与 `geometry` 运行上限为 8（当可用显存 `< 5 GiB` 时自动收敛至不超过 4）。

固定权重来源：

- [LoMa](https://github.com/davnords/LoMa/tree/8fb59c458f2a2ef44314f462467b229c27786bf0)：LoMaB、DeDoDe-G。
- [DaD](https://github.com/Parskatt/dad/releases/tag/v0.1.0) 检测器。
- [DINOv2](https://github.com/facebookresearch/dinov2)：ViT-L/14。
- [MoGe](https://github.com/microsoft/MoGe/tree/74fbce054ebed49800de42d0ad0e83495065719a) 源码与 [MoGe-2 ViT-L normal](https://huggingface.co/Ruicheng/moge-2-vitl-normal)：revision `cb0e8bbd6b1e243589717c78e750b1ba4c093acf`，均为 MIT 许可。
- [SAM3](https://huggingface.co/facebook/sam3)：`sam3.pt`，SHA256 `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`，SAM License；模型代码与 BPE 词表取自官方 [facebookresearch/sam3](https://github.com/facebookresearch/sam3/tree/eef6839bcfc3458dd52ea80535dc6bd62aea86b1)（提交 `eef6839bcfc3458dd52ea80535dc6bd62aea86b1`），仅在离线打包 `.gsw` 时使用。

## 手动导出与验证

需要指定输出目录或顺带导出 PyTorch 参考基准用于 `geosunpre_nn_parity` 时，可调用 [prepare-models.ps1](../tools/windows/prepare-models.ps1) 或直接运行 [export_gsw.py](../tools/models/export_gsw.py)：

```powershell
.\tools\windows\prepare-models.ps1 -Models models/custom -Sam3 path\to\sam3.pt
.\tools\windows\prepare-models.ps1 -Models .cache/models-gsw -Sam3 path\to\sam3.pt -ExportRefs
```

- `-Models`：输出目录（默认 `models/`），已存在时拒绝覆盖。
- `-Sam3`：SAM3 检查点路径（`.cache/model-prepare/source/sam3.pt` 已有完整校验副本时可省略）。
- `-ExportRefs`：额外导出 `references/*.gsw`（两张固定验证图 `0015_A.jpg` / `0015_B.jpg` 及全模型 PyTorch FP32 输入/输出参考），供 `geosunpre_nn_parity.exe --models <目录>` 逐层对齐验证。
- `export_gsw.py` 另支持 `--models <名称列表>` 单独重导指定模型、`--write-manifest` 或 `--manifest-only` 重写 `manifest.json`。

运行与交付说明：

- **离线环境缓存**：脚本自动在 `.cache/model-prepare/` 下准备隔离的 uv、Python 3.11.13 与 PyTorch 2.8.0（CUDA 12.8），不依赖 ONNX / TensorRT，不修改系统 Python。首次需要联网下载，缓存完整后可离线打包。
- **原子发布**：新模型先导出到同级 `目录.pending/`，全部 `.gsw` 与 `manifest.json` 写出后再整体改名发布，避免中途失败或文件占用污染目标目录。
- **校验体系**：
  - 开发期可用 `geosunpre_nn_parity.exe --models <目录>` 对照 PyTorch FP32 参考，核验全部 5 模型的输出精度与边界行为（detector 1536×1152/1152×1536/1536×1536 `rel_l2`；descriptor `N=32/127/3072`；matcher `B=1/2`、padding 不变性与同图 `3072/3072`；geometry `B=1/2/7` 深度/法向/掩码/`metric_scale`；grounding 分数误差、掩码 IoU 与语义 `rel_l2`）。
  - 交付及运行时可执行 `geosunpre.exe check-models --models <目录> --image <照片>`：校验 `manifest.json`（`runtime == "native_cuda_gsw_v1"`、`format == "gsw1"`、`min_compute_capability == [8, 0]` 与全部 `.gsw` SHA256）、拒绝算力 `< 8.0` 的 GPU，并依次实跑 `detector`/`descriptor`/`matcher`（含同图匹配 `3072`）、`geometry`（单位法向、正有效深度与过半有效掩码）及 `grounding`（形状、有限值、降序分数与各提示检测数）。
