# GeosunPre 独立运行包

Windows x64，需算力 ≥ 8.0 的 NVIDIA GPU（RTX 30/40/50、RTX A 系列等）、建议显存 ≥ 12 GB（推荐 16 GB+），建议驱动 R570 及以上（开发机验证驱动 610.88）。`package.json` 记录版本、提交、`models.runtime`（`native_cuda_gsw_v1`）、`models.min_compute_capability`（`[8, 0]`）和全部文件 SHA256。无需安装 Python、CUDA Toolkit、Visual Studio 或联网。

项目的 `package.ps1` 会编译程序（原生 CUDA 算子层仅链接 `CUDA::cudart` 与 `CUDA::cublasLt`，`cublas64_12.dll` / `cublasLt64_12.dll` 已随 Ceres 依赖一并收集，零新增运行库），打包通用 `sm_80+` 原生 `.gsw` 权重包（`models/manifest.json` 与 `models/weights/*.gsw`），并收集所需运行库和文档（零 TensorRT / `nvinfer_10.dll` 依赖）。将整个运行包复制到目标机器，在包目录打开 PowerShell：

```powershell
.\geosunpre.exe info
.\geosunpre.exe check-models --image "D:/照片/样例.JPG"
.\geosunpre.exe run --project "D:/数据/场景/场景.pro" --images "D:/数据/场景/Image/L" --images "D:/数据/场景/Image/R" --camera-pos "D:/数据/场景/场景_CameraPos_C2E.txt" --pos "D:/数据/场景/场景_pos.txt" --pos-enh "D:/数据/场景/场景_pos_ENH.txt" --las "D:/数据/场景/ResultOut/场景.las" --output "D:/成果/场景"
.\geosunpre.exe check --output "D:/成果/场景"
```

`.pro`、照片目录、CameraPos、两份导航表和 LAS 均由调用方显式给出，程序不自动查找；照片目录可以是 L/R 分目录（重复 `--images`）或平铺目录，规则见 `docs/input.md`。`--output` 必填，可以指向场景内的独立子目录，但不能与照片目录互相包含，也不能包含任何输入文件，例如 `D:/数据/场景/3DGS-1119`。

模型默认读取 EXE 同级的 `models/`；`--models` 可显式指定其他模型包，续跑使用工作目录记录的模型位置。更新程序时从当前源码重新编译并打包，将完整运行包放到新目录。

`info` 显示程序路径、构建版本、GPU 和默认模型目录。`check-models` 使用指定的真实照片执行五个模型，照片仅用于本次检查，不会写入模型或运行包。检测器支持动态宽高，检查报告包含实际检测输入尺寸；换场景分辨率或宽高比无需重建模型。

交付直接写入 `--output` 根目录。默认生产模式在交付发布后删除工作目录 `OUT.work` 及其缓存，中途失败时保留，以相同命令续跑；`--debug` 保留工作目录（默认 `work/<输出目录名>`，或 `--work` 指定），用于续跑单阶段及独立 `export`。输入、配置或模型改变时使用新工作目录，保留已有成果。默认交付有效域裁剪照片（启用静态掩码且光度校准通过时在线性空间完成去暗角、白平衡、安全匀光并以 Q=97 4:4:4 写出且将残余曝光写入 EXIF；关闭静态掩码或监督时保持无损原图/DCT 裁剪）、掩码、连续漫反射光度权重（`weights/`）、鱼眼 COLMAP 模型、50 m 视锥内分档体素漫反射重着色 LAS 初始化 PLY（基准体素 5 cm、上限随自适应 `max_cap` 联动且封顶 250 万点）、注入自动水平 ROI 裁剪框的自适应训练配置（`trainer.json`），以及 LAS 尺度与平面法向协同对齐的 MoGe-2 SSI 深度和法向监督图（默认最长边 1024 px，16 位 SSI 射线深度与 OpenCV 相机系密集法向）；下游需支持 OPENCV_FISHEYE。`--no-ply` 省略 PLY，`--ply-voxel 0.1` 调整基准体素，`--no-las-supervision` 省略监督图，`--no-static-masks` 保留 SAM3 掩码（默认持续人物及误检天空改回静态、室外叠加 MoGe-2 天空 `128` 融合，需要 LAS），`--supervision-models MODELS` 指定含 `geometry.gsw` 的模型包，`--vram-gb` / `--trainer-config` 调整自适应训练配置生成。交付目录直接作为定制 LFS 的训练数据路径；监督深度为沿视线距离，须用 `--gut` 训练。已有调试工作目录可直接 `export --work WORK --output NEW` 生成新交付，保留原交付包。

`run` 默认在 LAS 对齐后执行卷帘快门校正并独立清理稀疏点，再导出通过验收的所选模型；交付照片不做几何去畸变或深度重采样（仅按有效域裁剪及可选线性光度校准匀光）；卷帘校正被采用时另附 `rolling_shutter.json`，未采用的原因见交付目录 `result.json` 的 shutter 及调试工作目录的 `cache/shutter.json`。候选未通过时仍对上一步所选模型继续处理；未采用原因分别见 `cache/shutter.json` 与 `cache/cleanup.json`。

初始匹配包含导航回访候选并结合位置距离筛选检索候选；SfM 默认不在停滞后额外补匹配，而是处理已注册部分，`sfm_repair_rounds` 可设为 `0`、`1` 或 `2`。程序更新后须使用新工作目录。

`native_cuda_gsw_v1` 模型包与具体显卡型号无关，可直接在任意算力 ≥ 8.0 的 NVIDIA GPU 间迁移运行，无需按设备重新编译；算力低于 8.0 时程序明确拒绝加载。完整输入、输出和缓存约定见 `docs/`。
