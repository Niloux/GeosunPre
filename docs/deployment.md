# GeosunPre 独立运行包

Windows x64，需算力 ≥ 8.0 的 NVIDIA GPU（RTX 30/40/50、RTX A 系列等）、建议显存 ≥ 12 GB（推荐 16 GB+），建议驱动 R570 及以上（开发机验证驱动 610.88）。`package.json` 记录版本、提交、引擎级别和全部文件 SHA256。无需安装 Python、CUDA Toolkit、Visual Studio 或联网。

项目的 `package.ps1` 会编译程序，准备或复用跨显卡模型，并收集所需运行库（含 `nvjpeg64_12.dll`、`cudart64_12.dll`、`cublas64_12.dll`、`cublasLt64_12.dll`、`cusolver64_11.dll`、`cusparse64_12.dll`、`nvJitLink_120_0.dll` 与 MSVC 运行库）和文档（默认产出 `geosunpre.exe` 独立包；附加 `-Delivery` 产出脱敏黑盒包 `gs_pre.exe`，仅保留强制 `--camera-calib` 的 `run` 与 `check-models` 子命令，省略 `info`/`check`/`export`/`--work`/`--config`/`--debug`、明文文档与 JSON 边车）。默认模型使用 FP16 匹配引擎，并保留关键层的 FP32 计算。运行时通过 `HardwareProfile` 自动探测本机核数、内存与单卡 SM/显存自适应缩放并发及缓存（`configs/default.json` 中 `workers = 0`、`ba_workers = 0`），并在大内存机上启用 `RawJpegMemoryCache` 与 `CUDA::nvjpeg` GPU 图像管线（`nvjpeg64_12.dll` 为必备运行库；对不支持的特殊 JPEG 或 `>80%` 完整尾截断相机图自动记日志回退 `libjpeg-turbo`）。将整个运行包复制到目标机器，在包目录打开 PowerShell：

```powershell
.\geosunpre.exe info
.\geosunpre.exe check-models --image "D:/照片/样例.JPG"
.\geosunpre.exe run --project "D:/数据/场景/场景.pro" --images "D:/数据/场景/Image/L" --images "D:/数据/场景/Image/R" --camera-pos "D:/数据/场景/场景_CameraPos_C2E.txt" --pos "D:/数据/场景/场景_pos.txt" --pos-enh "D:/数据/场景/场景_pos_ENH.txt" --las "D:/数据/场景/ResultOut/场景.las" --output "D:/成果/场景"
.\geosunpre.exe check --output "D:/成果/场景"
```

`.pro`、照片目录、CameraPos、两份导航表和 LAS 均由调用方显式给出，程序不自动查找；照片目录可以是 L/R 分目录（重复 `--images`）或平铺目录，规则见 `docs/input.md`。`--output` 必填，可以指向场景内的独立子目录，但不能与照片目录互相包含，也不能包含任何输入文件，例如 `D:/数据/场景/3DGS-1119`。

模型默认读取 EXE 同级的 `models/`；`--models` 可显式指定其他模型包，续跑使用工作目录记录的模型位置。更新程序时从当前源码重新编译并打包，将完整运行包放到新目录。

`info` 显示程序路径、构建版本、GPU 和默认模型目录（`info`、`check-models`、`run`、`export` 均支持 `--gpu INDEX` 或 `GEOSUN_GPU_DEVICE` / `GSPLAT_GPU_DEVICE` 指定单卡设备）。`check-models` 使用指定的真实照片执行五个模型，照片仅用于本次检查，不会写入模型或运行包。检测器支持动态宽高，检查报告包含实际检测输入尺寸；换场景分辨率或宽高比无需重建模型。

交付直接写入 `--output` 根目录。默认生产模式在交付发布后删除工作目录 `OUT.work` 及其缓存，中途失败时保留，以相同命令续跑；`--debug` 保留工作目录（默认 `work/<输出目录名>`，或 `--work` 指定），用于续跑单阶段及独立 `export`。输入、配置或模型改变时使用新工作目录，保留已有成果。导出固化为唯一主线（必然执行有效域裁剪、静态掩码核验、PLY 初始化与监督导出，已移除 4 个历史旁路开关）：默认交付有效域裁剪照片（常规环境光光度校准通过时经 `CUDA::nvjpeg` + GPU 融合核在线性空间完成去暗角、白平衡、安全匀光并以 Q=95 源采样匹配 JPEG 写出，同时剥离过时原图 EXIF、仅将残余 EV 记入 `manifest.json`；主动光直通时保持无损 DCT 裁剪）、无损 RLE 掩码（普通态 `masks/{L,R}/*.JPG.gsmk`、交付态 `.gs/c0/{L,R}/*.JPG.gsmk`，`mask_format = "gsmk_rle_v1"`；室外 5 段语义：`255` 实心前景 / `192` 盒内过渡前景 / `176` 盒外远景过渡 / `128` 天空 / `0` 忽略，封闭室内严格 `{0, 255}`）、记录在 `manifest.json` 中的帧级运动模糊标量权重（`blur_weight`）、鱼眼 COLMAP 模型、50 m 视锥内分档体素漫反射重着色 LAS 初始化 PLY（基准体素 5 cm、上限按注册视角与几何规模估算并在 250 万点以内封顶；可用 `--ply-voxel` / `--ply-max-points` 调整）、含自动水平 ROI 裁剪框与训练统计的二进制场景包 `scene.dat`（`GSB1` v2 不变；训练参数由 `GeosunSplat` 默认值经 `scene_policy` 推导），以及稀疏实测 LAS 射线深度与解耦稠密法向监督图（默认最长边 1024 px，原生 `GSSUP01` + `Zstd` 压缩格式：`.gsd` 为无损 16 位稀疏实测射线深度，`.gsn` 为 OpenCV 相机系 2 字节全向八面体稠密法向）；下游需支持 OPENCV_FISHEYE。`--supervision-models MODELS` 指定含 geometry 引擎的模型包，`--supervision-mask-dir DIR` 接受 `.png` 或 `.gsmk` 外部排除掩码（同名 `.png` 优先）。交付目录直接作为 `GeosunSplat` 的训练数据路径；监督深度为沿视线距离，`GeosunSplat` 内置 3DGUT 光栅化可直接原生消费。已有调试工作目录可直接 `export --work WORK --output NEW` 生成新交付，保留原交付包。

`run` 默认在 LAS 对齐后执行卷帘快门校正并独立清理稀疏点，再导出通过验收的所选模型；交付照片不做几何去畸变或深度重采样（仅按有效域裁剪及可选线性光度校准匀光）；卷帘校正被采用时另附 `rolling_shutter.json`，未采用的原因见交付目录 `result.json` 的 shutter 及调试工作目录的 `cache/shutter.json`。候选未通过时仍对上一步所选模型继续处理；未采用原因分别见 `cache/shutter.json` 与 `cache/cleanup.json`。

初始匹配包含导航回访候选并结合位置距离筛选检索候选；SfM 默认不在停滞后额外补匹配，而是处理已注册部分，`sfm_repair_rounds` 可设为 `0`、`1` 或 `2`。程序更新后须使用新工作目录。

`ampere_plus` 模型包可直接在上述 GPU 间迁移；算力低于 8.0 时程序明确拒绝加载。使用 `none` 级别的专用模型包时，GPU 型号须与构建 GPU 一致。完整输入、输出和缓存约定见 `docs/`。
