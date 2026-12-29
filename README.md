# GeosunPre

原生 C++17/CUDA 双鱼眼与 LAS 输入预处理程序，交付包是下游 `GeosunSplat` 3DGS 训练的数据目录。单进程完成语义掩码、LoMa 特征与匹配、自有 SfM、共享鱼眼内参优化、LAS 配准、卷帘快门校正、稀疏点清理、3 通道光度校准匀光、帧级运动模糊权重、漫反射重着色 LAS PLY、稀疏实测 LAS 射线深度与解耦稠密法向监督导出，以及自动 ROI 裁剪框与二进制场景包（`scene.dat` v2）生成。运行不需要 Python、LibTorch、COLMAP、WSL 或联网。

## 开始使用

项目仅支持 Windows x64。安装 Visual Studio 2022 C++ 桌面工具链及 CMake 工具、Windows SDK、CUDA Toolkit 12.8、CMake 3.24 以上。首次使用时在项目根目录准备本机模型（已有 `models/` 可跳过）：

```powershell
.\run.ps1 prepare-models
```

| 用途 | 命令 |
| --- | --- |
| 本地调试 | `.\run.ps1 run <输入参数> --output "D:/成果/场景"`（输入参数见下），自动增量编译并使用本机模型 |
| 发给别人 | `.\package.ps1`，提交源码后执行，自动编译并打包跨显卡模型 |

构建使用 Ninja Release，首次下载固定依赖到 `build/ninja/_deps/`，之后复用缓存。需要单独调整并行数或强制重新配置时，可调用 `tools/windows/build.ps1` 的 `-Jobs` 或 `-Configure`。

首次准备模型下载转换工具和固定权重到 `.cache/model-prepare/`，需要联网及数 GB 下载空间。此后复用缓存。模型准备使用独立 Python 环境，运行程序与独立运行包使用 C++/CUDA/TensorRT。

## 日常运行

```powershell
$in = @('--project', 'D:/数据/场景/场景.pro', '--images', 'D:/数据/场景/Image/L', '--images', 'D:/数据/场景/Image/R',
        '--camera-pos', 'D:/数据/场景/场景_CameraPos_C2E.txt', '--pos', 'D:/数据/场景/场景_pos.txt',
        '--pos-enh', 'D:/数据/场景/场景_pos_ENH.txt', '--las', 'D:/数据/场景/ResultOut/场景.las')
.\run.ps1 run @in --output "D:/成果/场景"
.\run.ps1 run @in --output "D:/成果/场景" --work "work/场景" --debug
.\run.ps1 run --work "work/场景"
.\run.ps1 export --work "work/场景" --output "D:/成果/场景-重新导出"
.\run.ps1 check --output "D:/成果/场景"
.\run.ps1 info
```

输入全部显式给出，不自动查找；照片目录可分 L/R 或平铺，规则见[输入约定](docs/input.md)。新任务必须给 `--output`，交付直接写入其根目录。

本地开发快捷方式：`run.ps1` 额外接受 `--input "D:/数据/场景" [--project 名称.pro]`，按常规 PCC 场景布局（最新 `.pro` 及同名 CameraPos/导航表、`Image/L`+`Image/R` 或平铺 `Image/`、`ResultOut/场景.las` 或根目录 `场景.las`）展开成上述显式参数并打印展开结果，未给 `--output`/`--work` 时默认 `output/<场景目录名>`。该展开只在开发脚本中进行，程序和运行包不接受 `--input`。

**生产模式**（默认）：自动创建的工作目录及缓存放在 `OUT.work`，交付发布并回读校验后整个删除，最后只剩交付目录（显式指定 `--work` 的工作目录默认保留）。中途失败时保留工作目录，以相同命令重跑即可续跑，成功后再删除。交付目录已存在而没有对应工作目录时拒绝重跑。

**调试模式**（`--debug`）：工作目录（默认 `work/<输出目录名>`）及 `cache/` 全部保留，可 `run --work WORK` 续跑或 `--stage` 单独执行阶段，也可用于独立 `export`。模式在首次运行时记入 `state.json`；生产工作目录续跑时加 `--debug` 可改为保留，调试工作目录不会被删除。

交付包含照片（常规环境光光度校准通过时经 `CUDA::nvjpeg` + GPU 融合核在线性空间完成去暗角、白平衡、安全匀光并以 Q=95 源采样匹配 JPEG 写出，不支持的特殊 JPEG 或 >80% 完整尾截断相机图自动记日志回退 `libjpeg-turbo`，主动光场景无损 DCT 裁剪直通；采用卷帘校正时另附读出运动参数）、无损 RLE 掩码（普通态 `masks/{L,R}/*.JPG.gsmk`、交付态 `.gs/c0/{L,R}/*.JPG.gsmk`，`mask_format = "gsmk_rle_v1"`）、鱼眼 COLMAP 模型、50 m 视锥内分档体素漫反射重着色 LAS 初始化 PLY（基准体素默认 5 cm，上限按注册视角/几何规模估算并在 250 万点以内封顶；可选 `--ply-voxel` / `--ply-max-points`）、包含自动 ROI 裁剪框与训练统计的二进制场景包 `scene.dat`（魔数 `GSB1`、v2，保持不变；训练参数与自适应 `max_cap` 由下游 `GeosunSplat` 以内置调优默认值为基线、经 `scene_policy` 结合显存实时推导），以及稀疏实测 LAS 射线深度与解耦稠密法向监督图（`las_verified_sparse_v1` / `las_surfel_robust_v4`）：默认最长边 1024 px，以原生 `GSSUP01` + `Zstd` 压缩格式输出经单次全鱼眼单目几何（`geometry-base`）粗深度与法向一致性验收的无损 16 位稀疏实测 LAS 射线深度（`.gsd`，空洞与被拒像素严格置 `0`）与独立编码的 OpenCV 相机系 2 字节全向八面体全前景稠密法向（`.gsn`）。导出固定为唯一主线（必然执行 `LasDriftWarp → StaticMasks → ValidDomainCrop → ExportLasPly + init_shards → ExportNormalizedJpeg/ActiveLightPassthrough → ExportSupervision(.gsd/.gsn/.gsmk) → DiffuseRecolorer → CheckBundle`；持续出现的人物、有 LAS 表面支撑的天空误检块及封闭室内场景残余天空误检均在掩码里改回静态 `255`；保留开放天空的室外场景保留 `128` 并融合经 `5×5` 腐蚀的单目几何地平线上方无 LAS 天空区（`geo_sky`），再将原 `255` 细分为实心前景 `255`（`Solid Keep`）与过渡前景 `192`（`Transition Keep`）；`masks/` 的 `0` 仅来自人物、固定自遮挡、有效域外与盒外超远景忽略区）。完整结构见[输出约定](docs/output.md)。

监督尺寸、额外几何掩码、显存预算及 `GeosunSplat` 训练示例见[深度与法向监督](docs/supervision.md)。已有调试工作目录可直接导出到新目录，无需重跑重建。

默认阶段为 `prepare → masks → features → matches → sfm → align → shutter → cleanup → export`。配置 `"rolling_shutter": false` 去掉卷帘校正阶段，默认 `true`。这些选择随配置冻结，续跑自动沿用，改变选择须使用新工作目录。

`run --work WORK` 复用已完成阶段并恢复检查点；`run --work WORK --stage 阶段` 单独执行指定阶段，须先完成前置阶段。`prepare` 检查真实输入、相机和导航转换，不加载模型。

阶段产物、配置范围、导航匹配、卷帘快门和验收规则见[重建流程与算法](docs/reconstruction.md)。

默认流程的最终所选模型在 `cache/cleaned.bin`，配准模型保留在 `cache/aligned.bin`，卷帘校正阶段的所选模型在 `cache/shutter.bin`。程序更新后使用新工作目录。

`run.ps1` 增量编译后启动 `build/ninja/bin/geosunpre.exe`，启动日志和 `info` 显示程序路径、构建版本及时间；全链路支持通过 `--gpu INDEX` 或环境变量 `GEOSUN_GPU_DEVICE` / `GSPLAT_GPU_DEVICE` 指定 CUDA 设备（未指定时自动选择满足算力 ≥ 8.0 的最优 GPU）。运行时通过 `HardwareProfile` 自动探测本机逻辑/物理核数、总/可用 RAM、单卡 SM 与显存，`configs/default.json` 中 `"workers": 0`、`"ba_workers": 0` 默认按实机能力自适应解析（显式正整数仍可覆盖），并记录在 `state.json` / `result.json` 的 `runtime.hardware_profile`。运行时动态库随构建与打包自动同步 `nvjpeg64_12.dll` 等 CUDA 组件。

## 模型与工作目录

默认模型目录为项目根目录下的 `models/`，TensorRT 固定为 10.13.3.9：

```text
models/
  manifest.json
  engines/{detector,descriptor,matcher,geometry,grounding}.engine
  runtime/nvinfer_10.dll
```

匹配器默认 FP16，Softmax、Reduce 和 Normalization 层保留 FP32；所有浮点输入输出保持 float32，matcher 支持动态批推理（默认最大批大小 `8`）。原图按最长边 1536 缩放后送入动态检测器，横图、竖图及不同分辨率共用同一模型包。geometry 为 Spirula `geometry-base`（Apache-2.0，FP16 固定 `B=1`、`1008×1008` 单次全鱼眼直推），供默认稀疏 LAS 深度验收与解耦法向监督使用；grounding 为 Spirula `masks-small`（Apache-2.0，FP16 固定 `B=1`、`1008×1008` 9 类语义分割），输出 5 级内部 `.gsmk` 掩码缓存（`person`/`sky` 驱动硬掩码，`vehicle`/`animal` 经多点表面正向运动证明区分移动目标与静态停放车，`mirror` 排除 SfM 镜面虚像；透明玻璃保护由 `geometry-base` `see_through` 承担）。两者均全自动下载权重并校验 SHA256，无需手动注册或额外检查点文件。模型准备后自动用真实照片验证动态宽高、五模型输出、动态描述子数量和匹配补零行为。输入范围、设备和精度参数见[模型文档](docs/models.md)。

模型目录中完整且兼容的包会校验后复用。更换 GPU 或匹配精度时使用新模型目录，并用 `--models` 指定；更换图像分辨率不需要重建。新生成的目录同时保留 ONNX 和准备元数据，模型资源不进入 Git。

工作目录保存冻结的输入、配置和模型位置。输入、配置或模型改变时使用新工作目录；续跑使用工作目录中记录的模型。不同请求的交付包拒绝覆盖。缓存格式与实现标记须匹配，详见[缓存约定](docs/cache.md)。

进度在 `state.json`，最终结果在 `result.json`，交付目录也附带一份 `result.json`。`cache/*_profile.json` 和 `cache/sfm.json` 保存前端耗时、BA 收敛、轨迹和几何质量统计，`result.json` 同时保存联合配准各项验收结果。

## 打包部署

交付包面向算力 ≥ 8.0 的 NVIDIA GPU。提交源码后运行：

```powershell
.\package.ps1
```

`package.ps1` 自动增量编译，并从本机 `models/` 的 ONNX 首次生成 `ampere_plus` 引擎，之后按本机模型清单复用缓存。也可以用 `-Models` 指定已准备好的兼容模型。通过五模型检查和文件哈希回读后，默认输出 `packages/GeosunPre-版本-提交-ampere_plus/`（含 `geosunpre.exe`）；附加 `-Delivery` 时输出脱敏黑盒包 `packages/GeosunPre-版本-delivery-ampere_plus/`（含 `gs_pre.exe` 与 `models/index.dat`、`engines/m0..m4.bin`；`gs_pre.exe` 仅保留强制 `--camera-calib` 的 `run` 与 `check-models` 命令）。可用 `-Output` 指定一个新目录，或用 `-Image` 指定用于验证的真实照片。

独立部署时，将整个包目录复制到目标 Windows 机器，按包内 README 运行。独立 EXE 默认读取同级 `models/`，详细说明见[部署文档](docs/deployment.md)。

预处理和训练作为整体 OEM SDK 交付时，训练超参数基线固化为 `GeosunSplat` 默认值（实际迭代步数、`max_cap`、`cropbox` 与掩码/监督开关由运行时 `scene_policy` 读取交付中的 `scene.dat` 与本机显存自适应推导），不再随包携带 `trainer.json`。先分别生成脱敏预处理包（`.\package.ps1 -Delivery`）与同级 `GeosunSplat` 仓库的交付训练器包（`scripts\package-windows-trainer.cmd`，默认产出 `build-delivery\gs_train-sm80-<时间>`），再组装 Windows x64 C++ SDK 发布包：

```powershell
.\package.ps1 -Delivery -SdkVersion 2.0.0 -Preprocess packages/GeosunPre-2.0.0-delivery-ampere_plus -Trainer ..\GeosunSplat\build-delivery\gs_train-sm80-时间
```

`-SdkVersion` 指定 Geosun 3DGS SDK 的发布版本。正式版用 `2.0.0` 这类版本号，候选版用 `2.0.0-rc.2` 这类版本号。默认输出 `packages/Geosun-3DGS-SDK-2.0.0-Windows-x64.zip`、同名解压目录和 `.zip.sha256` 文件。非 `-Delivery` 模式下 `sdk.json` 记录 SDK 版本及两个子包各自的版本、提交与 `package.json` 校验和，并附带 `README.md`；`-Delivery` 模式下省略 `README.md` 与内部提交信息，以脱敏路径记录顶层文件及 `runtime/` 全量文件 SHA256，并在打包门禁中强制校验 `gs_pre.exe` / `gs_train.exe` `ProductVersion` 与 `-SdkVersion` 一致以及二进制无内部路径/敏感标识泄露。发出新包时分配新的 SDK 版本。

`package.ps1` 在 SDK 模式下编译 `geosun_sdk.dll`（静态 CRT `/MT`），原样复制两个子包到 `runtime/preprocess/` 和 `runtime/trainer/`，并附带 `include/`、`lib/`、`examples/cpp_host/`（非 `-Delivery` 另附 `README.md`）。脚本核对文件哈希与提交（交付模式 `-Delivery` 额外审计脱敏目录、二进制敏感串与产物版本），验证五模型与训练器可启动，并在临时目录独立编译运行 `examples/cpp_host` 完成冒烟校验。SDK 集成说明见 [sdk/README.md](sdk/README.md)。

构建依赖使用固定版本；工程内部分为五层单向 CMake 静态库（`geosunpre_base -> geosunpre_model -> geosunpre_io -> geosunpre_stages -> geosunpre_app`），接入 `CUDA::nvjpeg`（运行时依赖 `nvjpeg64_12.dll`）实现 GPU 图像编解码/归一化与大内存机原始 JPEG 热缓存（`RawJpegMemoryCache`）；含可变三维点且 `>= 64` 图的全局 BA 优先由原生纯 FP64 GPU 融合 Schur 引擎（`gpu_ba`：`schur_cols <= 6000` 使用 `GPU_DENSE_SCHUR`，更大规模使用零同步设备侧步进 FP64 PCG + 2 级刚体簇 SPD 粗网格预条件器 + Eisenstat–Walker 动态 forcing 的 `GPU_ITERATIVE_SCHUR`，显存极端不足时无损回退纯 FP64 Ceres `ITERATIVE_SCHUR`）求解，局部及 `< 64` 图 BA 使用 Ceres `SPARSE_SCHUR`/`EIGEN_SPARSE`；图像回退编解码与基础算子采用原生 C++17 + zlib/zstd/libpng/libjpeg-turbo（无 OpenCV 依赖）。Ceres 显式 Schur 补丁由 CMake 自动应用，清空 `build/` 后重新构建同样生效。
