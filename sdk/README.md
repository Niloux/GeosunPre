# Geosun 3DGS Windows x64 C++ SDK

Windows x64 原生 3D Gaussian Splatting SDK，支持将双鱼眼照片与 LAS 点云预处理为可复用数据集，并训练导出前景/含背景 `.ply` 与 `.sog` 高斯模型。

## 运行环境要求

- Windows x64，NVIDIA GPU（Compute Capability ≥ 8.0，如 RTX 30/40/50、RTX A 系列），显存 ≥ 12 GB（推荐 16 GB 及以上），驱动支持 CUDA 12.8（建议 R570 及以上）。
- 无需安装 Python、CUDA Toolkit 或 Visual Studio（仅独立编译 `examples/cpp_host` 示例时需要 CMake + MSVC）。
- **请将 SDK 解压到纯 ASCII 路径**（例如 `D:\GeosunSDK`），确保训练器开启 GPU JPEG 解码。

## 目录结构

```text
Geosun-3DGS-SDK-<version>-Windows-x64/
  include/
    geosun_sdk.h              # 纯 C ABI 头文件
    geosun_sdk.hpp            # C++17 header-only RAII 封装
  lib/
    geosun_sdk.lib            # MSVC 导入库
  bin/
    geosun_sdk.dll            # SDK 动态库（/MT 静态 CRT，不污染宿主运行库）
  runtime/                    # 内部运行时组件
  examples/
    cpp_host/                 # 独立 CMake C++ 集成示例
  sdk.json                    # SDK 版本、ABI 与顶层文件 SHA256 清单
```

## 快速集成

宿主仅需包含 `include/geosun_sdk.hpp`（或 C 头文件 `include/geosun_sdk.h`）并链接 `lib/geosun_sdk.lib`，运行时把 `bin/geosun_sdk.dll` 与完整的 `runtime/` 目录保持在同一相对位置（或通过 `GeosunSdkConfig::runtime_root_utf8` 显式指定 `runtime/` 路径）。多 GPU 主机可通过在 `GeosunSdkConfig` 置位 `flags = GEOSUN_SDK_FLAG_EXPLICIT_GPU` 并填写 `gpu_device_index`（或使用 C++ 封装 `Client::Create(client, runtime_root, gpu_device)`）显式指定 CUDA 设备；未指定时自动选择算力 ≥ 8.0 的最优设备。

### 四个异步入口

1. `StartPipeline(input, output_dir, train_options)`：从 5 项输入路径 + 左右镜头物理标定结构体（`GeosunCameraCalibration`）完成预处理并训练，产出 `output_dir/dataset/` 与 `output_dir/splats.{ply,sog}`。
2. `StartPreprocess(input, output_dir)`：仅运行预处理，输出可直接用于训练的数据集目录。
3. `StartTraining(dataset_dir, output_dir, train_options)`：基于预处理产物目录训练，支持覆写 `iterations`、`cap_max` 与 `export_format`（`PLY` / `SOG` / `PLY_AND_SOG`），不修改原数据集目录。
4. `StartPipelineWithMesh(input, output_dir, train_options, mesh_options)`：一次性完成预处理、训练与模型重建，OSGB 用刚发布的前景 splat（优先 `.ply`，否则 `.sog`）生成，产物为 `output_dir/dataset/`、`output_dir/splats.*` 与 `output_dir/osgb/`。需要“训练完再单独补模型”时仍用 `StartMesh`。
5. `StartMesh(model_path, dataset_dir, output_dir, mesh_options)`：把已有训练产物（高斯 `.ply` / `.sog`）与该模型训练所用数据集重建为带纹理的 OSGB 模型，只交付 `output_dir/osgb/`（中间网格 PLY 不落交付目录）。该步骤与训练相互独立，可在已有预处理 + 训练结果时单独补跑；`mesh_options` 可覆写 `texel_size`、`texture_size`、`lod_levels` 与 `texture_sharpen`（`texture_sharpen < 0` 沿用训练器默认值）。`model_path` 必须是可还原的高斯模型：`.ply` 头需带 `opacity`/`scale_0`/`rot_0` 属性，普通点云或网格 PLY 会被同步拒绝（`GEOSUN_ERR_INVALID_ARGUMENT`），否则训练器只会按点云重新初始化一个模型。

五个入口共用 `GetStatus`（轮询阶段与迭代进度）、`Cancel`（非阻塞取消，跳过正式导出并保留无半成品）与 `GetResult`（获取产物路径、实际迭代数、实际高斯数、错误码与日志路径）。`StartMesh` 与 `StartPipelineWithMesh` 额外提供 `GetOsgbResult`，返回 `osgb_dir`、顶点/面数、瓦片数、层级文件数与视角数。

### 阶段与错误码

- `GeosunTaskStage` 追加 `GEOSUN_STAGE_MESH = 6`；`GetStatus().stage_name` 在 mesh 阶段给出训练器的子阶段名（渲染、融合、展开、烘焙等），`stage_index` 自 1 递增，`stage_count` 在该阶段不可预知时为 `0`。
- `GeosunErrorCode` 追加 `GEOSUN_ERR_INSUFFICIENT_MEMORY = 13`：mesh 重建内存不足时同步上报该码（区别于其他失败的 `GEOSUN_ERR_EXPORT_FAILED`），宿主可据此提示调大体素、限制范围或降低纹理页尺寸。

`GEOSUN_SDK_ABI_VERSION` 升为 `2`；`GeosunTaskResult` / `GeosunTrainOptions` / `GeosunPreprocessInput` 等既有结构体布局不变，旧宿主换用新 DLL 不受影响。

### 背景导出规则

- 室内或无天空背景模型：仅导出 `splats.ply` / `splats.sog`。
- 室外含天空背景模型：同时导出无背景前景版（`splats.ply` / `splats.sog`）和含背景版（`splats_with_background.ply` / `splats_with_background.sog`）。

## 编译与运行示例

```powershell
cmake -S examples/cpp_host -B build-example -G Ninja
cmake --build build-example
.\build-example\geosun_sdk_example.exe smoke
```
