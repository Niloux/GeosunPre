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
  runtime/
    preprocess/               # 预处理可执行程序、模型与运行库
    trainer/                  # 无头训练器、默认配置与运行库
  examples/
    cpp_host/                 # 独立 CMake C++ 集成示例
  sdk.json                    # 整包版本、双仓提交配对与文件 SHA256 清单
```

## 快速集成

宿主仅需包含 `include/geosun_sdk.hpp`（或 C 头文件 `include/geosun_sdk.h`）并链接 `lib/geosun_sdk.lib`，运行时把 `bin/geosun_sdk.dll` 与完整的 `runtime/` 目录保持在同一相对位置（或通过 `GeosunSdkConfig::runtime_root_utf8` 显式指定 `runtime/` 路径）。

### 三个异步入口

1. `StartPipeline(input, output_dir, train_options)`：从 5 项输入路径 + 左右镜头物理标定结构体（`GeosunCameraCalibration`）完成预处理并训练，产出 `output_dir/dataset/` 与 `output_dir/splats.{ply,sog}`。
2. `StartPreprocess(input, output_dir)`：仅运行预处理，输出可直接用于训练的数据集目录。
3. `StartTraining(dataset_dir, output_dir, train_options)`：基于 GeosunPre 预处理产物目录训练，支持覆写 `iterations`、`cap_max` 与 `export_format`（`PLY` / `SOG` / `PLY_AND_SOG`），不修改原数据集目录。

三个入口共用 `GetStatus`（轮询阶段与迭代进度）、`Cancel`（非阻塞取消，跳过正式导出并保留无半成品）与 `GetResult`（获取产物路径、实际迭代数、实际高斯数、错误码与日志路径）。

### 背景导出规则

- 室内或无天空背景模型：仅导出 `splats.ply` / `splats.sog`。
- 室外含天空背景模型：同时导出无背景前景版（`splats.ply` / `splats.sog`）和含背景版（`splats_with_background.ply` / `splats_with_background.sog`）。

## 编译与运行示例

```powershell
cmake -S examples/cpp_host -B build-example -G Ninja
cmake --build build-example
.\build-example\geosun_sdk_example.exe smoke
```

## 许可与商业分发说明

本 SDK 采用 GPLv3 第 5 条定义的“聚合体（Aggregate）”架构：

- **SDK 外壳与预处理运行时（`geosun_sdk.dll`、`runtime/preprocess/`）**：独立专有组件，仅通过操作系统进程调用和磁盘标准目录与训练器交互；所含第三方库及五模型权重许可证见 `runtime/preprocess/licenses/` 与 `runtime/preprocess/models/runtime/`。
- **独立训练运行时（`runtime/trainer/`）**：`GeosunSplat`（基于 LichtFeld Studio 衍生的独立无头训练与导出可执行程序），遵循 **GNU General Public License v3.0 or later（GPL-3.0-or-later）** 及 **LichtFeld Studio NVIDIA GPU Library Exception v1.0**。完整许可文本及对应源码（Corresponding Source）获取说明见 `runtime/trainer/LICENSE`、`runtime/trainer/LICENSE-EXCEPTION.txt`、`runtime/trainer/THIRD_PARTY_LICENSES.md`、`runtime/trainer/share/GeosunSplat/licenses/` 及 `runtime/trainer/README.md`。
