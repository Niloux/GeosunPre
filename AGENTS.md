# GeosunPre 协作约定

原生 C++17/CUDA 双鱼眼 + LAS 预处理工程，直接产出交付包服务下游 `GeosunSplat` 3DGS 训练（训练参数由 `GeosunSplat` 内置默认值经运行时 `scene_policy` 读取 `scene.dat` 自适应推导），并由 `GeosunEval` 执行夜间基准验真。保持主线单一、简洁可改，算力与产物规模匹配训练器实际需求。

## 构建、运行与打包
- 编译：`tools/windows/build.ps1`（Ninja Release，保持 `/W4` 无新增警告；支持 `-Tests`、`-Delivery`、`-Configure`）。
- 日常运行：`run.ps1`；独立运行包与 3DGS SDK 打包：`package.ps1`（调用 `tools/windows/package-sdk.ps1`，默认要求 clean `HEAD`）。
- `input/` 与 `models/` 严格只读；已有 `work/`、`output/`、`packages/` 目录不覆盖、不擅删。
- 验证按改动范围取最小充分闭环（编译、`check`、`--stage` 或独立 `export`）；主链路变更或明确要求时跑实景全流程，输出到 `work/<场景>-<后缀>` 等新目录并**保留在本地**供检查或下游试训。
- 关键实验的基线对比、指标变化与取舍结论统一追加记录在 `docs/experiments.md`（固定单文件维护，不零散新建临时报告）。

## 设计与契约
- 模块间直接传递 C++ 类型，JSON 仅用于配置、元数据和报告；几何计算用双精度 `double`，密集计算用 CUDA/TensorRT，图像、特征与 LAS 处理保持有界内存。
- 保留输入检查、几何验收与 `check` 回读校验；监督主线为稀疏实测 LAS 射线深度（`las_verified_sparse_v1`）+ 解耦稠密法向（`las_surfel_robust_v3`）与室外 4 段语义掩码（`255` 实心 / `192` 过渡 / `128` 天空 / `0` 忽略，封闭室内为 `{0, 255}`）。

## 文档路由
- 外部硬契约：`docs/input.md`（输入规范）、`docs/models.md`（模型包）、`docs/output.md`（COLMAP/PLY/`scene.dat`/卷帘/交付态 `.gs/` 契约）、`docs/deployment.md`（独立运行包与命令行用法）。
- 内部流程与记录：`docs/reconstruction.md`（重建流程）、`docs/supervision.md`（深度/法向监督与 `LasDriftWarp`）、`docs/cache.md`（缓存格式）、`docs/experiments.md`（实验演进账本）。
