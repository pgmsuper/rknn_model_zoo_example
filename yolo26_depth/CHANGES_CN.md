# YOLO26 Depth 调整记录

## 1. 目的

本示例基于 RKNN Model Zoo 的通用 ONNX 转换流程，补充了 Ultralytics YOLO26
深度估计模型在 RKNN-Toolkit1 和 RV1126 上的兼容处理。模型输出为单通道米制深度图，
不包含目标框、类别或置信度。

## 2. 相比通用官方示例的调整

| 项目 | 调整内容 |
| --- | --- |
| 新增工程 | 增加 `yolo26_depth` 的 Python 推理、C++ 推理、CMake 和使用文档。 |
| ONNX 导出 | 要求固定输入尺寸，使用 `opset=11`、`simplify=True` 和 `dynamic=False`。 |
| ConvTranspose | 将支持的 `kernel=2`、`stride=2`、`pad=0` ConvTranspose 改写为等价的 `Conv + Reshape + Transpose`，绕过 Toolkit1 的形状推理异常。 |
| Resize half_pixel | 增加 `--legacy-tf-resize`，将静态整数倍率的双线性 `half_pixel Resize` 改写为等价子图，避免旧 TensorFlow 依赖。 |
| Pad 备用模式 | 增加 `--legacy-tf-resize-no-pad`，用于 Toolkit1 不能构建 `Pad(mode=edge)` 的环境。该模式保持深度图内部区域一致，但边缘带可能略有差异。 |
| 静态元数据 | 改写后再次进行 ONNX 形状推理，并为新增的 Conv、Reshape 和 Transpose 中间张量写入类型和静态形状。 |
| Build dataset | FP 和量化构建均传入 `--dataset` 图像列表，满足 Toolkit1 的输入元数据构建要求。 |
| 量化流程 | 深度任务优先使用 FP 模型验证数值范围；U8 默认使用 Toolkit1 稳定的 `normal` 校准算法。Toolkit1.7.1 的 `mmse` 无法处理本模型注意力子图，可能在校准时以 `Mul` 或 `Softmax` 形状异常失败。RV1126 支持 Toolkit1 混合量化，可将少量误差敏感张量提升为 `dynamic_fixed_point-i16`。 |
| 校准集检查 | U8 构建时输出实际校准图像数量；少于 100 张时提示风险。仓库内 4 张样例图仅用于冒烟测试，不能用于深度精度校准。 |
| mini500 下载 | 增加 `download_coco_val2017_mini500.py`，从 `coco-val2017-mini500.csv` 下载 500 张图片到同名目录，并生成 `calibration_dataset.txt`。 |
| 校准路径解析 | `convert.py` 在传入 Toolkit1 前生成绝对路径校准清单，兼容从 `python/` 或仓库根目录启动转换。 |
| KL 校准检查 | 新增 `validate_calibration_dataset.py`，用准备后的 ONNX 图逐张验证校准图片是否产生 NaN/Inf，并输出可直接用于转换的绝对路径有效清单。 |
| 混合量化 | 新增 `hybrid_quantize.py`：`step1` 生成 Toolkit1 混合量化配置及中间文件，编辑 `customized_quantize_layers` 后用 `step2` 导出混合精度 RKNN。 |
| 深度头 FP32 配置 | 新增 `configure_hybrid_precision.py`，自动将 4 个深度输出头卷积配置为 `float32`，其余层保持 Toolkit1 默认 U8，并在改写配置前备份。 |
| 自动敏感算子选择 | `hybrid_quantize.py auto` 先构建普通 U8 并调用 `accuracy_analysis`，读取逐层 `cosine_norm`，自动将低于阈值的误差敏感算子设置为 FP，其余算子保持 U8，然后直接导出混合 RKNN。 |
| 深度输出候选 | 深度输出子图和深度 head 不再无条件保留为 FP，仅在 `cosine_norm` 或 `eculidean_norm` 超过阈值时参与统一排序；`--max-fp-layers` 限制全部 FP 层数量，层名只用于报告和同严重度排序。 |
| 多指标敏感算子 | 自动选择同时检查 `cosine_norm` 和 Toolkit1 报告中的 `eculidean_norm`，按两者更严重的归一化误差排序，避免漏掉余弦相似度正常但数值幅度误差较大的算子。 |
| 算子量化专项文档 | 新增 `OPERATOR_QUANTIZATION_CN.md`，集中保存 ONNX 算子改写、U8 校准、逐层误差分析、混合量化、已知 Toolkit 问题和精度验证方法。 |
| 算子量化速记文档 | 新增 `OPERATOR_QUANTIZATION_QUICK_CN.md`，用简化流程、口诀、命令和错误速查表说明算子量化与精度优化。 |
| 算子名称匹配保护 | 自动混合量化改为精确匹配优先，仅允许明确 Toolkit alias 回退；配置键冲突、多候选匹配或重复导出层名时立即停止，避免错误算子使用错误精度。 |
| WSL 精度分析目录 | 自动模式检测 `/mnt/<盘符>` 路径，改用 WSL 原生 `/tmp` 保存 Toolkit1 快照，避免 `Invalid cross-device link` 和 `Operation not permitted`。 |
| 重复快照容错 | Toolkit1.7.1 对等价图节点生成重复 `.npy` 文件名时，若逐层文本报告已经生成，自动流程忽略快照异常并继续选择敏感算子。 |
| 终端报告捕获 | Toolkit1 未落盘逐层报告时，自动捕获 `accuracy_analysis` 输出中的 `cosine_norm` 行，写入 `individual_qnt_error_analysis_captured.txt` 后继续混合量化。 |
| 深度输出 | 保存伪彩色深度图和 16-bit 毫米深度 PNG。 |
| 加载与推理计时 | Python 输出模型加载和完整 `model.run()` 耗时；C++ 输出模型加载耗时及 `rknn_run()` NPU 执行耗时。 |

## 3. 推荐 RV1126 转换命令

```shell
python convert.py yolo26n-depth.onnx rv1126 fp \
    yolo26n-depth_fp.rknn \
    --legacy-tf-resize-no-pad \
    --dataset ../../yolov8/model/dataset.txt
```

确认 FP 模型输出正确后，再使用代表性部署图像列表转换 U8 模型。

## 4. U8 精度下降处理

全 U8 RV1126 部署时，深度输出是连续回归值，不能直接套用检测模型的少量
COCO 校准图。当前转换脚本默认使用稳定的 `normal`，建议准备至少 100 张来自实际相机和实际
预处理流程的图片，覆盖近、中、远距离，以及目标曝光和光照范围：

```shell
python convert.py yolo26n-depth.onnx rv1126 u8 \
    yolo26n-depth_u8_normal.rknn \
    --legacy-tf-resize-no-pad \
    --dataset /path/to/depth_calibration_images.txt \
    --quantized-algorithm normal
```

RKNN-Toolkit1.7.1 的 `mmse` 在本模型的注意力子图上会发生 `Mul` 或 `Softmax` 形状
错误，因此不要将它作为 RV1126 的候选。可以在独立验证集上测试 `kl_divergence` 或
`moving_average`，并以实际深度误差选择结果，不要只根据伪彩色图比较。若 `normal` U8
仍无法达到所需米制误差，RV1126 可以使用 Toolkit1 混合量化：运行
`hybrid_quantize.py auto`，脚本会先执行普通 U8 的逐层精度分析，只将
`cosine_norm` 较低的少量敏感算子设置为 FP，其余保持 U8，再自动导出模型。也可以运行
`step1` 后手动编辑配置，将精度分析或 Toolkit 建议的少量敏感张量设置为
`dynamic_fixed_point-i16` 或 `float32`，再运行 `step2` 导出模型。若代表性校准和混合量化后仍
不能达标，应使用已验证的 FP 模型、QAT 或更量化友好的深度网络。

## 5. 验证范围

- ONNX 准备脚本通过语法检查。
- ConvTranspose 和整数倍率 Resize 改写后的 ONNX 图通过 ONNX checker。
- 2 倍和 4 倍 Resize 的参考推理已验证；无 Pad 备用模式的非边缘区域与原始
  `half_pixel Resize` 一致，差异仅来自正常浮点舍入。
- 未在当前主机执行实际 RV1126 RKNN build 或板端推理，需在目标 Toolkit 和设备上复测。
