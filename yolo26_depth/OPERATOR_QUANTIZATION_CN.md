# YOLO26 Depth 算子量化、优化与修改记录

本文保存 YOLO26-depth 在 RKNN-Toolkit1、RV1126 上的算子兼容修改、量化排障过程和
精度优化方法。模型属于单通道深度回归模型，最终评价应使用原始深度数值，不能只看
伪彩色深度图。

## 1. 推荐处理流程

1. 使用固定输入尺寸导出 ONNX，推荐 `opset=11`、`simplify=True`、`dynamic=False`。
2. 先生成并验证 FP32 RKNN，确认预处理、输出尺寸、深度范围和原始 ONNX 一致。
3. 准备真实部署场景的校准集，建议至少 100 张，覆盖近、中、远距离和不同曝光。
4. 使用 `normal` 构建 RV1126 U8 模型。
5. 用独立验证集比较 FP、U8 和 Hybrid 模型的原始深度误差。
6. 如果 U8 误差过大，执行逐层精度分析，将误差敏感算子设置为 FP 或
   `dynamic_fixed_point-i16`，其余算子保持 U8。

不要直接将整个网络设置为 FP，也不要只根据单个输入或伪彩色图判断量化质量。

## 2. ONNX 算子兼容修改

### 2.1 ConvTranspose 改写

RKNN-Toolkit1 加载原始模型时可能出现：

```text
Calc node ConvTranspose output shape fail
TypeError: conv2d_transpose() got an unexpected keyword argument 'dilations'
```

`prepare_rknn_onnx.py` 对满足以下条件的节点进行等价改写：

- `kernel_shape = [2, 2]`
- `strides = [2, 2]`
- `pads = [0, 0, 0, 0]`
- 输入形状固定

改写结果为：

```text
ConvTranspose
    -> Conv
    -> Reshape
    -> Transpose
    -> Reshape
```

该修改用于绕过 Toolkit1 的 `ConvTranspose` 形状推理限制，不改变模型计算语义。
改写后会重新执行 ONNX shape inference 和 checker，并为新增的中间张量补充静态形状。

### 2.2 Resize half_pixel 兼容修改

旧 TensorFlow 环境可能报错：

```text
The half_pixel_centers is setting True, but version of Tensorflow is too low
```

当前提供两种兼容模式：

- `--legacy-tf-resize`：将支持的整数倍率、NCHW、双线性
  `half_pixel Resize` 改写为 edge pad、分组卷积、reshape、transpose 子图，保持完整
  边缘采样规则。
- `--legacy-tf-resize-no-pad`：不使用 `Pad(mode=edge)`，使用卷积原生 padding，避免
  Toolkit1 在 Pad 或 DatabaseMeta 阶段失败。内部区域一致，但边缘可能存在少量差异。

如果使用过早期的 `half_pixel -> asymmetric` 修改，必须从原始 ONNX 重新构建。该修改
会改变插值坐标规则，不适合作为深度精度验证模型。

### 2.3 静态形状和输入元数据

常见错误包括：

```text
Missing static shape for tensor ...
Missing static shapes after ONNX preparation ...
DatabaseMeta.__init__ AssertionError
```

处理原则：

- ONNX 输入和所有新增算子输出必须是固定形状。
- FP 构建也传入 `--dataset`，满足 Toolkit1 的输入元数据生成要求。
- Toolkit1 调用前，将校准清单解析为绝对路径。
- 不要通过修改输入 batch 维度来绕过错误；注意力子图通常包含固定形状约束。

## 3. U8 量化策略

### 3.1 校准集

深度回归对激活范围和输出比例敏感，检测模型常用的少量 COCO 图片通常不够。
校准集应来自实际部署摄像头，并使用相同的预处理流程，至少覆盖：

- 近、中、远距离；
- 室内、室外和不同光照；
- 低照度、过曝和高对比度场景；
- 目标深度范围内的不同物体和背景；
- 真实输入尺寸、颜色通道顺序和归一化方式。

`coco-val2017-mini500` 主要用于转换冒烟测试，不代表真实深度分布。

校准清单中的每一行必须是存在的图片路径。Toolkit1 如果全部找不到图片，会报：

```text
There is no valid data in the dataset
```

可以先用 `validate_calibration_dataset.py` 检查准备后的 ONNX 是否对全部图片产生有限
输出，并使用脚本生成的 `*_onnx_finite.txt`。

### 3.2 校准算法

当前结论如下：

- `normal`：Toolkit1.7.1 在本模型上最稳定，作为 RV1126 默认方案。
- `mmse`：本模型注意力子图可能触发 `Mul`、`Softmax` placeholder 形状错误，不推荐。
- `kl_divergence`：可能产生较大内存占用导致进程被 `Killed`，或因 NaN 报
  `cannot convert float NaN to integer`。先排除 ONNX 输出 NaN/Inf；如果 ONNX 正常，
  仍应视为 Toolkit1 KL 校准限制。
- `moving_average`：可以作为独立实验方案，但必须用独立验证集比较原始深度误差。

不要只因为某个算法能成功导出就认为精度更好。最终应比较：

```text
MAE / RMSE / AbsRel / 有效像素比例 / 深度范围偏差
```

## 4. 算子级精度分析

### 4.1 不能只看 cosine_norm

Toolkit1 的逐层报告通常包含：

```text
eculidean_norm
cosine_norm
eculidean
cosine
```

Toolkit1 将 `Euclidean` 拼写为 `eculidean`，当前脚本兼容该拼写。

自动选择算子时同时使用：

```text
cosine_norm < cosine_threshold
或
eculidean_norm > euclidean_threshold
```

原因是某些算子余弦相似度仍然较高，但绝对数值幅度误差很大。当前脚本使用：

```text
severity = max(1 - cosine_norm, eculidean_norm)
```

作为排序依据。同一算子的多个 reshape、transpose 或 graph alias 会合并，合并时保留
更差的指标，避免只取第一条报告记录。

### 4.2 当前自动混合量化规则

`hybrid_quantize.py auto` 的处理步骤：

1. 准备 RKNN 兼容 ONNX。
2. 构建普通 U8 模型。
3. 运行 Toolkit1 `accuracy_analysis`。
4. 将报告文件名中的下划线层名映射回配置中的真实层名。
5. 读取 `cosine_norm` 和 `eculidean_norm`。
6. 选择满足任一误差阈值的算子。
7. 只保留满足误差阈值的算子。
8. 按严重度统一排序，`--max-fp-layers` 限制全部 FP 层数量。
9. 将深度输出附近的层仅作为候选标记和同严重度排序依据，不再无条件设为 FP。
10. 写入 `customized_quantize_layers`，其余算子保持 U8。
11. 执行 Hybrid Step2 导出 RKNN。

最终输出层也必须经过误差筛选。`attach_*` 可能是 Toolkit1 的输出别名，日志中可能
显示 `is input or output, skip`，因此不能假设单独配置 `attach_*` 就一定改变最终量化
行为。实际应关注它前面的 `Reshape`、`Transpose`、`Conv`、`Exp`、`Pow` 和 `Mul`。

### 4.3 算子名称匹配保护

报告层名和量化配置层名格式不同，脚本会先统一 `.npy`、`:out0`、输出布局和路径
分隔符，再进行匹配。为避免错误映射，当前规则为：

1. 优先使用配置层名精确匹配；
2. 使用规范化后的报告层名精确匹配；
3. 只有 `acuity_mark_perm_N` 或 `rknn_mark_perm_N` 这类明确 Toolkit alias
   后缀才允许回退匹配；
4. 如果一个报告层对应多个配置层，立即报错并停止自动导出；
5. 如果配置中多个层规范化后产生相同匹配键，立即报错；
6. 生成 `customized_quantize_layers` 前检查重复层名。

因此，脚本不会把普通的相似前缀当成同一个算子。例如：

```text
layer_1 不能匹配 layer_10
```

如果发生冲突，应重新执行 Step1，确保 `main_graph.json`、`main_graph.data` 和
`main_graph.quantization.cfg` 来自同一次转换。

### 4.4 推荐命令

```shell
python hybrid_quantize.py auto \
    yolo26n-depth.onnx rv1126 \
    yolo26n-depth_auto_hybrid.rknn \
    --legacy-tf-resize-no-pad \
    --dataset coco-val2017-mini500/calibration_dataset_onnx_finite.txt \
    --analysis-input test.jpg \
    --max-fp-layers 8 \
    --cosine-threshold 0.995 \
    --euclidean-threshold 0.20 \
    --fp-dtype float32
```

参数含义：

- `--max-fp-layers`：全部敏感 FP 算子的最大数量，包括深度输出附近的候选层。
- `--cosine-threshold`：余弦相似度下限。
- `--euclidean-threshold`：归一化欧氏误差上限。
- `--fp-dtype float32`：优先保证精度，代价是模型尺寸和延迟增加。
- `--fp-dtype dynamic_fixed_point-i16`：在误差可接受时降低 FP32 成本。

如果自动模型仍然下降，可逐步增大 `--max-fp-layers`，或将
`--euclidean-threshold` 调低，例如 `0.15`，然后重新构建和测试。最终是否保留某个
算子，最好用独立验证集比较最终深度 MAE、RMSE 或 AbsRel，而不是只看局部报告。

## 5. 已观察到的敏感区域

现有分析结果表明，以下区域对深度输出影响较大：

- `model.23/refine.0` 的卷积、Sigmoid、Add 和 Resize；
- `model.23/refine.1` 的卷积、Sigmoid、Add 和 Resize；
- `model.23/head/head.0`；
- `model.23/head/head.1` 的 ConvTranspose 改写子图；
- `model.23/head/head.2` 和 `head.3`；
- `model.23/Exp`、`Pow`、`Mul`；
- 改写后的 `model.23/Resize_2` Conv、Reshape、Transpose 和最终 output alias。

报告中曾出现以下较大误差：

```text
Sigmoid model.23/refine.0 ... eculidean_norm=0.676830
Conv    model.23/refine.0 ... eculidean_norm=0.502866
Add     model.23/Add_1       eculidean_norm=0.480606
Resize  model.23/Resize_1    eculidean_norm=0.468748
Conv    model.23/refine.1 ... eculidean_norm=0.451502
```

这说明只保留 `ConvTranspose` 或最后 Resize 为 FP 仍可能不够，前面的 refine 分支
也可能已经将误差传递到最终深度输出。

## 6. 精度验证要求

每次构建后至少比较三组模型：

1. 原始 ONNX 或 FP32 RKNN；
2. 全 U8 RKNN；
3. Hybrid RKNN。

使用未参与校准的验证集，并保存原始输出进行比较。推荐记录：

```text
输出 shape
finite 数量和 NaN/Inf 数量
min / max / mean / median
MAE
RMSE
AbsRel
有效深度像素比例
单帧加载时间
单帧推理时间
```

伪彩色深度图只用于观察结构，不能判断深度尺度是否正确。特别要检查：

- U8/Hybrid 是否整体偏亮或偏暗；
- 深度范围是否被截断；
- 远距离区域是否趋于同一数值；
- 边缘是否出现大面积异常；
- 输出是否与 FP 模型存在整体比例偏差。

## 7. 已知 Toolkit 问题

### 7.1 TensorFlow 和 Toolkit 环境

`tensorflow-gpu 1.11.0`、`tensorflow 1.14.0`、`tensorboard` 和 `setuptools` 之间存在
依赖冲突。不要在原环境中直接混装 GPU/CPU TensorFlow。建议为 Toolkit1.7.1 或
Toolkit1.7.5 创建独立 Python 3.6 环境，并确认 TensorFlow、NumPy、ONNX Runtime
版本能够一起导入。

`ImportError: libcublas.so.9.0` 表示 GPU TensorFlow 缺少 CUDA 9.0 运行库。若只做
CPU 转换，应使用与 Toolkit 兼容的 CPU TensorFlow 包，而不是继续安装 GPU 包。

### 7.2 WSL `/mnt` 文件系统

Toolkit1 的精度分析会把 `/tmp` 快照移动到输出目录。在 WSL `/mnt/d` 上可能出现：

```text
Invalid cross-device link
Operation not permitted
Destination path already exists
```

自动脚本会把精度分析输出放到 WSL 原生 `/tmp`，并在报告已生成时忽略重复快照保存失败。
如果手动运行，应删除旧的分析目录或使用新的输出目录，避免等价 graph alias 生成相同
`.npy` 文件名。

### 7.3 Hybrid Step1/Step2 文件

Step1 生成：

```text
main_graph.json
main_graph.data
main_graph.quantization.cfg
```

Step2 必须使用这三份文件，并确保 `customized_quantize_layers` 中的层名来自当前
Step1 生成的配置。不要把旧模型或旧配置与新 ONNX 混用。

## 8. 相关脚本

- `python/prepare_rknn_onnx.py`：ONNX 算子兼容改写和静态形状处理。
- `python/convert.py`：FP、U8、校准算法和数据集路径处理。
- `python/hybrid_quantize.py`：逐层分析、自动敏感算子选择和 Hybrid 导出。
- `python/configure_hybrid_precision.py`：手动应用保守的深度 head FP32 配置。
- `python/validate_calibration_dataset.py`：检查校准图像对应的 ONNX 输出是否有限。
- `python/yolo26_depth.py`：加载、推理、输出保存和耗时统计。

## 9. 当前结论

1. 先确保 FP32 模型正确，再讨论 U8 精度。
2. 校准集质量通常比校准算法名称更重要。
3. `normal` 是当前 Toolkit1.7.1 的首选稳定方案；`mmse` 不适用于本模型的注意力图。
4. `kl_divergence` 必须先检查 NaN/Inf 和内存，不应作为默认方案。
5. 算子选择不能只看 `cosine_norm`，必须同时检查 `eculidean_norm` 或实际深度误差。
6. 深度输出链路和最终 output alias 也必须经过误差筛选；不能仅凭层名强制设为 FP。
7. 如果混合量化后仍不达标，应考虑 QAT、重新设计深度 head，或直接使用验证过的
   FP32 模型。
