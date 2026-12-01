# YOLO26 Depth 算子量化速记版

## 一句话原则

**先 FP，后 U8；先校准，后分析；误差大的算子保留 FP，其余使用 U8。**

## 一、固定流程

```text
导出 ONNX
    ↓
准备 RKNN 兼容 ONNX
    ↓
构建 FP32，确认结果正确
    ↓
准备真实校准集
    ↓
构建 U8
    ↓
逐层精度分析
    ↓
敏感算子设为 FP
    ↓
导出 Hybrid RKNN
    ↓
用独立验证集比较精度
```

## 二、ONNX 必须满足

```text
opset = 11
固定输入尺寸
dynamic = False
simplify = True
```

### 常见算子修改

```text
ConvTranspose
    → Conv + Reshape + Transpose

half_pixel Resize
    → --legacy-tf-resize
或
    → --legacy-tf-resize-no-pad
```

RV1126 推荐先使用：

```shell
--legacy-tf-resize-no-pad
```

## 三、先构建 FP32

```shell
python convert.py yolo26n-depth.onnx rv1126 fp \
    yolo26n-depth_fp.rknn \
    --legacy-tf-resize-no-pad \
    --dataset coco-val2017-mini500/calibration_dataset.txt
```

必须先确认：

- 输出尺寸正确；
- 没有 NaN/Inf；
- 深度范围正常；
- 与 ONNX 结果基本一致。

**FP32 不正确时，不要继续调 U8。**

## 四、校准集怎么选

校准集要尽量接近真实摄像头画面，建议至少 100 张：

```text
近距离 + 中距离 + 远距离
室内 + 室外
明亮 + 暗光
不同目标和背景
真实预处理方式
```

COCO mini500 只适合转换测试，不一定适合深度精度校准。

校准文件每行一个图片路径，路径必须存在。

## 五、U8 推荐算法

```text
首选：normal
谨慎：moving_average
实验：kl_divergence
不推荐：mmse
```

### 原因速记

```text
mmse             → 注意力 Mul/Softmax 形状错误
kl_divergence    → 可能内存过大、Killed、NaN
normal           → Toolkit1.7.1 最稳定
```

U8 命令：

```shell
python convert.py yolo26n-depth.onnx rv1126 u8 \
    yolo26n-depth_u8.rknn \
    --legacy-tf-resize-no-pad \
    --dataset coco-val2017-mini500/calibration_dataset.txt \
    --quantized-algorithm normal
```

## 六、如何选择敏感算子

不要只看 `cosine_norm`，同时看：

```text
cosine_norm
eculidean_norm
```

选择条件：

```text
cosine_norm < 0.995
或
eculidean_norm > 0.20
```

严重度：

```text
severity = max(1 - cosine_norm, eculidean_norm)
```

严重度越大，越优先设置为 FP。

记忆方法：

```text
cosine 看方向
eculidean 看数值大小
两个都要看
```

## 七、推荐混合量化命令

```shell
python hybrid_quantize.py auto \
    yolo26n-depth.onnx rv1126 \
    yolo26n-depth_hybrid.rknn \
    --legacy-tf-resize-no-pad \
    --dataset coco-val2017-mini500/calibration_dataset_onnx_finite.txt \
    --analysis-input test.jpg \
    --max-fp-layers 8 \
    --cosine-threshold 0.995 \
    --euclidean-threshold 0.20 \
    --fp-dtype float32
```

说明：

- `max-fp-layers`：全部保留为 FP 的敏感算子数量；
- 深度输出链路和最终 `attach_*` 只作为候选，不会无条件保留 FP；
- 深度输出候选只有在误差超过阈值时才会进入排序；
- 其他算子继续使用 U8；
- 如果精度仍不够，增大 `--max-fp-layers`；
- 如果仍漏掉算子，将 `--euclidean-threshold` 调低到 `0.15`。

## 八、优先关注的区域

```text
model.23/refine.0
model.23/refine.1
model.23/head
model.23/Exp
model.23/Pow
model.23/Mul
model.23/Resize_2
最终 attach_* 输出
```

深度 head 前面的 `refine` 分支也可能造成误差，不能只把最后一个卷积设为 FP。
最终应按局部误差筛选，再用独立验证集确认是否真正改善最终结果。

## 九、算子名称匹配保护

脚本不会再对所有相似前缀进行模糊匹配，匹配顺序如下：

```text
1. 配置层名精确匹配
2. 规范化后的报告层名精确匹配
3. 仅允许明确的 Toolkit alias 后缀
4. 多个候选时立即停止，不导出模型
```

这样可以避免把 `layer_1` 错配成 `layer_10`，也避免不同算子使用错误的 FP/U8 配置。
如果出现层名冲突，应检查当前 `main_graph.quantization.cfg` 是否与
`main_graph.json`、`main_graph.data` 来自同一次 Step1。

## 十、常见错误速查

| 错误 | 处理 |
| --- | --- |
| `ConvTranspose output shape fail` | 使用准备脚本改写 ConvTranspose |
| `Missing static shape` | 固定 ONNX 输入和中间张量形状 |
| `DatabaseMeta AssertionError` | FP/U8 构建都传入 `--dataset` |
| `half_pixel_centers ... TensorFlow too low` | 使用 legacy Resize 参数 |
| `There is no valid data in dataset` | 检查校准图片路径 |
| `cannot convert float NaN to integer` | 先检查 ONNX 是否有 NaN/Inf |
| `Killed` | 减少 KL 校准内存，优先改用 normal |
| `Invalid cross-device link` | 在 WSL `/tmp` 保存精度分析结果 |
| `Destination path already exists` | 删除旧分析目录或更换输出目录 |
| U8 精度下降 | 增加真实校准集，分析算子并使用 Hybrid |

## 十一、最终检查清单

```text
[ ] FP32 模型正确
[ ] 校准图片路径全部存在
[ ] 校准集接近真实场景
[ ] 使用 normal 做 U8 基线
[ ] 同时检查 cosine_norm 和 eculidean_norm
[ ] 深度 head 和最终输出没有被再次 U8 量化
[ ] 使用独立验证集比较 FP/U8/Hybrid
[ ] 检查原始深度数值，不只看伪彩色图
[ ] 记录模型加载时间和推理时间
```

## 十二、相关文件

```text
prepare_rknn_onnx.py          ONNX 算子兼容修改
convert.py                    FP/U8 转换
hybrid_quantize.py            逐层分析和混合量化
validate_calibration_dataset.py
                              校准数据有效性检查
OPERATOR_QUANTIZATION_CN.md   详细版说明
```
