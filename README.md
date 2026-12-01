# RKNN Model Zoo Examples

面向 Rockchip 平台的模型转换、推理与应用示例。各示例支持的平台、环境要求和运行步骤见对应文档。

| 目录 | 内容 |
| --- | --- |
| [yolov8](yolov8/README.md) | YOLOv8 目标检测、模型转换与 Python/C++ 推理 |
| [yolo11](yolo11/README.md) | YOLO11 模型转换与推理 |
| [yolo26_depth](yolo26_depth/README.md) | YOLO26 深度估计、ONNX/RKNN 转换与推理 |
| [yolov8_pose_webgrpc](yolov8_pose_webgrpc/README.md) | 姿态估计 Web 应用示例 |

仓库包含现有 ONNX/RKNN 模型及示例图片。构建目录、Python 缓存、量化分析中间文件和本地校准图片集不纳入版本管理；运行转换前请按各示例说明准备所需数据。

部分示例源自 [Rockchip RKNN Model Zoo](https://github.com/airockchip/rknn_model_zoo) 及各模块 README 中列出的上游项目。使用代码和模型时，请遵守相应上游许可及使用条件。
