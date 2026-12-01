# yolo26_depth

## Table of contents

- [1. Description](#1-description)
- [2. Current Support Platform](#2-current-support-platform)
- [3. Export ONNX Model](#3-export-onnx-model)
- [4. Convert to RKNN](#4-convert-to-rknn)
- [5. Python Demo](#5-python-demo)
- [6. Linux Demo](#6-linux-demo)
- [7. Output Files](#7-output-files)
- [8. Compatibility Changes](#8-compatibility-changes)

## 1. Description

This example deploys the Ultralytics YOLO26 depth-estimation model. The model predicts a metric
depth value in meters for every pixel. It is not an object-detection model and does not generate
bounding boxes or class labels.

The ONNX/RKNN model used by this example must have one image input and one single-channel depth
output. The model input size is read from the RKNN model by the C++ demo. For ONNX inference,
specify the exported input size with `--imgsz`.

## 2. Current Support Platform

RK3562, RK3566, RK3568, RK3576, RK3588, RV1126B, RV1109, RV1126, RK1808

## 3. Export ONNX Model

Install a recent Ultralytics package, then export a fixed-shape ONNX model. The example below
uses a 640x640 input. Use the same shape for model conversion and Python inference.

```shell
pip install -U ultralytics
yolo export model=yolo26n-depth.pt format=onnx imgsz=640 opset=11 simplify=True dynamic=False
```

`RV1109`, `RV1126`, and `RK1808` use RKNN-Toolkit1, which supports ONNX opset 11 or lower.
Do not change an existing ONNX model's opset field manually. Re-export it with `opset=11`.

Copy the exported ONNX model to `model/`, for example:

```text
examples/yolo26_depth/model/yolo26n-depth.onnx
```

## 4. Convert to RKNN

```shell
cd python
python convert.py ../model/yolo26n-depth.onnx rk3588 fp
```

For RV1109/RV1126, first create an FP model and verify its output against the original ONNX model.
Depth estimation is a regression task, so this establishes the expected depth scale before applying
INT8 quantization. Pass an existing image-list file with `--dataset` even for FP conversion, as
RKNN-Toolkit1 uses it to construct input metadata during the build:

```shell
python convert.py ../model/yolo26n-depth.onnx rv1126 fp \
    ../model/yolo26n-depth_fp.rknn \
    --dataset /path/to/depth_calibration_images.txt
```

If an 8-bit model is required, use an image-list with representative deployment scenes rather than
the default COCO subset. `convert.py` uses the stable Toolkit1 `normal` calibration algorithm by
default:

```shell
python convert.py ../model/yolo26n-depth.onnx rv1126 u8 \
    ../model/yolo26n-depth_u8.rknn \
    --dataset /path/to/depth_calibration_images.txt
```

The calibration list must contain images from the actual camera pipeline, including near, medium,
and far scenes, expected lighting and exposure changes, and the full depth range used in
deployment. Use at least 100 images; the four images included with this example are smoke-test
inputs only and are not adequate for U8 calibration.

To download the provided `coco-val2017-mini500.csv` image set and generate a list usable from the
`python/` directory, run:

```shell
python download_coco_val2017_mini500.py
```

This creates `coco-val2017-mini500/` and
`coco-val2017-mini500/calibration_dataset.txt`. Use it for a conversion smoke test:

```shell
python convert.py ../model/yolo26n-depth.onnx rv1126 u8 \
    ../model/yolo26n-depth_u8.rknn \
    --dataset coco-val2017-mini500/calibration_dataset.txt
```

`convert.py` resolves calibration-list entries to absolute paths before calling RKNN-Toolkit1, so
the same command works whether it is launched from `python/` or the repository root.

`RKNN-Toolkit 1.7.1` MMSE calibration is not compatible with this model's attention subgraph. It
may fail during calibration with a `Mul` or `Softmax` TensorFlow placeholder-shape error. Do not
use `--quantized-algorithm mmse` for this model on RV1126. `kl_divergence` and
`moving_average` remain optional algorithms to evaluate on an independent validation set:

```shell
python convert.py ../model/yolo26n-depth.onnx rv1126 u8 \
    ../model/yolo26n-depth_u8_kl.rknn \
    --dataset /path/to/depth_calibration_images.txt \
    --quantized-algorithm kl_divergence

python convert.py ../model/yolo26n-depth.onnx rv1126 u8 \
    ../model/yolo26n-depth_u8_normal.rknn \
    --dataset /path/to/depth_calibration_images.txt \
    --quantized-algorithm normal
```

If `kl_divergence` fails with `ValueError: cannot convert float NaN to integer`, first check the
prepared ONNX graph against every calibration image. Run this after a conversion attempt has
created the sibling `_rknn.onnx` file:

```shell
python validate_calibration_dataset.py \
    ../model/yolo26n-depth_rknn.onnx \
    /path/to/depth_calibration_images.txt
```

The script writes a `*_onnx_finite.txt` list with absolute paths that can be passed directly to
`convert.py`, and a `*_onnx_invalid.txt` report. If all images produce finite ONNX outputs but
Toolkit1 KL calibration still raises the error, treat it as a Toolkit1 KL-calibration limitation;
use `normal` or evaluate a clean Toolkit 1.7.5 environment rather than silently removing images.

For `RV1109`, `RV1126`, and `RK1808`, this RKNN-Toolkit1 conversion flow generates a U8 model.
If the normal U8 model has unacceptable metric-depth error after representative calibration, use
Toolkit1 hybrid quantization. RV1126 is supported by the Toolkit1 accuracy-analysis and hybrid
quantization workflow. Keep the quantization-friendly backbone in U8 and use
`dynamic_fixed_point-i16` for only the few tensor outputs with the worst quantization error.

The `auto` mode below performs the complete workflow: it builds a normal U8 reference, runs
Toolkit1 `accuracy_analysis`, selects quantizable layers whose `cosine_norm` is below the
threshold or whose normalized Euclidean error `eculidean_norm` is above its threshold, writes
those layers as FP32, and exports the hybrid RKNN. All unselected layers keep the default U8
quantization:

```shell
python hybrid_quantize.py auto ../model/yolo26n-depth.onnx rv1126 \
    ../model/yolo26n-depth_auto_hybrid.rknn \
    --legacy-tf-resize-no-pad \
    --dataset /path/to/depth_calibration_images.txt \
    --analysis-input /path/to/representative_image.jpg \
    --max-fp-layers 8 \
    --cosine-threshold 0.995 \
    --euclidean-threshold 0.20 \
    --fp-dtype float32
```

`--analysis-input` should be a representative deployment image. If omitted, the first image in
the calibration list is used. The automatic selector normalizes Toolkit1 report filenames back
to graph layer names, selects only layers that pass the error thresholds, and limits the total
number of FP layers with `--max-fp-layers`. Selection uses both normalized metrics because a
layer can have acceptable cosine similarity but still introduce a large absolute-value error.
To compare layer error on the actual board, add
`--analysis-target rv1126` and optionally `--device-id <id>` when the board is connected.
When running from a WSL `/mnt/<drive>` directory, the script automatically stores Toolkit1's
temporary accuracy-analysis snapshots under `/tmp` to avoid the cross-filesystem
`Invalid cross-device link`/`Operation not permitted` failure. The selected-layer report path is
printed by the script. Toolkit1.7.1 can also report a duplicate `.npy` snapshot destination for
equivalent graph aliases; if the text report is already complete, the script ignores that snapshot
failure and continues with the report. If Toolkit1 only prints the report to the terminal, the
script captures those lines into `individual_qnt_error_analysis_captured.txt`.
The total sensitive-layer selection is intentionally limited to eight layers by default.
Layers near the depth output are reported for inspection and used only as a tie-breaker after
severity; they are not forced to FP when their measured error is below the thresholds. Increase
`--max-fp-layers` only after comparing the hybrid model's raw depth error and latency.

Run hybrid step 1 with the same representative calibration list:

```shell
python hybrid_quantize.py step1 ../model/yolo26n-depth.onnx rv1126 \
    --legacy-tf-resize-no-pad \
    --dataset /path/to/depth_calibration_images.txt
```

Toolkit1 creates `main_graph.json`, `main_graph.data`, and `main_graph.quantization.cfg` in the
current directory. Open the generated configuration and reduce `customized_quantize_layers` to the few
accuracy-analysis-identified tensors that cause the largest error. Start with
`dynamic_fixed_point-i16`; quote tensor names containing special characters. Do not set the entire
network or every attention tensor to high precision, because that can increase latency and model
size substantially.

```yaml
customized_quantize_layers:
  "example_sensitive_tensor": dynamic_fixed_point-i16
```

For manual experiments, `configure_hybrid_precision.py` provides a conservative first FP32
profile. It preserves the four key depth-head convolutions in FP32 and leaves every other layer at
the Toolkit1 default U8 type:

```shell
python configure_hybrid_precision.py main_graph.quantization.cfg
```

Run step 1 with the final representative calibration list before applying this profile. A
configuration generated from the four sample images is suitable only for a smoke test.

Then pass the edited artifacts to step 2:

```shell
python hybrid_quantize.py step2 rv1126 \
    --dataset /path/to/depth_calibration_images.txt \
    main_graph.json \
    main_graph.data \
    main_graph.quantization.cfg \
    ../model/yolo26n-depth_hybrid.rknn
```

Evaluate the hybrid model using raw depth values on a validation set that was not used for
calibration. If a hybrid model still cannot meet the required metric-depth error, deploy the
validated FP model, apply QAT, or select a more quantization-friendly depth architecture.

### Old RKNN-Toolkit1 TensorFlow environment

If the build stage reports `The half_pixel_centers is setting True, but version of Tensorflow is
too low`, use the exact compatibility rewrite below in the original RKNN-Toolkit1 environment.
Do not install TensorFlow `1.14.0` alongside an existing `tensorflow-gpu 1.11.0` toolkit
environment; their package dependencies conflict. Upgrade TensorFlow only by recreating a clean,
toolkit-compatible environment.

```shell
python convert.py ../model/yolo26n-depth.onnx rv1126 fp \
    ../model/yolo26n-depth_fp.rknn --legacy-tf-resize
```

`--legacy-tf-resize` only accepts static integer-scale NCHW `Resize(mode=linear,
coordinate_transformation_mode=half_pixel)` nodes. It replaces each supported node with an exact
edge-pad, grouped-convolution, reshape, and transpose subgraph, avoiding the old TensorFlow
limitation while preserving the same bilinear sampling rule. FP32 reference evaluation differs
only at normal floating-point rounding scale. It stops with an error for any other `half_pixel`
Resize form; in that case, recreate a clean environment with a toolkit-compatible TensorFlow
version rather than changing interpolation coordinates.

If the Toolkit1 build still fails in `DatabaseMeta` after the exact rewrite, try the Pad-free
fallback:

```shell
python convert.py ../model/yolo26n-depth.onnx rv1126 fp \
    ../model/yolo26n-depth_fp.rknn --legacy-tf-resize-no-pad
```

This fallback uses native convolution padding instead of `Pad(mode=edge)`. It preserves all
interior interpolation values, but the depth-map edge band can differ from the ONNX model.

Rebuild any RKNN file produced by the earlier `half_pixel -> asymmetric` workaround. That
workaround changes the model and is not suitable for depth-result validation.

Before calling `load_onnx`, `convert.py` writes a sibling file named
`yolo26n-depth_rknn.onnx`. This compatibility step rewrites each supported
`kernel=2, stride=2, pad=0` `ConvTranspose` into an equivalent `Conv + Reshape + Transpose`
subgraph, avoiding the RKNN-Toolkit1 `ConvTranspose` shape-inference error. It stops with an
actionable error if the model's opset is greater than 11 or the layer configuration cannot be
rewritten without changing behavior.

Arguments:

- `<onnx_model>`: exported fixed-shape ONNX model path.
- `<target_platform>`: target NPU platform, for example `rk3588` or `rv1126`.
- `<dtype>`: `fp`, `i8`, or `u8`. The default is `fp` to preserve depth precision.
- `<output_rknn_path>`: optional output RKNN path. The default is
  `../model/yolo26_depth.rknn`.
- `--legacy-tf-resize`: optional exact compatibility rewrite for static integer-scale linear
  `half_pixel` `Resize` nodes when TensorFlow is older than `1.14.0`.
- `--legacy-tf-resize-no-pad`: fallback for Toolkits that cannot build ONNX `Pad(mode=edge)`;
  only depth-map edge-band values can differ.
- `--dataset`: input image list required by RKNN-Toolkit1 during build. For `i8`/`u8`, use scenes
  representative of the deployment camera, image preprocessing, and expected depth range.
- `--quantized-algorithm`: activation calibration method for `i8`/`u8`: `normal`, `mmse`,
  `kl_divergence`, or `moving_average`. The default is `normal`; do not use `mmse` for this
  model on RKNN-Toolkit 1.7.1.
- `--mmse-epoch`: MMSE calibration search count; default `3`.

## 5. Python Demo

```shell
cd python

# ONNX inference
python yolo26_depth.py \
    --model_path ../model/yolo26n-depth.onnx \
    --img_path ../model/test.jpg \
    --imgsz 640 640

# RKNN inference
python yolo26_depth.py \
    --model_path ../model/yolo26n-depth.rknn \
    --target rv1126 \
    --img_path ../model/test.jpg
```

The Python demo saves `depth_visualization.png` and `depth_mm.png` in the current directory by
default. Use `--output_dir` to select another directory. It prints `Model inference time`, which
measures the complete `model.run()` call and includes the executor's input/output handling. It
also prints `Model load time`, covering ONNX session creation or RKNN model loading and runtime
initialization.

## 6. Linux Demo

Build the C++ demo from the root directory:

```shell
./build-linux.sh -t rv1126 -a armhf -d yolo26_depth
```

Copy the generated `install/rv1126_linux_armhf/rknn_yolo26_depth_demo/` directory to the board,
then run:

```shell
cd /userdata/rknn_yolo26_depth_demo
export LD_LIBRARY_PATH=./lib
./rknn_yolo26_depth_demo model/yolo26n-depth.rknn model/test.jpg
```

Optional output paths can be provided:

```shell
./rknn_yolo26_depth_demo \
    model/yolo26n-depth.rknn \
    model/test.jpg \
    depth_visualization.png \
    depth_mm.png
```

The Linux demo prints `NPU inference time`, which measures the `rknn_run()` call only and excludes
image preprocessing and output retrieval. `Model load time` covers model-file reading, `rknn_init`,
and tensor metadata queries.

## 7. Output Files

- `depth_visualization.png`: an 8-bit JET color map. Color normalization is per image and is
  intended for visual inspection only.
- `depth_mm.png`: a 16-bit single-channel PNG. Each pixel stores the predicted metric depth in
  millimeters, clamped to `[0, 65535]`.

Different model sizes, input resolutions, target platforms, toolkit versions, and quantization
settings may produce different depth values. Validate the exported and RKNN models against a
representative validation set before using the output for distance-sensitive decisions.

## 8. Compatibility Changes

See [CHANGES_CN.md](./CHANGES_CN.md) for the Chinese summary of changes made for YOLO26 depth
deployment compared with the standard RKNN Model Zoo conversion flow.
