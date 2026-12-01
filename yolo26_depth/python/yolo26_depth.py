import argparse
import os
import sys
import time

import cv2
import numpy as np


realpath = os.path.abspath(__file__)
path_parts = realpath.split(os.path.sep)
sys.path.append(os.path.join(path_parts[0] + os.path.sep,
                             *path_parts[1:path_parts.index('rknn_model_zoo') + 1]))

from py_utils.onnx_executor import ONNX_model_container
from py_utils.rknn_executor import RKNN_model_container


def setup_model(args):
    if args.model_path.endswith('.onnx'):
        print('Model-{} is an ONNX model.'.format(args.model_path))
        return ONNX_model_container(args.model_path), 'onnx'
    if args.model_path.endswith('.rknn'):
        print('Model-{} is an RKNN model.'.format(args.model_path))
        return RKNN_model_container(args.model_path, args.target, args.device_id), 'rknn'
    raise ValueError('{} is not an ONNX or RKNN model'.format(args.model_path))


def preprocess(image, image_size, platform):
    input_image = cv2.resize(image, image_size, interpolation=cv2.INTER_LINEAR)
    input_image = cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB)

    if platform == 'onnx':
        input_image = input_image.transpose((2, 0, 1))
        input_image = np.expand_dims(input_image, axis=0).astype(np.float32) / 255.0

    return input_image


def extract_depth(output):
    depth = np.squeeze(output).astype(np.float32)
    if depth.ndim != 2:
        raise ValueError('Expected a single-channel depth output, but got shape {}.'.format(
            output.shape))
    return depth


def colorize_depth(depth):
    valid_depth = depth[np.isfinite(depth) & (depth >= 0)]
    if valid_depth.size == 0:
        raise ValueError('The depth output has no finite non-negative values.')

    low = np.percentile(valid_depth, 2)
    high = np.percentile(valid_depth, 98)
    if high <= low:
        high = low + 1.0

    normalized = np.clip((depth - low) * 255.0 / (high - low), 0, 255)
    normalized[~np.isfinite(normalized)] = 0
    visualization = cv2.applyColorMap(255 - normalized.astype(np.uint8), cv2.COLORMAP_JET)
    return visualization, float(valid_depth.min()), float(valid_depth.max())


def save_depth(depth, original_size, output_dir):
    width, height = original_size
    depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_LINEAR)
    visualization, min_depth, max_depth = colorize_depth(depth)

    depth_millimeters = np.clip(np.rint(depth * 1000.0), 0, 65535).astype(np.uint16)
    os.makedirs(output_dir, exist_ok=True)

    visualization_path = os.path.join(output_dir, 'depth_visualization.png')
    raw_depth_path = os.path.join(output_dir, 'depth_mm.png')
    cv2.imwrite(visualization_path, visualization)
    cv2.imwrite(raw_depth_path, depth_millimeters)

    print('Depth range: {:.3f} m to {:.3f} m'.format(min_depth, max_depth))
    print('Visualization saved to {}'.format(visualization_path))
    print('16-bit depth saved to {}'.format(raw_depth_path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='YOLO26 depth-estimation Python demo')
    parser.add_argument('--model_path', type=str, required=True,
                        help='ONNX or RKNN model path')
    parser.add_argument('--img_path', type=str, required=True,
                        help='input image path')
    parser.add_argument('--target', type=str, default='rk3566',
                        help='target RKNPU platform for RKNN inference')
    parser.add_argument('--device_id', type=str, default=None,
                        help='optional device ID for RKNN inference')
    parser.add_argument('--imgsz', type=int, nargs=2, metavar=('WIDTH', 'HEIGHT'),
                        default=(640, 640),
                        help='ONNX/RKNN input size, default: 640 640')
    parser.add_argument('--output_dir', type=str, default='.',
                        help='directory for depth_visualization.png and depth_mm.png')
    args = parser.parse_args()

    image = cv2.imread(args.img_path)
    if image is None:
        raise FileNotFoundError('Could not read image: {}'.format(args.img_path))

    model_load_start = time.perf_counter()
    model, platform = setup_model(args)
    model_load_time_ms = (time.perf_counter() - model_load_start) * 1000.0
    print('Model load time: {:.2f} ms'.format(model_load_time_ms))
    try:
        input_data = preprocess(image, tuple(args.imgsz), platform)
        inference_start = time.perf_counter()
        outputs = model.run([input_data])
        inference_time_ms = (time.perf_counter() - inference_start) * 1000.0
        print('Model inference time: {:.2f} ms'.format(inference_time_ms))
        if len(outputs) != 1:
            raise ValueError('Expected one depth output, but received {} outputs.'.format(
                len(outputs)))
        depth = extract_depth(outputs[0])
        save_depth(depth, (image.shape[1], image.shape[0]), args.output_dir)
    finally:
        model.release()
