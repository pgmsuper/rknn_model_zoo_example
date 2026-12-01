import argparse
import os
import sys

import onnx
from rknn.api import RKNN

from prepare_rknn_onnx import default_output_path, prepare_onnx_for_rknn


DEFAULT_DATASET_PATH = '../../../datasets/COCO/coco_subset_20.txt'
DEFAULT_RKNN_PATH = '../model/yolo26_depth.rknn'
DEFAULT_QUANT = False
DEFAULT_QUANTIZED_ALGORITHM = 'normal'
DEFAULT_MMSE_EPOCH = 3
MIN_RECOMMENDED_CALIBRATION_IMAGES = 100


def resolve_dataset_path(entry, dataset_path):
    if os.path.isabs(entry):
        return entry if os.path.isfile(entry) else None

    dataset_directory = os.path.dirname(os.path.abspath(dataset_path))
    candidate_paths = [
        os.path.abspath(entry),
        os.path.join(dataset_directory, entry),
        os.path.join(os.path.dirname(dataset_directory), entry),
    ]
    for candidate_path in candidate_paths:
        if os.path.isfile(candidate_path):
            return os.path.abspath(candidate_path)
    return None


def write_resolved_dataset(dataset_path):
    resolved_paths = []
    missing_paths = []
    with open(dataset_path, 'r') as dataset_file:
        for line in dataset_file:
            entry = line.strip()
            if not entry or entry.startswith('#'):
                continue
            resolved_path = resolve_dataset_path(entry, dataset_path)
            if resolved_path is None:
                missing_paths.append(entry)
            else:
                resolved_paths.append(resolved_path)

    if missing_paths:
        raise ValueError(
            'Calibration images not found: {}.'.format(', '.join(missing_paths[:5])))
    if not resolved_paths:
        raise ValueError('No valid calibration images found in {}.'.format(dataset_path))

    name, extension = os.path.splitext(dataset_path)
    resolved_dataset_path = '{}_rknn_resolved{}'.format(
        name, extension or '.txt')
    with open(resolved_dataset_path, 'w') as resolved_dataset_file:
        for resolved_path in resolved_paths:
            resolved_dataset_file.write('{}\n'.format(resolved_path))
    return resolved_dataset_path, len(resolved_paths)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Convert a prepared YOLO26 depth ONNX model to RKNN.')
    parser.add_argument('model_path', help='input fixed-shape ONNX model path')
    parser.add_argument(
        'platform',
        help=('target NPU platform: rk3562, rk3566, rk3568, rk3576, rk3588, '
              'rv1126b, rv1109, rv1126, or rk1808'),
    )
    parser.add_argument(
        'model_type',
        nargs='?',
        choices=('fp', 'i8', 'u8'),
        default='fp',
        help='model type: fp, i8, or u8 (default: fp)',
    )
    parser.add_argument(
        'output_path',
        nargs='?',
        default=DEFAULT_RKNN_PATH,
        help='output RKNN path (default: {})'.format(DEFAULT_RKNN_PATH),
    )
    parser.add_argument(
        '--legacy-tf-resize',
        action='store_true',
        help=('replace supported integer-scale linear half_pixel Resize nodes with an exact '
              'subgraph for RKNN-Toolkit1 with TensorFlow older than 1.14'),
    )
    parser.add_argument(
        '--legacy-tf-resize-no-pad',
        action='store_true',
        help=('fallback legacy Resize rewrite without ONNX Pad; output border pixels '
              'can differ slightly'),
    )
    parser.add_argument(
        '--dataset',
        default=DEFAULT_DATASET_PATH,
        help=('calibration image-list path for i8/u8 conversion '
              '(default: {})').format(DEFAULT_DATASET_PATH),
    )
    parser.add_argument(
        '--quantized-algorithm',
        choices=('normal', 'mmse', 'kl_divergence', 'moving_average'),
        default=DEFAULT_QUANTIZED_ALGORITHM,
        help=('activation calibration algorithm for i8/u8 conversion '
              '(default: {}). MMSE is experimental for this attention model on '
              'RKNN-Toolkit1.').format(
                  DEFAULT_QUANTIZED_ALGORITHM),
    )
    parser.add_argument(
        '--mmse-epoch',
        type=int,
        default=DEFAULT_MMSE_EPOCH,
        help='number of MMSE search epochs (default: {})'.format(DEFAULT_MMSE_EPOCH),
    )
    args = parser.parse_args()
    if args.mmse_epoch < 1:
        parser.error('--mmse-epoch must be positive')
    return (args.model_path, args.platform, args.model_type != 'fp', args.output_path,
            args.legacy_tf_resize, args.legacy_tf_resize_no_pad, args.dataset,
            args.quantized_algorithm, args.mmse_epoch)


if __name__ == '__main__':
    (model_path, platform, do_quant, output_path, legacy_tf_resize,
     legacy_tf_resize_no_pad, dataset_path, quantized_algorithm,
     mmse_epoch) = parse_args()
    rknn = RKNN(verbose=False)

    prepared_model_path = default_output_path(model_path)
    print('--> Preparing ONNX model for RKNN')
    try:
        prepare_onnx_for_rknn(model_path, prepared_model_path, legacy_tf_resize,
                              legacy_tf_resize_no_pad)
    except (OSError, ValueError, onnx.checker.ValidationError) as error:
        print('Prepare ONNX model failed: {}'.format(error))
        sys.exit(1)
    print('done')

    print('--> Config model')
    config_args = {
        'mean_values': [[0, 0, 0]],
        'std_values': [[255, 255, 255]],
        'target_platform': platform,
    }
    if do_quant:
        config_args['quantized_algorithm'] = quantized_algorithm
        if quantized_algorithm == 'mmse':
            config_args['mmse_epoch'] = mmse_epoch
    rknn.config(**config_args)
    print('done')

    print('--> Loading model')
    ret = rknn.load_onnx(model=prepared_model_path)
    if ret != 0:
        print('Load model failed!')
        sys.exit(ret)
    print('done')

    print('--> Building model')
    if not os.path.isfile(dataset_path):
        print('Input dataset list not found: {}'.format(dataset_path))
        rknn.release()
        sys.exit(1)
    if do_quant:
        try:
            resolved_dataset_path, calibration_image_count = write_resolved_dataset(
                dataset_path)
        except (OSError, ValueError) as error:
            print('Invalid calibration dataset: {}'.format(error))
            rknn.release()
            sys.exit(1)
        print('Quantization calibration: algorithm={}, dataset images={}'.format(
            quantized_algorithm, calibration_image_count))
        print('Resolved calibration dataset: {}'.format(resolved_dataset_path))
        if quantized_algorithm == 'mmse':
            print('MMSE search epochs: {}'.format(mmse_epoch))
            print('WARNING: RKNN-Toolkit 1.7.1 MMSE calibration can fail on this '
                  'model attention graph. Use --quantized-algorithm normal for '
                  'the supported RV1126 U8 conversion path.')
        if dataset_path == DEFAULT_DATASET_PATH:
            print('WARNING: using the default COCO calibration list. For reliable metric depth, '
                  'pass --dataset with representative deployment images.')
        if calibration_image_count < MIN_RECOMMENDED_CALIBRATION_IMAGES:
            print('WARNING: calibration list has only {} images. Use at least {} representative '
                  'deployment images covering the expected depth and exposure ranges.'.format(
                      calibration_image_count, MIN_RECOMMENDED_CALIBRATION_IMAGES))
    else:
        resolved_dataset_path = dataset_path
    ret = rknn.build(do_quantization=do_quant,
                     dataset=resolved_dataset_path)
    if ret != 0:
        print('Build model failed!')
        sys.exit(ret)
    print('done')

    print('--> Export RKNN model')
    ret = rknn.export_rknn(output_path)
    if ret != 0:
        print('Export RKNN model failed!')
        sys.exit(ret)
    print('done')

    rknn.release()
