import argparse
import os
import sys
from numbers import Integral

import cv2
import numpy as np
import onnxruntime as ort


def parse_args():
    parser = argparse.ArgumentParser(
        description='Validate calibration images against a fixed-shape depth ONNX model.')
    parser.add_argument('model_path', help='prepared fixed-shape ONNX model path')
    parser.add_argument('dataset_path', help='calibration image-list path')
    parser.add_argument(
        '--valid-list',
        default=None,
        help='output list containing images with finite ONNX results')
    parser.add_argument(
        '--invalid-list',
        default=None,
        help='output report containing unreadable, failing, or non-finite images')
    parser.add_argument(
        '--limit',
        type=int,
        default=0,
        help='maximum number of dataset entries to validate; 0 validates all entries')
    args = parser.parse_args()
    if args.limit < 0:
        parser.error('--limit must be non-negative')
    return args


def resolve_dataset_path(entry, dataset_path):
    if os.path.isabs(entry):
        return entry if os.path.isfile(entry) else None

    dataset_directory = os.path.dirname(os.path.abspath(dataset_path))
    for candidate_path in (
            os.path.abspath(entry),
            os.path.join(dataset_directory, entry),
            os.path.join(os.path.dirname(dataset_directory), entry)):
        if os.path.isfile(candidate_path):
            return os.path.abspath(candidate_path)
    return None


def read_dataset(dataset_path, limit):
    entries = []
    with open(dataset_path, 'r') as dataset_file:
        for line in dataset_file:
            entry = line.strip()
            if not entry or entry.startswith('#'):
                continue
            entries.append(entry)
            if limit and len(entries) >= limit:
                break
    if not entries:
        raise ValueError('No image paths found in {}.'.format(dataset_path))
    return entries


def get_input_shape(session):
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise ValueError('Expected one ONNX input, got {}.'.format(len(inputs)))
    input_shape = inputs[0].shape
    if len(input_shape) != 4 or any(
            not isinstance(value, Integral) for value in input_shape):
        raise ValueError(
            'Expected a fixed NCHW input shape, got {}.'.format(input_shape))
    batch, channels, height, width = input_shape
    if batch != 1 or channels != 3:
        raise ValueError(
            'Expected a [1, 3, H, W] input, got {}.'.format(input_shape))
    return inputs[0].name, int(width), int(height)


def preprocess(image, width, height):
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.transpose((2, 0, 1))
    return np.expand_dims(image, axis=0).astype(np.float32) / 255.0


def output_is_finite(outputs):
    for output in outputs:
        if not np.all(np.isfinite(output)):
            return False
    return True


def default_output_path(dataset_path, suffix):
    root, extension = os.path.splitext(dataset_path)
    return '{}_onnx_{}{}'.format(root, suffix, extension or '.txt')


def write_lines(path, lines):
    with open(path, 'w', newline='\n') as output_file:
        for line in lines:
            output_file.write('{}\n'.format(line))


def main():
    args = parse_args()
    model_path = os.path.abspath(args.model_path)
    dataset_path = os.path.abspath(args.dataset_path)
    if not os.path.isfile(model_path):
        raise FileNotFoundError('ONNX model not found: {}'.format(model_path))
    if not os.path.isfile(dataset_path):
        raise FileNotFoundError('Dataset list not found: {}'.format(dataset_path))

    session_options = ort.SessionOptions()
    session_options.log_severity_level = 3
    session = ort.InferenceSession(
        model_path, sess_options=session_options, providers=['CPUExecutionProvider'])
    input_name, width, height = get_input_shape(session)
    output_names = [output.name for output in session.get_outputs()]
    entries = read_dataset(dataset_path, args.limit)

    valid_paths = []
    invalid_entries = []
    for index, entry in enumerate(entries, start=1):
        image_path = resolve_dataset_path(entry, dataset_path)
        reason = None
        if image_path is None:
            reason = 'file not found'
        else:
            image = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if image is None:
                reason = 'OpenCV could not decode image'
            else:
                try:
                    outputs = session.run(
                        output_names, {input_name: preprocess(image, width, height)})
                    if not output_is_finite(outputs):
                        reason = 'ONNX output contains NaN or Inf'
                except Exception as error:
                    reason = '{}: {}'.format(type(error).__name__, error)

        if reason is None:
            valid_paths.append(image_path)
        else:
            invalid_entries.append('{}\t{}'.format(entry, reason))
            print('INVALID {}: {} ({})'.format(index, entry, reason))

        if index % 25 == 0 or index == len(entries):
            print('Checked {}/{} (valid={}, invalid={})'.format(
                index, len(entries), len(valid_paths), len(invalid_entries)))

    valid_list = args.valid_list or default_output_path(dataset_path, 'finite')
    invalid_list = args.invalid_list or default_output_path(dataset_path, 'invalid')
    write_lines(valid_list, valid_paths)
    write_lines(invalid_list, invalid_entries)
    print('Finite calibration list: {}'.format(valid_list))
    print('Invalid calibration report: {}'.format(invalid_list))

    if not valid_paths:
        print('No finite calibration samples were found.')
        return 1
    if invalid_entries:
        print('Validation finished with invalid samples.')
        return 2
    print('Validation completed: all {} samples produced finite ONNX outputs.'.format(
        len(valid_paths)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
