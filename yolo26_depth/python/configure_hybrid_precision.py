import argparse
import os
import re
import shutil
import sys


DEPTH_HEAD_FLOAT32_LAYERS = (
    'Conv_/model.23/head/head.3/Conv_11',
    'Conv_/model.23/head/head.2/conv/Conv_13',
    'Conv_model.23_head_head.1_ConvTranspose_rknn_conv_18',
    'Conv_/model.23/head/head.0/conv/Conv_20',
)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Apply a minimal FP32 depth-head profile to a Toolkit1 hybrid config.')
    parser.add_argument(
        'config_path',
        nargs='?',
        default='main_graph.quantization.cfg',
        help='Toolkit1 hybrid quantization config path')
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='validate layer names without modifying the config')
    return parser.parse_args()


def layer_is_present(config_text, layer_name):
    escaped_layer_name = re.escape(layer_name)
    patterns = (
        r"^\s*'@{}:out0':\s*$".format(escaped_layer_name),
        r'^\s*{}:\s*$'.format(escaped_layer_name),
    )
    return any(
        re.search(pattern, config_text, re.MULTILINE) is not None
        for pattern in patterns)


def hybrid_config_block():
    lines = ['customized_quantize_layers:']
    for layer_name in DEPTH_HEAD_FLOAT32_LAYERS:
        lines.append('  "{}": float32'.format(layer_name))
    return '\n'.join(lines)


def backup_path(config_path):
    candidate = '{}.before_depth_head_fp32'.format(config_path)
    index = 1
    while os.path.exists(candidate):
        candidate = '{}.before_depth_head_fp32.{}'.format(config_path, index)
        index += 1
    return candidate


def main():
    args = parse_args()
    config_path = os.path.abspath(args.config_path)
    if not os.path.isfile(config_path):
        print('Hybrid configuration not found: {}'.format(config_path))
        return 1

    with open(config_path, 'r') as config_file:
        config_text = config_file.read()

    missing_layers = [
        layer_name for layer_name in DEPTH_HEAD_FLOAT32_LAYERS
        if not layer_is_present(config_text, layer_name)]
    if missing_layers:
        print('Expected depth-head layers are missing from this configuration:')
        for layer_name in missing_layers:
            print('  {}'.format(layer_name))
        return 1

    replacement = hybrid_config_block()
    updated_config, replacement_count = re.subn(
        r'^customized_quantize_layers:.*?(?=^quantize_parameters:)',
        '{}\n'.format(replacement),
        config_text,
        count=1,
        flags=re.MULTILINE | re.DOTALL)
    if replacement_count != 1:
        print('Could not locate customized_quantize_layers in {}'.format(config_path))
        return 1

    print('FP32 depth-head layers:')
    for layer_name in DEPTH_HEAD_FLOAT32_LAYERS:
        print('  {}'.format(layer_name))
    if args.dry_run:
        print('Dry run completed; configuration was not changed.')
        return 0

    saved_backup_path = backup_path(config_path)
    shutil.copyfile(config_path, saved_backup_path)
    with open(config_path, 'w', newline='\n') as config_file:
        config_file.write(updated_config)
    print('Updated hybrid configuration: {}'.format(config_path))
    print('Backup saved to: {}'.format(saved_backup_path))
    return 0


if __name__ == '__main__':
    sys.exit(main())
