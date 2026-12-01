import argparse
import io
import os
import re
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout

import onnx
from rknn.api import RKNN

from prepare_rknn_onnx import default_output_path, prepare_onnx_for_rknn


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

    root, extension = os.path.splitext(dataset_path)
    resolved_dataset_path = '{}_rknn_resolved{}'.format(root, extension or '.txt')
    with open(resolved_dataset_path, 'w') as resolved_dataset_file:
        for resolved_path in resolved_paths:
            resolved_dataset_file.write('{}\n'.format(resolved_path))
    return resolved_dataset_path, len(resolved_paths)


def add_common_arguments(parser):
    parser.add_argument(
        'platform',
        help='target NPU platform, for example rv1126')
    parser.add_argument(
        '--dataset',
        required=True,
        help='calibration image-list path')


def add_accuracy_arguments(parser):
    parser.add_argument(
        '--analysis-input',
        default=None,
        help=('one image used by Toolkit1 accuracy_analysis; defaults to the first '
              'calibration image because Toolkit1 accepts one input row only'))
    parser.add_argument(
        '--analysis-output-dir',
        default='normal_quantization_analysis',
        help=('directory for Toolkit1 accuracy-analysis output '
              '(default: normal_quantization_analysis)'))
    parser.add_argument(
        '--analysis-target',
        default=None,
        help=('optional connected NPU target for hardware layer analysis, '
              'for example rv1126'))
    parser.add_argument(
        '--device-id',
        default=None,
        help='optional NPU device ID used with --analysis-target')
    parser.add_argument(
        '--max-fp-layers',
        type=int,
        default=8,
        help=('maximum total number of sensitive layers to retain as FP '
              '(default: 8)'))
    parser.add_argument(
        '--cosine-threshold',
        type=float,
        default=0.995,
        help=('select layers with cosine_norm below this value '
              '(default: 0.995)'))
    parser.add_argument(
        '--euclidean-threshold',
        type=float,
        default=0.20,
        help=('select layers with normalized Euclidean error above this value; '
              'Toolkit1 spells this metric eculidean_norm (default: 0.20)'))
    parser.add_argument(
        '--fp-dtype',
        choices=('float32', 'dynamic_fixed_point-i16'),
        default='float32',
        help=('precision for automatically selected layers '
              '(default: float32)'))


def parse_args():
    parser = argparse.ArgumentParser(
        description='Run RKNN-Toolkit1 hybrid quantization for YOLO26 depth.')
    subparsers = parser.add_subparsers(dest='stage')

    step1_parser = subparsers.add_parser(
        'step1', help='prepare ONNX and generate hybrid quantization artifacts')
    step1_parser.add_argument('model_path', help='input fixed-shape ONNX model path')
    add_common_arguments(step1_parser)
    step1_parser.add_argument(
        '--legacy-tf-resize',
        action='store_true',
        help='use the exact old-TensorFlow Resize compatibility rewrite')
    step1_parser.add_argument(
        '--legacy-tf-resize-no-pad',
        action='store_true',
        help='use the Pad-free old-TensorFlow Resize fallback')
    step2_parser = subparsers.add_parser(
        'step2', help='build an RKNN model from edited hybrid artifacts')
    add_common_arguments(step2_parser)
    step2_parser.add_argument(
        'model_input',
        help='the .json artifact created by step1')
    step2_parser.add_argument(
        'data_input',
        help='the .data artifact created by step1')
    step2_parser.add_argument(
        'quantization_cfg',
        help='the edited .quantization.cfg file created by step1')
    step2_parser.add_argument(
        'output_path',
        help='output hybrid RKNN model path')

    auto_parser = subparsers.add_parser(
        'auto',
        help=('analyze normal-U8 layer error, keep sensitive layers in FP, '
              'and export a hybrid RKNN model'))
    auto_parser.add_argument('model_path', help='input fixed-shape ONNX model path')
    add_common_arguments(auto_parser)
    auto_parser.add_argument('output_path', help='output hybrid RKNN model path')
    auto_parser.add_argument(
        '--legacy-tf-resize',
        action='store_true',
        help='use the exact old-TensorFlow Resize compatibility rewrite')
    auto_parser.add_argument(
        '--legacy-tf-resize-no-pad',
        action='store_true',
        help='use the Pad-free old-TensorFlow Resize fallback')
    add_accuracy_arguments(auto_parser)

    args = parser.parse_args()
    if args.stage is None:
        parser.print_help()
        sys.exit(2)
    return args


def config_rknn(rknn, platform):
    rknn.config(
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        target_platform=platform)


def prepare_model(model_path, legacy_tf_resize, legacy_tf_resize_no_pad):
    prepared_model_path = default_output_path(model_path)
    print('--> Preparing ONNX model for RKNN')
    try:
        prepare_onnx_for_rknn(
            model_path,
            prepared_model_path,
            legacy_tf_resize,
            legacy_tf_resize_no_pad)
    except (OSError, ValueError, onnx.checker.ValidationError) as error:
        print('Prepare ONNX model failed: {}'.format(error))
        return None
    print('Prepared RKNN-compatible ONNX model: {}'.format(prepared_model_path))
    print('done')
    return prepared_model_path


def load_model(rknn, model_path, platform):
    print('--> Config model')
    config_rknn(rknn, platform)
    print('done')
    print('--> Loading model')
    ret = rknn.load_onnx(model=model_path)
    if ret != 0:
        print('Load model failed!')
        return ret
    print('done')
    return 0


def run_step1(args, dataset_path):
    prepared_model_path = prepare_model(
        args.model_path, args.legacy_tf_resize, args.legacy_tf_resize_no_pad)
    if prepared_model_path is None:
        return 1

    rknn = RKNN(verbose=False)
    try:
        ret = load_model(rknn, prepared_model_path, args.platform)
        if ret != 0:
            return ret

        print('--> Hybrid quantization step1')
        ret = rknn.hybrid_quantization_step1(dataset=dataset_path)
        if ret != 0:
            print('Hybrid quantization step1 failed!')
            return ret
        print('done')
    finally:
        rknn.release()

    artifact_root = 'main_graph'
    print('Edit the generated hybrid configuration before step2:')
    print('  {}.quantization.cfg'.format(artifact_root))
    print('Expected step1 artifacts in the current directory:')
    print('  {}.json'.format(artifact_root))
    print('  {}.data'.format(artifact_root))
    return 0


def read_dataset_entries(dataset_path):
    entries = []
    with open(dataset_path, 'r') as dataset_file:
        for line in dataset_file:
            entry = line.strip()
            if entry and not entry.startswith('#'):
                entries.append(entry)
    return entries


def write_accuracy_input(dataset_path, analysis_input):
    if analysis_input:
        input_path = resolve_dataset_path(analysis_input, dataset_path)
        if input_path is None:
            raise ValueError(
                'Accuracy-analysis input image not found: {}'.format(analysis_input))
    else:
        entries = read_dataset_entries(dataset_path)
        if not entries:
            raise ValueError('No calibration image is available for accuracy analysis.')
        input_path = entries[0]

    root, extension = os.path.splitext(dataset_path)
    accuracy_input_path = '{}_accuracy_input{}'.format(
        root, extension or '.txt')
    with open(accuracy_input_path, 'w') as accuracy_input_file:
        accuracy_input_file.write('{}\n'.format(input_path))
    return accuracy_input_path, input_path


def run_normal_accuracy_analysis(
        prepared_model_path, platform, dataset_path, analysis_input_path,
        analysis_output_dir, analysis_target, device_id):
    rknn = RKNN(verbose=False)
    try:
        ret = load_model(rknn, prepared_model_path, platform)
        if ret != 0:
            return 1

        print('--> Building normal U8 model for accuracy analysis')
        ret = rknn.build(do_quantization=True, dataset=dataset_path)
        if ret != 0:
            print('Normal U8 build failed!')
            return ret
        print('done')

        print('--> Accuracy analysis')
        analysis_kwargs = {
            'inputs': analysis_input_path,
            'output_dir': analysis_output_dir,
        }
        if analysis_target:
            analysis_kwargs['target'] = analysis_target
            if device_id:
                analysis_kwargs['device_id'] = device_id
        captured_output = io.StringIO()
        try:
            with redirect_stdout(captured_output), redirect_stderr(captured_output):
                ret = rknn.accuracy_analysis(**analysis_kwargs)
        except Exception as error:
            # Toolkit1.7.1 can fail while moving duplicate per-layer snapshots
            # even after printing the text report needed for layer selection.
            captured_report = write_captured_accuracy_report(
                analysis_output_dir, captured_output.getvalue())
            try:
                partial_report = choose_accuracy_report(
                    analysis_output_dir, analysis_target)
                parse_accuracy_report(partial_report)
            except (OSError, ValueError):
                if captured_report is None:
                    raise ValueError(
                        'Toolkit accuracy report not found in {} and no '
                        'parseable accuracy output was captured.'.format(
                            analysis_output_dir))
                partial_report = captured_report
            print('WARNING: Toolkit1 accuracy_analysis stopped while saving '
                  'duplicate snapshots: {}'.format(error))
            print('Using the completed partial accuracy report: {}'.format(
                partial_report))
            ret = 0
        if ret != 0:
            print('Accuracy analysis failed!')
            return ret
        print('done')
    finally:
        rknn.release()
    return 0


def resolve_accuracy_output_dir(requested_output_dir):
    """Keep Toolkit1 snapshots on the WSL filesystem, not a /mnt DrvFS mount."""
    output_dir = os.path.abspath(requested_output_dir)
    if os.name == 'posix' and (
            output_dir == '/mnt' or output_dir.startswith('/mnt/')):
        mount_name = os.path.basename(output_dir.rstrip('/')) or 'analysis'
        native_output_dir = tempfile.mkdtemp(
            prefix='rknn_yolo26_depth_{}_'.format(mount_name))
        print('WARNING: Toolkit1 accuracy-analysis output cannot be placed on '
              '{} because WSL /tmp and /mnt use different filesystems.'.format(
                  output_dir))
        print('Using WSL-native accuracy-analysis output: {}'.format(
            native_output_dir))
        return native_output_dir
    return output_dir


def normalize_layer_name(layer_name):
    layer_name = layer_name.strip().strip('"\'')
    if layer_name.startswith('@'):
        layer_name = layer_name[1:]
    if layer_name.lower().endswith('.npy'):
        layer_name = layer_name[:-4]
    if layer_name.endswith(':out0'):
        layer_name = layer_name[:-5]
    return layer_name


def report_layer_key(layer_name):
    """Normalize Toolkit report filenames and graph names to one key."""
    layer_name = normalize_layer_name(layer_name)
    # Accuracy-analysis reports use filenames such as
    # Conv__model.23/head_Conv_11_out0_nhwc_..., while the quantization
    # config keeps the graph name with '/' separators.
    layer_name = re.sub(
        r'_out0_(?:nchw|nhwc)(?:_|$).*$', '', layer_name,
        flags=re.IGNORECASE)
    return layer_name.replace('/', '_')


def build_layer_match_index(quantizable_layers):
    """Build a collision-checked report-key to config-layer index."""
    match_index = {}
    for layer_name in sorted(quantizable_layers):
        match_index.setdefault(report_layer_key(layer_name), []).append(layer_name)

    conflicts = {
        key: sorted(layer_names)
        for key, layer_names in match_index.items()
        if len(layer_names) > 1
    }
    if conflicts:
        conflict_text = '; '.join(
            '{} -> {}'.format(key, ', '.join(layer_names))
            for key, layer_names in sorted(conflicts.items()))
        raise ValueError(
            'Conflicting quantization layer keys in Toolkit config: {}'.format(
                conflict_text))
    return match_index


def is_safe_alias_suffix(suffix):
    """Only accept known Toolkit graph-alias suffixes during fallback matching."""
    return re.match(
        r'^_(?:acuity|rknn)_mark_perm_\d+$',
        suffix,
        flags=re.IGNORECASE) is not None


def write_captured_accuracy_report(output_dir, output_text):
    if not output_text:
        return None
    try:
        parse_accuracy_report_text(output_text, '<captured accuracy output>')
    except ValueError:
        return None
    report_path = os.path.join(
        output_dir, 'individual_qnt_error_analysis_captured.txt')
    with open(report_path, 'w', newline='\n') as report_file:
        report_file.write(output_text)
    return report_path


def get_quantizable_layer_names(config_text):
    """Return canonical operator names whose output is currently U8-quantized."""
    quantizable_layers = set()
    in_quantize_parameters = False
    current_layer = None
    current_indent = None
    for line in config_text.splitlines():
        if line.strip() == 'quantize_parameters:':
            in_quantize_parameters = True
            current_layer = None
            current_indent = None
            continue
        if not in_quantize_parameters:
            continue
        if line and not line.startswith(' '):
            break

        # Layer keys are exactly four spaces deep. Deeper fields such as
        # max_value and qtype must not replace the current layer name.
        match = re.match(r'^ {4}(\S.*?)\s*:\s*$', line)
        if match:
            current_layer = normalize_layer_name(match.group(1))
            for suffix in (':weight', ':bias', ':data'):
                if current_layer.endswith(suffix):
                    current_layer = current_layer[:-len(suffix)]
                    break
            current_indent = 4
            continue

        if current_layer is None or current_indent != 4:
            continue
        qtype_match = re.match(r'^\s+qtype:\s*(\S+)', line)
        if qtype_match and qtype_match.group(1).lower() == 'u8':
            quantizable_layers.add(current_layer)
    return quantizable_layers


def resolve_report_layer_name(
        report_layer_name, quantizable_layers, match_index=None):
    """Map a Toolkit report tensor to one unambiguous config operator."""
    normalized_name = normalize_layer_name(report_layer_name)
    if normalized_name in quantizable_layers:
        return normalized_name

    report_key = report_layer_key(normalized_name)
    if match_index is None:
        match_index = build_layer_match_index(quantizable_layers)

    exact_candidates = match_index.get(report_key, [])
    if len(exact_candidates) > 1:
        raise ValueError(
            'Ambiguous exact layer match for report "{}": {}'.format(
                report_layer_name, ', '.join(exact_candidates)))
    if exact_candidates:
        return exact_candidates[0]

    # Do not use general prefix matching. It can map names such as "layer_1"
    # to "layer_10". Only known Toolkit alias suffixes are accepted.
    fallback_candidates = []
    for layer_key, layer_names in match_index.items():
        if not report_key.startswith('{}{}'.format(layer_key, '_')):
            continue
        suffix = report_key[len(layer_key):]
        if not is_safe_alias_suffix(suffix):
            continue
        fallback_candidates.extend(layer_names)

    if len(fallback_candidates) > 1:
        raise ValueError(
            'Ambiguous alias layer match for report "{}": {}'.format(
                report_layer_name, ', '.join(sorted(fallback_candidates))))
    if not fallback_candidates:
        return None
    return fallback_candidates[0]


def split_report_line(line):
    return [token for token in re.split(r'[\s,]+', line.strip()) if token]


def parse_number(token):
    try:
        return float(token)
    except ValueError:
        return None


def parse_accuracy_report_text(report_text, report_name):
    lines = report_text.splitlines()
    metric_header_indices = {}
    for line in lines:
        tokens = split_report_line(line)
        for index, token in enumerate(tokens):
            lowered = token.lower()
            if '=' in token or ':' in token:
                continue
            if 'cosine' in lowered and 'norm' in lowered:
                metric_header_indices['cosine'] = index
            elif (('eculidean' in lowered or 'euclidean' in lowered) and
                  'norm' in lowered):
                metric_header_indices['euclidean'] = index
        if metric_header_indices:
            break

    number_pattern = (
        r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?')
    cosine_pattern = re.compile(
        r'(?:cosine[_ ]?norm|normalized[_ ]?cosine)\s*[:=]\s*'
        r'(?P<value>{})'.format(number_pattern),
        re.IGNORECASE)
    euclidean_pattern = re.compile(
        r'(?:eculidean|euclidean)[_ ]?norm\s*[:=]\s*'
        r'(?P<value>{})'.format(number_pattern),
        re.IGNORECASE)

    entries = []
    for line in lines:
        stripped_line = line.strip()
        if not stripped_line or stripped_line.startswith('#'):
            continue
        tokens = split_report_line(stripped_line)
        layer_name = tokens[0] if tokens else None
        if layer_name is None:
            continue
        if parse_number(layer_name) is not None and len(tokens) > 1:
            layer_name = tokens[1]

        cosine_value = None
        euclidean_value = None
        cosine_match = cosine_pattern.search(stripped_line)
        euclidean_match = euclidean_pattern.search(stripped_line)
        if cosine_match:
            cosine_value = float(cosine_match.group('value'))
        if euclidean_match:
            euclidean_value = float(euclidean_match.group('value'))

        # Support table-style reports where metric values are separate tokens.
        if not cosine_match and 'cosine' in metric_header_indices:
            index = metric_header_indices['cosine']
            if len(tokens) > index:
                cosine_value = parse_number(tokens[index])
        if not euclidean_match and 'euclidean' in metric_header_indices:
            index = metric_header_indices['euclidean']
            if len(tokens) > index:
                euclidean_value = parse_number(tokens[index])

        if cosine_value is not None and not 0.0 <= cosine_value <= 1.000001:
            cosine_value = None
        if euclidean_value is not None and euclidean_value < 0.0:
            euclidean_value = None
        if cosine_value is None and euclidean_value is None:
            continue
        entries.append((
            normalize_layer_name(layer_name), cosine_value, euclidean_value))

    if not entries:
        raise ValueError(
            'Could not parse cosine_norm or eculidean_norm values from '
            'accuracy report: {}'.format(report_name))
    return entries


def parse_accuracy_report(report_path):
    with open(report_path, 'r') as report_file:
        return parse_accuracy_report_text(
            report_file.read(), report_path)


def is_depth_output_candidate(layer_name):
    """Classify layers near the depth output for reporting and tie-breaking."""
    return (
        layer_name.startswith('attach_') or
        layer_name.startswith('Conv_model.23_head_head.1_ConvTranspose_rknn_') or
        layer_name.startswith('Reshape_model.23_head_head.1_ConvTranspose_rknn_') or
        layer_name.startswith('Transpose_model.23_head_head.1_ConvTranspose_rknn_') or
        layer_name.startswith('Conv_/model.23/head/') or
        layer_name.startswith('Sigmoid_/model.23/head/') or
        layer_name.startswith('Pow_/model.23/Pow_6') or
        layer_name.startswith('Mul_/model.23/Mul_5') or
        layer_name.startswith('Conv_model.23_Resize_2_rknn_') or
        layer_name.startswith('Reshape_model.23_Resize_2_rknn_') or
        layer_name.startswith('Transpose_model.23_Resize_2_rknn_'))


def normalized_layer_error(entry):
    _, cosine_value, euclidean_value = entry
    cosine_error = (
        1.0 - cosine_value if cosine_value is not None else 0.0)
    euclidean_error = euclidean_value if euclidean_value is not None else 0.0
    return max(cosine_error, euclidean_error)


def sensitive_layer_sort_key(entry):
    layer_name = entry[0]
    # Depth-output layers are only a tie-breaker. Severity remains the primary
    # criterion, so no layer is promoted to FP solely by its name.
    depth_head_priority = 0 if is_depth_output_candidate(layer_name) else 1
    return -normalized_layer_error(entry), depth_head_priority, layer_name


def select_sensitive_layers(
        report_path, config_path, cosine_threshold, euclidean_threshold,
        max_fp_layers):
    if max_fp_layers < 1:
        raise ValueError('--max-fp-layers must be positive')
    if not 0.0 < cosine_threshold <= 1.0:
        raise ValueError('--cosine-threshold must be in (0, 1]')
    if euclidean_threshold < 0.0:
        raise ValueError('--euclidean-threshold must be non-negative')

    with open(config_path, 'r') as config_file:
        config_text = config_file.read()
    report_entries = parse_accuracy_report(report_path)
    quantizable_layers = get_quantizable_layer_names(config_text)
    match_index = build_layer_match_index(quantizable_layers)

    matched_by_layer = {}
    layer_order = []
    for report_layer_name, cosine_value, euclidean_value in report_entries:
        layer_name = resolve_report_layer_name(
            report_layer_name, quantizable_layers, match_index)
        if layer_name is None:
            continue
        if layer_name not in matched_by_layer:
            matched_by_layer[layer_name] = (
                layer_name, cosine_value, euclidean_value)
            layer_order.append(layer_name)
            continue

        # Equivalent graph aliases can appear several times. Keep the worst
        # value from either metric instead of whichever alias appears first.
        _, old_cosine, old_euclidean = matched_by_layer[layer_name]
        if old_cosine is None:
            merged_cosine = cosine_value
        elif cosine_value is None:
            merged_cosine = old_cosine
        else:
            merged_cosine = min(old_cosine, cosine_value)
        if old_euclidean is None:
            merged_euclidean = euclidean_value
        elif euclidean_value is None:
            merged_euclidean = old_euclidean
        else:
            merged_euclidean = max(old_euclidean, euclidean_value)
        matched_by_layer[layer_name] = (
            layer_name, merged_cosine, merged_euclidean)

    matched_entries = [matched_by_layer[name] for name in layer_order]

    threshold_entries = [
        entry for entry in matched_entries
        if ((entry[1] is not None and entry[1] < cosine_threshold) or
            (entry[2] is not None and entry[2] > euclidean_threshold))]
    threshold_entries.sort(key=sensitive_layer_sort_key)
    selected_entries = threshold_entries[:max_fp_layers]
    return matched_entries, selected_entries


def backup_path(path, suffix):
    candidate = '{}{}'.format(path, suffix)
    index = 1
    while os.path.exists(candidate):
        candidate = '{}{}.{}'.format(path, suffix, index)
        index += 1
    return candidate


def write_customized_layers(config_path, selected_entries, fp_dtype):
    with open(config_path, 'r') as config_file:
        config_text = config_file.read()

    selected_layer_names = [entry[0] for entry in selected_entries]
    if len(selected_layer_names) != len(set(selected_layer_names)):
        raise ValueError(
            'Duplicate layers selected for customized quantization: {}'.format(
                ', '.join(selected_layer_names)))

    lines = ['customized_quantize_layers:']
    for layer_name, _, _ in selected_entries:
        lines.append('  "{}": {}'.format(layer_name, fp_dtype))
    replacement = '{}\n'.format('\n'.join(lines))
    updated_config, replacement_count = re.subn(
        r'^customized_quantize_layers:.*?(?=^quantize_parameters:)',
        replacement,
        config_text,
        count=1,
        flags=re.MULTILINE | re.DOTALL)
    if replacement_count != 1:
        raise ValueError(
            'Could not locate customized_quantize_layers in {}'.format(
                config_path))

    saved_backup_path = backup_path(config_path, '.before_auto_fp')
    with open(saved_backup_path, 'w', newline='\n') as backup_file:
        backup_file.write(config_text)
    with open(config_path, 'w', newline='\n') as config_file:
        config_file.write(updated_config)
    return saved_backup_path


def choose_accuracy_report(output_dir, analysis_target):
    candidates = []
    if analysis_target:
        candidates.append(os.path.join(
            output_dir, 'individual_qnt_error_analysis_on_npu.txt'))
    candidates.append(os.path.join(
        output_dir, 'individual_qnt_error_analysis.txt'))
    candidates.append(os.path.join(
        output_dir, 'individual_qnt_error_analysis_captured.txt'))
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        'Toolkit accuracy report not found in {}'.format(output_dir))


def run_hybrid_step1(prepared_model_path, platform, dataset_path):
    rknn = RKNN(verbose=False)
    try:
        ret = load_model(rknn, prepared_model_path, platform)
        if ret != 0:
            return ret
        print('--> Hybrid quantization step1')
        ret = rknn.hybrid_quantization_step1(dataset=dataset_path)
        if ret != 0:
            print('Hybrid quantization step1 failed!')
            return ret
        print('done')
    finally:
        rknn.release()
    return 0


def run_auto(args, dataset_path):
    prepared_model_path = prepare_model(
        args.model_path, args.legacy_tf_resize, args.legacy_tf_resize_no_pad)
    if prepared_model_path is None:
        return 1

    try:
        analysis_output_dir = resolve_accuracy_output_dir(
            args.analysis_output_dir)
        analysis_input_path, analysis_image = write_accuracy_input(
            dataset_path, args.analysis_input)
        print('Accuracy-analysis input: {}'.format(analysis_image))
        ret = run_normal_accuracy_analysis(
            prepared_model_path,
            args.platform,
            dataset_path,
            analysis_input_path,
            analysis_output_dir,
            args.analysis_target,
            args.device_id)
        if ret != 0:
            return ret

        ret = run_hybrid_step1(prepared_model_path, args.platform, dataset_path)
        if ret != 0:
            return ret

        config_path = 'main_graph.quantization.cfg'
        report_path = choose_accuracy_report(
            analysis_output_dir, args.analysis_target)
        matched_entries, selected_entries = select_sensitive_layers(
            report_path,
            config_path,
            args.cosine_threshold,
            args.euclidean_threshold,
            args.max_fp_layers)
        if not selected_entries:
            print('No quantization-sensitive layers matched cosine_norm < {:.4f} '
                  'or eculidean_norm > {:.4f}. Hybrid config remains all U8.'.format(
                      args.cosine_threshold, args.euclidean_threshold))
        else:
            backup = write_customized_layers(
                config_path, selected_entries, args.fp_dtype)
            depth_output_count = sum(
                1 for layer_name, _, _ in selected_entries
                if is_depth_output_candidate(layer_name))
            print('Selected sensitive layers ({}, dtype={}, depth-output '
                  'candidates selected={}):'.format(
                      len(selected_entries), args.fp_dtype, depth_output_count))
            for layer_name, cosine_value, euclidean_value in selected_entries:
                cosine_text = (
                    '{:.6f}'.format(cosine_value)
                    if cosine_value is not None else 'n/a')
                euclidean_text = (
                    '{:.6f}'.format(euclidean_value)
                    if euclidean_value is not None else 'n/a')
                print('  cosine_norm={} eculidean_norm={} severity={:.6f} {}'.format(
                    cosine_text, euclidean_text,
                    normalized_layer_error(
                        (layer_name, cosine_value, euclidean_value)),
                    layer_name))
            print('Hybrid config backup: {}'.format(backup))
        print('Accuracy report: {}'.format(report_path))
        print('Matched quantizable layers: {}'.format(len(matched_entries)))

        return run_step2_with_paths(
            args.platform,
            dataset_path,
            'main_graph.json',
            'main_graph.data',
            config_path,
            args.output_path)
    except (OSError, ValueError) as error:
        print('Automatic hybrid quantization failed: {}'.format(error))
        return 1


def run_step2_with_paths(
        platform, dataset_path, model_input, data_input,
        quantization_cfg, output_path):
    artifact_paths = (model_input, data_input, quantization_cfg)
    missing_paths = [path for path in artifact_paths if not os.path.isfile(path)]
    if missing_paths:
        print('Hybrid step1 artifact not found: {}'.format(', '.join(missing_paths)))
        return 1

    rknn = RKNN(verbose=False)
    try:
        print('--> Config model')
        config_rknn(rknn, platform)
        print('done')

        print('--> Hybrid quantization step2')
        ret = rknn.hybrid_quantization_step2(
            model_input=model_input,
            data_input=data_input,
            model_quantization_cfg=quantization_cfg,
            dataset=dataset_path)
        if ret != 0:
            print('Hybrid quantization step2 failed!')
            return ret
        print('done')

        print('--> Export RKNN model')
        ret = rknn.export_rknn(output_path)
        if ret != 0:
            print('Export RKNN model failed!')
            return ret
        print('done')
    finally:
        rknn.release()
    return 0


def run_step2(args, dataset_path):
    return run_step2_with_paths(
        args.platform,
        dataset_path,
        args.model_input,
        args.data_input,
        args.quantization_cfg,
        args.output_path)


def main():
    args = parse_args()
    if not os.path.isfile(args.dataset):
        print('Input dataset list not found: {}'.format(args.dataset))
        return 1
    try:
        resolved_dataset_path, image_count = write_resolved_dataset(args.dataset)
    except (OSError, ValueError) as error:
        print('Invalid calibration dataset: {}'.format(error))
        return 1
    print('Hybrid quantization calibration images: {}'.format(image_count))
    print('Resolved calibration dataset: {}'.format(resolved_dataset_path))

    if args.stage == 'step1':
        return run_step1(args, resolved_dataset_path)
    if args.stage == 'auto':
        return run_auto(args, resolved_dataset_path)
    return run_step2(args, resolved_dataset_path)


if __name__ == '__main__':
    sys.exit(main())
