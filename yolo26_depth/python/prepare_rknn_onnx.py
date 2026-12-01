import argparse
import os

import onnx
import numpy as np
from onnx import helper, numpy_helper, shape_inference


RKNN_MAX_ONNX_OPSET = 11


def get_default_opset(model):
    for opset in model.opset_import:
        if opset.domain in ('', 'ai.onnx'):
            return opset.version
    return None


def get_node_attributes(node):
    attributes = {}
    for attribute in node.attribute:
        if attribute.ints:
            attributes[attribute.name] = list(attribute.ints)
        else:
            attributes[attribute.name] = attribute.i
    return attributes


def get_string_attribute(node, name):
    for attribute in node.attribute:
        if attribute.name == name:
            if attribute.type != onnx.AttributeProto.STRING:
                raise ValueError(
                    'Node {} attribute {} is not a string.'.format(
                        node.name or '<unnamed>', name))
            return attribute.s.decode('utf-8')
    return None


def set_string_attribute(node, name, value):
    for attribute in node.attribute:
        if attribute.name == name:
            attribute.s = value.encode('utf-8')
            return
    node.attribute.extend([helper.make_attribute(name, value)])


def get_value_shape(model, value_name):
    values = list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info)
    for value in values:
        if value.name != value_name:
            continue
        return [dimension.dim_value for dimension in value.type.tensor_type.shape.dim]
    raise ValueError(
        'Missing static shape for tensor {}. Re-export a fixed-shape model with '
        '"imgsz=640", "opset=11", "simplify=True", and "dynamic=False".'.format(value_name))


def ensure_static_node_output_shapes(model):
    value_shapes = {}
    values = list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info)
    for value in values:
        tensor_type = value.type.tensor_type
        if not tensor_type.HasField('shape'):
            continue
        value_shapes[value.name] = [
            dimension.dim_value for dimension in tensor_type.shape.dim
        ]

    missing_outputs = []
    for node in model.graph.node:
        for output_name in node.output:
            if not output_name:
                continue
            output_shape = value_shapes.get(output_name)
            if output_shape is None or any(value <= 0 for value in output_shape):
                missing_outputs.append(output_name)

    if missing_outputs:
        raise ValueError(
            'Missing static shapes after ONNX preparation: {}. Re-export a fixed-shape '
            'model with "imgsz=640", "opset=11", "simplify=True", and '
            '"dynamic=False".'.format(', '.join(missing_outputs[:8])))


def get_value_element_type(model, value_name):
    values = list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info)
    for value in values:
        if value.name == value_name:
            return value.type.tensor_type.elem_type
    raise ValueError('Missing tensor type for {}.'.format(value_name))


def add_value_info(model, name, element_type, shape):
    for value in model.graph.value_info:
        if value.name == name:
            return
    model.graph.value_info.append(helper.make_tensor_value_info(name, element_type, shape))


def add_initializer(model, name, values):
    model.graph.initializer.append(numpy_helper.from_array(values, name=name))


def get_constant_node_value(node):
    if node.op_type != 'Constant':
        return None
    for attribute in node.attribute:
        if attribute.name == 'value' and attribute.type == onnx.AttributeProto.TENSOR:
            return numpy_helper.to_array(attribute.t)
    return None


def get_static_constant_values(model):
    values = {
        initializer.name: numpy_helper.to_array(initializer)
        for initializer in model.graph.initializer
    }
    for node in model.graph.node:
        value = get_constant_node_value(node)
        if value is not None and len(node.output) == 1:
            values[node.output[0]] = value
    return values


def rewrite_stride2_conv_transpose(model, node, initializers):
    attributes = get_node_attributes(node)
    kernel_shape = attributes.get('kernel_shape')
    strides = attributes.get('strides', [1, 1])
    pads = attributes.get('pads', [0, 0, 0, 0])
    dilations = attributes.get('dilations', [1, 1])
    output_padding = attributes.get('output_padding', [0, 0])
    group = attributes.get('group', 1)

    if (kernel_shape != [2, 2] or strides != [2, 2] or pads != [0, 0, 0, 0] or
            dilations != [1, 1] or output_padding != [0, 0] or group != 1):
        raise ValueError(
            'ConvTranspose node {} is not the supported kernel=2, stride=2, pad=0 form. '
            'kernel_shape={}, strides={}, pads={}, dilations={}, output_padding={}, group={}'.format(
                node.name or '<unnamed>', kernel_shape, strides, pads, dilations,
                output_padding, group))

    if len(node.input) not in (2, 3):
        raise ValueError('ConvTranspose node {} has an unsupported input count {}.'.format(
            node.name or '<unnamed>', len(node.input)))

    input_shape = get_value_shape(model, node.input[0])
    output_shape = get_value_shape(model, node.output[0])
    if len(input_shape) != 4 or len(output_shape) != 4 or any(value <= 0 for value in input_shape + output_shape):
        raise ValueError('ConvTranspose node {} requires static NCHW shapes.'.format(
            node.name or '<unnamed>'))

    weights = initializers[node.input[1]]
    if weights.ndim != 4 or weights.shape[2:] != (2, 2):
        raise ValueError('ConvTranspose node {} has unsupported weight shape {}.'.format(
            node.name or '<unnamed>', weights.shape))

    input_channels, output_channels = weights.shape[:2]
    if input_shape[1] != input_channels or output_shape[1] != output_channels:
        raise ValueError('ConvTranspose node {} channel shape does not match its weights.'.format(
            node.name or '<unnamed>'))
    if output_shape[2] != input_shape[2] * 2 or output_shape[3] != input_shape[3] * 2:
        raise ValueError('ConvTranspose node {} output shape is not a 2x spatial upsample.'.format(
            node.name or '<unnamed>'))

    if len(node.input) == 3:
        bias = initializers[node.input[2]]
    else:
        bias = np.zeros(output_channels, dtype=weights.dtype)
    if bias.shape != (output_channels,):
        raise ValueError('ConvTranspose node {} has unsupported bias shape {}.'.format(
            node.name or '<unnamed>', bias.shape))

    # A 2x2, stride-2 transposed convolution has no overlapping kernel windows. A 1x1
    # convolution produces the four sub-pixel values, and reshape/transpose restores them.
    pixel_channels = output_channels * 4
    pixel_weights = np.empty((pixel_channels, input_channels, 1, 1), dtype=weights.dtype)
    pixel_bias = np.empty(pixel_channels, dtype=bias.dtype)
    for output_channel in range(output_channels):
        for kernel_row in range(2):
            for kernel_column in range(2):
                pixel_channel = output_channel * 4 + kernel_row * 2 + kernel_column
                pixel_weights[pixel_channel, :, 0, 0] = weights[:, output_channel,
                                                                 kernel_row, kernel_column]
                pixel_bias[pixel_channel] = bias[output_channel]

    prefix = '{}_rknn'.format(node.name.replace('/', '_').strip('_') or 'conv_transpose')
    weight_name = '{}_weight'.format(prefix)
    bias_name = '{}_bias'.format(prefix)
    reshape1_shape_name = '{}_reshape1_shape'.format(prefix)
    reshape2_shape_name = '{}_reshape2_shape'.format(prefix)
    conv_output = '{}_conv_output'.format(prefix)
    reshape1_output = '{}_reshape1_output'.format(prefix)
    transpose_output = '{}_transpose_output'.format(prefix)

    add_initializer(model, weight_name, pixel_weights)
    add_initializer(model, bias_name, pixel_bias)
    add_initializer(model, reshape1_shape_name,
                    np.asarray([input_shape[0], output_channels, 2, 2,
                                input_shape[2], input_shape[3]], dtype=np.int64))
    add_initializer(model, reshape2_shape_name,
                    np.asarray(output_shape, dtype=np.int64))
    element_type = get_value_element_type(model, node.input[0])
    add_value_info(model, conv_output, element_type,
                   [input_shape[0], pixel_channels, input_shape[2], input_shape[3]])
    add_value_info(model, reshape1_output, element_type,
                   [input_shape[0], output_channels, 2, 2,
                    input_shape[2], input_shape[3]])
    add_value_info(model, transpose_output, element_type,
                   [input_shape[0], output_channels, input_shape[2], 2,
                    input_shape[3], 2])

    return [
        helper.make_node(
            'Conv',
            inputs=[node.input[0], weight_name, bias_name],
            outputs=[conv_output],
            name='{}_conv'.format(prefix),
            kernel_shape=[1, 1],
            strides=[1, 1],
            pads=[0, 0, 0, 0],
        ),
        helper.make_node(
            'Reshape',
            inputs=[conv_output, reshape1_shape_name],
            outputs=[reshape1_output],
            name='{}_reshape1'.format(prefix),
        ),
        helper.make_node(
            'Transpose',
            inputs=[reshape1_output],
            outputs=[transpose_output],
            name='{}_transpose'.format(prefix),
            perm=[0, 1, 4, 2, 5, 3],
        ),
        helper.make_node(
            'Reshape',
            inputs=[transpose_output, reshape2_shape_name],
            outputs=list(node.output),
            name='{}_reshape2'.format(prefix),
        ),
    ]


def rewrite_half_pixel_resize_for_legacy_tensorflow(model, node, use_edge_pad):
    mode = get_string_attribute(node, 'mode') or 'nearest'
    coordinate_mode = get_string_attribute(node, 'coordinate_transformation_mode')
    node_name = node.name or '<unnamed>'

    # In ONNX Resize-11, omitted coordinate_transformation_mode defaults to half_pixel.
    if coordinate_mode not in (None, 'half_pixel'):
        return None

    if mode != 'linear':
        raise ValueError(
            'Legacy TensorFlow Resize rewrite only supports linear half_pixel Resize nodes. '
            'Node {} uses mode={}. Upgrade TensorFlow to 1.14.0 or later instead.'.format(
                node_name, mode))

    input_shape = get_value_shape(model, node.input[0])
    output_shape = get_value_shape(model, node.output[0])
    if (len(input_shape) != 4 or len(output_shape) != 4 or
            any(value <= 0 for value in input_shape + output_shape)):
        raise ValueError(
            'Legacy TensorFlow Resize rewrite requires static NCHW shapes for node {}. '
            'Upgrade TensorFlow to 1.14.0 or later instead.'.format(node_name))

    batch, channels, input_height, input_width = input_shape
    output_batch, output_channels, output_height, output_width = output_shape
    if (batch != output_batch or channels != output_channels or
            output_height % input_height != 0 or output_width % input_width != 0):
        raise ValueError(
            'Legacy TensorFlow Resize rewrite only supports fixed integer NCHW upsampling. '
            'Node {} has input shape {} and output shape {}. Upgrade TensorFlow to '
            '1.14.0 or later instead.'.format(node_name, input_shape, output_shape))

    scale_height = output_height // input_height
    scale_width = output_width // input_width
    if scale_height < 2 or scale_width < 2:
        raise ValueError(
            'Legacy TensorFlow Resize rewrite only supports integer upsampling. '
            'Node {} has input shape {} and output shape {}. Upgrade TensorFlow to '
            '1.14.0 or later instead.'.format(node_name, input_shape, output_shape))

    # PyTorch bilinear interpolate(scale_factor=2, align_corners=False) is ONNX
    # Resize(mode=linear, coordinate_transformation_mode=half_pixel). For each channel,
    # edge-pad once, produce exact sub-pixel values with a 3x3 grouped convolution,
    # then rearrange them to the requested integer scale. This avoids TensorFlow's
    # half_pixel Resize path.
    row_weights = get_half_pixel_axis_weights(scale_height)
    column_weights = get_half_pixel_axis_weights(scale_width)
    pixel_channels = channels * scale_height * scale_width
    weights = np.zeros((pixel_channels, 1, 3, 3), dtype=np.float32)
    for channel in range(channels):
        for row_index, row_values in enumerate(row_weights):
            for column_index, column_values in enumerate(column_weights):
                pixel_channel = (
                    channel * scale_height * scale_width +
                    row_index * scale_width + column_index)
                for row_offset, row_weight in row_values:
                    for column_offset, column_weight in column_values:
                        weights[pixel_channel, 0, row_offset + 1, column_offset + 1] = (
                            row_weight * column_weight)

    prefix = '{}_rknn'.format(node.name.replace('/', '_').strip('_') or 'resize')
    pad_shape_name = '{}_pad_shape'.format(prefix)
    weight_name = '{}_weight'.format(prefix)
    reshape1_shape_name = '{}_reshape1_shape'.format(prefix)
    reshape2_shape_name = '{}_reshape2_shape'.format(prefix)
    padded_output = '{}_padded_output'.format(prefix)
    conv_output = '{}_conv_output'.format(prefix)
    reshape1_output = '{}_reshape1_output'.format(prefix)
    transpose_output = '{}_transpose_output'.format(prefix)

    add_initializer(model, weight_name, weights)
    add_initializer(model, reshape1_shape_name,
                    np.asarray([batch, channels, scale_height, scale_width,
                                input_height, input_width],
                               dtype=np.int64))
    add_initializer(model, reshape2_shape_name,
                    np.asarray(output_shape, dtype=np.int64))
    element_type = get_value_element_type(model, node.input[0])
    if use_edge_pad:
        add_value_info(model, padded_output, element_type,
                       [batch, channels, input_height + 2, input_width + 2])
    add_value_info(model, conv_output, element_type,
                   [batch, pixel_channels, input_height, input_width])
    add_value_info(model, reshape1_output, element_type,
                   [batch, channels, scale_height, scale_width,
                    input_height, input_width])
    add_value_info(model, transpose_output, element_type,
                   [batch, channels, input_height, scale_height,
                    input_width, scale_width])

    nodes = []
    conv_input = node.input[0]
    conv_pads = [1, 1, 1, 1]
    if use_edge_pad:
        add_initializer(model, pad_shape_name,
                        np.asarray([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64))
        nodes.append(helper.make_node(
            'Pad',
            inputs=[node.input[0], pad_shape_name],
            outputs=[padded_output],
            name='{}_edge_pad'.format(prefix),
            mode='edge',
        ))
        conv_input = padded_output
        conv_pads = [0, 0, 0, 0]

    nodes.extend([
        helper.make_node(
            'Conv',
            inputs=[conv_input, weight_name],
            outputs=[conv_output],
            name='{}_conv'.format(prefix),
            group=channels,
            kernel_shape=[3, 3],
            strides=[1, 1],
            pads=conv_pads,
        ),
        helper.make_node(
            'Reshape',
            inputs=[conv_output, reshape1_shape_name],
            outputs=[reshape1_output],
            name='{}_reshape1'.format(prefix),
        ),
        helper.make_node(
            'Transpose',
            inputs=[reshape1_output],
            outputs=[transpose_output],
            name='{}_transpose'.format(prefix),
            perm=[0, 1, 4, 2, 5, 3],
        ),
        helper.make_node(
            'Reshape',
            inputs=[transpose_output, reshape2_shape_name],
            outputs=list(node.output),
            name='{}_reshape2'.format(prefix),
        ),
    ])
    return nodes


def get_half_pixel_axis_weights(scale):
    weights = []
    for output_index in range(scale):
        coordinate = (output_index + 0.5) / scale - 0.5
        lower = int(np.floor(coordinate))
        upper = lower + 1
        if lower < -1 or upper > 1:
            raise ValueError(
                'Unsupported half_pixel integer scale {}.'.format(scale))
        weights.append(((lower, upper - coordinate), (upper, coordinate - lower)))
    return weights


def prepare_onnx_for_rknn(input_path, output_path, legacy_tf_resize=False,
                          legacy_tf_resize_no_pad=False):
    model = onnx.load(input_path)
    opset = get_default_opset(model)
    if opset is None:
        raise ValueError('The model has no default ONNX opset import.')
    if opset > RKNN_MAX_ONNX_OPSET:
        raise ValueError(
            'RKNN-Toolkit1 supports ONNX opset <= {}. The input model uses opset {}. '
            'Re-export the model with "opset=11" instead of changing the opset field '
            'in an existing model.'.format(RKNN_MAX_ONNX_OPSET, opset))

    model = shape_inference.infer_shapes(model)
    initializers = get_static_constant_values(model)
    rewritten_nodes = []
    rewritten_conv_transposes = 0
    rewritten_resizes = 0
    for node in model.graph.node:
        if node.op_type == 'ConvTranspose':
            rewritten_nodes.extend(rewrite_stride2_conv_transpose(model, node, initializers))
            rewritten_conv_transposes += 1
        elif (legacy_tf_resize or legacy_tf_resize_no_pad) and node.op_type == 'Resize':
            replacement_nodes = rewrite_half_pixel_resize_for_legacy_tensorflow(
                model, node, use_edge_pad=not legacy_tf_resize_no_pad)
            if replacement_nodes is None:
                rewritten_nodes.append(node)
            else:
                rewritten_nodes.extend(replacement_nodes)
                rewritten_resizes += 1
        else:
            rewritten_nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rewritten_nodes)

    model = shape_inference.infer_shapes(model)
    ensure_static_node_output_shapes(model)
    onnx.checker.check_model(model)
    onnx.save(model, output_path)
    print('Prepared RKNN-compatible ONNX model: {}'.format(output_path))
    print('Rewritten ConvTranspose nodes: {}'.format(rewritten_conv_transposes))
    if legacy_tf_resize or legacy_tf_resize_no_pad:
        if legacy_tf_resize_no_pad:
            print('Rewritten half_pixel Resize nodes without edge Pad: {}'.format(
                rewritten_resizes))
        else:
            print('Rewritten exact half_pixel Resize nodes for legacy TensorFlow: {}'.format(
                rewritten_resizes))
    return output_path


def default_output_path(input_path):
    name, extension = os.path.splitext(input_path)
    return '{}_rknn{}'.format(name, extension)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Prepare an opset-11 YOLO26 depth ONNX model for RKNN-Toolkit1.')
    parser.add_argument('input_path', help='input ONNX model path')
    parser.add_argument('output_path', nargs='?',
                        help='output ONNX path, default: <input>_rknn.onnx')
    parser.add_argument(
        '--legacy-tf-resize',
        action='store_true',
        help=('replace supported integer-scale linear half_pixel Resize nodes with an exact '
              'Pad/Conv/Reshape/Transpose subgraph for RKNN-Toolkit1 environments '
              'using TensorFlow older than 1.14'),
    )
    parser.add_argument(
        '--legacy-tf-resize-no-pad',
        action='store_true',
        help=('replace supported integer-scale linear half_pixel Resize nodes without '
              'ONNX Pad; only use when RKNN-Toolkit1 fails to build the exact rewrite'),
    )
    args = parser.parse_args()

    output_path = args.output_path or default_output_path(args.input_path)
    prepare_onnx_for_rknn(args.input_path, output_path, args.legacy_tf_resize,
                          args.legacy_tf_resize_no_pad)
