// Copyright (c) 2026 by Rockchip Electronics Co., Ltd. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <chrono>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "file_utils.h"
#include "image_utils.h"
#include "yolo26_depth.h"

static void dump_tensor_attr(rknn_tensor_attr *attr)
{
    printf("  index=%d, name=%s, n_dims=%d, dims=[",
           attr->index, attr->name, attr->n_dims);
    for (uint32_t i = 0; i < attr->n_dims; ++i)
    {
        printf("%d%s", attr->dims[i], i + 1 == attr->n_dims ? "" : ", ");
    }
    printf("], n_elems=%d, size=%d, fmt=%s, type=%s, qnt_type=%s, zp=%d, scale=%f\n",
           attr->n_elems, attr->size, get_format_string(attr->fmt),
           get_type_string(attr->type), get_qnt_type_string(attr->qnt_type),
           attr->zp, attr->scale);
}

static int get_tensor_shape(const rknn_tensor_attr *attr,
                            int *width,
                            int *height,
                            int *channel)
{
    if (attr->n_dims < 3)
    {
        return -1;
    }

    if (attr->fmt == RKNN_TENSOR_NCHW)
    {
        *width = attr->dims[0];
        *height = attr->dims[1];
        *channel = attr->dims[2];
        return 0;
    }

    if (attr->fmt == RKNN_TENSOR_NHWC)
    {
        *channel = attr->dims[0];
        *width = attr->dims[1];
        *height = attr->dims[2];
        return 0;
    }

    return -1;
}

void release_depth_result(depth_result_t *depth_result)
{
    if (depth_result != NULL && depth_result->data != NULL)
    {
        free(depth_result->data);
        depth_result->data = NULL;
        depth_result->width = 0;
        depth_result->height = 0;
    }
}

int init_yolo26_depth_model(const char *model_path, rknn_app_context_t *app_ctx)
{
    if (model_path == NULL || app_ctx == NULL)
    {
        return -1;
    }

    const std::chrono::steady_clock::time_point model_load_start =
        std::chrono::steady_clock::now();
    char *model = NULL;
    int model_len = read_data_from_file(model_path, &model);
    if (model == NULL)
    {
        printf("load_model fail!\n");
        return -1;
    }

    rknn_context ctx = 0;
    int ret;
#ifdef RKNPU1
    ret = rknn_init(&ctx, model, model_len, 0);
#else
    ret = rknn_init(&ctx, model, model_len, 0, NULL);
#endif
    free(model);
    if (ret < 0)
    {
        printf("rknn_init fail! ret=%d\n", ret);
        return -1;
    }

    rknn_input_output_num io_num;
    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC)
    {
        printf("rknn_query RKNN_QUERY_IN_OUT_NUM fail! ret=%d\n", ret);
        rknn_destroy(ctx);
        return -1;
    }

    if (io_num.n_input != 1 || io_num.n_output != 1)
    {
        printf("YOLO26 depth model requires one input and one output, got %d inputs and %d outputs.\n",
               io_num.n_input, io_num.n_output);
        rknn_destroy(ctx);
        return -1;
    }

    printf("model input num: %d, output num: %d\n", io_num.n_input, io_num.n_output);

    rknn_tensor_attr input_attrs[1];
    rknn_tensor_attr output_attrs[1];
    memset(input_attrs, 0, sizeof(input_attrs));
    memset(output_attrs, 0, sizeof(output_attrs));

    input_attrs[0].index = 0;
    ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, input_attrs, sizeof(input_attrs[0]));
    if (ret != RKNN_SUCC)
    {
        printf("rknn_query input attr fail! ret=%d\n", ret);
        rknn_destroy(ctx);
        return -1;
    }

    output_attrs[0].index = 0;
    ret = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, output_attrs, sizeof(output_attrs[0]));
    if (ret != RKNN_SUCC)
    {
        printf("rknn_query output attr fail! ret=%d\n", ret);
        rknn_destroy(ctx);
        return -1;
    }

    printf("input tensors:\n");
    dump_tensor_attr(input_attrs);
    printf("output tensors:\n");
    dump_tensor_attr(output_attrs);

    int model_width = 0;
    int model_height = 0;
    int model_channel = 0;
    if (get_tensor_shape(input_attrs, &model_width, &model_height, &model_channel) != 0 ||
        model_channel != 3)
    {
        printf("Unsupported input tensor format or channel count.\n");
        rknn_destroy(ctx);
        return -1;
    }

    app_ctx->input_attrs = (rknn_tensor_attr *)malloc(sizeof(input_attrs));
    app_ctx->output_attrs = (rknn_tensor_attr *)malloc(sizeof(output_attrs));
    if (app_ctx->input_attrs == NULL || app_ctx->output_attrs == NULL)
    {
        free(app_ctx->input_attrs);
        free(app_ctx->output_attrs);
        app_ctx->input_attrs = NULL;
        app_ctx->output_attrs = NULL;
        rknn_destroy(ctx);
        return -1;
    }

    memcpy(app_ctx->input_attrs, input_attrs, sizeof(input_attrs));
    memcpy(app_ctx->output_attrs, output_attrs, sizeof(output_attrs));
    app_ctx->rknn_ctx = ctx;
    app_ctx->io_num = io_num;
    app_ctx->model_width = model_width;
    app_ctx->model_height = model_height;
    app_ctx->model_channel = model_channel;

    printf("model input height=%d, width=%d, channel=%d\n",
           app_ctx->model_height, app_ctx->model_width, app_ctx->model_channel);
    const std::chrono::steady_clock::time_point model_load_end =
        std::chrono::steady_clock::now();
    const double model_load_time_ms =
        std::chrono::duration<double, std::milli>(model_load_end - model_load_start).count();
    printf("Model load time: %.2f ms\n", model_load_time_ms);
    return 0;
}

int release_yolo26_depth_model(rknn_app_context_t *app_ctx)
{
    if (app_ctx == NULL)
    {
        return -1;
    }

    free(app_ctx->input_attrs);
    free(app_ctx->output_attrs);
    app_ctx->input_attrs = NULL;
    app_ctx->output_attrs = NULL;

    if (app_ctx->rknn_ctx != 0)
    {
        rknn_destroy(app_ctx->rknn_ctx);
        app_ctx->rknn_ctx = 0;
    }

    return 0;
}

int inference_yolo26_depth_model(rknn_app_context_t *app_ctx,
                                 image_buffer_t *src_img,
                                 depth_result_t *depth_result)
{
    if (app_ctx == NULL || src_img == NULL || depth_result == NULL)
    {
        return -1;
    }

    release_depth_result(depth_result);

    image_buffer_t input_image;
    rknn_input input;
    rknn_output output;
    int output_width = 0;
    int output_height = 0;
    int output_channel = 0;
    int ret = 0;
    std::chrono::steady_clock::time_point inference_start;
    std::chrono::steady_clock::time_point inference_end;
    double inference_time_ms = 0.0;
    memset(&input_image, 0, sizeof(input_image));
    memset(&input, 0, sizeof(input));
    memset(&output, 0, sizeof(output));

    input_image.width = app_ctx->model_width;
    input_image.height = app_ctx->model_height;
    input_image.format = IMAGE_FORMAT_RGB888;
    input_image.size = get_image_size(&input_image);
    input_image.virt_addr = (unsigned char *)malloc(input_image.size);
    if (input_image.virt_addr == NULL)
    {
        printf("malloc input buffer fail!\n");
        return -1;
    }

    ret = convert_image(src_img, &input_image, NULL, NULL, 0);
    if (ret < 0)
    {
        printf("convert_image fail! ret=%d\n", ret);
        goto out;
    }

    input.index = 0;
    input.type = RKNN_TENSOR_UINT8;
    input.fmt = RKNN_TENSOR_NHWC;
    input.size = input_image.size;
    input.buf = input_image.virt_addr;
    ret = rknn_inputs_set(app_ctx->rknn_ctx, 1, &input);
    if (ret < 0)
    {
        printf("rknn_inputs_set fail! ret=%d\n", ret);
        goto out;
    }

    inference_start = std::chrono::steady_clock::now();
    ret = rknn_run(app_ctx->rknn_ctx, NULL);
    inference_end = std::chrono::steady_clock::now();
    inference_time_ms =
        std::chrono::duration<double, std::milli>(inference_end - inference_start).count();
    if (ret < 0)
    {
        printf("rknn_run fail! ret=%d\n", ret);
        goto out;
    }
    printf("NPU inference time: %.2f ms\n", inference_time_ms);

    output.index = 0;
    output.want_float = 1;
    ret = rknn_outputs_get(app_ctx->rknn_ctx, 1, &output, NULL);
    if (ret < 0)
    {
        printf("rknn_outputs_get fail! ret=%d\n", ret);
        goto out;
    }

    if (get_tensor_shape(app_ctx->output_attrs, &output_width, &output_height, &output_channel) != 0 ||
        output_channel != 1 ||
        app_ctx->output_attrs[0].n_elems !=
            (uint32_t)(output_width * output_height))
    {
        printf("Expected a single-channel depth output, but got %d elements.\n",
               app_ctx->output_attrs[0].n_elems);
        ret = -1;
        goto release_output;
    }

    depth_result->data = (float *)malloc(output_width * output_height * sizeof(float));
    if (depth_result->data == NULL)
    {
        printf("malloc depth buffer fail!\n");
        ret = -1;
        goto release_output;
    }

    memcpy(depth_result->data, output.buf, output_width * output_height * sizeof(float));
    depth_result->width = output_width;
    depth_result->height = output_height;

release_output:
    rknn_outputs_release(app_ctx->rknn_ctx, 1, &output);
    if (ret != RKNN_SUCC)
    {
        release_depth_result(depth_result);
    }

out:
    free(input_image.virt_addr);
    return ret;
}
