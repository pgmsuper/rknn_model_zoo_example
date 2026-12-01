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

#ifndef _RKNN_DEMO_YOLO26_DEPTH_H_
#define _RKNN_DEMO_YOLO26_DEPTH_H_

#include "common.h"
#include "rknn_api.h"

typedef struct {
    rknn_context rknn_ctx;
    rknn_input_output_num io_num;
    rknn_tensor_attr *input_attrs;
    rknn_tensor_attr *output_attrs;
    int model_channel;
    int model_width;
    int model_height;
} rknn_app_context_t;

typedef struct {
    float *data;
    int width;
    int height;
} depth_result_t;

int init_yolo26_depth_model(const char *model_path, rknn_app_context_t *app_ctx);

int release_yolo26_depth_model(rknn_app_context_t *app_ctx);

int inference_yolo26_depth_model(rknn_app_context_t *app_ctx,
                                 image_buffer_t *img,
                                 depth_result_t *depth_result);

void release_depth_result(depth_result_t *depth_result);

#endif  // _RKNN_DEMO_YOLO26_DEPTH_H_
