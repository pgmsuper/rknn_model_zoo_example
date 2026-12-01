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

#include <cmath>
#include <cstdio>
#include <cstring>

#include <opencv2/opencv.hpp>

#include "image_utils.h"
#include "yolo26_depth.h"

static bool get_depth_range(const cv::Mat &depth, float *min_depth, float *max_depth)
{
    cv::Mat valid_mask(depth.rows, depth.cols, CV_8UC1, cv::Scalar(0));
    for (int row = 0; row < depth.rows; ++row)
    {
        const float *depth_row = depth.ptr<float>(row);
        unsigned char *mask_row = valid_mask.ptr<unsigned char>(row);
        for (int column = 0; column < depth.cols; ++column)
        {
            mask_row[column] = std::isfinite(depth_row[column]) && depth_row[column] >= 0.0f;
        }
    }

    if (cv::countNonZero(valid_mask) == 0)
    {
        return false;
    }

    double min_value = 0.0;
    double max_value = 0.0;
    cv::minMaxLoc(depth, &min_value, &max_value, NULL, NULL, valid_mask);
    *min_depth = (float)min_value;
    *max_depth = (float)max_value;
    return true;
}

static int save_depth_images(const depth_result_t *depth_result,
                             int output_width,
                             int output_height,
                             const char *visualization_path,
                             const char *depth_path)
{
    cv::Mat depth(depth_result->height, depth_result->width, CV_32FC1, depth_result->data);
    cv::Mat depth_resized;
    cv::resize(depth, depth_resized, cv::Size(output_width, output_height), 0, 0, cv::INTER_LINEAR);

    float min_depth = 0.0f;
    float max_depth = 0.0f;
    if (!get_depth_range(depth_resized, &min_depth, &max_depth))
    {
        printf("The depth output has no finite non-negative values.\n");
        return -1;
    }

    cv::Mat sanitized_depth = depth_resized.clone();
    for (int row = 0; row < sanitized_depth.rows; ++row)
    {
        float *depth_row = sanitized_depth.ptr<float>(row);
        for (int column = 0; column < sanitized_depth.cols; ++column)
        {
            if (!std::isfinite(depth_row[column]) || depth_row[column] < 0.0f)
            {
                depth_row[column] = 0.0f;
            }
        }
    }

    float visualization_max = max_depth;
    if (visualization_max <= min_depth)
    {
        visualization_max = min_depth + 1.0f;
    }

    cv::Mat normalized;
    sanitized_depth.convertTo(normalized, CV_8UC1,
                              255.0f / (visualization_max - min_depth),
                              -255.0f * min_depth / (visualization_max - min_depth));
    cv::Mat inverted = 255 - normalized;
    cv::Mat visualization;
    cv::applyColorMap(inverted, visualization, cv::COLORMAP_JET);

    cv::Mat depth_millimeters;
    sanitized_depth.convertTo(depth_millimeters, CV_16UC1, 1000.0);

    if (!cv::imwrite(visualization_path, visualization))
    {
        printf("Failed to write visualization: %s\n", visualization_path);
        return -1;
    }
    if (!cv::imwrite(depth_path, depth_millimeters))
    {
        printf("Failed to write metric depth: %s\n", depth_path);
        return -1;
    }

    printf("Depth range: %.3f m to %.3f m\n", min_depth, max_depth);
    printf("Visualization saved to %s\n", visualization_path);
    printf("16-bit depth saved to %s\n", depth_path);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 3 || argc > 5)
    {
        printf("%s <model_path> <image_path> [visualization_path] [depth_path]\n", argv[0]);
        return -1;
    }

    const char *model_path = argv[1];
    const char *image_path = argv[2];
    const char *visualization_path = argc > 3 ? argv[3] : "depth_visualization.png";
    const char *depth_path = argc > 4 ? argv[4] : "depth_mm.png";

    int ret = 0;
    image_buffer_t src_image;
    depth_result_t depth_result;
    rknn_app_context_t app_ctx;
    memset(&src_image, 0, sizeof(src_image));
    memset(&depth_result, 0, sizeof(depth_result));
    memset(&app_ctx, 0, sizeof(app_ctx));

    ret = init_yolo26_depth_model(model_path, &app_ctx);
    if (ret != 0)
    {
        printf("init_yolo26_depth_model fail! ret=%d model_path=%s\n", ret, model_path);
        goto out;
    }

    ret = read_image(image_path, &src_image);
    if (ret != 0)
    {
        printf("read_image fail! ret=%d image_path=%s\n", ret, image_path);
        goto out;
    }

    ret = inference_yolo26_depth_model(&app_ctx, &src_image, &depth_result);
    if (ret != 0)
    {
        printf("inference_yolo26_depth_model fail! ret=%d\n", ret);
        goto out;
    }

    ret = save_depth_images(&depth_result, src_image.width, src_image.height,
                            visualization_path, depth_path);

out:
    release_depth_result(&depth_result);
    release_yolo26_depth_model(&app_ctx);
    free(src_image.virt_addr);
    return ret;
}
