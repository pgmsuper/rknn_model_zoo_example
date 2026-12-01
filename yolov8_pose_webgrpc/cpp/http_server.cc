#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>

#include "mongoose.h"

#include "image_utils.h"
#include "yolov8-pose.h"

namespace {

using Clock = std::chrono::steady_clock;

struct PoseHttpService {
    rknn_app_context_t app_ctx;
    float box_threshold;
    float keypoint_threshold;
    std::mutex mutex;
};

double elapsed_ms(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::string json_number(float value)
{
    std::ostringstream stream;
    stream << std::fixed << std::setprecision(3) << value;
    return stream.str();
}

std::string infer(PoseHttpService *service, struct mg_str body)
{
    const Clock::time_point total_start = Clock::now();
    std::lock_guard<std::mutex> lock(service->mutex);

    const Clock::time_point decode_start = Clock::now();
    image_buffer_t image;
    std::memset(&image, 0, sizeof(image));
    if (read_image_from_memory(
            reinterpret_cast<const unsigned char *>(body.buf),
            static_cast<int>(body.len), &image) != 0) {
        return "{\"error\":\"failed to decode JPEG image\"}";
    }

    const int image_width = image.width;
    const int image_height = image.height;
    const float decode_ms = static_cast<float>(elapsed_ms(decode_start));
    object_detect_result_list results;
    pose_inference_metrics_t metrics;
    std::memset(&metrics, 0, sizeof(metrics));

    const int ret = inference_yolov8_pose_model(
        &service->app_ctx, &image, &results, service->box_threshold, &metrics);
    if (image.virt_addr != nullptr) {
        std::free(image.virt_addr);
    }
    if (ret != 0) {
        return "{\"error\":\"RKNN inference failed\"}";
    }

    metrics.preprocess_ms += decode_ms;
    metrics.total_ms = static_cast<float>(elapsed_ms(total_start));
    const float fps = metrics.total_ms > 0.0f ? 1000.0f / metrics.total_ms : 0.0f;

    std::ostringstream json;
    json << "{\"imageWidth\":" << image_width
         << ",\"imageHeight\":" << image_height
         << ",\"metrics\":{"
         << "\"preprocessMs\":" << json_number(metrics.preprocess_ms)
         << ",\"inferenceMs\":" << json_number(metrics.inference_ms)
         << ",\"postprocessMs\":" << json_number(metrics.postprocess_ms)
         << ",\"totalMs\":" << json_number(metrics.total_ms)
         << ",\"fps\":" << json_number(fps)
         << "},\"detections\":[";

    for (int i = 0; i < results.count; ++i) {
        const object_detect_result &result = results.results[i];
        if (i != 0) {
            json << ',';
        }
        json << "{\"classId\":" << result.cls_id
             << ",\"className\":\"person\""
             << ",\"confidence\":" << json_number(result.prop)
             << ",\"box\":[" << result.box.left << ',' << result.box.top << ','
             << result.box.right << ',' << result.box.bottom << "]"
             << ",\"keypoints\":[";
        for (int j = 0; j < 17; ++j) {
            if (j != 0) {
                json << ',';
            }
            const float confidence = result.keypoints[j][2];
            const bool visible = confidence >= service->keypoint_threshold;
            json << "{\"x\":" << json_number(result.keypoints[j][0])
                 << ",\"y\":" << json_number(result.keypoints[j][1])
                 << ",\"confidence\":" << json_number(confidence)
                 << ",\"visible\":" << (visible ? "true" : "false") << '}';
        }
        json << "]}";
    }
    json << "]}";
    return json.str();
}

void reply_json(struct mg_connection *connection, int status, const std::string &body)
{
    mg_http_reply(connection, status,
                  "Content-Type: application/json; charset=utf-8\r\n"
                  "Access-Control-Allow-Origin: *\r\n"
                  "Cache-Control: no-store\r\n",
                  "%s", body.c_str());
}

void http_handler(struct mg_connection *connection, int event, void *event_data)
{
    if (event != MG_EV_HTTP_MSG) {
        return;
    }

    auto *message = static_cast<struct mg_http_message *>(event_data);
    auto *service = static_cast<PoseHttpService *>(connection->fn_data);

    if (mg_match(message->method, mg_str("OPTIONS"), nullptr)) {
        mg_http_reply(connection, 204,
                      "Access-Control-Allow-Origin: *\r\n"
                      "Access-Control-Allow-Methods: POST, OPTIONS\r\n"
                      "Access-Control-Allow-Headers: Content-Type\r\n",
                      "");
        return;
    }

    if (mg_match(message->uri, mg_str("/api/health"), nullptr)) {
        reply_json(connection, 200, "{\"status\":\"ok\"}");
        return;
    }

    if (mg_match(message->uri, mg_str("/api/infer"), nullptr)) {
        if (!mg_match(message->method, mg_str("POST"), nullptr)) {
            reply_json(connection, 405, "{\"error\":\"POST required\"}");
            return;
        }
        if (message->body.len == 0 || message->body.len > 8 * 1024 * 1024) {
            reply_json(connection, 413, "{\"error\":\"JPEG payload is empty or too large\"}");
            return;
        }
        reply_json(connection, 200, infer(service, message->body));
        return;
    }

    struct mg_http_serve_opts options;
    std::memset(&options, 0, sizeof(options));
    options.root_dir = "./web";
    mg_http_serve_dir(connection, message, &options);
}

void shutdown_service(PoseHttpService *service)
{
    release_yolov8_pose_model(&service->app_ctx);
    deinit_post_process();
}

}  // namespace

int main(int argc, char **argv)
{
    if (argc < 2 || argc > 5) {
        std::cerr << "Usage: " << argv[0]
                  << " <model.rknn> [bind_address] [box_threshold]"
                     " [keypoint_threshold]\n";
        return 1;
    }

    const char *model_path = argv[1];
    const std::string bind_address =
        argc >= 3 ? argv[2] : "0.0.0.0:8080";
    const float box_threshold =
        argc >= 4 ? std::strtof(argv[3], nullptr) : 0.25f;
    const float keypoint_threshold =
        argc >= 5 ? std::strtof(argv[4], nullptr) : 0.30f;
    if (box_threshold < 0.0f || box_threshold > 1.0f ||
        keypoint_threshold < 0.0f || keypoint_threshold > 1.0f) {
        std::cerr << "thresholds must be in [0, 1]\n";
        return 1;
    }

    PoseHttpService service;
    std::memset(&service.app_ctx, 0, sizeof(service.app_ctx));
    service.box_threshold = box_threshold;
    service.keypoint_threshold = keypoint_threshold;
    init_post_process();
    if (init_yolov8_pose_model(model_path, &service.app_ctx) != 0) {
        std::cerr << "failed to initialize model: " << model_path << '\n';
        deinit_post_process();
        return 1;
    }

    struct mg_mgr manager;
    mg_log_set(MG_LL_NONE);
    mg_mgr_init(&manager);
    const std::string url = "http://" + bind_address;
    if (mg_http_listen(&manager, url.c_str(), http_handler, &service) == nullptr) {
        std::cerr << "failed to listen on " << url << '\n';
        shutdown_service(&service);
        mg_mgr_free(&manager);
        return 1;
    }

    std::cout << "HTTP pose server listening on " << url << '\n';
    std::cout << "model=" << model_path
              << " box=" << box_threshold
              << " keypoint=" << keypoint_threshold << '\n';
    for (;;) {
        mg_mgr_poll(&manager, 1000);
    }

    shutdown_service(&service);
    mg_mgr_free(&manager);
    return 0;
}
