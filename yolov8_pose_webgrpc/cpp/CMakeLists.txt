cmake_minimum_required(VERSION 3.15)

project(rknn_yolov8_pose_http)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Threads REQUIRED)

if (TARGET_SOC STREQUAL "rk356x" OR TARGET_SOC STREQUAL "rk3576" OR
    TARGET_SOC STREQUAL "rk3588" OR TARGET_SOC STREQUAL "rv1126b")
    set(RKNN_POSE_IMPL
        ${CMAKE_CURRENT_SOURCE_DIR}/../../yolov8_pose/cpp/rknpu2/yolov8-pose.cc)
elseif (TARGET_SOC STREQUAL "rv1126" OR TARGET_SOC STREQUAL "rv1109" OR
        TARGET_SOC STREQUAL "rk1808")
    add_definitions(-DRKNPU1)
    set(RKNN_POSE_IMPL
        ${CMAKE_CURRENT_SOURCE_DIR}/../../yolov8_pose/cpp/rknpu1/yolov8-pose.cc)
else()
    message(FATAL_ERROR "Unsupported TARGET_SOC: ${TARGET_SOC}")
endif()

if (DISABLE_LIBJPEG)
        message(FATAL_ERROR "yolov8_pose_http requires JPEG support; omit -j")
endif()

set(MONGOOSE_DIR
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../3rdparty/mongoose
    CACHE PATH "Directory containing mongoose.c and mongoose.h")
if (NOT EXISTS ${MONGOOSE_DIR}/mongoose.c OR
    NOT EXISTS ${MONGOOSE_DIR}/mongoose.h)
    message(FATAL_ERROR
        "Mongoose not found. Put mongoose.c and mongoose.h in "
        "${MONGOOSE_DIR} or set -DMONGOOSE_DIR=/path/to/mongoose")
endif()

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../../3rdparty 3rdparty.out)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../../utils utils.out)

add_library(mongoose STATIC ${MONGOOSE_DIR}/mongoose.c)
target_include_directories(mongoose PUBLIC ${MONGOOSE_DIR})

add_executable(${PROJECT_NAME}
    http_server.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/../../yolov8_pose/cpp/postprocess.cc
    ${RKNN_POSE_IMPL}
)

target_include_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../yolov8_pose/cpp
    ${MONGOOSE_DIR}
    ${LIBRKNNRT_INCLUDES}
)

target_link_libraries(${PROJECT_NAME}
    mongoose
    imageutils
    fileutils
    imagedrawing
    ${LIBRKNNRT}
    Threads::Threads
    dl
)

install(TARGETS ${PROJECT_NAME} DESTINATION .)
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../web DESTINATION .)
install(FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/../../yolov8_pose/python/yolov8n-pose_u8.rknn
    DESTINATION ./model
    OPTIONAL)
