# YOLOv8 Pose Web + Mongoose HTTP

板端使用 C++、RKNN 和 Mongoose 提供 HTTP 服务。网页、摄像头采集和推理接口都由板端程序提供，不需要 gRPC、Protobuf、Python 或电脑端网关。

## 1. 准备 Mongoose

在 WSL 主机上下载 Mongoose 源码：

```sh
cd /mnt/d/rv1126/rknn_model_zoo
mkdir -p 3rdparty/mongoose
git clone --depth 1 https://github.com/cesanta/mongoose.git 3rdparty/mongoose
```

要求目录中存在：

```text
3rdparty/mongoose/mongoose.c
3rdparty/mongoose/mongoose.h
```

Mongoose 会随当前工程一起交叉编译，不需要安装到 RV1126 系统中。

## 2. 编译

```sh
export GCC_COMPILER=/home/wsl/tools/gcc-arm-8.3-2019.03-x86_64-arm-linux-gnueabihf/bin/arm-linux-gnueabihf

./build-linux.sh -t rv1126 -a armhf -d yolov8_pose_webgrpc
```

不要使用 `-j`，HTTP 服务需要 JPEG 解码；不要使用 `-r`，默认优先使用 RGA。

输出目录：

```text
install/rv1126_linux_armhf/rknn_yolov8_pose_webgrpc/
```

其中会包含：

```text
rknn_yolov8_pose_http
lib/
web/
model/yolov8n-pose_u8.rknn
```

## 3. 板端启动

```sh
cd /userdata/rknn_yolov8_pose_webgrpc
export LD_LIBRARY_PATH=./lib

./rknn_yolov8_pose_http \
    ./model/yolov8n-pose_u8.rknn \
    0.0.0.0:8080 \
    0.25 \
    0.30
```

启动参数：

```text
模型路径 监听地址 目标框阈值 关键点阈值
```

## 4. 浏览器访问

浏览器通常不允许网页从局域网 HTTP 地址直接调用摄像头。建议把 `web` 目录临时运行在电脑的 `localhost` 上，推理请求仍然发送到板端。

Windows PowerShell：

```powershell
cd D:\rv1126\rknn_model_zoo\examples\yolov8_pose_webgrpc\web
py -m http.server 8000
```

然后在浏览器打开以下地址，把板端 IP 替换为实际地址：

```text
http://localhost:8000/?api=http://192.168.137.147:8080
```

点击“启动摄像头”，允许浏览器访问摄像头。

网页支持：

- 上传 JPG、PNG 等图片进行单次识别；
- 摄像头实时识别；
- 人体框；
- 17 个人体关键点和骨架；
- FPS；
- 图像预处理时间；
- 模型推理时间；
- 后处理时间；
- 服务端总耗时；
- HTTP 请求往返时间。

## 5. HTTP 接口

健康检查：

```http
GET /api/health
```

图像推理：

```http
POST /api/infer
Content-Type: image/jpeg
```

服务返回 JSON，包含 `detections` 和 `metrics` 字段。

## 6. 注意事项

如果浏览器禁止通过板端 IP 访问摄像头，需要使用 HTTPS，或者在电脑 `localhost` 上部署网页代理。推理接口本身仍然是板端的 HTTP `/api/infer`。
