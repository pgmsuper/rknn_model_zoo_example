const video = document.getElementById("camera");
const canvas = document.getElementById("overlay");
const canvasWrap = document.querySelector(".canvas-wrap");
const ctx = canvas.getContext("2d");
const startButton = document.getElementById("startButton");
const uploadButton = document.getElementById("uploadButton");
const imageInput = document.getElementById("imageInput");
const stopButton = document.getElementById("stopButton");
const uploadedImage = document.getElementById("uploadedImage");
const quality = document.getElementById("quality");
const interval = document.getElementById("interval");
const intervalValue = document.getElementById("intervalValue");
const status = document.querySelector(".status");
const statusText = document.getElementById("statusText");
const emptyState = document.getElementById("emptyState");
const apiBase = new URLSearchParams(window.location.search).get("api") || "";
let stream = null;
let timer = null;
let busy = false;
let uploadedUrl = null;

const skeleton = [[16,14],[14,12],[17,15],[15,13],[12,13],[6,12],[7,13],[6,7],[6,8],[7,9],[8,10],[9,11],[2,3],[1,2],[1,3],[2,4],[3,5],[4,6],[5,7]];
const keypointNames = [
  "鼻子", "左眼", "右眼", "左耳", "右耳",
  "左肩", "右肩", "左肘", "右肘", "左腕",
  "右腕", "左髋", "右髋", "左膝", "右膝",
  "左踝", "右踝"
];

function apiUrl(path) {
  return `${apiBase.replace(/\/+$/, "")}${path}`;
}

interval.addEventListener("input", () => {
  intervalValue.textContent = `${interval.value} ms`;
});

function setStatus(text, live) {
  statusText.textContent = text;
  status.classList.toggle("live", live);
}

function fitCanvas(width, height) {
  if (!width || !height) return false;
  canvas.width = width;
  canvas.height = height;
  canvasWrap.style.aspectRatio = `${width} / ${height}`;
  return true;
}

function draw(response) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const sx = canvas.width / response.imageWidth;
  const sy = canvas.height / response.imageHeight;
  ctx.lineWidth = Math.max(2, canvas.width / 500);
  response.detections.forEach((item) => {
    const keypoints = Array.isArray(item.keypoints) ? item.keypoints : [];
    const [left, top, right, bottom] = item.box;
    ctx.strokeStyle = "#72d9bd";
    ctx.strokeRect(left * sx, top * sy, (right - left) * sx, (bottom - top) * sy);
    ctx.fillStyle = "#72d9bd";
    ctx.font = `${Math.max(12, canvas.width / 55)}px sans-serif`;
    ctx.fillText(`${item.className} ${(item.confidence * 100).toFixed(1)}%`, left * sx, Math.max(14, top * sy - 5));
    ctx.strokeStyle = "#f4b860";
    skeleton.forEach(([first, second]) => {
      const a = keypoints[first - 1];
      const b = keypoints[second - 1];
      if (a && b && a.visible !== false && b.visible !== false &&
          Number.isFinite(a.x) && Number.isFinite(a.y) &&
          Number.isFinite(b.x) && Number.isFinite(b.y)) {
        ctx.beginPath();
        ctx.moveTo(a.x * sx, a.y * sy);
        ctx.lineTo(b.x * sx, b.y * sy);
        ctx.stroke();
      }
    });
    keypoints.forEach((point, index) => {
      if (point &&
          Number.isFinite(point.x) && Number.isFinite(point.y)) {
        ctx.fillStyle = point.visible === false ? "#899694" : "#fff08a";
        ctx.beginPath();
        ctx.arc(point.x * sx, point.y * sy, Math.max(3, canvas.width / 180), 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "#ffffff";
        ctx.font = `${Math.max(10, canvas.width / 90)}px sans-serif`;
        ctx.fillText(String(index + 1), point.x * sx + 5, point.y * sy - 5);
      }
    });
  });
}

function stopCamera() {
  if (timer) clearInterval(timer);
  timer = null;
  if (stream) stream.getTracks().forEach((track) => track.stop());
  stream = null;
  video.srcObject = null;
}

function toJpeg(image) {
  const capture = document.createElement("canvas");
  capture.width = image.naturalWidth || image.videoWidth;
  capture.height = image.naturalHeight || image.videoHeight;
  if (!capture.width || !capture.height) {
    return Promise.reject(new Error("图片尺寸无效"));
  }
  capture.getContext("2d").drawImage(image, 0, 0, capture.width, capture.height);
  return new Promise((resolve, reject) => {
    capture.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error("图片转换 JPEG 失败"));
    }, "image/jpeg", Number(quality.value));
  });
}

async function requestInference(blob) {
  const started = performance.now();
  const response = await fetch(apiUrl("/api/infer"), {
    method: "POST",
    headers: { "Content-Type": "image/jpeg" },
    body: blob
  });
  const payload = await response.json();
  if (!response.ok || payload.error) {
    throw new Error(payload.error || "inference failed");
  }
  return { payload, roundtrip: performance.now() - started };
}

function showInference(payload, roundtrip, width, height) {
  fitCanvas(width || payload.imageWidth, height || payload.imageHeight);
  draw(payload);
  updateMetrics(payload, roundtrip);
}

function updateMetrics(response, roundtrip) {
  const metrics = response.metrics || {};
  document.getElementById("fps").textContent = `${Number(metrics.fps || 0).toFixed(1)}`;
  document.getElementById("preprocess").textContent = `${Number(metrics.preprocessMs || 0).toFixed(1)} ms`;
  document.getElementById("inference").textContent = `${Number(metrics.inferenceMs || 0).toFixed(1)} ms`;
  document.getElementById("postprocess").textContent = `${Number(metrics.postprocessMs || 0).toFixed(1)} ms`;
  document.getElementById("total").textContent = `${Number(metrics.totalMs || 0).toFixed(1)} ms`;
  document.getElementById("roundtrip").textContent = `${roundtrip.toFixed(1)} ms`;
  document.getElementById("detectionCount").textContent = `${response.detections.length} 人`;
  const list = document.getElementById("detections");
  list.replaceChildren();
  if (!response.detections.length) {
    list.innerHTML = '<p class="muted">未检测到人体</p>';
  } else {
    response.detections.forEach((item, index) => {
      const card = document.createElement("div");
      card.className = "detection";
      const keypoints = Array.isArray(item.keypoints) ? item.keypoints : [];
      const visible = keypoints.filter((point) => point && point.visible !== false);
      card.innerHTML = `<strong>#${index + 1} ${item.className}</strong><br><small>置信度 ${(item.confidence * 100).toFixed(1)}% · 达到阈值 ${visible.length}/${keypoints.length}</small>`;

      const keypointList = document.createElement("div");
      keypointList.className = "keypoint-list";
      keypoints.forEach((point, pointIndex) => {
        const row = document.createElement("span");
        const confidence = Number(point && point.confidence || 0);
        const x = Number(point && point.x || 0);
        const y = Number(point && point.y || 0);
        row.className = point && point.visible !== false ? "keypoint visible" : "keypoint";
        row.textContent = `${pointIndex + 1}.${keypointNames[pointIndex]} (${x.toFixed(1)}, ${y.toFixed(1)}) ${(confidence * 100).toFixed(1)}%`;
        keypointList.appendChild(row);
      });
      card.appendChild(keypointList);
      list.appendChild(card);
    });
  }
}

async function inferFrame() {
  if (busy || !stream || !video.videoWidth) return;
  busy = true;
  try {
    const blob = await toJpeg(video);
    const result = await requestInference(blob);
    showInference(result.payload, result.roundtrip, video.videoWidth, video.videoHeight);
    setStatus("识别中", true);
  } catch (error) {
    setStatus(error.message, false);
  } finally {
    busy = false;
  }
}

async function start() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus("摄像头需要 HTTPS 或 localhost，请从电脑 localhost 打开网页", false);
    return;
  }
  try {
    stopCamera();
    video.hidden = false;
    uploadedImage.hidden = true;
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    video.srcObject = stream;
    await video.play();
    emptyState.hidden = true;
    startButton.disabled = true;
    stopButton.disabled = false;
    setStatus("识别中", true);
    timer = setInterval(inferFrame, Number(interval.value));
    inferFrame();
  } catch (error) {
    setStatus(error.message, false);
  }
}

async function uploadImage(file) {
  if (busy) return;
  busy = true;
  stopCamera();
  startButton.disabled = false;
  stopButton.disabled = false;
  video.hidden = true;
  uploadedImage.hidden = false;
  emptyState.hidden = true;
  try {
    if (uploadedUrl) URL.revokeObjectURL(uploadedUrl);
    uploadedUrl = URL.createObjectURL(file);
    uploadedImage.src = uploadedUrl;
    await new Promise((resolve, reject) => {
      uploadedImage.onload = resolve;
      uploadedImage.onerror = () => reject(new Error("无法读取图片"));
    });
    fitCanvas(uploadedImage.naturalWidth, uploadedImage.naturalHeight);
    const blob = await toJpeg(uploadedImage);
    const result = await requestInference(blob);
    showInference(result.payload, result.roundtrip,
      uploadedImage.naturalWidth, uploadedImage.naturalHeight);
    setStatus("图片识别完成", true);
  } catch (error) {
    setStatus(error.message, false);
  } finally {
    busy = false;
    imageInput.value = "";
  }
}

function stop() {
  stopCamera();
  video.hidden = false;
  uploadedImage.hidden = true;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  emptyState.hidden = false;
  startButton.disabled = false;
  stopButton.disabled = true;
  setStatus("已停止", false);
}

startButton.addEventListener("click", start);
uploadButton.addEventListener("click", () => imageInput.click());
imageInput.addEventListener("change", () => {
  const file = imageInput.files && imageInput.files[0];
  if (file) uploadImage(file);
});
stopButton.addEventListener("click", stop);
video.addEventListener("loadedmetadata", () => fitCanvas(video.videoWidth, video.videoHeight));
