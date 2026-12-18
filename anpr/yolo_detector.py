"""YOLO license-plate detection (ONNX Runtime primary, Ultralytics .pt fallback).

Model: joker5914/yolov8n-license-plate (YOLOv8n fine-tuned on
keremberke/license-plate-object-detection, single 'license_plate' class,
640x640 input), published on Hugging Face under AGPL-3.0. Because AGPL-3.0 is
copyleft (redistribution carries licence/source obligations beyond simple
attribution), the weights are NOT bundled with Qodora ANPR: they are fetched
on demand from the official Hugging Face URL by download_model.py (or the
Settings page button / install_yolo.bat) and verified against a pinned
SHA256. See models/README.md for full attribution and licence notes.

Inference runs on ONNX Runtime (CPU) - no PyTorch needed on Windows. If only
a .pt weights file is present and ultralytics is installed, that path is used
instead. Every failure (missing weights, missing runtime, inference error)
raises YOLOUnavailable with a plain reason; callers fall back to the
classical OpenCV pipeline and report it - a YOLO result is never faked.
"""
import os
import threading

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODEL_NAME = "joker5914/yolov8n-license-plate"
MODEL_REVISION = "8286762929bd4b111a19186f2a05e0a5940b6088"
MODEL_PAGE = "https://huggingface.co/joker5914/yolov8n-license-plate"
MODEL_LICENSE = "AGPL-3.0"
MODEL_INPUT_SIZE = 640
# Pinned official artifacts (filename on HF -> local filename, size, sha256).
ARTIFACTS = {
    "onnx": {
        "remote": "best.onnx",
        "local": "plate_yolo.onnx",
        "size": 12265233,
        "sha256": "a599289e5c25ab693fd7c6a152093f95fc34aef9b59b2c798127173e6e7ba2d9",
    },
    "pt": {
        "remote": "best.pt",
        "local": "plate_yolo.pt",
        "size": 6241962,
        "sha256": "75c9c5487e69d96a3076eaf6660b8dc4f84896055f786ee28fd90bdc3b48c1ec",
    },
}


def artifact_url(kind="onnx"):
    return (f"https://huggingface.co/joker5914/yolov8n-license-plate/resolve/"
            f"{MODEL_REVISION}/{ARTIFACTS[kind]['remote']}?download=true")


def weights_path(kind="onnx"):
    override = os.environ.get("YOLO_MODEL_PATH")
    if override and kind == "onnx":
        return override
    return os.path.join(MODELS_DIR, ARTIFACTS[kind]["local"])


class YOLOUnavailable(Exception):
    """YOLO cannot run; str(exc) is the honest, user-facing reason."""


_lock = threading.Lock()
_session = None          # cached onnxruntime InferenceSession
_session_path = None
_pt_model = None         # cached ultralytics YOLO model
_pt_path = None


def _runtime_available(kind):
    try:
        if kind == "onnx":
            import onnxruntime  # noqa: F401
        else:
            import ultralytics  # noqa: F401
        return True
    except Exception:
        return False


def yolo_status():
    """Report weights/runtime presence honestly (no model loading)."""
    status = {
        "model": MODEL_NAME,
        "model_page": MODEL_PAGE,
        "license": MODEL_LICENSE,
        "revision": MODEL_REVISION,
        "input_size": MODEL_INPUT_SIZE,
        "weights_present": False,
        "weights_file": None,
        "weights_size_mb": None,
        "runtime_present": False,
        "runtime": None,
        "active_engine": None,
        "ready": False,
        "detail": "",
    }
    for kind in ("onnx", "pt"):
        path = weights_path(kind)
        if os.path.exists(path):
            status["weights_present"] = True
            status["weights_file"] = os.path.basename(path)
            status["weights_size_mb"] = round(
                os.path.getsize(path) / (1024 * 1024), 2)
            runtime = "onnxruntime" if kind == "onnx" else "ultralytics"
            if _runtime_available(kind):
                status["runtime_present"] = True
                status["runtime"] = runtime
                status["active_engine"] = f"yolo-{kind}"
                status["ready"] = True
                status["detail"] = (
                    f"{os.path.basename(path)} present, {runtime} installed")
            else:
                status["detail"] = (
                    f"{os.path.basename(path)} present but {runtime} is not "
                    f"installed - run install_yolo.bat (Windows) or "
                    f"pip install -r requirements-yolo.txt")
            return status
    status["runtime_present"] = _runtime_available("onnx")
    status["runtime"] = "onnxruntime" if status["runtime_present"] else None
    status["detail"] = (
        "YOLO weights not downloaded yet - use Settings > Download YOLO "
        "model, install_yolo.bat, or: python download_model.py")
    return status


def _get_onnx_session(path):
    global _session, _session_path
    with _lock:
        if _session is not None and _session_path == path:
            return _session
        try:
            import onnxruntime as ort
        except Exception as exc:
            raise YOLOUnavailable(
                "onnxruntime is not installed - run install_yolo.bat or "
                "pip install -r requirements-yolo.txt") from exc
        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
            session = ort.InferenceSession(
                path, sess_options=opts,
                providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise YOLOUnavailable(
                f"Could not load YOLO ONNX model: {exc}") from exc
        _session, _session_path = session, path
        return session


def _get_pt_model(path):
    global _pt_model, _pt_path
    with _lock:
        if _pt_model is not None and _pt_path == path:
            return _pt_model
        try:
            from ultralytics import YOLO
        except Exception as exc:
            raise YOLOUnavailable(
                "ultralytics is not installed (needed for .pt weights)") \
                from exc
        try:
            model = YOLO(path)
        except Exception as exc:
            raise YOLOUnavailable(
                f"Could not load YOLO .pt model: {exc}") from exc
        _pt_model, _pt_path = model, path
        return model


def _letterbox(image, size=MODEL_INPUT_SIZE):
    """Resize keeping aspect ratio, pad with 114 grey (Ultralytics style)."""
    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    dx, dy = (size - new_w) // 2, (size - new_h) // 2
    canvas[dy:dy + new_h, dx:dx + new_w] = cv2.resize(image, (new_w, new_h))
    return canvas, scale, dx, dy


def _nms(boxes, confidences, iou_threshold=0.45):
    if not boxes:
        return []
    idx = cv2.dnn.NMSBoxes(boxes, confidences, 0.0, iou_threshold)
    if idx is None or len(idx) == 0:
        return []
    return [int(i) for i in np.array(idx).flatten()]


def _detect_onnx(image, conf_threshold):
    path = weights_path("onnx")
    session = _get_onnx_session(path)
    h_img, w_img = image.shape[:2]
    canvas, scale, dx, dy = _letterbox(image)
    blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0,
                                 (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE),
                                 swapRB=True)
    try:
        output = session.run(None, {session.get_inputs()[0].name: blob})[0]
    except Exception as exc:
        raise YOLOUnavailable(f"YOLO inference failed: {exc}") from exc
    # YOLOv8 single-class output: (1, 5, 8400) = cx, cy, w, h, conf per anchor.
    pred = np.squeeze(output)
    if pred.ndim != 2 or pred.shape[0] not in (5, 6):
        # Tolerate transposed exports (8400, 5).
        if pred.ndim == 2 and pred.shape[1] in (5, 6):
            pred = pred.T
        else:
            raise YOLOUnavailable(
                f"Unexpected YOLO output shape {output.shape}")
    pred = pred.T  # (8400, 5|6)
    # 6 columns would be cx,cy,w,h,obj,cls (YOLOv5 style): conf = obj*cls.
    confs = pred[:, 4] * pred[:, 5] if pred.shape[1] == 6 else pred[:, 4]
    boxes, scores = [], []
    for (cx, cy, bw, bh), conf in zip(pred[:, :4], confs):
        if conf < conf_threshold:
            continue
        x1 = ((cx - bw / 2) - dx) / scale
        y1 = ((cy - bh / 2) - dy) / scale
        x2 = ((cx + bw / 2) - dx) / scale
        y2 = ((cy + bh / 2) - dy) / scale
        x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
        x2 = min(w_img, int(round(x2)))
        y2 = min(h_img, int(round(y2)))
        if x2 - x1 < 8 or y2 - y1 < 4:
            continue
        boxes.append([x1, y1, x2 - x1, y2 - y1])
        scores.append(float(conf))
    keep = _nms(boxes, scores)
    return [{"bbox": tuple(boxes[i]), "confidence": round(scores[i], 4)}
            for i in keep]


def _detect_pt(image, conf_threshold):
    path = weights_path("pt")
    model = _get_pt_model(path)
    try:
        with _lock:  # ultralytics predict is not documented thread-safe
            results = model.predict(image, conf=conf_threshold,
                                    verbose=False)
    except Exception as exc:
        raise YOLOUnavailable(f"YOLO inference failed: {exc}") from exc
    boxes, scores = [], []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
            boxes.append([x1, y1, x2 - x1, y2 - y1])
            scores.append(float(box.conf[0]))
    keep = _nms(boxes, scores)
    return [{"bbox": tuple(boxes[i]), "confidence": round(scores[i], 4)}
            for i in keep]


def detect_yolo(image, conf_threshold=0.35):
    """Return plate detections sorted by confidence (best first).

    Each item: {"bbox": (x, y, w, h), "confidence": 0..1}.
    Raises YOLOUnavailable with the reason if YOLO cannot run at all.
    An empty list means YOLO ran fine but found no plate above threshold.
    """
    if image is None or getattr(image, "size", 0) == 0:
        raise YOLOUnavailable("Empty image")
    conf_threshold = float(conf_threshold)
    if os.path.exists(weights_path("onnx")):
        detections = _detect_onnx(image, conf_threshold)
    elif os.path.exists(weights_path("pt")):
        detections = _detect_pt(image, conf_threshold)
    else:
        raise YOLOUnavailable(
            "YOLO weights not downloaded yet - use Settings > Download "
            "YOLO model, install_yolo.bat, or: python download_model.py")
    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return detections
