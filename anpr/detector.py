"""Plate localisation with OpenCV.

Pipeline order:
  1. Optional YOLO model (models/plate_yolo.pt + ultralytics installed) --
     lazy import, only used if the user supplies weights.
  2. Haar cascade (haarcascade_russian_plate_number.xml from the OpenCV
     package data, or a copy dropped into models/).
  3. Classical contour detection: grayscale -> bilateral filter -> Canny
     edges -> contours filtered by area / aspect ratio / rectangularity,
     with perspective warp when a clean quadrilateral is found.
  4. Honest fallback: whole frame as ROI, method reported as "full-frame".

Every result reports which method found the plate; nothing is faked.
"""
import os

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    d = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(d)]
    rect[3] = pts[np.argmax(d)]
    return rect


def _warp(image, pts):
    rect = _order_points(np.array(pts, dtype="float32"))
    (tl, tr, br, bl) = rect
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if width < 40 or height < 12:
        return None
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1],
                    [0, height - 1]], dtype="float32")
    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, matrix, (width, height))


def _haar_path():
    local = os.path.join(BASE_DIR, "models",
                         "haarcascade_russian_plate_number.xml")
    if os.path.exists(local):
        return local
    bundled = os.path.join(cv2.data.haarcascades,
                           "haarcascade_russian_plate_number.xml")
    return bundled if os.path.exists(bundled) else None


def _detect_yolo(image):
    weights = os.path.join(BASE_DIR, "models", "plate_yolo.pt")
    if not os.path.exists(weights):
        return None
    try:
        from ultralytics import YOLO  # lazy: optional dependency
    except ImportError:
        return None
    model = YOLO(weights)
    results = model.predict(image, verbose=False)
    best = None
    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
            if best is None or conf > best[0]:
                best = (conf, (x1, y1, x2 - x1, y2 - y1))
    if best:
        return best[1], "yolo"
    return None


def _detect_haar(gray):
    path = _haar_path()
    if not path:
        return None
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        return None
    plates = cascade.detectMultiScale(gray, scaleFactor=1.1,
                                      minNeighbors=4, minSize=(60, 20))
    if len(plates) == 0:
        return None
    # Largest detection wins.
    x, y, w, h = max(plates, key=lambda p: p[2] * p[3])
    return (int(x), int(y), int(w), int(h)), "haar"


def _detect_contours(image, gray):
    img_area = gray.shape[0] * gray.shape[1]
    filtered = cv2.bilateralFilter(gray, 11, 17, 17)
    edges = cv2.Canny(filtered, 30, 200)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:40]
    best = None
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < img_area * 0.002 or area > img_area * 0.6:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if h == 0:
            continue
        aspect = w / float(h)
        if not (1.8 <= aspect <= 6.5):
            continue
        rectangularity = area / float(w * h)
        if rectangularity < 0.45:
            continue
        # Prefer plate-like aspect (~3-4.5) and larger area.
        score = area * (1.0 - min(abs(aspect - 3.6) / 3.6, 0.9)) \
            * rectangularity
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True),
                                  True)
        quad = approx.reshape(-1, 2) if len(approx) == 4 else None
        if best is None or score > best[0]:
            best = (score, (x, y, w, h), quad)
    if best:
        return best[1], "contour", best[2]
    return None


def detect_plate(image):
    """Return dict(bbox, roi, method) or None if image is empty.

    bbox is (x, y, w, h) in the original image; roi is the (possibly
    perspective-warped) plate crop ready for OCR.
    """
    if image is None or image.size == 0:
        return None
    h_img, w_img = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    found = _detect_yolo(image)
    quad = None
    if not found:
        found = _detect_haar(gray)
    if not found:
        contour_found = _detect_contours(image, gray)
        if contour_found:
            bbox, method, quad = contour_found
            found = (bbox, method)
    if not found:
        # Honest fallback: OCR the whole frame (works for close-up plate
        # photos); the method name says exactly what happened.
        return {"bbox": (0, 0, w_img, h_img), "roi": image.copy(),
                "rois": [image.copy()], "method": "full-frame"}

    (x, y, w, h), method = found
    x, y = max(0, x), max(0, y)
    w, h = min(w, w_img - x), min(h, h_img - y)
    roi = None
    if quad is not None:
        roi = _warp(image, quad)
    if roi is None:
        roi = image[y:y + h, x:x + w].copy()
    # Also offer a padded crop: Haar/contour boxes can clip the top line of
    # two-line plates. OCR tries both and keeps the best read.
    pad_x, pad_y = int(w * 0.06), int(h * 0.22)
    px, py = max(0, x - pad_x), max(0, y - pad_y)
    pw = min(w + 2 * pad_x, w_img - px)
    ph = min(h + 2 * pad_y, h_img - py)
    rois = [roi]
    if (pw, ph) != (w, h):
        rois.append(image[py:py + ph, px:px + pw].copy())
    return {"bbox": (x, y, w, h), "roi": roi, "rois": rois,
            "method": method}


def annotate(image, bbox, label=""):
    """Draw the green plate box (like the reference UI) on a copy."""
    out = image.copy()
    x, y, w, h = bbox
    cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 90), 3)
    if label:
        cv2.putText(out, label, (x, max(22, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 90), 2,
                    cv2.LINE_AA)
    return out
