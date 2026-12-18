"""Qodora ANPR - Automatic Number Plate Recognition (real-world build).

Run:  python app.py     (or double-click run.bat on Windows)
Then: http://127.0.0.1:5000   default login admin / Admin@123
      (you are forced to change the password on first login)
"""
import csv
import io
import os
import uuid
from datetime import datetime
from functools import wraps

import cv2
import numpy as np
from flask import (Flask, Response, jsonify, redirect, render_template,
                   request, send_from_directory, session, url_for)

from config import Config, BASE_DIR
from anpr.camera import CameraStream
from anpr.database import Database
from anpr.detector import annotate, detect_plate
from anpr.gate import decide, fire_webhook, is_duplicate, next_direction
from anpr.ocr import OCRUnavailable, read_plate, tesseract_available
from anpr.yolo_detector import yolo_status

app = Flask(__name__)
app.config.from_object(Config)
os.makedirs(app.config["UPLOAD_DIR"], exist_ok=True)
db = Database(app.config["DATABASE_PATH"])
camera = CameraStream()


# ---------------------------------------------------------------- auth
def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if session.get("user"):
            return view(*args, **kwargs)
        api_key = app.config.get("API_KEY")
        if api_key and request.headers.get("X-API-Key") == api_key:
            return view(*args, **kwargs)
        if request.path.startswith("/api/"):
            return jsonify(error="login required"), 401
        return redirect(url_for("login", next=request.path))
    return wrapped


@app.route("/login", methods=["GET", "POST"])
def login():
    error = ""
    if request.method == "POST":
        user = db.verify_user(request.form.get("username", ""),
                              request.form.get("password", ""))
        if user:
            session["user"] = user["username"]
            session["must_change"] = bool(user["must_change"])
            if user["must_change"]:
                return redirect(url_for("change_password"))
            return redirect(request.args.get("next") or url_for("dashboard"))
        error = "Wrong username or password."
    return render_template("login.html", error=error)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/change-password", methods=["GET", "POST"])
@login_required
def change_password():
    error = ""
    if request.method == "POST":
        new = request.form.get("new_password", "")
        if len(new) < 8:
            error = "Password must be at least 8 characters."
        elif new != request.form.get("confirm_password", ""):
            error = "Passwords do not match."
        else:
            db.set_password(session["user"], new)
            session["must_change"] = False
            return redirect(url_for("dashboard"))
    return render_template("change_password.html", error=error)


# ------------------------------------------------------------ pipeline
def process_image(image, source="upload"):
    """Detect -> OCR -> gate decision -> log. Returns result dict."""
    settings = db.get_settings()
    found = detect_plate(
        image, engine=settings.get("detector_engine", "auto"),
        yolo_confidence=float(
            settings.get("yolo_confidence_threshold") or 0.35))
    if found is None:
        return {"ok": False, "error": "Empty or unreadable image."}
    bbox, roi, method = found["bbox"], found["roi"], found["method"]

    ocr_error = ""
    try:
        ocr = read_plate(found.get("rois", roi), engine=settings["ocr_engine"],
                         tesseract_cmd=app.config.get("TESSERACT_CMD"))
    except OCRUnavailable as exc:
        ocr_error = str(exc)
        ocr = {"raw_text": "", "plate": "", "confidence": None,
               "status": "Unknown", "country": None, "formatted": "",
               "engine": settings["ocr_engine"]}

    plate = ocr["plate"]
    threshold = float(settings.get("confidence_threshold") or 0)
    low_confidence = (ocr["confidence"] is not None
                      and ocr["confidence"] < threshold)
    decision, vehicle, reason = decide(db, plate, settings)
    if low_confidence and decision == "ALLOWED":
        decision, reason = "UNKNOWN", (
            f"OCR confidence {ocr['confidence']}% below threshold "
            f"{threshold:g}% - manual check required")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"{stamp}_{uuid.uuid4().hex[:8]}"
    annotated_name, crop_name = f"{tag}_annotated.jpg", f"{tag}_crop.jpg"
    cv2.imwrite(os.path.join(app.config["UPLOAD_DIR"], annotated_name),
                annotate(image, bbox, plate))
    if roi is not None and roi.size:
        cv2.imwrite(os.path.join(app.config["UPLOAD_DIR"], crop_name), roi)

    duplicate = is_duplicate(
        db, plate, int(settings.get("duplicate_window_sec") or 0))
    direction = next_direction(db, plate) if plate else "IN"
    detection_id = None
    webhook_detail = "not fired (duplicate scan)" if duplicate else ""
    if not duplicate:
        detection_id = db.add_detection(
            plate=plate or "UNKNOWN", formatted=ocr["formatted"],
            raw_text=ocr["raw_text"], confidence=ocr["confidence"],
            status=ocr["status"], country=ocr["country"],
            gate_decision=decision, direction=direction, source=source,
            method=method, image_path=annotated_name, crop_path=crop_name)
        sent, webhook_detail = fire_webhook(settings, {
            "plate": plate, "decision": decision, "direction": direction,
            "confidence": ocr["confidence"],
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "detection_id": detection_id})
        webhook_detail = ("sent: " if sent else "") + webhook_detail

    return {
        "ok": True, "plate": plate, "formatted": ocr["formatted"],
        "raw_text": ocr["raw_text"], "confidence": ocr["confidence"],
        "status": ocr["status"], "country": ocr["country"],
        "gate_decision": decision, "gate_reason": reason,
        "direction": direction, "duplicate": bool(duplicate),
        "detection_id": detection_id or (duplicate["id"] if duplicate
                                         else None),
        "method": method, "ocr_engine": ocr["engine"],
        "yolo_confidence": found.get("yolo_confidence"),
        "yolo_detections": found.get("detections", []),
        "yolo_error": found.get("yolo_error", ""),
        "detector_engine": found.get("engine", "auto"),
        "bbox": list(bbox),
        "ocr_error": ocr_error, "low_confidence": low_confidence,
        "vehicle": vehicle, "webhook": webhook_detail,
        "annotated_image": f"/uploads/{annotated_name}",
        "plate_crop": f"/uploads/{crop_name}",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def decode_upload(file_storage):
    data = np.frombuffer(file_storage.read(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def process_video(path):
    """Sample frames, keep the best plate read (valid > confidence)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return {"ok": False, "error": "Could not open video file."}
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    step = max(1, total // 12) if total else 15
    best, best_score, frame_no, scanned = None, None, 0, 0
    while scanned < 12:  # OCR is ~seconds/frame; 12 samples is enough
        ok, frame = cap.read()
        if not ok:
            break
        if frame_no % step == 0:
            scanned += 1
            settings = db.get_settings()
            found = detect_plate(
                frame, engine=settings.get("detector_engine", "auto"),
                yolo_confidence=float(
                    settings.get("yolo_confidence_threshold") or 0.35))
            if found:
                try:
                    ocr = read_plate(
                        found.get("rois", found["roi"]), engine=settings["ocr_engine"],
                        tesseract_cmd=app.config.get("TESSERACT_CMD"))
                except OCRUnavailable as exc:
                    cap.release()
                    return {"ok": False, "error": str(exc)}
                score = (2 if ocr["status"] == "Valid" else
                         1 if ocr["plate"] else 0,
                         ocr["confidence"] or 0, len(ocr["plate"]))
                if ocr["plate"] and (best_score is None
                                     or score > best_score):
                    best, best_score = frame.copy(), score
                if ocr["status"] == "Valid" and (ocr["confidence"] or 0) >= 75:
                    break  # confident valid read - stop sampling
        frame_no += 1
    cap.release()
    if best is None:
        return {"ok": False,
                "error": f"No plate text recognised in {scanned} sampled "
                         "frames. Try a clearer / closer video."}
    result = process_image(best, source="video")
    result["frames_scanned"] = scanned
    return result


# --------------------------------------------------------------- pages
@app.route("/")
@login_required
def dashboard():
    return render_template(
        "dashboard.html", stats=db.stats(),
        recent=db.list_detections(limit=8),
        ocr_ready=tesseract_available(app.config.get("TESSERACT_CMD")),
        yolo=yolo_status(), settings=db.get_settings())


@app.route("/live")
@login_required
def live():
    return render_template("live.html", settings=db.get_settings(),
                           camera=camera.status())


@app.route("/vehicles", methods=["GET", "POST"])
@login_required
def vehicles():
    error = ""
    if request.method == "POST":
        try:
            db.upsert_vehicle(
                plate=request.form.get("plate", ""),
                owner=request.form.get("owner", ""),
                vehicle_type=request.form.get("vehicle_type", "Car"),
                list_type=request.form.get("list_type", "whitelist"),
                expiry=request.form.get("expiry", ""),
                notes=request.form.get("notes", ""),
                vehicle_id=request.form.get("id") or None)
            return redirect(url_for("vehicles"))
        except Exception as exc:
            error = str(exc)
    return render_template(
        "vehicles.html", error=error,
        vehicles=db.list_vehicles(request.args.get("q", "")),
        q=request.args.get("q", ""))


@app.route("/vehicles/<int:vehicle_id>/delete", methods=["POST"])
@login_required
def vehicle_delete(vehicle_id):
    db.delete_vehicle(vehicle_id)
    return redirect(url_for("vehicles"))


@app.route("/logs")
@login_required
def logs():
    filters = {k: request.args.get(k, "")
               for k in ("plate", "date", "status", "decision")}
    return render_template(
        "logs.html", filters=filters,
        detections=db.list_detections(
            plate=filters["plate"], date=filters["date"],
            status=filters["status"], decision=filters["decision"],
            limit=200))


@app.route("/settings", methods=["GET", "POST"])
@login_required
def settings_page():
    message = ""
    if request.method == "POST":
        action = request.form.get("action", "save")
        if action == "clear_demo":
            db.clear_demo()
            message = "Demo seed data deleted."
        elif action == "camera_start":
            db.save_settings(
                {"camera_source": request.form.get("camera_source", "0")})
            _ok, message = camera.start(
                request.form.get("camera_source", "0"))
        elif action == "download_yolo":
            from download_model import download as download_yolo_model
            _ok, message = download_yolo_model()
        elif action == "camera_stop":
            _ok, message = camera.stop()
        else:
            db.save_settings({
                "ocr_engine": request.form.get("ocr_engine", "tesseract"),
                "confidence_threshold":
                    request.form.get("confidence_threshold", "40"),
                "camera_source": request.form.get("camera_source", "0"),
                "duplicate_window_sec":
                    request.form.get("duplicate_window_sec", "30"),
                "webhook_enabled":
                    "1" if request.form.get("webhook_enabled") else "0",
                "webhook_url": request.form.get("webhook_url", ""),
                "allow_unknown":
                    "1" if request.form.get("allow_unknown") else "0",
                "detector_engine":
                    request.form.get("detector_engine", "auto"),
                "yolo_confidence_threshold":
                    request.form.get("yolo_confidence_threshold", "0.35"),
            })
            message = "Settings saved."
    return render_template(
        "settings.html", settings=db.get_settings(), message=message,
        camera=camera.status(), yolo=yolo_status(),
        ocr_ready=tesseract_available(app.config.get("TESSERACT_CMD")))


@app.route("/uploads/<path:filename>")
@login_required
def uploads(filename):
    return send_from_directory(app.config["UPLOAD_DIR"], filename)


@app.route("/export.csv")
@login_required
def export_csv():
    rows = db.list_detections(
        plate=request.args.get("plate", ""),
        date=request.args.get("date", ""),
        status=request.args.get("status", ""),
        decision=request.args.get("decision", ""), limit=10000)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    cols = ["id", "created_at", "plate", "formatted", "confidence",
            "status", "country", "gate_decision", "direction", "source",
            "method"]
    writer.writerow(cols)
    for row in rows:
        writer.writerow([row.get(c, "") for c in cols])
    return Response(
        buffer.getvalue(), mimetype="text/csv",
        headers={"Content-Disposition":
                 "attachment; filename=anpr_detections.csv"})


# -------------------------------------------------------------- camera
@app.route("/video_feed")
@login_required
def video_feed():
    return Response(camera.frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/camera/<action>", methods=["POST"])
@login_required
def api_camera(action):
    if action == "start":
        source = (request.get_json(silent=True) or {}).get(
            "source", db.get_settings()["camera_source"])
        ok, message = camera.start(source)
    elif action == "stop":
        ok, message = camera.stop()
    else:
        return jsonify(error="unknown action"), 400
    return jsonify(ok=ok, message=message, camera=camera.status())


@app.route("/api/camera/snapshot", methods=["POST"])
@login_required
def api_camera_snapshot():
    """Run detection on the current server-camera frame."""
    with camera.lock:
        if not camera.running or camera.capture is None:
            return jsonify(ok=False,
                           error="Server camera is not running. Start it "
                                 "on the Live page first."), 400
        ok, frame = camera.capture.read()
    if not ok:
        return jsonify(ok=False, error="Could not read camera frame."), 400
    return jsonify(process_image(frame, source="server-camera"))


# ----------------------------------------------------------------- API
@app.route("/api/health")
def api_health():
    return jsonify(status="ok", service="qodora-anpr", version="1.1.0",
                   tesseract=tesseract_available(
                       app.config.get("TESSERACT_CMD")),
                   yolo=yolo_status(),
                   camera=camera.status(),
                   time=datetime.now().isoformat(timespec="seconds"))


@app.route("/api/yolo/download", methods=["POST"])
@login_required
def api_yolo_download():
    """Download + SHA256-verify the YOLO weights from Hugging Face."""
    from download_model import download as download_yolo_model
    ok, message = download_yolo_model()
    return jsonify(ok=ok, message=message, yolo=yolo_status()), \
        (200 if ok else 502)


@app.route("/api/detect", methods=["POST"])
@login_required
def api_detect():
    source = request.form.get("source", "upload")
    file = request.files.get("image") or request.files.get("file")
    if file is None or not file.filename:
        return jsonify(ok=False, error="Send an image as form field "
                                       "'image'."), 400
    ext = os.path.splitext(file.filename)[1].lower()
    if ext in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
        path = os.path.join(app.config["UPLOAD_DIR"],
                            f"video_{uuid.uuid4().hex[:8]}{ext}")
        file.save(path)
        try:
            result = process_video(path)
        finally:
            if os.path.exists(path):
                os.remove(path)
        return jsonify(result), (200 if result.get("ok") else 422)
    image = decode_upload(file)
    if image is None:
        return jsonify(ok=False, error="Could not decode image file."), 400
    return jsonify(process_image(image, source=source))


@app.route("/api/detections")
@login_required
def api_detections():
    return jsonify(detections=db.list_detections(
        plate=request.args.get("plate", ""),
        date=request.args.get("date", ""),
        status=request.args.get("status", ""),
        decision=request.args.get("decision", ""),
        limit=min(int(request.args.get("limit", 100)), 1000)))


@app.route("/api/vehicles", methods=["GET", "POST"])
@login_required
def api_vehicles():
    if request.method == "POST":
        data = request.get_json(silent=True) or request.form
        try:
            vehicle = db.upsert_vehicle(
                plate=data.get("plate", ""), owner=data.get("owner", ""),
                vehicle_type=data.get("vehicle_type", "Car"),
                list_type=data.get("list_type", "whitelist"),
                expiry=data.get("expiry", ""), notes=data.get("notes", ""))
        except Exception as exc:
            return jsonify(ok=False, error=str(exc)), 400
        return jsonify(ok=True, vehicle=vehicle), 201
    return jsonify(vehicles=db.list_vehicles(request.args.get("q", "")))


@app.route("/api/stats")
@login_required
def api_stats():
    return jsonify(db.stats())


if __name__ == "__main__":
    print("Qodora ANPR running at "
          f"http://{app.config['HOST']}:{app.config['PORT']}")
    print("Default login (first run): admin / Admin@123 "
          "- change it immediately.")
    if not tesseract_available(app.config.get("TESSERACT_CMD")):
        print("WARNING: Tesseract OCR not found. Detection will run but "
              "plate text reading needs Tesseract (see README).")
    app.run(host=app.config["HOST"], port=app.config["PORT"],
            threaded=True)
