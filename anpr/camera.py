"""Server-side camera / RTSP MJPEG stream.

Source is a webcam index ("0", "1") or an RTSP/HTTP URL from Settings, e.g.
rtsp://user:pass@192.168.1.64:554/stream1 . If the camera cannot be opened
the stream serves a clearly-labelled placeholder frame instead of hanging.
"""
import threading
import time

import cv2
import numpy as np


class CameraStream:
    def __init__(self):
        self.source = None
        self.capture = None
        self.running = False
        self.lock = threading.Lock()
        self.last_error = ""

    def start(self, source):
        with self.lock:
            self._stop_locked()
            self.source = source
            src = int(source) if str(source).isdigit() else source
            cap = cv2.VideoCapture(src)
            # Don't hang the UI for minutes on a dead RTSP URL.
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000)
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000)
            if not cap.isOpened():
                self.last_error = f"Could not open camera source: {source}"
                cap.release()
                self.running = False
                return False, self.last_error
            self.capture = cap
            self.running = True
            self.last_error = ""
            return True, f"Camera started: {source}"

    def _stop_locked(self):
        if self.capture is not None:
            self.capture.release()
        self.capture = None
        self.running = False

    def stop(self):
        with self.lock:
            self._stop_locked()
        return True, "Camera stopped"

    def status(self):
        return {"running": self.running, "source": self.source,
                "error": self.last_error}

    @staticmethod
    def _placeholder(text):
        frame = np.zeros((480, 800, 3), dtype=np.uint8)
        frame[:] = (32, 18, 8)  # dark navy (BGR)
        cv2.putText(frame, "CAMERA OFFLINE", (230, 220),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 80, 255), 3,
                    cv2.LINE_AA)
        cv2.putText(frame, text[:70], (40, 280),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1,
                    cv2.LINE_AA)
        return frame

    def frames(self):
        """MJPEG generator for Flask's streaming Response."""
        while True:
            frame = None
            with self.lock:
                if self.running and self.capture is not None:
                    ok, grabbed = self.capture.read()
                    if ok:
                        frame = grabbed
                    else:
                        self.last_error = "Camera read failed (stream lost?)"
            if frame is None:
                frame = self._placeholder(
                    self.last_error or "Press Start Camera in Settings/Live")
                time.sleep(0.5)
            ok, buffer = cv2.imencode(".jpg", frame,
                                      [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
                   buffer.tobytes() + b"\r\n")
            time.sleep(0.04)  # ~25 fps cap
