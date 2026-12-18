"""OCR engines: pytesseract (primary) and optional EasyOCR.

Confidence is taken from Tesseract's own per-word data. If the Tesseract
binary is missing or confidence is unavailable we return ``None`` -- a
confidence number is never invented.
"""
import os
import shutil

import cv2
import numpy as np

from .plates import validate


class OCRUnavailable(Exception):
    pass


def tesseract_available(cmd=None):
    if cmd:
        return os.path.exists(cmd)
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return shutil.which("tesseract") is not None


def _preprocess_variants(roi):
    """Yield OCR-ready variants of the plate crop."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 \
        else roi
    scale = max(1, int(round(320 / max(gray.shape[1], 1))))
    up = cv2.resize(gray, None, fx=scale, fy=scale,
                    interpolation=cv2.INTER_CUBIC)
    up = cv2.copyMakeBorder(up, 12, 12, 12, 12, cv2.BORDER_CONSTANT,
                            value=255)
    yield "gray", up
    _, otsu = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Plates are usually dark text on light background; if the crop is
    # mostly dark, invert so Tesseract sees black-on-white.
    if np.mean(otsu) < 127:
        otsu = cv2.bitwise_not(otsu)
    yield "otsu", otsu
    blurred = cv2.medianBlur(up, 3)
    yield "blur", cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 10)


def _run_tesseract(roi, cmd=None):
    try:
        import pytesseract
    except ImportError:
        raise OCRUnavailable(
            "pytesseract is not installed. Run: pip install pytesseract")
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
    if not tesseract_available(cmd):
        raise OCRUnavailable(
            "Tesseract OCR binary not found on this PC. Install Tesseract "
            "OCR for Windows (see README) and make sure it is on PATH, or "
            "set TESSERACT_CMD in .env.")
    # psm 7 = single text line (most plates); psm 6 = uniform block, needed
    # for two-line plates (e.g. Bangladesh "DHAKA METRO-GA / 11-1234").
    # Whitelist and plain configs both run: the whitelist helps some plates
    # but can crush Tesseract confidence on others; best read wins.
    configs = []
    for psm in (7, 6):
        configs.append(f"--psm {psm} -c tessedit_char_whitelist="
                       "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
        configs.append(f"--psm {psm}")
    # Consensus voting: every variant/config votes for its corrected plate;
    # rank by valid format, then votes, then best confidence. This beats a
    # single high-confidence misread (e.g. an extra letter).
    votes = {}
    for _name, variant in _preprocess_variants(roi):
        for config in configs:
            try:
                data = pytesseract.image_to_data(
                    variant, config=config,
                    output_type=pytesseract.Output.DICT)
            except Exception as exc:  # binary vanished / bad image
                raise OCRUnavailable(f"Tesseract failed: {exc}")
            words, confs = [], []
            for text, conf in zip(data.get("text", []), data.get("conf", [])):
                if text.strip():
                    words.append(text.strip())
                    try:
                        c = float(conf)
                    except (TypeError, ValueError):
                        continue
                    if c >= 0:
                        confs.append(c)
            raw = "".join(words)
            if not raw:
                continue
            confidence = round(sum(confs) / len(confs), 1) if confs else None
            checked = validate(raw)
            entry = votes.setdefault(
                checked["plate"],
                {"votes": 0, "raw": raw, "confidence": None,
                 "valid": checked["valid"], "status": checked["status"]})
            entry["votes"] += 1
            if confidence is not None and (
                    entry["confidence"] is None
                    or confidence > entry["confidence"]):
                entry["confidence"] = confidence
                entry["raw"] = raw
    if not votes:
        return "", None
    best = max(votes.values(), key=lambda e: (
        2 if e["valid"] else 1 if e["status"] == "Unknown" else 0,
        e["votes"], e["confidence"] or 0))
    return best["raw"], best["confidence"]


def _run_easyocr(roi):
    try:
        import easyocr  # lazy: heavy optional dependency
    except ImportError:
        raise OCRUnavailable(
            "EasyOCR is not installed. Run: pip install easyocr "
            "(large download) or switch OCR engine back to tesseract "
            "in Settings.")
    reader = _run_easyocr._reader
    if reader is None:
        reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        _run_easyocr._reader = reader
    results = reader.readtext(roi, allowlist=
                              "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    if not results:
        return "", None
    text = "".join(r[1] for r in results)
    confidence = round(100 * sum(r[2] for r in results) / len(results), 1)
    return text, confidence


_run_easyocr._reader = None


def read_plate(roi, engine="tesseract", tesseract_cmd=None):
    """Return dict(raw_text, plate, confidence, status, country, formatted,
    engine). ``roi`` may be one crop or a list of candidate crops (tight +
    padded); the best read wins. Raises OCRUnavailable with a fix."""
    rois = roi if isinstance(roi, (list, tuple)) else [roi]
    rois = [r for r in rois if r is not None and r.size]
    if not rois:
        raise OCRUnavailable("Empty plate crop -- nothing to OCR.")
    best = None
    for candidate in rois:
        if engine == "easyocr":
            raw, confidence = _run_easyocr(candidate)
        else:
            raw, confidence = _run_tesseract(candidate, tesseract_cmd)
        checked = validate(raw)
        score = (2 if checked["valid"] else
                 1 if checked["status"] == "Unknown" else 0,
                 confidence or 0, len(checked["plate"]))
        if best is None or score > best[0]:
            best = (score, raw, confidence, checked)
    _score, raw, confidence, checked = best
    return {"raw_text": raw, "plate": checked["plate"],
            "confidence": confidence, "status": checked["status"],
            "country": checked["country"],
            "formatted": checked["formatted"], "engine": engine}
