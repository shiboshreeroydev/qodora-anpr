#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt
command -v tesseract >/dev/null || echo "WARNING: tesseract not found - OCR text reading needs it (see README)."
python app.py
