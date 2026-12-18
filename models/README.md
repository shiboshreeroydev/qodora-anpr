# YOLO plate-detection model

Qodora ANPR v1.1.0 uses a real pretrained YOLO model for plate localisation.
The weights are **not bundled** in this repository/zip — they are downloaded
on demand from the official source and verified by SHA256. Reason: the model
is licensed **AGPL-3.0** (copyleft), so redistributing the weights inside
Qodora ANPR would carry licence/source obligations for every copy; fetching
from the official page keeps attribution and terms clean.

## Model

| | |
|---|---|
| Name | `joker5914/yolov8n-license-plate` |
| Page | https://huggingface.co/joker5914/yolov8n-license-plate |
| Architecture | YOLOv8n (Ultralytics), single class `license_plate`, 640×640 input |
| Training data | `keremberke/license-plate-object-detection` (Hugging Face dataset) |
| Reported metrics | mAP50 0.983, precision 0.981, recall 0.972 (author's validation, epoch 96/100) |
| Licence | **AGPL-3.0** (as stated on the model card) |
| Pinned revision | `8286762929bd4b111a19186f2a05e0a5940b6088` |

## Artifacts (pinned + verified)

| File here | Source file | Size | SHA256 |
|---|---|---|---|
| `plate_yolo.onnx` | `best.onnx` | 12,265,233 bytes (11.7 MiB) | `a599289e5c25ab693fd7c6a152093f95fc34aef9b59b2c798127173e6e7ba2d9` |
| `plate_yolo.pt` | `best.pt` | 6,241,962 bytes (6.0 MiB) | `75c9c5487e69d96a3076eaf6660b8dc4f84896055f786ee28fd90bdc3b48c1ec` |

Download URLs:
- https://huggingface.co/joker5914/yolov8n-license-plate/resolve/8286762929bd4b111a19186f2a05e0a5940b6088/best.onnx?download=true
- https://huggingface.co/joker5914/yolov8n-license-plate/resolve/8286762929bd4b111a19186f2a05e0a5940b6088/best.pt?download=true

## Get it

- Windows: double-click `install_yolo.bat` in the project root (installs
  ONNX Runtime into `.venv` + downloads/verifies the ONNX model), **or**
- In the app: Settings → **Download YOLO model**, **or**
- Command line: `python download_model.py` (`--pt` for the .pt variant),
  then `pip install -r requirements-yolo.txt`.

ONNX + ONNX Runtime is the recommended path (CPU, no PyTorch install).
The `.pt` path needs `ultralytics` (which pulls PyTorch, ~2 GB on Windows).

## Attribution

Model by **joker5914** (Hugging Face), fine-tuned from Ultralytics YOLOv8n on
the `keremberke/license-plate-object-detection` dataset. Ultralytics YOLO is
AGPL-3.0; if you redistribute the weights or a derivative, follow AGPL-3.0.
Qodora ANPR's own code does not include the weights.
