"""Download the YOLO license-plate model from its official source.

Model: joker5914/yolov8n-license-plate on Hugging Face (AGPL-3.0 - see
models/README.md). The weights are not bundled with Qodora ANPR because
AGPL-3.0 redistribution carries copyleft obligations; this script fetches
the pinned revision and verifies SHA256 before installing it.

Usage:
    python download_model.py          # ONNX model (recommended, 12.3 MB)
    python download_model.py --pt     # PyTorch .pt instead (needs ultralytics)
    python download_model.py --force  # re-download even if present
"""
import argparse
import hashlib
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anpr.yolo_detector import ARTIFACTS, MODELS_DIR, artifact_url  # noqa: E402


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(kind="onnx", force=False, progress=None):
    """Download + verify one artifact. Returns (ok, message)."""
    info = ARTIFACTS[kind]
    os.makedirs(MODELS_DIR, exist_ok=True)
    dest = os.path.join(MODELS_DIR, info["local"])
    if os.path.exists(dest) and not force:
        if sha256_of(dest) == info["sha256"]:
            return True, f"{info['local']} already present and verified."
    url = artifact_url(kind)
    tmp = dest + ".part"
    try:
        request = urllib.request.Request(
            url, headers={"User-Agent": "Qodora-ANPR/1.1.0"})
        with urllib.request.urlopen(request, timeout=120) as response, \
                open(tmp, "wb") as fh:
            done = 0
            while True:
                chunk = response.read(1024 * 256)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if progress:
                    progress(done, info["size"])
    except Exception as exc:
        if os.path.exists(tmp):
            os.remove(tmp)
        return False, (f"Download failed ({exc}). Check internet, or "
                       f"download manually from {url} and save as "
                       f"models/{info['local']}")
    actual = sha256_of(tmp)
    if actual != info["sha256"]:
        os.remove(tmp)
        return False, (f"SHA256 mismatch - file rejected. Expected "
                       f"{info['sha256']}, got {actual}. Try again.")
    os.replace(tmp, dest)
    return True, (f"Downloaded models/{info['local']} "
                  f"({info['size'] / (1024 * 1024):.1f} MB), "
                  f"SHA256 verified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pt", action="store_true",
                        help="download .pt weights instead of ONNX")
    parser.add_argument("--force", action="store_true",
                        help="re-download even if present")
    args = parser.parse_args()
    kind = "pt" if args.pt else "onnx"
    print(f"Downloading YOLO plate model ({kind}) from Hugging Face...")
    ok, message = download(
        kind=kind, force=args.force,
        progress=lambda done, total: print(
            f"\r  {done / (1024 * 1024):.1f} / "
            f"{total / (1024 * 1024):.1f} MB", end=""))
    print("\n" + message)
    if ok:
        print("Next: pip install -r requirements-yolo.txt "
              "(onnxruntime), then restart Qodora ANPR.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
