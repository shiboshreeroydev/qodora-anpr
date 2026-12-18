# Qodora ANPR — Automatic Number Plate Recognition

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![Tesseract OCR](https://img.shields.io/badge/Tesseract-OCR-4285F4?logo=google&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-3-003B57?logo=sqlite&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-0078D6)

| Indian plate sample | Bangladesh plate sample |
|---|---|
| ![Indian plate sample](samples/car_india_KA01MJ7284.jpg) | ![Bangladesh plate sample](samples/car_bd_dhaka_metro_ga.jpg) |

Real-world ANPR system for parking / gate / society entry: **Python + OpenCV +
Flask + SQLite**, dark navy neon dashboard (Camera ONLINE, detected plate
display, recognised text, confidence, vehicle status, timestamp, recent
detections). Built for Qodora Software Solution Service Ltd.

**Honest accuracy note up front:** this is a classical computer-vision system
(Haar cascade + contour detection + Tesseract OCR), not a trained deep-learning
ANPR. It works well when the plate is large, sharp, front-facing and well lit
(gate camera at 2–6 m). It will struggle with distant, angled, blurry, dirty
or night plates. An optional YOLO hook is included (below) if you later train
/ buy a plate-detection model. Confidence is always Tesseract's real number —
never faked; if OCR is unavailable the UI shows “—” and tells you why.

---

## Features

- **Detection pipeline (OpenCV):** grayscale → bilateral filter → Canny edges →
  contour filtering (area / aspect ratio / rectangularity) + perspective warp,
  Haar cascade fallback (`haarcascade_russian_plate_number.xml`, bundled with
  OpenCV or drop a copy in `models/`), optional YOLO weights hook, annotated
  image with green plate box + plate crop saved to `uploads/`.
- **OCR:** pytesseract (`--psm 7`, A–Z/0–9 whitelist, multi-preprocess voting,
  real confidence from `image_to_data`), optional EasyOCR engine (Settings).
  Position-aware correction (O↔0, I↔1, S↔5, B↔8…) and format validation for
  **Indian** plates (`KA01MJ7284`) and **Bangladesh** plates
  (`Dhaka Metro-GA-11-1234`); other formats are honestly marked `Unknown`.
- **Inputs:** image upload (drag & drop), video upload (frame sampling, best
  plate kept), browser webcam live capture + auto-scan, server camera / RTSP
  CCTV MJPEG stream with start/stop + scan-frame.
- **Gate / parking logic:** vehicle registry (whitelist/blacklist, owner, type,
  expiry), ALLOWED / DENIED / UNKNOWN decision, IN/OUT toggle per plate,
  duplicate-scan suppression window, barrier simulation in UI, optional
  **webhook** POST to a real relay/barrier controller (disabled by default).
- **Dashboard:** stats cards (today total / allowed / denied / unique /
  currently inside), live detection panel, recent detections, 7-day chart
  (hand-rolled canvas, no CDN), search/filter logs, CSV export, registry CRUD,
  settings page.
- **Auth + API:** login with hashed password, forced password change on first
  run, REST API (`POST /api/detect`, `GET /api/detections`,
  `GET|POST /api/vehicles`, `GET /api/stats`, `GET /api/health`), optional
  `X-API-Key` header auth via `.env`.
- **Demo data:** a few seed vehicles (incl. `KA01MJ7284` allowed and one
  blacklisted example) and demo detections, all labelled DEMO. Delete them in
  Vehicles, or Settings → **Clear Demo Data**, before real use.

## Quick start (Windows)

1. Install **Python 3.10+** from <https://www.python.org/downloads/> —
   tick **“Add python.exe to PATH”**.
2. Install **Tesseract OCR** (required to read plate text):
   - Download the Windows installer from
     <https://github.com/UB-Mannheim/tesseract/wiki>
     (e.g. `tesseract-ocr-w64-setup-*.exe`), install with defaults
     (installs to `C:\Program Files\Tesseract-OCR`).
   - Add `C:\Program Files\Tesseract-OCR` to PATH:
     Start → “Edit the system environment variables” → Environment Variables →
     Path → Edit → New → paste the folder → OK. **Reopen** the terminal.
   - Verify: `tesseract --version`
   - Alternative: copy `.env.example` to `.env` and set
     `TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe`
3. Double-click **`run.bat`** — it creates `.venv`, installs
   `requirements.txt`, starts the server and opens the browser.
4. Open <http://127.0.0.1:5000> — default login **`admin` / `Admin@123`**,
   you are forced to change the password immediately.
5. Test with the included images in `samples/`
   (`car_india_KA01MJ7284.jpg`, `car_bd_dhaka_metro_ga.jpg`).

Linux/macOS: `./run.sh` (install Tesseract via your package manager, e.g.
`sudo apt install tesseract-ocr`).

## Camera / RTSP setup

- **Browser webcam:** Live Camera page → Start Webcam → allow permission.
  Works on the same PC/phone that opens the dashboard.
- **Server camera / CCTV:** Settings or Live page → camera source =
  `0` (first webcam on the server PC), `1`, or an RTSP URL such as
  `rtsp://user:pass@192.168.1.64:554/stream1` (use your camera/NVR's values;
  sub-stream is usually smoother) → Start → Scan Frame.
- For a real gate, mount the camera front-facing at plate height, 2–6 m from
  the stopping point, with good light / IR at night. Plate should fill a good
  part of the frame.

## Gate webhook (real barrier)

Settings → enable webhook → set URL of your relay controller
(e.g. an ESP32/Arduino/Pi on the LAN). On every non-duplicate scan the system
POSTs JSON: `{"plate", "decision", "direction", "confidence", "timestamp",
"detection_id"}`. Your controller opens the barrier only when
`decision == "ALLOWED"`. If the webhook fails, the UI reports the failure —
it is never shown as sent when it wasn't.

## Optional accuracy upgrades

- **EasyOCR:** `pip install easyocr` (large), then Settings → OCR engine =
  EasyOCR. Often better on difficult plates, slower on CPU.
- **YOLO plate detector:** train/obtain a plate-detection model, save weights
  as `models/plate_yolo.pt`, `pip install ultralytics`. The detector uses it
  automatically when present; otherwise Haar/contour pipeline runs.

## API examples

```bash
curl http://127.0.0.1:5000/api/health
curl -b cookies.txt -F image=@samples/car_india_KA01MJ7284.jpg \
     http://127.0.0.1:5000/api/detect
curl -H "X-API-Key: YOUR_KEY" http://127.0.0.1:5000/api/stats   # if API_KEY set in .env
```

## Tests

```bash
python samples/generate_samples.py
python -m unittest discover -s tests -v
```

Covers plate normalisation/validation (IN + BD), OCR correction, gate
decisions, duplicate suppression, DB CRUD, API + login flow, and detection on
the synthetic sample images. OCR text assertions run only when the Tesseract
binary is present; otherwise they skip with a clear reason.

## Project structure

```
app.py                  Flask app: pages, API, pipeline orchestration
config.py               .env configuration
anpr/detector.py        OpenCV plate localisation (YOLO?/Haar/contour)
anpr/ocr.py             Tesseract / EasyOCR engines, real confidence
anpr/plates.py          IN + BD plate correction & validation
anpr/database.py        SQLite: users, vehicles, detections, settings
anpr/gate.py            ALLOWED/DENIED/UNKNOWN, IN/OUT, webhook
anpr/camera.py          Server camera / RTSP MJPEG stream
templates/ static/      Dark navy neon dashboard UI
samples/                Synthetic test plate images + generator
tests/                  unittest suite
data/anpr.db            SQLite DB (auto-created)
uploads/                Annotated images + plate crops
```

## Troubleshooting

| Problem | Fix |
|---|---|
| “Tesseract OCR not found” | Install Tesseract + PATH (above), reopen terminal, or set `TESSERACT_CMD` in `.env` |
| Plate detected but text wrong/empty | Move camera closer, front angle, more light; try plate close-up photo; consider EasyOCR/YOLO |
| Webcam black in browser | Allow camera permission; use `http://127.0.0.1:5000` (browsers block camera on plain HTTP LAN IPs — use HTTPS/reverse proxy for LAN access) |
| RTSP won't open | Test the URL in VLC first; check user/pass/port/stream path; use sub-stream |
| Port 5000 busy | Set `PORT=5001` in `.env` |
| Forgot admin password | Stop server, delete `data/anpr.db` (loses data!) or reset hash in SQLite |

## বাংলা সংক্ষেপ (Bangla summary)

এটি একটি বাস্তব কাজের ANPR (নম্বর প্লেট চেনা) সিস্টেম — পার্কিং/গেট এন্ট্রির জন্য।
Windows-এ চালাতে: প্রথমে Python ইনস্টল করুন (PATH-এ যোগ করার টিক দিন), তারপর
Tesseract OCR ইনস্টল করে `C:\Program Files\Tesseract-OCR` PATH-এ যোগ করুন,
এরপর **`run.bat`** ডাবল-ক্লিক করুন। ব্রাউজারে `http://127.0.0.1:5000` খুলবে;
প্রথম লগইন `admin / Admin@123` — সাথে সাথে পাসওয়ার্ড বদলাতে হবে।
ছবি/ভিডিও আপলোড, ওয়েবক্যাম লাইভ স্ক্যান, CCTV (RTSP) ক্যামেরা, গাড়ির
হোয়াইটলিস্ট/ব্ল্যাকলিস্ট, গেট ALLOWED/DENIED সিদ্ধান্ত, IN/OUT লগ, CSV এক্সপোর্ট
— সবই আছে। ভারতীয় (KA01MJ7284) ও বাংলাদেশি (Dhaka Metro-GA-11-1234) দুই ধরনের
প্লেটই সাপোর্ট করে। মনে রাখবেন: প্লেট বড়, সোজা ও আলোতে থাকলে রেজাল্ট ভালো হবে;
দূরের/বাঁকা/ঝাপসা প্লেটে ভুল হতে পারে — এটি ক্লাসিক OpenCV+Tesseract সিস্টেম,
প্রশিক্ষিত AI মডেল নয় (চাইলে পরে YOLO মডেল যোগ করার ব্যবস্থা রাখা আছে)।
ডেমো ডেটা Settings থেকে মুছে ফেলুন আসল ব্যবহারের আগে।
