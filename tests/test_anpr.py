"""Tests - run with:  python -m unittest discover -s tests -v
(also works under pytest). OCR text assertions only run when the Tesseract
binary is present; otherwise they are skipped with a clear reason, never
faked as a pass.
"""
import io
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402

from anpr.database import Database  # noqa: E402
from anpr.detector import detect_plate  # noqa: E402
from anpr.gate import decide, is_duplicate, next_direction  # noqa: E402
from anpr.ocr import OCRUnavailable, read_plate, tesseract_available  # noqa: E402
from anpr.plates import correct, normalize, validate  # noqa: E402

SAMPLES = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "samples")


class TestPlates(unittest.TestCase):
    def test_indian_valid(self):
        r = validate("KA01MJ7284")
        self.assertTrue(r["valid"]); self.assertEqual(r["country"], "IN")

    def test_indian_ocr_correction(self):
        # O read instead of 0, I instead of 1, S instead of 5
        self.assertEqual(correct("KAO1MJ72B4"), "KA01MJ7284")
        self.assertEqual(correct("KA01MJ72S4"), "KA01MJ7254")

    def test_bangladesh_valid(self):
        r = validate("DHAKA METRO-GA-11-1234")
        self.assertTrue(r["valid"]); self.assertEqual(r["country"], "BD")
        self.assertEqual(r["formatted"], "Dhaka Metro-GA-11-1234")

    def test_bangladesh_correction(self):
        self.assertEqual(correct("DHAKAMETROGA1112S4"),
                         "DHAKAMETROGA111254")

    def test_generic_unknown_not_valid(self):
        r = validate("XYZ99")
        self.assertFalse(r["valid"]); self.assertEqual(r["status"], "Unknown")

    def test_empty_invalid(self):
        self.assertEqual(validate("")["status"], "Invalid")
        self.assertEqual(normalize(" ka-01 mj 7284 "), "KA01MJ7284")


class TestDatabaseAndGate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Database(os.path.join(self.tmp.name, "test.db"))
        self.settings = self.db.get_settings()

    def tearDown(self):
        self.tmp.cleanup()

    def test_default_admin_and_seed(self):
        self.assertIsNotNone(self.db.verify_user("admin", "Admin@123"))
        self.assertIsNone(self.db.verify_user("admin", "wrong"))
        self.assertIsNotNone(self.db.get_vehicle("KA01MJ7284"))

    def test_vehicle_crud(self):
        self.db.upsert_vehicle("AB12CD3456", owner="Tester")
        self.assertEqual(self.db.get_vehicle("AB12CD3456")["owner"],
                         "Tester")
        vid = self.db.get_vehicle("AB12CD3456")["id"]
        self.db.delete_vehicle(vid)
        self.assertIsNone(self.db.get_vehicle("AB12CD3456"))

    def test_gate_decisions(self):
        self.assertEqual(decide(self.db, "KA01MJ7284",
                                self.settings)[0], "ALLOWED")
        self.assertEqual(decide(self.db, "DL3CBV8521",
                                self.settings)[0], "DENIED")  # blacklist
        self.assertEqual(decide(self.db, "ZZ99ZZ9999",
                                self.settings)[0], "UNKNOWN")
        self.db.upsert_vehicle("AB12CD3456", expiry="2000-01-01")
        self.assertEqual(decide(self.db, "AB12CD3456",
                                self.settings)[0], "DENIED")  # expired

    def test_duplicate_suppression_and_direction(self):
        self.db.add_detection(plate="KA01MJ7284", direction="IN",
                              gate_decision="ALLOWED", source="upload")
        self.assertIsNotNone(is_duplicate(self.db, "KA01MJ7284", 30))
        self.assertIsNone(is_duplicate(self.db, "KA01MJ7284", 0))
        self.assertEqual(next_direction(self.db, "KA01MJ7284"), "OUT")
        self.assertEqual(next_direction(self.db, "NEWPLATE1"), "IN")

    def test_stats_and_clear_demo(self):
        self.db.clear_demo()
        self.assertIsNone(self.db.get_vehicle("KA01MJ7284"))
        stats = self.db.stats()
        self.assertEqual(stats["today_total"], 0)


class TestDetectionPipeline(unittest.TestCase):
    def test_detect_on_synthetic_car(self):
        path = os.path.join(SAMPLES, "car_india_KA01MJ7284.jpg")
        if not os.path.exists(path):
            self.skipTest("run samples/generate_samples.py first")
        image = cv2.imread(path)
        found = detect_plate(image)
        self.assertIsNotNone(found)
        self.assertIn(found["method"],
                      ("yolo", "haar", "contour", "full-frame"))
        self.assertGreater(found["roi"].shape[1], 40)
        print(f"\n[detect] method={found['method']} bbox={found['bbox']}")

    def test_ocr_reads_synthetic_plate(self):
        if not tesseract_available():
            self.skipTest("Tesseract binary not installed on this machine "
                          "- OCR text test needs Tesseract (see README)")
        path = os.path.join(SAMPLES, "plate_india_KA01MJ7284.png")
        if not os.path.exists(path):
            self.skipTest("run samples/generate_samples.py first")
        image = cv2.imread(path)
        found = detect_plate(image)
        # Pipeline contract: OCR votes over candidate crops (tight+padded);
        # a YOLO box alone can clip close-up plate edges.
        result = read_plate(found["rois"])
        print(f"\n[ocr] raw={result['raw_text']!r} "
              f"plate={result['plate']!r} conf={result['confidence']}")
        self.assertEqual(result["plate"], "KA01MJ7284")
        self.assertIsNotNone(result["confidence"])

    def test_ocr_missing_binary_is_honest_error(self):
        if tesseract_available():
            self.skipTest("Tesseract present; missing-binary path n/a")
        image = cv2.imread(os.path.join(
            SAMPLES, "plate_india_KA01MJ7284.png"))
        if image is None:
            self.skipTest("samples not generated")
        with self.assertRaises(OCRUnavailable):
            read_plate(image)


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        os.environ["DATABASE_PATH"] = os.path.join(cls.tmp.name, "api.db")
        os.environ["UPLOAD_DIR"] = os.path.join(cls.tmp.name, "uploads")
        import importlib
        import config
        importlib.reload(config)
        import app as app_module
        importlib.reload(app_module)
        cls.app = app_module.app
        cls.app.config["TESTING"] = True
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def login(self):
        return self.client.post(
            "/login", data={"username": "admin", "password": "Admin@123"},
            follow_redirects=True)


    def ensure_login(self):
        """Log in regardless of test order; change default password once."""
        for pw in ("TestPass123", "Admin@123"):
            r = self.client.post("/login", data={"username": "admin",
                                                 "password": pw},
                                 follow_redirects=True)
            if b"Change Password" in r.data:
                self.client.post(
                    "/change-password",
                    data={"new_password": "TestPass123",
                          "confirm_password": "TestPass123"})
                return
            if self.client.get("/api/stats").status_code == 200:
                return
        raise AssertionError("could not log in")

    def test_health_public(self):
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["status"], "ok")
        print(f"\n[health] {r.get_json()}")

    def test_api_requires_login(self):
        self.client.get("/logout")
        self.assertEqual(self.client.get("/api/stats").status_code, 401)

    def test_login_forces_password_change_then_dashboard(self):
        # Order-independent: if another test already changed the default
        # password, ensure_login lands on the dashboard; otherwise the
        # forced-change page must appear first.
        self.client.get("/logout")
        r = self.login()
        if b"Change Password" in r.data:
            r = self.client.post(
                "/change-password",
                data={"new_password": "TestPass123",
                      "confirm_password": "TestPass123"},
                follow_redirects=True)
            self.assertEqual(r.status_code, 200)
            self.assertIn(b"Detected Number Plate", r.data)
        else:
            self.ensure_login()
            r = self.client.get("/")
            self.assertIn(b"Detected Number Plate", r.data)
        for page in ("/live", "/vehicles", "/logs", "/settings"):
            self.assertEqual(self.client.get(page).status_code, 200, page)

    def test_api_detect_sample_image(self):
        self.ensure_login()
        path = os.path.join(SAMPLES, "car_india_KA01MJ7284.jpg")
        if not os.path.exists(path):
            self.skipTest("samples not generated")
        with open(path, "rb") as fh:
            r = self.client.post(
                "/api/detect",
                data={"image": (io.BytesIO(fh.read()), "car.jpg")},
                content_type="multipart/form-data")
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        print(f"\n[api/detect] plate={data['plate']!r} "
              f"conf={data['confidence']} method={data['method']} "
              f"gate={data['gate_decision']} ocr_error={data['ocr_error']!r}")
        self.assertTrue(data["ok"])
        self.assertIn(data["method"],
                      ("yolo", "haar", "contour", "full-frame"))
        if tesseract_available():
            self.assertEqual(data["plate"], "KA01MJ7284")
        else:
            # Honest behaviour: no fake plate/confidence without OCR.
            self.assertEqual(data["plate"], "")
            self.assertIsNone(data["confidence"])
            self.assertIn("Tesseract", data["ocr_error"])

    def test_api_vehicles_stats_detections_csv(self):
        self.ensure_login()
        r = self.client.post("/api/vehicles",
                             json={"plate": "AB12CD3456",
                                   "owner": "API Tester"})
        self.assertEqual(r.status_code, 201)
        self.assertEqual(self.client.get("/api/vehicles").status_code, 200)
        self.assertEqual(self.client.get("/api/stats").status_code, 200)
        self.assertEqual(
            self.client.get("/api/detections").status_code, 200)
        r = self.client.get("/export.csv")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"plate", r.data.splitlines()[0])


class TestYoloEngine(unittest.TestCase):
    """Engine selection / fallback / status - passes without weights."""

    def setUp(self):
        self.image = cv2.imread(
            os.path.join(SAMPLES, "car_india_KA01MJ7284.jpg"))
        self.assertIsNotNone(self.image)

    def test_yolo_status_shape(self):
        from anpr.yolo_detector import yolo_status
        status = yolo_status()
        for key in ("model", "license", "weights_present",
                    "runtime_present", "ready", "detail"):
            self.assertIn(key, status)
        self.assertEqual(status["license"], "AGPL-3.0")
        print(f"\n[yolo status] ready={status['ready']} "
              f"weights={status['weights_file']} "
              f"runtime={status['runtime']}")

    def test_classical_engine_never_uses_yolo(self):
        found = detect_plate(self.image, engine="classical")
        self.assertIn(found["method"], ("haar", "contour", "full-frame"))
        self.assertIsNone(found["yolo_confidence"])
        self.assertEqual(found["engine"], "classical")

    def test_missing_weights_fall_back_honestly(self):
        from unittest import mock
        import anpr.yolo_detector as yd
        with mock.patch.object(
                yd, "weights_path",
                return_value="/nonexistent/plate_yolo.onnx"):
            found = detect_plate(self.image, engine="auto")
        # Classical fallback ran; YOLO absence is reported, not faked.
        self.assertIn(found["method"], ("haar", "contour", "full-frame"))
        self.assertIsNone(found["yolo_confidence"])
        self.assertIn("not downloaded", found["yolo_error"])

    def test_yolo_only_missing_weights_full_frame(self):
        from unittest import mock
        import anpr.yolo_detector as yd
        with mock.patch.object(
                yd, "weights_path",
                return_value="/nonexistent/plate_yolo.onnx"):
            found = detect_plate(self.image, engine="yolo")
        self.assertEqual(found["method"], "full-frame")
        self.assertIn("not downloaded", found["yolo_error"])

    def test_mock_yolo_multiple_plates_sorted(self):
        from unittest import mock
        import anpr.yolo_detector as yd
        fake = [{"bbox": (100, 100, 300, 80), "confidence": 0.91},
                {"bbox": (500, 200, 280, 75), "confidence": 0.62}]
        with mock.patch.object(yd, "detect_yolo", return_value=fake):
            found = detect_plate(self.image, engine="auto",
                                 yolo_confidence=0.35)
        self.assertEqual(found["method"], "yolo")
        self.assertEqual(found["bbox"], (100, 100, 300, 80))
        self.assertAlmostEqual(found["yolo_confidence"], 0.91)
        self.assertEqual(len(found["detections"]), 2)
        self.assertGreaterEqual(len(found["rois"]), 2)

    def test_real_yolo_if_weights_present(self):
        from anpr.yolo_detector import yolo_status
        if not yolo_status()["ready"]:
            self.skipTest("YOLO weights/runtime not present in this "
                          "environment - real inference not faked")
        found = detect_plate(self.image, engine="yolo",
                             yolo_confidence=0.35)
        print(f"\n[real yolo] method={found['method']} "
              f"bbox={found['bbox']} conf={found['yolo_confidence']}")
        self.assertEqual(found["method"], "yolo")
        self.assertGreater(found["yolo_confidence"], 0.35)


if __name__ == "__main__":
    unittest.main(verbosity=2)
