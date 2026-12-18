"""SQLite storage: users, vehicle registry, detections, settings."""
import os
import sqlite3
from datetime import datetime, timedelta

from werkzeug.security import generate_password_hash, check_password_hash

from .plates import normalize

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL,
  password_hash TEXT NOT NULL, must_change INTEGER DEFAULT 1,
  created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS vehicles(
  id INTEGER PRIMARY KEY, plate TEXT UNIQUE NOT NULL, owner TEXT DEFAULT '',
  vehicle_type TEXT DEFAULT 'Car', list_type TEXT DEFAULT 'whitelist'
    CHECK(list_type IN ('whitelist','blacklist')),
  expiry TEXT DEFAULT '', notes TEXT DEFAULT '',
  created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS detections(
  id INTEGER PRIMARY KEY, plate TEXT NOT NULL, formatted TEXT DEFAULT '',
  raw_text TEXT DEFAULT '', confidence REAL, status TEXT DEFAULT 'Unknown',
  country TEXT, gate_decision TEXT DEFAULT 'UNKNOWN',
  direction TEXT DEFAULT 'IN', source TEXT DEFAULT 'upload',
  method TEXT DEFAULT '', image_path TEXT DEFAULT '',
  crop_path TEXT DEFAULT '', created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX IF NOT EXISTS idx_det_plate ON detections(plate);
CREATE INDEX IF NOT EXISTS idx_det_time ON detections(created_at);
"""

DEFAULT_SETTINGS = {
    "ocr_engine": "tesseract",
    "confidence_threshold": "40",
    "camera_source": "0",
    "duplicate_window_sec": "30",
    "webhook_enabled": "0",
    "webhook_url": "",
    "allow_unknown": "0",
    "detector_engine": "auto",
    "yolo_confidence_threshold": "0.35",
}

# Demo registry rows (clearly labelled, deletable in the UI / Settings).
DEMO_VEHICLES = [
    ("KA01MJ7284", "Demo Owner (sample)", "Car", "whitelist", "",
     "DEMO seed data - delete me"),
    ("DHAKAMETROGA111234", "Demo Owner BD (sample)", "Car", "whitelist", "",
     "DEMO seed data - delete me"),
    ("DL3CBV8521", "Demo Blocked (sample)", "Car", "blacklist", "",
     "DEMO blacklist example - delete me"),
    ("MH12XY6710", "Demo Owner 2 (sample)", "SUV", "whitelist", "",
     "DEMO seed data - delete me"),
    ("TN07BQ4593", "Demo Owner 3 (sample)", "Car", "whitelist", "",
     "DEMO seed data - delete me"),
]


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Database:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.init()

    def connect(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def init(self):
        with self.connect() as conn:
            conn.executescript(SCHEMA)
            for k, v in DEFAULT_SETTINGS.items():
                conn.execute(
                    "INSERT OR IGNORE INTO settings(key,value) VALUES(?,?)",
                    (k, v))
            if conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
                conn.execute(
                    "INSERT INTO users(username,password_hash,must_change,"
                    "created_at) VALUES(?,?,1,?)",
                    ("admin", generate_password_hash("Admin@123"), now_str()))
            if conn.execute(
                    "SELECT COUNT(*) FROM vehicles").fetchone()[0] == 0:
                for plate, owner, vtype, lst, expiry, notes in DEMO_VEHICLES:
                    conn.execute(
                        "INSERT OR IGNORE INTO vehicles(plate,owner,"
                        "vehicle_type,list_type,expiry,notes,created_at) "
                        "VALUES(?,?,?,?,?,?,?)",
                        (plate, owner, vtype, lst, expiry, notes, now_str()))
                # A few demo detections so the dashboard shows the layout;
                # source='demo-seed', removable via Settings > Clear demo.
                demo = [("KA01MJ7284", 98.5, "Valid", "ALLOWED"),
                        ("DL3CBV8521", 96.2, "Valid", "DENIED"),
                        ("MH12XY6710", 94.8, "Valid", "ALLOWED"),
                        ("TN07BQ4593", 93.1, "Valid", "ALLOWED"),
                        ("DHAKAMETROGA111234", 91.4, "Valid", "ALLOWED")]
                base = datetime.now()
                for i, (plate, conf, status, decision) in enumerate(demo):
                    ts = (base - timedelta(minutes=3 * (i + 1))).strftime(
                        "%Y-%m-%d %H:%M:%S")
                    conn.execute(
                        "INSERT INTO detections(plate,formatted,raw_text,"
                        "confidence,status,gate_decision,direction,source,"
                        "method,created_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (plate, plate, plate, conf, status, decision, "IN",
                         "demo-seed", "demo", ts))

    # ---- users -------------------------------------------------------
    def verify_user(self, username, password):
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE username=?",
                               (username,)).fetchone()
        if row and check_password_hash(row["password_hash"], password):
            return dict(row)
        return None

    def set_password(self, username, password):
        with self.connect() as conn:
            conn.execute(
                "UPDATE users SET password_hash=?, must_change=0 "
                "WHERE username=?",
                (generate_password_hash(password), username))

    # ---- settings ----------------------------------------------------
    def get_settings(self):
        with self.connect() as conn:
            rows = conn.execute("SELECT key,value FROM settings").fetchall()
        merged = dict(DEFAULT_SETTINGS)
        merged.update({r["key"]: r["value"] for r in rows})
        return merged

    def save_settings(self, values):
        with self.connect() as conn:
            for k, v in values.items():
                if k in DEFAULT_SETTINGS:
                    conn.execute(
                        "INSERT INTO settings(key,value) VALUES(?,?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (k, str(v)))

    # ---- vehicles ----------------------------------------------------
    def list_vehicles(self, search=""):
        sql = "SELECT * FROM vehicles"
        args = []
        if search:
            sql += " WHERE plate LIKE ? OR owner LIKE ?"
            args = [f"%{normalize(search)}%", f"%{search}%"]
        sql += " ORDER BY plate"
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(sql, args).fetchall()]

    def get_vehicle(self, plate):
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM vehicles WHERE plate=?",
                               (normalize(plate),)).fetchone()
        return dict(row) if row else None

    def upsert_vehicle(self, plate, owner="", vehicle_type="Car",
                       list_type="whitelist", expiry="", notes="",
                       vehicle_id=None):
        plate = normalize(plate)
        if not plate:
            raise ValueError("Plate is required")
        if list_type not in ("whitelist", "blacklist"):
            raise ValueError("list_type must be whitelist or blacklist")
        with self.connect() as conn:
            if vehicle_id:
                conn.execute(
                    "UPDATE vehicles SET plate=?,owner=?,vehicle_type=?,"
                    "list_type=?,expiry=?,notes=? WHERE id=?",
                    (plate, owner, vehicle_type, list_type, expiry, notes,
                     vehicle_id))
            else:
                conn.execute(
                    "INSERT INTO vehicles(plate,owner,vehicle_type,list_type,"
                    "expiry,notes,created_at) VALUES(?,?,?,?,?,?,?) "
                    "ON CONFLICT(plate) DO UPDATE SET owner=excluded.owner,"
                    "vehicle_type=excluded.vehicle_type,"
                    "list_type=excluded.list_type,expiry=excluded.expiry,"
                    "notes=excluded.notes",
                    (plate, owner, vehicle_type, list_type, expiry, notes,
                     now_str()))
        return self.get_vehicle(plate)

    def delete_vehicle(self, vehicle_id):
        with self.connect() as conn:
            conn.execute("DELETE FROM vehicles WHERE id=?", (vehicle_id,))

    # ---- detections --------------------------------------------------
    def add_detection(self, **fields):
        fields.setdefault("created_at", now_str())
        cols = ["plate", "formatted", "raw_text", "confidence", "status",
                "country", "gate_decision", "direction", "source", "method",
                "image_path", "crop_path", "created_at"]
        values = [fields.get(c) for c in cols]
        with self.connect() as conn:
            cur = conn.execute(
                f"INSERT INTO detections({','.join(cols)}) "
                f"VALUES({','.join('?' * len(cols))})", values)
            return cur.lastrowid

    def last_detection(self, plate):
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM detections WHERE plate=? AND "
                "source!='demo-seed' ORDER BY id DESC LIMIT 1",
                (normalize(plate),)).fetchone()
        return dict(row) if row else None

    def list_detections(self, plate="", date="", status="", decision="",
                        limit=100, offset=0):
        sql = "SELECT * FROM detections WHERE 1=1"
        args = []
        if plate:
            sql += " AND plate LIKE ?"
            args.append(f"%{normalize(plate)}%")
        if date:
            sql += " AND date(created_at)=?"
            args.append(date)
        if status:
            sql += " AND status=?"
            args.append(status)
        if decision:
            sql += " AND gate_decision=?"
            args.append(decision)
        sql += " ORDER BY id DESC LIMIT ? OFFSET ?"
        args += [int(limit), int(offset)]
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(sql, args).fetchall()]

    def stats(self):
        today = datetime.now().strftime("%Y-%m-%d")
        with self.connect() as conn:
            def one(sql, args=()):
                return conn.execute(sql, args).fetchone()[0]
            total_today = one(
                "SELECT COUNT(*) FROM detections WHERE date(created_at)=?",
                (today,))
            allowed = one(
                "SELECT COUNT(*) FROM detections WHERE date(created_at)=? "
                "AND gate_decision='ALLOWED'", (today,))
            denied = one(
                "SELECT COUNT(*) FROM detections WHERE date(created_at)=? "
                "AND gate_decision='DENIED'", (today,))
            unknown = one(
                "SELECT COUNT(*) FROM detections WHERE date(created_at)=? "
                "AND gate_decision='UNKNOWN'", (today,))
            unique = one(
                "SELECT COUNT(DISTINCT plate) FROM detections "
                "WHERE date(created_at)=?", (today,))
            inside = one(
                "SELECT COUNT(*) FROM (SELECT plate, direction FROM "
                "detections WHERE id IN (SELECT MAX(id) FROM detections "
                "GROUP BY plate)) WHERE direction='IN'")
            hourly = conn.execute(
                "SELECT strftime('%H',created_at) h, COUNT(*) c FROM "
                "detections WHERE date(created_at)=? GROUP BY h ORDER BY h",
                (today,)).fetchall()
            daily = conn.execute(
                "SELECT date(created_at) d, COUNT(*) c FROM detections "
                "WHERE created_at >= date('now','-6 days') GROUP BY d "
                "ORDER BY d").fetchall()
        return {"today_total": total_today, "allowed": allowed,
                "denied": denied, "unknown": unknown,
                "unique_vehicles": unique, "currently_inside": inside,
                "hourly": [{"hour": r["h"], "count": r["c"]}
                           for r in hourly],
                "daily": [{"date": r["d"], "count": r["c"]}
                          for r in daily]}

    def clear_demo(self):
        with self.connect() as conn:
            conn.execute(
                "DELETE FROM detections WHERE source='demo-seed'")
            conn.execute(
                "DELETE FROM vehicles WHERE notes LIKE 'DEMO%'")
