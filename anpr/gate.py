"""Gate / parking decision logic.

ALLOWED  - whitelisted vehicle, not expired (or unknown plate when the
           operator explicitly enabled "allow unknown" in Settings).
DENIED   - blacklisted, or whitelist entry expired.
UNKNOWN  - plate not in the registry; barrier stays closed by default.

Direction toggles IN -> OUT -> IN per plate. A repeat scan of the same
plate inside the duplicate window is suppressed (no double log, no double
barrier trigger). The optional webhook POSTs the decision to a real
relay/barrier controller URL configured by the operator; it is disabled by
default and a failed webhook is reported, never faked as sent.
"""
import json
import urllib.request
from datetime import datetime


def decide(db, plate, settings):
    vehicle = db.get_vehicle(plate) if plate else None
    if not plate:
        return "UNKNOWN", None, "No plate text recognised"
    if vehicle and vehicle["list_type"] == "blacklist":
        return "DENIED", vehicle, "Vehicle is blacklisted"
    if vehicle:
        expiry = (vehicle.get("expiry") or "").strip()
        if expiry and expiry < datetime.now().strftime("%Y-%m-%d"):
            return "DENIED", vehicle, f"Registration expired {expiry}"
        return "ALLOWED", vehicle, "Whitelisted vehicle"
    if settings.get("allow_unknown") == "1":
        return "ALLOWED", None, "Unknown plate allowed by operator setting"
    return "UNKNOWN", None, "Plate not in registry"


def next_direction(db, plate):
    last = db.last_detection(plate)
    if last and last["direction"] == "IN":
        return "OUT"
    return "IN"


def is_duplicate(db, plate, window_sec):
    """Return the previous detection if this scan is a duplicate."""
    if not plate or window_sec <= 0:
        return None
    last = db.last_detection(plate)
    if not last:
        return None
    try:
        last_time = datetime.strptime(last["created_at"],
                                      "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None
    if (datetime.now() - last_time).total_seconds() < window_sec:
        return last
    return None


def fire_webhook(settings, payload):
    """POST decision JSON to the configured barrier/relay URL.

    Returns (sent: bool, detail: str). Disabled unless the operator turned
    it on AND set a URL in Settings.
    """
    if settings.get("webhook_enabled") != "1":
        return False, "webhook disabled"
    url = (settings.get("webhook_url") or "").strip()
    if not url:
        return False, "webhook enabled but no URL configured"
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=3) as resp:
            return True, f"webhook HTTP {resp.status}"
    except Exception as exc:
        return False, f"webhook failed: {exc}"
