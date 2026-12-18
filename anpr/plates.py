"""Plate text normalisation, position-aware OCR correction and validation.

Supports Indian plates (KA01MJ7284) and Bangladesh plates
(DHAKA METRO-GA-11-1234). Anything else falls back to a generic check and is
reported honestly as ``Unknown`` format -- never silently marked Valid.
"""
import re

# Characters OCR commonly confuses, by the kind of character expected.
DIGIT_FIX = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2",
             "S": "5", "G": "6", "B": "8", "A": "4", "T": "7"}
LETTER_FIX = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G",
              "7": "T", "8": "B"}

IN_RE = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{4}$")
BD_DISTRICTS = ("DHAKA", "CHATTOGRAM", "CHITTAGONG", "KHULNA", "RAJSHAHI",
                "SYLHET", "BARISHAL", "RANGPUR", "MYMENSINGH", "COMILLA",
                "CUMILLA", "NARAYANGANJ", "GAZIPUR", "JESSORE", "JASHORE")
BD_RE = re.compile(
    r"^(" + "|".join(BD_DISTRICTS) + r")(METRO)?([A-Z]{1,2})(\d{2})(\d{4})$")
GENERIC_RE = re.compile(r"^[A-Z0-9]{5,15}$")


def normalize(raw):
    """Uppercase and strip everything except A-Z / 0-9."""
    return re.sub(r"[^A-Z0-9]", "", (raw or "").upper())


def _fix(text, kinds):
    out = []
    for ch, kind in zip(text, kinds):
        if kind == "D" and ch.isalpha():
            out.append(DIGIT_FIX.get(ch, ch))
        elif kind == "L" and ch.isdigit():
            out.append(LETTER_FIX.get(ch, ch))
        else:
            out.append(ch)
    return "".join(out)


def correct(raw):
    """Position-aware correction. Returns the best corrected candidate.

    Tries the Indian layout (LL DD L{1,3} DDDD) and the Bangladesh layout
    (district letters + class letters + 6 digits) and keeps whichever
    produces a valid plate; otherwise returns the plain normalised text.
    """
    text = normalize(raw)
    if not text:
        return ""
    candidates = [text]
    # Indian layout: last 4 are digits, first 2 letters, next 1-2 digits.
    if 8 <= len(text) <= 11:
        for rto_digits in (2, 1):
            kinds = (["L", "L"] + ["D"] * rto_digits +
                     ["L"] * (len(text) - 2 - rto_digits - 4) + ["D"] * 4)
            if len(kinds) == len(text) and "L" in kinds[2:-4]:
                candidates.append(_fix(text, kinds))
    # Bangladesh layout: trailing 6 digits, everything before is letters.
    if len(text) >= 10:
        kinds = ["L"] * (len(text) - 6) + ["D"] * 6
        candidates.append(_fix(text, kinds))
    for cand in candidates:
        if IN_RE.match(cand) or BD_RE.match(cand):
            return cand
    return text


def validate(raw):
    """Return dict: plate, valid (True/False), status, country, formatted."""
    plate = correct(raw)
    if not plate:
        return {"plate": "", "valid": False, "status": "Invalid",
                "country": None, "formatted": ""}
    if IN_RE.match(plate):
        return {"plate": plate, "valid": True, "status": "Valid",
                "country": "IN", "formatted": plate}
    m = BD_RE.match(plate)
    if m:
        district, metro, cls, serial_a, serial_b = m.groups()
        formatted = district.title() + (" Metro" if metro else "") + \
            f"-{cls}-{serial_a}-{serial_b}"
        return {"plate": plate, "valid": True, "status": "Valid",
                "country": "BD", "formatted": formatted}
    if GENERIC_RE.match(plate):
        return {"plate": plate, "valid": False, "status": "Unknown",
                "country": None, "formatted": plate}
    return {"plate": plate, "valid": False, "status": "Invalid",
            "country": None, "formatted": plate}
