"""Checksum validators and check-digit generators.

Generators are also used for format-preserving synthetic replacements,
so fake values still pass downstream validation.
"""

from __future__ import annotations

import ipaddress
import re

_NON_ALNUM = re.compile(r"[^0-9A-Za-z]")


def compact(value: str) -> str:
    """Strip separators (spaces, dashes, dots...) and upper-case."""
    return _NON_ALNUM.sub("", value).upper()


# --- Luhn (payment cards) -------------------------------------------------


def _luhn_sum(digits: str) -> int:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total


def luhn_valid(value: str) -> bool:
    digits = compact(value)
    return digits.isdigit() and len(digits) >= 2 and _luhn_sum(digits) % 10 == 0


def luhn_check_digit(payload: str) -> str:
    """Check digit to append to `payload` so the result is Luhn-valid."""
    return str((10 - _luhn_sum(payload + "0") % 10) % 10)


# --- Verhoeff (Aadhaar) ----------------------------------------------------

_V_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_V_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)
_V_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def verhoeff_valid(value: str) -> bool:
    digits = compact(value)
    if not digits.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _V_D[c][_V_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(payload: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(payload)):
        c = _V_D[c][_V_P[(i + 1) % 8][int(ch)]]
    return str(_V_INV[c])


def aadhaar_valid(value: str) -> bool:
    digits = compact(value)
    # First digit 0/1 are never issued; all-same-digit numbers are test/dummy values.
    return (
        len(digits) == 12
        and digits.isdigit()
        and digits[0] not in "01"
        and len(set(digits)) > 1
        and verhoeff_valid(digits)
    )


# --- GSTIN (India GST registration) ---------------------------------------

_B36 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_GSTIN_RE = re.compile(r"^\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
_GST_STATE_CODES = {f"{i:02d}" for i in range(1, 39)} | {"97", "99"}


def gstin_check_char(payload14: str) -> str:
    total = 0
    for i, ch in enumerate(payload14):
        prod = _B36.index(ch) * (2 if i % 2 else 1)
        total += prod // 36 + prod % 36
    return _B36[(36 - total % 36) % 36]


def gstin_valid(value: str) -> bool:
    g = compact(value)
    return (
        bool(_GSTIN_RE.match(g))
        and g[:2] in _GST_STATE_CODES
        and pan_valid(g[2:12])
        and gstin_check_char(g[:14]) == g[14]
    )


# --- PAN (India) -------------------------------------------------------------

# 4th char = holder type: Person, Company, HUF, Firm, AOP, Trust, BOI, Local authority,
# artificial Juridical person, Government.
_PAN_RE = re.compile(r"^[A-Z]{3}[PCHFATBLJG][A-Z]\d{4}[A-Z]$")


def pan_valid(value: str) -> bool:
    return bool(_PAN_RE.match(compact(value)))


# --- IBAN (ISO 13616 mod-97) ----------------------------------------------


def iban_valid(value: str) -> bool:
    s = compact(value)
    if not 15 <= len(s) <= 34 or not s[:2].isalpha() or not s[2:4].isdigit():
        return False
    rearranged = s[4:] + s[:4]
    numeric = "".join(str(_B36.index(ch)) for ch in rearranged)
    return int(numeric) % 97 == 1


# --- US SSN -------------------------------------------------------------------


def us_ssn_valid(value: str) -> bool:
    d = compact(value)
    if len(d) != 9 or not d.isdigit():
        return False
    area, group, serial = d[:3], d[3:5], d[5:]
    return (
        area not in {"000", "666"}
        and not area.startswith("9")
        and group != "00"
        and serial != "0000"
        and d not in {"123456789", "078051120"}  # well-known invalid/advertising numbers
    )


# --- Network ------------------------------------------------------------------


def ip_valid(value: str) -> bool:
    try:
        ip = ipaddress.ip_address(value)
    except ValueError:
        return False
    # Version-like strings such as 1.2.3.4 are rare as real IPs but still valid; keep them.
    return not ip.is_unspecified
