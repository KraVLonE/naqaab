"""Built-in pattern recognizers: global identifiers, India-specific IDs, and secrets.

Scoring convention (default threshold 0.5):
  >= 0.9  checksum-validated or highly specific format
  0.5-0.85 specific format, no checksum
  < 0.5   ambiguous format; only surfaces when context words are nearby
"""

from __future__ import annotations

import re

from naqaab.recognizers.base import PatternRecognizer, bounded
from naqaab.validators import checksums as cs

_SEP = r"[ \-]?"

# --- Global ------------------------------------------------------------------------

EMAIL = PatternRecognizer(
    name="email",
    entity_type="EMAIL_ADDRESS",
    pattern=bounded(
        r"[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+(?:\.[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+)*"
        r"@(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,24}"
    ),
    score=0.95,
    context=("email", "e-mail", "mail", "contact"),
)

CREDIT_CARD = PatternRecognizer(
    name="credit_card",
    entity_type="CREDIT_CARD",
    # 13-19 digits, optionally grouped by single spaces/dashes.
    pattern=bounded(r"(?:\d[ \-]?){12,18}\d"),
    score=0.95,
    validator=lambda v: (
        13 <= len(cs.compact(v)) <= 19 and cs.luhn_valid(v) and cs.compact(v)[0] in "23456"
    ),  # Mastercard/Visa/Amex/Discover/RuPay/JCB/Diners ranges
    context=("card", "credit", "debit", "visa", "mastercard", "amex", "rupay", "cc", "cvv"),
    # ~10% of random digit runs pass Luhn; account numbers are the common collision.
    negative_context=(
        "account",
        "a/c",
        "acct",
        "acc no",
        "order",
        "invoice",
        "ref",
        "txn",
        "transaction",
        "tracking",
        "awb",
    ),
)

IBAN = PatternRecognizer(
    name="iban",
    entity_type="IBAN_CODE",
    pattern=bounded(r"[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?"),
    score=0.95,
    validator=cs.iban_valid,
    context=("iban", "bank", "account"),
)

IPV4 = PatternRecognizer(
    name="ipv4",
    entity_type="IP_ADDRESS",
    pattern=bounded(
        r"(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    ),
    score=0.7,
    validator=cs.ip_valid,
    context=("ip", "address", "host", "server", "client"),
)

IPV6 = PatternRecognizer(
    name="ipv6",
    entity_type="IP_ADDRESS",
    pattern=r"(?<![0-9A-Fa-f:])(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}(?![0-9A-Fa-f:])",
    score=0.75,
    validator=lambda v: v.count(":") >= 2 and cs.ip_valid(v) and len(v) >= 6,
    context=("ip", "ipv6", "address"),
)

MAC = PatternRecognizer(
    name="mac",
    entity_type="MAC_ADDRESS",
    pattern=bounded(r"(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}"),
    score=0.8,
    context=("mac", "device", "hardware"),
)

URL = PatternRecognizer(
    name="url",
    entity_type="URL",
    pattern=r"(?<![\w@])(?:https?://|www\.)[^\s<>\"'()\[\]]+[^\s<>\"'()\[\].,;:!?]",
    score=0.6,
)

US_SSN = PatternRecognizer(
    name="us_ssn",
    entity_type="US_SSN",
    pattern=bounded(r"\d{3}-\d{2}-\d{4}|\d{3} \d{2} \d{4}"),
    score=0.6,
    validator=cs.us_ssn_valid,
    context=("ssn", "social security", "social sec"),
)

_MONTHS = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
DATE = PatternRecognizer(
    # Dates are only PII in context (birth dates, admission dates...), so base score is low.
    name="date",
    entity_type="DATE_TIME",
    pattern=bounded(
        r"(?:0?[1-9]|[12]\d|3[01])[/\-.](?:0?[1-9]|1[0-2])[/\-.](?:19|20)\d{2}"
        r"|(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])"
        rf"|(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\s+{_MONTHS},?\s+(?:19|20)\d{{2}}"
        rf"|{_MONTHS}\s+(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?,?\s+(?:19|20)\d{{2}}"
    ),
    score=0.3,
    flags=re.IGNORECASE,
    context=(
        "dob",
        "d.o.b",
        "birth",
        "born",
        "birthday",
        "date of birth",
        "age",
        "admitted",
        "discharged",
    ),
)

# --- India -------------------------------------------------------------------------

IN_AADHAAR = PatternRecognizer(
    name="in_aadhaar",
    entity_type="IN_AADHAAR",
    pattern=bounded(r"[2-9]\d{3}" + _SEP + r"\d{4}" + _SEP + r"\d{4}"),
    score=0.95,
    validator=cs.aadhaar_valid,
    context=("aadhaar", "aadhar", "adhaar", "uidai", "uid", "आधार"),
)

IN_PAN = PatternRecognizer(
    name="in_pan",
    entity_type="IN_PAN",
    pattern=bounded(r"[A-Z]{3}[PCHFATBLJG][A-Z]\d{4}[A-Z]"),
    score=0.85,
    context=("pan", "permanent account", "income tax", "it dept"),
)

IN_GSTIN = PatternRecognizer(
    name="in_gstin",
    entity_type="IN_GSTIN",
    pattern=bounded(r"\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]"),
    score=0.95,
    validator=cs.gstin_valid,
    invalid_score=0.4,  # typo'd GSTINs are still likely GSTINs when labelled
    context=("gstin", "gst", "gst no", "gst number", "tax"),
)

IN_IFSC = PatternRecognizer(
    # IFSC identifies a bank branch, not a person; it is quasi-identifying next to an account no.
    name="in_ifsc",
    entity_type="IN_IFSC",
    pattern=bounded(r"[A-Z]{4}0[A-Z0-9]{6}"),
    score=0.7,
    context=("ifsc", "branch", "bank", "neft", "rtgs"),
)

IN_UPI = PatternRecognizer(
    # handle@psp, where the PSP suffix has no dot (that would make it an email).
    name="in_upi",
    entity_type="IN_UPI_ID",
    pattern=r"(?<![\w.\-@])[A-Za-z0-9][A-Za-z0-9.\-_]{1,255}@[A-Za-z][A-Za-z0-9]{1,63}(?![\w@\-]|\.[A-Za-z0-9])",
    score=0.8,
    context=("upi", "vpa", "gpay", "phonepe", "paytm", "bhim", "pay"),
)

IN_VOTER_ID = PatternRecognizer(
    name="in_voter_id",
    entity_type="IN_VOTER_ID",
    pattern=bounded(r"[A-Z]{3}\d{7}"),
    score=0.45,
    context=("voter", "epic", "election", "electoral"),
)

IN_PASSPORT = PatternRecognizer(
    name="in_passport",
    entity_type="IN_PASSPORT",
    pattern=bounded(r"[A-PR-WY][1-9]\d{6}"),
    score=0.35,
    context=("passport", "passport no", "travel document"),
)

IN_DRIVING_LICENCE = PatternRecognizer(
    # SS RR YYYY NNNNNNN, e.g. MH12 20110012345
    name="in_driving_licence",
    entity_type="IN_DRIVING_LICENCE",
    pattern=bounded(r"[A-Z]{2}[ \-]?\d{2}[ \-]?(?:19|20)\d{2}[ \-]?\d{7}"),
    score=0.75,
    context=("driving", "licence", "license", "dl", "dl no"),
)

IN_VEHICLE_REG = PatternRecognizer(
    name="in_vehicle_reg",
    entity_type="IN_VEHICLE_REG",
    pattern=bounded(r"[A-Z]{2}[ \-]?\d{1,2}[ \-]?[A-Z]{1,3}[ \-]?\d{4}"),
    score=0.45,
    context=("vehicle", "registration", "reg no", "car", "bike", "rc"),
)

IN_PINCODE = PatternRecognizer(
    name="in_pincode",
    entity_type="IN_PINCODE",
    pattern=bounded(r"[1-9]\d{2} ?\d{3}"),
    score=0.1,
    context=("pin", "pincode", "pin code", "postal", "zip"),
)

BANK_ACCOUNT = PatternRecognizer(
    # Indian accounts are 9-18 digits with no checksum: needs context to surface.
    name="bank_account",
    entity_type="BANK_ACCOUNT",
    pattern=bounded(r"\d{9,18}"),
    score=0.15,
    context=(
        "account",
        "a/c",
        "acct",
        "acc no",
        "account no",
        "account number",
        "savings",
        "current account",
    ),
)

# --- Secrets -------------------------------------------------------------------------

_SECRETS: tuple[tuple[str, str], ...] = (
    ("aws_access_key", r"(?:AKIA|ASIA)[0-9A-Z]{16}"),
    ("github_token", r"gh[pousr]_[A-Za-z0-9]{36,255}|github_pat_[A-Za-z0-9_]{60,255}"),
    ("anthropic_key", r"sk-ant-[A-Za-z0-9_\-]{20,}"),
    ("openai_key", r"sk-(?:proj-|svcacct-)?[A-Za-z0-9_\-]{20,}"),
    ("google_api_key", r"AIza[0-9A-Za-z_\-]{35}"),
    ("slack_token", r"xox[abposr]-[A-Za-z0-9\-]{10,}"),
    ("stripe_key", r"(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}"),
    ("jwt", r"eyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),
)

SECRET_RECOGNIZERS = [
    PatternRecognizer(name=n, entity_type="SECRET", pattern=bounded(p), score=0.95)
    for n, p in _SECRETS
]

PRIVATE_KEY = PatternRecognizer(
    name="private_key",
    entity_type="SECRET",
    pattern=r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----[\s\S]+?-----END (?:[A-Z]+ )?PRIVATE KEY-----",
    score=1.0,
)

PASSWORD_ASSIGNMENT = PatternRecognizer(
    # Reports only the value: `password: hunter2` -> "hunter2".
    name="password_assignment",
    entity_type="SECRET",
    pattern=r"(?i:\b(?:password|passwd|pwd|pass|secret|api[_\- ]?key|token)\b)\s*[:=]\s*"
    r"[\"']?(?P<v>[^\s\"',;]{4,})",
    score=0.85,
)


DEFAULT_PATTERN_RECOGNIZERS: list[PatternRecognizer] = [
    EMAIL,
    CREDIT_CARD,
    IBAN,
    IPV4,
    IPV6,
    MAC,
    URL,
    US_SSN,
    DATE,
    IN_AADHAAR,
    IN_PAN,
    IN_GSTIN,
    IN_IFSC,
    IN_UPI,
    IN_VOTER_ID,
    IN_PASSPORT,
    IN_DRIVING_LICENCE,
    IN_VEHICLE_REG,
    IN_PINCODE,
    BANK_ACCOUNT,
    *SECRET_RECOGNIZERS,
    PRIVATE_KEY,
    PASSWORD_ASSIGNMENT,
]
