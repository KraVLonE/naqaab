"""Unified NER label set and mappings from public dataset labels.

The model focuses on what patterns cannot do well (names, organisations, addresses,
locations, free-form IDs, sensitive attributes). Structured types (email, phone) are kept
as model labels too, for redundancy: the merge step prefers checksum-validated pattern hits.
"""

from __future__ import annotations

MODEL_LABELS: tuple[str, ...] = (
    "PERSON",
    "ORGANIZATION",
    "ADDRESS",
    "LOCATION",
    "DATE_OF_BIRTH",
    "DATE",
    "EMAIL",
    "PHONE",
    "ID_NUMBER",
    "NETWORK_ID",
    "USERNAME",
    "SECRET",
    "SENSITIVE_ATTRIBUTE",
)

BIO_LABELS: tuple[str, ...] = ("O", *(f"{p}-{lab}" for lab in MODEL_LABELS for p in "BI"))
LABEL2ID = {lab: i for i, lab in enumerate(BIO_LABELS)}
ID2LABEL = dict(enumerate(BIO_LABELS))

_ID = "ID_NUMBER"
_SENS = "SENSITIVE_ATTRIBUTE"

# Source label -> model label. Labels mapped to None are treated as non-PII ("O").
SOURCE_MAP: dict[str, str | None] = {
    # people / orgs
    "first_name": "PERSON", "last_name": "PERSON", "name": "PERSON",
    "company_name": "ORGANIZATION",
    # places
    "street_address": "ADDRESS", "address": "ADDRESS", "postcode": "ADDRESS",
    "city": "LOCATION", "state": "LOCATION", "county": "LOCATION", "country": "LOCATION",
    "coordinate": "LOCATION",
    # dates
    "date_of_birth": "DATE_OF_BIRTH", "date": "DATE", "date_time": "DATE", "time": None,
    # contact
    "email": "EMAIL", "phone_number": "PHONE", "fax_number": "PHONE", "url": None,
    # identifiers
    "customer_id": _ID, "employee_id": _ID, "account_number": _ID,
    "medical_record_number": _ID, "certificate_license_number": _ID,
    "health_plan_beneficiary_number": _ID, "national_id": _ID, "tax_id": _ID,
    "unique_id": _ID, "unique_identifier": _ID, "ssn": _ID, "bank_routing_number": _ID,
    "swift_bic": _ID, "vehicle_identifier": _ID, "license_plate": _ID,
    "device_identifier": _ID, "biometric_identifier": _ID, "credit_debit_card": _ID,
    "credit_card_number": _ID, "cvv": _ID, "pin": _ID,
    # network
    "ipv4": "NETWORK_ID", "ipv6": "NETWORK_ID", "mac_address": "NETWORK_ID",
    # accounts / secrets
    "user_name": "USERNAME", "password": "SECRET", "api_key": "SECRET", "http_cookie": "SECRET",
    # special-category data (GDPR Art. 9 / DPDP sensitive)
    "race_ethnicity": _SENS, "religious_belief": _SENS, "political_view": _SENS,
    "sexuality": _SENS, "blood_type": _SENS, "gender": _SENS,
    # quasi-identifiers we do not redact by default
    "age": None, "occupation": None, "education_level": None, "employment_status": None,
    "language": None,
}  # fmt: skip
