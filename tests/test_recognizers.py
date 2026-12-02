"""Positive/negative cases per entity type, run through the full analyzer."""

import pytest

from naqaab.analyzer import Analyzer

A = Analyzer()
JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"


def found(text: str) -> set[tuple[str, str]]:
    return {(e.type, e.text) for e in A.analyze(text)}


def types(text: str) -> set[str]:
    return {e.type for e in A.analyze(text)}


POSITIVE = [
    (
        "Mail me at priya.k+work@mail.example.co.in today",
        "EMAIL_ADDRESS",
        "priya.k+work@mail.example.co.in",
    ),
    ("Aadhaar: 2345 6789 0124", "IN_AADHAAR", "2345 6789 0124"),
    ("UID 2345-6789-0124", "IN_AADHAAR", "2345-6789-0124"),
    ("my number 234567890124 is linked", "IN_AADHAAR", "234567890124"),
    ("PAN ABCPE1234F", "IN_PAN", "ABCPE1234F"),
    ("GSTIN: 27AAPFU0939F1ZV", "IN_GSTIN", "27AAPFU0939F1ZV"),
    ("IFSC code SBIN0001234", "IN_IFSC", "SBIN0001234"),
    ("pay to rahul.s@okhdfcbank.", "IN_UPI_ID", "rahul.s@okhdfcbank"),
    ("Voter ID: ABC1234567", "IN_VOTER_ID", "ABC1234567"),
    ("Passport No. K1234567", "IN_PASSPORT", "K1234567"),
    ("DL No: MH12 20110012345", "IN_DRIVING_LICENCE", "MH12 20110012345"),
    ("Vehicle reg no KA 05 MN 1234", "IN_VEHICLE_REG", "KA 05 MN 1234"),
    ("Pincode: 560001", "IN_PINCODE", "560001"),
    ("Account number 50100123456789", "BANK_ACCOUNT", "50100123456789"),
    ("Call +91 98765 43210", "PHONE_NUMBER", "+91 98765 43210"),
    ("mob 9876543210", "PHONE_NUMBER", "9876543210"),
    ("US office (415) 555-2671", "PHONE_NUMBER", "(415) 555-2671"),
    ("card 4111-1111-1111-1111 exp", "CREDIT_CARD", "4111-1111-1111-1111"),
    ("IBAN DE89 3704 0044 0532 0130 00", "IBAN_CODE", "DE89 3704 0044 0532 0130 00"),
    ("client ip 203.0.113.42 connected", "IP_ADDRESS", "203.0.113.42"),
    ("from 2001:db8:85a3::8a2e:370:7334", "IP_ADDRESS", "2001:db8:85a3::8a2e:370:7334"),
    ("MAC 00-1A-2B-3C-4D-5E", "MAC_ADDRESS", "00-1A-2B-3C-4D-5E"),
    ("SSN 536-22-1234", "US_SSN", "536-22-1234"),
    ("DOB: 12/03/1990", "DATE_TIME", "12/03/1990"),
    ("born on 3rd March 1990", "DATE_TIME", "3rd March 1990"),
    ("see https://example.com/users/42?ref=x.", "URL", "https://example.com/users/42?ref=x"),
    ("key AKIAIOSFODNN7EXAMPLE", "SECRET", "AKIAIOSFODNN7EXAMPLE"),
    ("token ghp_" + "a" * 36, "SECRET", "ghp_" + "a" * 36),
    ("password: hunter2!", "SECRET", "hunter2!"),
    ("auth " + JWT, "SECRET", JWT),
]


@pytest.mark.parametrize(("text", "etype", "value"), POSITIVE)
def test_positive(text: str, etype: str, value: str) -> None:
    assert (etype, value) in found(text)


NEGATIVE = [
    # Numbers that look like IDs but fail validation or lack context.
    ("Aadhaar: 2345 6789 0125", "IN_AADHAAR"),  # bad Verhoeff
    ("card 4111 1111 1111 1112", "CREDIT_CARD"),  # bad Luhn
    ("Order 4521 shipped in 2023", "PHONE_NUMBER"),
    ("Invoice total 560001 rupees", "IN_PINCODE"),  # no context
    ("Reference 50100123456789", "BANK_ACCOUNT"),  # no context
    ("Released on 12/03/1990 worldwide", "DATE_TIME"),  # date, but not personal context
    ("Version 1.2.3 released", "IP_ADDRESS"),
    ("ABC1234567 is a part code", "IN_VOTER_ID"),
    ("XABCPE1234FY", "IN_PAN"),  # embedded in a longer token
    ("SSN 000-12-3456", "US_SSN"),
    ("contact rahul@example.com", "IN_UPI_ID"),  # email, not UPI
]


@pytest.mark.parametrize(("text", "etype"), NEGATIVE)
def test_negative(text: str, etype: str) -> None:
    assert etype not in types(text)


def test_private_key_block() -> None:
    key = "-----BEGIN RSA PRIVATE KEY-----\nMIIEow\nIBAAK\n-----END RSA PRIVATE KEY-----"
    assert ("SECRET", key) in found(f"config:\n{key}\nend")


def test_email_not_also_upi_or_url() -> None:
    ents = A.analyze("rahul@example.com")
    assert [e.type for e in ents] == ["EMAIL_ADDRESS"]


def test_realistic_document() -> None:
    doc = (
        "Patient: admitted 05/01/2024. Contact 9876543210, email a.b@hospital.in. "
        "Aadhaar 2345 6789 0124. Insurance card 5500 0000 0000 0004. "
        "Ward 12, bed 4, 3 visitors allowed."
    )
    got = types(doc)
    assert {"DATE_TIME", "PHONE_NUMBER", "EMAIL_ADDRESS", "IN_AADHAAR", "CREDIT_CARD"} <= got
    assert not any(e.text in {"12", "4", "3"} for e in A.analyze(doc))


def test_luhn_valid_account_number_is_not_a_card() -> None:
    assert found("Account number 50100123456789") == {("BANK_ACCOUNT", "50100123456789")}
    assert "CREDIT_CARD" in types("Card number 50100123456789")
