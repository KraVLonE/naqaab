from hypothesis import given
from hypothesis import strategies as st

from naqaab.validators import checksums as cs

digits = st.text(alphabet="0123456789", min_size=1, max_size=30)


@given(digits)
def test_luhn_check_digit_roundtrip(payload: str) -> None:
    assert cs.luhn_valid(payload + cs.luhn_check_digit(payload))


@given(digits)
def test_verhoeff_check_digit_roundtrip(payload: str) -> None:
    assert cs.verhoeff_valid(payload + cs.verhoeff_check_digit(payload))


@given(digits, st.integers(min_value=0, max_value=29), st.integers(min_value=1, max_value=9))
def test_verhoeff_detects_single_digit_errors(payload: str, pos: int, delta: int) -> None:
    full = payload + cs.verhoeff_check_digit(payload)
    i = pos % len(full)
    bad = full[:i] + str((int(full[i]) + delta) % 10) + full[i + 1 :]
    assert not cs.verhoeff_valid(bad)


def test_verhoeff_reference_vector() -> None:
    assert cs.verhoeff_check_digit("236") == "3"
    assert cs.verhoeff_valid("2363")


def test_luhn_reference() -> None:
    assert cs.luhn_valid("4111 1111 1111 1111")
    assert cs.luhn_valid("5500-0000-0000-0004")
    assert not cs.luhn_valid("4111111111111112")


def test_aadhaar() -> None:
    assert cs.aadhaar_valid("2345 6789 0124")
    assert not cs.aadhaar_valid("2345 6789 0125")  # bad checksum
    assert not cs.aadhaar_valid("1234 5678 9012")  # cannot start with 1
    assert not cs.aadhaar_valid("234567890")  # too short


def test_gstin() -> None:
    assert cs.gstin_valid("27AAPFU0939F1ZV")
    assert not cs.gstin_valid("27AAPFU0939F1ZW")  # bad check char
    assert not cs.gstin_valid("45AAPFU0939F1ZV")  # bad state code


@given(
    st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ", min_size=5, max_size=5),
    st.text(alphabet="0123456789", min_size=4, max_size=4),
)
def test_gstin_generator_roundtrip(letters: str, nums: str) -> None:
    pan = letters[:3] + "P" + letters[4] + nums + letters[0]
    payload = "29" + pan + "1Z"
    assert cs.gstin_valid(payload + cs.gstin_check_char(payload))


def test_pan() -> None:
    assert cs.pan_valid("ABCPE1234F")
    assert not cs.pan_valid("ABCXE1234F")  # X is not a holder type
    assert not cs.pan_valid("ABCPE12345")


def test_iban() -> None:
    assert cs.iban_valid("GB82 WEST 1234 5698 7654 32")
    assert cs.iban_valid("DE89370400440532013000")
    assert not cs.iban_valid("GB82WEST12345698765433")


def test_ssn() -> None:
    assert cs.us_ssn_valid("536-22-1234")
    assert not cs.us_ssn_valid("000-22-1234")
    assert not cs.us_ssn_valid("666-22-1234")
    assert not cs.us_ssn_valid("923-22-1234")
    assert not cs.us_ssn_valid("123-45-6789")


def test_ip() -> None:
    assert cs.ip_valid("10.0.0.1")
    assert cs.ip_valid("2001:db8::1")
    assert not cs.ip_valid("0.0.0.0")
    assert not cs.ip_valid("999.1.1.1")
