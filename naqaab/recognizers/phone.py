"""Phone numbers via libphonenumber (validates real numbering plans, not just digit runs).

libphonenumber's matcher is slow on long text, so a cheap regex first finds digit-run
candidates and the matcher only runs on those short spans.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field

import phonenumbers

from naqaab.types import Entity
from naqaab.validators.checksums import aadhaar_valid, luhn_valid

_CANDIDATE = re.compile(r"(?<![\w+(])(?:\+|\()?\d[\d \t().\-]{5,22}\d(?!\w)")


@dataclass(slots=True)
class PhoneRecognizer:
    # Numbers without a country code are interpreted in these regions, in order.
    regions: tuple[str, ...] = ("IN", "US", "GB")
    score: float = 0.75
    name: str = "phone"
    context: tuple[str, ...] = (
        "phone",
        "mobile",
        "mob",
        "cell",
        "tel",
        "telephone",
        "contact",
        "call",
        "whatsapp",
        "fax",
        "ph",
    )
    negative_context: tuple[str, ...] = ("order", "invoice", "txn", "transaction", "ref")
    entity_types: frozenset[str] = field(default=frozenset({"PHONE_NUMBER"}))

    def find(self, text: str) -> Iterator[Entity]:
        for cand in _CANDIDATE.finditer(text):
            raw = cand.group()
            n_digits = sum(ch.isdigit() for ch in raw)
            if not 7 <= n_digits <= 17:  # E.164 max is 15, plus trunk/intl prefixes
                continue
            if aadhaar_valid(raw) or (n_digits >= 13 and luhn_valid(raw)):
                continue  # checksum-validated IDs outrank phones in the merge anyway
            base = cand.start()
            whole = self._parse_whole(raw)
            if whole:
                yield Entity("PHONE_NUMBER", base, cand.end(), self.score, self.name, raw)
                continue
            if raw.isdigit():
                continue  # an unbroken digit run that is not a number contains none
            yield from self._match_inside(raw, base)

    def _parse_whole(self, raw: str) -> bool:
        regions = (None,) if raw.startswith("+") else self.regions
        for region in regions:
            try:
                num = phonenumbers.parse(raw, region)
            except phonenumbers.NumberParseException:
                continue
            if phonenumbers.is_valid_number(num):
                return True
        return False

    def _match_inside(self, raw: str, base: int) -> Iterator[Entity]:
        seen: set[tuple[int, int]] = set()
        for region in self.regions:
            for m in phonenumbers.PhoneNumberMatcher(
                raw, region, leniency=phonenumbers.Leniency.VALID
            ):
                span = (base + m.start, base + m.end)
                if span not in seen:
                    seen.add(span)
                    yield Entity("PHONE_NUMBER", *span, self.score, self.name, m.raw_string)
