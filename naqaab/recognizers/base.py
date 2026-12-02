"""Recognizer interfaces.

A recognizer returns candidate entities with a *base* score. Context boosting and
thresholding happen in the analyzer so all recognizers are treated uniformly.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Protocol

from naqaab.types import Entity


class Recognizer(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def entity_types(self) -> frozenset[str]: ...
    @property
    def context(self) -> tuple[str, ...]: ...
    @property
    def negative_context(self) -> tuple[str, ...]: ...

    def find(self, text: str) -> Iterable[Entity]: ...


# Identifiers must not be glued to other word characters: "AB12345678" inside
# "XAB12345678Y" is not a PAN. Lookarounds are used instead of \b so that
# patterns starting/ending with symbols (+91, @handle) behave correctly.
_L = r"(?<![0-9A-Za-z])"
_R = r"(?![0-9A-Za-z])"


def bounded(pattern: str) -> str:
    return f"{_L}(?:{pattern}){_R}"


@dataclass(slots=True)
class PatternRecognizer:
    """Regex recognizer with an optional validator.

    If the pattern has a named group `v`, only that group is reported (useful for
    `password: <value>` where the label itself is not PII).

    `score` applies when no validator is set, or when the validator passes.
    `invalid_score` applies when a validator fails (None = drop the match).
    """

    name: str
    entity_type: str
    pattern: str
    score: float
    validator: Callable[[str], bool] | None = None
    invalid_score: float | None = None
    context: tuple[str, ...] = ()
    negative_context: tuple[str, ...] = ()
    flags: int = 0
    _rx: re.Pattern[str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rx = re.compile(self.pattern, self.flags)

    @property
    def entity_types(self) -> frozenset[str]:
        return frozenset({self.entity_type})

    def find(self, text: str) -> Iterator[Entity]:
        for m in self._rx.finditer(text):
            start, end = m.span("v") if "v" in self._rx.groupindex else m.span()
            if start == end:
                continue
            value = text[start:end]
            score = self.score
            if self.validator is not None and not self.validator(value):
                if self.invalid_score is None:
                    continue
                score = self.invalid_score
            yield Entity(self.entity_type, start, end, score, self.name, value)
