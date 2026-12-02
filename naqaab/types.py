"""Core data types shared across the detection pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Entity:
    """A detected PII span. `start`/`end` are character offsets into the analyzed text."""

    type: str
    start: int
    end: int
    score: float
    source: str  # recognizer name, e.g. "in_aadhaar", "ner", "deny_list"
    text: str = field(repr=False)

    @property
    def length(self) -> int:
        return self.end - self.start

    def overlaps(self, other: Entity) -> bool:
        return self.start < other.end and other.start < self.end
