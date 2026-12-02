"""Analyzer: runs recognizers, then context boosting, user lists, threshold and overlap merge."""

from __future__ import annotations

import bisect
import re
from collections.abc import Iterable, Sequence
from dataclasses import replace

from naqaab.recognizers.base import Recognizer
from naqaab.recognizers.patterns import DEFAULT_PATTERN_RECOGNIZERS
from naqaab.recognizers.phone import PhoneRecognizer
from naqaab.types import Entity

CONTEXT_WINDOW = 48  # chars before the match searched for context words
CONTEXT_BOOST = 0.4
NEGATIVE_CONTEXT_PENALTY = 0.5
DEFAULT_THRESHOLD = 0.5


def default_recognizers() -> list[Recognizer]:
    return [*DEFAULT_PATTERN_RECOGNIZERS, PhoneRecognizer()]


def _context_regex(words: Sequence[str]) -> re.Pattern[str] | None:
    if not words:
        return None
    alts = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    return re.compile(rf"(?<![^\W_])(?:{alts})(?![^\W_])", re.IGNORECASE)


def merge_overlaps(entities: Iterable[Entity]) -> list[Entity]:
    """Keep a non-overlapping set, preferring higher score, then longer span."""
    # Kept spans are disjoint, so sorted starts imply sorted ends: one bisect finds the
    # only candidates that could overlap (the neighbours on each side). O(n log n).
    starts: list[int] = []
    kept: list[Entity] = []
    for e in sorted(entities, key=lambda e: (-e.score, -e.length, e.start)):
        i = bisect.bisect_left(starts, e.start)
        if i > 0 and kept[i - 1].end > e.start:
            continue
        if i < len(kept) and kept[i].start < e.end:
            continue
        starts.insert(i, e.start)
        kept.insert(i, e)
    return kept


class Analyzer:
    def __init__(
        self,
        recognizers: Sequence[Recognizer] | None = None,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        self.recognizers = list(recognizers) if recognizers is not None else default_recognizers()
        self.threshold = threshold
        self._ctx = {r.name: _context_regex(r.context) for r in self.recognizers}
        self._neg = {r.name: _context_regex(r.negative_context) for r in self.recognizers}

    @property
    def supported_entities(self) -> list[str]:
        return sorted({t for r in self.recognizers for t in r.entity_types} | {"CUSTOM"})

    def _boost(self, text: str, e: Entity) -> Entity:
        window = text[max(0, e.start - CONTEXT_WINDOW) : e.start]
        score = e.score
        pos, neg = self._ctx.get(e.source), self._neg.get(e.source)
        if pos is not None and pos.search(window):
            score += CONTEXT_BOOST
        if neg is not None and neg.search(window):
            score -= NEGATIVE_CONTEXT_PENALTY
        score = min(1.0, max(0.0, score))
        return e if score == e.score else replace(e, score=score)

    def analyze(
        self,
        text: str,
        entities: Iterable[str] | None = None,
        threshold: float | None = None,
        allow_list: Iterable[str] = (),
        deny_list: Iterable[str] = (),
    ) -> list[Entity]:
        wanted = set(entities) if entities is not None else None
        thr = self.threshold if threshold is None else threshold
        allowed = {a.casefold() for a in allow_list if a}

        found: list[Entity] = []
        for r in self.recognizers:
            if wanted is not None and not (r.entity_types & wanted):
                continue
            for e in r.find(text):
                if wanted is not None and e.type not in wanted:
                    continue
                e = self._boost(text, e)
                if e.score >= thr and e.text.casefold() not in allowed:
                    found.append(e)

        for term in {d for d in deny_list if d}:
            for m in re.finditer(re.escape(term), text, re.IGNORECASE):
                found.append(Entity("CUSTOM", m.start(), m.end(), 1.0, "deny_list", m.group()))

        return merge_overlaps(found)
