"""Span-level evaluation metrics.

- strict: same (start, end, label)
- overlap: same label and overlapping chars (boundary disagreements are common and mostly
  harmless for redaction, e.g. "Mr. Rahul Sharma" vs "Rahul Sharma")
- char_recall: fraction of gold PII characters covered by *any* prediction, regardless of
  label. This is the privacy-relevant number: an uncovered character is leaked data.
- char_precision: fraction of predicted characters that are gold PII (over-redaction cost).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

Span = tuple[int, int, str]


@dataclass
class PRF:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def as_dict(self) -> dict[str, float | int]:
        return {"precision": round(self.precision, 4), "recall": round(self.recall, 4),
                "f1": round(self.f1, 4), "support": self.tp + self.fn}  # fmt: skip


@dataclass
class Report:
    strict: dict[str, PRF] = field(default_factory=lambda: defaultdict(PRF))
    overlap: dict[str, PRF] = field(default_factory=lambda: defaultdict(PRF))
    gold_chars: int = 0
    covered_chars: int = 0
    pred_chars: int = 0
    correct_pred_chars: int = 0
    docs: int = 0

    @staticmethod
    def _micro(d: dict[str, PRF]) -> PRF:
        return PRF(sum(v.tp for v in d.values()), sum(v.fp for v in d.values()),
                   sum(v.fn for v in d.values()))  # fmt: skip

    def as_dict(self) -> dict[str, object]:
        return {
            "docs": self.docs,
            "char_recall": round(self.covered_chars / self.gold_chars, 4) if self.gold_chars else 0,
            "char_precision": round(self.correct_pred_chars / self.pred_chars, 4)
            if self.pred_chars
            else 0,
            "strict_micro": self._micro(self.strict).as_dict(),
            "overlap_micro": self._micro(self.overlap).as_dict(),
            "overlap_per_label": {k: v.as_dict() for k, v in sorted(self.overlap.items())},
        }


def _char_mask(spans: Iterable[Span], n: int) -> bytearray:
    m = bytearray(n)
    for s, e, _ in spans:
        m[max(0, s) : min(n, e)] = b"\x01" * (min(n, e) - max(0, s))
    return m


def update(report: Report, text_len: int, gold: Sequence[Span], pred: Sequence[Span]) -> None:
    report.docs += 1
    gset, pset = set(gold), set(pred)
    for g in gset:
        report.strict[g[2]].tp += g in pset
        report.strict[g[2]].fn += g not in pset
    for p in pset - gset:
        report.strict[p[2]].fp += 1

    matched_pred: set[Span] = set()
    for g in gset:
        hit = next((p for p in pset if p[2] == g[2] and p[0] < g[1] and g[0] < p[1]), None)
        if hit is None:
            report.overlap[g[2]].fn += 1
        else:
            report.overlap[g[2]].tp += 1
            matched_pred.add(hit)
    for p in pset:
        if p not in matched_pred and not any(
            p[2] == g[2] and p[0] < g[1] and g[0] < p[1] for g in gset
        ):
            report.overlap[p[2]].fp += 1

    gm, pm = _char_mask(gold, text_len), _char_mask(pred, text_len)
    both = sum(a & b for a, b in zip(gm, pm, strict=True))
    report.gold_chars += sum(gm)
    report.pred_chars += sum(pm)
    report.covered_chars += both
    report.correct_pred_chars += both
