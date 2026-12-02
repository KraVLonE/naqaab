"""Turn token-level probabilities from (possibly overlapping) windows into character spans.

Framework-free (numpy only) so the same code serves PyTorch evaluation and ONNX inference.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(slots=True)
class Window:
    offsets: npt.NDArray[np.int64]  # (n_tokens, 2) char offsets; (0, 0) for special tokens
    probs: npt.NDArray[np.float32]  # (n_tokens, n_labels) softmax probabilities


def _trim(text: str, s: int, e: int) -> tuple[int, int]:
    # SentencePiece offsets can include the leading space; trim whitespace on both sides.
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def decode(
    text: str,
    windows: Sequence[Window],
    id2label: dict[int, str],
    o_threshold: float = 0.5,
) -> list[tuple[int, int, str, float]]:
    """Return (start, end, label, score) spans.

    A token is an entity if P(O) < o_threshold, so lowering the threshold raises recall.
    When windows overlap, each token's prediction comes from the window where it sits
    furthest from an edge (most context on both sides).
    """
    o_id = next(i for i, lab in id2label.items() if lab == "O")
    best: dict[tuple[int, int], tuple[int, npt.NDArray[np.float32]]] = {}
    for w in windows:
        n = len(w.offsets)
        for i in range(n):
            s, e = int(w.offsets[i][0]), int(w.offsets[i][1])
            if s == e:
                continue
            s, e = _trim(text, s, e)
            if s == e:
                continue
            centrality = min(i, n - 1 - i)
            prev = best.get((s, e))
            if prev is None or centrality > prev[0]:
                best[(s, e)] = (centrality, w.probs[i])

    spans: list[tuple[int, int, str, float]] = []
    cur: _Open | None = None
    for (s, e), (_, p) in sorted(best.items()):
        if p[o_id] >= o_threshold:
            _flush(cur, spans)
            cur = None
            continue
        q = p.copy()
        q[o_id] = 0.0
        prefix, etype = id2label[int(q.argmax())].split("-", 1)
        score = float(1.0 - p[o_id])
        if (
            cur is not None
            and cur.label == etype
            and prefix == "I"
            and text[cur.end : s].strip(" \t") == ""
        ):
            cur.end = e
            cur.score_sum += score
            cur.n += 1
        else:
            _flush(cur, spans)
            cur = _Open(s, e, etype, score, 1)
    _flush(cur, spans)
    return spans


@dataclass(slots=True)
class _Open:
    start: int
    end: int
    label: str
    score_sum: float
    n: int


def _flush(cur: _Open | None, out: list[tuple[int, int, str, float]]) -> None:
    if cur is not None:
        out.append((cur.start, cur.end, cur.label, cur.score_sum / cur.n))
