"""Build unified JSONL train/val/test sets from public PII datasets + Indian synthetic data.

Output rows: {"id", "text", "spans": [[start, end, label], ...], "source"}

Sources (permissive licences only):
  nvidia/Nemotron-PII (CC-BY-4.0), gretelai/gretel-pii-masking-en-v1 (Apache-2.0)

Usage: python -m naqaab.training.prepare --out data/ [--max-per-source N]
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from naqaab.training import synth_india
from naqaab.training.labels import SOURCE_MAP

Doc = dict[str, Any]


def _parquet(repo: str, split: str) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo, f"default/{split}/0000.parquet", repo_type="dataset", revision="refs/convert/parquet"
    )
    rows: list[dict[str, Any]] = pq.read_table(path).to_pylist()
    return rows


def _resolve(spans: Iterable[tuple[int, int, str]]) -> list[list[Any]]:
    """Drop overlapping gold spans, keeping the longer one."""
    kept: list[tuple[int, int, str]] = []
    for s in sorted(spans, key=lambda x: (x[0] - x[1], x[0])):
        if not any(s[0] < k[1] and k[0] < s[1] for k in kept):
            kept.append(s)
    return [list(s) for s in sorted(kept)]


def nemotron(split: str) -> Iterator[Doc]:
    for row in _parquet("nvidia/Nemotron-PII", split):
        text = row["text"]
        spans = []
        for sp in ast.literal_eval(row["spans"]):
            label = SOURCE_MAP.get(sp["label"])
            s, e = int(sp["start"]), int(sp["end"])
            if label and text[s:e] == sp["text"]:
                spans.append((s, e, label))
        yield {"id": f"nemo-{row['uid']}", "text": text, "spans": _resolve(spans),
               "source": f"nemotron_{row['locale']}"}  # fmt: skip


def gretel(split: str) -> Iterator[Doc]:
    # Gretel lists entity strings without offsets: label every bounded occurrence.
    for row in _parquet("gretelai/gretel-pii-masking-en-v1", split):
        text = row["text"]
        spans = []
        for ent in ast.literal_eval(row["entities"]):
            label = next((SOURCE_MAP[t] for t in ent["types"] if SOURCE_MAP.get(t)), None)
            value = str(ent["entity"]).strip()
            if not label or len(value) < 2:
                continue
            for m in re.finditer(rf"(?<!\w){re.escape(value)}(?!\w)", text):
                spans.append((m.start(), m.end(), label))
        yield {"id": f"gretel-{row['uid']}", "text": text, "spans": _resolve(spans),
               "source": "gretel"}  # fmt: skip


def _take(it: Iterable[Doc], n: int | None) -> list[Doc]:
    out = []
    for i, d in enumerate(it):
        if n is not None and i >= n:
            break
        out.append(d)
    return out


def _write(path: Path, docs: Iterable[Doc]) -> int:
    n = 0
    with path.open("w") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-per-source", type=int, default=None, help="cap for quick runs")
    ap.add_argument("--india-train", type=int, default=25000)
    ap.add_argument("--test-size", type=int, default=3000)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cap = a.max_per_source
    r = random.Random(13)

    nemo = _take(nemotron("train"), cap)
    r.shuffle(nemo)
    n_val = min(3000, len(nemo) // 10)
    nemo_val, nemo_train = nemo[:n_val], nemo[n_val:]
    gret_train = _take(gretel("train"), cap)
    gret_val = _take(gretel("validation"), 2000)
    india_train = list(synth_india.generate(a.india_train, "train"))
    india_val = list(synth_india.generate(1000, "train", seed=99))

    train = nemo_train + gret_train + india_train
    r.shuffle(train)
    counts = {
        "train": _write(a.out / "train.jsonl", train),
        "val": _write(a.out / "val.jsonl", nemo_val + gret_val + india_val),
        "test_nemotron": _write(a.out / "test_nemotron.jsonl",
                                _take(nemotron("test"), a.test_size)),
        "test_gretel": _write(a.out / "test_gretel.jsonl", _take(gretel("test"), a.test_size)),
        "test_india": _write(a.out / "test_india.jsonl",
                             synth_india.generate(a.test_size, "test")),
    }  # fmt: skip
    labels = Counter(s[2] for d in train for s in d["spans"])
    print(json.dumps({"counts": counts, "train_labels": dict(labels.most_common())}, indent=1))


if __name__ == "__main__":
    main()
