"""Fine-tune a token-classification model for PII NER and evaluate it on held-out test sets.

Usage:
  python -m naqaab.training.train --data data/ --out runs/deberta-small \
      --model microsoft/deberta-v3-small --epochs 3
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
)

from naqaab import evaluation
from naqaab.ner.decode import Window, decode
from naqaab.training.labels import BIO_LABELS, ID2LABEL, LABEL2ID

IGNORE = -100


def read_jsonl(path: Path, limit: int | None = None) -> Iterator[dict[str, Any]]:
    with path.open() as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                return
            yield json.loads(line)


def _trimmed(text: str, s: int, e: int) -> tuple[int, int]:
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def encode_doc(
    doc: dict[str, Any], tok: PreTrainedTokenizerFast, max_len: int, stride: int
) -> list[dict[str, list[int]]]:
    """Tokenize into overlapping windows with BIO labels aligned to sub-word tokens.

    A token is B-X if it contains the span's first character, I-X if it lies inside the
    span, else O. This is window-independent, so spans crossing a window edge stay correct.
    """
    text: str = doc["text"]
    owner = np.full(len(text), -1, dtype=np.int32)
    for k, (s, e, _) in enumerate(doc["spans"]):
        owner[s:e] = k
    enc = tok(
        text,
        truncation=True,
        max_length=max_len,
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
    )
    out = []
    for w in range(len(enc["input_ids"])):
        labels = []
        for s, e in enc["offset_mapping"][w]:
            if s == e:
                labels.append(IGNORE)
                continue
            s, e = _trimmed(text, s, e)
            k = int(owner[s]) if s < e else -1
            if k < 0:
                labels.append(LABEL2ID["O"])
                continue
            span_start, _, lab = doc["spans"][k]
            prefix = "B" if s <= span_start else "I"
            labels.append(LABEL2ID[f"{prefix}-{lab}"])
        out.append({"input_ids": enc["input_ids"][w], "attention_mask": enc["attention_mask"][w],
                    "labels": labels})  # fmt: skip
    return out


def build(path: Path, tok: PreTrainedTokenizerFast, args: argparse.Namespace,
          limit: int | None = None) -> list[dict[str, list[int]]]:  # fmt: skip
    feats: list[dict[str, list[int]]] = []
    for d in read_jsonl(path, limit):
        feats.extend(encode_doc(d, tok, args.max_len, args.stride))
    return feats


def seqeval_metrics(eval_pred: Any) -> dict[str, float]:
    from seqeval.metrics import f1_score, precision_score, recall_score

    logits, labels = eval_pred
    preds = logits.argmax(-1)
    y_true, y_pred = [], []
    for p_row, l_row in zip(preds, labels, strict=True):
        keep = l_row != IGNORE
        y_true.append([ID2LABEL[int(x)] for x in l_row[keep]])
        y_pred.append([ID2LABEL[int(x)] for x in p_row[keep]])
    return {"precision": precision_score(y_true, y_pred), "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred)}  # fmt: skip


@torch.no_grad()
def predict_spans(
    model: Any, tok: PreTrainedTokenizerFast, text: str, args: argparse.Namespace,
    thresholds: tuple[float, ...],
) -> dict[float, list[tuple[int, int, str, float]]]:  # fmt: skip
    enc = tok(text, truncation=True, max_length=args.max_len, stride=args.stride,
              return_overflowing_tokens=True, return_offsets_mapping=True, padding=True,
              return_tensors="pt")  # fmt: skip
    offsets = enc.pop("offset_mapping").numpy()
    enc.pop("overflow_to_sample_mapping", None)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    probs = torch.softmax(model(**enc).logits.float(), -1).cpu().numpy()
    mask = enc["attention_mask"].cpu().numpy().astype(bool)
    windows = [Window(offsets[i][mask[i]], probs[i][mask[i]]) for i in range(len(offsets))]
    return {t: decode(text, windows, ID2LABEL, o_threshold=t) for t in thresholds}


def evaluate_file(model: Any, tok: PreTrainedTokenizerFast, path: Path,
                  args: argparse.Namespace) -> dict[str, Any]:  # fmt: skip
    thresholds = (0.5, 0.7, 0.85)
    reports = {t: evaluation.Report() for t in thresholds}
    t0 = time.perf_counter()
    chars = 0
    for d in read_jsonl(path, args.max_test):
        gold = [tuple(s) for s in d["spans"]]
        chars += len(d["text"])
        for t, spans in predict_spans(model, tok, d["text"], args, thresholds).items():
            evaluation.update(reports[t], len(d["text"]), gold, [s[:3] for s in spans])
    secs = time.perf_counter() - t0
    return {"ms_per_kb": round(1000 * secs / max(chars / 1024, 1e-9), 2),
            **{f"o_threshold_{t}": r.as_dict() for t, r in reports.items()}}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="microsoft/deberta-v3-small")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--max-train", type=int, default=None, help="cap docs (smoke tests)")
    ap.add_argument("--max-val", type=int, default=None)
    ap.add_argument("--max-test", type=int, default=None)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    assert tok.is_fast, "offset mapping needs a fast tokenizer"
    t0 = time.time()
    train = build(args.data / "train.jsonl", tok, args, args.max_train)
    val = build(args.data / "val.jsonl", tok, args, args.max_val)
    print(f"windows: train={len(train)} val={len(val)} ({time.time() - t0:.0f}s)", flush=True)

    model = AutoModelForTokenClassification.from_pretrained(
        args.model, num_labels=len(BIO_LABELS), id2label=ID2LABEL, label2id=LABEL2ID
    )
    cuda = torch.cuda.is_available()
    targs = TrainingArguments(
        output_dir=str(args.out / "checkpoints"),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.bs,
        per_device_eval_batch_size=args.bs * 2,
        gradient_accumulation_steps=args.grad_accum,
        warmup_ratio=0.06,
        weight_decay=0.01,
        lr_scheduler_type="linear",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        group_by_length=True,
        fp16=cuda,
        dataloader_num_workers=args.workers,
        logging_steps=200,
        report_to="none",
        seed=13,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train,
        eval_dataset=val,
        data_collator=DataCollatorForTokenClassification(tok, pad_to_multiple_of=8),
        compute_metrics=seqeval_metrics,
    )
    trainer.train()
    val_metrics = trainer.evaluate()

    final = args.out / "model"
    trainer.save_model(str(final))
    tok.save_pretrained(str(final))

    model = trainer.model.eval()
    results: dict[str, Any] = {"base_model": args.model, "val_token_level": val_metrics,
                               "train_windows": len(train), "args": {k: str(v) for k, v in
                               vars(args).items()}}  # fmt: skip
    for test in sorted(args.data.glob("test_*.jsonl")):
        print(f"evaluating {test.name} ...", flush=True)
        results[test.stem] = evaluate_file(model, tok, test, args)
        r = results[test.stem]["o_threshold_0.5"]
        print(f"  char_recall={r['char_recall']} overlap_f1={r['overlap_micro']['f1']}", flush=True)
    (args.out / "metrics.json").write_text(json.dumps(results, indent=1))
    print(json.dumps({k: v for k, v in results.items() if k.startswith("test_")}, indent=1)[:6000])


if __name__ == "__main__":
    main()
