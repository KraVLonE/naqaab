import itertools

import numpy as np

from naqaab import evaluation
from naqaab.ner.decode import Window, decode
from naqaab.training import synth_india
from naqaab.training.labels import BIO_LABELS, ID2LABEL, LABEL2ID, SOURCE_MAP
from naqaab.validators.checksums import aadhaar_valid, gstin_valid, luhn_valid


def _probs(labels: list[str], conf: float = 0.9) -> np.ndarray:
    p = np.full((len(labels), len(BIO_LABELS)), (1 - conf) / (len(BIO_LABELS) - 1), np.float32)
    for i, lab in enumerate(labels):
        p[i, LABEL2ID[lab]] = conf
    return p


def test_decode_merges_bio_and_trims_spaces() -> None:
    text = "Hi Rahul Sharma from Pune"
    # SentencePiece-style offsets that include the leading space
    offs = np.array([[0, 0], [0, 2], [2, 8], [8, 15], [15, 20], [20, 25], [0, 0]])
    labs = ["O", "O", "B-PERSON", "I-PERSON", "O", "B-LOCATION", "O"]
    spans = decode(text, [Window(offs, _probs(labs))], ID2LABEL)
    assert [(text[s:e], t) for s, e, t, _ in spans] == [
        ("Rahul Sharma", "PERSON"),
        ("Pune", "LOCATION"),
    ]


def test_decode_threshold_raises_recall() -> None:
    text = "call Rahul"
    offs = np.array([[0, 4], [4, 10]])
    p = _probs(["O", "O"])
    p[1] = 0.0
    p[1, LABEL2ID["O"]] = 0.6
    p[1, LABEL2ID["B-PERSON"]] = 0.4
    assert decode(text, [Window(offs, p)], ID2LABEL, o_threshold=0.5) == []
    got = decode(text, [Window(offs, p)], ID2LABEL, o_threshold=0.7)
    assert [(text[s:e], t) for s, e, t, _ in got] == [("Rahul", "PERSON")]


def test_decode_overlapping_windows_prefers_central_token() -> None:
    text = "a b c d"
    w1 = Window(np.array([[0, 1], [1, 3], [3, 5]]), _probs(["O", "O", "O"]))  # 'c' at edge
    w2 = Window(np.array([[1, 3], [3, 5], [5, 7]]), _probs(["O", "B-PERSON", "O"]))  # central
    got = decode(text, [w1, w2], ID2LABEL)
    assert [(text[s:e], t) for s, e, t, _ in got] == [("c", "PERSON")]


def test_evaluation_metrics() -> None:
    r = evaluation.Report()
    text_len = 30
    gold = [(0, 10, "PERSON"), (15, 20, "PHONE")]
    pred = [(0, 8, "PERSON"), (22, 25, "EMAIL")]
    evaluation.update(r, text_len, gold, pred)
    d = r.as_dict()
    assert d["strict_micro"]["recall"] == 0.0
    assert d["overlap_micro"]["recall"] == 0.5
    assert d["char_recall"] == round(8 / 15, 4)
    assert d["char_precision"] == round(8 / 11, 4)


def test_label_map_targets_are_model_labels() -> None:
    valid = {lab.split("-", 1)[-1] for lab in BIO_LABELS}
    assert all(v is None or v in valid for v in SOURCE_MAP.values())


def test_synthetic_docs_are_consistent() -> None:
    valid = set(SOURCE_MAP.values()) | set(synth_india.SLOT_LABEL.values())
    for doc in synth_india.generate(500, "train"):
        text, spans = doc["text"], doc["spans"]
        assert isinstance(text, str) and isinstance(spans, list)
        for s, e, lab in spans:
            assert text[s:e].strip() == text[s:e] != ""
            assert lab in valid
        for a, b in itertools.pairwise(spans):
            assert a[1] <= b[0]


def test_synthetic_ids_are_checksum_valid() -> None:
    import random

    r = random.Random(0)
    for _ in range(200):
        assert aadhaar_valid(synth_india.aadhaar(r))
        assert gstin_valid(synth_india.gstin(r))
        assert luhn_valid(synth_india.card(r))


def test_train_and_test_templates_are_disjoint() -> None:
    assert not set(synth_india.TRAIN_TEMPLATES) & set(synth_india.TEST_TEMPLATES)
