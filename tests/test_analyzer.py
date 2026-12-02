import itertools

from hypothesis import given, settings
from hypothesis import strategies as st

from naqaab.analyzer import Analyzer, merge_overlaps
from naqaab.types import Entity

A = Analyzer()


def E(t: str, s: int, e: int, score: float) -> Entity:
    return Entity(t, s, e, score, "test", "x" * (e - s))


def test_merge_prefers_score_then_length() -> None:
    out = merge_overlaps([E("A", 0, 10, 0.6), E("B", 2, 5, 0.9), E("C", 5, 12, 0.9)])
    assert [(e.type, e.start) for e in out] == [("B", 2), ("C", 5)]
    out = merge_overlaps([E("A", 0, 10, 0.9), E("B", 2, 5, 0.9)])
    assert [e.type for e in out] == ["A"]


def test_entity_filter() -> None:
    text = "mail a@b.com call 9876543210"
    assert {e.type for e in A.analyze(text, entities=["EMAIL_ADDRESS"])} == {"EMAIL_ADDRESS"}


def test_threshold() -> None:
    text = "Pincode 560001"
    assert A.analyze(text, threshold=0.99) == []
    assert A.analyze(text)


def test_allow_list() -> None:
    text = "support@acme.com or jane@acme.com"
    ents = A.analyze(text, allow_list=["SUPPORT@acme.com"])
    assert [e.text for e in ents] == ["jane@acme.com"]


def test_deny_list_wins_and_is_case_insensitive() -> None:
    ents = A.analyze("Project Falcon launch; falcon team", deny_list=["Falcon"])
    assert [(e.type, e.text) for e in ents] == [("CUSTOM", "Falcon"), ("CUSTOM", "falcon")]


def test_context_boost_is_local() -> None:
    far = "account " + "x" * 80 + " 50100123456789"
    assert "BANK_ACCOUNT" not in {e.type for e in A.analyze(far)}


def test_offsets_slice_back_to_text() -> None:
    text = "PAN: ABCPE1234F, email z@y.io, ph +91 98765 43210"
    for e in A.analyze(text):
        assert text[e.start : e.end] == e.text


@settings(max_examples=200, deadline=None)
@given(st.text(max_size=300))
def test_never_crashes_and_spans_valid(text: str) -> None:
    ents = A.analyze(text)
    for a, b in itertools.pairwise(ents):
        assert a.end <= b.start
    for e in ents:
        assert 0 <= e.start < e.end <= len(text)
        assert 0.0 <= e.score <= 1.0


@settings(max_examples=300)
@given(
    st.lists(
        st.tuples(st.integers(0, 50), st.integers(1, 10), st.floats(0, 1, allow_nan=False)),
        max_size=40,
    )
)
def test_merge_matches_naive(spans: list[tuple[int, int, float]]) -> None:
    ents = [E(f"T{i}", s, s + n, sc) for i, (s, n, sc) in enumerate(spans)]
    naive: list[Entity] = []
    for e in sorted(ents, key=lambda e: (-e.score, -e.length, e.start)):
        if not any(e.overlaps(k) for k in naive):
            naive.append(e)
    assert merge_overlaps(ents) == sorted(naive, key=lambda e: e.start)
