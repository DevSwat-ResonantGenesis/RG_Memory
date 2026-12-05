"""Keyword anchors must be specific (names, importance markers), never sentence-initial common words."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "hash_sphere_mod", Path(__file__).resolve().parents[1] / "app" / "services" / "hash_sphere.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
hasher = _mod.ResonanceHasher()


def test_sentence_starts_are_not_anchors():
    for text in ["My sister lives in Lisbon.", "The report is due in December.", "We adopted a puppy named Biscuit."]:
        anchors = hasher.extract_anchors(text, max_anchors=3)
        assert not {"my", "the", "we"} & set(anchors), anchors


def test_names_come_first_and_order_is_stable():
    text = "It is important to remember that Sarah moved to Lisbon."
    first = hasher.extract_anchors(text, max_anchors=3)
    assert first[:2] == ["sarah", "lisbon"]
    assert "important" in first
    assert all(hasher.extract_anchors(text, max_anchors=3) == first for _ in range(5))
