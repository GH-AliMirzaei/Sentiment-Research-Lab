import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paperlab.p12_multilingual_prompt import (
    LANGUAGES, SPLITS, LABEL_NAMES, classification_metrics,
    fewshot_indices, prefix_text, read_jsonl, sha256, verbalizer_ids)


def test_languages_and_labels():
    assert len(LANGUAGES) == 8
    assert LABEL_NAMES == ("negative", "neutral", "positive")
    assert SPLITS == ("train", "validation", "test")


def test_reproducible_balanced_fewshot():
    rows = [{"text": str(i), "label": i % 3} for i in range(180)]
    a = fewshot_indices(rows, 5, 42)
    assert a == fewshot_indices(rows, 5, 42)
    assert len(a) == len(set(a)) == 15
    assert {x: sum(rows[i]["label"] == x for i in a) for x in range(3)} == {0: 5, 1: 5, 2: 5}
    assert a != fewshot_indices(rows, 5, 43)


def test_fewshot_insufficient():
    with pytest.raises(ValueError):
        fewshot_indices([{"label": 0}], 2, 42)


def test_fewshot_bad_k():
    with pytest.raises(ValueError):
        fewshot_indices([], 0, 42)


def test_perfect_metrics():
    result = classification_metrics([0, 1, 2, 0, 1, 2], [0, 1, 2, 0, 1, 2])
    assert result["accuracy"] == 1
    assert result["macro_f1"] == 1
    assert result["samples"] == 6


def test_wrong_metrics():
    result = classification_metrics([0, 1, 2], [1, 2, 0])
    assert result["accuracy"] == 0
    assert result["macro_f1"] == 0


def test_bad_metric_inputs():
    with pytest.raises(ValueError):
        classification_metrics([], [])
    with pytest.raises(ValueError):
        classification_metrics([0], [0, 1])


def test_prompt_templates():
    assert prefix_text("hola", "standard") == "hola"
    assert prefix_text("hola", "prefix").endswith("hola")
    assert prefix_text("hola", "cloze", "<mask>").count("<mask>") == 1
    with pytest.raises(ValueError):
        prefix_text("hi", "unknown")


def test_verbalizer_distinct_ids():
    class DummyTokenizer:
        def encode(self, text, add_special_tokens=False):
            return {"bad": [31], "neutral": [32], "good": [33]}.get(text, [1, 2])
    ids = verbalizer_ids(DummyTokenizer())
    assert ids == {0: 31, 1: 32, 2: 33}


def test_verbalizer_failure():
    class DummyTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [5, 6]
    with pytest.raises(ValueError):
        verbalizer_ids(DummyTokenizer())


def test_read_jsonl(tmp_path):
    path = tmp_path / "example.jsonl"
    path.write_text('{"text":"good","label":2}\n{"text":"bad","label":0}\n', encoding="utf-8")
    assert len(read_jsonl(path)) == 2
    assert len(sha256(path)) == 64


def test_read_jsonl_normalizes_string_labels(tmp_path):
    path = tmp_path / "string_labels.jsonl"
    path.write_text(
        '{"text":"bad","label":"0"}\n'
        '{"text":"okay","label":"1"}\n'
        '{"text":"good","label":"2"}\n',
        encoding="utf-8",
    )
    assert [row["label"] for row in read_jsonl(path)] == [0, 1, 2]


@pytest.mark.parametrize("invalid", ['"3"', '"-1"', '" 0 "', 'true', 'null', '0.0'])
def test_read_jsonl_reject_other_label_types(tmp_path, invalid):
    path = tmp_path / "invalid_labels.jsonl"
    path.write_text('{"text":"hi","label":' + invalid + '}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        read_jsonl(path)


def test_read_jsonl_reject_bad_label(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"text":"hi","label":true}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        read_jsonl(path)


def test_read_jsonl_reject_empty(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text('', encoding="utf-8")
    with pytest.raises(ValueError):
        read_jsonl(path)
