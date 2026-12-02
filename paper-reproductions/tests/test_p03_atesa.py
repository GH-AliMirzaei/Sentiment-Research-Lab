"""Offline P03 tests: no dataset or pretrained-model download required."""
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import torch
from torch import nn

from src.paperlab.p03_atesa import (
    Aspect, Sentence, ATEDataset, ATSADataset, BertHeadModel,
    decode_ate_spans, dataset_summary, encode_ate_labels,
    read_mams_xml, span_scores, task_loss, ate_iob_projection,
)


class TinyTokenizer:
    """Minimal tokenizer implementing only methods used by dataset adapters."""
    def __call__(self, text, text_pair=None, truncation=True, padding="max_length",
                 max_length=16, return_offsets_mapping=False):
        words = text.split()
        offsets = []
        pos = 0
        for w in words:
            at = text.find(w, pos)
            offsets.append((at, at + len(w)))
            pos = at + len(w)
        ids = [101] + [i + 200 for i in range(len(words))] + [102]
        offset_mapping = [(0, 0)] + offsets + [(0, 0)]
        if text_pair is not None:
            parts = text_pair.split()
            ids.extend([i + 400 for i in range(len(parts))] + [102])
            offset_mapping.extend([(0, 0)] * (len(parts) + 1))
        if len(ids) > max_length:
            ids = ids[:max_length]
            offset_mapping = offset_mapping[:max_length]
        mask = [1] * len(ids)
        while len(ids) < max_length:
            ids.append(0)
            mask.append(0)
            offset_mapping.append((0, 0))
        result = {"input_ids": ids, "attention_mask": mask, "token_type_ids": [0] * max_length}
        if return_offsets_mapping:
            result["offset_mapping"] = offset_mapping
        return result


class FakeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=16)
        self.embedding = nn.Embedding(1000, 16)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


def test_xml_parser_keeps_exact_offsets_and_multiple_aspects(tmp_path):
    s = "Food was great, service was slow"
    xml = ET.Element("sentences")
    sent = ET.SubElement(xml, "sentence", id="1")
    ET.SubElement(sent, "text").text = s
    terms = ET.SubElement(sent, "aspectTerms")
    for target, polarity in [("Food", "positive"), ("service", "negative")]:
        i = s.index(target)
        ET.SubElement(terms, "aspectTerm", term=target, polarity=polarity,
                      **{"from": str(i), "to": str(i + len(target))})
    path = tmp_path / "train.xml"
    ET.ElementTree(xml).write(path, encoding="utf-8", xml_declaration=True)
    rows = read_mams_xml(path)
    assert len(rows) == 1 and len(rows[0].aspects) == 2
    assert rows[0].aspects[0].term == "Food"
    assert rows[0].aspects[1].polarity == "negative"


def test_parser_refuses_mismatched_offsets(tmp_path):
    xml = """<sentences><sentence id='1'><text>Nice food</text>
    <aspectTerms><aspectTerm term='food' from='0' to='4' polarity='positive'/>
    </aspectTerms></sentence></sentences>"""
    path = tmp_path / "test.xml"
    path.write_text(xml)
    import pytest
    with pytest.raises(ValueError, match="Invalid MAMS character offset"):
        read_mams_xml(path)


def test_ate_iob_roundtrip_and_span_metrics():
    s = "good food and bad service"
    aspects = (Aspect(5, 9, "food", "positive"), Aspect(18, 25, "service", "negative"))
    tokenizer = TinyTokenizer()
    enc = tokenizer(s, max_length=16, return_offsets_mapping=True)
    tags = encode_ate_labels(enc["offset_mapping"], aspects)
    spans = decode_ate_spans([0 if x == -100 else x for x in tags], enc["offset_mapping"])
    assert spans == [(5, 9), (18, 25)]
    assert span_scores([spans], [[(5, 9), (18, 25)]])["f1"] == 1.0
    assert span_scores([[(5, 9)]], [[(5, 9), (18, 25)]])["recall"] == 0.5


def test_datasets_do_not_mix_sentence_and_aspect_units():
    s = "great food, but rude service"
    aspects = (Aspect(6, 10, "food", "positive"), Aspect(21, 28, "service", "negative"))
    rows = [Sentence(s, aspects, "id1")]
    tok = TinyTokenizer()
    ate = ATEDataset(rows, tok, 16)
    atsa = ATSADataset(rows, tok, 16)
    assert len(ate) == 1 and len(atsa) == 2
    assert sorted(atsa[i]["labels"].item() for i in range(2)) == [0, 2]
    assert ate[0]["labels"].shape == (16,)


def test_all_three_heads_backpropagate_for_both_tasks():
    torch.manual_seed(42)
    for head in ("linear", "bilstm", "cnn_bilstm"):
        for task in ("ate", "atsa"):
            model = BertHeadModel(task=task, head=head, encoder=FakeEncoder())
            x = torch.tensor([[101, 201, 202, 102, 0, 0]], dtype=torch.long)
            mask = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.long)
            logits = model(x, mask)
            if task == "ate":
                assert logits.shape == (1, 6, 3)
                y = torch.tensor([[-100, 1, 2, 0, -100, -100]])
            else:
                assert logits.shape == (1, 3)
                y = torch.tensor([2])
            loss = task_loss(logits, y, task)
            assert torch.isfinite(loss)
            loss.backward()
            assert model.classifier.weight.grad is not None


def test_audit_preserves_splits_and_reports_overlap():
    a = Sentence("Same review", (Aspect(0, 4, "Same", "positive"),), "1")
    summary = dataset_summary({"train": [a], "val": [], "test": [a]})
    assert summary["cross_split_duplicate_sentence_audit"]["train_test_text_groups"] == 1
    assert summary["splits"]["train"]["aspect_instances"] == 1


def test_overlapping_official_style_aspects_keep_gold_and_project_only_ate(tmp_path):
    # Two valid offset-matched spans overlap, and single BIO cannot encode both.
    sentence = "tasty soup bowl"
    xml = """<sentences><sentence id='233'><text>tasty soup bowl</text>
    <aspectTerms>
      <aspectTerm term='tasty soup' from='0' to='10' polarity='positive'/>
      <aspectTerm term='soup bowl' from='6' to='15' polarity='negative'/>
    </aspectTerms></sentence></sentences>"""
    path = tmp_path / "train.xml"
    path.write_text(xml, encoding="utf-8")
    rows = read_mams_xml(path)
    assert len(rows) == 1 and len(rows[0].aspects) == 2
    assert {a.polarity for a in rows[0].aspects} == {"positive", "negative"}

    projection = ate_iob_projection(rows[0].aspects)
    assert len(projection) == 1
    assert projection[0].term == "tasty soup"  # earliest finish

    tok = TinyTokenizer()
    ate = ATEDataset(rows, tok, 16)
    atsa = ATSADataset(rows, tok, 16)
    assert len(ate) == 1
    assert len(atsa) == 2  # both annotations still trained by ATSA
    assert sorted(atsa[i]["labels"].item() for i in range(2)) == [0, 2]
    enc = tok(sentence, max_length=16, return_offsets_mapping=True)
    assert ate[0]["labels"].tolist() == encode_ate_labels(enc["offset_mapping"], projection)

    audit = dataset_summary({"train": rows, "val": [], "test": []})
    entry = audit["splits"]["train"]["ate_single_iob_overlap_audit"]
    assert entry["affected_sentences"] == 1
    assert entry["gold_aspects_not_encodable_in_one_iob_sequence"] == 1
    assert entry["example_sentence_ids_first_10"] == ["233"]
    assert len(rows[0].aspects) == 2  # original gold never mutated


def test_no_overlap_projection_keeps_all_original_ate_spans():
    original = (
        Aspect(0, 4, "food", "positive"),
        Aspect(12, 19, "service", "negative"),
    )
    assert ate_iob_projection(original) == original


def test_overlap_projection_maximizes_number_of_non_overlapping_spans():
    # Earliest finish retains [0,2], [2,4], [4,6] rather than [0,6].
    aspects = (
        Aspect(0, 6, "abcdef", "positive"),
        Aspect(0, 2, "ab", "negative"),
        Aspect(2, 4, "cd", "negative"),
        Aspect(4, 6, "ef", "neutral"),
    )
    assert [a.term for a in ate_iob_projection(aspects)] == ["ab", "cd", "ef"]
