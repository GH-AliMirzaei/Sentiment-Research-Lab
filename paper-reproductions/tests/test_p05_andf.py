"""Offline tests: no checkpoint download or network required."""
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from paperlab.p05_andf import GatedFusion, compute_scores, index_images, load_tsv, overlap_audit


def sample_files(tmp_path):
    folder = tmp_path / 'images'
    folder.mkdir()
    Image.new('RGB', (20, 20), (13, 30, 45)).save(folder / '100.jpg')
    data = tmp_path / 'train.tsv'
    data.write_text('#1 Label\t#2 ImageID\t#3 String\t#3 String.1\n2\t100.jpg\tI love $T$\tcoffee\n', encoding='utf-8')
    return data, folder


def test_tsv_parser_with_placeholder(tmp_path):
    data, folder = sample_files(tmp_path)
    examples, audit = load_tsv(data, index_images(folder))
    assert examples[0].text == 'I love coffee'
    assert examples[0].label == 2 and audit['missing_images'] == 0


def test_no_header_tsv(tmp_path):
    data, folder = sample_files(tmp_path)
    data.write_text('0\t0\t100.jpg\t$T$ is bad\tcoffee\n', encoding='utf-8')
    examples, _ = load_tsv(data, index_images(folder))
    assert examples[0].label == 0 and examples[0].text == 'coffee is bad'


def test_missing_images_fail_closed(tmp_path):
    data, folder = sample_files(tmp_path)
    data.write_text('#1 Label\t#2 ImageID\t#3 String\t#3 String.1\n2\t404.jpg\tLove $T$\tcoffee\n', encoding='utf-8')
    with pytest.raises(FileNotFoundError):
        load_tsv(data, index_images(folder))


def test_multimodal_gradient_and_forward():
    model = GatedFusion(16, 8, hidden=32, dropout=0)
    text = torch.randn(4, 16)
    aspect = torch.randn(4, 16)
    image = torch.randn(4, 8)
    output = model(text, aspect, image)
    assert output.shape == (4, 3)
    torch.nn.functional.cross_entropy(output, torch.tensor([0, 1, 2, 1])).backward()
    assert model.gate.weight.grad is not None


def test_vision_changes_prediction():
    torch.manual_seed(42)
    model = GatedFusion(16, 8, hidden=32, dropout=0).eval()
    a, b = torch.randn(4, 16), torch.randn(4, 16)
    with torch.no_grad():
        x = model(a, b, torch.randn(4, 8))
        y = model(a, b, torch.randn(4, 8) + 7)
    assert not torch.allclose(x, y)


def test_metrics_classwise_and_macro():
    m = compute_scores([0, 1, 2], [0, 0, 2])
    assert m['samples'] == 3 and m['accuracy'] == pytest.approx(2/3)
    assert len(m['confusion_matrix']) == 3


def test_duplicate_audit(tmp_path):
    data, folder = sample_files(tmp_path)
    ex, _ = load_tsv(data, index_images(folder))
    a = overlap_audit({'train': ex, 'val': ex, 'test': ex})
    assert all(v == 1 for v in a.values())


def test_original_source_train_header_five_columns(tmp_path):
    images = tmp_path / 'imgs'
    images.mkdir()
    Image.new('RGB', (12, 12)).save(images / '1860693.jpg')
    tsv = tmp_path / 'train.tsv'
    tsv.write_text('index\t#1 Label\t#2 ImageID\t#3 String\t#3 String\n'
                   '1\t2\t1860693.jpg\tRT @ ltsChuckBass : $T$ is everything # MCM\tChuck Bass\n',
                   encoding='utf-8')
    examples, audit = load_tsv(tsv, index_images(images))
    assert audit['source_rows'] == 1
    assert examples[0].image_id == '1860693.jpg'
    assert examples[0].label == 2
    assert 'Chuck Bass is everything' in examples[0].text


def test_original_source_test_malformed_header_four_cells_five_data(tmp_path):
    images = tmp_path / 'imgs'
    images.mkdir()
    Image.new('RGB', (12, 12)).save(images / '74960.jpg')
    tsv = tmp_path / 'test.tsv'
    tsv.write_text('index\t#1 ImageID\t#2 String\t#2 String\n'
                   '1\t1\t74960.jpg\t$T$ football Facebook page\tOklahoma\n',
                   encoding='utf-8')
    examples, audit = load_tsv(tsv, index_images(images))
    assert audit['source_rows'] == 1 and audit['missing_images'] == 0
    assert examples[0].image_id == '74960.jpg'
    assert examples[0].label == 1
    assert examples[0].aspect == 'Oklahoma'
    assert examples[0].text == 'Oklahoma football Facebook page'


def test_original_source_test_no_fake_one_two_images(tmp_path):
    images = tmp_path / 'imgs'
    images.mkdir()
    Image.new('RGB', (12, 12)).save(images / '74960.jpg')
    Image.new('RGB', (12, 12)).save(images / '1739565.jpg')
    tsv = tmp_path / 'test.tsv'
    tsv.write_text('index\t#1 ImageID\t#2 String\t#2 String\n'
                   '1\t1\t74960.jpg\t$T$ football Facebook page\tOklahoma\n'
                   '2\t2\t1739565.jpg\tCrazy hair day ! $T$ is a contender .\tLydia\n',
                   encoding='utf-8')
    examples, _ = load_tsv(tsv, index_images(images))
    assert [r.image_id for r in examples] == ['74960.jpg', '1739565.jpg']
