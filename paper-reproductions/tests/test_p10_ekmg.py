"""Self-contained P10 integrity and model-gradient tests; no network or GPU required."""
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from paperlab.p10_ekmg import (MultigranularFusion, digest, index_images, load_split,
                                mask_mean, overlap_check, scores)


@pytest.fixture
def image_files(tmp_path):
    d = tmp_path / 'images'
    d.mkdir()
    Image.new('RGB', (8, 8), 'blue').save(d / 'a.jpg')
    Image.new('RGB', (8, 8), 'green').save(d / 'b.jpg')
    return d


def _tsv(path, rows, header=True):
    content = ('idx\t#1 Label\t#2 ImageID\t#3 String\t#3 String\n' if header else '')
    content += '\n'.join(rows) + '\n'
    path.write_text(content, encoding='utf-8')


def test_image_lookup(image_files):
    lookup = index_images(image_files)
    assert lookup['a.jpg'].name == 'a.jpg'
    assert lookup['b'].name == 'b.jpg'


def test_missing_image_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        index_images(tmp_path / 'absent')


def test_empty_image_directory(tmp_path):
    with pytest.raises(ValueError):
        index_images(tmp_path)


def test_parse_five_column_header(image_files, tmp_path):
    p = tmp_path / 'train.tsv'
    _tsv(p, ['1\tpositive\ta.jpg\tI like $T$\tpizza'])
    records, audit = load_split(p, index_images(image_files))
    assert records[0].text == 'I like pizza'
    assert records[0].label == 2
    assert records[0].aspect == 'pizza'
    assert audit['label_counts']['positive'] == 1


def test_parse_malformed_four_column_header(image_files, tmp_path):
    p = tmp_path / 'test.tsv'
    p.write_text('index\t#1 ImageID\t#2 String\t#2 String\n'
                 '1\tnegative\ta.jpg\tbad $T$\tmeal\n', encoding='utf-8')
    rec, _ = load_split(p, index_images(image_files))
    assert rec[0].label == 0
    assert rec[0].text == 'bad meal'


def test_parse_four_column_data_no_header(image_files, tmp_path):
    p = tmp_path / 'dev.tsv'
    _tsv(p, ['neutral\tb.jpg\tan ordinary place\tplace'], header=False)
    records, _ = load_split(p, index_images(image_files))
    assert len(records) == 1 and records[0].label == 1


def test_missing_image_fails(image_files, tmp_path):
    p = tmp_path / 'train.tsv'
    _tsv(p, ['1\tpositive\tmissing.jpg\tgood\tplace'])
    with pytest.raises(FileNotFoundError):
        load_split(p, index_images(image_files))


def test_bad_label_fails(image_files, tmp_path):
    p = tmp_path / 'train.tsv'
    _tsv(p, ['1\tsurprised\ta.jpg\tgood\tplace'])
    with pytest.raises(ValueError):
        load_split(p, index_images(image_files))


def test_column_mismatch_fails(image_files, tmp_path):
    p = tmp_path / 'train.tsv'
    _tsv(p, ['1\tpositive\ta.jpg\tgood\tplace', '2\tnegative\tb.jpg\tbad'])
    with pytest.raises(ValueError):
        load_split(p, index_images(image_files))


def test_cross_split_overlap(image_files, tmp_path):
    files = {}
    for k, text in [('train', 'same'), ('dev', 'different'), ('test', 'same')]:
        p = tmp_path / f'{k}.tsv'
        _tsv(p, [f'1\tneutral\ta.jpg\t{text}\tpizza'])
        files[k] = load_split(p, index_images(image_files))[0]
    assert overlap_check(files) == {'train_dev': 0, 'train_test': 1, 'dev_test': 0}


def test_digest_stable(tmp_path):
    p = tmp_path / 'file'
    p.write_bytes(b'hello')
    assert len(digest(p)) == 64 and digest(p) == digest(p)


def test_mask_mean():
    x = torch.tensor([[[1., 3.], [3., 1.], [100., 100.]]])
    result = mask_mean(x, torch.tensor([[1, 1, 0]]))
    assert torch.allclose(result, torch.tensor([[2., 2.]]))


def _inputs(batch=2, seq=8, hidden=12, with_visual=True):
    torch.manual_seed(17)
    seq_states = torch.randn(batch, seq, hidden, requires_grad=True)
    mask = torch.ones(batch, seq, dtype=torch.long)
    segments = torch.zeros(batch, seq, dtype=torch.long)
    segments[:, 5:] = 1
    pixels = torch.randn(batch, 7, 8, requires_grad=True) if with_visual else None
    tags = torch.randn(batch, hidden) if with_visual else None
    return seq_states, mask, segments, pixels, tags


def test_multimodal_dimensions():
    model = MultigranularFusion(text_dim=12, visual_dim=8, hidden=16)
    output = model(*_inputs())
    assert output.shape == (2, 3)
    assert torch.isfinite(output).all()


def test_text_only_dimensions():
    model = MultigranularFusion(text_dim=12, visual_dim=8, hidden=16)
    tokens, mask, seg, _, _ = _inputs(with_visual=False)
    assert model(tokens, mask, seg).shape == (2, 3)


def test_image_gradient():
    model = MultigranularFusion(text_dim=12, visual_dim=8, hidden=16)
    tokens, mask, seg, pixels, tags = _inputs()
    model(tokens, mask, seg, pixels, tags).sum().backward()
    assert tokens.grad is not None and tokens.grad.abs().sum() > 0
    assert pixels.grad is not None and pixels.grad.abs().sum() > 0
    assert model.image_proj.weight.grad.abs().sum() > 0


def test_ablation_no_image_removes_dependency():
    model = MultigranularFusion(text_dim=12, visual_dim=8, hidden=16).eval()
    tokens, mask, seg, pix, tags = _inputs()
    with torch.no_grad():
        a = model(tokens, mask, seg, pix, tags, no_image=True)
        b = model(tokens, mask, seg, pix + 100, tags + 100, no_image=True)
    assert torch.allclose(a, b)


def test_no_tags_ablation_removes_tag_dependency():
    model = MultigranularFusion(text_dim=12, visual_dim=8, hidden=16).eval()
    tokens, mask, seg, pix, tags = _inputs()
    with torch.no_grad():
        a = model(tokens, mask, seg, pix, tags, no_tags=True)
        b = model(tokens, mask, seg, pix, tags + 100, no_tags=True)
    assert torch.allclose(a, b)


def test_missing_aspect_segment_rejected():
    model = MultigranularFusion(text_dim=12, visual_dim=8, hidden=16)
    tokens, mask, seg, pix, tags = _inputs()
    seg.zero_()
    with pytest.raises(ValueError, match='Aspect'):
        model(tokens, mask, seg, pix, tags)


def test_score_micro_f1_equals_accuracy():
    metrics = scores([0, 1, 2, 1], [0, 1, 0, 1])
    assert metrics['accuracy'] == metrics['micro_f1'] == .75
    assert metrics['samples'] == 4
    assert len(metrics['confusion_matrix']) == 3


def test_score_empty_rejected():
    with pytest.raises(ValueError):
        scores([], [])
