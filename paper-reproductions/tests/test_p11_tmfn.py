"""P11 unit tests: dimensions, gradients, losses, safe data splitting and scores."""
import importlib.util
import pickle
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest
import torch
from paperlab.p11_tmfn import (
    TMFNTransfer, MultiScaleEncoder, paired_contrastive_loss, read_mosi_pickle,
    read_split, regression_metrics, sha1_file,
)


def sample(n=4, length=9):
    return {k: torch.randn(n, length, dim) for k, dim in {"text": 12, "audio": 5, "vision": 7}.items()} | {
        "text_mask": torch.ones(n, length, dtype=torch.bool),
        "audio_mask": torch.ones(n, length, dtype=torch.bool),
        "vision_mask": torch.ones(n, length, dtype=torch.bool),
        "labels": torch.linspace(-1, 1, n),
    }


def split(n=8, label=0):
    x = {k: np.ones((n, 6, d), dtype=np.float32) for k, d in {"text": 12, "audio": 5, "vision": 7}.items()}
    x["regression_labels"] = np.full((n, 1), label, dtype=np.float32)
    x["id"] = [str(i) for i in range(n)]
    return x


def test_encoder_batch_shape():
    model = MultiScaleEncoder(12, 32)
    y = model(torch.randn(5, 8, 12), torch.ones(5, 8, dtype=torch.bool))
    assert y.shape == (5, 32)


def test_forward_full():
    model = TMFNTransfer({"text": 12, "audio": 5, "vision": 7}, hidden=32)
    out = model(sample())
    assert out["prediction"].shape == (4,)
    assert out["fusion"].shape == (4, 32)


def test_forward_text_only():
    model = TMFNTransfer({"text": 12, "audio": 5, "vision": 7}, hidden=32, text_only=True)
    assert model(sample())["prediction"].shape == (4,)
    assert not hasattr(model, "vision_encoder")


@pytest.mark.parametrize("flags", [{"no_audio": True}, {"no_vision": True}, {"shuffle_audio": True}, {"shuffle_vision": True}])
def test_ablation_forward(flags):
    model = TMFNTransfer({"text": 12, "audio": 5, "vision": 7}, hidden=32)
    assert torch.isfinite(model(sample(), **flags)["prediction"]).all()


def test_gradients_all_modality_encoders():
    model = TMFNTransfer({"text": 12, "audio": 5, "vision": 7}, hidden=32)
    output = model(sample())
    loss = (output["prediction"] ** 2).mean() + paired_contrastive_loss(output["fusion"], output["text"])
    loss.backward()
    for name in ("text_encoder.proj.0.weight", "audio_encoder.proj.0.weight", "vision_encoder.proj.0.weight", "audio_gate.weight", "vision_gate.weight"):
        g = dict(model.named_parameters())[name].grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, name


def test_contrastive_loss_grad():
    a = torch.randn(6, 16, requires_grad=True)
    b = torch.randn(6, 16, requires_grad=True)
    loss = paired_contrastive_loss(a, b)
    loss.backward()
    assert a.grad is not None and b.grad is not None


def test_contrastive_singleton_zero():
    x = torch.randn(1, 8, requires_grad=True)
    assert paired_contrastive_loss(x, x).item() == 0


def test_score_identical():
    y = np.array([-2., -1., 0., 1., 2.])
    m = regression_metrics(y, y)
    assert m["mae"] == 0 and abs(m["pearson_corr"] - 1) < 1e-8
    assert m["acc2_negative_nonnegative"]["accuracy"] == 1
    assert m["acc2_negative_positive_exclude_zeros"]["accuracy"] == 1


def test_score_no_zeros():
    m = regression_metrics(np.array([-1, 1]), np.array([1, -1]))
    assert m["acc2_negative_nonnegative"]["accuracy"] == 0


def test_score_constant_corr():
    assert regression_metrics(np.array([0, 0, 0]), np.array([0, 0, 0]))["pearson_corr"] == 0


def test_invalid_label_range():
    d = split(); d["regression_labels"][:] = 5
    with pytest.raises(ValueError):read_split(d,"train")


def test_invalid_feature_rows():
    d = split(); d["audio"] = d["audio"][:-1]
    with pytest.raises(ValueError):read_split(d,"train")


def test_missing_feature():
    d = split(); del d["vision"]
    with pytest.raises(ValueError):read_split(d,"train")


def test_valid_pickle(tmp_path):
    dataset = {k: split(8) for k in ("train", "valid", "test")}
    for k, prefix in (("train", "a"), ("valid", "b"), ("test", "c")):
        dataset[k]["id"] = [prefix + str(i) for i in range(8)]
    file = tmp_path / "aligned_50.pkl"
    with file.open("wb") as fh:pickle.dump(dataset,fh)
    data, audit = read_mosi_pickle(file)
    assert audit["splits"]["valid"]["rows"] == 8
    assert audit["feature_dimensions"]["audio"] == 5
    assert len(sha1_file(file)) == 40


def test_cross_split_leakage_rejected(tmp_path):
    dataset = {k: split(8) for k in ("train", "valid", "test")}
    file = tmp_path / "aligned_50.pkl"
    with file.open("wb") as fh:pickle.dump(dataset,fh)
    with pytest.raises(ValueError,match="leakage"):
        read_mosi_pickle(file)


def test_read_split_zero_features_mask_stays_valid():
    d = split(3)
    d["audio"][:] = 0
    x = read_split(d, "train")
    assert x["audio_mask"][:, 0].all()


def test_real_data_missing(tmp_path):
    with pytest.raises(FileNotFoundError):read_mosi_pickle(tmp_path / "nonexistent.pkl")
