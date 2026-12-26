import json

import torch

from src.data.dataset import make_loaders
from src.data.preprocessing import TargetScaler, split_by_sequence
from src.models import get_model
from src.training.trainer import fit, predict
from src.utils.config import load_config
from src.utils.seed import set_seed

TCFG = dict(epochs=3, lr=1e-3, weight_decay=1e-4, patience=5, lr_patience=2,
            lr_factor=0.5, grad_clip=1.0)


def _loaders(synth):
    parts = split_by_sequence(synth, 0.7, 0.15, 0.15, 0)
    return make_loaders(parts, {"cell_lines": ["A", "B"]}, 32, False, TargetScaler("none"))[0]


def test_fit_saves_checkpoint_and_history(synth, tmp_path):
    set_seed(0)
    loaders = _loaders(synth)
    model = get_model("cnn", {"channels": 8}, 23, 0)
    h = fit(model, loaders["train"], loaders["val"], TCFG, torch.device("cpu"), "t",
            tmp_path / "ck", tmp_path / "m", verbose=False)
    assert (tmp_path / "ck" / "t.pt").exists()
    assert len(h["train_loss"]) == 3 and h["best_epoch"] >= 1
    assert json.loads((tmp_path / "m" / "t_history.json").read_text())["best_epoch"] == h["best_epoch"]


def test_training_reduces_loss_on_learnable_signal(synth, tmp_path):
    set_seed(0)
    synth = synth.copy()
    synth["label"] = synth["sequence"].str[0].map({"A": 1.0, "C": 0.0, "G": 0.0, "T": 0.0})  # learnable rule
    loaders = _loaders(synth)
    model = get_model("mlp", {"hidden": [32]}, 23, 0)
    cfg = dict(TCFG, epochs=25, patience=25)
    h = fit(model, loaders["train"], loaders["val"], cfg, torch.device("cpu"), "s",
            tmp_path / "ck", tmp_path / "m", verbose=False)
    assert h["train_loss"][-1] < 0.5 * h["train_loss"][0]


def test_early_stopping_triggers(synth, tmp_path):
    loaders = _loaders(synth)
    model = get_model("mlp", None, 23, 0)
    cfg = dict(TCFG, epochs=200, patience=2, lr=1e-9)   # no progress -> must stop early
    h = fit(model, loaders["train"], loaders["val"], cfg, torch.device("cpu"), "e",
            tmp_path / "ck", tmp_path / "m", verbose=False)
    assert len(h["train_loss"]) < 200


def test_predict_shapes_and_determinism(synth):
    loaders = _loaders(synth)
    model = get_model("cnn", {"channels": 8}, 23, 0)
    y1, p1 = predict(model, loaders["test"], torch.device("cpu"))
    _, p2 = predict(model, loaders["test"], torch.device("cpu"))
    assert y1.shape == p1.shape and (p1 == p2).all()


def test_same_seed_same_init():
    set_seed(5); a = get_model("cnn", None, 23, 0)
    set_seed(5); b = get_model("cnn", None, 23, 0)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


def test_config_inheritance(tmp_path):
    (tmp_path / "base.yaml").write_text("seed: 1\ntraining: {lr: 0.1, epochs: 5}\n")
    (tmp_path / "child.yaml").write_text("base: base.yaml\ntraining: {lr: 0.5}\n")
    cfg = load_config(tmp_path / "child.yaml")
    assert cfg["seed"] == 1 and cfg["training"] == {"lr": 0.5, "epochs": 5}
