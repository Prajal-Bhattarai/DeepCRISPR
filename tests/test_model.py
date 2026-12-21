import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.dataset import make_dataloaders  # noqa: E402
from src.evaluate import predict_loader  # noqa: E402
from src.model import (  # noqa: E402
    CellLineCNN, SequenceCNN, build_model, conv_output_length, count_parameters,
    load_checkpoint, save_checkpoint,
)
from src.predict import predict_efficacy  # noqa: E402
from src.preprocessing import split_by_sequence  # noqa: E402
from src.train import fit  # noqa: E402
from tests.synthetic import CELLS, make_synthetic_df  # noqa: E402

CPU = torch.device("cpu")
GOOD = "CTTGCTCGCGCAGGACGAGGCGG"


def _meta(name="t"):
    return {"name": name, "display_name": name, "sequence_length": 23, "cell_lines": CELLS}


def test_feature_map_is_256_for_length_23():
    assert conv_output_length(23) == 4
    assert SequenceCNN().trunk.out_dim == 256


def test_sequence_cnn_forward_shape():
    out = SequenceCNN()(torch.randn(32, 23, 4))
    assert out.shape == (32,)
    assert SequenceCNN()(torch.randn(1, 23, 4)).shape == (1,)


def test_cellline_cnn_forward_shape_and_requirements():
    model = CellLineCNN()
    x, cell = torch.randn(8, 23, 4), torch.randint(0, 4, (8,))
    assert model(x, cell).shape == (8,)
    with pytest.raises(ValueError):
        model(x)
    with pytest.raises(ValueError):
        model(x, cell[:3])


def test_models_reject_wrong_input_shape():
    for bad in (torch.randn(4, 22, 4), torch.randn(4, 23, 5), torch.randn(23, 4)):
        with pytest.raises(ValueError):
            SequenceCNN()(bad)


def test_baseline_layer_spec():
    m = SequenceCNN()
    assert (m.trunk.features[0].in_channels, m.trunk.features[0].out_channels) == (4, 32)
    assert m.head[0].in_features == 256 and m.head[3].out_features == 1
    assert count_parameters(m) > 0


def test_optional_regularisation_variants_run():
    x = torch.randn(4, 23, 4)
    assert build_model("sequence_cnn", dropout=0.2, batch_norm=True)(x).shape == (4,)
    with pytest.raises(ValueError):
        build_model("unknown")


def test_one_training_step_reduces_loss_on_a_tiny_batch():
    torch.manual_seed(0)
    model = SequenceCNN()
    x, y = torch.randn(16, 23, 4), torch.rand(16)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = torch.nn.functional.mse_loss(model(x), y).item()
    for _ in range(30):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        opt.step()
    assert loss.item() < first


def test_fit_saves_loadable_checkpoint_and_restores_best_weights(tmp_path):
    splits = split_by_sequence(make_synthetic_df(300), seed=0)
    loaders = make_dataloaders({"train": splits["train"], "val": splits["val"]}, CELLS, batch_size=32, seed=0)
    torch.manual_seed(0)
    model = build_model("sequence_cnn")
    path = tmp_path / "m.pth"
    out = fit(model, loaders["train"], loaders["val"], CPU, epochs=4, patience=3,
              checkpoint_path=path, checkpoint_meta=_meta(), verbose=False)
    assert path.exists() and out["epochs_run"] <= 4
    loaded, ckpt = load_checkpoint(path, CPU)
    assert ckpt["meta"]["best_epoch"] == out["best_epoch"]
    a = predict_loader(model, loaders["val"], CPU)[1]
    b = predict_loader(loaded, loaders["val"], CPU)[1]
    assert np.allclose(a, b, atol=1e-6)


def test_early_stopping_triggers():
    splits = split_by_sequence(make_synthetic_df(200), seed=0)
    loaders = make_dataloaders({"train": splits["train"], "val": splits["val"]}, CELLS, seed=0)
    out = fit(build_model("sequence_cnn"), loaders["train"], loaders["val"], CPU,
              lr=0.05, epochs=60, patience=2, verbose=False)
    assert out["stopped_early"] and out["epochs_run"] < 60


def test_training_is_reproducible():
    splits = split_by_sequence(make_synthetic_df(150), seed=0)

    def run():
        torch.manual_seed(3)
        loaders = make_dataloaders({"train": splits["train"], "val": splits["val"]}, CELLS, seed=3)
        model = build_model("sequence_cnn")
        return fit(model, loaders["train"], loaders["val"], CPU, epochs=2, patience=5, verbose=False)["history"]

    a, b = run(), run()
    assert [h["val_loss"] for h in a] == pytest.approx([h["val_loss"] for h in b])


def test_predict_interface_for_both_models(tmp_path):
    seq_ckpt, cell_ckpt = tmp_path / "s.pth", tmp_path / "c.pth"
    save_checkpoint(seq_ckpt, build_model("sequence_cnn"), _meta("s"))
    save_checkpoint(cell_ckpt, build_model("cellline_cnn", n_cell_lines=4), _meta("c"))

    out = predict_efficacy(GOOD, seq_ckpt)
    assert isinstance(out["predicted_normalized_efficacy"], float)
    assert "not a guaranteed" in out["disclaimer"]
    assert predict_efficacy(GOOD.lower(), seq_ckpt)["sequence"] == GOOD

    with pytest.raises(ValueError):
        predict_efficacy("ACGT", seq_ckpt)
    with pytest.raises(ValueError):
        predict_efficacy(GOOD, cell_ckpt)                  # cell line required
    with pytest.raises(ValueError):
        predict_efficacy(GOOD, cell_ckpt, "jurkat")        # unknown cell line
    out = predict_efficacy(GOOD, cell_ckpt, "HEK293T")
    assert out["cell_line"] == "hek293t"
    with pytest.raises(FileNotFoundError):
        predict_efficacy(GOOD, tmp_path / "missing.pth")


def test_cli_predict_returns_exit_codes(tmp_path, capsys):
    import main

    ckpt = tmp_path / "s.pth"
    save_checkpoint(ckpt, build_model("sequence_cnn"), _meta("s"))
    assert main.main(["--device", "cpu", "predict", "--sequence", GOOD, "--checkpoint", str(ckpt)]) == 0
    assert "Predicted normalized efficacy" in capsys.readouterr().out
    assert main.main(["--device", "cpu", "predict", "--sequence", "ACGT", "--checkpoint", str(ckpt)]) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_forward_on_cuda():
    model = SequenceCNN().to("cuda")
    assert model(torch.randn(4, 23, 4, device="cuda")).shape == (4,)
