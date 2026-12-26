import torch

from src.evaluation.explain import perturbation_importance, saliency
from src.models import get_model


def _data(n=20):
    x = torch.nn.functional.one_hot(torch.randint(0, 4, (n, 23)), 4).float()
    return x, torch.zeros(n, 0)


def test_perturbation_and_saliency_shapes():
    for name in ["mlp", "cnn", "cnn_bilstm"]:
        m = get_model(name, None, 23, 0)
        x, e = _data()
        p = perturbation_importance(m, x, e, torch.device("cpu"))
        s = saliency(m, x, e, torch.device("cpu"))
        assert p["mean_abs_effect"].shape == (23,) and p["to_base_effect"].shape == (4, 23)
        assert s["per_position"].shape == (23,) and s["per_base"].shape == (4, 23)


def test_perturbation_finds_the_position_the_model_uses():
    """A model that only reads position 5 must show the largest effect there."""
    class Pos5(torch.nn.Module):
        def forward(self, x, extra=None):
            return x[:, 5, 0] * 3.0
    x, e = _data(200)
    p = perturbation_importance(Pos5(), x, e, torch.device("cpu"))
    assert p["mean_abs_effect"].argmax() == 5
    assert p["mean_abs_effect"][[i for i in range(23) if i != 5]].max() == 0
