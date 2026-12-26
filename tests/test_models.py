import pytest
import torch

from src.models import count_parameters, get_model


@pytest.mark.parametrize("name", ["mlp", "cnn", "cnn_bilstm"])
@pytest.mark.parametrize("extra_dim", [0, 4])
def test_forward_shape_and_finite(name, extra_dim):
    m = get_model(name, None, seq_len=23, extra_dim=extra_dim)
    x = torch.randn(8, 23, 4)
    out = m(x, torch.zeros(8, extra_dim))
    assert out.shape == (8,) and torch.isfinite(out).all()
    assert count_parameters(m) > 0


@pytest.mark.parametrize("name", ["mlp", "cnn", "cnn_bilstm"])
def test_gradients_flow(name):
    m = get_model(name, None, 23, 0)
    m(torch.randn(4, 23, 4), torch.zeros(4, 0)).sum().backward()
    assert all(p.grad is not None for p in m.parameters())


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        get_model("nope", None, 23)
