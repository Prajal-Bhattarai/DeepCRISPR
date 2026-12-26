from src.models.cnn import CNN1D
from src.models.cnn_bilstm import CNNBiLSTM
from src.models.mlp import MLP

_REGISTRY = {"mlp": MLP, "cnn": CNN1D, "cnn_bilstm": CNNBiLSTM}


def get_model(name: str, params: dict | None, seq_len: int, extra_dim: int = 0):
    if name not in _REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Options: {sorted(_REGISTRY)}")
    return _REGISTRY[name](seq_len=seq_len, extra_dim=extra_dim, **(params or {}))


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
