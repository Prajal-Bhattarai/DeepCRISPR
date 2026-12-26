import torch

from src.data.dataset import CRISPRDataset, make_loaders
from src.data.preprocessing import TargetScaler, split_by_sequence


def test_dataset_shapes(synth):
    ds = CRISPRDataset(synth, ["A", "B"], use_cell_line=True)
    x, extra, y = ds[0]
    assert len(ds) == len(synth)
    assert x.shape == (23, 4) and extra.shape == (2,) and y.ndim == 0


def test_dataset_without_cell_line_has_empty_extra(synth):
    x, extra, _ = CRISPRDataset(synth)[0]
    assert extra.shape == (0,)


def test_loaders_batch_shapes(synth):
    parts = split_by_sequence(synth, 0.7, 0.15, 0.15, 0)
    meta = {"cell_lines": ["A", "B"]}
    loaders, extra_dim = make_loaders(parts, meta, 16, True, TargetScaler("none"))
    x, extra, y = next(iter(loaders["train"]))
    assert extra_dim == 2 and x.shape[1:] == (23, 4) and extra.shape[1] == 2
    assert x.dtype == torch.float32 and y.dtype == torch.float32
