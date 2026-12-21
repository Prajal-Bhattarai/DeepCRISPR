import pytest

torch = pytest.importorskip("torch")

from src.dataset import CRISPRDataset, make_dataloaders  # noqa: E402
from src.preprocessing import split_by_sequence  # noqa: E402
from tests.synthetic import CELLS, make_synthetic_df  # noqa: E402


def test_dataset_item_shapes_and_dtypes():
    df = make_synthetic_df(40)
    ds = CRISPRDataset(df, CELLS)
    x, cell, y = ds[0]
    assert len(ds) == len(df)
    assert x.shape == (23, 4) and x.dtype == torch.float32
    assert cell.dtype == torch.int64 and 0 <= int(cell) < 4
    assert y.dtype == torch.float32 and y.dim() == 0


def test_dataset_rejects_invalid_data():
    df = make_synthetic_df(10)
    bad = df.copy()
    bad.loc[0, "sgRNA"] = "ACGT"
    with pytest.raises(ValueError):
        CRISPRDataset(bad, CELLS)
    with pytest.raises(ValueError):
        CRISPRDataset(df.drop(columns=["Cell line"]), CELLS)


def test_dataloader_batch_shapes_and_shuffle_policy():
    splits = split_by_sequence(make_synthetic_df(200))
    loaders = make_dataloaders(splits, CELLS, batch_size=32, seed=0)
    x, cell, y = next(iter(loaders["train"]))
    assert x.shape == (32, 23, 4) and cell.shape == (32,) and y.shape == (32,)
    first = [b[2].tolist() for b in loaders["val"]]
    second = [b[2].tolist() for b in loaders["val"]]
    assert first == second  # validation order is fixed


def test_train_loader_is_reproducible_with_same_seed():
    splits = split_by_sequence(make_synthetic_df(200))
    a = next(iter(make_dataloaders(splits, CELLS, seed=5)["train"]))[2]
    b = next(iter(make_dataloaders(splits, CELLS, seed=5)["train"]))[2]
    assert torch.equal(a, b)
