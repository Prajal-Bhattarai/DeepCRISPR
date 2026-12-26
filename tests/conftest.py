import numpy as np
import pandas as pd
import pytest


def make_synthetic(n_seq=300, seq_len=23, cell_lines=("A", "B"), seed=0) -> pd.DataFrame:
    """Random data used ONLY to unit-test code paths. Never used for results."""
    rng = np.random.default_rng(seed)
    seqs = ["".join(rng.choice(list("ACGT"), seq_len)) for _ in range(n_seq)]
    seqs = list(dict.fromkeys(seqs))
    rows = []
    for s in seqs:
        for c in cell_lines:
            rows.append({"sequence": s, "label": float(rng.random()), "cell_line": c})
    return pd.DataFrame(rows)


@pytest.fixture
def synth():
    return make_synthetic()
