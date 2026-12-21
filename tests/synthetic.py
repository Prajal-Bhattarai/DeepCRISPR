"""Small synthetic datasets for fast, offline tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

CELLS = ["hct116", "hek293t", "hela", "hl60"]


def make_synthetic_df(n_sequences: int = 300, seed: int = 0) -> pd.DataFrame:
    """Random 23-nt sgRNAs ending in GG; some sequences appear in two cell lines."""
    rng = np.random.RandomState(seed)
    seqs = set()
    while len(seqs) < n_sequences:
        seqs.add("".join(rng.choice(list("ACGT"), 21)) + "GG")
    rows = []
    for s in sorted(seqs):
        for cell in rng.choice(CELLS, size=rng.choice([1, 2]), replace=False):
            efficacy = 0.2 + 0.02 * s[:20].count("G") + 0.05 * rng.randn()
            rows.append((s, float(np.clip(efficacy, 0, 1)), cell))
    return pd.DataFrame(rows, columns=["sgRNA", "Normalized efficacy", "Cell line"])
