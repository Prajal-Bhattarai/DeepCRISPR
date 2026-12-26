import numpy as np

BASES = "ACGT"
_IDX = {b: i for i, b in enumerate(BASES)}


def one_hot_encode(seq: str) -> np.ndarray:
    """Encode a DNA string as a (L, 4) float32 matrix, columns = A,C,G,T."""
    seq = seq.upper()
    arr = np.zeros((len(seq), 4), dtype=np.float32)
    for i, b in enumerate(seq):
        if b not in _IDX:
            raise ValueError(f"Invalid nucleotide '{b}' at position {i} in '{seq}'")
        arr[i, _IDX[b]] = 1.0
    return arr


def encode_batch(seqs) -> np.ndarray:
    """Encode equal-length sequences into an (N, L, 4) array."""
    seqs = list(seqs)
    if not seqs:
        return np.zeros((0, 0, 4), dtype=np.float32)
    lengths = {len(s) for s in seqs}
    if len(lengths) != 1:
        raise ValueError(f"Sequences must share one length, got {sorted(lengths)}")
    return np.stack([one_hot_encode(s) for s in seqs])


def decode(arr: np.ndarray) -> str:
    return "".join(BASES[i] for i in arr.argmax(axis=1))
