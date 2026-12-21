"""Single-sequence inference using a saved checkpoint and the training-time preprocessing."""
from __future__ import annotations

from pathlib import Path

import torch

from .model import load_checkpoint
from .preprocessing import normalize_cell_line, one_hot_encode, validate_sequence

DISCLAIMER = (
    "This value is a model prediction of normalized sgRNA on-target efficacy learned from a "
    "limited public dataset. It is not a guaranteed biological outcome or a clinical editing "
    "result; validate guides experimentally."
)


def predict_efficacy(sequence: str, checkpoint: str | Path, cell_line: str | None = None, device="cpu") -> dict:
    """Validate the input, encode it exactly as in training and return the prediction."""
    model, ckpt = load_checkpoint(checkpoint, device)
    meta = ckpt["meta"]
    seq = validate_sequence(sequence, meta["sequence_length"])  # same rules as training
    notes = []
    if seq[-2:] != "GG":
        notes.append("Sequence does not end in 'GG' (NGG PAM); all training sequences did, "
                     "so this prediction may be unreliable.")

    x = torch.from_numpy(one_hot_encode(seq, meta["sequence_length"])).unsqueeze(0).to(device)  # [1, 23, 4]
    cell_tensor, cell_used = None, None
    if ckpt["model_type"] == "cellline_cnn":
        if cell_line is None:
            raise ValueError(f"This model needs a cell line. Choose from: {', '.join(meta['cell_lines'])}.")
        cell_used = normalize_cell_line(cell_line, meta["cell_lines"])
        cell_tensor = torch.tensor([meta["cell_lines"].index(cell_used)], dtype=torch.long, device=device)
    elif cell_line is not None:
        notes.append("This model is sequence-only; the cell line was ignored.")

    with torch.no_grad():
        value = float(model(x, cell_tensor).item())
    return {"sequence": seq, "model": meta.get("display_name", ckpt["model_type"]),
            "model_type": ckpt["model_type"], "cell_line": cell_used,
            "predicted_normalized_efficacy": value, "notes": notes, "disclaimer": DISCLAIMER}
