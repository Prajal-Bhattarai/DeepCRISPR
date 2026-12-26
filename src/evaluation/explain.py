"""Model-behaviour analysis. These describe what the *trained model* is
sensitive to; they are not evidence of biological mechanism."""
import numpy as np
import torch


@torch.no_grad()
def _predict_x(model, x: torch.Tensor, extra: torch.Tensor, device, bs: int = 1024) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        out.append(model(x[i:i + bs].to(device), extra[i:i + bs].to(device)).cpu().numpy())
    return np.concatenate(out)


def perturbation_importance(model, x: torch.Tensor, extra: torch.Tensor, device) -> dict:
    """In-silico mutagenesis. For each position, substitute each of the 3 other
    nucleotides and record the change in prediction.

    Returns
      mean_abs_effect[L]   : mean |delta| over samples and substitutions
      to_base_effect[4, L] : mean signed delta when position is changed *to* base b
    """
    n, L, _ = x.shape
    base = _predict_x(model, x, extra, device)
    cur = x.argmax(dim=2)                                  # (N, L)
    abs_eff = np.zeros(L)
    to_base = np.zeros((4, L))
    counts = np.zeros((4, L))
    for pos in range(L):
        for b in range(4):
            mask = cur[:, pos] != b
            if not mask.any():
                continue
            xm = x[mask].clone()
            xm[:, pos, :] = 0.0
            xm[:, pos, b] = 1.0
            delta = _predict_x(model, xm, extra[mask], device) - base[mask.numpy()]
            to_base[b, pos] = delta.mean()
            counts[b, pos] = mask.sum().item()
            abs_eff[pos] += np.abs(delta).sum()
    total_subs = np.maximum(counts.sum(axis=0), 1)
    return {"mean_abs_effect": abs_eff / total_subs, "to_base_effect": to_base}


def saliency(model, x: torch.Tensor, extra: torch.Tensor, device) -> dict:
    """Gradient x input saliency w.r.t. the one-hot input.

    Returns
      per_position[L]  : mean |grad*input| over samples
      per_base[4, L]   : mean signed grad*input, split by nucleotide channel
    """
    model.eval()
    x = x.clone().to(device).requires_grad_(True)
    # cuDNN RNN backward is only allowed in train mode; disable cuDNN instead.
    with torch.backends.cudnn.flags(enabled=False):
        pred = model(x, extra.to(device))
        pred.sum().backward()
    gi = (x.grad * x).detach().cpu().numpy()               # (N, L, 4)
    return {"per_position": np.abs(gi).sum(axis=2).mean(axis=0),
            "per_base": gi.mean(axis=0).T}
