"""
pooling.py -- selectable subject-level readouts for the MV-BrainFM encoder.

The encoder (mvbrainfm_repro.MVBrainFM) already returns the final per-ROI representations
H with shape [batch, n_rois, hidden_dim], so nothing in the encoder has to change. These
modules replace only the last step, H -> subject vector z:

    mean        z = sum_i(h_i) / N
    attention   s_i = w^T h_i,  a_i = softmax_i(s_i),  z = sum_i(a_i * h_i)

Attention pooling here is an established readout under evaluation, not a new architecture.
The scoring vector w is shared across ROIs; the weights are subject-specific because the
scores depend on each subject's h_i. w starts at zero, so a_i = 1/N and both arms compute
the same function before the first optimiser step.
"""
import torch
import torch.nn as nn

POOLING_CHOICES = ("mean", "attention")


def _normalize_mask(mask, H):
    """Return a bool mask [B, N] (True = valid ROI), or raise if a subject has no valid ROI."""
    if mask is None:
        return None
    if mask.shape != H.shape[:2]:
        raise ValueError(f"mask shape {tuple(mask.shape)} does not match H shape {tuple(H.shape[:2])}")
    mask = mask.to(H.device).bool()
    empty = ~mask.any(dim=1)
    if empty.any():
        raise ValueError(f"no valid ROI for batch positions {empty.nonzero().flatten().tolist()}")
    return mask


class MeanPooling(nn.Module):
    """Uniform mean over valid ROIs. Without a mask this equals the encoder's own g = h.sum(1) / N."""

    def forward(self, H, mask=None, return_attention=False):
        mask = _normalize_mask(mask, H)
        if mask is None:
            z = H.sum(dim=1) / H.size(1)
            weights = torch.full(H.shape[:2], 1.0 / H.size(1), dtype=H.dtype, device=H.device)
        else:
            valid = mask.unsqueeze(-1)
            counts = valid.sum(dim=1).to(H.dtype)
            z = H.masked_fill(~valid, 0.0).sum(dim=1) / counts
            weights = mask.to(H.dtype) / counts
        return (z, weights) if return_attention else z


class LinearAttentionPooling(nn.Module):
    """Linear attention readout with a zero-initialised, bias-free scoring vector.

    w is created directly with torch.zeros. nn.Linear would draw random numbers for its own default
    initialisation first, which would shift the random stream and give the two arms different heads.
    """

    def __init__(self, hidden_dim):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(hidden_dim))

    def forward(self, H, mask=None, return_attention=False):
        mask = _normalize_mask(mask, H)
        if mask is not None:
            H = H.masked_fill(~mask.unsqueeze(-1), 0.0)
        scores = H @ self.w                                           # [B, N]
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))         # softmax gives these exactly 0
        weights = torch.softmax(scores, dim=1)
        z = (weights.unsqueeze(-1) * H).sum(dim=1)                    # [B, d]
        return (z, weights) if return_attention else z


def build_pooling(name, hidden_dim):
    if name == "mean":
        return MeanPooling()
    if name == "attention":
        return LinearAttentionPooling(hidden_dim)
    raise ValueError(f"unknown pooling {name!r}; choose from {POOLING_CHOICES}")


class PooledClassifier(nn.Module):
    """Encoder + selectable pooling + the same linear head as mvbrainfm_repro.Classifier.

    The pooling module is created before the head and consumes no random numbers, so for one seed
    both arms draw identical encoder and head initial values.
    """

    def __init__(self, encoder, hidden_dim, num_classes, pooling="mean"):
        super().__init__()
        self.encoder = encoder
        self.pooling_name = pooling
        self.pool = build_pooling(pooling, hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, atlas, mask=None, return_attention=False):
        _, H, _ = self.encoder(x, atlas)                              # H: [B, N, d], before any pooling
        if return_attention:
            z, weights = self.pool(H, mask=mask, return_attention=True)
            return self.head(z), weights
        return self.head(self.pool(H, mask=mask))


def load_encoder_checkpoint(encoder, path, allow_partial=False):
    """Load a *pretraining* encoder checkpoint and report key differences.

    Returns dict(missing=[...], unexpected=[...]). Raises on a fine-tuned classifier checkpoint, which
    is not interchangeable with a pretraining one, and on any key difference unless allow_partial.
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state or not all(torch.is_tensor(v) for v in state.values()):
        raise ValueError(f"{path}: not a flat encoder state_dict (a fine-tuned run file has a different layout)")
    wrong = [k for k in state if k.startswith(("encoder.", "head.", "pool."))]
    if wrong:
        raise ValueError(f"{path}: looks like a fine-tuned classifier checkpoint (keys such as {wrong[0]!r}), "
                         "not a pretraining encoder checkpoint")
    missing, unexpected = encoder.load_state_dict(state, strict=False)
    info = dict(missing=list(missing), unexpected=list(unexpected), n_loaded=len(state) - len(unexpected))
    if (missing or unexpected) and not allow_partial:
        raise ValueError(f"{path}: checkpoint keys differ from the encoder: "
                         f"missing={info['missing'][:5]} unexpected={info['unexpected'][:5]} "
                         f"({len(missing)} missing, {len(unexpected)} unexpected)")
    return info
