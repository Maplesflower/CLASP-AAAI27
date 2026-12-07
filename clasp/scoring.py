"""Tensor-only CLASP scoring, independent of LLaVA and model downloads."""
import math
import torch
import torch.nn.functional as F
from .clasp import _n01

@torch.no_grad()
def readability(projected, embeddings):
    """Maximum cosine similarity to the language input vocabulary (Eq. 3)."""
    if projected.shape[-1] != embeddings.shape[-1] or embeddings.shape[0] == 0:
        raise ValueError("Nonempty vocabulary with matching embedding dimension required")
    return (F.normalize(projected.float(), dim=-1) @
            F.normalize(embeddings.float(), dim=-1).T).max(dim=-1).values

@torch.no_grad()
def select_tokens(patches, cls_attention, readability_scores, keep_ratio):
    """Return retained continuous patch features and raster-ordered indices."""
    if not 0 < keep_ratio <= 1 or patches.ndim != 3:
        raise ValueError("Expected B x N x D patches and ratio in (0, 1]")
    if cls_attention.shape != patches.shape[:2] or readability_scores.shape != patches.shape[:2]:
        raise ValueError("Both signals must have shape B x N")
    if not torch.isfinite(cls_attention).all() or not torch.isfinite(readability_scores).all():
        raise ValueError("Selection signals must be finite")
    score = _n01(cls_attention) * _n01(readability_scores, constant_one=True)
    k = max(1, math.floor(patches.shape[1] * keep_ratio))
    indices = score.topk(k, dim=-1).indices.sort(dim=-1).values
    return patches.gather(1, indices.unsqueeze(-1).expand(-1, -1, patches.shape[-1])), indices
