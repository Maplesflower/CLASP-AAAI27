"""Synthetic CPU example, not a medical benchmark result."""
import torch
from clasp.scoring import readability, select_tokens

torch.manual_seed(0)
patches = torch.randn(1, 576, 32)
projector = torch.nn.Linear(32, 64)
vocabulary = torch.randn(128, 64)
cls_attention = torch.rand(1, 576)
rho = readability(projector(patches), vocabulary)
for ratio in (0.25, 0.10, 0.05):
    kept, indices = select_tokens(patches, cls_attention, rho, ratio)
    print(f"ratio={ratio}: {patches.shape[1]} -> {kept.shape[1]} tokens; raster order preserved")
