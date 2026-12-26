"""Two trained controls. Use the same backbone draw as the parent dynamic gate."""

from control_protocol import ARMS, COUNTS
from design import require
import gc
import train
import torch
from torch import nn
from torch.nn import functional as F

original_factory = train.network


class StaticMix(nn.Module):
    """One trainable logit per channel and layer. No node/graph dependence."""

    def __init__(self, affine):
        super().__init__()
        self.logits = nn.Parameter(affine.bias.detach().clone())

    def forward(self, h, low):
        gate = torch.sigmoid(self.logits)
        return gate * low + (1 - gate) * (h - low)


class MatchedResidual(nn.Module):
    """Add ungated affine fusion while retaining the reconstruction path."""

    def __init__(self, affine, skip, alpha):
        super().__init__()
        self.affine = affine
        self.skip = skip
        self.alpha = alpha

    def forward(self, h, low):
        y = low + h if self.skip else low
        return y + F.leaky_relu(self.affine(torch.cat((low, h), dim=-1)), negative_slope=self.alpha)


def build(arm, s, info, device):
    require(arm in ARMS, "not a control")
    model = original_factory("gate", s, info, device)
    # Each original gate starts with one Linear(128,64) and a sigmoid.
    # Reuse the initial affine draw (or its bias) without retaining unused weights.
    blocks = []
    for i, cell in enumerate(model.hl_gates):
        affine = cell.gate[0]
        require(
            affine.in_features == 2 * s["hidden"] and affine.out_features == s["hidden"],
            "wrong width",
        )
        if arm == "static":
            blocks.append(StaticMix(affine))
        else:
            blocks.append(MatchedResidual(affine, i > 0, s["alpha"]))
    model.hl_gates = nn.ModuleList(blocks)
    require(
        all(p.requires_grad for p in model.parameters())
        and sum(p.numel() for p in model.parameters()) == COUNTS[arm],
        "wrong parameter count",
    )
    return model


def run_training(*args, **kwargs):
    # Single-process, synchronous launcher. Substitute only the constructor for
    # the archived train.execute, restoring it even after a checkpoint pause.
    require(train.network is original_factory, "unexpected model factory")
    train.network = build
    try:
        return train.execute(*args, **kwargs)
    finally:
        train.network = original_factory
        # The sparse forward methods hold cyclic references to adjacency caches.
        # Collect only after a job, outside the optimizer and scoring loop.
        gc.collect()
