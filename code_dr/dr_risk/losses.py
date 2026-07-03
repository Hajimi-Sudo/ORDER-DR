from __future__ import annotations

import torch
from torch.nn import functional as F


def ordinal_ce_loss(logits: torch.Tensor, target: torch.Tensor, alpha: float = 0.35, weight: torch.Tensor | None = None) -> torch.Tensor:
    ce = F.cross_entropy(logits, target, weight=weight)
    probs = torch.softmax(logits, dim=1)
    levels = torch.arange(logits.shape[1], device=logits.device, dtype=probs.dtype)
    expected = (probs * levels).sum(dim=1)
    ordinal = torch.abs(expected - target.to(probs.dtype)).mean()
    return ce + alpha * ordinal


def ordinal_distribution_referable_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 0.25,
    beta: float = 0.45,
    gamma: float = 0.25,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    ce = F.cross_entropy(logits, target, weight=weight)
    probs = torch.softmax(logits, dim=1)
    levels = torch.arange(logits.shape[1], device=logits.device, dtype=probs.dtype)
    target_float = target.to(probs.dtype)
    expected = (probs * levels).sum(dim=1)
    ordinal = torch.abs(expected - target_float).mean()

    referable_target = (target >= 2).to(logits.dtype)
    referable_logit = torch.logsumexp(logits[:, 2:], dim=1) - torch.logsumexp(logits[:, :2], dim=1)
    referable = F.binary_cross_entropy_with_logits(referable_logit, referable_target)

    distances = torch.abs(levels.unsqueeze(0) - target_float.unsqueeze(1))
    soft_target = torch.exp(-distances / 0.85)
    soft_target = soft_target / soft_target.sum(dim=1, keepdim=True)
    distribution = -(soft_target * F.log_softmax(logits, dim=1)).sum(dim=1).mean()

    return ce + alpha * ordinal + beta * referable + gamma * distribution
