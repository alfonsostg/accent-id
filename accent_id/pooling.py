"""Pooling of frame-level features into window and recording vectors."""

from __future__ import annotations

import numpy as np


def masked_mean_std(h, mask):
    """Mean and standard deviation over time, ignoring padded frames.

    h: (batch, time, dim) torch tensor. mask: (batch, time) bool tensor.
    Returns (batch, 2 * dim): [mean, std].
    """
    import torch

    m = mask.unsqueeze(-1).to(h.dtype)
    n = m.sum(dim=1).clamp(min=1.0)
    mean = (h * m).sum(dim=1) / n
    var = (((h - mean.unsqueeze(1)) ** 2) * m).sum(dim=1) / n
    return torch.cat([mean, var.clamp(min=0).sqrt()], dim=-1)


def mean_std_np(frames: np.ndarray) -> np.ndarray:
    """frames: (time, dim) -> (2 * dim,)"""
    return np.concatenate([frames.mean(axis=0), frames.std(axis=0)]).astype(np.float32)


def recording_vector(window_vectors: np.ndarray) -> np.ndarray:
    """Per-recording vector = mean of its window vectors."""
    return np.asarray(window_vectors, dtype=np.float32).mean(axis=0)
