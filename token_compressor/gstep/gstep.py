"""Core GSTEP token selection algorithm.

GSTEP builds a factorized spatio-temporal density field and uses it to guide
global farthest-point sampling. The released method uses Gaussian temporal
smoothing and density-guided FPS only.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

from .fps import density_guided_fps_select

DEFAULT_SIGMA_T = 1.0
DEFAULT_ALPHA = 0.5
DEFAULT_EPS = 1e-6

_GAUSSIAN_KERNEL_CACHE: dict[tuple[float, str, int, torch.dtype], torch.Tensor] = {}


def _device_index(device: torch.device) -> int:
    return -1 if device.index is None else int(device.index)


def _gaussian_kernel(
    sigma_t: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, int]:
    sigma_t = float(sigma_t)
    if not math.isfinite(sigma_t) or sigma_t <= 0.0:
        raise ValueError(f"sigma_t must be positive, got {sigma_t!r}")

    key = (sigma_t, device.type, _device_index(device), dtype)
    kernel = _GAUSSIAN_KERNEL_CACHE.get(key)
    radius = max(1, math.ceil(3.0 * sigma_t))
    if kernel is None:
        offsets = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
        kernel = torch.exp(-(offsets.square()) / (2.0 * sigma_t * sigma_t))
        kernel = (kernel / kernel.sum()).to(dtype=dtype).contiguous()
        _GAUSSIAN_KERNEL_CACHE[key] = kernel
    return kernel, radius


def _centered_change_curve(mean_n: torch.Tensor) -> torch.Tensor:
    num_frames = int(mean_n.shape[0])
    if num_frames == 1:
        return torch.ones((1,), device=mean_n.device, dtype=torch.float32)

    adjacent_cos = torch.sum(mean_n[:-1] * mean_n[1:], dim=-1).clamp(-1.0, 1.0)
    adjacent_dist = torch.sqrt((2.0 * (1.0 - adjacent_cos)).clamp_min(0.0))
    if num_frames == 2:
        return adjacent_dist.repeat(2)

    curve = torch.empty((num_frames,), device=mean_n.device, dtype=torch.float32)
    curve[0] = adjacent_dist[0]
    curve[-1] = adjacent_dist[-1]
    curve[1:-1] = 0.5 * (adjacent_dist[:-1] + adjacent_dist[1:])
    return curve


def _smooth_temporal_curve(curve: torch.Tensor, sigma_t: float) -> torch.Tensor:
    kernel, radius = _gaussian_kernel(
        sigma_t,
        device=curve.device,
        dtype=curve.dtype,
    )
    padded = F.pad(curve.view(1, 1, -1), (radius, radius), mode="replicate")
    return F.conv1d(padded, kernel.view(1, 1, -1)).view(-1)


def _spatio_temporal_density(
    flat_feat: torch.Tensor,
    frame_token_len: int,
    *,
    sigma_t: float,
    eps: float,
) -> torch.Tensor:
    num_tokens, hidden_dim = flat_feat.shape
    num_frames = num_tokens // frame_token_len
    frames = flat_feat.reshape(num_frames, frame_token_len, hidden_dim)

    frame_mean = frames.mean(dim=1)
    frame_mean_n = F.normalize(frame_mean.to(dtype=torch.float32), dim=-1, eps=eps)

    feat_norm2 = torch.sum(frames * frames, dim=-1, dtype=torch.float32)
    mean_norm2 = torch.sum(frame_mean_n * frame_mean_n, dim=-1)
    dot = torch.bmm(frames, frame_mean_n.to(dtype=frames.dtype).unsqueeze(-1))
    dot = dot.squeeze(-1).to(dtype=torch.float32)
    saliency = torch.sqrt((feat_norm2 + mean_norm2[:, None] - 2.0 * dot).clamp_min(0.0))
    saliency = saliency / (saliency.amax(dim=1, keepdim=True) + eps)

    change_curve = _centered_change_curve(frame_mean_n)
    temporal_density = _smooth_temporal_curve(change_curve, sigma_t)
    temporal_density = temporal_density / (temporal_density.mean() + eps)
    return (temporal_density[:, None] * saliency).reshape(-1).to(dtype=torch.float32)


def gstep_select_indices(
    flat_feat: torch.Tensor,
    frame_token_len: int,
    *,
    total_budget: int,
    sigma_t: float = DEFAULT_SIGMA_T,
    alpha: float = DEFAULT_ALPHA,
    eps: float = DEFAULT_EPS,
    fps_backend: str = "torch",
    backend_info: Optional[dict[str, str]] = None,
) -> torch.Tensor:
    """Return temporally ordered indices selected by GSTEP.

    Args:
        flat_feat: Selection-space video features of shape ``(T * N, D)``.
            The Qwen adapter uses one pre-merger mean feature per post-merger
            token; the LLaVA adapter uses its projected, spatially pooled tokens.
        frame_token_len: Number of tokens per frame, ``N``.
        total_budget: Number of patch tokens to retain.
        sigma_t: Gaussian temporal smoothing standard deviation.
        alpha: Coverage-density trade-off used by Stage 3.
        eps: Numerical stability constant.
        fps_backend: ``torch`` (accuracy reproduction), ``auto``, or ``cuda``.
        backend_info: Optional dictionary populated with the backend used.
    """
    if not isinstance(flat_feat, torch.Tensor) or flat_feat.ndim != 2:
        raise ValueError(
            f"flat_feat must be a 2D tensor, got {getattr(flat_feat, 'shape', None)}"
        )

    num_tokens = int(flat_feat.shape[0])
    frame_token_len = int(frame_token_len)
    if num_tokens == 0:
        return torch.empty((0,), device=flat_feat.device, dtype=torch.long)
    if frame_token_len <= 0 or num_tokens % frame_token_len != 0:
        raise ValueError(
            f"frame_token_len must divide the token count, got tokens={num_tokens}, "
            f"frame_token_len={frame_token_len}"
        )

    total_budget = max(1, min(int(total_budget), num_tokens))
    if total_budget == num_tokens:
        if backend_info is not None:
            backend_info["fps_backend"] = "identity"
        return torch.arange(num_tokens, device=flat_feat.device, dtype=torch.long)

    alpha = float(alpha)
    eps = float(eps)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha!r}")
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps!r}")

    with torch.no_grad():
        rho = _spatio_temporal_density(
            flat_feat,
            frame_token_len,
            sigma_t=float(sigma_t),
            eps=eps,
        )
        selected, backend_used = density_guided_fps_select(
            flat_feat,
            rho,
            total_budget=total_budget,
            alpha=alpha,
            eps=eps,
            backend=fps_backend,
        )

    if backend_info is not None:
        backend_info["fps_backend"] = backend_used
    return selected


def gstep_compress(
    flat_feat: torch.Tensor,
    frame_token_len: int,
    *,
    total_budget: int,
    sigma_t: float = DEFAULT_SIGMA_T,
    alpha: float = DEFAULT_ALPHA,
    eps: float = DEFAULT_EPS,
    fps_backend: str = "torch",
    backend_info: Optional[dict[str, str]] = None,
) -> torch.Tensor:
    """Compress a flattened video-token sequence with GSTEP."""
    selected = gstep_select_indices(
        flat_feat,
        frame_token_len,
        total_budget=total_budget,
        sigma_t=sigma_t,
        alpha=alpha,
        eps=eps,
        fps_backend=fps_backend,
        backend_info=backend_info,
    )
    return flat_feat.index_select(0, selected)
