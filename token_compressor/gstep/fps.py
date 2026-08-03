"""Density-guided farthest-point sampling used by GSTEP."""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F


def _normalized_backend(backend: str) -> str:
    backend = str(backend).strip().lower()
    if backend in {"", "auto"}:
        return "auto"
    if backend in {"torch", "pytorch"}:
        return "torch"
    if backend in {"cuda", "fused"}:
        return "cuda"
    raise ValueError(f"Unsupported GSTEP FPS backend: {backend!r}")


def _sim_matrix_fits(device: torch.device, num_tokens: int) -> bool:
    required_bytes = int(num_tokens) * int(num_tokens) * 4
    hard_limit = 1024 * 1024 * 1024
    if required_bytes > hard_limit:
        return False
    try:
        free_bytes, _ = torch.cuda.mem_get_info(device)
    except Exception:
        return True
    return required_bytes <= int(free_bytes * 0.35)


def _select_with_torch(
    x: torch.Tensor,
    rho_term: torch.Tensor,
    *,
    total_budget: int,
    first: torch.Tensor,
    alpha: float,
    eps: float,
    sim_matrix: torch.Tensor | None = None,
) -> torch.Tensor:
    num_tokens = int(x.shape[0])
    selected = torch.empty((total_budget,), device=x.device, dtype=torch.long)
    selected_mask = torch.zeros((num_tokens,), device=x.device, dtype=torch.bool)
    min_dists = torch.full(
        (num_tokens,), float("inf"), device=x.device, dtype=torch.float32
    )

    selected[0] = first
    selected_mask[first] = True
    current = first
    for step in range(1, total_budget):
        if sim_matrix is None:
            similarity = torch.matmul(x, x[current])
        else:
            similarity = sim_matrix[current]
        distance = (1.0 - similarity).clamp_min(0.0).to(dtype=torch.float32)
        min_dists = torch.minimum(min_dists, distance)
        scores = alpha * torch.log(min_dists + eps) + rho_term
        scores[selected_mask] = -float("inf")
        current = torch.argmax(scores)
        selected[step] = current
        selected_mask[current] = True
    return selected


def _select_with_cuda(
    x: torch.Tensor,
    rho_term: torch.Tensor,
    *,
    total_budget: int,
    first: torch.Tensor,
    alpha: float,
    eps: float,
) -> torch.Tensor:
    from .cuda_fps import ensure_extension_loaded, fps_select_from_similarity

    ensure_extension_loaded()
    x_fp32 = x.to(dtype=torch.float32)
    sim_matrix = torch.matmul(x_fp32, x_fp32.transpose(0, 1)).contiguous()
    return fps_select_from_similarity(
        sim_matrix=sim_matrix,
        rho_term=rho_term,
        total_budget=total_budget,
        first=int(first.item()),
        alpha=alpha,
        eps=eps,
    )


def density_guided_fps_select(
    flat_feat: torch.Tensor,
    rho: torch.Tensor,
    *,
    total_budget: int,
    alpha: float,
    eps: float,
    backend: str = "auto",
) -> tuple[torch.Tensor, str]:
    """Select tokens by combining feature-space coverage and density."""
    num_tokens = int(flat_feat.shape[0])
    if rho.ndim != 1 or int(rho.shape[0]) != num_tokens:
        raise ValueError("rho must be a 1D tensor aligned with flat_feat")

    flat_safe = torch.where(
        torch.isfinite(flat_feat), flat_feat, torch.zeros_like(flat_feat)
    )
    x = F.normalize(flat_safe, dim=-1, eps=eps).contiguous()
    rho_safe = torch.where(torch.isfinite(rho), rho, torch.zeros_like(rho)).clamp_min(
        0.0
    )
    rho_term = (1.0 - alpha) * torch.log(rho_safe.to(dtype=torch.float32) + eps)
    first = torch.argmax(rho_safe)

    backend = _normalized_backend(backend)
    can_use_cuda = x.is_cuda and _sim_matrix_fits(x.device, num_tokens)
    if backend in {"auto", "cuda"} and can_use_cuda:
        try:
            selected = _select_with_cuda(
                x,
                rho_term,
                total_budget=total_budget,
                first=first,
                alpha=alpha,
                eps=eps,
            )
            return torch.sort(selected.to(dtype=torch.long)).values, "cuda"
        except Exception as exc:
            if backend == "cuda":
                raise RuntimeError(
                    "The requested GSTEP CUDA FPS backend could not be loaded"
                ) from exc
            if os.getenv("GSTEP_DEBUG", "0") == "1":
                print(
                    f"[GSTEP] CUDA FPS unavailable ({type(exc).__name__}); using PyTorch.",
                    flush=True,
                )
    elif backend == "cuda":
        raise RuntimeError(
            "The GSTEP CUDA FPS backend requires CUDA and enough memory for the similarity matrix"
        )

    selected = _select_with_torch(
        x,
        rho_term,
        total_budget=total_budget,
        first=first,
        alpha=alpha,
        eps=eps,
    )
    return torch.sort(selected).values, "torch"
