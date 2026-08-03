"""Lazy loader for the optional GSTEP CUDA FPS extension."""

from __future__ import annotations

import os
import threading
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

_EXTENSION_LOCK = threading.Lock()
_EXTENSION = None
_EXTENSION_ERROR: Exception | None = None


def ensure_extension_loaded():
    global _EXTENSION, _EXTENSION_ERROR
    if _EXTENSION is not None:
        return _EXTENSION
    if _EXTENSION_ERROR is not None:
        raise RuntimeError(
            "A previous GSTEP CUDA extension build failed"
        ) from _EXTENSION_ERROR

    with _EXTENSION_LOCK:
        if _EXTENSION is not None:
            return _EXTENSION
        if _EXTENSION_ERROR is not None:
            raise RuntimeError(
                "A previous GSTEP CUDA extension build failed"
            ) from _EXTENSION_ERROR

        module_dir = Path(__file__).resolve().parent
        sources = [
            str(module_dir / "csrc" / "fps_lookup.cpp"),
            str(module_dir / "csrc" / "fps_lookup_cuda.cu"),
        ]
        build_dir_env = os.getenv("GSTEP_EXTENSION_DIR", "").strip()
        build_dir = None
        if build_dir_env:
            build_dir_path = Path(build_dir_env).expanduser()
            build_dir_path.mkdir(parents=True, exist_ok=True)
            build_dir = str(build_dir_path)
        try:
            _EXTENSION = load(
                name="gstep_fps_lookup_ext",
                sources=sources,
                extra_cflags=["-O3"],
                extra_cuda_cflags=["-O3"],
                with_cuda=True,
                verbose=os.getenv("GSTEP_EXTENSION_VERBOSE", "0") == "1",
                build_directory=build_dir,
            )
        except Exception as exc:
            _EXTENSION_ERROR = exc
            raise
        return _EXTENSION


def fps_select_from_similarity(
    *,
    sim_matrix: torch.Tensor,
    rho_term: torch.Tensor,
    total_budget: int,
    first: int,
    alpha: float,
    eps: float,
) -> torch.Tensor:
    extension = ensure_extension_loaded()
    return extension.fps_select_from_similarity(
        sim_matrix,
        rho_term,
        int(total_budget),
        int(first),
        float(alpha),
        float(eps),
    )
