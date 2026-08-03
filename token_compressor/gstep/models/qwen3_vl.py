"""Qwen3-VL integration for GSTEP.

GSTEP ranks spatial merge units with mean-pooled pre-merger features, then
applies the retained indices to Qwen3-VL's native post-merger video embeddings
and every aligned DeepStack stream. Compression is video-only, batch-size-one,
and prefill-only.
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence, Union

import torch
from torch import Tensor
from transformers.cache_utils import Cache
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModelOutputWithPast
from transformers.utils import is_torchdynamo_compiling

from token_compressor.gstep import gstep_select_indices


_GSTEP_LOG_EMITS = 0


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return float(default)
    try:
        return float(raw)
    except ValueError:
        return float(default)


def _compressor_enabled() -> bool:
    return os.getenv("COMPRESSOR", "").strip().lower() == "gstep"


def _is_prefill(past_key_values: Optional[Cache]) -> bool:
    if past_key_values is None:
        return True
    if not hasattr(past_key_values, "get_seq_length"):
        return False
    try:
        return int(past_key_values.get_seq_length()) == 0
    except Exception:
        return False


def _log_once(message: str) -> None:
    global _GSTEP_LOG_EMITS
    if os.getenv("GSTEP_LOG_ONCE", "1") != "1":
        return
    if os.getenv("LOCAL_RANK", os.getenv("RANK", "0")) != "0":
        return
    try:
        limit = int(os.getenv("GSTEP_LOG_LIMIT", "1"))
    except ValueError:
        limit = 1
    if _GSTEP_LOG_EMITS >= limit:
        return
    _GSTEP_LOG_EMITS += 1
    print(f"[GSTEP] {message}", flush=True)


def _patch_merger_for_premerge_mean(model) -> None:
    """Capture one pre-merger mean feature for every serving token."""
    visual = getattr(model, "visual", None)
    merger = getattr(visual, "merger", None) if visual is not None else None
    if merger is None or hasattr(merger, "_gstep_original_forward"):
        return

    original_forward = merger.forward
    merge_unit = int(
        getattr(
            visual,
            "spatial_merge_unit",
            int(getattr(visual, "spatial_merge_size", 2)) ** 2,
        )
    )
    merge_unit = max(1, merge_unit)

    def forward_with_capture(x: Tensor, *args, **kwargs):
        if getattr(merger, "_gstep_capture_premerge_mean", False):
            try:
                merger._gstep_last_premerge_mean = x.reshape(
                    -1, merge_unit, x.shape[-1]
                ).mean(dim=1)
            except (RuntimeError, ValueError):
                merger._gstep_last_premerge_mean = None
        return original_forward(x, *args, **kwargs)

    merger._gstep_original_forward = original_forward
    merger._gstep_merge_unit = merge_unit
    merger._gstep_capture_premerge_mean = False
    merger._gstep_last_premerge_mean = None
    merger.forward = forward_with_capture


def _capture_video_features(
    model,
    pixel_values_videos: Tensor,
    video_grid_thw: Tensor,
) -> tuple[Sequence[Tensor], Optional[Sequence[Tensor]], Optional[Tensor]]:
    """Run Qwen3-VL vision and capture its aligned selection features."""
    _patch_merger_for_premerge_mean(model)
    merger = getattr(getattr(model, "visual", None), "merger", None)
    captured = None
    if merger is not None:
        merger._gstep_last_premerge_mean = None
        merger._gstep_capture_premerge_mean = True
    try:
        video_outputs = model.get_video_features(pixel_values_videos, video_grid_thw)
        if not isinstance(video_outputs, (tuple, list)) or len(video_outputs) != 2:
            raise RuntimeError(
                "Qwen3-VL get_video_features must return "
                "(video_embeds, deepstack_video_embeds)"
            )
        if merger is not None:
            captured = getattr(merger, "_gstep_last_premerge_mean", None)
    finally:
        if merger is not None:
            merger._gstep_capture_premerge_mean = False
            merger._gstep_last_premerge_mean = None

    selection_features = captured if isinstance(captured, Tensor) else None
    return video_outputs[0], video_outputs[1], selection_features


def _concatenate_features(features: Union[Tensor, Sequence[Tensor]]) -> Tensor:
    if isinstance(features, Tensor):
        return features
    if not isinstance(features, (tuple, list)) or not features:
        raise RuntimeError("Qwen3-VL returned an empty visual feature sequence")
    return torch.cat(tuple(features), dim=0)


def _deepstack_is_aligned(
    deepstack_video_embeds: Optional[Sequence[Tensor]],
    expected_tokens: int,
) -> bool:
    if deepstack_video_embeds is None:
        return True
    if not isinstance(deepstack_video_embeds, (tuple, list)):
        return False
    return all(
        isinstance(layer, Tensor)
        and layer.ndim >= 2
        and int(layer.shape[0]) == expected_tokens
        for layer in deepstack_video_embeds
    )


def _select_video_indices(
    selection_features: Tensor,
    video_grid_thw: Tensor,
    split_sizes: Sequence[int],
    *,
    merge_size: int,
    keep_ratio: float,
    sigma_t: float,
    alpha: float,
    eps: float,
    fps_backend: str,
) -> tuple[Tensor, set[str]]:
    """Select post-merger index positions independently for each video."""
    selection_splits = torch.split(selection_features, list(split_sizes))
    kept_indices: List[Tensor] = []
    backends: set[str] = set()
    offset = 0

    for grid, segment_features in zip(video_grid_thw, selection_splits):
        total_tokens = int(segment_features.shape[0])
        temporal, height, width = [int(value) for value in grid.tolist()]
        frame_token_len = (height * width) // (merge_size**2)

        if total_tokens <= 0:
            keep_local = torch.empty(
                (0,), device=segment_features.device, dtype=torch.long
            )
        elif (
            temporal <= 0
            or frame_token_len <= 0
            or temporal * frame_token_len != total_tokens
        ):
            keep_local = torch.arange(
                total_tokens, device=segment_features.device, dtype=torch.long
            )
            backends.add("identity")
        else:
            budget = max(1, min(int(round(total_tokens * keep_ratio)), total_tokens))
            backend_info: dict[str, str] = {}
            # The paper's Qwen path evaluates pre-merger proxy geometry in FP32.
            keep_local = gstep_select_indices(
                segment_features.to(dtype=torch.float32),
                frame_token_len,
                total_budget=budget,
                sigma_t=sigma_t,
                alpha=alpha,
                eps=eps,
                fps_backend=fps_backend,
                backend_info=backend_info,
            )
            keep_local = torch.sort(keep_local.to(dtype=torch.long)).values
            backends.add(backend_info.get("fps_backend", fps_backend))

        kept_indices.append(keep_local + offset)
        offset += total_tokens

    if not kept_indices:
        return torch.empty(
            (0,), device=selection_features.device, dtype=torch.long
        ), backends
    return torch.sort(torch.cat(kept_indices)).values, backends


def Qwen3VLModel_forward(
    self,
    input_ids: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Cache] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    pixel_values: Optional[torch.Tensor] = None,
    pixel_values_videos: Optional[torch.FloatTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs,
) -> Union[tuple, Qwen3VLModelOutputWithPast]:
    """Run Qwen3-VL with prefill-only GSTEP video-token pruning."""
    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

    prefill_stage = _is_prefill(past_key_values)
    if prefill_stage:
        self._gstep_last_prefill_pruned_tokens = 0

    if inputs_embeds is None:
        inputs_embeds = self.get_input_embeddings()(input_ids)

    image_mask = None
    video_mask = None
    deepstack_image_embeds = None
    deepstack_video_embeds = None
    selection_video_features: Optional[Tensor] = None
    video_embeds: Optional[Tensor] = None

    if pixel_values is not None:
        image_embeds, deepstack_image_embeds = self.get_image_features(
            pixel_values, image_grid_thw
        )
        image_embeds = _concatenate_features(image_embeds).to(
            inputs_embeds.device, inputs_embeds.dtype
        )
        image_mask, _ = self.get_placeholder_mask(
            input_ids,
            inputs_embeds=inputs_embeds,
            image_features=image_embeds,
        )
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

    if pixel_values_videos is not None:
        should_capture = (
            _compressor_enabled()
            and prefill_stage
            and video_grid_thw is not None
            and inputs_embeds.shape[0] == 1
        )
        if should_capture:
            (
                video_feature_chunks,
                deepstack_video_embeds,
                selection_video_features,
            ) = _capture_video_features(
                self,
                pixel_values_videos,
                video_grid_thw,
            )
        else:
            video_outputs = self.get_video_features(pixel_values_videos, video_grid_thw)
            if not isinstance(video_outputs, (tuple, list)) or len(video_outputs) != 2:
                raise RuntimeError(
                    "Qwen3-VL get_video_features must return "
                    "(video_embeds, deepstack_video_embeds)"
                )
            video_feature_chunks, deepstack_video_embeds = video_outputs

        video_embeds = _concatenate_features(video_feature_chunks).to(
            inputs_embeds.device, inputs_embeds.dtype
        )
        if selection_video_features is not None:
            selection_video_features = selection_video_features.to(inputs_embeds.device)
        _, video_mask = self.get_placeholder_mask(
            input_ids,
            inputs_embeds=inputs_embeds,
            video_features=video_embeds,
        )
        inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

    if position_ids is None:
        attention_mask_tensor = (
            attention_mask
            if not isinstance(attention_mask, dict)
            else attention_mask.get("full_attention")
        )
        if attention_mask_tensor is not None and attention_mask_tensor.ndim == 4:
            attention_mask_tensor = torch.diagonal(
                attention_mask_tensor[:, 0], dim1=1, dim2=2
            )
            if attention_mask_tensor.dtype.is_floating_point:
                attention_mask_tensor = (
                    attention_mask_tensor / torch.finfo(attention_mask_tensor.dtype).min
                )
                attention_mask_tensor = (1.0 - attention_mask_tensor).int()

        prefill_compiled_stage = is_torchdynamo_compiling() and (
            (input_ids is not None and input_ids.shape[1] != 1)
            or (inputs_embeds is not None and inputs_embeds.shape[1] != 1)
        )
        prefill_noncompiled_stage = not is_torchdynamo_compiling() and (
            (cache_position is not None and cache_position[0] == 0) or prefill_stage
        )
        if (
            prefill_compiled_stage or prefill_noncompiled_stage
        ) or self.rope_deltas is None:
            position_ids, rope_deltas = self.get_rope_index(
                input_ids,
                image_grid_thw,
                video_grid_thw,
                attention_mask=attention_mask_tensor,
            )
            self.rope_deltas = rope_deltas
        else:
            batch_size, seq_length, _ = inputs_embeds.shape
            delta = (
                (cache_position[0] + self.rope_deltas).to(inputs_embeds.device)
                if cache_position is not None
                else 0
            )
            position_ids = torch.arange(seq_length, device=inputs_embeds.device)
            position_ids = position_ids.view(1, -1).expand(batch_size, -1)
            if cache_position is not None:
                delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
            position_ids = position_ids.add(delta)
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

    compression_on = (
        _compressor_enabled()
        and prefill_stage
        and pixel_values_videos is not None
        and video_grid_thw is not None
        and video_mask is not None
        and video_embeds is not None
        and inputs_embeds.shape[0] == 1
        and bool(video_mask[0, :, 0].any().item())
    )

    split_sizes: List[int] = []
    video_token_positions: Optional[Tensor] = None
    if compression_on:
        merge_size = int(self.visual.spatial_merge_size)
        split_sizes = [
            int(value)
            for value in (video_grid_thw.prod(-1) // (merge_size**2)).tolist()
        ]
        expected_tokens = sum(split_sizes)
        video_token_positions = video_mask[0, :, 0].nonzero(as_tuple=False).squeeze(-1)
        aligned = (
            expected_tokens == int(video_embeds.shape[0])
            and expected_tokens == int(video_token_positions.numel())
            and selection_video_features is not None
            and expected_tokens == int(selection_video_features.shape[0])
            and _deepstack_is_aligned(deepstack_video_embeds, expected_tokens)
        )
        if not aligned:
            _log_once(
                "selection, serving, placeholder, or DeepStack features are not "
                "aligned; using the unpruned video sequence"
            )
            compression_on = False

    if compression_on:
        keep_ratio = min(1.0, max(0.0, _env_float("R_RATIO", 0.25)))
        sigma_t = _env_float("GSTEP_SIGMA_T", 1.0)
        alpha = _env_float("GSTEP_ALPHA", 0.5)
        eps = _env_float("GSTEP_EPS", 1e-6)
        fps_backend = os.getenv("GSTEP_FPS_BACKEND", "torch").strip().lower() or "torch"

        kept_video_indices, backends = _select_video_indices(
            selection_video_features,
            video_grid_thw,
            split_sizes,
            merge_size=merge_size,
            keep_ratio=keep_ratio,
            sigma_t=sigma_t,
            alpha=alpha,
            eps=eps,
            fps_backend=fps_backend,
        )

        original_video_tokens = int(video_token_positions.numel())
        kept_video_tokens = int(kept_video_indices.numel())
        if kept_video_tokens < original_video_tokens:
            kept_video_embeds = video_embeds.index_select(0, kept_video_indices)
            if deepstack_video_embeds is not None:
                deepstack_video_embeds = [
                    layer.index_select(0, kept_video_indices)
                    for layer in deepstack_video_embeds
                ]

            kept_video_positions = video_token_positions.index_select(
                0, kept_video_indices
            )
            all_positions = torch.arange(
                inputs_embeds.shape[1], device=inputs_embeds.device
            )
            non_video_positions = all_positions[~video_mask[0, :, 0]]
            keep_token_indices = (
                torch.cat((non_video_positions, kept_video_positions)).sort().values
            )

            original_seq_len = int(inputs_embeds.shape[1])
            new_seq_len = int(keep_token_indices.numel())
            inputs_embeds = inputs_embeds.index_select(1, keep_token_indices)
            if input_ids is not None:
                input_ids = input_ids.index_select(1, keep_token_indices)
            if isinstance(position_ids, Tensor):
                position_ids = position_ids.index_select(-1, keep_token_indices)
            if image_mask is not None:
                image_mask = image_mask.index_select(1, keep_token_indices)
            video_mask = video_mask.index_select(1, keep_token_indices)

            # The tested Qwen3-VL path rebuilds its causal mask for the shorter
            # input while preserving the model's native RoPE/cache behavior.
            attention_mask = None
            inputs_embeds = inputs_embeds.masked_scatter(
                video_mask,
                kept_video_embeds.to(
                    device=inputs_embeds.device, dtype=inputs_embeds.dtype
                ),
            )

            self._gstep_last_prefill_pruned_tokens = original_seq_len - new_seq_len
            keep_fraction = kept_video_tokens / max(original_video_tokens, 1)
            _log_once(
                f"Qwen3-VL prefill: video_tokens "
                f"{original_video_tokens}->{kept_video_tokens} "
                f"(keep={keep_fraction:.3f}, R_RATIO={keep_ratio}); "
                f"seq_len {original_seq_len}->{new_seq_len}; "
                f"selection=premerger_mean serving=postmerger "
                f"deepstack=synchronized sigma_t={sigma_t} alpha={alpha} "
                f"fps_backend={','.join(sorted(backends))}"
            )

    visual_pos_masks = None
    deepstack_visual_embeds = None
    if image_mask is not None and video_mask is not None:
        image_mask_compact = image_mask[..., 0]
        video_mask_compact = video_mask[..., 0]
        visual_pos_masks = image_mask_compact | video_mask_compact
        deepstack_visual_embeds = []
        image_mask_joint = image_mask_compact[visual_pos_masks]
        video_mask_joint = video_mask_compact[visual_pos_masks]
        for image_embed, video_embed in zip(
            deepstack_image_embeds, deepstack_video_embeds
        ):
            embed_joint = image_embed.new_zeros(
                visual_pos_masks.sum(), image_embed.shape[-1]
            ).to(image_embed.device)
            embed_joint[image_mask_joint, :] = image_embed
            embed_joint[video_mask_joint, :] = video_embed
            deepstack_visual_embeds.append(embed_joint)
    elif image_mask is not None:
        visual_pos_masks = image_mask[..., 0]
        deepstack_visual_embeds = deepstack_image_embeds
    elif video_mask is not None:
        visual_pos_masks = video_mask[..., 0]
        deepstack_visual_embeds = deepstack_video_embeds

    outputs = self.language_model(
        input_ids=None,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        cache_position=cache_position,
        visual_pos_masks=visual_pos_masks,
        deepstack_visual_embeds=deepstack_visual_embeds,
        **kwargs,
    )

    return Qwen3VLModelOutputWithPast(
        last_hidden_state=outputs.last_hidden_state,
        past_key_values=outputs.past_key_values,
        rope_deltas=self.rope_deltas,
    )
