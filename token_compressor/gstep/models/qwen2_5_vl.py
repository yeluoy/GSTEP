"""Qwen2.5-VL integration for GSTEP.

Qwen2.5-VL exposes two aligned visual spaces. GSTEP scores mean-pooled
pre-merger features after restoring the model's original token order, then
uses the selected indices to prune the post-merger embeddings served to the
language model. Compression is applied only during single-sample prefill.
"""

from __future__ import annotations

import os
from typing import List, Optional, Union

import torch
from torch import Tensor
from transformers.cache_utils import Cache
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLModelOutputWithPast,
    is_torchdynamo_compiling,
)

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


def _normalize_qwen25_position_ids(position_ids: Optional[Tensor]) -> Optional[Tensor]:
    """Keep only Qwen2.5-VL's three MRoPE axes."""
    if (
        isinstance(position_ids, Tensor)
        and position_ids.ndim == 3
        and position_ids.shape[0] > 3
    ):
        return position_ids[-3:, ...]
    return position_ids


def _patch_merger_for_premerge_mean(model) -> None:
    """Capture one mean feature for every post-merger token."""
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
                merger._gstep_last_premerge_mean_window_order = x.reshape(
                    -1, merge_unit, x.shape[-1]
                ).mean(dim=1)
            except (RuntimeError, ValueError):
                merger._gstep_last_premerge_mean_window_order = None
        return original_forward(x, *args, **kwargs)

    merger._gstep_original_forward = original_forward
    merger._gstep_merge_unit = merge_unit
    merger._gstep_capture_premerge_mean = False
    merger._gstep_last_premerge_mean_window_order = None
    merger.forward = forward_with_capture


def _restore_original_token_order(
    model, grid_thw: Tensor, window_order_feat: Tensor
) -> Tensor:
    """Undo Qwen2.5-VL's window packing before GSTEP interprets (T, N, D)."""
    visual = getattr(model, "visual", None)
    if visual is None or not hasattr(visual, "get_window_index"):
        return window_order_feat
    try:
        window_index, _ = visual.get_window_index(grid_thw)
        reverse_indices = torch.argsort(window_index).to(window_order_feat.device)
        if int(reverse_indices.numel()) != int(window_order_feat.shape[0]):
            return window_order_feat
        return window_order_feat.index_select(0, reverse_indices)
    except Exception:
        return window_order_feat


def _capture_video_features(
    model,
    pixel_values_videos: Tensor,
    video_grid_thw: Tensor,
) -> tuple[Tensor, Optional[Tensor]]:
    _patch_merger_for_premerge_mean(model)
    merger = getattr(getattr(model, "visual", None), "merger", None)
    if merger is not None:
        merger._gstep_last_premerge_mean_window_order = None
        merger._gstep_capture_premerge_mean = True
    try:
        video_features = model.get_video_features(pixel_values_videos, video_grid_thw)
    finally:
        if merger is not None:
            merger._gstep_capture_premerge_mean = False

    if isinstance(video_features, (list, tuple)):
        video_features = torch.cat(video_features, dim=0)

    selection_features = None
    if merger is not None:
        captured = getattr(merger, "_gstep_last_premerge_mean_window_order", None)
        merger._gstep_last_premerge_mean_window_order = None
        if isinstance(captured, Tensor):
            selection_features = _restore_original_token_order(
                model, video_grid_thw, captured
            )
    return video_features, selection_features


def Qwen2_5_VLModel_forward(
    self,
    input_ids: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Cache] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    pixel_values: Optional[torch.Tensor] = None,
    pixel_values_videos: Optional[torch.FloatTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    rope_deltas: Optional[torch.LongTensor] = None,
    cache_position: Optional[torch.LongTensor] = None,
    second_per_grid_ts: Optional[torch.Tensor] = None,
    **kwargs,
) -> Union[tuple, Qwen2_5_VLModelOutputWithPast]:
    """Run Qwen2.5-VL with prefill-only GSTEP video-token pruning."""
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("Specify exactly one of input_ids or inputs_embeds")

    prefill_stage = _is_prefill(past_key_values)
    if prefill_stage:
        self._gstep_last_prefill_pruned_tokens = 0

    output_attentions = (
        output_attentions
        if output_attentions is not None
        else self.config.output_attentions
    )
    output_hidden_states = (
        output_hidden_states
        if output_hidden_states is not None
        else self.config.output_hidden_states
    )
    return_dict = (
        return_dict if return_dict is not None else self.config.use_return_dict
    )

    if inputs_embeds is None:
        inputs_embeds = self.get_input_embeddings()(input_ids)

    video_mask: Optional[Tensor] = None
    selection_video_feat: Optional[Tensor] = None
    video_embeds: Optional[Tensor] = None

    if pixel_values is not None:
        image_embeds = self.get_image_features(pixel_values, image_grid_thw)
        if isinstance(image_embeds, (list, tuple)):
            image_embeds = torch.cat(image_embeds, dim=0)
        image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
        image_mask, _ = self.get_placeholder_mask(
            input_ids,
            inputs_embeds=inputs_embeds,
            image_features=image_embeds,
        )
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

    if pixel_values_videos is not None:
        if video_grid_thw is not None:
            video_embeds, selection_video_feat = _capture_video_features(
                self,
                pixel_values_videos,
                video_grid_thw,
            )
        else:
            video_embeds = self.get_video_features(pixel_values_videos, video_grid_thw)
            if isinstance(video_embeds, (list, tuple)):
                video_embeds = torch.cat(video_embeds, dim=0)

        video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
        if selection_video_feat is not None:
            selection_video_feat = selection_video_feat.to(inputs_embeds.device)
        _, video_mask = self.get_placeholder_mask(
            input_ids,
            inputs_embeds=inputs_embeds,
            video_features=video_embeds,
        )
        inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

    if position_ids is None:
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
                second_per_grid_ts=second_per_grid_ts,
                attention_mask=attention_mask,
            )
            self.rope_deltas = rope_deltas
        else:
            batch_size, seq_length, _ = inputs_embeds.shape
            position_ids = torch.arange(seq_length, device=inputs_embeds.device)
            position_ids = position_ids.view(1, 1, -1).expand(3, batch_size, -1)
            if cache_position is not None:
                delta = (cache_position[0] + self.rope_deltas).to(inputs_embeds.device)
            else:
                delta = torch.zeros(
                    (batch_size, seq_length), device=inputs_embeds.device
                )
            delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=1)
            position_ids = position_ids + delta.to(position_ids.device)

    position_ids = _normalize_qwen25_position_ids(position_ids)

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

    if compression_on:
        merge_size = int(self.visual.spatial_merge_size)
        split_sizes = [
            int(value)
            for value in (video_grid_thw.prod(-1) // (merge_size**2)).tolist()
        ]
        video_token_positions = video_mask[0, :, 0].nonzero(as_tuple=False).squeeze(-1)
        expected_tokens = sum(split_sizes)
        if (
            expected_tokens != int(video_embeds.shape[0])
            or expected_tokens != int(video_token_positions.numel())
            or selection_video_feat is None
            or expected_tokens != int(selection_video_feat.shape[0])
        ):
            _log_once(
                "pre-merger selection features are not aligned; using the unpruned video sequence"
            )
            compression_on = False

    if compression_on:
        keep_ratio = min(1.0, max(0.0, _env_float("R_RATIO", 0.25)))
        sigma_t = _env_float("GSTEP_SIGMA_T", 1.0)
        alpha = _env_float("GSTEP_ALPHA", 0.5)
        eps = _env_float("GSTEP_EPS", 1e-6)
        fps_backend = os.getenv("GSTEP_FPS_BACKEND", "torch").strip().lower() or "torch"

        video_splits = torch.split(video_embeds, split_sizes)
        selection_splits = torch.split(selection_video_feat, split_sizes)
        kept_indices: List[Tensor] = []
        kept_video_chunks: List[Tensor] = []
        backends: set[str] = set()
        offset = 0

        for grid, serving_feat, selection_feat in zip(
            video_grid_thw, video_splits, selection_splits
        ):
            total_tokens = int(serving_feat.shape[0])
            temporal, height, width = [int(value) for value in grid.tolist()]
            frame_token_len = (height * width) // (merge_size**2)

            if total_tokens <= 0:
                keep_local = torch.empty(
                    (0,), device=serving_feat.device, dtype=torch.long
                )
            elif (
                temporal <= 0
                or frame_token_len <= 0
                or temporal * frame_token_len != total_tokens
            ):
                keep_local = torch.arange(
                    total_tokens, device=serving_feat.device, dtype=torch.long
                )
                backends.add("identity")
            else:
                budget = max(
                    1, min(int(round(total_tokens * keep_ratio)), total_tokens)
                )
                backend_info: dict[str, str] = {}
                # The paper's Qwen path evaluates pre-merger proxy geometry in FP32.
                keep_local = gstep_select_indices(
                    selection_feat.to(dtype=torch.float32),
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
            kept_video_chunks.append(serving_feat.index_select(0, keep_local))
            offset += total_tokens

        kept_indices_tensor = torch.sort(torch.cat(kept_indices)).values
        kept_video_embeds = torch.cat(kept_video_chunks, dim=0)
        kept_video_positions = video_token_positions.index_select(
            0, kept_indices_tensor
        )
        all_positions = torch.arange(
            inputs_embeds.shape[1], device=inputs_embeds.device
        )
        non_video_positions = all_positions[~video_mask[0, :, 0]]
        keep_token_indices = (
            torch.cat((non_video_positions, kept_video_positions)).sort().values
        )

        original_video_tokens = int(video_token_positions.numel())
        kept_video_tokens = int(kept_indices_tensor.numel())
        original_seq_len = int(inputs_embeds.shape[1])
        new_seq_len = int(keep_token_indices.numel())

        inputs_embeds = inputs_embeds.index_select(1, keep_token_indices)
        if input_ids is not None:
            input_ids = input_ids.index_select(1, keep_token_indices)
        if attention_mask is not None:
            if attention_mask.ndim == 2:
                attention_mask = attention_mask.index_select(1, keep_token_indices)
            elif attention_mask.ndim == 4:
                attention_mask = attention_mask.index_select(2, keep_token_indices)
                attention_mask = attention_mask.index_select(3, keep_token_indices)
        if isinstance(position_ids, Tensor):
            position_ids = position_ids.index_select(-1, keep_token_indices)
        position_ids = _normalize_qwen25_position_ids(position_ids)

        video_mask = video_mask.index_select(1, keep_token_indices)
        inputs_embeds = inputs_embeds.masked_scatter(
            video_mask,
            kept_video_embeds.to(
                device=inputs_embeds.device, dtype=inputs_embeds.dtype
            ),
        )

        pruned_tokens = max(0, original_seq_len - new_seq_len)
        self._gstep_last_prefill_pruned_tokens = pruned_tokens
        if pruned_tokens > 0 and self.rope_deltas is not None:
            self.rope_deltas = self.rope_deltas + pruned_tokens
        cache_position = torch.arange(
            new_seq_len, device=inputs_embeds.device, dtype=torch.long
        )

        keep_fraction = kept_video_tokens / max(original_video_tokens, 1)
        _log_once(
            f"Qwen2.5-VL prefill: video_tokens {original_video_tokens}->{kept_video_tokens} "
            f"(keep={keep_fraction:.3f}, R_RATIO={keep_ratio}); seq_len {original_seq_len}->{new_seq_len}; "
            f"selection=premerger_mean serving=postmerger sigma_t={sigma_t} alpha={alpha} "
            f"fps_backend={','.join(sorted(backends))}"
        )

    outputs = self.language_model(
        input_ids=None,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        return_dict=True,
        cache_position=cache_position,
        **kwargs,
    )

    output = Qwen2_5_VLModelOutputWithPast(
        last_hidden_state=outputs.last_hidden_state,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        rope_deltas=self.rope_deltas,
    )
    return output if return_dict else output.to_tuple()


def Qwen2_5_VLForConditionalGeneration_prepare_inputs_for_generation(
    self,
    input_ids,
    past_key_values=None,
    attention_mask=None,
    inputs_embeds=None,
    cache_position=None,
    position_ids=None,
    use_cache=True,
    pixel_values=None,
    pixel_values_videos=None,
    image_grid_thw=None,
    video_grid_thw=None,
    second_per_grid_ts=None,
    **kwargs,
):
    """Align decode state with the shortened GSTEP prefill cache."""
    prepared = self._gstep_original_prepare_inputs_for_generation(
        input_ids=input_ids,
        past_key_values=past_key_values,
        attention_mask=attention_mask,
        inputs_embeds=inputs_embeds,
        cache_position=cache_position,
        position_ids=position_ids,
        use_cache=use_cache,
        pixel_values=pixel_values,
        pixel_values_videos=pixel_values_videos,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        second_per_grid_ts=second_per_grid_ts,
        **kwargs,
    )

    pruned_tokens = int(
        getattr(self.model, "_gstep_last_prefill_pruned_tokens", 0) or 0
    )
    if past_key_values is None or pruned_tokens <= 0:
        return prepared

    past_len: Optional[int] = None
    if hasattr(past_key_values, "get_seq_length"):
        try:
            past_len = int(past_key_values.get_seq_length())
        except Exception:
            past_len = None
    if (
        past_len is None
        and isinstance(cache_position, Tensor)
        and cache_position.numel() > 0
    ):
        past_len = int(cache_position[0].item()) - pruned_tokens
    if past_len is None or past_len < 0:
        return prepared

    current_length = 1
    if isinstance(prepared.get("input_ids"), Tensor):
        current_length = int(prepared["input_ids"].shape[1])
    elif isinstance(prepared.get("inputs_embeds"), Tensor):
        current_length = int(prepared["inputs_embeds"].shape[1])
    keep_length = past_len + current_length

    reference_cache = prepared.get("cache_position", cache_position)
    reference_device = input_ids.device if isinstance(input_ids, Tensor) else None
    reference_dtype = torch.long
    if isinstance(reference_cache, Tensor):
        reference_device = reference_cache.device
        reference_dtype = reference_cache.dtype
    prepared["cache_position"] = torch.tensor(
        [past_len],
        device=reference_device,
        dtype=reference_dtype,
    )

    prepared_attention = prepared.get("attention_mask", attention_mask)
    if isinstance(prepared_attention, Tensor) and prepared_attention.ndim == 2:
        prepared["attention_mask"] = prepared_attention[:, -keep_length:]
    prepared["position_ids"] = None
    return prepared
