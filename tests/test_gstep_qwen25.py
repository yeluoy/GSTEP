import os
import types
import unittest
from unittest.mock import patch

import torch

from token_compressor.gstep.models.qwen2_5_vl import (
    Qwen2_5_VLForConditionalGeneration_prepare_inputs_for_generation,
    Qwen2_5_VLModel_forward,
    _normalize_qwen25_position_ids,
    _patch_merger_for_premerge_mean,
    _restore_original_token_order,
)


class DummyCache:
    def __init__(self, length):
        self.length = length

    def get_seq_length(self):
        return self.length


class DummyMerger:
    def forward(self, features):
        return features


class DummyVisual:
    spatial_merge_size = 2
    spatial_merge_unit = 4

    def __init__(self):
        self.merger = DummyMerger()

    def get_window_index(self, grid_thw):
        return torch.tensor([2, 0, 3, 1]), []


class DummyForwardMerger:
    def forward(self, features):
        return features.reshape(-1, 4, features.shape[-1]).mean(dim=1)


class DummyForwardVisual:
    spatial_merge_size = 2
    spatial_merge_unit = 4

    def __init__(self):
        self.merger = DummyForwardMerger()

    def get_window_index(self, grid_thw):
        token_count = int(grid_thw.prod().item()) // self.spatial_merge_unit
        return torch.arange(token_count), []


class DummyLanguageModel:
    def __init__(self):
        self.last_call = None

    def __call__(self, **kwargs):
        self.last_call = kwargs
        return types.SimpleNamespace(
            last_hidden_state=kwargs["inputs_embeds"],
            past_key_values="cache",
            hidden_states=None,
            attentions=None,
        )


class DummyQwen25Model:
    def __init__(self, features):
        self.visual = DummyForwardVisual()
        self.features = features
        self.embedding = torch.nn.Embedding(128, features.shape[-1])
        self.language_model = DummyLanguageModel()
        self.rope_deltas = None
        self.config = types.SimpleNamespace(
            output_attentions=False,
            output_hidden_states=False,
            use_return_dict=True,
            video_token_id=99,
        )

    def get_input_embeddings(self):
        return self.embedding

    def get_video_features(self, pixel_values_videos, video_grid_thw):
        return self.visual.merger.forward(self.features)

    def get_placeholder_mask(
        self,
        input_ids,
        inputs_embeds,
        image_features=None,
        video_features=None,
    ):
        image_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        video_mask = input_ids == 99
        return (
            image_mask.unsqueeze(-1).expand_as(inputs_embeds),
            video_mask.unsqueeze(-1).expand_as(inputs_embeds),
        )

    def get_rope_index(
        self,
        input_ids,
        image_grid_thw,
        video_grid_thw,
        second_per_grid_ts=None,
        attention_mask=None,
    ):
        seq_len = input_ids.shape[1]
        positions = torch.arange(seq_len).view(1, 1, -1).expand(3, 1, -1)
        return positions, torch.zeros((1, 1), dtype=torch.long)


class GstepQwen25Test(unittest.TestCase):
    def test_position_ids_keep_three_mrope_axes(self):
        position_ids = torch.arange(4 * 2 * 5).reshape(4, 2, 5)
        normalized = _normalize_qwen25_position_ids(position_ids)
        self.assertEqual(tuple(normalized.shape), (3, 2, 5))
        self.assertTrue(torch.equal(normalized, position_ids[-3:]))

    def test_premerger_capture_and_window_restore(self):
        model = types.SimpleNamespace(visual=DummyVisual())
        _patch_merger_for_premerge_mean(model)
        merger = model.visual.merger
        merger._gstep_capture_premerge_mean = True

        features = torch.arange(16 * 2, dtype=torch.float32).reshape(16, 2)
        merger.forward(features)
        captured = merger._gstep_last_premerge_mean_window_order
        expected_window_order = features.reshape(4, 4, 2).mean(dim=1)
        self.assertTrue(torch.equal(captured, expected_window_order))

        restored = _restore_original_token_order(
            model,
            torch.tensor([[1, 4, 4]]),
            captured,
        )
        reverse = torch.argsort(torch.tensor([2, 0, 3, 1]))
        self.assertTrue(
            torch.equal(restored, expected_window_order.index_select(0, reverse))
        )

    def test_decode_state_uses_pruned_cache_length(self):
        outer = types.SimpleNamespace()
        outer.model = types.SimpleNamespace(_gstep_last_prefill_pruned_tokens=4)

        def original_prepare(**kwargs):
            return {
                "input_ids": kwargs["input_ids"][:, -1:],
                "attention_mask": kwargs["attention_mask"],
                "cache_position": kwargs["cache_position"],
                "position_ids": kwargs["position_ids"],
            }

        outer._gstep_original_prepare_inputs_for_generation = original_prepare
        prepared = Qwen2_5_VLForConditionalGeneration_prepare_inputs_for_generation(
            outer,
            input_ids=torch.arange(12).reshape(1, 12),
            past_key_values=DummyCache(7),
            attention_mask=torch.ones(1, 12, dtype=torch.long),
            cache_position=torch.tensor([11]),
            position_ids=torch.arange(12).reshape(1, 12),
        )

        self.assertEqual(prepared["cache_position"].tolist(), [7])
        self.assertEqual(tuple(prepared["attention_mask"].shape), (1, 8))
        self.assertIsNone(prepared["position_ids"])

    def test_qwen_proxy_is_scored_in_fp32(self):
        model = DummyQwen25Model(torch.randn(32, 8, dtype=torch.bfloat16))
        input_ids = torch.tensor([[1] + [99] * 8 + [2]])

        def select_first(features, frame_token_len, *, total_budget, **kwargs):
            self.assertEqual(features.dtype, torch.float32)
            return torch.arange(total_budget, device=features.device)

        with (
            patch.dict(
                os.environ,
                {
                    "COMPRESSOR": "gstep",
                    "R_RATIO": "0.5",
                    "GSTEP_LOG_LIMIT": "0",
                },
                clear=False,
            ),
            patch(
                "token_compressor.gstep.models.qwen2_5_vl.gstep_select_indices",
                side_effect=select_first,
            ) as mocked_select,
        ):
            Qwen2_5_VLModel_forward(
                model,
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                pixel_values_videos=torch.empty(0),
                video_grid_thw=torch.tensor([[2, 4, 4]]),
            )

        mocked_select.assert_called_once()
        self.assertEqual(
            tuple(model.language_model.last_call["inputs_embeds"].shape),
            (1, 6, 8),
        )


if __name__ == "__main__":
    unittest.main()
