import os
import types
import unittest
from unittest.mock import patch

import torch

from token_compressor.gstep.models.qwen3_vl import (
    Qwen3VLModel_forward,
    _capture_video_features,
    _deepstack_is_aligned,
    _patch_merger_for_premerge_mean,
    _select_video_indices,
)


class DummyMerger:
    def forward(self, features, *args, **kwargs):
        return features.reshape(-1, 4, features.shape[-1]).mean(dim=1)


class DummyVisual:
    spatial_merge_size = 2
    spatial_merge_unit = 4

    def __init__(self):
        self.merger = DummyMerger()


class DummyVisionModel:
    def __init__(self, features):
        self.visual = DummyVisual()
        self.features = features

    def get_video_features(self, pixel_values_videos, video_grid_thw):
        postmerge = self.visual.merger.forward(self.features)
        return (postmerge,), [postmerge + 10.0, postmerge + 20.0]


class FailingVisionModel(DummyVisionModel):
    def get_video_features(self, pixel_values_videos, video_grid_thw):
        self.visual.merger.forward(self.features)
        raise RuntimeError("vision failure")


class DummyLanguageModel:
    def __init__(self):
        self.last_call = None

    def __call__(self, **kwargs):
        self.last_call = kwargs
        return types.SimpleNamespace(
            last_hidden_state=kwargs["inputs_embeds"],
            past_key_values="cache",
        )


class DummyQwen3Model(DummyVisionModel):
    def __init__(self, features):
        super().__init__(features)
        self.embedding = torch.nn.Embedding(128, features.shape[-1])
        self.language_model = DummyLanguageModel()
        self.rope_deltas = None

    def get_input_embeddings(self):
        return self.embedding

    def get_placeholder_mask(
        self,
        input_ids,
        inputs_embeds,
        image_features=None,
        video_features=None,
    ):
        image_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        video_mask = input_ids == 99
        image_mask = image_mask.unsqueeze(-1).expand_as(inputs_embeds)
        video_mask = video_mask.unsqueeze(-1).expand_as(inputs_embeds)
        if video_features is not None:
            self.assert_video_count = int(video_mask[..., 0].sum().item())
            assert self.assert_video_count == int(video_features.shape[0])
        return image_mask, video_mask

    def get_rope_index(
        self,
        input_ids,
        image_grid_thw,
        video_grid_thw,
        attention_mask=None,
    ):
        seq_len = input_ids.shape[1]
        positions = torch.arange(seq_len).view(1, 1, -1).expand(3, 1, -1)
        return positions, torch.zeros((1, 1), dtype=torch.long)


class GstepQwen3Test(unittest.TestCase):
    def test_premerger_capture_is_one_to_one_with_merger_output(self):
        features = torch.arange(32 * 3, dtype=torch.float32).reshape(32, 3)
        model = DummyVisionModel(features)

        chunks, deepstack, selection = _capture_video_features(
            model,
            torch.empty(0),
            torch.tensor([[2, 4, 4]]),
        )

        expected = features.reshape(8, 4, 3).mean(dim=1)
        self.assertTrue(torch.equal(selection, expected))
        self.assertTrue(torch.equal(chunks[0], expected))
        self.assertEqual(len(deepstack), 2)
        self.assertFalse(model.visual.merger._gstep_capture_premerge_mean)
        self.assertIsNone(model.visual.merger._gstep_last_premerge_mean)

    def test_capture_state_is_cleared_after_vision_failure(self):
        model = FailingVisionModel(torch.randn(32, 4))
        _patch_merger_for_premerge_mean(model)

        with self.assertRaisesRegex(RuntimeError, "vision failure"):
            _capture_video_features(
                model,
                torch.empty(0),
                torch.tensor([[2, 4, 4]]),
            )

        self.assertFalse(model.visual.merger._gstep_capture_premerge_mean)
        self.assertIsNone(model.visual.merger._gstep_last_premerge_mean)

    def test_selection_budget_is_applied_per_video_segment(self):
        torch.manual_seed(17)
        features = torch.randn(16, 8)
        indices, backends = _select_video_indices(
            features,
            torch.tensor([[2, 4, 4], [2, 4, 4]]),
            [8, 8],
            merge_size=2,
            keep_ratio=0.25,
            sigma_t=1.0,
            alpha=0.5,
            eps=1e-6,
            fps_backend="torch",
        )

        self.assertEqual(indices.shape, (4,))
        self.assertTrue(torch.equal(indices, torch.sort(indices).values))
        self.assertEqual(int((indices < 8).sum().item()), 2)
        self.assertEqual(int((indices >= 8).sum().item()), 2)
        self.assertEqual(backends, {"torch"})

    def test_qwen_proxy_is_scored_in_fp32(self):
        features = torch.randn(8, 5, dtype=torch.bfloat16)

        def select_first(proxy, frame_token_len, *, total_budget, **kwargs):
            self.assertEqual(proxy.dtype, torch.float32)
            return torch.arange(total_budget, device=proxy.device)

        with patch(
            "token_compressor.gstep.models.qwen3_vl.gstep_select_indices",
            side_effect=select_first,
        ) as mocked_select:
            indices, backends = _select_video_indices(
                features,
                torch.tensor([[2, 4, 4]]),
                [8],
                merge_size=2,
                keep_ratio=0.5,
                sigma_t=1.0,
                alpha=0.5,
                eps=1e-6,
                fps_backend="torch",
            )

        mocked_select.assert_called_once()
        self.assertTrue(torch.equal(indices, torch.arange(4)))
        self.assertEqual(backends, {"torch"})

    def test_invalid_layout_falls_back_to_identity(self):
        features = torch.randn(8, 5)
        indices, backends = _select_video_indices(
            features,
            torch.tensor([[3, 4, 4]]),
            [8],
            merge_size=2,
            keep_ratio=0.25,
            sigma_t=1.0,
            alpha=0.5,
            eps=1e-6,
            fps_backend="torch",
        )

        self.assertTrue(torch.equal(indices, torch.arange(8)))
        self.assertEqual(backends, {"identity"})

    def test_deepstack_alignment_check(self):
        self.assertTrue(_deepstack_is_aligned([torch.randn(8, 4)], 8))
        self.assertFalse(_deepstack_is_aligned([torch.randn(7, 4)], 8))
        self.assertFalse(_deepstack_is_aligned(torch.randn(8, 4), 8))

    def test_forward_prunes_serving_and_deepstack_in_sync(self):
        torch.manual_seed(23)
        model = DummyQwen3Model(torch.randn(32, 8))
        input_ids = torch.tensor([[1] + [99] * 8 + [2]])

        with patch.dict(
            os.environ,
            {
                "COMPRESSOR": "gstep",
                "R_RATIO": "0.5",
                "GSTEP_SIGMA_T": "1.0",
                "GSTEP_ALPHA": "0.5",
                "GSTEP_FPS_BACKEND": "torch",
                "GSTEP_LOG_LIMIT": "0",
            },
            clear=False,
        ):
            Qwen3VLModel_forward(
                model,
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                pixel_values_videos=torch.empty(0),
                video_grid_thw=torch.tensor([[2, 4, 4]]),
            )

        call = model.language_model.last_call
        self.assertEqual(tuple(call["inputs_embeds"].shape), (1, 6, 8))
        self.assertEqual(tuple(call["position_ids"].shape), (3, 1, 6))
        self.assertIsNone(call["attention_mask"])
        self.assertEqual(int(call["visual_pos_masks"].sum().item()), 4)
        self.assertEqual(len(call["deepstack_visual_embeds"]), 2)
        self.assertEqual(tuple(call["deepstack_visual_embeds"][0].shape), (4, 8))

        served = call["inputs_embeds"][call["visual_pos_masks"]]
        deepstack = call["deepstack_visual_embeds"][0]
        self.assertTrue(
            torch.allclose(deepstack - served, torch.full_like(served, 10.0))
        )


if __name__ == "__main__":
    unittest.main()
