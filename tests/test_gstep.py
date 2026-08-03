import unittest

import torch

from token_compressor.gstep import gstep_compress, gstep_select_indices


class GstepCoreTest(unittest.TestCase):
    def test_selection_is_sorted_and_budgeted(self):
        torch.manual_seed(7)
        features = torch.randn(12, 8)

        indices = gstep_select_indices(
            features,
            frame_token_len=4,
            total_budget=5,
            fps_backend="torch",
        )

        self.assertEqual(indices.dtype, torch.long)
        self.assertEqual(indices.shape, (5,))
        self.assertTrue(torch.equal(indices, torch.sort(indices).values))
        self.assertEqual(int(torch.unique(indices).numel()), 5)

    def test_compress_uses_selected_indices(self):
        torch.manual_seed(11)
        features = torch.randn(8, 6)
        indices = gstep_select_indices(
            features,
            frame_token_len=4,
            total_budget=3,
            fps_backend="torch",
        )

        compressed = gstep_compress(
            features,
            frame_token_len=4,
            total_budget=3,
            fps_backend="torch",
        )

        self.assertTrue(torch.equal(compressed, features.index_select(0, indices)))

    def test_invalid_frame_layout_is_rejected(self):
        with self.assertRaises(ValueError):
            gstep_select_indices(
                torch.randn(10, 4),
                frame_token_len=4,
                total_budget=3,
                fps_backend="torch",
            )

    def test_reference_torch_selection_is_stable(self):
        torch.manual_seed(2026)
        features = torch.randn(48, 32)

        indices = gstep_select_indices(
            features,
            frame_token_len=8,
            total_budget=11,
            sigma_t=1.0,
            alpha=0.5,
            eps=1e-6,
            fps_backend="torch",
        )

        expected = torch.tensor([6, 7, 9, 11, 15, 18, 23, 32, 39, 43, 47])
        self.assertTrue(torch.equal(indices.cpu(), expected))


if __name__ == "__main__":
    unittest.main()
