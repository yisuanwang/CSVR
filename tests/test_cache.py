"""Check the deployed reference weighting and pinned/rolling cache semantics."""

import math
import unittest

import torch
from csvr.cache import LayerHistory


class Attention:
    heads = 1

    @staticmethod
    def attention_function(query, key, value, heads):
        return torch.softmax(query @ key.transpose(1, 2), dim=-1) @ value


class CacheTest(unittest.TestCase):
    def test_current_reference_is_counted_per_step_and_stored_once(self):
        history = LayerHistory(window=2, sink=1)
        ref = torch.tensor([[[0.4]]])
        target = torch.tensor([[[0.8]]])
        layer = Attention()
        history.attend(layer, ref, ref, ref, "reference", 1)
        result = history.attend(layer, target, target, target, "target", 4)
        logits = torch.tensor([0.8 * 0.4 + math.log(4), 0.8 * 0.8])
        expected = torch.softmax(logits, dim=0) @ torch.tensor([0.4, 0.8])
        torch.testing.assert_close(result.squeeze(), expected)
        self.assertEqual(len(history.recent), 0)
        for i in range(3):
            if i:
                history.attend(layer, ref, ref + i, ref, "reference", 1)
            history.attend(layer, target, target + i, target, "commit", 1)
        self.assertIsNone(history.reference)
        self.assertEqual(len(history.sink), 1)
        self.assertEqual(len(history.recent), 1)
        self.assertEqual(history.sink[0][0].shape[1], 2)
        torch.testing.assert_close(history.sink[0][0][:, :1], target)
        torch.testing.assert_close(history.recent[0][0][:, :1], target + 2)


if __name__ == "__main__":
    unittest.main()
