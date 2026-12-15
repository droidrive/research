import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import rerank
import runner


class ToyTokenizer:
    pad_token_id = 0
    pad_token_type_id = 0

    def __call__(self, queries, descriptions, *, padding, truncation, max_length,
                 return_tensors=None):
        rows = [[1] * int(description) for description in descriptions]
        encoded = {
            "input_ids": rows,
            "token_type_ids": [[0] * len(row) for row in rows],
            "attention_mask": rows,
        }
        if padding and return_tensors == "pt":
            width = max(map(len, rows))
            return {
                name: torch.tensor([row + [0] * (width - len(row)) for row in column])
                for name, column in encoded.items()
            }
        return encoded


def predict(input_ids, token_type_ids, attention_mask):
    return SimpleNamespace(logits=attention_mask.sum(dim=1, keepdim=True).float())


class RerankTest(unittest.TestCase):
    def test_public_api_matches_original_eight_pair_ranking(self):
        tokenizer = ToyTokenizer()
        descriptions = ["25", "2", "3", "25", "5", "6", "7", "8"]
        expected = runner.rank(predict, tokenizer, "example", descriptions)
        with patch.object(rerank, "_load_model", return_value=(predict, tokenizer)) as load_model:
            self.assertEqual(rerank.rank("example", []), ([], []))
            load_model.assert_not_called()
            self.assertEqual(rerank.rank("example", descriptions), expected)
            self.assertEqual(expected[1], [0, 3, 7, 6, 5, 4, 2, 1])
            self.assertEqual(rerank.rank("example", descriptions[:3]),
                             ([25.0, 2.0, 3.0], [0, 2, 1]))


if __name__ == "__main__":
    unittest.main()
