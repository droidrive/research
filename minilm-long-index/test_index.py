import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import index


class ToyEncoder:
    def content_ids(self, text):
        return [int(token) for token in text.split()]

    def encode(self, windows):
        vectors = np.zeros((len(windows), index.DIMENSIONS), dtype=np.float32)
        for row, tokens in zip(vectors, windows):
            row[tokens[-1]] = 1
        return vectors

    def query(self, text):
        return self.encode([self.content_ids(text)])[0]


class IndexTest(unittest.TestCase):
    def test_public_api_matches_original_build_and_search(self):
        encoder = ToyEncoder()
        documents = [("long", "1 " * 254 + "2"), ("short", "1"), ("other", "3")]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "public.idx"
            reference = Path(directory) / "reference.idx"
            index.build_index(encoder, documents, reference)
            expected = index.Index.open(reference).search(encoder, "2", limit=2)
            with patch.object(index, "_encoder", return_value=encoder):
                index.build(iter(documents), path)
                actual = index.search(path, "2", k=2)

            self.assertEqual(path.read_bytes(), reference.read_bytes())
            self.assertEqual(actual, expected)
            self.assertEqual(actual, [("long", 1.0, 1), ("other", 0.0, 0)])


if __name__ == "__main__":
    unittest.main()
