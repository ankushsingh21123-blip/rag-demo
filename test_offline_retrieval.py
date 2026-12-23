"""Offline vector regression checks. Run with python -m unittest -v test_offline_retrieval."""

import json
import math
from pathlib import Path
import unittest

from app.quotations import quote_passages

DIMENSIONS = 384
SEED = Path(__file__).with_name("seed-data.json")

# Frozen, deliberately lossy probes from the original fictional corpus.
# For each component: 1 if nonnegative, 0 otherwise, packed most significant
# bit first. Keeping these independent of the file being tested detects swapped
# embeddings that an exact self-match against the current file would miss.
PROBES = {
    "Workspace invitations": (
        "30fe10b5fc346f88113ac1d8d5bcb6e3193bfb185a02648b"
        "2907846e8dff96f4349e49ab5d58634862e8125dc14650e4"
    ),
    "CSV export": (
        "5dd95df9f6bdd62959029f9dfe2d12b238d739dc3130d877"
        "4ba40c66c5c185f44f9df3030587f81620658f9b0d1ca467"
    ),
    "Webhook retries": (
        "40ea88125e99075bae7a33679080f6e74989ebde42505cdc"
        "b68e86521feeb9c26f935503bb207bd47c0e8a7054fc8ebd"
    ),
    "Status conflicts": (
        "28f2955135d9635829128ee9d5b895a30924647b320998cf"
        "cac69de611b009f22df9ab67d426ead459240679879ab0bb"
    ),
}


def reference_search(corpus, query):
    """Independent cosine reference for the SQL top-three contract, tests only."""
    rows = []
    for item in corpus:
        vector = item["embedding"]
        cosine = math.sumprod(query, vector) / (math.hypot(*query) * math.hypot(*vector))
        rows.append({"title": item["title"], "content": item["text"], "score": cosine})
    return sorted(rows, key=lambda row: row["score"], reverse=True)[:3]


class OfflineRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = json.loads(SEED.read_text(encoding="utf-8"))

    def test_corpus_shape(self):
        self.assertEqual(len(self.corpus), 8)
        self.assertEqual(len({row["id"] for row in self.corpus}), len(self.corpus))
        self.assertEqual(len({row["title"] for row in self.corpus}), len(self.corpus))
        for row in self.corpus:
            with self.subTest(passage=row["id"]):
                self.assertTrue(row["text"].strip())
                vector = row["embedding"]
                self.assertEqual(len(vector), DIMENSIONS)
                self.assertAlmostEqual(math.hypot(*vector), 1.0, places=5)

    def test_frozen_probes_retrieve_expected_source_first(self):
        for title, packed in PROBES.items():
            with self.subTest(title=title):
                self.assertEqual(len(packed) * 4, DIMENSIONS)
                bits = format(int(packed, 16), f"0{DIMENSIONS}b")
                query = [1 if bit == "1" else -1 for bit in bits]
                result = quote_passages(reference_search(self.corpus, query))
                self.assertTrue(result["citations"])
                self.assertEqual(result["citations"][0]["title"], title)
                source = next(row["text"] for row in self.corpus if row["title"] == title)
                self.assertTrue(result["answer"].startswith("[1] " + source))

    def test_unrelated_direction_abstains(self):
        rows = reference_search(self.corpus, [1] * DIMENSIONS)
        result = quote_passages(rows)
        self.assertEqual(result["citations"], [])
        self.assertIn("No sufficiently close passage", result["answer"])

    def test_cutoff_includes_exact_boundary_and_preserves_quotations(self):
        rows = [
            {"content": "First passage.", "score": 0.82},
            {"content": "Second passage.", "score": 0.30},
            {"content": "Below threshold.", "score": math.nextafter(0.30, 0.0)},
        ]
        result = quote_passages(rows)
        self.assertEqual(result["citations"], rows[:2])
        self.assertEqual(result["answer"], "[1] First passage. [2] Second passage.")
