import unittest
from unittest.mock import patch

import similarity
from checker import check_submission, semantic_available


class ArchiveSimilarityTests(unittest.TestCase):
    def test_missing_runtime_leaves_lexical_results_intact(self):
        sources = [{"archived_claim": "A claim", "archive_verdict": "contradicted"}]
        with patch.object(similarity, "_runtime", return_value=None):
            self.assertEqual(similarity.rank_archive_matches("Another claim", sources), sources)
        self.assertNotIn("similarity", sources[0])

    def test_cosine_reorders_only_the_given_sources(self):
        class TestVector:
            def __matmul__(self, other):
                return other

        strays = {"archived_claim": "One lead", "archive_verdict": "supported"}
        closer = {"archived_claim": "Closer lead", "archive_verdict": "contradicted"}
        with patch.object(similarity, "_encode", return_value=TestVector()), \
                patch.object(similarity, "_archive_embedding", side_effect=[.21, .83]):
            rows = similarity.rank_archive_matches("User statement", [strays, closer])
        self.assertEqual([row["archived_claim"] for row in rows], ["Closer lead", "One lead"])
        self.assertEqual(rows[0]["archive_verdict"], "contradicted")
        self.assertEqual(rows[0]["similarity"], {"score": .83, "method": "cosine", "min": -1,
                                                  "max": 1, "model": "all-MiniLM-L6-v2"})
        self.assertNotIn("similarity", closer)

    def test_date_change_is_unverified_even_with_close_archive_match(self):
        if not similarity.similarity_available():
            self.skipTest("Optional sentence embedding model not installed")
        for year in (1971, 1972):
            with self.subTest(year=year):
                claim = f"The musician Prince put money into Nike back in {year}."
                result = check_submission({"mode": "text", "value": claim, "live": False})["claims"][0]
                source = result["sources"][0]
                self.assertEqual(source["archived_claim"], "Musician Prince invested in Nike in 1971.")
                self.assertGreater(source["similarity"]["score"], .75)
                self.assertLessEqual(source["similarity"]["score"], 1.)
                if year == 1972 or not semantic_available():
                    self.assertEqual(result["verdict"], "unverified")
                else:
                    self.assertEqual(result["method"], "Semantic archive match")
                    self.assertEqual(result["verdict"], "contradicted")
