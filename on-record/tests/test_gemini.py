"""Exercise the citation boundary without a hosted key."""

import unittest

from gemini import validate_decision


class CitationTests(unittest.TestCase):
    def setUp(self):
        self.quote = "The spacecraft reached the Moon in July 1969."
        self.source = {"title": "Mission history", "url": "https://example.org/history",
                       "publisher": "Example publisher", "excerpt": self.quote}
        self.decision = {"verdict": "contradicted", "explanation": "The year differs.",
                         "citations": [{"source_id": 0, "quote": self.quote}]}

    def test_response_uses_original_source_url_and_exact_quote(self):
        result = validate_decision(self.decision, [self.source])
        self.assertEqual(result["verdict"], "contradicted")
        self.assertEqual(result["sources"][0]["url"], self.source["url"])
        self.assertEqual(result["sources"][0]["excerpt"], self.quote)

    def test_untraceable_or_candidate_only_quotes_cannot_issue_a_verdict(self):
        self.assertIsNone(validate_decision(self.decision, [dict(self.source, candidate_only=True)]))
        self.assertIsNone(validate_decision(self.decision, [dict(self.source, excerpt="Different text.")]))
        self.assertIsNone(validate_decision(self.decision, [dict(self.source, rationale="Different text.")]))
        self.decision["citations"][0]["source_id"] = 1
        self.assertIsNone(validate_decision(self.decision, [self.source]))
