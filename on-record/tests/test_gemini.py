"""Exercise the citation boundary without a hosted key."""

import json
import os
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

import gemini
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


class SessionKeyTests(unittest.TestCase):
    def test_connect_session_tests_the_react_model_and_preserves_key_on_failure(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps({
            "candidates": [{"content": {"parts": [{"text": "OK"}]}}],
        }).encode()
        old_key = "fixture-key-already-connected"
        new_key = "fixture-key-being-connected"
        with patch.object(gemini, "_session_key", old_key), \
                patch.dict(os.environ, {"GEMINI_REACT_MODEL": "fixture-model"}), \
                patch.object(gemini, "urlopen", side_effect=[HTTPError("", 429, "", {}, None), response]) as request:
            with self.assertRaisesRegex(gemini.ModelUnavailable, "quota"):
                gemini.connect_session(new_key)
            self.assertEqual(gemini.api_key(), old_key)
            self.assertEqual(gemini.connect_session(new_key), "fixture-model")
            self.assertEqual(gemini.api_key(), new_key)
            sent = request.call_args.args[0]
            self.assertTrue(sent.full_url.endswith("/fixture-model:generateContent"))
            self.assertEqual(sent.unredirected_hdrs["X-goog-api-key"], new_key)
            self.assertEqual(json.loads(sent.data)["contents"][0]["parts"], [{"text": "Reply with OK."}])
            self.assertIsNone(gemini.connect_session(""))
            self.assertFalse(gemini.session_verified())
            self.assertEqual(request.call_count, 2)
