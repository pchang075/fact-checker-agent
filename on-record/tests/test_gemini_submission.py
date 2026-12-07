"""Verify provider opt-in and routing at the API's check boundary."""

import os
import unittest
from unittest.mock import Mock, patch

import checker
import gemini
import react_agent


class GeminiSubmissionTests(unittest.TestCase):
    def setUp(self):
        self.url_request = {
            "mode": "url", "value": "https://example.org/news",
            "engine": "react", "provider": "gemini", "live": True,
        }

    def test_groq_consent_does_not_authorize_a_gemini_request(self):
        with patch.object(checker, "fetch_article") as fetch:
            with self.assertRaisesRegex(ValueError, "confirm.*Gemini"):
                checker.check_submission(dict(self.url_request, groq_consent=True))
            fetch.assert_not_called()

    def test_gemini_without_key_rejects_before_retrieving_the_article(self):
        with patch.object(react_agent, "available_providers", return_value={"gemini": False, "groq": True}), \
                patch.object(checker, "fetch_article") as fetch:
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                checker.check_submission(dict(self.url_request, provider_consent=True))
            fetch.assert_not_called()

    def test_gemini_react_routes_with_provider_and_independent_seed_sources(self):
        claim = "The city council named a new commuter service the Cedar Shuttle."
        returned = {"verdict": "unverified", "explanation": "Evidence was insufficient.",
                    "sources": [], "method": "Gemini ReAct", "trace": []}
        blank_archive = Mock()
        blank_archive.lookup.return_value = (False, [])
        with patch.object(react_agent, "available_providers", return_value={"gemini": True, "groq": True}), \
                patch.object(react_agent, "run_claim", return_value=returned) as run, \
                patch.object(checker, "get_archive", return_value=blank_archive), \
                patch.object(checker, "fetch_article", return_value={
                    "text": claim, "title": "Cedar Shuttle", "url": "https://example.org/news",
                }):
            result = checker.check_submission(dict(self.url_request, provider_consent=True))
        run.assert_called_once_with(claim, [], "https://example.org/news", provider="gemini")
        self.assertEqual(result["claims"][0]["method"], "Gemini ReAct")
        self.assertFalse(result["demo"])

    def test_whitespace_key_can_fall_back_to_google_api_key(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "  ", "GOOGLE_API_KEY": "fixture-token"}):
            self.assertEqual(gemini.api_key(), "fixture-token")
            self.assertTrue(react_agent.available_providers()["gemini"])
