"""Exercise the public check contract for independent ReAct and replay modes."""

import unittest
from unittest.mock import Mock, patch

import checker
import react_agent


class ReactSubmissionTests(unittest.TestCase):
    def test_existing_text_request_uses_standard_by_default(self):
        response = checker.check_submission({
            "mode": "text", "value": "Apollo 11 landed on the Moon in 1969.", "live": False,
        })
        self.assertEqual(response["engine"], "standard")
        self.assertFalse(response["demo"])
        self.assertEqual(response["claims"][0]["verdict"], "supported")

    def test_replay_is_fixed_offline_and_reports_simulation(self):
        with patch.object(checker, "fetch_article") as original_article, \
                patch.object(checker, "search_reviews") as standard_search:
            response = checker.check_submission({
                "mode": "text", "value": react_agent.DEMO_CLAIM, "live": False,
                "engine": "replay",
            })
        original_article.assert_not_called()
        standard_search.assert_not_called()
        self.assertTrue(response["demo"])
        self.assertEqual(response["engine"], "replay")
        self.assertEqual(response["claims"][0]["verdict"], "contradicted")
        self.assertEqual([entry["action"] for entry in response["claims"][0]["trace"]],
                         ["search_reviews", "read_review", "finish"])

    def test_invalid_replay_input_cannot_trigger_any_processing(self):
        for changes in (
            {"mode": "url"},
            {"value": "A different sentence used as a claim."},
            {"live": True},
        ):
            with self.subTest(changes=changes), patch.object(react_agent, "run_claim") as run:
                with self.assertRaisesRegex(ValueError, "built-in example"):
                    checker.check_submission(dict(
                        mode="text", value=react_agent.DEMO_CLAIM, live=False, engine="replay",
                    ) | changes)
                run.assert_not_called()

    def test_groq_consent_and_key_are_checked_before_fetching_user_url(self):
        request = {"mode": "url", "value": "https://example.org/public", "live": True, "engine": "react"}
        with patch.object(checker, "fetch_article") as fetch, \
                patch.object(react_agent, "configured", return_value=False):
            with self.assertRaisesRegex(ValueError, "confirm"):
                checker.check_submission(request)
            with self.assertRaisesRegex(ValueError, "GROQ_API_KEY"):
                checker.check_submission({**request, "groq_consent": True})
        fetch.assert_not_called()

    def test_live_react_uses_only_first_candidate_and_does_not_call_standard_search(self):
        claim = "The city council named a new commuter service the Cedar Shuttle."
        expected = {"verdict": "unverified", "explanation": "Insufficient evidence.",
                    "sources": [], "method": "ReAct", "trace": []}
        archive = Mock()
        archive.lookup.return_value = (False, [])
        with patch.object(react_agent, "configured", return_value=True), \
                patch.object(react_agent, "run_claim", return_value=expected) as run, \
                patch.object(checker, "get_archive", return_value=archive), \
                patch.object(checker, "search_reviews") as standard_search:
            response = checker.check_submission({
                "mode": "text", "value": claim + " Apollo 11 landed on the Moon in 1969.",
                "live": True, "engine": "react", "groq_consent": True,
            })
        run.assert_called_once_with(claim, [], "")
        standard_search.assert_not_called()
        self.assertEqual(response["eligible"], 2)
        self.assertTrue(response["truncated"])
        self.assertFalse(response["demo"])
