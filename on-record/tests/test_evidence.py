import io
import json
import unittest
from unittest.mock import patch
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit

from evidence import SourceSearchError, local_check, search_sources


class ReferenceChecks(unittest.TestCase):
    def test_english_verdicts_link_direct_evidence(self):
        examples = (
            ("Apollo 11 landed on the Moon in 1969.", "supported"),
            ("Humans first landed on the Moon in 1969.", "supported"),
            ("In 1971, Apollo 11 landed on the Moon.", "contradicted"),
            ("Mercury is the hottest planet in the solar system.", "contradicted"),
            ("Mercury is not the hottest planet in the solar system.", "supported"),
            ("Venus is hotter than Mercury.", "supported"),
            ("Our solar system has nine planets.", "contradicted"),
            ("Pluto is a dwarf planet.", "supported"),
            ("The Moon does not reflect sunlight.", "contradicted"),
            ("Moonlight is reflected sunlight.", "supported"),
            ("The 2020 Tokyo Olympics were held in 2020.", "contradicted"),
            ("The Tokyo 2020 Olympics took place in 2021.", "supported"),
            ("Tim Berners-Lee invented the World Wide Web in 1989.", "supported"),
            ("Tim Berners-Lee invented the World Wide Web in 1993.", "contradicted"),
            ("You can see the Great Wall of China from the Moon with the naked eye.", "contradicted"),
        )
        for claim, expected in examples:
            with self.subTest(claim=claim):
                result = local_check(claim)
                self.assertEqual(result["verdict"], expected)
                source, = result["sources"]
                self.assertTrue(all(source[key] for key in ("title", "publisher", "excerpt", "url")))
                self.assertTrue(source["url"].startswith("https://"))

    def test_abstains_when_extra_details_change_meaning(self):
        examples = (
            "In 1969, the probe Luna 15 reached the Moon.",
            "Apollo 11 landed on the Moon in 1969 and discovered a city.",
            "Apollo 11 allegedly landed on the Moon in 1969.",
            "Apollo 11 landed on the Moon in 1969?",
            '"Apollo 11 landed on the Moon in 1969."',
            "Apollo 11 landed on the Moon on July 21, 1969.",
            "Apollo 11 did not land on the Moon in 1970.",
            "Venus is hotter than Mercury at every point in their interiors.",
            "The reporter said that Mercury is the hottest planet in the solar system.",
            "Is Mercury the hottest planet in the solar system?",
            "The 2020 Tokyo Olympics were originally scheduled for 2020.",
            "Tim Berners-Lee invented the internet in 1989.",
            "The Great Wall of China can be seen from low Earth orbit.",
            "A nearby school is closing on Friday.", "",
        )
        for claim in examples:
            with self.subTest(claim=claim):
                result = local_check(claim)
                self.assertEqual(result["verdict"], "unverified")
                self.assertEqual(result["sources"], [])


class OnlineSearch(unittest.TestCase):
    @patch("evidence.urlopen")
    def test_search_returns_attributed_candidates_and_uses_fixed_host(self, open_url):
        rows = [
            {"title": "Montréal transit", "snippet": "The <span>transit</span> plan mentions Montréal."},
            {"title": "Skip", "snippet": ""},
        ]
        open_url.return_value = io.BytesIO(json.dumps({"query": {"search": rows}}).encode())
        sources = search_sources("Montréal announced a new transit plan.")
        request, = open_url.call_args.args
        parsed = urlsplit(request.full_url)
        self.assertEqual(parsed.hostname, "en.wikipedia.org")
        self.assertEqual(parse_qs(parsed.query)["list"], ["search"])
        self.assertEqual(sources[0]["excerpt"], "The transit plan mentions Montréal.")
        self.assertEqual(sources[0]["publisher"], "Wikipedia")
        self.assertIn("wikipedia.org/wiki/", sources[0]["url"])
        self.assertNotIn("verdict", sources[0])
        self.assertEqual(len(sources), 1)

    @patch("evidence.urlopen")
    def test_distinguishes_empty_results_from_outage(self, open_url):
        open_url.return_value = io.BytesIO(b'{"query":{"search":[]}}')
        self.assertEqual(search_sources("New Brunswick trains"), [])
        open_url.side_effect = URLError("offline")
        with self.assertRaises(SourceSearchError):
            search_sources("New Brunswick trains")

    @patch("evidence.urlopen")
    def test_distinguishes_rate_limit_payload_from_no_results(self, open_url):
        open_url.return_value = io.BytesIO(b'{"error":{"code":"ratelimited"}}')
        with self.assertRaises(SourceSearchError):
            search_sources("New Brunswick trains")


if __name__ == "__main__":
    unittest.main()
