import unittest
from unittest.mock import patch
from urllib.error import URLError

import news_search


def post(title, excerpt, path="/review/"):
    return {"title": {"rendered": title}, "excerpt": {"rendered": excerpt},
            "link": "https://www.factcheck.org" + path}


class NewsSearchTests(unittest.TestCase):
    def test_returns_publisher_excerpt_without_inventing_a_verdict(self):
        item = post("Wind turbines &amp; the Texas grid", "<p>The publisher reviewed the Texas outage claim.</p>")
        offsite = dict(item, link="https://example.net/unrelated")
        with patch.object(news_search, "_posts", return_value=[offsite, item, item]):
            found = news_search.search_reviews("Wind turbines caused the Texas outage.")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0], {
            "title": "Wind turbines & the Texas grid", "url": item["link"], "publisher": "FactCheck.org",
            "excerpt": "The publisher reviewed the Texas outage claim.", "relation": "Related review",
        })

    def test_unrelated_results_are_omitted_and_retry_is_broader(self):
        rows = [post("Policy briefing", "<p>Council staff published their notes.</p>")]
        with patch.object(news_search, "_posts", return_value=rows) as find:
            self.assertEqual(news_search.search_reviews("Wind turbines caused Texas outages"), [])
        queries = [call.args[0] for call in find.call_args_list]
        self.assertEqual(queries, [["wind", "turbines", "texas", "outages"], ["wind", "turbines"]])

    def test_service_error_is_distinct_from_empty_results(self):
        with patch.object(news_search, "urlopen", side_effect=URLError("offline")), self.assertRaises(OSError):
            news_search.search_reviews("Wind turbines caused power outages.")

    def test_no_english_terms_skips_english_only_provider(self):
        with patch.object(news_search, "_posts") as find:
            self.assertEqual(news_search.search_reviews("Would it be true?"), [])
            find.assert_not_called()


if __name__ == "__main__":
    unittest.main()
