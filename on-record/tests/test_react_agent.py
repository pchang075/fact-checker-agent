import io
import json
import time
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import react_agent as agent


CLAIM = "In 2021 the city opened a station."
QUOTE = "The city officially opened the riverfront station in 2021."
SOURCE = {"title": "Station opening records", "url": "https://review.example.org/station",
          "publisher": "Example review", "excerpt": "A report about the station opening."}


def tool(name, args, call_id="decision"):
    return [{"type": "function", "id": call_id, "function": {"name": name, "arguments": json.dumps(args)}}]


def finish(verdict="supported", quote=QUOTE, index=0):
    return tool("finish", {"verdict": verdict, "explanation": "The records describe the year of the opening.",
                           "citations": [] if verdict == "unverified" else [{"source_id": index, "quote": quote}]})


class ReactAgentTests(unittest.TestCase):
    def run_live(self, replies, sources=(), url=""):
        with patch.object(agent, "configured", return_value=True), patch.object(agent, "_groq_turn", side_effect=replies):
            return agent.run_claim(CLAIM, sources, url)

    def test_replay_is_deterministic_offline_and_exact(self):
        with patch.object(agent, "_groq_turn") as model, patch.object(agent, "search_reviews") as search, \
                patch.object(agent, "fetch_article") as fetch:
            result = agent.run_claim(agent.DEMO_CLAIM, [], replay=True)
            self.assertEqual(result, agent.run_claim(agent.DEMO_CLAIM, [SOURCE], replay=True))
            other = agent.run_claim(CLAIM, [], replay=True)
        self.assertTrue(result["demo"])
        self.assertEqual(result["verdict"], "contradicted")
        self.assertEqual([e["action"] for e in result["trace"]], ["search_reviews", "read_review", "finish"])
        self.assertIn("factcheck.org/", result["sources"][0]["url"])
        self.assertEqual(other["verdict"], "unverified")
        for network in (model, search, fetch):
            network.assert_not_called()

    def test_next_action_depends_on_search_observation(self):
        def decide(messages, final_only, deadline):
            last = messages[-1]
            if last["role"] == "user":
                return tool("search_reviews", {"query": "riverfront station 2021"}, "search1")
            self.assertEqual(last["role"], "tool")
            observation = json.loads(last["content"])
            if last["name"] == "search_reviews":
                if not observation["results"]:
                    return finish("unverified")
                self.assertFalse(observation["results"][0]["eligible"])
                return tool("read_review", {"source_id": observation["results"][0]["source_id"]}, "read1")
            self.assertTrue(final_only)
            self.assertEqual(observation["text"], QUOTE)
            return finish()

        with patch.object(agent, "fetch_article", return_value={"url": SOURCE["url"], "text": QUOTE}) as fetch:
            with patch.object(agent, "search_reviews", return_value=[SOURCE]):
                found = self.run_live(decide)
            with patch.object(agent, "search_reviews", return_value=[]):
                absent = self.run_live(decide)
        self.assertEqual(found["verdict"], "supported")
        self.assertEqual(found["sources"][0]["excerpt"], QUOTE)
        self.assertFalse(found["demo"])
        self.assertEqual(absent["verdict"], "unverified")
        self.assertEqual([e["action"] for e in absent["trace"]], ["search_reviews", "finish"])
        fetch.assert_called_once_with(SOURCE["url"])

    def test_strong_archive_seed_can_finish_early(self):
        original = dict(SOURCE, archived_claim=CLAIM, archive_date="14-2-2021", rationale=QUOTE)
        result = self.run_live([finish()], [original])
        self.assertEqual(result["verdict"], "supported")
        self.assertEqual([e["action"] for e in result["trace"]], ["finish"])
        self.assertEqual(original["excerpt"], SOURCE["excerpt"])
        for seed in [dict(original, candidate_only=True), dict(original, archived_claim="This photo shows a station.")]:
            with self.subTest(seed=seed):
                self.assertEqual(self.run_live([finish()], [seed])["verdict"], "unverified")

    def test_rejects_candidate_titles_fabricated_quotes_and_unregistered_ids(self):
        original = dict(SOURCE, archived_claim=CLAIM, rationale=QUOTE, archive_date="14-2-2021")
        for reply, sources in [(finish(quote=SOURCE["excerpt"]), [SOURCE]),
                               (finish(quote="The city closed it in 2021."), [original]),
                               (finish(index=1), [original])]:
            with self.subTest(sources=sources):
                result = self.run_live([reply], sources)
                self.assertEqual(result["verdict"], "unverified")
                self.assertEqual(result["trace"][-1]["action"], "stop")
        with patch.object(agent, "fetch_article") as fetch:
            result = self.run_live([tool("read_review", {"source_id": "https://example.org"})], [SOURCE])
        self.assertEqual(result["verdict"], "unverified")
        fetch.assert_not_called()

    def test_excludes_submitted_site_and_redirects_outside_registered_site(self):
        with patch.object(agent, "fetch_article") as fetch:
            same = self.run_live([tool("read_review", {"source_id": 0})], [SOURCE], SOURCE["url"])
            fetch.assert_not_called()
            fetch.return_value = {"url": "https://submitted.example.net/article", "text": QUOTE}
            changed = self.run_live([tool("read_review", {"source_id": 0})], [SOURCE],
                                    "https://submitted.example.net/article")
        self.assertEqual(same["verdict"], "unverified")
        self.assertEqual(changed["verdict"], "unverified")
        self.assertNotIn(QUOTE, json.dumps(changed))

    def test_call_budget_and_duplicate_actions(self):
        with patch.object(agent, "search_reviews", return_value=[]) as search:
            calls = [tool("search_reviews", {"query": q}, str(i)) for i, q in enumerate(
                ["station 2021", "city station", "riverfront station"])]
            result = self.run_live(calls)
            self.assertEqual(search.call_count, 2)
            self.assertIn("two retrieval actions", result["explanation"])
            search.reset_mock()
            calls = [tool("search_reviews", {"query": q}, str(i))
                     for i, q in enumerate(["Station 2021", "station   2021!"])]
            self.assertEqual(self.run_live(calls)["verdict"], "unverified")
            search.assert_called_once()

    def test_deadline_and_provider_failures_do_not_expose_request(self):
        def slow(*args):
            time.sleep(.15)
            return finish()
        with patch.object(agent, "_DEADLINE_SECONDS", .035):
            result = self.run_live(slow)
        self.assertEqual(result["verdict"], "unverified")
        self.assertIn("time limit", result["explanation"])
        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key-only"}), \
                patch.object(agent, "urlopen", side_effect=HTTPError("url", 401, "secret response", {}, None)):
            result = agent.run_claim(CLAIM, [])
        self.assertIn("401", result["explanation"])
        self.assertNotIn("secret response", json.dumps(result))
        self.assertNotIn("test-key-only", json.dumps(result))

    def test_groq_wire_format_excludes_private_reasoning_from_subsequent_turns(self):
        search_call = tool("search_reviews", {"query": "date station"}, "wire_search")
        def response(calls):
            message = {"role": "assistant", "reasoning": "private reasoning marker", "tool_calls": calls}
            return io.BytesIO(json.dumps({"choices": [{"message": message, "finish_reason": "tool_calls"}]}).encode())
        transport = Mock(side_effect=[response(search_call), response(finish("unverified"))])
        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key-only"}), \
                patch.object(agent, "urlopen", transport), patch.object(agent, "search_reviews", return_value=[]):
            result = agent.run_claim(CLAIM, [])
        calls = transport.call_args_list
        first = json.loads(calls[0].args[0].data)
        second = json.loads(calls[1].args[0].data)
        self.assertEqual({t["function"]["name"] for t in first["tools"]}, {"search_reviews", "read_review", "finish"})
        self.assertEqual(second["messages"][-1]["tool_call_id"], "wire_search")
        self.assertEqual(json.loads(second["messages"][-1]["content"]), {"results": []})
        self.assertNotIn("private reasoning marker", json.dumps(second))
        self.assertNotIn("private reasoning marker", json.dumps(result))


if __name__ == "__main__":
    unittest.main()
