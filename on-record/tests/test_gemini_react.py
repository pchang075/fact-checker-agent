import io
import json
import os
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from gemini_react import GeminiReAct, GeminiReActError
from react_agent import _TOOLS, run_claim


def response(content, reason="STOP"):
    return io.BytesIO(json.dumps({"candidates": [{"content": content, "finishReason": reason}]}).encode())


def model_action(name, args, call_id=None):
    call = {"name": name, "args": args}
    if call_id is not None:
        call["id"] = call_id
    return {"role": "model", "parts": [
        {"thought": True, "text": "private fixture", "thoughtSignature": "cHJpdmF0ZQ=="},
        {"functionCall": call, "thoughtSignature": "ZnVuY3Rpb24="},
    ]}


def observe(messages, calls, result):
    first, = calls
    messages.extend([{"role": "assistant", "content": None, "tool_calls": calls},
                     {"role": "tool", "tool_call_id": first["id"], "name": first["function"]["name"],
                      "content": json.dumps(result)}])


class GeminiReactTests(unittest.TestCase):
    def setUp(self):
        self.sandbox = patch.dict(os.environ, {
            "GEMINI_API_KEY": "mock-test-only", "GOOGLE_API_KEY": "", "GEMINI_REACT_MODEL": "", "GEMINI_MODEL": "example-flash",
        })
        self.sandbox.start()
        self.addCleanup(self.sandbox.stop)
        self.adapter = GeminiReAct(_TOOLS)
        self.messages = [{"role": "system", "content": "Choose a tool."}, {"role": "user", "content": "Original claim."}]
        self.deadline = time.monotonic() + 20

    def test_native_multiturn_round_trip_preserves_signed_parts_and_call_ids(self):
        search = model_action("search_reviews", {"query": "test station"}, "google-abc")
        read = model_action("read_review", {"source_id": 0})
        final = model_action("finish", {"verdict": "unverified", "explanation": "No support.", "citations": []})
        with patch("gemini_react.urlopen", side_effect=[response(v) for v in (search, read, final)]) as send:
            first = self.adapter(self.messages, False, self.deadline)
            observe(self.messages, first, {"results": [{"source_id": 0}]})
            second = self.adapter(self.messages, False, self.deadline)
            observe(self.messages, second, {"text": "Saved passage."})
            third = self.adapter(self.messages, True, self.deadline)
        self.assertEqual(first[0]["id"], "google-abc")
        self.assertTrue(second[0]["id"])
        self.assertIn("finish", third[0]["function"]["name"])
        self.assertEqual(json.loads(first[0]["function"]["arguments"]), {"query": "test station"})
        self.assertNotIn("thoughtSignature", json.dumps(first + second + third))
        self.assertNotIn("private fixture", json.dumps(first + second + third))
        requests = [call.args[0] for call in send.call_args_list]
        bodies = [json.loads(r.data) for r in requests]
        self.assertTrue(all(r.full_url.endswith("/models/example-flash:generateContent") for r in requests))
        self.assertEqual(requests[0].get_header("X-goog-api-key"), "mock-test-only")
        self.assertNotIn("mock-test-only", json.dumps(bodies))
        self.assertEqual(bodies[0]["systemInstruction"]["parts"], [{"text": "Choose a tool."}])
        self.assertEqual(bodies[0]["contents"], [{"role": "user", "parts": [{"text": "Original claim."}]}])
        self.assertEqual(bodies[0]["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"],
                         _TOOLS[0]["function"]["parameters"])
        self.assertEqual(bodies[2]["toolConfig"]["functionCallingConfig"], {"mode": "ANY", "allowedFunctionNames": ["finish"]})
        self.assertEqual([d["name"] for d in bodies[2]["tools"][0]["functionDeclarations"]], ["finish"])
        self.assertEqual(bodies[2]["contents"][1:], [
            search, {"role": "user", "parts": [{"functionResponse": {
                "id": "google-abc", "name": "search_reviews", "response": {"results": [{"source_id": 0}]}}}]},
            read, {"role": "user", "parts": [{"functionResponse": {
                "name": "read_review", "response": {"text": "Saved passage."}}}]},
        ])

    def test_override_and_key_fallback_with_no_call_to_real_service(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": " ", "GOOGLE_API_KEY": "also-a-test",
                                     "GEMINI_REACT_MODEL": "react-override"}), \
                patch("gemini_react.urlopen", return_value=response(model_action("read_review", {"source_id": 0}))) as send:
            self.adapter(self.messages, False, self.deadline)
            self.assertIn("/react-override:generateContent", send.call_args.args[0].full_url)
            self.assertEqual(send.call_args.args[0].get_header("X-goog-api-key"), "also-a-test")

    def test_search_leads_reserve_a_read_or_abstention_in_native_workflow(self):
        claim = "The riverfront station opened in 2021."
        passage = "The city opened the riverfront station for passengers in April 2021."
        first = {"title": "Station parking fees", "url": "https://review.example.org/parking",
                 "publisher": "Example", "excerpt": "A transport review."}
        second = dict(first, title="Riverfront opening records", url="https://review.example.org/opening",
                      excerpt="This is only a search result.")

        def choose(request, timeout):
            body = json.loads(request.data)
            allowed = body["toolConfig"]["functionCallingConfig"]["allowedFunctionNames"]
            self.assertEqual([d["name"] for d in body["tools"][0]["functionDeclarations"]], allowed)
            part = body["contents"][-1]["parts"][0]
            if "functionResponse" not in part:
                return response(model_action("search_reviews", {"query": "riverfront station opening"}))
            tool_result = part["functionResponse"]
            observation = tool_result["response"]
            if tool_result["name"] == "search_reviews":
                self.assertEqual(allowed, ["read_review", "finish"])
                self.assertIn("read_review", observation["reading_note"])
                for lead in observation["results"]:
                    self.assertFalse(lead["eligible"])
                    self.assertIn("preview", lead)
                    self.assertNotIn("text", lead)
                    if lead["title"] == second["title"]:
                        return response(model_action("read_review", {"source_id": lead["source_id"]}))
                return response(model_action("finish", {"verdict": "unverified", "citations": [],
                                                        "explanation": "No lead addresses the opening date."}))
            self.assertEqual(allowed, ["finish"])
            self.assertTrue(observation["eligible"])
            self.assertEqual(observation["text"], passage)
            return response(model_action("finish", {"verdict": "supported", "explanation": "The opening was in 2021.",
                "citations": [{"source_id": observation["source_id"], "quote": passage}]}))

        for leads, expected in (([first, second], "supported"), ([first], "unverified")):
            with self.subTest(expected=expected), patch("gemini_react.urlopen", side_effect=choose), \
                    patch("react_agent.search_reviews", return_value=leads) as search, \
                    patch("react_agent.fetch_article", return_value={"url": second["url"], "text": passage}) as fetch:
                result = run_claim(claim, [], provider="gemini")
                self.assertEqual(result["verdict"], expected)
                search.assert_called_once()
                if expected == "supported":
                    fetch.assert_called_once_with(second["url"])
                    self.assertEqual(result["sources"][0]["excerpt"], passage)
                else:
                    fetch.assert_not_called()

    def test_tool_observation_must_match_provider_call(self):
        with patch("gemini_react.urlopen", return_value=response(model_action("read_review", {"source_id": 2}))) as send:
            observe(self.messages, self.adapter(self.messages, False, self.deadline), {"text": "saved"})
            self.messages[-1]["tool_call_id"] = "other-call"
            with self.assertRaisesRegex(GeminiReActError, "does not match"):
                self.adapter(self.messages, False, self.deadline)
            self.assertEqual(send.call_count, 1)

    def test_rejects_incomplete_unknown_parallel_or_malformed_actions(self):
        good = model_action("read_review", {"source_id": 2})
        parallel = {"role": "model", "parts": [good["parts"][-1], good["parts"][-1]]}
        fixtures = [response(good, "MAX_TOKENS"), response(parallel), response(model_action("invented", {})),
                    response(model_action("finish", [])), response({"role": "model", "parts": [{"text": "No action"}]}),
                    response({"role": "user", "parts": []}), io.BytesIO(b'{"candidates":[]}'),
                    io.BytesIO(b'x' * 256_001)]
        for fixture in fixtures:
            with self.subTest(fixture=fixture), patch("gemini_react.urlopen", return_value=fixture):
                with self.assertRaises(GeminiReActError):
                    self.adapter(self.messages, False, self.deadline)
        with patch("gemini_react.urlopen", return_value=response(good)), self.assertRaisesRegex(GeminiReActError, "invalid tool"):
            self.adapter(self.messages, True, self.deadline)

    def test_config_deadline_and_http_errors_redact_secrets(self):
        with patch("gemini_react.urlopen") as send:
            with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}), self.assertRaises(GeminiReActError):
                self.adapter(self.messages, False, self.deadline)
            with patch.dict(os.environ, {"GEMINI_REACT_MODEL": "x/y"}), self.assertRaises(GeminiReActError):
                self.adapter(self.messages, False, self.deadline)
            with self.assertRaisesRegex(GeminiReActError, "time limit"):
                self.adapter(self.messages, False, time.monotonic() - 1)
            send.assert_not_called()
            send.side_effect = HTTPError("private-url", 429, "private-response", {}, None)
            with self.assertRaises(GeminiReActError) as error:
                self.adapter(self.messages, False, self.deadline)
        self.assertIn("429", str(error.exception))
        self.assertNotIn("private", str(error.exception))
        self.assertNotIn("mock-test-only", str(error.exception))


if __name__ == "__main__":
    unittest.main()
