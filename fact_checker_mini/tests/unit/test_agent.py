"""Unit tests for agent.py."""

import json
import socket
from itertools import chain, repeat
from unittest.mock import Mock, call

import httpx
import pytest
from groq import APIConnectionError, APIError, APIStatusError, APITimeoutError
from groq.types import CompletionUsage
from groq.types.chat import ChatCompletion, ChatCompletionChunk
from pydantic import ValidationError
from typing import cast

from fact_checker_mini import agent, tools


ARTICLE_URL = "https://example.com/article"
QUOTE = "The council approved twelve million dollars for the library."
CLAIMS = {"claims": [{"id": "c1", "text": "The library budget is $12 million."}]}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Fail closed if a test accidentally attempts an external operation."""
    def deny(*args, **kwargs):
        raise AssertionError("Real network access is forbidden.")

    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)
    monkeypatch.setattr(httpx.Client, "send", deny)
    monkeypatch.setattr(agent, "Groq", Mock(side_effect=deny))
    monkeypatch.setattr(tools, "search_web", Mock(side_effect=deny))
    monkeypatch.setattr(tools, "retrieve_article", Mock(side_effect=deny))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)


@pytest.fixture
def article():
    return tools.TextContent(
        source=ARTICLE_URL,
        title="Council records",
        text=QUOTE,
        original_characters=len(QUOTE),
    )


@pytest.fixture(autouse=True)
def fake_clock(monkeypatch):
    """Advance cooldowns deterministically without sleeping."""
    clock = [0.0]

    def advance(seconds):
        assert seconds >= 0
        clock[0] += seconds

    monkeypatch.setattr(agent, "monotonic", lambda: clock[0])
    monkeypatch.setattr(agent, "sleep", advance)
    return clock


def tool_call(name, arguments, call_id="call_1"):
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": (
                arguments if isinstance(arguments, str)
                else json.dumps(arguments)
            ),
        },
    }


def completion(*calls, finish_reason="tool_calls"):
    return ChatCompletion.model_validate({
        "id": "completion_test",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [{
            "index": 0,
            "finish_reason": finish_reason,
            "message": {"role": "assistant", "tool_calls": list(calls)},
        }],
    })


def draft(verdict="insufficient_evidence", citations=None):
    return {
        "summary": "Assessment of a fictional library budget claim.",
        "results": [{
            "claim_id": "c1",
            "verdict": verdict,
            "explanation": "Assessment based on the available records.",
            "citations": [] if citations is None else citations,
        }],
        "limitations": [],
    }


def citation(relationship="supports", **changes):
    value = {
        "url": ARTICLE_URL,
        "quote": QUOTE,
        "relationship": relationship,
        "explanation": "The record states the approved budget.",
    }
    return value | changes


def run_agent(responses, *, config=None, user_input="Check this claim.", **kwargs):
    client = Mock()
    client.chat.completions.create.side_effect = responses
    # Fixed response sequences isolate individual behaviors. Follow-up tests
    # explicitly enable the additional exploration used by the real app.
    settings = {
        "model": "test-model", "stream": False, "max_inconclusive_followups": 0,
    }
    settings.update(config or {})
    runner = agent.FactCheckingAgent(agent.AgentConfig(**settings), client)
    events = list(runner.investigate(user_input, **kwargs))
    completed = [event for event in events if event.kind == "completed"]
    assert len(completed) == 1
    assert events[-1].kind == "completed"
    report = agent.FactCheckReport.model_validate(completed[0].data["report"])
    return client, events, report


def observations(events):
    return [
        event.data["observation"]
        for event in events if event.kind == "tool_result"
    ]


@pytest.mark.parametrize("name,arguments", [
    ("unknown_tool", {}),
    ("search_web", "{invalid"),
    ("search_web", {"query": "claim", "max_results": True}),
    ("retrieve_article", {"url": ""}),
])
def test_execute_tool_rejects_invalid_calls(name, arguments):
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    result = tools.ToolResponse.model_validate_json(agent.execute_tool(name, raw))
    assert result.ok is False
    assert result.error
    cast(Mock, tools.search_web).assert_not_called()
    cast(Mock, tools.retrieve_article).assert_not_called()


def test_execute_search_serializes_results(monkeypatch):
    search = Mock(return_value=[tools.SearchResult(
        title="Records", url=ARTICLE_URL, snippet=QUOTE,
    )])
    monkeypatch.setattr(tools, "search_web", search)
    result = json.loads(agent.execute_tool("search_web", '{"query":"budget"}'))
    assert result["ok"] is True
    assert result["data"]["results"][0]["url"] == ARTICLE_URL
    search.assert_called_once_with(query="budget", max_results=3)


def test_execute_retrieval_serializes_article(monkeypatch, article):
    retrieve = Mock(return_value=article)
    monkeypatch.setattr(tools, "retrieve_article", retrieve)
    result = json.loads(agent.execute_tool(
        "retrieve_article", json.dumps({"url": ARTICLE_URL})
    ))
    assert result["data"] == article.model_dump()
    retrieve.assert_called_once_with(url=ARTICLE_URL)


def test_execute_upload_uses_registered_bytes_only():
    result = json.loads(agent.execute_tool(
        "extract_text_file", '{"file_id":"upload_1"}',
        {"upload_1": b"A factual claim."},
    ))
    assert result["ok"] is True
    assert result["data"]["source"] == "upload:upload_1"
    assert result["data"]["text"] == "A factual claim."


def test_execute_upload_rejects_unregistered_id():
    result = json.loads(agent.execute_tool(
        "extract_text_file", '{"file_id":"/etc/passwd"}', {}
    ))
    assert result["ok"] is False
    assert "unavailable" in result["error"]


@pytest.mark.parametrize("failure,expected", [
    (tools.ToolError("Search unavailable."), "Search unavailable."),
    (RuntimeError("secret-value"), "The tool failed unexpectedly."),
])
def test_execute_tool_handles_errors(monkeypatch, failure, expected):
    monkeypatch.setattr(tools, "search_web", Mock(side_effect=failure))
    result = json.loads(agent.execute_tool("search_web", '{"query":"budget"}'))
    assert result == {"ok": False, "data": None, "error": expected}
    assert "secret-value" not in json.dumps(result)


@pytest.mark.parametrize("verdict,relationship", [
    ("supported", "supports"), ("contradicted", "contradicts"),
])
def test_loop_completes_with_retrieved_citations(
    monkeypatch, article, verdict, relationship,
):
    monkeypatch.setattr(tools, "retrieve_article", Mock(return_value=article))
    client, events, report = run_agent([
        completion(tool_call("record_claims", CLAIMS, "claims")),
        completion(tool_call("retrieve_article", {"url": ARTICLE_URL}, "fetch")),
        completion(tool_call(
            "finish_report", draft(verdict, [citation(relationship)]), "finish"
        )),
    ])
    assert report.status == "completed"
    assert report.results[0].verdict == verdict
    assert report.results[0].citations[0].quote == QUOTE
    assert any(event.kind == "claims" for event in events)
    messages = client.chat.completions.create.call_args_list[2].kwargs["messages"]
    observation = next(message for message in messages
                       if message.get("tool_call_id") == "fetch")
    assert json.loads(observation["content"])["data"]["text"] == QUOTE
    client.close.assert_not_called()


def test_insufficient_evidence_does_not_require_citations():
    _, _, report = run_agent([
        completion(tool_call("record_claims", CLAIMS)),
        completion(tool_call("finish_report", draft())),
    ])
    assert report.status == "completed"
    assert report.results[0].verdict == "insufficient_evidence"


@pytest.mark.parametrize("problem", [
    "missing_claim", "duplicate_claim", "unknown_claim",
    "missing_citation", "wrong_relationship", "unknown_source", "false_quote",
])
def test_report_validation_rejects_invalid_evidence(article, problem):
    state = agent.InvestigationState(
        claims=[agent.Claim(**CLAIMS["claims"][0])],
        evidence={ARTICLE_URL: article},
    )
    payload = draft("supported", [citation()])
    result = payload["results"][0]
    if problem == "missing_claim":
        payload["results"] = []
    elif problem == "duplicate_claim":
        payload["results"].append(dict(result))
    elif problem == "unknown_claim":
        result["claim_id"] = "unknown"
    elif problem == "missing_citation":
        result["citations"] = []
    elif problem == "wrong_relationship":
        result["citations"][0]["relationship"] = "context"
    elif problem == "unknown_source":
        result["citations"][0]["url"] = "https://unknown.example/article"
    else:
        result["citations"][0]["quote"] = "A quotation that was never retrieved."
    with pytest.raises(agent.AgentStop):
        agent._validate_report(agent.ReportDraft.model_validate(payload), state)


def test_invalid_report_can_be_corrected():
    _, events, report = run_agent([
        completion(tool_call("record_claims", CLAIMS)),
        completion(tool_call("finish_report", draft("supported"))),
        completion(tool_call("finish_report", draft())),
    ])
    assert report.status == "completed"
    assert [item["ok"] for item in observations(events)] == [True, False, True]


@pytest.mark.parametrize("name,arguments", [
    ("unknown", {}), ("search_web", "{bad json"),
])
def test_malformed_action_is_returned_to_model(name, arguments):
    client, events, report = run_agent([
        completion(tool_call(name, arguments, "bad")),
        completion(tool_call("record_claims", CLAIMS)),
        completion(tool_call("finish_report", draft())),
    ])
    assert report.status == "completed"
    assert observations(events)[0]["ok"] is False
    messages = client.chat.completions.create.call_args_list[1].kwargs["messages"]
    assert any(message.get("tool_call_id") == "bad" for message in messages)


def test_empty_search_is_not_a_contradiction(monkeypatch):
    monkeypatch.setattr(tools, "search_web", Mock(return_value=[]))
    _, events, report = run_agent([
        completion(tool_call("record_claims", CLAIMS)),
        completion(tool_call("search_web", {"query": "budget"})),
        completion(tool_call("finish_report", draft())),
    ])
    assert observations(events)[1]["data"] == {"results": []}
    assert report.results[0].verdict == "insufficient_evidence"


@pytest.mark.parametrize("fails", [False, True])
def test_repeated_searches_do_not_repeat_external_requests(monkeypatch, fails):
    search = Mock(side_effect=tools.ToolError("Unavailable")) if fails else Mock(
        return_value=[]
    )
    monkeypatch.setattr(tools, "search_web", search)
    _, events, report = run_agent([
        completion(tool_call("record_claims", CLAIMS)),
        completion(tool_call("search_web", {"query": "Library budget"})),
        completion(tool_call("search_web", {
            "query": "library   BUDGET", "max_results": 10,
        })),
        completion(tool_call("finish_report", draft())),
    ])
    search.assert_called_once()
    assert "already attempted" in observations(events)[2]["error"]
    assert report.status == "completed"


@pytest.mark.parametrize("config,reason", [
    ({"max_iterations": 1}, "Iteration limit"),
    ({"max_api_calls": 1}, "API call limit"),
    ({"max_tool_calls": 1}, "Tool call limit"),
    ({"max_total_tokens": 1}, "token budget"),
])
def test_execution_limits_return_incomplete_reports(config, reason):
    client, _, report = run_agent([
        completion(tool_call("record_claims", CLAIMS)),
        completion(tool_call("finish_report", draft())),
    ], config=config)
    assert report.status == "incomplete"
    assert reason in report.stop_reason
    if report.claims:
        assert report.results[0].verdict == "insufficient_evidence"
    assert client.chat.completions.create.call_count <= 2


def test_search_limit_prevents_external_request():
    _, events, _ = run_agent([
        completion(tool_call("search_web", {"query": "budget"})),
    ], config={"max_searches": 0, "max_iterations": 1})
    cast(Mock, tools.search_web).assert_not_called()
    assert "Search budget exhausted" in observations(events)[0]["error"]


def test_repeated_invalid_actions_stop_early():
    client, _, report = run_agent([
        completion(tool_call("unknown", {})) for _ in range(5)
    ])
    assert client.chat.completions.create.call_count == 3
    assert "repeated invalid" in report.stop_reason


def test_cancelled_investigation_makes_no_llm_request():
    client, _, report = run_agent([], cancelled=lambda: True)
    client.chat.completions.create.assert_not_called()
    assert report.stop_reason == "Investigation cancelled."


def test_time_limit_makes_no_llm_request(monkeypatch):
    monkeypatch.setattr(
        agent, "monotonic", Mock(side_effect=chain([0.0], repeat(2.0)))
    )
    client, _, report = run_agent([], config={"max_seconds": 1.0})
    client.chat.completions.create.assert_not_called()
    assert "time limit" in report.stop_reason


@pytest.mark.parametrize("text", ["", "   ", "x" * 30_001])
def test_invalid_input_is_rejected_before_llm_call(text):
    client, _, report = run_agent([], user_input=text)
    client.chat.completions.create.assert_not_called()
    assert report.status == "incomplete"


@pytest.mark.parametrize("status,expected_calls", [(401, 1), (429, 2), (503, 2)])
def test_api_retry_policy(status, expected_calls):
    response = httpx.Response(
        status, request=httpx.Request("POST", "https://api.groq.com/test")
    )
    error = APIStatusError("private-detail", response=response, body=None)
    client, events, report = run_agent([error, error])
    assert client.chat.completions.create.call_count == expected_calls
    assert report.status == "incomplete"
    assert "private-detail" not in repr(events)


def test_transient_api_error_can_recover():
    response = httpx.Response(
        503, request=httpx.Request("POST", "https://api.groq.com/test")
    )
    error = APIStatusError("temporary", response=response, body=None)
    client, _, report = run_agent([
        error,
        completion(tool_call("record_claims", CLAIMS)),
        completion(tool_call("finish_report", draft())),
    ])
    assert report.status == "completed"
    assert client.chat.completions.create.call_count == 3


class FakeStream:
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    def __iter__(self):
        yield from self.chunks

    def close(self):
        self.closed = True


def chunk(arguments="", *, name=None, call_id=None, finish_reason=None):
    delta = {}
    if arguments or name or call_id:
        delta["tool_calls"] = [{
            "index": 0, "id": call_id, "type": "function",
            "function": {"name": name, "arguments": arguments},
        }]
    return ChatCompletionChunk.model_validate({
        "id": "stream_test", "object": "chat.completion.chunk",
        "created": 0, "model": "test-model",
        "choices": [{
            "index": 0, "delta": delta, "finish_reason": finish_reason,
        }],
    })


def test_streamed_arguments_are_assembled_before_dispatch():
    raw = json.dumps(CLAIMS)
    first = FakeStream([
        chunk(raw[:12], name="record_claims", call_id="claims"),
        chunk(raw[12:]), chunk(finish_reason="tool_calls"),
    ])
    second = FakeStream([
        chunk(json.dumps(draft()), name="finish_report", call_id="finish"),
        chunk(finish_reason="tool_calls"),
    ])
    _, events, report = run_agent([first, second], config={"stream": True})
    assert report.status == "completed"
    assert first.closed and second.closed
    deltas = [event for event in events if event.kind == "structured_delta"]
    assert all(event.data["validated"] is False for event in deltas)
    assert deltas[0].data["fragment"] + deltas[1].data["fragment"] == raw
    kinds = [event.kind for event in events]
    assert kinds.index("structured_delta") < kinds.index("claims")


@pytest.mark.parametrize("finish_reason", [None, "length", "stop"])
def test_incomplete_stream_never_executes_tool(finish_reason):
    stream = FakeStream([
        chunk('{"query":"budget"}', name="search_web", call_id="search"),
        chunk(finish_reason=finish_reason),
    ])
    _, _, report = run_agent([stream], config={"stream": True})
    assert stream.closed
    cast(Mock, tools.search_web).assert_not_called()
    assert "complete tool calls" in report.stop_reason


def test_owned_client_is_closed(monkeypatch):
    client = Mock()
    client.chat.completions.create.return_value = completion(tool_call(
        "finish_report", {"summary": "No factual claims.", "results": [],
                          "limitations": []},
    ))
    constructor = Mock(return_value=client)
    monkeypatch.setattr(agent, "Groq", constructor)
    runner = agent.FactCheckingAgent(agent.AgentConfig.model_validate({
        "model": "test",
        "stream": False,
    }))
    events = list(runner.investigate("A subjective opinion."))
    assert events[-1].data["report"]["status"] == "completed"
    assert constructor.call_args.kwargs["max_retries"] == 0
    client.close.assert_called_once()


@pytest.mark.parametrize("changes", [
    {"model": ""}, {"max_iterations": 0}, {"max_api_retries": 3},
    {"max_searches": -1}, {"stream": "true"},
])
def test_config_rejects_invalid_values(changes):
    with pytest.raises(ValidationError):
        agent.AgentConfig(**({"model": "test-model"} | changes))


def test_search_snippet_cannot_be_used_as_retrieved_article(monkeypatch):
    monkeypatch.setattr(tools, "search_web", Mock(return_value=[
        tools.SearchResult(title="Records", url=ARTICLE_URL, snippet=QUOTE)
    ]))
    _, events, report = run_agent([
        completion(tool_call("record_claims", CLAIMS)),
        completion(tool_call("search_web", {"query": "budget"})),
        completion(tool_call("finish_report", draft("supported", [citation()]))),
        completion(tool_call("finish_report", draft())),
    ])
    assert observations(events)[2]["ok"] is False
    assert "successfully retrieved" in observations(events)[2]["error"]
    assert report.results[0].verdict == "insufficient_evidence"


def test_duplicate_claim_ids_are_rejected():
    _, events, _ = run_agent([
        completion(tool_call("record_claims", {
            "claims": CLAIMS["claims"] * 2,
        })),
    ], config={"max_iterations": 1})
    assert "unique" in observations(events)[0]["error"]
    assert not any(event.kind == "claims" for event in events)


def test_context_limit_prevents_llm_request():
    client, _, report = run_agent(
        [], user_input="x" * 15_000,
        config={"max_context_characters": 10_000},
    )
    client.chat.completions.create.assert_not_called()
    assert "context limit" in report.stop_reason


def test_oversized_stream_is_closed_without_dispatch():
    stream = FakeStream([
        chunk("x" * 2_000, name="search_web", call_id="search"),
    ])
    _, _, report = run_agent(
        [stream], config={"stream": True, "max_response_characters": 1_000},
    )
    assert stream.closed
    cast(Mock, tools.search_web).assert_not_called()
    assert "response size limit" in report.stop_reason


def test_state_does_not_leak_between_investigations():
    client = Mock()
    client.chat.completions.create.side_effect = [
        completion(tool_call("record_claims", CLAIMS)),
        completion(tool_call("finish_report", draft())),
        completion(tool_call("finish_report", {
            "summary": "No factual claims.", "results": [], "limitations": [],
        })),
    ]
    runner = agent.FactCheckingAgent(
       agent.AgentConfig.model_validate({
           "model": "test-model",
           "stream": False,
        }), 
        client,
    )
    first = list(runner.investigate("First input."))
    second = list(runner.investigate("Second input."))
    assert len(first[-1].data["report"]["claims"]) == 1
    assert second[-1].data["report"]["claims"] == []
    assert second[-1].data["usage"]["api_calls"] == 1


def test_provider_reset_does_not_add_local_token_wait(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(agent, "monotonic", lambda: clock[0])
    limits = agent._GroqRateLimits(agent.AgentConfig(
        model="test", groq_tpm=8000, groq_rpm=30,
    ))
    limits.reserve(1419)
    limits.observe_headers({
        "x-ratelimit-limit-tokens": "8000",
        "x-ratelimit-remaining-tokens": "6383",
        "x-ratelimit-reset-tokens": "9s",
    })
    assert limits.delay(8000) == 9
    clock[0] = 9
    assert limits.delay(8000) == 0
    assert not limits.wait_reasons


def test_reset_preserves_rpm_wait(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(agent, "monotonic", lambda: clock[0])
    limits = agent._GroqRateLimits(agent.AgentConfig(
        model="test", groq_tpm=8000, groq_rpm=1,
    ))
    limits.reserve(1000)
    limits.observe_headers({
        "x-ratelimit-remaining-tokens": "0",
        "x-ratelimit-reset-tokens": "9s",
    })
    clock[0] = 9
    assert limits.delay(2000) == 51
    assert limits.wait_reasons == {"configured_rpm": 51}


@pytest.mark.parametrize("configured,reported,expected", [
    (8000, 16000, 8000), (16000, 8000, 8000),
])
def test_capacity_honors_both_limits(configured, reported, expected):
    limits = agent._GroqRateLimits(agent.AgentConfig(
        model="test", groq_tpm=configured,
    ))
    limits.observe_headers({"x-ratelimit-limit-tokens": str(reported)})
    assert limits.token_capacity() == expected


def test_compaction_preserves_pairing_and_source_data():
    original = [{
        "role": "tool", "tool_call_id": "fetch",
        "content": tools.ToolResponse(ok=True, data={
            "source": ARTICLE_URL, "text": "A" * 30000, "truncated": False,
        }).model_dump_json(),
    }, {
        "role": "tool", "tool_call_id": "search",
        "content": tools.ToolResponse(ok=True, data={"results": [{
            "url": ARTICLE_URL, "snippet": "B" * 5000,
        }]}).model_dump_json(),
    }]
    compact = agent._compact_context(original, 1000, 100)
    assert compact[0]["tool_call_id"] == "fetch"
    data = json.loads(compact[0]["content"])["data"]
    assert len(data["text"]) == 1000 and data["truncated"]
    assert data["source"] == ARTICLE_URL
    snippet = json.loads(compact[1]["content"])["data"]["results"][0]
    assert len(snippet["snippet"]) == 100 and snippet["snippet_truncated"]
    assert len(json.loads(original[0]["content"])["data"]["text"]) == 30000


def test_direct_claim_tools_and_output_are_small():
    client, events, report = run_agent([
        completion(tool_call("record_claims", CLAIMS)),
        completion(tool_call("finish_report", draft())),
    ], config={"groq_tpm": 8000})
    request = client.chat.completions.create.call_args_list[0].kwargs
    names = {tool["function"]["name"] for tool in request["tools"]}
    assert names == {"record_claims", "finish_report"}
    assert request["max_completion_tokens"] == 1024
    assert report.status == "completed"


def test_premature_search_is_not_executed():
    _, events, report = run_agent([
        completion(tool_call("search_web", {"query": "budget"})),
        completion(tool_call("record_claims", CLAIMS)),
        completion(tool_call("finish_report", draft())),
    ])
    cast(Mock, tools.search_web).assert_not_called()
    assert "before searching" in observations(events)[0]["error"]
    assert report.status == "completed"


def test_long_evidence_fits_and_citations_keep_full_source(monkeypatch):
    article_text = "A" * 20000 + " " + QUOTE
    monkeypatch.setattr(
        tools, "retrieve_article", Mock(return_value=tools.TextContent(
            source=ARTICLE_URL,
            text=article_text,
            original_characters=len(article_text),
        )),
    )
    client, events, report = run_agent([
        completion(tool_call("record_claims", CLAIMS)),
        completion(tool_call("retrieve_article", {"url": ARTICLE_URL})),
        completion(tool_call("finish_report", draft("supported", [citation()]))),
    ], config={"groq_tpm": 8000})
    assert report.status == "completed"
    final = client.chat.completions.create.call_args_list[-1].kwargs
    assert len(final["messages"][-2]["content"]) < 5000
    assert report.results[0].citations[0].quote == QUOTE


def test_provider_usage_calibrates_estimate():
    first = completion(tool_call("record_claims", CLAIMS))
    first.usage = CompletionUsage(
        prompt_tokens=800, completion_tokens=100, total_tokens=900,
    )
    client, events, report = run_agent([
        first, completion(tool_call("finish_report", draft())),
    ])
    budgets = diagnostics(events, "request_budget")
    assert budgets[1]["bytes_per_input_token"] > 4
    assert report.status == "completed"


def schema_error():
    return APIError(
        "Tool call validation failed: record_claims missing text; private-detail",
        request=httpx.Request("POST", "https://api.groq.com/test"),
        body=None,
    )


def test_schema_retry_corrects_request():
    client, events, report = run_agent([
        schema_error(),
        completion(tool_call("record_claims", CLAIMS)),
        completion(tool_call("finish_report", draft())),
    ])
    assert report.status == "completed"
    requests = client.chat.completions.create.call_args_list
    first = requests[0].kwargs["messages"]
    second = requests[1].kwargs["messages"]
    assert len(second) == len(first) + 1
    assert second[-1]["role"] == "system"
    assert 'do not use "claim"' in second[-1]["content"]
    assert "private-detail" not in repr(second)
    assert "private-detail" not in repr(events)
    errors = [event for event in events if event.kind == "error"]
    assert errors[0].data["category"] == "tool_validation"


@pytest.mark.parametrize("retries", [0, 1, 2])
def test_schema_retry_is_bounded(retries):
    client, events, report = run_agent(
        [schema_error()] * 3,
        config={"max_api_retries": retries},
    )
    assert client.chat.completions.create.call_count == retries + 1
    assert report.status == "incomplete"
    assert report.stop_reason == "Groq rejected generated tool arguments."


@pytest.mark.parametrize("kind,category,calls", [
    (APIError, "api_error", 1),
    (APIConnectionError, "connection", 2),
    (APITimeoutError, "timeout", 2),
])
def test_error_categories(kind, category, calls):
    request = httpx.Request("POST", "https://api.groq.com/test")
    if kind is APIError:
        error = kind("private-detail", request=request, body=None)
    else:
        error = kind(request=request)
    client, events, report = run_agent([error] * 2)
    errors = [e for e in events if e.kind == "error"]
    assert errors[0].data["category"] == category
    assert client.chat.completions.create.call_count == calls
    assert report.status == "incomplete"
    assert "private-detail" not in repr(events)


@pytest.mark.parametrize("code,category,retry", [
    ("tool_use_failed", "tool_validation", True),
    ("json_validate_failed", "response_generation", True),
    ("stream_error", "server", True),
    ("internal_server_error", "server", True),
    ("invalid_request_error", "api_error", False),
    ("private-provider-value", "api_error", False),
])
@pytest.mark.parametrize("nested", [False, True])
def test_provider_error_metadata_is_safe_and_retries_are_bounded(code, category, retry, nested):
    payload = {"code": code, "type": "private-type", "message": "private-message",
               "failed_generation": "private-generated-content"}
    error = APIError(
        "private-message", request=httpx.Request("POST", "https://api.groq.com/test"),
        body={"error": payload} if nested else payload,
    )

    client, events, report = run_agent([error, error])

    details = diagnostics(events, "api_error_classified")[0]
    assert details["category"] == category
    assert details["retrying"] is retry
    assert details["provider_error_code"] == (
        "unrecognized" if code == "private-provider-value" else code
    )
    assert client.chat.completions.create.call_count == (2 if retry else 1)
    assert report.status == "incomplete"
    assert "private-" not in repr(events)


def test_stream_failure_closes_partial_stream_before_successful_retry():
    class FailedStream:
        closed = False

        def __iter__(self):
            yield chunk('{"claims":', name="record_claims", call_id="partial")
            raise APIError(
                "Stream interrupted", request=httpx.Request("POST", "https://api.groq.com/test"),
                body={"code": "stream_error"},
            )

        def close(self):
            self.closed = True

    failed = FailedStream()
    client, events, report = run_agent([
        failed,
        FakeStream([chunk(json.dumps(CLAIMS), name="record_claims", call_id="complete"),
                    chunk(finish_reason="tool_calls")]),
        FakeStream([chunk(json.dumps(draft()), name="finish_report", call_id="report"),
                    chunk(finish_reason="tool_calls")]),
    ], config={"stream": True})

    assert failed.closed
    assert report.status == "completed"
    assert client.chat.completions.create.call_count == 3
    assert len([event for event in events if event.kind == "claims"]) == 1


def test_stream_schema_error_closes_stream():
    class FailedStream:
        closed = False

        def __iter__(self):
            raise schema_error()

        def close(self):
            self.closed = True

    failed = FailedStream()
    client, events, report = run_agent(
        [failed],
        config={"stream": True, "max_api_retries": 0},
    )
    assert failed.closed
    assert report.stop_reason == "Groq rejected generated tool arguments."


def diagnostics(events, activity):
    return [e.data for e in events if e.data.get("activity") == activity]


def test_diagnostic_measurements(monkeypatch, article):
    monkeypatch.setattr(tools, "retrieve_article", Mock(return_value=article))
    client, events, report = run_agent([
        completion(tool_call("record_claims", CLAIMS)),
        completion(tool_call("retrieve_article", {"url": ARTICLE_URL})),
        completion(tool_call("finish_report", draft())),
    ])
    assert report.status == "completed"
    assert len(diagnostics(events, "request_budget")) == 3
    assert len(diagnostics(events, "request_response")) == 3
    assert diagnostics(events, "claims_recorded")[0]["claim_count"] == 1
    fetched = next(
        data for data in diagnostics(events, "tool_finished")
        if data["tool"] == "retrieve_article"
    )
    assert fetched["retrieved_text_characters"] == len(QUOTE)
    assert fetched["duration_seconds"] >= 0
    assert QUOTE not in repr([e.data for e in events if e.data.get("activity")])


@pytest.mark.parametrize("config,reason", [
    ({"max_total_tokens": 1}, "Investigation token budget"),
    ({"groq_tpm": 1}, "Single request exceeds Groq token capacity"),
])
def test_separate_budget_diagnostics(config, reason):
    client, events, report = run_agent([], config=config)
    assert report.stop_reason.startswith(reason)
    client.chat.completions.create.assert_not_called()
    assert diagnostics(events, "request_budget")


def test_cooldown_reason_uses_fake_clock(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(agent, "monotonic", lambda: clock[0])
    limits = agent._GroqRateLimits(agent.AgentConfig(model="test", groq_rpm=1))
    limits.reserve(100)
    assert limits.delay(100) == 60
    assert limits.wait_reasons == {"configured_rpm": 60}
    clock[0] = 61
    assert limits.delay(100) == 0
    assert limits.wait_reasons == {}


def test_failed_request_reservation_diagnostic():
    response = httpx.Response(401, request=httpx.Request("POST", ARTICLE_URL))
    client, events, report = run_agent([
        APIStatusError("private-detail", response=response, body=None),
    ])
    failed = diagnostics(events, "request_failed")[0]
    assert failed["accounting_basis"] == "full_reservation_retained"
    assert failed["reserved_request_tokens"] > 0
    assert "private-detail" not in repr(failed)


def test_provider_schema_diagnostics_extract_fields_without_values(caplog):
    error = APIError(
        "Tool call validation failed: parameters for tool record_claims "
        "did not match schema: errors: [`/claims/0`: missing properties: "
        "'text', `/claims/0`: additionalProperties 'claim' not allowed] "
        "private-secret",
        request=httpx.Request("POST", ARTICLE_URL),
        body={"failed_generation": "private-generated-content"},
    )
    _, events, report = run_agent([error], config={"max_api_retries": 0})

    details = diagnostics(events, "api_error_classified")[0]
    assert details["failed_tool"] == "record_claims"
    assert details["schema_paths"] == ["/claims/0"]
    assert details["missing_fields"] == ["text"]
    assert details["unexpected_fields"] == ["claim"]
    assert details["failed_generation_present"] is True
    assert "private-secret" not in repr(events) + caplog.text
    assert "private-generated-content" not in repr(events) + caplog.text
    assert report.status == "incomplete"


def test_provider_schema_paths_redact_arbitrary_content():
    error = APIError(
        "parameters for tool private_tool: `/results/private-secret/quote`: "
        "missing properties: 'private_field'",
        request=httpx.Request("POST", ARTICLE_URL), body=None,
    )

    details = agent._provider_validation_details(error)

    assert details["failed_tool"] is None
    assert details["schema_paths"] == ["/results/<unknown>/quote"]
    assert details["missing_fields"] == []
    assert "private" not in repr(details)


def test_retry_recovery_and_final_outcome_are_logged():
    _, events, report = run_agent([
        schema_error(),
        completion(tool_call("record_claims", CLAIMS)),
        completion(tool_call("finish_report", draft())),
    ])

    assert len(diagnostics(events, "request_recovered")) == 1
    outcome = diagnostics(events, "investigation_finished")[0]
    assert outcome["status"] == report.status == "completed"
    assert outcome["failed_requests"] == 1
    assert outcome["recovered_retries"] == 1
    classified = diagnostics(events, "api_error_classified")[0]
    assert classified["retrying"] is True
    assert classified["iteration"] == 1
    assert classified["run_id"] == outcome["run_id"]


def test_final_failed_retry_is_distinguished_from_recovered_request():
    _, events, report = run_agent([schema_error(), schema_error()])

    failures = diagnostics(events, "api_error_classified")
    assert [failure["retrying"] for failure in failures] == [True, False]
    assert diagnostics(events, "request_recovered") == []
    outcome = diagnostics(events, "investigation_finished")[0]
    assert outcome["status"] == report.status == "incomplete"
    assert outcome["failed_requests"] == 2
    assert outcome["recovered_retries"] == 0


def test_local_schema_failure_logs_path_without_input_values(caplog):
    _, events, _ = run_agent([
        completion(tool_call("record_claims", {
            "claims": [{"id": "c1", "text": {"private": "secret-value"}}],
        })),
    ], config={"max_iterations": 1})

    details = diagnostics(events, "local_schema_validation_failed")[0]
    assert details["tool"] == "record_claims"
    assert details["schema_paths"] == ["/claims/0/text"]
    assert "secret-value" not in repr(events) + caplog.text


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("detail", [
    "missing properties: 'citations', additionalProperties 'evidence' not allowed",
    "missing properties: 'claim_id', 'explanation', 'citations', "
    "additionalProperties 'id', 'evidence' not allowed",
])
def test_report_schema_retry_targets_report_tool(
    monkeypatch, article, stream, detail,
):
    monkeypatch.setattr(tools, "retrieve_article", Mock(return_value=article))
    error = APIError(
        "Tool call validation failed: parameters for tool finish_report "
        "did not match schema: errors: [`/results/0`: " + detail + "] private-detail",
        request=httpx.Request("POST", ARTICLE_URL), body=None,
    )

    def response(name, arguments):
        if not stream:
            return completion(tool_call(name, arguments))
        return FakeStream([
            chunk(json.dumps(arguments), name=name, call_id="call_1"),
            chunk(finish_reason="tool_calls"),
        ])

    class FailedStream(FakeStream):
        def __iter__(self):
            raise error

    stream_failure = FailedStream([])
    failure = stream_failure if stream else error
    client, events, report = run_agent([
        response("record_claims", CLAIMS),
        response("retrieve_article", {"url": ARTICLE_URL}),
        failure,
        response("finish_report", draft("supported", [citation()])),
    ], config={"stream": stream})

    assert report.status == "completed"
    retried = client.chat.completions.create.call_args_list[-1].kwargs
    assert retried["tool_choice"] == {
        "type": "function", "function": {"name": "finish_report"},
    }
    correction = retried["messages"][-1]
    assert correction["role"] == "system"
    assert "Expected schema:" in correction["content"]
    assert "Use claim_id, not id; use citations, not evidence" in correction["content"]
    assert "For record_claims" not in correction["content"]
    assert "private-detail" not in repr(retried) + repr(events)
    assert len(diagnostics(events, "request_recovered")) == 1
    if stream:
        assert stream_failure.closed


def test_unregistered_search_retry_uses_only_offered_tools():
    error = APIError(
        "Tool call validation failed: attempted to call tool 'search' "
        "which was not in request.tools",
        request=httpx.Request("POST", ARTICLE_URL), body=None,
    )
    client, events, report = run_agent([
        error,
        completion(tool_call("record_claims", CLAIMS)),
        completion(tool_call("finish_report", draft())),
    ])

    retry = client.chat.completions.create.call_args_list[1].kwargs
    assert retry["tool_choice"] == "required"
    correction = retry["messages"][-1]["content"]
    assert "exact tool names: record_claims, finish_report" in correction
    assert "Record submitted claims before searching" in correction
    assert report.status == "completed"
    cast(Mock, tools.search_web).assert_not_called()
    failure = diagnostics(events, "api_error_classified")[0]
    assert "unregistered_tool" in failure["validation_categories"]


def test_schema_diagnostics_capture_multiple_unexpected_fields():
    error = APIError(
        "parameters for tool finish_report: `/results/0`: "
        "missing properties: 'claim_id', 'explanation', 'citations', "
        "`/results/0`: additionalProperties 'id', 'evidence' not allowed",
        request=httpx.Request("POST", ARTICLE_URL), body=None,
    )

    details = agent._provider_validation_details(error)

    assert details["unexpected_fields"] == ["evidence", "id"]
    assert details["missing_fields"] == ["citations", "claim_id", "explanation"]


def test_schema_correction_ignores_unoffered_tool_names():
    correction = agent._schema_correction(agent.CONTROL_TOOLS, "private-tool")

    assert "private-tool" not in correction
    assert "Expected schema:" not in correction
    assert "exact tool names: record_claims, finish_report" in correction


def report_completion(value, *, finish_reason="stop", usage=None):
    """Build a non-streamed structured report response without an API call."""
    return ChatCompletion.model_validate({
        "id": "report_test", "object": "chat.completion",
        "created": 0, "model": "openai/gpt-oss-120b",
        "choices": [{
            "index": 0, "finish_reason": finish_reason,
            "message": {
                "role": "assistant",
                "content": value if isinstance(value, str) else json.dumps(value),
            },
        }],
        "usage": usage,
    })


def strict_actions(stream=False):
    """Model decisions leading to the separate report request."""
    calls = [
        ("record_claims", CLAIMS),
        ("retrieve_article", {"url": ARTICLE_URL}),
        ("finish_report", {}),
    ]
    if not stream:
        return [completion(tool_call(name, arguments)) for name, arguments in calls]
    return [FakeStream([
        chunk(json.dumps(arguments), name=name, call_id=f"call_{index}"),
        chunk(finish_reason="tool_calls"),
    ]) for index, (name, arguments) in enumerate(calls)]


@pytest.mark.parametrize("model", sorted(agent.STRICT_REPORT_MODELS))
@pytest.mark.parametrize("stream", [False, True])
def test_strict_report_uses_separate_schema_request(
    monkeypatch, article, model, stream,
):
    monkeypatch.setattr(tools, "retrieve_article", Mock(return_value=article))
    actions = strict_actions(stream)
    client, events, report = run_agent([
        *actions,
        report_completion(draft("supported", [citation()]), usage={
            "prompt_tokens": 900, "completion_tokens": 300, "total_tokens": 1200,
        }),
    ], config={"model": model, "stream": stream})

    assert report.status == "completed"
    assert report.results[0].verdict == "supported"
    request = client.chat.completions.create.call_args_list[-1].kwargs
    assert request["stream"] is False
    assert "tools" not in request
    assert "tool_choice" not in request
    schema = request["response_format"]["json_schema"]
    assert schema["strict"] is True
    assert schema["schema"] == agent.ReportDraft.model_json_schema()
    source_context = json.loads(request["messages"][1]["content"])
    assert source_context["claims"] == CLAIMS["claims"]
    assert source_context["retrieved_sources"][0]["url"] == ARTICLE_URL
    first = client.chat.completions.create.call_args_list[0].kwargs
    finish = next(tool for tool in first["tools"]
                  if tool["function"]["name"] == "finish_report")
    assert finish["function"]["parameters"]["properties"] == {}
    assert diagnostics(events, "structured_report_accepted")
    assert events[-1].data["usage"]["api_calls"] == 4
    if stream:
        assert all(response.closed for response in actions)


@pytest.mark.parametrize("invalid_citation,reason", [
    (citation(url="https://example.org/not-retrieved"), "successfully retrieved"),
    (citation(quote="A fabricated quotation absent from the source."), "not found"),
    (citation(relationship="context"), "matching citation"),
])
def test_strict_schema_does_not_bypass_evidence_validation(
    monkeypatch, article, invalid_citation, reason,
):
    monkeypatch.setattr(tools, "retrieve_article", Mock(return_value=article))
    client, events, report = run_agent([
        *strict_actions(),
        report_completion(draft("supported", [invalid_citation])),
    ], config={"model": "openai/gpt-oss-120b", "max_api_retries": 0})

    assert report.status == "incomplete"
    assert reason in report.stop_reason
    assert client.chat.completions.create.call_count == 4
    rejected = diagnostics(events, "report_validation_rejected")[0]
    assert reason in rejected["reason"]
    assert reason in diagnostics(events, "tool_action_rejected")[0]["reason"]


def test_strict_report_retries_local_validation_with_safe_feedback(
    monkeypatch, article,
):
    monkeypatch.setattr(tools, "retrieve_article", Mock(return_value=article))
    invalid = draft("supported", [citation(url="https://example.org/not-retrieved")])
    client, events, report = run_agent([
        *strict_actions(),
        report_completion(invalid),
        report_completion(draft("supported", [citation()])),
    ], config={"model": "openai/gpt-oss-120b"})

    assert report.status == "completed"
    assert client.chat.completions.create.call_count == 5
    feedback = client.chat.completions.create.call_args_list[-1].kwargs["messages"][-1]
    assert feedback["role"] == "system"
    assert "successfully retrieved" in feedback["content"]
    assert "https://example.org/not-retrieved" not in feedback["content"]
    assert len(diagnostics(events, "request_recovered")) == 1


@pytest.mark.parametrize("invalid", ["{invalid-json", {"summary": "Incomplete"}])
def test_strict_report_defensively_validates_json(monkeypatch, article, invalid):
    monkeypatch.setattr(tools, "retrieve_article", Mock(return_value=article))
    client, _, report = run_agent([
        *strict_actions(), report_completion(invalid),
    ], config={"model": "openai/gpt-oss-120b", "max_api_retries": 0})

    assert report.status == "incomplete"
    assert "required schema" in report.stop_reason
    assert client.chat.completions.create.call_count == 4


def test_malformed_finish_call_switches_to_strict_report(monkeypatch, article):
    monkeypatch.setattr(tools, "retrieve_article", Mock(return_value=article))
    error = APIError(
        "Tool call validation failed: parameters for tool finish_report "
        "did not match schema: missing properties: 'relationship'",
        request=httpx.Request("POST", ARTICLE_URL), body=None,
    )
    client, events, report = run_agent([
        *strict_actions()[:2], error,
        report_completion(draft("supported", [citation()])),
    ], config={"model": "openai/gpt-oss-120b"})

    assert report.status == "completed"
    assert client.chat.completions.create.call_count == 4
    assert diagnostics(events, "strict_report_fallback")
    assert client.chat.completions.create.call_args.kwargs["stream"] is False


def test_strict_report_obeys_global_api_call_budget(monkeypatch, article):
    monkeypatch.setattr(tools, "retrieve_article", Mock(return_value=article))
    client, _, report = run_agent(
        strict_actions(),
        config={"model": "openai/gpt-oss-120b", "max_api_calls": 3},
    )

    assert report.status == "incomplete"
    assert "API call limit" in report.stop_reason
    assert client.chat.completions.create.call_count == 3


@pytest.mark.parametrize("finish_reason", ["length", "tool_calls"])
def test_truncated_strict_report_never_becomes_a_result(
    monkeypatch, article, finish_reason,
):
    monkeypatch.setattr(tools, "retrieve_article", Mock(return_value=article))
    _, _, report = run_agent([
        *strict_actions(), report_completion(draft(), finish_reason=finish_reason),
    ], config={"model": "openai/gpt-oss-120b", "max_api_retries": 0})

    assert report.status == "incomplete"
    assert "incomplete or refused" in report.stop_reason


def test_empty_strict_report_is_handled_as_incomplete(monkeypatch, article):
    monkeypatch.setattr(tools, "retrieve_article", Mock(return_value=article))
    _, _, report = run_agent([
        *strict_actions(), report_completion(""),
    ], config={"model": "openai/gpt-oss-120b", "max_api_retries": 0})

    assert report.status == "incomplete"
    assert "incomplete or refused" in report.stop_reason


def test_strict_report_supports_no_factual_claims():
    _, _, report = run_agent([
        completion(tool_call("finish_report", {})),
        report_completion({
            "summary": "No verifiable factual claims.",
            "results": [], "limitations": [],
        }),
    ], config={"model": "openai/gpt-oss-120b"})

    assert report.status == "completed"
    assert report.claims == report.results == []


@pytest.mark.parametrize("status,expected_calls", [(401, 4), (429, 5), (503, 5)])
def test_strict_report_provider_errors_follow_retry_policy(
    monkeypatch, article, status, expected_calls,
):
    monkeypatch.setattr(tools, "retrieve_article", Mock(return_value=article))
    response = httpx.Response(
        status, request=httpx.Request("POST", ARTICLE_URL),
        headers={"Retry-After": "1"} if status == 429 else {},
    )
    error = APIStatusError("private-provider-detail", response=response, body=None)
    client, events, report = run_agent([
        *strict_actions(), error,
        report_completion(draft("supported", [citation()])),
    ], config={"model": "openai/gpt-oss-120b"})

    assert client.chat.completions.create.call_count == expected_calls
    assert report.status == ("incomplete" if status == 401 else "completed")
    assert "private-provider-detail" not in repr(events)


def test_cancellation_after_strict_response_prevents_report_acceptance(
    monkeypatch, article,
):
    monkeypatch.setattr(tools, "retrieve_article", Mock(return_value=article))
    responses = iter([
        *strict_actions(), report_completion(draft("supported", [citation()])),
    ])
    cancelled = [False]
    client = Mock()

    def respond(**kwargs):
        response = next(responses)
        if "response_format" in kwargs:
            cancelled[0] = True
        return response

    client.chat.completions.create.side_effect = respond
    runner = agent.FactCheckingAgent(agent.AgentConfig(
        model="openai/gpt-oss-120b", stream=False,
    ), client)
    events = list(runner.investigate("A claim.", cancelled=lambda: cancelled[0]))

    report = agent.FactCheckReport.model_validate(events[-1].data["report"])
    assert report.status == "incomplete"
    assert report.stop_reason == "Investigation cancelled."
    assert diagnostics(events, "structured_report_accepted") == []
    assert client.chat.completions.create.call_count == 4


@pytest.mark.parametrize("date,verdict,relationship", [
    ("July 20, 1969", "supported", "supports"),
    ("December 1, 2002", "contradicted", "contradicts"),
])
def test_paired_date_claims_review_evidence_before_searching_again(
    monkeypatch, date, verdict, relationship,
):
    """Exercise orchestration with controlled evidence, not a live LLM evaluation."""
    quote = "The first crewed Moon landing was Apollo 11 on July 20, 1969."
    source_text = "Unrelated background material.\n" * 700 + quote
    claims = {"claims": [{
        "id": "c1", "text": f"The first crewed Moon landing happened on {date}.",
    }]}
    search = Mock(return_value=[tools.SearchResult(
        title="Mission history", url=ARTICLE_URL, snippet=quote,
    )])
    monkeypatch.setattr(tools, "search_web", search)
    monkeypatch.setattr(tools, "retrieve_article", Mock(return_value=tools.TextContent(
        source=ARTICLE_URL, text=source_text, original_characters=len(source_text),
    )))
    client, events, report = run_agent([
        completion(tool_call("record_claims", claims)),
        completion(tool_call("search_web", {"query": "first crewed Moon landing date"})),
        completion(tool_call("retrieve_article", {"url": ARTICLE_URL})),
        completion(tool_call("search_web", {"query": "more Moon landing dates"})),
        report_completion(draft(verdict, [citation(relationship, quote=quote)])),
    ], config={"model": "openai/gpt-oss-120b", "groq_tpm": 8000})

    assert report.status == "completed"
    assert report.results[0].verdict == verdict
    search.assert_called_once_with(query="first crewed Moon landing date", max_results=3)
    assert client.chat.completions.create.call_count == 5
    context = json.loads(client.chat.completions.create.call_args.kwargs["messages"][1]["content"])
    assert quote in context["retrieved_sources"][0]["text"]
    assert diagnostics(events, "evidence_review")[0]["ready_to_report"] is True
    assert events[-1].data["usage"]["searches"] == 1


@pytest.mark.parametrize("verdict,expected_status", [
    ("supported", "completed"), ("insufficient_evidence", "incomplete"),
])
def test_time_reservation_generates_report_before_optional_action(
    monkeypatch, fake_clock, article, verdict, expected_status,
):
    def retrieve(**kwargs):
        fake_clock[0] = 160.0
        return article

    monkeypatch.setattr(tools, "retrieve_article", Mock(side_effect=retrieve))
    client, events, report = run_agent([
        *strict_actions()[:2],
        report_completion(draft(verdict, [citation()] if verdict == "supported" else [])),
    ], config={"model": "openai/gpt-oss-120b"})

    assert report.status == expected_status
    assert client.chat.completions.create.call_count == 3
    assert "time is reserved" in report.stop_reason
    assert diagnostics(events, "report_resources_reserved")
    assert client.chat.completions.create.call_args.kwargs["response_format"]


def test_final_api_call_is_used_for_report_instead_of_readiness_signal(
    monkeypatch, article,
):
    monkeypatch.setattr(tools, "retrieve_article", Mock(return_value=article))
    client, _, report = run_agent([
        *strict_actions()[:2], report_completion(draft("supported", [citation()])),
    ], config={"model": "openai/gpt-oss-120b", "max_api_calls": 3})

    assert report.status == "completed"
    assert client.chat.completions.create.call_count == 3
    assert "API call is reserved" in report.stop_reason


def test_uncertain_assessment_is_cached_until_new_evidence_arrives(
    monkeypatch, fake_clock, article,
):
    monkeypatch.setattr(tools, "retrieve_article", Mock(return_value=article))

    def search(**kwargs):
        fake_clock[0] = 160.0
        return []

    search_mock = Mock(side_effect=search)
    monkeypatch.setattr(tools, "search_web", search_mock)
    client, events, report = run_agent([
        *strict_actions()[:2],
        completion(tool_call("search_web", {"query": "resolve evidence gap"})),
        report_completion(draft()),
        completion(tool_call("finish_report", {})),
    ], config={"model": "openai/gpt-oss-120b"})

    assert report.status == "completed"
    assert report.results[0].verdict == "insufficient_evidence"
    assert client.chat.completions.create.call_count == 5
    search_mock.assert_called_once()
    assert diagnostics(events, "evidence_review")[0]["ready_to_report"] is False
    assert len(diagnostics(events, "structured_report_accepted")) == 1


def test_claim_excerpts_preserve_original_passages_and_character_budget():
    claims = [agent.Claim(id="c1", text="The library budget is $12 million.")]
    text = "Unrelated text.\n" * 1000 + QUOTE

    excerpt = agent._claim_excerpt(text, claims, 1000)

    assert QUOTE in excerpt
    assert len(excerpt) <= 1000
    for passage in excerpt.split(agent.EXCERPT_BOUNDARY):
        assert passage in text


def test_old_search_snippets_are_trimmed_without_removing_discovered_urls():
    run = agent._InvestigationRun(
        agent.AgentConfig(model="test-model"), Mock(),
        agent._GroqRateLimits(agent.AgentConfig(model="test-model")), None, None,
    )
    run.state.messages = [{
        "role": "tool", "tool_call_id": f"search_{index}",
        "content": tools.ToolResponse(ok=True, data={"results": [{
            "url": f"https://example.com/{index}", "snippet": "Discovered evidence.",
        }]}).model_dump_json(),
    } for index in range(3)]

    messages = run._investigation_messages()

    first = json.loads(messages[0]["content"])["data"]["results"][0]
    assert first["url"] == "https://example.com/0"
    assert first["snippet"] == "" and first["snippet_truncated"]
    assert json.loads(messages[-1]["content"])["data"]["results"][0]["snippet"]
    assert "Discovered evidence." in run.state.messages[0]["content"]


def test_uncertain_review_on_last_api_call_does_not_start_another_search(
    monkeypatch, article,
):
    monkeypatch.setattr(tools, "retrieve_article", Mock(return_value=article))
    search = Mock(return_value=[])
    monkeypatch.setattr(tools, "search_web", search)
    client, _, report = run_agent([
        *strict_actions()[:2],
        completion(tool_call("search_web", {"query": "more evidence"})),
        report_completion(draft()),
    ], config={"model": "openai/gpt-oss-120b", "max_api_calls": 4})

    assert report.status == "incomplete"
    assert report.results[0].verdict == "insufficient_evidence"
    assert client.chat.completions.create.call_count == 4
    search.assert_not_called()


def test_source_ranking_prefers_relevance_then_primary_signals():
    claims = [agent.Claim(id="c1", text="The first Moon landing happened in 2002.")]
    results = [
        tools.SearchResult(title="Government grant records", url="https://example.gov/grants",
                           snippet="Unrelated administration."),
        tools.SearchResult(title="First Moon landing", url="https://example.com/history",
                           snippet="A mission chronology."),
        tools.SearchResult(title="First Moon landing", url="https://example.gov/history",
                           snippet="A mission chronology."),
    ]

    ranked = agent._rank_sources(results, claims)

    assert [result.url for result in ranked] == [
        "https://example.gov/history", "https://example.com/history",
        "https://example.gov/grants",
    ]


@pytest.mark.parametrize("amount,verdict,relationship", [
    (12, "supported", "supports"), (20, "contradicted", "contradicts"),
])
def test_inconclusive_report_retrieves_promising_unattempted_source(
    monkeypatch, amount, verdict, relationship,
):
    claims = {"claims": [{"id": "c1", "text": f"The library budget is ${amount} million."}]}
    better_url = "https://example.gov/mission-history"
    first = tools.TextContent(
        source=ARTICLE_URL, text="The crew returned home later in July.",
        original_characters=42,
    )
    second = tools.TextContent(
        source=better_url, text=QUOTE, original_characters=len(QUOTE),
    )
    retrieve = Mock(side_effect=[first, second])
    monkeypatch.setattr(tools, "retrieve_article", retrieve)
    search = Mock(return_value=[
        tools.SearchResult(title="Budget commentary", url=ARTICLE_URL, snippet="Context."),
        tools.SearchResult(title="Official library budget records", url=better_url, snippet=QUOTE),
    ])
    monkeypatch.setattr(tools, "search_web", search)
    client, events, report = run_agent([
        completion(tool_call("record_claims", claims)),
        completion(tool_call("search_web", {"query": "library budget records"})),
        completion(tool_call("retrieve_article", {"url": ARTICLE_URL})),
        completion(tool_call("finish_report", {})),
        report_completion(draft()),
        completion(tool_call("finish_report", {})),
        report_completion(draft(verdict, [citation(relationship, url=better_url)])),
    ], config={"model": "openai/gpt-oss-120b", "max_inconclusive_followups": 2})

    assert report.status == "completed"
    assert report.results[0].verdict == verdict
    assert retrieve.call_args_list == [call(url=ARTICLE_URL), call(url=better_url)]
    search.assert_called_once()
    deferred = diagnostics(events, "inconclusive_report_deferred")
    assert deferred[0]["followup_tool"] == "retrieve_article"
    # The finish response carries the nested observation; no dangling tool call.
    final_messages = client.chat.completions.create.call_args_list[-2].kwargs["messages"]
    tools_by_id = {message["tool_call_id"] for message in final_messages
                   if message["role"] == "tool"}
    for message in final_messages:
        for tool in message.get("tool_calls", []):
            assert tool["id"] in tools_by_id


def test_inconclusive_followup_search_removes_asserted_calendar_date(monkeypatch):
    claims = {"claims": [{"id": "c1", "text": (
        "The first crewed Moon landing happened on December 1st, 2002."
    )}]}
    search = Mock(return_value=[])
    monkeypatch.setattr(tools, "search_web", search)
    client, _, report = run_agent([
        completion(tool_call("record_claims", claims)),
        completion(tool_call("finish_report", {})),
        report_completion(draft()),
        completion(tool_call("finish_report", {})),
    ], config={"model": "openai/gpt-oss-120b", "max_inconclusive_followups": 1})

    query = search.call_args.kwargs["query"]
    assert "December" not in query and "2002" not in query
    assert "Moon landing" in query and "actual date" in query
    assert client.chat.completions.create.call_count == 4
    assert report.status == "incomplete"
    assert "No new sources" in report.stop_reason
    assert report.results[0].verdict == "insufficient_evidence"


def test_followup_does_not_retry_a_failed_source(monkeypatch):
    run = agent._InvestigationRun(
        agent.AgentConfig(model="test-model"), Mock(),
        agent._GroqRateLimits(agent.AgentConfig(model="test-model")), None, None,
    )
    run.state.claims = agent.ClaimList.model_validate(CLAIMS).claims
    run.discovered_sources[ARTICLE_URL] = tools.SearchResult(
        title="Budget records", url=ARTICLE_URL, snippet=QUOTE,
    )
    monkeypatch.setattr(tools, "retrieve_article", Mock(side_effect=tools.ToolError("Unavailable")))
    result = run._external_observation("retrieve_article", json.dumps({"url": ARTICLE_URL}))
    assert result.ok is False
    candidate = agent.FactCheckReport.model_validate({
        **draft(), "claims": CLAIMS["claims"], "status": "completed", "stop_reason": "Done.",
    })

    action = run._followup_action(candidate)

    assert action is not None and action[0] == "search_web"


def test_followup_is_not_attempted_when_report_budget_is_reserved(monkeypatch, article):
    monkeypatch.setattr(tools, "retrieve_article", Mock(return_value=article))
    search = Mock(return_value=[])
    monkeypatch.setattr(tools, "search_web", search)
    client, _, report = run_agent([
        *strict_actions(), report_completion(draft()),
    ], config={
        "model": "openai/gpt-oss-120b", "max_inconclusive_followups": 2,
        "max_api_calls": 5,
    })

    search.assert_not_called()
    assert client.chat.completions.create.call_count == 4
    assert report.status == "incomplete"
    assert "reserved" in report.stop_reason


def test_production_followup_default_is_bounded():
    assert agent.AgentConfig(model="test-model").max_inconclusive_followups == 2
    for value in [-1, 6]:
        with pytest.raises(ValidationError):
            agent.AgentConfig(model="test-model", max_inconclusive_followups=value)


def test_duplicate_claim_texts_are_combined_before_research(monkeypatch, article):
    monkeypatch.setattr(tools, "retrieve_article", Mock(return_value=article))
    _, events, report = run_agent([
        completion(tool_call("record_claims", {"claims": [
            {"id": "c1", "text": "The library budget is $12 million."},
            {"id": "c2", "text": "  THE library budget is $12 million!  "},
        ]})),
        completion(tool_call("retrieve_article", {"url": ARTICLE_URL})),
        completion(tool_call("finish_report", draft("supported", [citation()]))),
    ])

    assert report.status == "completed"
    assert len(report.claims) == len(report.results) == 1
    assert report.duplicate_claim_count == 1
    claims = next(event for event in events if event.kind == "claims")
    assert claims.data["duplicate_claim_count"] == 1
    assert [claim["id"] for claim in claims.data["claims"]] == ["c1"]


def test_conflicting_claims_are_not_duplicates():
    claims = [agent.Claim(id=f"c{index}", text=text) for index, text in enumerate([
        "The library budget is $12 million.",
        "The library budget is $20 million.",
        "The library budget is not $12 million.",
    ])]

    unique, duplicate_count = agent._unique_claims(claims)

    assert unique == claims
    assert duplicate_count == 0


@pytest.mark.parametrize("category,text", [
    ("opinion", "This is the most beautiful library."),
    ("prediction", "The library will become famous someday."),
    ("subjective", "The library feels welcoming."),
])
def test_nonfactual_only_input_needs_no_evidence_search(category, text):
    client, _, report = run_agent([
        completion(tool_call("record_claims", {
            "claims": [], "omitted_statements": [{
                "text": text, "category": category,
                "explanation": "This is not a currently verifiable factual assertion.",
            }],
        })),
    ], config={"model": "openai/gpt-oss-120b"}, user_input=text)

    assert report.status == "completed"
    assert report.claims == report.results == []
    assert report.omitted_statements[0].text == text
    assert client.chat.completions.create.call_count == 1
    cast(Mock, tools.search_web).assert_not_called()


def test_factual_and_opinion_parts_are_reported_separately(monkeypatch, article):
    monkeypatch.setattr(tools, "retrieve_article", Mock(return_value=article))
    _, _, report = run_agent([
        completion(tool_call("record_claims", {
            **CLAIMS, "omitted_statements": [{
                "text": "The library is wonderful.", "category": "opinion",
                "explanation": "This is an aesthetic judgment.",
            }],
        })),
        completion(tool_call("retrieve_article", {"url": ARTICLE_URL})),
        completion(tool_call("finish_report", draft("supported", [citation()]))),
    ])

    assert len(report.results) == 1
    assert report.results[0].verdict == "supported"
    assert report.omitted_statements[0].category == "opinion"


def test_same_statement_cannot_be_both_factual_and_omitted():
    _, events, _ = run_agent([
        completion(tool_call("record_claims", {
            **CLAIMS, "omitted_statements": [{
                "text": CLAIMS["claims"][0]["text"], "category": "opinion",
                "explanation": "An inconsistent classification.",
            }],
        })),
    ], config={"max_iterations": 1})

    assert "both a factual claim and omitted" in observations(events)[0]["error"]


def test_mixed_accuracy_unrelated_claims_keep_separate_sources(monkeypatch):
    texts = [
        "The Eiffel Tower is located in Paris.",
        "Saturn is the largest planet in the Solar System.",
        "Canada has ten provinces.",
    ]
    quotes = [
        "The Eiffel Tower stands in the city of Paris, France.",
        "Saturn is the second largest planet; Jupiter is the largest planet.",
        "Canada consists of ten provinces and three territories.",
    ]
    claims = [{"id": f"c{index}", "text": text} for index, text in enumerate(texts)]
    urls = [f"https://example.com/topic-{index}" for index in range(3)]
    monkeypatch.setattr(tools, "retrieve_article", Mock(side_effect=[
        tools.TextContent(source=url, text=quote, original_characters=len(quote))
        for url, quote in zip(urls, quotes)
    ]))
    results = [{
        "claim_id": claim["id"],
        "verdict": "contradicted" if index == 1 else "supported",
        "explanation": "The source directly addresses this claim.",
        "citations": [citation(
            "contradicts" if index == 1 else "supports", url=urls[index], quote=quotes[index],
        )],
    } for index, claim in enumerate(claims)]
    _, events, report = run_agent([
        completion(tool_call("record_claims", {"claims": claims})),
        *[completion(tool_call("retrieve_article", {"url": url})) for url in urls],
        completion(tool_call("finish_report", {
            "summary": "Two claims are supported and one is contradicted.",
            "results": results, "limitations": [],
        })),
    ])

    assert report.status == "completed"
    assert [result.verdict for result in report.results] == [
        "supported", "contradicted", "supported",
    ]
    assert [result.citations[0].url for result in report.results] == urls
    assert diagnostics(events, "investigation_finished")[0]["claim_source_counts"] == {
        "c0": 1, "c1": 1, "c2": 1,
    }


def test_followups_are_per_claim_and_do_not_retrieve_unrelated_results():
    config = agent.AgentConfig(model="test-model")
    run = agent._InvestigationRun(config, Mock(), agent._GroqRateLimits(config), None, None)
    run.state.claims = [
        agent.Claim(id="c1", text="Saturn is the largest planet."),
        agent.Claim(id="c2", text="Canada has ten provinces."),
    ]
    run.inconclusive_followups = 2
    run.claim_followups = {"c1": 2}
    run.discovered_sources[ARTICLE_URL] = tools.SearchResult(
        title="The Eiffel Tower in Paris", url=ARTICLE_URL, snippet="A Paris visitor guide.",
    )
    report = agent.FactCheckReport.model_validate({
        "summary": "Evidence gaps remain.", "claims": [c.model_dump() for c in run.state.claims],
        "results": [{"claim_id": claim.id, "verdict": "insufficient_evidence",
                     "explanation": "No relevant evidence.", "citations": []}
                    for claim in run.state.claims],
        "limitations": [], "status": "completed", "stop_reason": "Assessment.",
    })

    action = run._followup_action(report)

    assert action is not None and action[0] == "search_web"
    assert "Canada" in json.loads(action[1])["query"]
    assert run.followup_claim_id == "c2"


def test_cached_report_does_not_reserve_another_quota_window(fake_clock):
    config = agent.AgentConfig(model="openai/gpt-oss-120b")
    run = agent._InvestigationRun(config, Mock(), agent._GroqRateLimits(config), None, None)
    run.state.claims = agent.ClaimList.model_validate(CLAIMS).claims
    run.assessment = agent.FactCheckReport.model_validate({
        **draft(), "claims": CLAIMS["claims"], "status": "completed", "stop_reason": "Assessment.",
    })
    run.assessed_revision = run.evidence_revision
    fake_clock[0] = 122

    assert run._finalization_reason(next_wait=35) is None
    run.evidence_revision += 1
    assert "time is reserved" in run._finalization_reason(next_wait=35)


def test_repeated_runs_keep_rate_usage_but_not_investigation_data(fake_clock):
    client = Mock()
    client.chat.completions.create.return_value = completion(tool_call("finish_report", {
        "summary": "No factual claims.", "results": [], "limitations": [],
    }))
    runner = agent.FactCheckingAgent(agent.AgentConfig(
        model="test-model", stream=False, groq_rpm=1,
    ), client)

    first = list(runner.investigate("A subjective opinion."))
    second = list(runner.investigate("Another subjective opinion."))

    assert first[-1].data["report"]["status"] == second[-1].data["report"]["status"] == "completed"
    assert second[-1].data["usage"]["api_calls"] == 1
    assert fake_clock[0] >= 60
    assert diagnostics(first, "investigation_finished")[0]["run_id"] != (
        diagnostics(second, "investigation_finished")[0]["run_id"]
    )
    assert diagnostics(second, "cooldown_diagnostics")[0]["wait_reasons"] == {"configured_rpm": 60}


def test_unrelated_mixed_input_can_follow_up_each_unresolved_claim(monkeypatch):
    claims = [
        {"id": "c1", "text": "The Eiffel Tower is in Paris."},
        {"id": "c2", "text": "Saturn is the largest planet."},
        {"id": "c3", "text": "Canada has ten provinces."},
    ]
    urls = ["https://example.com/paris", "https://example.com/saturn",
            "https://example.com/canada"]
    quotes = [
        "The Eiffel Tower stands in the city of Paris.",
        "Saturn is the second largest planet, after Jupiter.",
        "Canada consists of ten provinces and three territories.",
    ]
    sources = {url: tools.TextContent(source=url, text=quote, original_characters=len(quote))
               for url, quote in zip(urls, quotes)}
    retrieve = Mock(side_effect=lambda url: sources[url])
    monkeypatch.setattr(tools, "retrieve_article", retrieve)
    search = Mock(side_effect=[[
        tools.SearchResult(title=title, url=url, snippet=quote)
    ] for title, url, quote in zip(["Paris", "Saturn", "Canada"], urls, quotes)])
    monkeypatch.setattr(tools, "search_web", search)

    def assessment(resolved):
        verdicts = ["supported", "contradicted", "supported"]
        return {
            "summary": "Each topic is assessed independently.", "limitations": [],
            "results": [{
                "claim_id": claim["id"],
                "verdict": verdicts[index] if index < resolved else "insufficient_evidence",
                "explanation": "Relevant evidence." if index < resolved else "Evidence gap.",
                "citations": [citation(
                    "contradicts" if index == 1 else "supports",
                    url=urls[index], quote=quotes[index],
                )] if index < resolved else [],
            } for index, claim in enumerate(claims)],
        }

    _, events, report = run_agent([
        completion(tool_call("record_claims", {
            "claims": claims + [{"id": "c4", "text": "The Eiffel Tower is in Paris!"}],
            "omitted_statements": [{
                "text": "Paris is the best city.", "category": "opinion",
                "explanation": "A subjective preference.",
            }],
        })),
        completion(tool_call("search_web", {"query": "Eiffel Tower location"})),
        completion(tool_call("retrieve_article", {"url": urls[0]})),
        completion(tool_call("finish_report", {})), report_completion(assessment(1)),
        completion(tool_call("finish_report", {})),
        report_completion(assessment(2)),
        completion(tool_call("finish_report", {})), report_completion(assessment(3)),
    ], config={"model": "openai/gpt-oss-120b", "max_inconclusive_followups": 2})

    assert report.status == "completed"
    assert [result.verdict for result in report.results] == [
        "supported", "contradicted", "supported",
    ]
    assert report.duplicate_claim_count == 1
    assert len(report.omitted_statements) == 1
    assert retrieve.call_count == search.call_count == 3
    final = diagnostics(events, "investigation_finished")[0]
    assert final["claim_followup_counts"] == {"c1": 1, "c2": 1, "c3": 1}


def test_reused_agent_resets_duplicates_opinions_and_sources(monkeypatch, article):
    monkeypatch.setattr(tools, "retrieve_article", Mock(return_value=article))
    client = Mock()
    client.chat.completions.create.side_effect = [
        completion(tool_call("record_claims", {"claims": [
            *CLAIMS["claims"], {"id": "repeat", "text": CLAIMS["claims"][0]["text"]},
        ]})),
        completion(tool_call("retrieve_article", {"url": ARTICLE_URL})),
        completion(tool_call("finish_report", draft("supported", [citation()]))),
        completion(tool_call("record_claims", {
            "claims": [], "omitted_statements": [{
                "text": "Paris is beautiful.", "category": "opinion",
                "explanation": "An aesthetic preference.",
            }],
        })),
    ]
    runner = agent.FactCheckingAgent(agent.AgentConfig(model="test-model", stream=False), client)

    first = list(runner.investigate("First input."))
    second = list(runner.investigate("Second input."))

    assert first[-1].data["report"]["duplicate_claim_count"] == 1
    final = second[-1].data["report"]
    assert final["claims"] == final["results"] == []
    assert final["duplicate_claim_count"] == 0
    assert final["omitted_statements"][0]["text"] == "Paris is beautiful."
    assert second[-1].data["usage"]["api_calls"] == 1
    assert diagnostics(second, "investigation_finished")[0]["claim_source_counts"] == {}


@pytest.mark.parametrize("stream", [False, True])
def test_repeated_model_searches_cannot_bypass_claim_specific_retrieval(monkeypatch, stream):
    claims = [
        {"id": "c1", "text": "The Eiffel Tower is in Paris."},
        {"id": "c2", "text": "Saturn is the largest planet."},
        {"id": "c3", "text": "Canada has ten provinces."},
    ]
    urls = ["https://example.com/paris", "https://example.com/saturn",
            "https://example.com/canada"]
    quotes = [
        "The Eiffel Tower stands in the city of Paris.",
        "Saturn is the second largest planet, after Jupiter.",
        "Canada consists of ten provinces and three territories.",
    ]
    search = Mock(side_effect=[[
        tools.SearchResult(title=claim["text"], url=url, snippet=quote)
    ] for claim, url, quote in zip(claims, urls, quotes)])
    monkeypatch.setattr(tools, "search_web", search)
    retrieve = Mock(side_effect=[
        tools.TextContent(source=url, text=quote, original_characters=len(quote))
        for url, quote in zip(urls, quotes)
    ])
    monkeypatch.setattr(tools, "retrieve_article", retrieve)

    def response(name, arguments):
        if not stream:
            return completion(tool_call(name, arguments))
        return FakeStream([
            chunk(json.dumps(arguments), name=name, call_id="selected_action"),
            chunk(finish_reason="tool_calls"),
        ])

    client, events, report = run_agent([
        response("record_claims", {"claims": claims}),
        response("search_web", {"query": "Eiffel Tower location"}),
        response("retrieve_article", {"url": urls[0]}),
        response("search_web", {"query": "Eiffel Tower more facts"}),
        response("search_web", {"query": "Eiffel Tower even more facts"}),
        response("search_web", {"query": "Eiffel Tower extra facts"}),
        report_completion({
            "summary": "Two supported claims and one contradicted claim.", "limitations": [],
            "results": [{
                "claim_id": claim["id"],
                "verdict": "contradicted" if index == 1 else "supported",
                "explanation": "The retrieved source addresses this claim.",
                "citations": [citation(
                    "contradicts" if index == 1 else "supports",
                    url=urls[index], quote=quotes[index],
                )],
            } for index, claim in enumerate(claims)],
        }),
    ], config={"model": "openai/gpt-oss-120b", "stream": stream,
               "max_inconclusive_followups": 2})

    assert report.status == "completed"
    assert [result.verdict for result in report.results] == [
        "supported", "contradicted", "supported",
    ]
    assert retrieve.call_args_list == [call(url=url) for url in urls]
    actual_queries = [request.kwargs["query"] for request in search.call_args_list]
    assert len(actual_queries) == 3
    assert "Saturn" in actual_queries[1]
    assert "Canada" in actual_queries[2]
    assert "Eiffel" not in " ".join(actual_queries[1:])
    assert client.chat.completions.create.call_count == 7
    assert diagnostics(events, "investigation_finished")[0]["claim_followup_counts"] == {
        "c1": 1, "c2": 1, "c3": 1,
    }
    assert len(diagnostics(events, "claim_coverage_gap_routed")) == 2


@pytest.mark.parametrize("elapsed", [116.0, 154.0])
def test_trace_partial_state_routes_uncovered_claim_without_report_call(
    monkeypatch, fake_clock, elapsed,
):
    config = agent.AgentConfig(model="openai/gpt-oss-120b", groq_tpm=8000)
    client = Mock()
    run = agent._InvestigationRun(config, client, agent._GroqRateLimits(config), None, None)
    run.state.claims = [
        agent.Claim(id="c1", text="The Eiffel Tower is in Paris."),
        agent.Claim(id="c2", text="Saturn is the largest planet."),
        agent.Claim(id="c3", text="Canada has ten provinces."),
    ]
    run.state.claims_recorded = True
    run.state.api_calls = 6
    run.state.total_tokens = 18039
    run.state.tool_calls = 5
    run.state.searches = 2
    run.state.iteration = 6
    for url, text in [
        (ARTICLE_URL, "The Eiffel Tower is in Paris, France."),
        ("https://example.com/program", "A Saturn planet exploration program overview."),
    ]:
        article = tools.TextContent(source=url, text=text, original_characters=len(text))
        run.state.evidence[url] = article
        run._associate_source(article)
    run.evidence_revision = run.assessed_revision = 2
    run.assessment = agent.FactCheckReport.model_validate({
        "summary": "Partial assessment.", "claims": [c.model_dump() for c in run.state.claims],
        "results": [{"claim_id": claim.id, "verdict": "insufficient_evidence",
                     "explanation": "Evidence gaps remain.", "citations": []}
                    for claim in run.state.claims],
        "limitations": [], "status": "completed", "stop_reason": "Assessment.",
    })
    url = "https://example.com/canada"
    text = "Canada consists of ten provinces and three territories."
    run.discovered_sources[url] = tools.SearchResult(title="Canada provinces", url=url, snippet=text)
    retrieve = Mock(return_value=tools.TextContent(source=url, text=text, original_characters=len(text)))
    monkeypatch.setattr(tools, "retrieve_article", retrieve)
    fake_clock[0] = elapsed
    message = {"role": "assistant", "tool_calls": [tool_call(
        "search_web", {"query": "Eiffel Tower more facts"},
    )]}
    run.state.messages.append(message)

    events = list(run._process_calls(message))

    retrieve.assert_called_once_with(url=url)
    client.chat.completions.create.assert_not_called()
    assert run.claim_followups == {"c3": 1}
    assert run.state.searches == 2
    assert run.report is None  # Source association is not a fabricated verdict.
    assert diagnostics(events, "claim_coverage_gap_routed")[0]["claim_id"] == "c3"


def test_generic_word_overlap_does_not_cover_an_unrelated_claim():
    config = agent.AgentConfig(model="openai/gpt-oss-120b")
    run = agent._InvestigationRun(config, Mock(), agent._GroqRateLimits(config), None, None)
    run.state.claims = [
        agent.Claim(id="c1", text="The Eiffel Tower is located in Paris."),
        agent.Claim(id="c2", text="Saturn is the largest planet in the Solar System."),
    ]
    text = "The Eiffel Tower stands in Paris. Its hydraulic system operates the lifts."
    run._associate_source(tools.TextContent(
        source=ARTICLE_URL, title="Eiffel Tower", text=text, original_characters=len(text),
    ))

    assert run.claim_sources == {"c1": {ARTICLE_URL}}


def test_excerpt_keeps_defining_opening_when_later_passages_match_more_words():
    opening = "Location | 7th arrondissement of Paris, France.\n"
    text = opening + ("The Eiffel Tower was located near Paris events and tower history. " * 200)
    claims = [agent.Claim(id="c1", text="The Eiffel Tower is located in Paris.")]

    excerpt = agent._claim_excerpt(text, claims, 1000)

    assert excerpt.startswith(opening)
    assert len(excerpt) <= 1000
    assert all(passage in text for passage in excerpt.split(agent.EXCERPT_BOUNDARY))


def test_text_sources_and_relevant_primary_sources_precede_video_landing_pages():
    claims = [agent.Claim(id="c1", text="Canada has ten provinces.")]
    results = [
        tools.SearchResult(title="Canada ten provinces", url="https://www.youtube.com/watch?v=test",
                           snippet="Canada has ten provinces."),
        tools.SearchResult(title="Canada provinces", url="https://example.com/geography", snippet=""),
        tools.SearchResult(title="Canada provinces", url="https://www.example.gc.ca/geography", snippet=""),
    ]

    assert [source.url for source in agent._rank_sources(results, claims)] == [
        results[2].url, results[1].url, results[0].url,
    ]


@pytest.mark.parametrize("relevant", [False, True])
def test_initial_search_reads_a_relevant_result_without_another_model_call(monkeypatch, relevant):
    config = agent.AgentConfig(model="openai/gpt-oss-120b")
    client = Mock()
    run = agent._InvestigationRun(config, client, agent._GroqRateLimits(config), None, None)
    run.state.claims = [
        agent.Claim(id="c1", text="The Eiffel Tower is located in Paris."),
        agent.Claim(id="c2", text="Canada has ten provinces."),
    ]
    text = "The Eiffel Tower is in Paris." if relevant else "A hydraulic system operates lifts."
    monkeypatch.setattr(tools, "search_web", Mock(return_value=[tools.SearchResult(
        title="Eiffel Tower" if relevant else "Lift systems", url=ARTICLE_URL, snippet=text,
    )]))
    retrieve = Mock(return_value=tools.TextContent(
        source=ARTICLE_URL, text=text, original_characters=len(text),
    ))
    monkeypatch.setattr(tools, "retrieve_article", retrieve)

    events = list(run._initial_claim_search(json.dumps({"query": "Eiffel Tower location"})))

    client.chat.completions.create.assert_not_called()
    assert run.state.searches == 1
    if relevant:
        retrieve.assert_called_once_with(url=ARTICLE_URL)
        assert run.claim_sources == {"c1": {ARTICLE_URL}}
        assert diagnostics(events, "search_result_retrieval")[0]["claim_id"] == "c1"
    else:
        retrieve.assert_not_called()
        assert run.state.evidence == {}


@pytest.mark.parametrize("all_fail", [False, True])
def test_discovery_does_not_exhaust_the_two_source_attempts(monkeypatch, all_fail):
    config = agent.AgentConfig(model="openai/gpt-oss-120b", max_inconclusive_followups=2)
    client = Mock()
    run = agent._InvestigationRun(config, client, agent._GroqRateLimits(config), None, None)
    run.state.claims = [agent.Claim(id="c1", text="Canada has ten provinces.")]
    run.followup_claim_id = "c1"
    urls = ["https://example.com/blocked", "https://example.com/readable",
            "https://example.com/third"]
    monkeypatch.setattr(tools, "search_web", Mock(return_value=[
        tools.SearchResult(title="Canada provinces", url=url, snippet="Canada has ten provinces.")
        for url in urls
    ]))
    text = "Canada consists of ten provinces and three territories."
    retrieve = Mock(side_effect=[
        tools.ToolError("Source is inaccessible."),
        tools.ToolError("Source is inaccessible.") if all_fail else tools.TextContent(
            source=urls[1], text=text, original_characters=len(text),
        ),
    ])
    monkeypatch.setattr(tools, "retrieve_article", retrieve)

    list(run._execute_followup(("search_web", json.dumps({"query": "Canada provinces"}))))

    assert retrieve.call_args_list == [call(url=url) for url in urls[:2]]
    assert run.claim_followups == {"c1": 2}
    assert run.state.searches == 1
    assert run.state.tool_calls == 3
    assert bool(run.state.evidence) is not all_fail
    client.chat.completions.create.assert_not_called()


def test_redirect_destination_is_not_downloaded_again(monkeypatch):
    config = agent.AgentConfig(model="openai/gpt-oss-120b")
    run = agent._InvestigationRun(config, Mock(), agent._GroqRateLimits(config), None, None)
    destination = ARTICLE_URL + "/"
    retrieve = Mock(return_value=tools.TextContent(
        source=destination, text=QUOTE, original_characters=len(QUOTE),
    ))
    monkeypatch.setattr(tools, "retrieve_article", retrieve)

    first = run._external_observation("retrieve_article", json.dumps({"url": ARTICLE_URL}))
    second = run._external_observation("retrieve_article", json.dumps({"url": destination}))

    assert first.ok and not second.ok
    retrieve.assert_called_once_with(url=ARTICLE_URL)
    assert run.attempted_source_urls == {ARTICLE_URL, destination}


def test_excessive_provider_cooldown_records_cause_before_stopping(fake_clock):
    config = agent.AgentConfig(model="openai/gpt-oss-120b", groq_rpm=30, groq_tpm=8000)
    limits = agent._GroqRateLimits(config)
    limits.observe_headers({"retry-after": "600"})
    run = agent._InvestigationRun(config, Mock(), limits, None, None)
    events = []

    with pytest.raises(agent.AgentStop, match="wait: 600s; remaining: 240s"):
        for event in run.cooldown(1000):
            events.append(event)

    details = diagnostics(events, "cooldown_diagnostics")[0]
    assert details["wait_reasons"] == {"provider_retry_after_or_backoff": 600}
    assert details["remaining_seconds"] == 240
    assert details["exceeds_remaining_time"] is True
    assert fake_clock == [0.0]


@pytest.mark.parametrize("claim_count,target", [(1, 2000), (10, 6000)])
def test_report_budget_does_not_shrink_to_current_provider_allowance(claim_count, target):
    config = agent.AgentConfig(model="openai/gpt-oss-120b", groq_tpm=8000)
    limits = agent._GroqRateLimits(config)
    limits.observe_headers({"x-ratelimit-remaining-tokens": "1900",
                            "x-ratelimit-reset-tokens": "30s"})
    run = agent._InvestigationRun(config, Mock(), limits, None, None)
    run.state.claims = [agent.Claim(id=f"c{i}", text="A factual claim.")
                        for i in range(claim_count)]
    run.state.evidence[ARTICLE_URL] = tools.TextContent(
        source=ARTICLE_URL, text=QUOTE, original_characters=len(QUOTE),
    )
    generator = run._prepare_request([{"role": "user", "content": "Assess claims."}],
                                     [], 0, run._report_format())
    while True:
        try:
            next(generator)
        except StopIteration as done:
            output_limit = done.value[3]
            break

    assert output_limit == target


@pytest.mark.parametrize("article_input", [False, True])
def test_article_requires_external_evidence_and_simple_statement_still_works(monkeypatch, article_input):
    submitted_url = "https://example.com/submitted"
    monkeypatch.setattr(tools, "retrieve_article", Mock(side_effect=lambda url: tools.TextContent(
        source=url, title="Library budget", text=QUOTE, original_characters=len(QUOTE),
    )))
    search = Mock(return_value=[tools.SearchResult(
        title="Official library budget", url=ARTICLE_URL, snippet=QUOTE,
    )])
    monkeypatch.setattr(tools, "search_web", search)
    selected = {"claims": [{**claim, "coverage_group": "library_funding"}
                           for claim in CLAIMS["claims"]]} if article_input else CLAIMS
    responses = [completion(tool_call("record_claims", selected))]
    if article_input:
        responses.insert(0, completion(tool_call("retrieve_article", {"url": submitted_url})))
        # The model tries to finish immediately; the application must research first.
        responses.append(completion(tool_call("finish_report", {})))
    else:
        responses.extend([
            completion(tool_call("search_web", {"query": "official library budget"})),
            completion(tool_call("retrieve_article", {"url": ARTICLE_URL})),
        ])
    responses.extend([completion(tool_call("finish_report", {})),
                      report_completion(draft("supported", [citation()]))])

    client, events, report = run_agent(responses, user_input=submitted_url if article_input else QUOTE,
        config={"model": "openai/gpt-oss-120b", "max_inconclusive_followups": 2})

    assert report.status == "completed"
    assert report.results[0].verdict == "supported"
    search.assert_called_once()
    final_context = json.loads(client.chat.completions.create.call_args.kwargs["messages"][1]["content"])
    assert [source["url"] for source in final_context["retrieved_sources"]] == [ARTICLE_URL]
    if article_input:
        assert diagnostics(events, "investigation_finished")[0]["claim_source_counts"] == {"c1": 1}


def test_submitted_article_cannot_validate_its_own_claim(article):
    state = agent.InvestigationState(
        claims=[agent.Claim.model_validate(CLAIMS["claims"][0])],
        evidence={ARTICLE_URL: article}, submitted_source_urls={ARTICLE_URL},
    )
    with pytest.raises(agent.AgentStop, match="cannot independently verify"):
        agent._validate_report(agent.ReportDraft.model_validate(draft("supported", [citation()])), state)


@pytest.mark.parametrize("generated,json_valid", [("{", False), ('{"summary":"private-value"}', True)])
def test_json_failure_diagnostics_distinguish_syntax_from_schema_without_content(generated, json_valid):
    error = APIError("JSON validation failed", request=httpx.Request("POST", "https://api.groq.com/test"),
                     body={"error": {"failed_generation": generated}})
    details = agent._provider_validation_details(error, report=True)

    assert details["generated_json_valid"] is json_valid
    assert "private-value" not in repr(details)
    if json_valid:
        assert "/results" in details["generated_schema_paths"]
        assert details["generated_validation_types"] == ["missing"]


def test_article_schema_limits_selection_to_five_but_direct_claim_limit_stays_ten(article):
    config = agent.AgentConfig(model="openai/gpt-oss-120b")
    run = agent._InvestigationRun(config, Mock(), agent._GroqRateLimits(config), None, None)
    direct = next(tool for tool in run._available_tools("A factual statement.")
                  if tool["function"]["name"] == "record_claims")
    assert direct["function"]["parameters"]["properties"]["claims"]["maxItems"] == 10
    run.state.evidence[ARTICLE_URL] = article
    offered = run._available_tools(ARTICLE_URL)
    selection = next(tool for tool in offered if tool["function"]["name"] == "record_claims")
    schema = selection["function"]["parameters"]
    assert schema["properties"]["claims"]["maxItems"] == 5
    assert "coverage_group" in schema["$defs"]["ArticleClaim"]["required"]
    assert "mission_chronology" in selection["function"]["description"]
    assert "coverage_group" in agent._schema_correction(offered, "record_claims")


def test_six_article_claims_are_rejected_before_state_is_changed(article):
    config = agent.AgentConfig(model="openai/gpt-oss-120b")
    run = agent._InvestigationRun(config, Mock(), agent._GroqRateLimits(config), None, None)
    run.state.evidence[ARTICLE_URL] = article
    payload = {"claims": [{"id": f"c{i}", "text": f"Factual assertion {i}.",
                           "coverage_group": f"point_{i}"} for i in range(6)]}

    with pytest.raises(ValidationError):
        list(run._record_claims(json.dumps(payload)))
    assert not run.state.claims_recorded
    assert run.state.claims == []


def test_related_apollo_chronology_is_rejected_then_distinct_selection_is_accepted(article):
    config = agent.AgentConfig(model="openai/gpt-oss-120b")
    run = agent._InvestigationRun(config, Mock(), agent._GroqRateLimits(config), None, None)
    run.state.evidence[ARTICLE_URL] = article
    chronology = [
        "Apollo 11 launched on July 16, 1969.",
        "Apollo 11 landed on the Moon on July 20, 1969.",
        "The Apollo program consisted of 11 flights, with the first flight in 1968.",
    ]
    payload = {"claims": [{"id": f"c{i}", "text": text, "coverage_group": group}
                          for i, (text, group) in enumerate(zip(chronology, [
                              "mission_chronology", "Mission Chronology", "mission-chronology",
                          ]))]}
    with pytest.raises(agent.AgentStop, match="distinct factual points"):
        list(run._record_claims(json.dumps(payload)))
    assert not run.state.claims_recorded

    # The model revises its selection, retaining the central date and
    # choosing distinct factual points; the application preserves that order.
    revised = {"claims": [
        {"id": "c1", "text": chronology[1], "coverage_group": "mission_chronology"},
        {"id": "c2", "text": "Apollo 11 returned lunar samples.", "coverage_group": "scientific_outcome"},
        {"id": "c3", "text": "Apollo 11 carried three astronauts.", "coverage_group": "crew"},
    ]}
    events = list(run._record_claims(json.dumps(revised)))
    assert [claim.text for claim in run.state.claims] == [item["text"] for item in revised["claims"]]
    assert all(set(claim.model_dump()) == {"id", "text"} for claim in run.state.claims)
    assert len([event for event in events if event.kind == "claims"]) == 1
