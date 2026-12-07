"""Unit tests for app.py."""

import json
import socket
from typing import cast
from unittest.mock import MagicMock, Mock, call

import httpx
import pytest

from fact_checker_mini import app, tools
from fact_checker_mini.agent import AgentConfig, AgentEvent, FactCheckReport


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Prevent real network access and accidental agent execution."""
    def deny(*args, **kwargs):
        raise AssertionError("Real external operations are forbidden.")

    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)
    monkeypatch.setattr(httpx.Client, "send", deny)
    monkeypatch.setattr(
        app, "FactCheckingAgent", Mock(side_effect=deny)
    )
    monkeypatch.setattr(app, "load_dotenv", Mock())
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.delenv("GROQ_RPM", raising=False)
    monkeypatch.delenv("GROQ_TPM", raising=False)


@pytest.fixture
def ui(monkeypatch):
    """Replace Streamlit with an isolated interface mock."""
    interface = MagicMock()
    interface.session_state = {}

    # Return the same status object inside the context manager.
    status = interface.status.return_value
    status.__enter__.return_value = status

    monkeypatch.setattr(app, "st", interface)
    return interface


@pytest.fixture
def report():
    return FactCheckReport.model_validate({
        "summary": "The available evidence is insufficient.",
        "claims": [{
            "id": "c1",
            "text": "The library budget is $12 million.",
        }],
        "results": [{
            "claim_id": "c1",
            "verdict": "insufficient_evidence",
            "explanation": "No adequate source was retrieved.",
            "citations": [],
        }],
        "limitations": [
            "The original budget record was unavailable."
        ],
        "status": "completed",
        "stop_reason": "The agent submitted a validated report.",
    })


def event(kind, **data):
    """Build an event using the real validation model."""
    return AgentEvent(
        kind=kind,
        iteration=1,
        message="Test activity.",
        data=data,
    )


def install_agent(monkeypatch, events, failure=None):
    """Install an event generator and track its cleanup."""
    closed = Mock()

    def stream():
        try:
            yield from events
            if failure is not None:
                raise failure
        finally:
            closed()

    iterator = stream()
    runner = Mock()
    runner.investigate.return_value = iterator
    factory = Mock(return_value=runner)
    monkeypatch.setattr(app, "FactCheckingAgent", factory)
    return factory, runner, closed


@pytest.mark.parametrize(
    "content",
    [
        "The library budget is $12 million.",
        "https://example.com/article",
    ],
)
def test_prepare_request_preserves_content_and_instructions(content):
    user_input, files = app.prepare_request(
        f"  {content}  ",
        "  Focus on the budget.  ",
        None,
    )

    assert json.loads(user_input) == {
        "content": content,
        "user_instructions": "Focus on the budget.",
        "uploaded_file_id": None,
    }
    assert files == {}


@pytest.mark.parametrize("content", ["", " \n\t "])
def test_prepare_request_rejects_instructions_without_content(content):
    with pytest.raises(ValueError, match="Enter a URL or excerpt"):
        app.prepare_request(content, "Check the budget.", None)


def test_prepare_request_registers_upload_without_using_a_path():
    uploaded = b"The library budget is $12 million."

    user_input, files = app.prepare_request("", "", uploaded)

    assert files == {"submitted_text": uploaded}
    assert json.loads(user_input)["uploaded_file_id"] == "submitted_text"


def test_prepare_request_accepts_content_with_upload():
    user_input, files = app.prepare_request(
        "Check the attached article.",
        "Focus on spending.",
        b"The library budget is $12 million.",
    )

    payload = json.loads(user_input)
    assert payload["content"] == "Check the attached article."
    assert payload["user_instructions"] == "Focus on spending."
    assert files["submitted_text"] == b"The library budget is $12 million."


@pytest.mark.parametrize(
    "uploaded",
    [b"", b" \n\t ", b"\xff", b"binary\x00data"],
)
def test_prepare_request_rejects_invalid_upload(uploaded):
    with pytest.raises(tools.ToolError):
        app.prepare_request("", "", uploaded)


def test_prepare_request_rejects_oversized_upload(monkeypatch):
    monkeypatch.setattr(tools, "MAX_FILE_BYTES", 4)

    with pytest.raises(ValueError, match="at most 2 MB"):
        app.prepare_request("", "", b"12345")


def test_prepare_request_rejects_truncated_upload(monkeypatch):
    monkeypatch.setattr(tools, "MAX_TEXT_CHARACTERS", 4)

    with pytest.raises(ValueError, match="shorter excerpt"):
        app.prepare_request("", "", b"12345")


def test_prepare_request_rejects_excessive_instructions():
    instructions = "x" * (app.MAX_INSTRUCTION_CHARACTERS + 1)

    with pytest.raises(ValueError, match="Instructions"):
        app.prepare_request("A factual claim.", instructions, None)


def test_prepare_request_counts_serialization_overhead():
    # Content alone fits, but the complete JSON payload does not.
    content = "x" * app.MAX_INPUT_CHARACTERS

    with pytest.raises(ValueError, match="combined text"):
        app.prepare_request(content, "", None)


@pytest.mark.parametrize("status", ["completed", "incomplete"])
def test_investigation_saves_report_and_closes_stream(
    monkeypatch, ui, report, status
):
    report = report.model_copy(update={"status": status})
    factory, runner, closed = install_agent(
        monkeypatch,
        [event("completed", report=report.model_dump())],
    )
    config = AgentConfig(model="test-model")
    uploads = {"submitted_text": b"A factual claim."}

    app.run_investigation(config, "Check this claim.", uploads)

    factory.assert_called_once_with(config)
    runner.investigate.assert_called_once_with(
        "Check this claim.",
        uploaded_files=uploads,
    )
    assert (
        ui.session_state["fact_check_report"]
        == report.model_dump()
    )
    closed.assert_called_once()
    assert ui.status.return_value.update.call_args.kwargs["state"] == (
        "complete" if status == "completed" else "error"
    )


@pytest.mark.parametrize("tool_name", [None, "unknown_tool", 123])
def test_investigation_handles_unrecognized_tool_names(
    monkeypatch, ui, report, tool_name
):
    install_agent(
        monkeypatch,
        [
            event("tool_start", name=tool_name),
            event("completed", report=report.model_dump()),
        ],
    )

    app.run_investigation(AgentConfig(model="test-model"), "Claim", {})

    ui.empty.return_value.text.assert_any_call("Running a tool")
    assert "fact_check_report" in ui.session_state


def test_investigation_displays_activity_without_raw_fragments(
    monkeypatch, ui, report
):
    fragment = '{"unvalidated": "DO NOT DISPLAY"}'
    install_agent(
        monkeypatch,
        [
            event("progress"),
            event("tool_start", name="search_web"),
            event("claims", claims=[
                {"id": "c1", "text": "A factual claim."}
            ]),
            event("structured_delta", fragment=fragment, validated=False),
            event("tool_result", observation={
                "ok": True, "data": {"text": fragment},
            }),
            event("error", retrying=True),
            event("completed", report=report.model_dump()),
        ],
    )

    app.run_investigation(AgentConfig(model="test-model"), "Claim", {})

    displayed = ui.empty.return_value.text.call_args_list
    assert call("Test activity.") in displayed
    assert call("Searching for evidence") in displayed
    assert call("Claims identified:\n1. A factual claim.") in displayed
    assert fragment not in str(displayed)
    ui.caption.assert_called_once_with(
        "Agent request errors encountered: 1"
    )


def test_investigation_handles_interrupted_stream(
    monkeypatch, ui
):
    _, _, closed = install_agent(
        monkeypatch,
        [event("progress")],
        failure=RuntimeError("sensitive provider detail"),
    )

    app.run_investigation(AgentConfig(model="test-model"), "Claim", {})

    assert "fact_check_report" not in ui.session_state
    ui.error.assert_called_once()
    assert "sensitive provider detail" not in str(ui.mock_calls)
    closed.assert_called_once()


def test_investigation_rejects_invalid_report_and_closes_stream(
    monkeypatch, ui
):
    _, _, closed = install_agent(
        monkeypatch,
        [event("completed", report={"summary": "Missing required fields"})],
    )

    app.run_investigation(AgentConfig(model="test-model"), "Claim", {})

    assert "fact_check_report" not in ui.session_state
    ui.error.assert_called_once()
    closed.assert_called_once()


def test_investigation_handles_missing_completed_event(
    monkeypatch, ui
):
    _, _, closed = install_agent(
        monkeypatch, [event("progress")]
    )

    app.run_investigation(AgentConfig(model="test-model"), "Claim", {})

    assert "fact_check_report" not in ui.session_state
    ui.status.return_value.update.assert_called_once_with(
        label="No report was returned.",
        state="error",
    )
    closed.assert_called_once()


def test_render_report_warns_about_incomplete_investigation(ui, report):
    report = report.model_copy(update={
        "status": "incomplete",
        "results": [],
        "stop_reason": "Iteration limit reached.",
    })

    app.render_report(report)

    ui.warning.assert_called_once_with(
        "This investigation is incomplete."
    )
    ui.text.assert_any_call("Iteration limit reached.")
    ui.text.assert_any_call(report.claims[0].text)
    ui.text.assert_any_call(report.limitations[0])


@pytest.mark.parametrize(
    "url,clickable",
    [
        ("https://example.com/article", True),
        ("javascript:alert(1)", False),
        ("https://user:password@example.com/article", False),
    ],
)
def test_render_report_validates_citation_links(
    ui, report, url, clickable
):
    payload = report.model_dump()
    payload["results"][0]["citations"] = [{
        "url": url,
        "quote": "The council approved twelve million dollars.",
        "relationship": "context",
        "explanation": "Context from the council record.",
    }]
    report = FactCheckReport.model_validate(payload)

    app.render_report(report)

    if clickable:
        ui.link_button.assert_called_once_with("Open source", url)
    else:
        ui.link_button.assert_not_called()

    ui.text.assert_any_call(
        "The council approved twelve million dollars."
    )


def test_render_report_download_contains_full_report(ui, report):
    app.render_report(report)

    options = ui.download_button.call_args.kwargs
    assert json.loads(options["data"]) == report.model_dump()
    assert options["file_name"] == "fact_check_report.json"
    assert options["mime"] == "application/json"


@pytest.fixture
def configured_server(monkeypatch):
    """Use fake server settings without opening a secrets file."""
    for name, value in {
        "GROQ_API_KEY": "unit-test-groq-key",
        "TAVILY_API_KEY": "unit-test-tavily-key",
        "GROQ_MODEL": "test-model",
        "GROQ_RPM": "30",
        "GROQ_TPM": "8000",
    }.items():
        monkeypatch.setenv(name, value)


@pytest.mark.parametrize("setting", ["GROQ_RPM", "GROQ_TPM"])
@pytest.mark.parametrize("value", ["0", "-1", "invalid", "1.5"])
def test_main_rejects_invalid_rate_limits(
    monkeypatch, ui, configured_server, setting, value,
):
    monkeypatch.setenv(setting, value)
    ui.stop.side_effect = RuntimeError("test-stop")

    with pytest.raises(RuntimeError, match="test-stop"):
        app.main()

    assert "positive integers" in ui.error.call_args.args[0]
    ui.form.assert_not_called()


@pytest.mark.parametrize("setting", ["GROQ_RPM", "GROQ_TPM"])
def test_main_requires_rate_limit_settings(
    monkeypatch, ui, configured_server, setting,
):
    monkeypatch.delenv(setting)
    ui.stop.side_effect = RuntimeError("test-stop")

    with pytest.raises(RuntimeError, match="test-stop"):
        app.main()

    assert setting in ui.error.call_args.args[0]
    ui.form.assert_not_called()


@pytest.mark.parametrize("submitted", [False, True])
def test_main_passes_configured_limits_only_on_submission(
    monkeypatch, ui, configured_server, submitted,
):
    ui.text_area.side_effect = ["A factual claim.", "Focus on dates."]
    ui.file_uploader.return_value = None
    ui.form_submit_button.return_value = submitted
    run = Mock()
    monkeypatch.setattr(app, "run_investigation", run)

    app.main()

    if not submitted:
        run.assert_not_called()
        return
    config, user_input, uploads = run.call_args.args
    assert config.model == "test-model"
    assert config.groq_rpm == 30
    assert config.groq_tpm == 8000
    assert config.stream is True
    assert json.loads(user_input)["content"] == "A factual claim."
    assert uploads == {}


def test_main_rerun_keeps_report_without_restarting_investigation(
    monkeypatch, ui, configured_server, report,
):
    ui.text_area.side_effect = ["A factual claim.", ""]
    ui.file_uploader.return_value = None
    ui.form_submit_button.return_value = False
    ui.session_state["fact_check_report"] = report.model_dump()
    render = Mock()
    monkeypatch.setattr(app, "render_report", render)

    app.main()

    render.assert_called_once_with(report)
    cast(Mock, app.FactCheckingAgent).assert_not_called()


@pytest.mark.parametrize("ok", [True, False])
def test_investigation_counts_tool_failures_separately(
    monkeypatch, ui, report, ok,
):
    install_agent(monkeypatch, [
        event("tool_result", observation={
            "ok": ok, "error": None if ok else "Article unavailable.",
        }),
        event("completed", report=report.model_dump()),
    ])

    app.run_investigation(AgentConfig(model="test-model"), "Claim", {})

    if ok:
        ui.warning.assert_not_called()
        ui.caption.assert_not_called()
    else:
        ui.warning.assert_called_once_with("Article unavailable.")
        ui.caption.assert_called_once_with(
            "Agent request errors encountered: 1"
        )


def test_investigation_accepts_diagnostic_progress_events(
    monkeypatch, ui, report,
):
    install_agent(monkeypatch, [
        event("progress", activity="request_budget",
              estimated_input_tokens=1500, requested_output_tokens=1024),
        event("progress", activity="cooldown_diagnostics",
              wait_seconds=5, wait_reasons={"configured_rpm": 5}),
        event("completed", report=report.model_dump()),
    ])

    app.run_investigation(AgentConfig(model="test-model"), "Claim", {})

    assert ui.session_state["fact_check_report"] == report.model_dump()
    ui.error.assert_not_called()


def test_recovered_request_is_activity_not_a_terminal_warning(
    monkeypatch, ui, report,
):
    install_agent(monkeypatch, [
        event("error", category="tool_validation", retrying=True),
        event("progress", activity="request_recovered"),
        event("completed", report=report.model_dump()),
    ])

    app.run_investigation(AgentConfig(model="test-model"), "Claim", {})

    ui.warning.assert_not_called()
    ui.error.assert_not_called()
    ui.empty.return_value.text.assert_any_call(
        "The request succeeded after a retry."
    )
    ui.expander.assert_any_call("Request issues during this investigation")
    assert ui.status.return_value.update.call_args.kwargs["state"] == "complete"


def test_exhausted_request_retry_remains_a_warning(
    monkeypatch, ui, report,
):
    report = report.model_copy(update={
        "status": "incomplete",
        "stop_reason": "Groq rejected generated tool arguments.",
    })
    install_agent(monkeypatch, [
        event("error", category="tool_validation", retrying=False),
        event("completed", report=report.model_dump()),
    ])

    app.run_investigation(AgentConfig(model="test-model"), "Claim", {})

    ui.warning.assert_called_once_with(
        "Test activity. No further retry is available."
    )
    assert ui.status.return_value.update.call_args.kwargs["state"] == "error"


def test_back_to_back_submissions_reuse_agent_rate_tracker(monkeypatch, ui, report):
    config = AgentConfig(model="test-model")
    runner = Mock(config=config)

    def stream(*args, **kwargs):
        yield event("completed", report=report.model_dump())

    runner.investigate.side_effect = stream
    factory = Mock(return_value=runner)
    monkeypatch.setattr(app, "FactCheckingAgent", factory)

    app.run_investigation(config, "First claim.", {})
    app.run_investigation(config, "Second claim.", {})

    factory.assert_called_once_with(config)
    assert runner.investigate.call_args_list == [
        call("First claim.", uploaded_files={}),
        call("Second claim.", uploaded_files={}),
    ]
    assert ui.session_state["_fact_checking_agent"] is runner


def test_changed_model_uses_a_new_session_agent(monkeypatch, ui, report):
    first_config = AgentConfig(model="first-model")
    second_config = AgentConfig(model="second-model")
    runners = [Mock(config=first_config), Mock(config=second_config)]

    def stream(*args, **kwargs):
        yield event("completed", report=report.model_dump())

    for runner in runners:
        runner.investigate.side_effect = stream
    factory = Mock(side_effect=runners)
    monkeypatch.setattr(app, "FactCheckingAgent", factory)

    app.run_investigation(first_config, "First claim.", {})
    app.run_investigation(second_config, "Second claim.", {})

    assert factory.call_count == 2
    assert ui.session_state["_fact_checking_agent"] is runners[1]


def test_reloaded_agent_implementation_replaces_cached_instance(monkeypatch, ui, report):
    config = AgentConfig(model="test-model")

    def stream(*args, **kwargs):
        yield event("completed", report=report.model_dump())

    old_agent = Mock(config=config)
    old_agent.investigate.side_effect = stream
    old_factory = Mock(return_value=old_agent)
    monkeypatch.setattr(app, "FactCheckingAgent", old_factory)
    app.run_investigation(config, "First claim.", {})

    new_agent = Mock(config=config)
    new_agent.investigate.side_effect = stream
    new_factory = Mock(return_value=new_agent)
    monkeypatch.setattr(app, "FactCheckingAgent", new_factory)
    app.run_investigation(config, "Second claim.", {})

    old_factory.assert_called_once()
    new_factory.assert_called_once()
    assert ui.session_state["_fact_checking_agent"] is new_agent


def test_report_displays_nonfactual_statements_and_duplicate_count(ui, report):
    report = FactCheckReport.model_validate({
        **report.model_dump(), "duplicate_claim_count": 1,
        "omitted_statements": [{
            "text": "The library is beautiful.", "category": "opinion",
            "explanation": "Beauty is subjective.",
        }],
    })

    app.render_report(report)

    ui.expander.assert_any_call("Statements not fact-checked")
    ui.text.assert_any_call("The library is beautiful.")
    ui.text.assert_any_call("Beauty is subjective.")
    ui.caption.assert_any_call("Repeated identified claims combined: 1")


def test_report_counts_mixed_verdicts_individually(ui, report):
    payload = report.model_dump()
    for index, verdict in enumerate(["supported", "contradicted"], 2):
        payload["claims"].append({"id": f"c{index}", "text": f"Claim {index}."})
        payload["results"].append({
            "claim_id": f"c{index}", "verdict": verdict,
            "explanation": "A fixture assessment for rendering.", "citations": [],
        })

    app.render_report(FactCheckReport.model_validate(payload))

    ui.caption.assert_any_call("1 supported · 1 contradicted · 1 insufficient evidence")
