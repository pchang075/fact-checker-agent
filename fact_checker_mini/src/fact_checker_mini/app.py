"""Streamlit interface."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from pydantic import ValidationError

# Streamlit executes this file as a script. Import the package so that
# relative imports inside agent.py continue to work.
SOURCE_DIRECTORY = Path(__file__).resolve().parents[1]
if str(SOURCE_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIRECTORY))

from fact_checker_mini import tools
from fact_checker_mini.agent import AgentConfig, FactCheckReport, FactCheckingAgent


MAX_INPUT_CHARACTERS = 30_000
MAX_INSTRUCTION_CHARACTERS = 2_000

TOOL_LABELS = {
    "search_web": "Searching for evidence",
    "retrieve_article": "Retrieving article text",
    "extract_text_file": "Reading uploaded text",
    "record_claims": "Recording factual claims",
    "finish_report": "Validating the report",
}

VERDICT_LABELS = {
    "supported": "Supported",
    "contradicted": "Contradicted",
    "insufficient_evidence": "Insufficient evidence",
}


def prepare_request(
    content: str,
    instructions: str,
    uploaded_bytes: bytes | None,
) -> tuple[str, dict[str, bytes]]:
    """Validate input and register an optional UTF-8 text upload."""
    content = content.strip()
    instructions = instructions.strip()
    uploaded_files: dict[str, bytes] = {}

    if not content and uploaded_bytes is None:
        raise ValueError("Enter a URL or excerpt, or upload a text file.")

    if len(instructions) > MAX_INSTRUCTION_CHARACTERS:
        raise ValueError("Instructions must contain at most 2,000 characters.")

    if uploaded_bytes is not None:
        if len(uploaded_bytes) > tools.MAX_FILE_BYTES:
            raise ValueError("The uploaded file must be at most 2 MB.")

        # Validate before starting an investigation. The agent receives the
        # original bytes and can retrieve them through its registered tool.
        extracted = tools.extract_text_file(
            uploaded_bytes,
            file_id="submitted_text",
        )
        if extracted.truncated:
            raise ValueError(
                "The uploaded file contains more than 30,000 characters. "
                "Upload a shorter excerpt."
            )

        uploaded_files["submitted_text"] = uploaded_bytes

    payload = {
        "content": content,
        "user_instructions": instructions,
        "uploaded_file_id": (
            "submitted_text" if uploaded_files else None
        ),
    }
    user_input = json.dumps(payload, ensure_ascii=False)

    # agent.py limits the entire serialized input, including instructions.
    if len(user_input) > MAX_INPUT_CHARACTERS:
        raise ValueError(
            "The combined text and instructions are too long. "
            "Shorten the excerpt or upload it as a text file."
        )

    return user_input, uploaded_files


def render_report(report: FactCheckReport) -> None:
    """Display a validated report and its source quotations."""
    st.subheader("Fact-check report")

    if report.status == "incomplete":
        st.warning("This investigation is incomplete.")
        st.text(report.stop_reason)

    st.text(report.summary)
    counts = {verdict: sum(result.verdict == verdict for result in report.results)
              for verdict in VERDICT_LABELS}
    st.caption(
        f"{counts['supported']} supported · {counts['contradicted']} contradicted · "
        f"{counts['insufficient_evidence']} insufficient evidence"
    )
    if report.duplicate_claim_count:
        st.caption(f"Repeated identified claims combined: {report.duplicate_claim_count}")
    if report.omitted_statements:
        with st.expander("Statements not fact-checked"):
            for statement in report.omitted_statements:
                st.text(statement.text)
                st.caption(statement.category.capitalize())
                st.text(statement.explanation)

    claims_by_id = {
        claim.id: claim.text for claim in report.claims
    }
    evaluated_ids = {
        result.claim_id for result in report.results
    }

    for index, result in enumerate(report.results, start=1):
        verdict = VERDICT_LABELS[result.verdict]
        st.markdown(f"### Claim {index} — {verdict}")
        st.text(
            claims_by_id.get(result.claim_id, result.claim_id)
        )
        st.text(result.explanation)

        for citation_index, citation in enumerate(
            result.citations,
            start=1,
        ):
            with st.expander(f"Source {citation_index}"):
                # Validate link syntax before creating a clickable link.
                try:
                    tools.parse_http_url(citation.url)
                except tools.ToolError:
                    st.caption("Source URL could not be displayed as a link.")
                else:
                    st.link_button("Open source", citation.url)

                st.caption(
                    f"Relationship: {citation.relationship.capitalize()}"
                )
                st.text(citation.quote)
                st.text(citation.explanation)

    unevaluated = [
        claim
        for claim in report.claims
        if claim.id not in evaluated_ids
    ]
    if unevaluated:
        st.markdown("#### Claims without a completed assessment")
        for claim in unevaluated:
            st.text(claim.text)

    if report.limitations:
        st.markdown("#### Limitations")
        for limitation in report.limitations:
            st.text(limitation)

    st.download_button(
        "Download report as JSON",
        data=report.model_dump_json(indent=2),
        file_name="fact_check_report.json",
        mime="application/json",
    )


def run_investigation(
    config: AgentConfig,
    user_input: str,
    uploaded_files: dict[str, bytes],
) -> None:
    """Consume agent events without exposing unvalidated output."""
    agent = st.session_state.get("_fact_checking_agent")
    factory = st.session_state.get("_fact_checking_agent_factory")
    if agent is None or factory is not FactCheckingAgent or agent.config != config:
        agent = FactCheckingAgent(config)
        st.session_state["_fact_checking_agent"] = agent
        st.session_state["_fact_checking_agent_factory"] = FactCheckingAgent
    report: FactCheckReport | None = None

    with st.status("Investigating claims...", expanded=True) as status:
        activity = st.empty()
        claims_display = st.empty()
        error_count = 0
        request_issues: list[str] = []

        events = agent.investigate(
            user_input,
            uploaded_files=uploaded_files,
        )

        try:
            for event in events:
                if event.kind == "progress":
                    if event.data.get("activity") == "request_recovered":
                        activity.text("The request succeeded after a retry.")
                    elif not event.message.startswith("Investigation diagnostics:"):
                        activity.text(event.message)

                elif event.kind == "tool_start":
                    tool_name = event.data.get("name")
                    label = (
                        TOOL_LABELS.get(tool_name, "Running a tool")
                        if isinstance(tool_name, str)
                        else "Running a tool"
                    )
                    activity.text(label)

                elif event.kind == "claims":
                    claims = event.data.get("claims", [])
                    claims_display.text(
                        "Claims identified:\n"
                        + "\n".join(
                            f"{index}. {claim['text']}"
                            for index, claim in enumerate(claims, start=1)
                        )
                    )

                elif event.kind == "error":
                    error_count += 1
                    request_issues.append(event.message)
                    if event.data.get("retrying", False):
                        activity.text(event.message + " Retrying the request...")
                    else:
                        st.warning(event.message + " No further retry is available.")

                elif event.kind == "completed":
                    report = FactCheckReport.model_validate(
                        event.data["report"]
                    )

                    usage = event.data.get("usage", {})

                    with st.expander("Investigation statistics"):
                        st.write(
                            "LLM API calls:",
                            usage.get("api_calls", 0),
                        )
                        st.write(
                            "Tool calls:",
                            usage.get("tool_calls", 0),
                        )
                        st.write(
                            "Web searches:",
                            usage.get("searches", 0),
                        )
                        st.write(
                            "Accounted tokens:",
                            usage.get("total_tokens", 0),
                        )

                elif event.kind == "tool_result":
                    observation = event.data.get("observation", {})

                    if not observation.get("ok", False):
                        error_count += 1
                        st.warning(
                            observation.get("error")
                            or "The tool failed."
                        )

                # structured_delta contains unvalidated tool JSON.
                # tool_result may contain large external observations.
                # Neither is presented as a verified finding.
        except Exception:
            status.update(
                label="The investigation could not finish.",
                state="error",
            )
            st.error(
                "An unexpected error interrupted the investigation. "
                "Please try again."
            )
            return
        finally:
            events.close()

        if report is None:
            status.update(
                label="No report was returned.",
                state="error",
            )
            return

        st.session_state["fact_check_report"] = report.model_dump()

        if error_count:
            st.caption(
                f"Agent request errors encountered: {error_count}"
            )
        if request_issues:
            with st.expander("Request issues during this investigation"):
                for issue in request_issues:
                    st.text(issue)

        status.update(
            label=(
                "Investigation complete"
                if report.status == "completed"
                else "Investigation ended with an incomplete report"
            ),
            state=(
                "complete"
                if report.status == "completed"
                else "error"
            ),
            expanded=False,
        )


def main() -> None:
    """Render the application and process explicit submissions."""
    st.set_page_config(
        page_title="News Fact Checker",
        page_icon="🔎",
    )

    # Supports local development; existing environment values take precedence.
    load_dotenv(override=False)

    st.title("News Fact Checker")
    st.write(
        "Submit an article link, a text excerpt, or a text file "
        "to investigate factual claims using web evidence."
    )
    st.caption(
        "Submitted content is processed by Groq. Search queries are "
        "sent to Tavily, and relevant public websites may be retrieved."
    )

    model_name = os.environ.get("GROQ_MODEL", "").strip()
    required_settings = {
        "GROQ_API_KEY": os.environ.get("GROQ_API_KEY", "").strip(),
        "TAVILY_API_KEY": os.environ.get("TAVILY_API_KEY", "").strip(),
        "GROQ_MODEL": model_name,
        "GROQ_RPM": os.environ.get("GROQ_RPM", "").strip(),
        "GROQ_TPM": os.environ.get("GROQ_TPM", "").strip(),
    }
    missing = [
        name for name, value in required_settings.items() if not value
    ]

    if missing:
        st.error(
            "Server configuration is missing: " + ", ".join(missing)
        )
        st.stop()

    try:
        config = AgentConfig.model_validate({
            "model": model_name,
            "stream": True,
            "groq_rpm": int(required_settings["GROQ_RPM"]),
            "groq_tpm": int(required_settings["GROQ_TPM"]),
        })
    except (ValueError, ValidationError):
        st.error(
            "The server's agent configuration is invalid. "
            "GROQ_RPM and GROQ_TPM must be positive integers."
        )
        st.stop()

    with st.form("fact_check_form"):
        content = st.text_area(
            "Article URL or text excerpt",
            placeholder=(
                "https://example.com/article\n\n"
                "Or paste the text or factual claim to investigate."
            ),
            height=200,
            max_chars=MAX_INPUT_CHARACTERS,
        )
        instructions = st.text_area(
            "Instructions or focus areas (optional)",
            placeholder=(
                "For example: Focus on the employment statistics "
                "and whether they are still current."
            ),
            max_chars=MAX_INSTRUCTION_CHARACTERS,
        )
        uploaded_file = st.file_uploader(
            "Upload a text file (optional)",
            type=["txt"],
            help=(
                "UTF-8 text only. Maximum 2 MB and 30,000 "
                "readable characters. A file can accompany your text."
            ),
        )
        submitted = st.form_submit_button("Check facts")

    if submitted:
        try:
            user_input, uploaded_files = prepare_request(
                content,
                instructions,
                (
                    uploaded_file.getvalue()
                    if uploaded_file is not None
                    else None
                ),
            )
        except (ValueError, tools.ToolError):
            st.error(
                "Check your input: provide text, a URL, or a nonempty "
                "UTF-8 .txt file. Files must be at most 2 MB and "
                "30,000 readable characters; combined typed input "
                "must fit within 30,000 characters."
            )
        else:
            st.session_state.pop("fact_check_report", None)
            run_investigation(config, user_input, uploaded_files)

    saved_report = st.session_state.get("fact_check_report")
    if saved_report is not None:
        render_report(FactCheckReport.model_validate(saved_report))


if __name__ == "__main__":
    main()
