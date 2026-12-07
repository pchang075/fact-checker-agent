"""Select original statements, retrieve independent evidence, and check their stance."""

import re
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

import gemini
import react_agent
from archive import get_archive, needs_context
from article_fetch import fetch_article
from evidence import SourceSearchError, local_check, search_sources
from news_search import search_reviews


MAX_TEXT = 40_000
MAX_CLAIMS = 6
SENTENCE_END = re.compile(r"""(?:[.!?]+(?=[”’"')\]]*(?:\s|$))|[。！？]+)[”’"')\]]*|\n+""")
ABBREVIATION = re.compile(r"\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|e\.g|i\.e|(?:[a-z]\.)+[a-z])\.$", re.I)
# Some scripts use sentence boundaries without spaces between words.
UNSPACED_SCRIPT = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\u0e00-\u0e7f]")


def semantic_available():
    try:
        from semantic import semantic_available as available
    except ImportError:
        return False
    return available()


def selected_statements(text):
    statements = []
    seen = set()
    start = 0
    for match in SENTENCE_END.finditer(text):
        end = match.end()
        if match.group().startswith("\n"):
            end = match.start()
        sentence = text[start:end].strip()
        if ABBREVIATION.search(sentence) and end < len(text) and not match.group().startswith("\n"):
            continue
        if sentence:
            statements.append(sentence)
        start = match.end()
    if text[start:].strip():
        statements.append(text[start:].strip())
    unique = []
    for sentence in statements:
        key = " ".join(sentence.casefold().split())
        if key in seen:
            continue
        if len(UNSPACED_SCRIPT.findall(sentence)) < 3 and len(re.findall(r"\b[\w'-]+\b", sentence)) < 2:
            continue
        seen.add(key)
        unique.append(sentence)
    return unique[:MAX_CLAIMS], len(unique)


def _independent(sources, article_url):
    if not article_url:
        return sources
    host = (urlsplit(article_url).hostname or "").lower().removeprefix("www.")

    def independent(source):
        other = (urlsplit(source["url"]).hostname or "").lower().removeprefix("www.")
        return host != other and not host.endswith("." + other) and not other.endswith("." + host)

    return [s for s in sources if independent(s)]


def _unique_sources(sources):
    result = {}
    for source in sources:
        result.setdefault(source["url"], source)
    return list(result.values())


def _check_claim(claim, article_url, live, engine="standard", provider="groq"):
    warnings = []

    def answer(verdict, explanation, sources, method):
        return {"text": claim, "verdict": verdict, "explanation": explanation,
                "sources": sources, "method": method}, warnings

    if len(claim) > 1500:
        return answer("unverified", "This passage is too long to assess as a single claim. "
                      "Submit shorter complete statements.", [], "Input review")
    if re.search(r"[?？][”’\"')\]]*$", claim):
        return answer("unverified", "This is a question. Submit the factual assertion "
                      "you would like to check.", [], "Input review")
    reference = local_check(claim)
    sources = _independent(reference["sources"], article_url)
    if sources and reference["verdict"] != "unverified":
        return answer(reference["verdict"], reference["explanation"],
                      [dict(s, relation="Evidence") for s in sources], "Reference library")

    exact, records = get_archive().lookup(claim)
    records = _independent(records, article_url)
    if exact and records:
        labels = {s["archive_verdict"] for s in records}
        if len(labels) == 1 and not needs_context(claim):
            label = labels.pop()
            date = records[0]["archive_date"]
            reason = f"The submitted wording matches a historical AVeriTeC record (claim date: {date}, D-M-Y). {records[0]['rationale']}"
            return answer(label, reason, [dict(s, relation="Archived fact-check") for s in records[:3]], "Fact-check archive")
        return answer("unverified", "This historical wording has conflicting ratings or requires the original speaker, time or media. "
                      "The linked review applies to its original context.", records[:3], "Fact-check archive")

    if records and not needs_context(claim) and semantic_available():
        from semantic import semantic_check
        semantic_result = semantic_check(claim, records)
        if semantic_result:
            return {"text": claim, **semantic_result}, warnings

    if engine == "react":
        seeds = [] if needs_context(claim) else records[:3]
        result = (react_agent.run_claim(claim, seeds, article_url, provider=provider)
                  if provider == "gemini" else react_agent.run_claim(claim, seeds, article_url))
        return {"text": claim, **result}, warnings

    sources = records
    if live:
        try:
            sources = search_reviews(claim) + sources
        except OSError as err:
            warnings.append(str(err))
        try:
            wiki = search_sources(claim)
            sources += [dict(s, relation="Related source", candidate_only=True) for s in wiki]
        except SourceSearchError as err:
            warnings.append(str(err))
    sources = _unique_sources(_independent(sources, article_url))
    passages = [s for s in sources if not s.get("candidate_only")]
    if live and passages and gemini.configured():
        try:
            result = gemini.read_evidence(claim, passages)
            if result:
                return {"text": claim, **result}, warnings
        except gemini.ModelUnavailable as err:
            warnings.append(str(err))
    if sources:
        explanation = ("Related material was found. The available evidence does not establish this exact statement. "
                       "Check the names, dates and wording against the sources.")
    else:
        explanation = "The checked sources did not provide enough evidence to assess this statement."
    return answer("unverified", explanation, sources, "Source search" if live else "Fact-check archive")


def check_submission(payload):
    if not isinstance(payload, dict):
        raise ValueError("Please submit an article or claim.")
    mode, value, live = payload.get("mode"), payload.get("value"), payload.get("live", True)
    engine = payload.get("engine", "standard")
    if mode not in ("text", "url") or not isinstance(value, str) or type(live) is not bool:
        raise ValueError("Use text or URL mode and provide a text value.")
    if engine not in ("standard", "react", "replay"):
        raise ValueError("Choose Standard, ReAct, or Training replay.")
    if not value.strip():
        raise ValueError("Enter a news claim or a public article URL.")
    if len(value) > (2048 if mode == "url" else MAX_TEXT):
        raise ValueError("The input is too long. Submit a shorter URL or a smaller section of the article.")

    if engine == "replay":
        if mode != "text" or live or value.strip() != react_agent.DEMO_CLAIM:
            raise ValueError("Training replay checks its built-in example with online search off.")
        claim = react_agent.DEMO_CLAIM
        result = react_agent.run_claim(claim, [], replay=True)
        return _report({"title": "", "url": ""}, [({"text": claim, **result}, [])], 1, engine)
    if engine == "react":
        provider = payload.get("provider", "groq")
        if provider not in ("groq", "gemini"):
            raise ValueError("Choose Gemini or Groq for live ReAct.")
        label, key = ("Gemini", "GEMINI_API_KEY") if provider == "gemini" else ("Groq", "GROQ_API_KEY")
        old_consent = payload.get("groq_consent") if provider == "groq" else False
        if not live or payload.get("provider_consent", old_consent) is not True:
            raise ValueError(f"Enable online search and confirm that ReAct can send the claim and evidence to {label}.")
        if not react_agent.available_providers()[provider]:
            raise ValueError(f"Live {label} ReAct needs {key}. Standard and Training replay are available.")

    article = fetch_article(value.strip()) if mode == "url" else {"title": "", "url": "", "text": value}
    claims, eligible = selected_statements(article["text"])
    if not claims:
        raise ValueError("No readable statement found. Paste a full news claim.")
    if engine == "react":
        results = [_check_claim(claims[0], article["url"], live, engine, provider)]
    else:
        with ThreadPoolExecutor(max_workers=min(3, len(claims))) as pool:
            results = list(pool.map(lambda claim: _check_claim(claim, article["url"], live), claims))
    return _report(article, results, eligible, engine)


def _report(article, results, eligible, engine):
    findings = [result for result, _ in results]
    warnings = list(dict.fromkeys(w for _, messages in results for w in messages))
    summary = {v: sum(c["verdict"] == v for c in findings) for v in ("supported", "contradicted", "unverified")}
    return {"title": article["title"], "url": article["url"], "claims": findings, "warnings": warnings,
            "engine": engine, "demo": engine == "replay", "summary": summary,
            "scanned": len(findings), "eligible": eligible, "truncated": eligible > len(findings)}
