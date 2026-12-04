"""A small source-backed reference library and a separate online source finder."""

import json
import re
import unicodedata
from functools import lru_cache
from html.parser import HTMLParser
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


REFERENCE_PATH = Path(__file__).resolve().parent / "data" / "evidence.json"
_STOP_WORDS = frozenset(
    "a an and are as at be been by did does for from has have in is it of on or "
    "that the this to was were will with would".split()
)


class SourceSearchError(RuntimeError):
    """The lookup failed, distinct from a successful search with zero candidates."""


def _normalize(statement):
    # Only typographical differences can disappear. A question mark, quotation
    # mark, clause boundary or negation changes what is being asserted.
    text = unicodedata.normalize("NFKC", statement).casefold().strip()
    text = text.replace("’", "'").replace("‑", "-").replace("‐", "-")
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"[.!。]$", "", text).rstrip()


@lru_cache(maxsize=1)
def _library():
    records = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
    entries = []
    for record in records:
        for verdict in ("supported", "contradicted"):
            for form in record[verdict]:
                literal = re.escape(_normalize(form))
                pattern = literal.replace(re.escape("{year}"), r"(?P<year>[1-9][0-9]{3})")
                entries.append((re.compile(pattern), record, verdict))
    return entries


def local_check(claim: str) -> dict:
    """Check a full declarative claim; unsupported paraphrases remain unverified."""
    normalized = _normalize(claim)
    for pattern, fact, verdict in _library():
        match = pattern.fullmatch(normalized)
        if match is None:
            continue
        year = match.groupdict().get("year")
        if year is not None and int(year) != fact["year"]:
            verdict = "contradicted"
        summary = fact["summary"]
        source = {key: fact[key] for key in ("title", "url", "publisher")}
        source["excerpt"] = summary
        return {"verdict": verdict, "explanation": summary, "sources": [source]}

    reason = "The reference library does not cover this complete claim. Independent evidence is needed."
    return {"verdict": "unverified", "explanation": reason, "sources": []}


class _SnippetText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def _search_terms(claim):
    # Limit query size, and send only terms (no user-supplied query operators).
    words = re.findall(r"[^\W_]+", claim[:1200], flags=re.UNICODE)
    terms = list(dict.fromkeys(w for w in words if w.casefold() not in _STOP_WORDS))
    return " ".join(terms[:14])[:220].strip()


def search_sources(claim: str) -> list:
    """Return up to three candidate excerpts from English Wikipedia."""
    query = _search_terms(claim)
    if not query:
        return []

    options = {
        "action": "query", "list": "search", "srsearch": query, "srlimit": 3,
        "srnamespace": 0, "srprop": "snippet", "format": "json", "formatversion": 2,
    }
    wiki = "https://en.wikipedia.org"
    request = Request(
        f"{wiki}/w/api.php?{urlencode(options)}",
        headers={"User-Agent": "ClaimReviewCourse/1.0 (university classroom project; interactive source lookup)",
                 "Accept": "application/json"},
    )
    try:
        with urlopen(request, timeout=5) as response:
            body = response.read(128_001)
        if len(body) > 128_000:
            raise SourceSearchError("Wikipedia returned an unusually large search response.")
        data = json.loads(body)
        if isinstance(data, dict) and "error" in data:
            raise SourceSearchError("Wikipedia search is temporarily unavailable.")
        rows = data["query"]["search"]
        if not isinstance(rows, list):
            raise SourceSearchError("Wikipedia returned an unexpected search response.")
    except HTTPError as exc:
        raise SourceSearchError(f"Wikipedia search returned HTTP {exc.code}.") from exc
    except (TimeoutError, URLError, OSError, HTTPException) as exc:
        raise SourceSearchError("Wikipedia search could not be reached.") from exc
    except (ValueError, KeyError, TypeError, RecursionError) as exc:
        raise SourceSearchError("Wikipedia returned an unreadable search response.") from exc

    sources = []
    for row in rows[:3]:
        if not isinstance(row, dict):
            continue
        title = row.get("title")
        snippet = row.get("snippet")
        if not isinstance(title, str) or not isinstance(snippet, str) or not title.strip():
            continue
        parser = _SnippetText()
        parser.feed(snippet)
        parser.close()
        excerpt = " ".join("".join(parser.parts).split()).strip()
        if excerpt:
            sources.append({
                "title": title, "url": f"{wiki}/wiki/{quote(title.replace(' ', '_'), safe='')}",
                "publisher": "Wikipedia", "excerpt": excerpt,
            })
    return sources
