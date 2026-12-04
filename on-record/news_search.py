"""Find related, published fact checks through FactCheck.org's public posts API."""

import json
import re
import time
from html.parser import HTMLParser
from http.client import HTTPException
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen


_ENDPOINT = "https://www.factcheck.org/wp-json/wp/v2/posts"
_BUDGET_SECONDS = 6
_MAX_RESPONSE = 128 * 1024
_WORDS = re.compile(r"[a-z]+(?:'[a-z]+)?|\b\d{4}\b", re.I | re.ASCII)
_STOP = set("""
    about according actually after again against all also among and any are around article
    as at be because been before being between both but by can cannot cause caused causes
    claim claimed claiming claims could did didn't do does doesn't doing during each even
    event every fact fake first for found from get had has have he her here him his how if
    in into is isn't it its just know last made make many may media might more most much
    must my new news now of off often on one only or other our out over people per photo
    post posted posts proved proves public really recent recently report reported reports
    reuters said say saying says she should show showed showing shown shows since so social
    some state states still such suggest suggests than that the their them then there these
    they this those through time to today told true under up upon us used using very video
    viral was we well were what when where whether which while who why will with without
    would year yet you your
""".split())


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in {"br", "p", "div", "li"}:
            self.parts.append(" ")

    def handle_data(self, data):
        self.parts.append(data)


def _clean(html):
    if not isinstance(html, str):
        return ""
    parser = _Text()
    parser.feed(html)
    parser.close()
    return " ".join("".join(parser.parts).split())


def _keywords(text):
    words = (word.lower() for word in _WORDS.findall(text))
    return list(dict.fromkeys(w for w in words if len(w) >= 2 and w not in _STOP))


def _word_key(word):
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def _posts(terms, deadline):
    remaining = deadline - time.monotonic()
    if remaining < 0.1:
        raise OSError("FactCheck.org search timed out.")
    params = {"search": " ".join(terms), "orderby": "relevance", "per_page": 6,
              "_fields": "title,excerpt,link"}
    request = Request(_ENDPOINT + "?" + urlencode(params), headers={
        "Accept": "application/json", "User-Agent": "NewsDetector/1.0 (university course project)",
    })
    try:
        with urlopen(request, timeout=remaining) as response:
            raw = response.read(_MAX_RESPONSE + 1)
        if len(raw) > _MAX_RESPONSE:
            raise ValueError("Oversized search response")
        rows = json.loads(raw)
        if not isinstance(rows, list):
            raise ValueError("Unexpected search response")
        return rows
    except (OSError, HTTPException, ValueError) as exc:
        raise OSError("FactCheck.org search is currently unavailable.") from exc


def search_reviews(claim: str) -> list[dict]:
    """Return up to two related English-language reviews and their publisher summaries.

    Empty means no sufficiently relevant result. OSError means retrieval failed.
    Only short keyword queries are sent to the publisher.
    """
    terms = _keywords(claim[:2000])[:8]
    if len(terms) < 2:
        return []
    keys = {_word_key(term) for term in terms}
    deadline = time.monotonic() + _BUDGET_SECONDS
    queries = [terms[:4]]
    if len(terms) > 2:
        queries.append(terms[:2])
    for query in queries:
        matches = []
        seen = set()
        for row in _posts(query, deadline):
            if not isinstance(row, dict):
                continue
            title_field, excerpt_field = row.get("title"), row.get("excerpt")
            if not isinstance(title_field, dict) or not isinstance(excerpt_field, dict):
                continue
            title, excerpt = _clean(title_field.get("rendered")), _clean(excerpt_field.get("rendered"))
            url = row.get("link", "")
            if not title or not excerpt or not isinstance(url, str) or url in seen:
                continue
            parts = urlsplit(url)
            if parts.netloc.lower() not in {"factcheck.org", "www.factcheck.org"} or parts.scheme != "https":
                continue
            seen.add(url)
            title_keys = {_word_key(t) for t in _keywords(title)}
            text_keys = {_word_key(t) for t in _keywords(excerpt)}
            overlap = len(keys & (title_keys | text_keys))
            required = len(keys) if len(keys) <= 3 else (len(keys) + 1) // 2
            if overlap < required:
                continue
            score = overlap + 0.5 * len(keys & title_keys)
            matches.append((score, {
                "title": title, "url": url, "publisher": "FactCheck.org",
                "excerpt": excerpt[:800], "relation": "Related review",
            }))
        if matches:
            matches.sort(key=lambda item: item[0], reverse=True)
            return [record for score, record in matches[:2] if score >= 0.75 * matches[0][0]]
    return []
