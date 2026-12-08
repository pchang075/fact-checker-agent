"""Retrieve historical fact checks by exact proposition and BM25 ranking."""

import json
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from similarity import rank_archive_matches


LABELS = {"Supported": "supported", "Refuted": "contradicted"}
STOP = set("a an the i in on to it its by is are was were be as that this there at for from he her his they their with has have had and of or".split())
PUNCT = str.maketrans({"“": '"', "”": '"', "’": "'", "\u00a0": " "})
CONTEXTUAL = re.compile(
    r"\b(this|these|that|the|a|an) (photo(graph)?|video|image|graphic|picture|clip|footage|meme|post|screenshot|map)\b"
    r"|\b(today|tomorrow|yesterday|currently|recently|now|presently|this (week|year|month)|last (week|year|month)|next (week|year|month))\b"
    r"|^(?:i|we|he|she|they|it|here|there|my|our|his|her|their|this|that|these|those)\b", re.I,
)


def needs_context(text):
    return bool(CONTEXTUAL.search(text))


def normalized(text):
    return " ".join(text.translate(PUNCT).lower().strip().rstrip(".").split())


def terms(text):
    return [s for s in re.findall(r"[a-z0-9]+", text.lower()) if s not in STOP]


def _review(row):
    archive_url = row["review"]
    underlying = re.search(r"/web/[^/]+/(https?://.+)", archive_url, re.I)
    url = underlying[1] if underlying else archive_url
    publisher = urlsplit(url).hostname or "Archived review"
    claim_date = row["date"] or "date unknown"
    return {
        "title": row["claim"], "url": url, "publisher": publisher.removeprefix("www."),
        "excerpt": f'AVeriTeC annotation: {row["label"]}. Claim date (D-M-Y): {claim_date}. {row["reason"]}',
        "relation": "Related review", "archived_claim": row["claim"],
        "archive_verdict": LABELS.get(row["label"], "unverified"), "archive_date": claim_date,
        "archive_url": archive_url, "rationale": row["reason"],
    }


class Archive:
    def __init__(self):
        path = Path(__file__).with_name("data") / "averitec.jsonl"
        with path.open(encoding="utf-8") as f:
            self.rows = [json.loads(line) for line in f if line.strip()]
        self.exact = defaultdict(list)
        self.postings = defaultdict(list)
        self.lengths = []
        for i, row in enumerate(self.rows):
            self.exact[normalized(row["claim"])].append(i)
            words = terms(row["claim"])
            self.lengths.append(len(words))
            for word, n in Counter(words).items():
                self.postings[word].append((i, n))
        self.average = sum(self.lengths) / len(self.rows)

    def lookup(self, claim):
        exact = self.exact.get(normalized(claim), [])
        if exact:
            sources = [_review(self.rows[i]) for i in exact]
            return True, rank_archive_matches(claim, sources, rerank=False)
        words = set(terms(claim))
        scores, matched = Counter(), Counter()
        for word in sorted(words):
            entries = self.postings.get(word, ())
            idf = math.log1p((len(self.rows) - len(entries) + .5) / (len(entries) + .5))
            for i, tf in entries:
                k = 1.2 * (.25 + .75 * self.lengths[i] / self.average)
                scores[i] += idf * 2.2 * tf / (tf + k)
                matched[i] += 1
        candidates = []
        used = set()
        for i, score in sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:18]:
            row = self.rows[i]
            if score < 5 or matched[i] < 2 or row["review"] in used:
                continue
            if matched[i] / max(1, min(len(words), len(set(terms(row["claim"]))))) < .33:
                continue
            used.add(row["review"])
            candidates.append(_review(row))
            if len(candidates) == 3:
                break
        return False, rank_archive_matches(claim, candidates)


@lru_cache(maxsize=1)
def get_archive():
    return Archive()
