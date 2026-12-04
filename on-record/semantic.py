"""Conservative English paraphrase matching against dated, previously reviewed claims."""

import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from threading import Lock

from archive import needs_context


_MODEL_DIR = Path(__file__).resolve().parent / "data" / "semantic-model"
_LOAD_LOCK = Lock()
_MODEL = None
_LOAD_ATTEMPTED = False
_YEAR = re.compile(r"\b(?:18|19|20)\d{2}\b")
_NUMBER = re.compile(r"\d+(?:[,.]\d+)*")
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?", re.I | re.ASCII)
_UNCLEAR = re.compile(
    r'["“”‘’…?;:()!\[\]]|\.\.\.|\b(if|might|may be|could|will|would|should|apparently|'
    r'allegedly|reportedly|rumou?r|claims?|claimed|report(?:ed|s)?|according|said|says|'
    r'suggests?|suggested|likely|perhaps|plans?|pledged|vowed|promised|scheduled|'
    r'forecast|expects?|predicts?|video|photo|footage|picture|meme|since|until|next|'
    r'last|current|recent|latest|lastest|still|soon|here|there|his|her|their|our|'
    r'its|my|this|these|those|he|she|they|we|i|you|it)\b', re.I,
)
_INITIAL_WORDS = set(
    "a an as at after before back by during for from in on over some the this to under "
    "about almost all nearly around approximately between more fewer less only".split()
)
_SENSITIVE_TERMS = set(
    "no not never none neither without about almost over under before after prior earlier later "
    "fewer less more greater greater only most every all each nearly first second third last most "
    "thousand million billion trillion percent pounds dollars miles kilometers kilometres "
    "hours days weeks months years higher lower increase decrease rose fell zero one two three "
    "four five six seven eight nine ten twice half double triple".split()
)
_UNIT_ALIASES = {"percent": "%", "per cent": "%", "kilometres": "kilometers"}
_THRESHOLD = .985


def _load():
    global _LOAD_ATTEMPTED, _MODEL
    with _LOAD_LOCK:
        if not _LOAD_ATTEMPTED:
            _LOAD_ATTEMPTED = True
            try:
                import numpy
                import onnxruntime as ort
                from tokenizers import Tokenizer

                options = ort.SessionOptions()
                options.intra_op_num_threads = 2
                options.inter_op_num_threads = 1
                tokenizer = Tokenizer.from_file(str(_MODEL_DIR / "tokenizer.json"))
                session = ort.InferenceSession(str(_MODEL_DIR / "model.onnx"),
                                               options, providers=["CPUExecutionProvider"])
                _MODEL = (numpy, tokenizer, session)
            except (ImportError, OSError, RuntimeError, ValueError):
                pass
            except Exception:
                # ONNX and the tokenizer expose their own native exception types.
                # A damaged model or unsupported processor leaves this stage unavailable.
                pass
    return _MODEL


def semantic_available() -> bool:
    """Checks the actual optional runtime and locally bundled model."""
    return _load() is not None


def _eligible(sentence):
    words = _WORD.findall(sentence)
    if not 5 <= len(words) <= 44 or len(sentence) > 430 or not _YEAR.search(sentence):
        return False
    if _UNCLEAR.search(sentence) or needs_context(sentence):
        return False
    if not all(ch.isascii() or ch in "£€–—" for ch in sentence):
        return False
    # A second sentence can change the scope of a reviewed assertion.
    return not re.search(r"[.!?]\s+(?=[A-Z])", sentence.rstrip("."))


def _anchors(sentence):
    lowered = sentence.lower().replace("n't", " not")
    for original, normalized in _UNIT_ALIASES.items():
        lowered = lowered.replace(original, normalized)
    protected = Counter(w for w in _WORD.findall(lowered) if w in _SENSITIVE_TERMS)
    protected.update(c for c in lowered if c in "%$£€")
    numbers = Counter(_NUMBER.findall(lowered))
    words = _WORD.findall(sentence)
    names = {w.lower() for w in words if w[0].isupper() and w.lower() not in _INITIAL_WORDS}
    return protected, numbers, names, [w.lower() for w in words]


def _compatible(left, right):
    la, ln, names_l, words_l = _anchors(left)
    ra, rn, names_r, words_r = _anchors(right)
    names = names_l | names_r
    # Require the same values, qualifiers and sequence of named entities. A high
    # NLI score alone can miss a change of place, actor, currency or quantity.
    if la != ra or ln != rn:
        return False
    if [w for w in words_l if w in names] != [w for w in words_r if w in names]:
        return False
    shared = (set(words_l) & set(words_r)) - _INITIAL_WORDS
    return len(shared) >= 3


@lru_cache(maxsize=96)
def _entailment(premise, hypothesis):
    model = _load()
    if model is None:
        return 0.
    np, tokenizer, session = model
    encoded = tokenizer.encode(premise, hypothesis)
    if len(encoded.ids) > 192:
        return 0.
    try:
        scores, = session.run(None, {
            "input_ids": np.array([encoded.ids], dtype=np.int64),
            "attention_mask": np.array([encoded.attention_mask], dtype=np.int64),
        })
        weights = np.exp(scores[0] - np.max(scores[0]))
        return float(weights[1] / weights.sum())  # upstream id2label[1] = entailment
    except Exception:
        return 0.


def semantic_check(claim: str, sources: list[dict]) -> dict | None:
    """Transfer an archive annotation only for a strongly matched dated paraphrase.

    Require mutual entailment. One-way entailment would allow the rating for an
    entire conjunction to be applied to just one clause. Candidate headlines,
    live snippets, unanchored present claims and unsupported languages abstain.
    """
    if not _eligible(claim):
        return None
    matches = []
    for source in sources[:6]:
        archived = source.get("archived_claim", "")
        date = source.get("archive_date", "")
        if not _eligible(archived) or not re.fullmatch(r"\d{1,2}-\d{1,2}-\d{4}", date):
            continue
        if max(map(int, _YEAR.findall(archived))) > int(date[-4:]):
            continue
        if not _compatible(claim, archived):
            continue
        if min(_entailment(archived, claim), _entailment(claim, archived)) >= _THRESHOLD:
            matches.append(source)
    verdicts = {s.get("archive_verdict") for s in matches}
    if len(verdicts) != 1 or not verdicts.issubset({"supported", "contradicted"}):
        return None
    first = matches[0]
    verdict, = verdicts
    return {
        "verdict": verdict,
        "method": "Semantic archive match",
        "explanation": f"A local English inference model matched this wording to the historical claim "
                       f"reviewed in the AVeriTeC archive (claim date {first['archive_date']}, day-month-year). "
                       f"The archive marks the matched claim as {verdict}.",
        "sources": [dict(s, relation="Matched review") for s in matches],
    }
