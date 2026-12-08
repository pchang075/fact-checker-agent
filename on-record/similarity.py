"""Optional local cosine similarity for historical English claim retrieval."""

from functools import lru_cache
from pathlib import Path
from threading import Lock


MODEL = "all-MiniLM-L6-v2"
MODEL_DIR = Path(__file__).resolve().parent / "data" / "similarity-model"
_LOAD_LOCK = Lock()


@lru_cache(maxsize=1)
def _load_model():
    model_path = MODEL_DIR / "model.onnx"
    tokenizer_path = MODEL_DIR / "tokenizer.json"
    if not model_path.is_file() or not tokenizer_path.is_file():
        return None
    try:
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        tokenizer.no_padding()
        tokenizer.enable_truncation(max_length=256)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        return np, tokenizer, session
    except Exception:
        # Optional native runtimes use their own errors for incompatible or invalid files.
        return None


def _runtime():
    with _LOAD_LOCK:
        return _load_model()


def similarity_available():
    return _runtime() is not None


def _encode(text):
    model = _runtime()
    if model is None:
        return None
    np, tokenizer, session = model
    try:
        encoding = tokenizer.encode(text)
        if encoding.overflowing:
            return None
        fields = {"input_ids": encoding.ids, "attention_mask": encoding.attention_mask,
                  "token_type_ids": encoding.type_ids}
        inputs = {name: np.asarray([value], dtype=np.int64) for name, value in fields.items()}
        tokens, = session.run(["last_hidden_state"], inputs)
        active = np.asarray(encoding.attention_mask, dtype=bool)
        pooled = tokens[0, active].mean(axis=0)
        length = np.linalg.norm(pooled)
        if np.isfinite(length) and length > 0:
            return pooled / length
    except Exception:
        # Keep lexical retrieval available if this optional inference fails.
        return None
    return None


@lru_cache(maxsize=256)
def _archive_embedding(claim):
    return _encode(claim)


def rank_archive_matches(claim, sources, *, rerank=True):
    """Annotate a BM25 shortlist and optionally order its sources by cosine.

    Cache only archive text embeddings. Each submitted claim is encoded for the
    current call, and cosine never sets the evidence verdict.
    """
    if not sources:
        return sources
    query = _encode(claim)
    if query is None:
        return sources

    annotated = []
    for source in sources:
        target = _archive_embedding(source["archived_claim"])
        if target is not None:
            score = max(-1.0, min(1.0, float(query @ target)))
            source = dict(source, similarity={"score": round(score, 4), "method": "cosine",
                                              "min": -1, "max": 1, "model": MODEL})
        annotated.append(source)
    if rerank:
        annotated.sort(key=lambda source: source.get("similarity", {}).get("score", -2), reverse=True)
    return annotated
