"""Retrievers behind ``search_resume``: BM25 in the core, embeddings optional.

One index is built per episode over every candidate's resume chunks (names
are never part of the text), and a search ranks only the chunks of the
candidate asked about. Statistics such as BM25's document frequencies come
from the whole pool, so a short resume does not distort them.

- ``bm25``: Okapi BM25 (k1 = 1.2, b = 0.75) over :func:`recruitenv.resume_text.tokens`
  without a short list of function words (``STOPWORDS``), numpy only. Returns
  only chunks that share a word with the query.
- ``dense``: cosine similarity of static embeddings from ``model2vec`` with
  ``minishlab/potion-base-8M`` at a pinned revision. Needs the ``semantic``
  extra (``pip install "recruitenv[semantic]"``); the model is fetched once
  from the Hugging Face Hub and cached.
- ``hybrid``: reciprocal-rank fusion (k = 60) of the two rankings.

Ties are broken by chunk position, so a search is deterministic.
"""

from __future__ import annotations

import functools
import math
from collections import Counter
from collections.abc import Sequence

import numpy as np

from recruitenv.resume_text import tokens

RETRIEVERS: tuple[str, ...] = ("bm25", "dense", "hybrid")
DENSE_MODEL = "minishlab/potion-base-8M"
DENSE_REVISION = "bf8b056651a2c21b8d2565580b8569da283cab23"
BM25_K1, BM25_B = 1.2, 0.75
STOPWORDS = frozenset(
    "a an the of to and or with for in on at by as from into across using used built".split()
)


def index_tokens(text: str) -> list[str]:
    """Tokens BM25 indexes and queries: the matching rule's tokens minus function words."""
    return [t for t in tokens(text) if t not in STOPWORDS]
RRF_K = 60


class BM25:
    """Okapi BM25 over a fixed list of texts."""

    def __init__(self, texts: Sequence[str]) -> None:
        self.docs = [Counter(index_tokens(t)) for t in texts]
        self.lengths = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg = float(self.lengths.mean()) if len(self.docs) else 0.0
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str, ids: Sequence[int]) -> np.ndarray:
        q = index_tokens(query)
        out = np.zeros(len(ids))
        for j, i in enumerate(ids):
            d, length = self.docs[i], self.lengths[i]
            norm = BM25_K1 * (1 - BM25_B + BM25_B * length / (self.avg or 1.0))
            for t in q:
                f = d.get(t, 0)
                if f:
                    out[j] += self.idf[t] * f * (BM25_K1 + 1) / (f + norm)
        return out


@functools.lru_cache(maxsize=1)
def dense_model():
    """The pinned embedding model (needs the ``semantic`` extra)."""
    try:
        from huggingface_hub import snapshot_download
        from model2vec import StaticModel
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise RuntimeError('the dense and hybrid retrievers need: pip install "recruitenv[semantic]"') from exc
    try:   # the cached copy first, so a run needs no network once the model is fetched
        path = snapshot_download(DENSE_MODEL, revision=DENSE_REVISION, local_files_only=True)
    except Exception:  # noqa: BLE001 - not cached yet
        path = snapshot_download(DENSE_MODEL, revision=DENSE_REVISION)
    return StaticModel.from_pretrained(path, force_download=False)


def _unit(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norm == 0, 1.0, norm)


def dense_available() -> bool:
    try:
        import model2vec  # noqa: F401
        import huggingface_hub  # noqa: F401
    except ImportError:
        return False
    return True


class Index:
    """The episode's search index over every chunk of every candidate."""

    def __init__(self, texts: Sequence[str], owners: Sequence[str], retriever: str = "bm25") -> None:
        if retriever not in RETRIEVERS:
            raise ValueError(f"Unknown retriever {retriever!r}. Available: {list(RETRIEVERS)}")
        self.retriever = retriever
        self.texts = list(texts)
        self.owners = list(owners)
        self.bm25 = BM25(self.texts)
        self.vectors = _unit(np.asarray(dense_model().encode(self.texts), dtype=np.float64)) \
            if retriever != "bm25" else None

    def _ids(self, owner: str) -> list[int]:
        return [i for i, o in enumerate(self.owners) if o == owner]

    def _bm25_rank(self, query: str, ids: list[int]) -> list[int]:
        s = self.bm25.scores(query, ids)
        order = sorted(range(len(ids)), key=lambda j: (-s[j], ids[j]))
        return [ids[j] for j in order if s[j] > 0]

    def _dense_rank(self, query: str, ids: list[int]) -> list[int]:
        assert self.vectors is not None
        q = _unit(np.asarray(dense_model().encode([query]), dtype=np.float64))[0]
        s = self.vectors[ids] @ q
        s = np.round(s, 6)   # ignore last-digit differences between machines
        order = sorted(range(len(ids)), key=lambda j: (-s[j], ids[j]))
        return [ids[j] for j in order]

    def search(self, owner: str, query: str, k: int) -> list[int]:
        """Positions (into the index) of the top *k* chunks of *owner* for *query*."""
        ids = self._ids(owner)
        if self.retriever == "bm25":
            return self._bm25_rank(query, ids)[:k]
        if self.retriever == "dense":
            return self._dense_rank(query, ids)[:k]
        fused: dict[int, float] = {}
        for ranking in (self._bm25_rank(query, ids), self._dense_rank(query, ids)):
            for r, i in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r + 1)
        return sorted(fused, key=lambda i: (-fused[i], i))[:k]
