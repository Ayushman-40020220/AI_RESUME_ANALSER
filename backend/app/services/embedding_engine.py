"""Semantic embedding engine (Sentence Transformers + FAISS with local fallbacks)."""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from backend.app.config import get_settings


logger = logging.getLogger(__name__)


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D or 2D float32 numpy array safely."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two vectors."""
    a = l2_normalize(vec_a)
    b = l2_normalize(vec_b)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


class EmbeddingEngine:
    """Generates semantic embeddings using Sentence Transformers (all-MiniLM-L6-v2).

    Falls back to a deterministic Scikit-learn TF-IDF vectorizer (word + character
    n-grams) when Sentence Transformers / PyTorch are unavailable in the local runtime.
    """

    def __init__(self, model_name: Optional[str] = None, backend: Optional[str] = None) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model_name
        self.requested_backend = (backend or settings.embedding_backend).lower()
        self._st_model = None
        self._active_backend: Optional[str] = None

    @property
    def active_backend(self) -> str:
        """Return active embedding backend identifier without forcing heavy download on probe."""
        if self._active_backend is not None:
            return self._active_backend
        if self.requested_backend == "tfidf":
            return "tfidf-local"
        try:
            import sentence_transformers  # noqa: F401
            return f"sentence-transformers:{self.model_name}"
        except ImportError:
            return "tfidf-local"

    def _ensure_model(self) -> str:
        if self._active_backend is not None:
            return self._active_backend

        if self.requested_backend in {"auto", "sentence-transformers"}:
            try:
                from sentence_transformers import SentenceTransformer

                self._st_model = SentenceTransformer(self.model_name)
                self._active_backend = f"sentence-transformers:{self.model_name}"
                logger.info("Loaded embedding model: %s", self.model_name)
                return self._active_backend
            except Exception as exc:
                if self.requested_backend == "sentence-transformers":
                    raise RuntimeError(f"Failed to load SentenceTransformer '{self.model_name}': {exc}") from exc
                logger.warning(
                    "SentenceTransformer unavailable (%s); using local TF-IDF semantic fallback.",
                    type(exc).__name__,
                )

        self._active_backend = "tfidf-local"
        return self._active_backend

    def encode_pair(self, text_a: str, text_b: str) -> Tuple[np.ndarray, np.ndarray, str]:
        """Encode two texts into the same vector space and return (vec_a, vec_b, backend_used)."""
        backend = self._ensure_model()
        safe_a = (text_a or "").strip() or "empty"
        safe_b = (text_b or "").strip() or "empty"

        if self._st_model is not None:
            vectors = self._st_model.encode(
                [safe_a, safe_b],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return l2_normalize(vectors[0]), l2_normalize(vectors[1]), backend

        # Local fallback: fit TF-IDF over the pair with unigram+bigram + stopword removal
        vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=8192,
        )
        try:
            matrix = vectorizer.fit_transform([safe_a, safe_b]).toarray().astype(np.float32)
        except ValueError:
            return np.zeros(1, dtype=np.float32), np.zeros(1, dtype=np.float32), backend
        return l2_normalize(matrix[0]), l2_normalize(matrix[1]), backend

    def encode_batch(self, texts: List[str]) -> Tuple[np.ndarray, str]:
        """Encode a list of texts into an L2-normalized matrix."""
        if not texts:
            return np.zeros((0, 1), dtype=np.float32), self.active_backend
        backend = self._ensure_model()
        safe_texts = [(t or "").strip() or "empty" for t in texts]

        if self._st_model is not None:
            vectors = self._st_model.encode(
                safe_texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return l2_normalize(vectors), backend

        vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=8192,
        )
        matrix = vectorizer.fit_transform(safe_texts).toarray().astype(np.float32)
        return l2_normalize(matrix), backend

    def compute_similarity(self, text_a: str, text_b: str) -> Tuple[float, str]:
        """Return (raw_cosine_similarity [0..1], backend_used) between two documents."""
        vec_a, vec_b, backend = self.encode_pair(text_a, text_b)
        sim = cosine_similarity(vec_a, vec_b)
        return max(0.0, sim), backend


class VectorSearchIndex:
    """Reusable vector similarity index powered by FAISS (IndexFlatIP) with NumPy fallback."""

    def __init__(self, index_dir: Optional[str] = None) -> None:
        settings = get_settings()
        self.index_dir = Path(index_dir or settings.faiss_index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._faiss = None
        self._index = None
        self._vectors: Optional[np.ndarray] = None
        self._metadata: List[Dict[str, object]] = []
        self._backend = "numpy-fallback"

        try:
            import faiss  # type: ignore

            self._faiss = faiss
            self._backend = "faiss-IndexFlatIP"
        except ImportError:
            self._faiss = None
            self._backend = "numpy-fallback"

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def size(self) -> int:
        return len(self._metadata)

    def build(self, vectors: np.ndarray, metadata: List[Dict[str, object]]) -> None:
        """Build or rebuild the index from L2-normalized vectors and aligned metadata."""
        if len(metadata) == 0:
            self._index = None
            self._vectors = None
            self._metadata = []
            return

        arr = l2_normalize(np.asarray(vectors, dtype=np.float32))
        if arr.ndim != 2 or arr.shape[0] != len(metadata):
            raise ValueError("Vectors shape must be (N, D) matching metadata length N.")

        self._metadata = list(metadata)
        self._vectors = arr

        if self._faiss is not None:
            dim = arr.shape[1]
            index = self._faiss.IndexFlatIP(dim)
            index.add(arr)
            self._index = index

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Dict[str, object]]:
        """Return top_k nearest entries ordered by cosine similarity."""
        if self.size == 0 or self._vectors is None:
            return []
        q = l2_normalize(np.asarray(query_vector, dtype=np.float32)).reshape(1, -1)
        if q.shape[1] != self._vectors.shape[1]:
            raise ValueError("Query vector dimension does not match index dimension.")

        k = min(top_k, self.size)
        if self._faiss is not None and self._index is not None:
            scores, indices = self._index.search(q, k)
            score_row, idx_row = scores[0], indices[0]
        else:
            all_scores = np.dot(self._vectors, q.T).ravel()
            idx_row = np.argsort(-all_scores)[:k]
            score_row = all_scores[idx_row]

        hits: List[Dict[str, object]] = []
        for score, idx in zip(score_row, idx_row):
            if int(idx) < 0:
                continue
            hits.append(
                {
                    "score": round(float(np.clip(score, 0.0, 1.0)), 4),
                    "metadata": self._metadata[int(idx)],
                }
            )
        return hits

    def save(self, name: str = "jobs") -> None:
        """Persist index metadata (and FAISS binary / NumPy matrix) to disk."""
        meta_path = self.index_dir / f"{name}_meta.json"
        meta_path.write_text(json.dumps(self._metadata, indent=2), encoding="utf-8")
        if self._vectors is not None:
            np.save(self.index_dir / f"{name}_vectors.npy", self._vectors)
        if self._faiss is not None and self._index is not None:
            self._faiss.write_index(self._index, str(self.index_dir / f"{name}.faiss"))

    def load(self, name: str = "jobs") -> bool:
        """Load persisted index from disk if present."""
        meta_path = self.index_dir / f"{name}_meta.json"
        vec_path = self.index_dir / f"{name}_vectors.npy"
        if not meta_path.exists() or not vec_path.exists():
            return False
        self._metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        self._vectors = np.load(vec_path)
        faiss_path = self.index_dir / f"{name}.faiss"
        if self._faiss is not None and faiss_path.exists():
            self._index = self._faiss.read_index(str(faiss_path))
        return True


_DEFAULT_ENGINE: Optional[EmbeddingEngine] = None


def get_embedding_engine() -> EmbeddingEngine:
    """Return a cached singleton EmbeddingEngine instance."""
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = EmbeddingEngine()
    return _DEFAULT_ENGINE
