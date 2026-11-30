"""Text -> vectors.

Primary: BAAI/bge-small-en-v1.5 (sentence-transformers, 384-dim, runs locally).
Fallback: TF-IDF + SVD (LSA) from scikit-learn, used automatically when the model
cannot be loaded (for example on a machine with no internet on the first run).
"""
import pickle
from pathlib import Path

import numpy as np

from . import config


class Embedder:
    def __init__(self, index_dir=config.INDEX_DIR, model_name=config.EMBED_MODEL):
        self.index_dir = Path(index_dir)
        self.model_name = model_name
        self.backend, self._model, self._lsa = None, None, None
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(model_name)
            self.backend = "sbert"
        except Exception as e:
            print(f"[embeddings] {model_name} not available ({type(e).__name__}), using TF-IDF+SVD fallback")
            self.backend = "lsa"
            path = self.index_dir / "lsa.pkl"
            if path.exists():
                self._lsa = pickle.loads(path.read_bytes())

    @property
    def name(self):
        return self.model_name if self.backend == "sbert" else "tfidf-svd (fallback)"

    def fit(self, texts):
        """Only the fallback needs to learn a vocabulary from the corpus."""
        if self.backend != "lsa":
            return
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import Normalizer
        self._lsa = make_pipeline(
            TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True),
            TruncatedSVD(n_components=max(2, min(256, len(texts) - 1)), random_state=42),
            Normalizer(copy=False),
        ).fit(texts)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        (self.index_dir / "lsa.pkl").write_bytes(pickle.dumps(self._lsa))

    def embed_docs(self, texts):
        return self._encode(texts)

    def embed_query(self, text):
        # bge was trained with an instruction in front of search queries (not documents)
        return self._encode([config.QUERY_PREFIX + text if self.backend == "sbert" else text])[0]

    def _encode(self, texts):
        if self.backend == "sbert":
            vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        else:
            if self._lsa is None:
                raise RuntimeError("Fallback embedder not fitted yet: run `python -m src.ingest` first.")
            vecs = self._lsa.transform(texts)
        return np.asarray(vecs, dtype=float).tolist()
