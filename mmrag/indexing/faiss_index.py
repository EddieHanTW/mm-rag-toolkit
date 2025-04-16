"""
FAISS-backed index for multimodal retrieval.

Supports adding text embeddings, image embeddings, or a mix.
Wraps faiss for both CPU and GPU (if available).
"""

import json
import os
import pickle
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union

import numpy as np


class FaissIndex:
    """
    A thin wrapper around faiss for dense retrieval.

    Each entry in the index stores:
      - the vector embedding
      - a metadata dict (type, source path, text content, etc.)

    Usage:
        >>> index = FaissIndex(dim=768)
        >>> index.add(embeddings, metadata_list)
        >>> results = index.search(query_embed, k=5)
        >>> index.save("my_index/")
        >>> loaded = FaissIndex.load("my_index/")
    """

    def __init__(self, dim: int, use_gpu: bool = False, index_type: str = "flat"):
        self.dim = dim
        self.use_gpu = use_gpu
        self.index_type = index_type
        self._metadata: List[Dict] = []
        self._index = None
        self._init_index()

    def _init_index(self):
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss-cpu (or faiss-gpu) is required: pip install faiss-cpu")

        if self.index_type == "flat":
            index = faiss.IndexFlatIP(self.dim)  # inner product (cosine after normalization)
        elif self.index_type == "ivf":
            quantizer = faiss.IndexFlatIP(self.dim)
            index = faiss.IndexIVFFlat(quantizer, self.dim, 100)
        elif self.index_type == "hnsw":
            index = faiss.IndexHNSWFlat(self.dim, 32)
            index.hnsw.efConstruction = 200
        else:
            raise ValueError(f"Unknown index_type: {self.index_type}")

        if self.use_gpu:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)

        self._index = index

    def _normalize(self, vecs: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return vecs / norms

    def add(
        self,
        embeddings: np.ndarray,
        metadata: Optional[List[Dict]] = None,
    ):
        """
        Add vectors to the index.

        Args:
            embeddings: [N, D] float32 array.
            metadata: List of N dicts, one per vector. Can contain anything
                      (e.g. {"type": "image", "path": "...", "caption": "..."})
        """
        assert embeddings.ndim == 2 and embeddings.shape[1] == self.dim
        embeddings = embeddings.astype(np.float32)
        embeddings = self._normalize(embeddings)

        if self.index_type == "ivf" and not self._index.is_trained:
            self._index.train(embeddings)

        self._index.add(embeddings)

        if metadata is None:
            metadata = [{} for _ in range(len(embeddings))]
        assert len(metadata) == len(embeddings)
        self._metadata.extend(metadata)

    def search(
        self,
        query: np.ndarray,
        k: int = 5,
        score_threshold: Optional[float] = None,
    ) -> List[Dict]:
        """
        Search the index for the k nearest neighbors.

        Args:
            query: [D] or [1, D] float32 vector.
            k: number of results.
            score_threshold: if set, filter results below this cosine similarity.

        Returns:
            List of dicts: [{"score": float, "index": int, **metadata}, ...]
        """
        query = np.array(query, dtype=np.float32)
        if query.ndim == 1:
            query = query[None, :]
        query = self._normalize(query)

        scores, indices = self._index.search(query, k)
        scores = scores[0]
        indices = indices[0]

        results = []
        for score, idx in zip(scores, indices):
            if idx == -1:
                continue
            if score_threshold is not None and score < score_threshold:
                continue
            result = {"score": float(score), "index": int(idx)}
            result.update(self._metadata[idx])
            results.append(result)

        return results

    def __len__(self) -> int:
        return self._index.ntotal if self._index else 0

    def save(self, path: Union[str, Path]):
        """Save index and metadata to a directory."""
        import faiss
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(path / "index.faiss"))
        with open(path / "metadata.pkl", "wb") as f:
            pickle.dump(self._metadata, f)
        with open(path / "config.json", "w") as f:
            json.dump({"dim": self.dim, "index_type": self.index_type}, f)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "FaissIndex":
        """Load a saved index."""
        import faiss
        path = Path(path)
        with open(path / "config.json") as f:
            config = json.load(f)
        obj = cls.__new__(cls)
        obj.dim = config["dim"]
        obj.index_type = config["index_type"]
        obj.use_gpu = False
        obj._index = faiss.read_index(str(path / "index.faiss"))
        with open(path / "metadata.pkl", "rb") as f:
            obj._metadata = pickle.load(f)
        return obj


def merge_indices(index_a: FaissIndex, index_b: FaissIndex) -> FaissIndex:
    """
    Merge two FaissIndex objects into one.
    Both must have the same dim and index_type.
    """
    assert index_a.dim == index_b.dim, "Dimension mismatch"
    merged = FaissIndex(dim=index_a.dim, index_type=index_a.index_type)
    # re-add all vectors from a
    if len(index_a) > 0:
        merged._index.add(index_a._index.reconstruct_n(0, len(index_a)))
        merged._metadata.extend(index_a._metadata)
    if len(index_b) > 0:
        merged._index.add(index_b._index.reconstruct_n(0, len(index_b)))
        merged._metadata.extend(index_b._metadata)
    return merged
