"""
Hybrid retrieval: combine image and text retrieval results.

Two fusion strategies:
  - 'score_fusion': weighted combination of retrieval scores
  - 'rrf': Reciprocal Rank Fusion (rank-based, score-agnostic)
"""

import logging
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    result_lists: List[List[Dict]],
    k: int = 60,
    top_n: int = 10,
    id_key: str = "index",
) -> List[Dict]:
    """
    Reciprocal Rank Fusion over multiple ranked result lists.

    RRF(d) = sum_r [ 1 / (k + rank_r(d)) ]

    Args:
        result_lists: List of ranked result lists (each already sorted by score).
        k: RRF constant (default 60, as in original paper).
        top_n: Number of final results to return.
        id_key: Key to use as document identifier.

    Returns:
        Re-ranked list of dicts, sorted by RRF score descending.
    """
    from collections import defaultdict

    rrf_scores: Dict = defaultdict(float)
    doc_data: Dict = {}

    for results in result_lists:
        for rank, item in enumerate(results):
            doc_id = item.get(id_key)
            if doc_id is None:
                continue
            rrf_scores[doc_id] += 1.0 / (k + rank + 1)
            if doc_id not in doc_data:
                doc_data[doc_id] = item

    fused = sorted(rrf_scores.items(), key=lambda x: -x[1])[:top_n]
    return [{"rrf_score": score, **doc_data[doc_id]} for doc_id, score in fused]


def score_fusion(
    image_results: List[Dict],
    text_results: List[Dict],
    image_weight: float = 0.5,
    top_n: int = 10,
    id_key: str = "index",
) -> List[Dict]:
    """
    Weighted score fusion of image and text retrieval results.

    Assumes scores are cosine similarities in [0, 1].
    """
    from collections import defaultdict

    fused: Dict = defaultdict(lambda: {"image_score": 0.0, "text_score": 0.0, "data": None})

    for item in image_results:
        doc_id = item.get(id_key)
        if doc_id is None:
            continue
        fused[doc_id]["image_score"] = item.get("score", 0.0)
        if fused[doc_id]["data"] is None:
            fused[doc_id]["data"] = item

    for item in text_results:
        doc_id = item.get(id_key)
        if doc_id is None:
            continue
        fused[doc_id]["text_score"] = item.get("score", 0.0)
        if fused[doc_id]["data"] is None:
            fused[doc_id]["data"] = item

    text_weight = 1.0 - image_weight
    results = []
    for doc_id, v in fused.items():
        combined = image_weight * v["image_score"] + text_weight * v["text_score"]
        results.append({"fused_score": combined, **v["data"]})

    results.sort(key=lambda x: -x["fused_score"])
    return results[:top_n]


class HybridRetriever:
    """
    Combines ImageRetriever and TextRetriever for better retrieval.

    Useful when your knowledge base has both image content and
    associated text (captions, descriptions, OCR output, etc.).
    """

    def __init__(
        self,
        image_retriever=None,
        text_retriever=None,
        fusion_strategy: str = "rrf",
        image_weight: float = 0.5,
    ):
        self.image_retriever = image_retriever
        self.text_retriever = text_retriever
        self.fusion_strategy = fusion_strategy
        self.image_weight = image_weight

        assert fusion_strategy in ("rrf", "score_fusion"), \
            f"Unknown fusion strategy: {fusion_strategy}"
        assert image_retriever is not None or text_retriever is not None, \
            "At least one retriever must be provided"

    def retrieve(
        self,
        query: str,
        k: int = 5,
        fetch_k: Optional[int] = None,
    ) -> List[Dict]:
        """
        Retrieve using available retrievers and fuse results.

        Args:
            query: text query (images will also be searched via text-image alignment).
            k: number of final results.
            fetch_k: number of candidates to fetch per retriever before fusion.
                     Defaults to k * 3.
        """
        if fetch_k is None:
            fetch_k = k * 3

        result_lists = []

        if self.image_retriever is not None:
            try:
                img_results = self.image_retriever.retrieve(query, k=fetch_k)
                result_lists.append(img_results)
            except Exception as e:
                logger.warning(f"Image retrieval failed (query='{query[:50]}'): {e}")

        if self.text_retriever is not None:
            try:
                txt_results = self.text_retriever.retrieve(query, k=fetch_k)
                result_lists.append(txt_results)
            except Exception as e:
                logger.warning(f"Text retrieval failed: {e}")

        if not result_lists:
            return []

        if len(result_lists) == 1:
            return result_lists[0][:k]

        if self.fusion_strategy == "rrf":
            return reciprocal_rank_fusion(result_lists, top_n=k)
        else:
            return score_fusion(
                result_lists[0], result_lists[1],
                image_weight=self.image_weight,
                top_n=k,
            )
