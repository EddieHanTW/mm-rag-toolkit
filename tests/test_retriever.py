"""Unit tests for retrieval components."""
import numpy as np
import pytest


class TestFaissIndex:
    def test_add_and_search(self):
        """Basic add and search without faiss installed (skip if missing)."""
        faiss = pytest.importorskip("faiss")
        from mmrag.indexing import FaissIndex

        index = FaissIndex(dim=64)
        vecs = np.random.randn(10, 64).astype(np.float32)
        meta = [{"id": i} for i in range(10)]
        index.add(vecs, meta)
        assert len(index) == 10

        results = index.search(vecs[0], k=3)
        assert len(results) <= 3
        assert results[0]["score"] > 0.9  # closest to itself

    def test_empty_index(self):
        faiss = pytest.importorskip("faiss")
        from mmrag.indexing import FaissIndex
        index = FaissIndex(dim=32)
        assert len(index) == 0


class TestHybridFusion:
    def test_rrf_basic(self):
        from mmrag.retriever.hybrid_retriever import reciprocal_rank_fusion
        lists = [
            [{"index": 1, "score": 0.9}, {"index": 2, "score": 0.7}],
            [{"index": 2, "score": 0.8}, {"index": 1, "score": 0.6}],
        ]
        fused = reciprocal_rank_fusion(lists, top_n=2)
        assert len(fused) == 2
        ids = [r["index"] for r in fused]
        assert 1 in ids and 2 in ids

    def test_score_fusion(self):
        from mmrag.retriever.hybrid_retriever import score_fusion
        img_r = [{"index": 0, "score": 0.9}, {"index": 1, "score": 0.5}]
        txt_r = [{"index": 1, "score": 0.8}, {"index": 0, "score": 0.4}]
        fused = score_fusion(img_r, txt_r, image_weight=0.5, top_n=2)
        assert len(fused) == 2


class TestMetrics:
    def test_recall_at_k(self):
        from mmrag.eval.metrics import recall_at_k
        assert recall_at_k([0, 1, 2], {1, 3}, k=3) == 0.5
        assert recall_at_k([0, 1, 2], {1, 3}, k=1) == 0.0

    def test_mrr(self):
        from mmrag.eval.metrics import mean_reciprocal_rank
        assert mean_reciprocal_rank([2, 1, 0], {1}) == pytest.approx(0.5)

    def test_faithfulness(self):
        from mmrag.eval.metrics import faithfulness_score
        score = faithfulness_score("the cat sat on the mat", "the cat sat on the mat", n_gram=2)
        assert score == pytest.approx(1.0)


class TestGenerationMetrics:
    def test_answer_f1(self):
        from mmrag.eval.metrics import answer_f1
        assert answer_f1("the cat", "the cat") == pytest.approx(1.0)
        assert answer_f1("cat", "dog") == pytest.approx(0.0)
        assert answer_f1("a large cat", "a cat") > 0

    def test_evaluate_generation(self):
        from mmrag.eval.metrics import evaluate_generation
        preds = ["the cat sat", "yes it is"]
        gts = ["the cat sat on the mat", "yes"]
        result = evaluate_generation(preds, gts)
        assert 0 < result["avg_f1"] <= 1.0
