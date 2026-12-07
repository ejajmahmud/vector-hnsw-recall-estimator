import contextlib
import io
import json
import unittest
from vector_hnsw_recall_estimator import (
    VectorRecallEstimator,
    cosine_similarity,
    int8_quantize_dequantize,
)
from vector_hnsw_recall_estimator.cli import main


class TestVectorHNSWRecallEstimator(unittest.TestCase):
    def test_exact_oracle_match_gives_perfect_metrics(self):
        corpus = {
            "a": [1.0, 0.0, 0.0],
            "b": [0.8, 0.6, 0.0],
            "c": [0.0, 1.0, 0.0],
        }
        queries = {"q1": [0.99, 0.05, 0.0]}
        est = VectorRecallEstimator(metric="cosine")
        exact = [d for d, _ in est.exact_top_k(corpus, queries["q1"], 2)]
        rep = est.evaluate(corpus, queries, {"q1": exact}, k=2)
        self.assertEqual(rep.mean_recall_at_k, 1.0)
        self.assertEqual(rep.mean_precision_at_k, 1.0)
        self.assertEqual(rep.mrr, 1.0)
        self.assertAlmostEqual(rep.ndcg_at_k, 1.0, places=4)

    def test_partial_recall_and_rank_displacement_metrics(self):
        corpus = {
            "d1": [1.0, 0.0],
            "d2": [0.9, 0.2],
            "d3": [0.0, 1.0],
            "d4": [-1.0, 0.0],
        }
        queries = {"q1": [1.0, 0.0]}
        est = VectorRecallEstimator(metric="cosine")
        # Exact top-2 are d1, d2. Approx returns d3, d2 -> 1/2 recall, first hit at rank 2 (MRR=0.5)
        rep = est.evaluate(corpus, queries, {"q1": ["d3", "d2"]}, k=2)
        self.assertEqual(rep.mean_recall_at_k, 0.5)
        self.assertEqual(rep.mrr, 0.5)
        self.assertLess(rep.ndcg_at_k, 0.5)

    def test_int8_quantization_preserves_high_cosine_and_reports_audit(self):
        vec = [0.91, -0.44, 0.18, 0.72, -0.05, 0.33, 0.61, -0.27]
        deq = int8_quantize_dequantize(vec)
        self.assertGreater(cosine_similarity(vec, deq), 0.999)

        corpus = {
            "d1": [0.9, 0.1, 0.0, 0.0],
            "d2": [0.6, 0.7, 0.1, 0.0],
            "d3": [0.1, 0.2, 0.9, 0.2],
        }
        queries = {"q1": [0.85, 0.15, 0.0, 0.0]}
        audit = VectorRecallEstimator().audit_int8_quantization(corpus, queries, k=2)
        self.assertEqual(audit.bits, 8)
        self.assertEqual(audit.dimensions, 4)
        self.assertGreaterEqual(audit.top_k_retention, 0.5)
        self.assertLess(audit.mean_cosine_error, 0.01)

    def test_filter_selectivity_starvation_diagnosis(self):
        est = VectorRecallEstimator()
        high_risk = est.estimate_filter_bottleneck(selectivity=0.05, k=10, ef_search=64)
        self.assertEqual(high_risk.starvation_risk, "high")
        self.assertGreaterEqual(high_risk.recommended_ef_search, 300)

        low_risk = est.estimate_filter_bottleneck(selectivity=0.8, k=10, ef_search=64)
        self.assertEqual(low_risk.starvation_risk, "low")

    def test_supports_dot_and_l2_metrics(self):
        corpus = {"d1": [2.0, 0.0], "d2": [1.0, 0.0]}
        q = [2.0, 0.0]
        dot_top = VectorRecallEstimator(metric="dot").exact_top_k(corpus, q, 1)
        l2_top = VectorRecallEstimator(metric="l2").exact_top_k(corpus, q, 1)
        self.assertEqual(dot_top[0][0], "d1")
        self.assertEqual(l2_top[0][0], "d1")
        with self.assertRaises(ValueError):
            VectorRecallEstimator(metric="hamming")

    def test_cli_outputs_recall_and_bottleneck_json(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["--k", "2", "--selectivity", "0.05", "--ef-search", "20"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["filterBottleneck"]["starvationRisk"], "high")
        self.assertIn("quantization", data)
