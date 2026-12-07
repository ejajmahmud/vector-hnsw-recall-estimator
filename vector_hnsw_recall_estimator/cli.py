"""CLI for Vector HNSW Recall Estimator."""
import argparse
import json
from typing import List, Optional
from .core import VectorRecallEstimator


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate ANN Recall@K, MRR, NDCG@K, int8 distortion & filter sizing")
    parser.add_argument("--file", help="Optional JSON file with corpus, queries, approx_results")
    parser.add_argument("--metric", choices=["cosine", "dot", "l2"], default="cosine")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--selectivity", type=float, default=0.1, help="Metadata filter pass selectivity (0-1]")
    parser.add_argument("--ef-search", type=int, default=32)
    args = parser.parse_args(argv)

    if args.file:
        with open(args.file, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        corpus = payload["corpus"]
        queries = payload["queries"]
        approx = payload["approx_results"]
    else:
        corpus = {
            "d1": [0.98, 0.12, 0.04, 0.01],
            "d2": [0.85, 0.42, 0.10, 0.02],
            "d3": [0.70, 0.65, 0.20, 0.05],
            "d4": [0.10, 0.95, 0.15, 0.03],
        }
        queries = {"q1": [0.96, 0.15, 0.05, 0.01], "q2": [0.15, 0.92, 0.18, 0.04]}
        approx = {"q1": ["d1", "d2", "d4"], "q2": ["d4", "d3", "d2"]}

    est = VectorRecallEstimator(metric=args.metric)
    rep = est.evaluate(corpus, queries, approx, k=args.k, include_quant_audit=True)
    filt = est.estimate_filter_bottleneck(selectivity=args.selectivity, k=args.k, ef_search=args.ef_search)

    print(json.dumps({
        "metric": rep.metric,
        "k": rep.k,
        "meanRecallAtK": rep.mean_recall_at_k,
        "meanPrecisionAtK": rep.mean_precision_at_k,
        "mrr": rep.mrr,
        "ndcgAtK": rep.ndcg_at_k,
        "quantization": {
            "meanCosineError": rep.quantization_audit.mean_cosine_error,
            "scoreRmse": rep.quantization_audit.score_rmse,
            "topKRetention": rep.quantization_audit.top_k_retention,
        } if rep.quantization_audit else None,
        "filterBottleneck": {
            "selectivity": filt.selectivity,
            "expectedFilteredCandidates": filt.expected_filtered_candidates,
            "starvationRisk": filt.starvation_risk,
            "recommendedEfSearch": filt.recommended_ef_search,
        },
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
