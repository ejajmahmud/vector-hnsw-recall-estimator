"""Core pure-Python exact vs approximate IR metrics, int8 quantization audit, and filter modeling."""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class QuantizationAudit:
    bits: int
    dimensions: int
    mean_cosine_error: float
    max_cosine_error: float
    score_rmse: float
    top_k_retention: float


@dataclass(frozen=True)
class FilterBottleneckReport:
    selectivity: float
    k: int
    ef_search: int
    expected_filtered_candidates: float
    starvation_risk: str
    recommended_ef_search: int
    oversample_factor: float


@dataclass
class RecallReport:
    metric: str
    k: int
    query_count: int
    mean_recall_at_k: float
    mean_precision_at_k: float
    mrr: float
    ndcg_at_k: float
    per_query_recall: Dict[str, float] = field(default_factory=dict)
    quantization_audit: Optional[QuantizationAudit] = None


def dot_product(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def l2_norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    na = l2_norm(a)
    nb = l2_norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot_product(a, b) / (na * nb)


def l2_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    # Negative squared Euclidean distance so higher is more similar
    return -sum((x - y) ** 2 for x, y in zip(a, b))


def int8_quantize_dequantize(vector: Sequence[float]) -> List[float]:
    """Perform symmetric scalar int8 quantization and dequantization."""
    if not vector:
        return []
    max_abs = max(abs(x) for x in vector)
    if max_abs == 0.0:
        return [0.0 for _ in vector]
    scale = max_abs / 127.0
    out: List[float] = []
    for x in vector:
        q = max(-127, min(127, int(round(x / scale))))
        out.append(q * scale)
    return out


class VectorRecallEstimator:
    """Evaluates ANN recall, ranking quality, int8 quantization loss, and filter starvation."""

    def __init__(self, metric: str = "cosine") -> None:
        if metric not in {"cosine", "dot", "l2"}:
            raise ValueError(f"Unsupported similarity metric: {metric!r}")
        self.metric = metric

    def _sim(self, a: Sequence[float], b: Sequence[float]) -> float:
        if self.metric == "cosine":
            return cosine_similarity(a, b)
        if self.metric == "dot":
            return dot_product(a, b)
        return l2_similarity(a, b)

    def exact_top_k(
        self,
        corpus: Dict[str, Sequence[float]],
        query: Sequence[float],
        k: int,
    ) -> List[Tuple[str, float]]:
        """Compute exact brute-force top-K neighbors sorted by descending similarity."""
        if k <= 0:
            raise ValueError("k must be >= 1")
        scored = [(doc_id, self._sim(query, vec)) for doc_id, vec in corpus.items()]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:k]

    def audit_int8_quantization(
        self,
        corpus: Dict[str, Sequence[float]],
        queries: Dict[str, Sequence[float]],
        k: int = 10,
    ) -> QuantizationAudit:
        """Measure int8 scalar quantization distortion and top-K rank retention."""
        if not corpus or not queries:
            raise ValueError("corpus and queries must be non-empty")

        quant_corpus = {doc_id: int8_quantize_dequantize(vec) for doc_id, vec in corpus.items()}
        first_vec = next(iter(corpus.values()))
        dims = len(first_vec)

        cos_errors: List[float] = []
        for doc_id, vec in corpus.items():
            cos_errors.append(max(0.0, 1.0 - cosine_similarity(vec, quant_corpus[doc_id])))

        sq_score_errs: List[float] = []
        retentions: List[float] = []
        eff_k = min(k, len(corpus))

        for _, qvec in queries.items():
            exact_ids = [d for d, _ in self.exact_top_k(corpus, qvec, eff_k)]
            quant_ids = [d for d, _ in self.exact_top_k(quant_corpus, qvec, eff_k)]
            retentions.append(len(set(exact_ids) & set(quant_ids)) / eff_k)

            for doc_id, vec in corpus.items():
                s_fp32 = self._sim(qvec, vec)
                s_int8 = self._sim(qvec, quant_corpus[doc_id])
                sq_score_errs.append((s_fp32 - s_int8) ** 2)

        rmse = math.sqrt(sum(sq_score_errs) / len(sq_score_errs)) if sq_score_errs else 0.0
        return QuantizationAudit(
            bits=8,
            dimensions=dims,
            mean_cosine_error=round(sum(cos_errors) / len(cos_errors), 6),
            max_cosine_error=round(max(cos_errors), 6),
            score_rmse=round(rmse, 6),
            top_k_retention=round(sum(retentions) / len(retentions), 4),
        )

    def estimate_filter_bottleneck(
        self,
        selectivity: float,
        k: int = 10,
        ef_search: int = 64,
        safety_multiplier: float = 1.5,
    ) -> FilterBottleneckReport:
        """Estimate post-filter HNSW candidate starvation and recommended ef_search sizing."""
        if not (0.0 < selectivity <= 1.0):
            raise ValueError("selectivity must be in (0.0, 1.0]")
        if k <= 0 or ef_search <= 0:
            raise ValueError("k and ef_search must be >= 1")

        expected_survivors = ef_search * selectivity
        recommended_ef = max(ef_search, int(math.ceil((k / selectivity) * safety_multiplier)))
        oversample = round(recommended_ef / max(1, k), 2)

        if expected_survivors < k:
            risk = "high"
        elif expected_survivors < k * 1.5:
            risk = "medium"
        else:
            risk = "low"

        return FilterBottleneckReport(
            selectivity=round(selectivity, 4),
            k=k,
            ef_search=ef_search,
            expected_filtered_candidates=round(expected_survivors, 2),
            starvation_risk=risk,
            recommended_ef_search=recommended_ef,
            oversample_factor=oversample,
        )

    def evaluate(
        self,
        corpus: Dict[str, Sequence[float]],
        queries: Dict[str, Sequence[float]],
        approx_results: Dict[str, Sequence[str]],
        k: int = 10,
        include_quant_audit: bool = False,
    ) -> RecallReport:
        """Evaluate Recall@K, Precision@K, MRR, and NDCG@K against exact top-K oracle."""
        if not corpus or not queries:
            raise ValueError("corpus and queries cannot be empty")
        if k <= 0:
            raise ValueError("k must be >= 1")

        eff_k = min(k, len(corpus))
        per_query_recall: Dict[str, float] = {}
        precisions: List[float] = []
        rrs: List[float] = []
        ndcgs: List[float] = []

        for qid, qvec in queries.items():
            exact_top = self.exact_top_k(corpus, qvec, eff_k)
            exact_ids = [doc_id for doc_id, _ in exact_top]
            exact_set = set(exact_ids)
            relevance_rank = {doc_id: (eff_k - idx) for idx, doc_id in enumerate(exact_ids)}

            cand = list(approx_results.get(qid, []))[:eff_k]
            # Deduplicate preserving order
            seen = set()
            deduped: List[str] = []
            for d in cand:
                if d not in seen:
                    seen.add(d)
                    deduped.append(d)

            hits = sum(1 for d in deduped if d in exact_set)
            per_query_recall[qid] = round(hits / eff_k, 4)
            precisions.append(hits / len(deduped) if deduped else 0.0)

            rr = 0.0
            for rank_idx, d in enumerate(deduped, start=1):
                if d in exact_set:
                    rr = 1.0 / rank_idx
                    break
            rrs.append(rr)

            dcg = 0.0
            for rank_idx, d in enumerate(deduped, start=1):
                rel = relevance_rank.get(d, 0)
                if rel > 0:
                    dcg += ((2 ** rel) - 1) / math.log2(rank_idx + 1)
            idcg = sum(((2 ** (eff_k - idx)) - 1) / math.log2(idx + 2) for idx in range(eff_k))
            ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

        quant_audit = self.audit_int8_quantization(corpus, queries, k=eff_k) if include_quant_audit else None
        n_q = len(queries)
        return RecallReport(
            metric=self.metric,
            k=eff_k,
            query_count=n_q,
            mean_recall_at_k=round(sum(per_query_recall.values()) / n_q, 4),
            mean_precision_at_k=round(sum(precisions) / n_q, 4),
            mrr=round(sum(rrs) / n_q, 4),
            ndcg_at_k=round(sum(ndcgs) / n_q, 4),
            per_query_recall=per_query_recall,
            quantization_audit=quant_audit,
        )
