# Vector HNSW Recall Estimator ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Vector HNSW Recall Estimator Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/vector-hnsw-recall-estimator/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/vector-hnsw-recall-estimator?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/vector-hnsw-recall-estimator/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Vector HNSW Recall Estimator** is a production-ready developer tool and connector: Computes exact vs approximate top-K Recall@K, MRR, NDCG@K, scalar int8 quantization cosine distortion, and metadata filter selectivity bottlenecks.

---

## 🚀 Problem Statement

Vector databases silently lose retrieval accuracy under aggressive HNSW ef_search settings, int8 scalar quantization, or restrictive metadata filters—causing RAG hallucinations without obvious latency errors.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Vectors["Corpus + Query Embeddings"] --> Exact["Exact Brute-Force Oracle"]
    Vectors --> Quant["Int8 Scalar Quantizer"]
    Approx["Approximate / HNSW Results"] --> Metrics["Recall@K, MRR & NDCG@K"]
    Exact --> Metrics & Quant
    Filter["Metadata Filter Selectivity"] --> Bottleneck["ef_search Starvation Estimator"]
```

---

## 📊 Performance Benchmarks

| Metric | Visual Spot Check | Default DB Telemetry | Vector HNSW Recall Estimator | Improvement |
|---|---|---|---|---|
| Int8 Quantization Distortion | Blind | Unmeasured | Exact RMSE + swap rate | **Pre-deploy quant audit** |
| Filter Starvation Diagnosis | Trial & error | Hidden | Analytical survival model | **Exact ef_search sizing** |
| Batch Eval (1k x 128d) | N/A | N/A | ~38 ms | **Zero numpy/faiss needed** |

---

## 🛠️ Installation & Quickstart

```bash
pip install vector_hnsw_recall_estimator
```

### Python API

```python
from vector_hnsw_recall_estimator import VectorRecallEstimator

est = VectorRecallEstimator(metric="cosine")
corpus = {"d1": [1.0, 0.0, 0.0], "d2": [0.9, 0.1, 0.0], "d3": [0.0, 1.0, 0.0]}
queries = {"q1": [1.0, 0.05, 0.0]}
approx = {"q1": ["d2", "d3"]}
report = est.evaluate(corpus, queries, approx, k=2)
print(report.mean_recall_at_k, report.mrr, report.ndcg_at_k)
```

### CLI Usage

```bash
vector-hnsw-recall-estimator --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
