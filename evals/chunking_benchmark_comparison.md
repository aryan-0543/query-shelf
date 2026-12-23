# Chunking Benchmark Comparison

| Experiment | Strategy | Size | Overlap | Recall@5 | Complete Evidence | Evidence-MRR | nDCG@5 | Mean Latency | Chunks | Indexing Time | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| E0 | existing_custom | 202 | 42 | 0.6500 | 0.6286 | 0.4538 | 0.5084 | 5.2930 | 4225 | 129.4056 | success |
| E1 | source_preserving_custom | 202 | 42 | 0.5929 | 0.5714 | 0.4552 | 0.4955 | 5.8432 | 4222 | 96.9402 | success |
| E2 | langchain_recursive | 202 | 42 | 0.6786 | 0.6571 | 0.5260 | 0.5661 | 5.4660 | 5544 | 153.1999 | success |
| E3 | source_preserving_custom | 128 | 32 | 0.5643 | 0.5429 | 0.4262 | 0.4661 | 5.9323 | 6769 | 126.6920 | success |
| E4 | source_preserving_custom | 192 | 32 | 0.6500 | 0.6286 | 0.4843 | 0.5300 | 6.4941 | 4311 | 109.8803 | success |
| E5 | source_preserving_custom | 240 | 32 | 0.5929 | 0.5714 | 0.4029 | 0.4555 | 6.2531 | 3473 | 100.1661 | success |
| E6 | langchain_recursive | 128 | 32 | 0.5929 | 0.5714 | 0.4038 | 0.4560 | 6.2977 | 8956 | 153.0610 | success |
| E7 | langchain_recursive | 192 | 32 | 0.6500 | 0.6286 | 0.4917 | 0.5365 | 6.4532 | 5620 | 137.6837 | success |

## Selection

The quality composite is the mean of Recall@5, Complete Evidence, Evidence-MRR, and nDCG@5. It is used for comparison; no single metric is treated as a winner by itself.

Best quality: E2
Best latency: E0
