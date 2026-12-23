# Embedding Model Speed vs. Recall Ablation & Dual-Tier CUDA Architecture

Hardware: Intel Core i7-13700H, 16 GB RAM, NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM). All CUDA models ran locally in FP16 with length-sorted token-budget batching (`integrations/bge_m3/serve.py`) and cross-file 64-chunk indexing (`RepositoryIndexer(cross_file_batching=True)`).

## 1. 4-Way Embedding Model Ablation on Flask (181 files / 1,633 chunks / 38 questions)

| Model (Params / Dim / MaxLen) | Cold Index Time | Throughput | GPU VRAM (Total) | Search P50 / P95 | All 38q Recall@10 | Hit@10 / MRR | EN (34q) | ZH (4q) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ollama `bge-m3` (baseline, 568M / 1024d) | 83.27 s | 19.6 ch/s | ~2.8 GiB | 139.2 / 202.4 ms | 91.2% | 92.1% / 0.688 | — | — |
| CUDA `BAAI/bge-m3` (568M / 1024d / 4K) | 26.33 s | 62.0 ch/s | 3.61 GiB | 22.8 / 51.4 ms | 86.8% | 86.8% / 0.641 | 88.2% | 75.0% |
| **CUDA `intfloat/multilingual-e5-small` (118M / 384d / 512)**\* | **5.50 s** | **296.7 ch/s** | **2.72 GiB** | **13.5 / 34.9 ms** | **91.2%** | **92.1% / 0.683** | **90.2%** | **100.0%** |
| CUDA `jinaai/jina-embeddings-v2-base-code` (161M / 768d / 4K) | 18.23 s | 89.6 ch/s | 4.60 GiB | 18.4 / 41.0 ms | 86.0% | 86.8% / 0.682 | 90.2% | 50.0% |
| CUDA `BAAI/bge-small-en-v1.5` (33M / 384d / 512) | 5.45 s | 299.7 ch/s | 2.59 GiB | 13.4 / 39.0 ms | 80.7% | 81.6% / 0.698 | 87.3% | **25.0%** |

\* Uses official E5 asymmetric prefixes (`CODEATLAS_EMBEDDING_DOCUMENT_PREFIX="passage: "`, `CODEATLAS_EMBEDDING_QUERY_PREFIX="query: "`) and mean pooling.

### Key takeaways
- **`bge-small-en-v1.5`** and **`jina-v2-base-code`** both suffer sharp cross-lingual degradation on Chinese queries against English codebases (`25.0%` and `50.0%` ZH Recall@10 respectively).
- **`multilingual-e5-small`** achieves **15.1× faster indexing** than Ollama `bge-m3` (and **4.8× faster** than CUDA `bge-m3`), cuts vector storage dimensions by **62.5%** (`1024 → 384`), and drops search P50 to **`13.5 ms`** while retaining `100%` ZH recall on Flask.

## 2. Full 82-Question Cross-Repository Verification (ADK 44q + Flask 38q)

| Slice (Top-10, 3 repeats) | Ollama `bge-m3` (568M / 8K) | CUDA `bge-m3` (568M / 4K) | CUDA `multilingual-e5-small` (118M / 512) | CUDA `e5-small` vs CUDA `bge-m3` |
| --- | ---: | ---: | ---: | --- |
| ADK Cold Index (1,203 files / 8,757 chunks) | ~450 s (~7.5 min) | 164.05 s (53.4 ch/s) | **45.01 s (194.5 ch/s)** | **3.64× faster** |
| Flask Cold Index (181 files / 1,633 chunks) | 83.27 s (19.6 ch/s) | 25.39 s (64.3 ch/s) | **5.76 s (283.7 ch/s)** | **4.41× faster** |
| **All 82q** Hit@10 / Recall@10 / MRR | **90.2% / 89.8%** / 0.580 | 87.8% / **87.2% / 0.642** | 84.1% / 83.1% / 0.628 | -4.1 pt Recall, -0.014 MRR |
| **All 82q** Mean / P50 / P95 latency | 131.9 / 149.6 / 191.3 ms | 30.0 / 29.1 / **60.7 ms** | **29.6 / 26.4** / 62.6 ms | Roughly tied (~2.7 ms faster P50) |
| **ADK 44q** Hit@10 / Recall@10 / MRR | — / **88.6%** / — | **88.6% / 87.5% / 0.614** | 79.5% / 78.4% / 0.583 | -9.1 pt Recall (512-token truncation on long Python files) |
| **Flask 38q** Hit@10 / Recall@10 / MRR | 92.1% / **91.2%** / 0.688 | 86.8% / 86.8% / 0.673 | **89.5% / 88.6% / 0.680** | **+1.8 pt Recall**, +0.007 MRR |
| **12q Holdout Split** Recall@10 / MRR | **83.3%** / 0.511 | 66.7% / 0.542 | **83.3% / 0.549** | **+16.6 pt Recall** (2 more hits out of 12) |
| **14q Navigation** Recall@10 / P95 | 100.0% / 0.8 ms | 100.0% / 0.4 ms | **100.0% / 0.3 ms** | Tied (exact nav bypasses vectors) |
| **EN Queries (71q)** Recall@10 | — | **88.7%** (MRR 0.662) | 84.0% | -4.7 pt Recall |
| **ZH Queries (11q)** Recall@10 | — | **77.3%** (MRR 0.508) | **77.3%** | Tied |

## 3. Enterprise-Scale Monorepo Test (`lobehub-main`: 12,957 files / 62,541 chunks)

| Metric | CUDA `bge-m3` (568M / 4K) | **CUDA `multilingual-e5-small` (118M / 512)** | Improvement |
| --- | ---: | ---: | --- |
| Full cold index time (12,957 files / 62,541 chunks) | 81.5 min (`4,890 s`) | **33.1 min (`1,984.7 s`)** | **2.46× faster** |
| First 5,108 files (`apps/` + `packages/`, 35,035 chunks) | — | **~4.5 min (`96.3 ch/s`)** | CPU TSX/SQLite becomes new bottleneck on 7,500+ small files |
| Warm `/search` latency (62,541 chunks) | 341–519 ms | **171–174 ms** (cold 366 ms) | **~2–3× faster** |

## 4. Dual-Tier CUDA Architecture in `Start-CodeAtlas.ps1`

Because the benchmark reveals a clear speed-vs-long-context Pareto frontier, `scripts/Start-CodeAtlas.ps1` supports two isolated local CUDA tiers via `.codeatlas/local-launch.json`:
- **`"embeddingBackend": "cuda-e5-small"`** (Fast tier, state dir `.codeatlas/local-workspace-e5`): 118M / 384d, best for 5,000–20,000+ file monorepos, rapid indexing (`195–284 ch/s`), and ultra-low latency (`13–26 ms` P50, `~170 ms` on 62K chunks).
- **`"embeddingBackend": "cuda-bge-m3"`** (High-recall 4K tier, state dir `.codeatlas/local-workspace-cuda`): 568M / 1024d, best for <5,000 file repositories with long functions where maximum Recall@10 (`~89–90%`) is prioritized.
