# CUDA FP16 BGE-M3 Embedding Service + Cross-File Batching Benchmark

Hardware: Intel Core i7-13700H, 16 GB RAM, NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM). Repository snapshot: `pallets/flask@2c1b30d0503c` (181 files, 1,633 chunks). Local embedding server: `integrations/bge_m3/serve.py` (`BAAI/bge-m3@694b61558aea4ae2512ed8d0e189d5cf8adc2259`, PyTorch 2.5.1+cu121, FP16 + SDPA, length-sorted dynamic token-budget batching `batch_tokens=8192`, `max_length=4096`).

## Why Ollama capped indexing throughput

Adding cross-file batching (`embedding_batch_size=64`, `embedding_max_batch_chars=32000`) and transactional `Storage.replace_files` cut embedding HTTP calls and SQLite commits on Flask by **3.5x** (`191 -> 54`), yet local Ollama `bge-m3` remained flat at `83.27 s -> 85.51 s` (`~19.5 chunks/s`), proving the bottleneck was Ollama's `llama.cpp` sequential/padded embedding execution rather than Python or SQLite.

Switching the embedding backend to `integrations/bge_m3/serve.py` (CUDA FP16 + SDPA + length-sorted batching) removed that ceiling for both offline indexing and online search.

## Controlled comparison on Flask (181 files / 1,633 chunks / 38 questions)

| Metric | Ollama `bge-m3` (per-file) | Ollama `bge-m3` (cross-file 64) | **CUDA FP16 `bge-m3` (cross-file 64)** | Improvement vs Ollama |
| --- | ---: | ---: | ---: | ---: |
| Embed HTTP calls & DB commits | 191 | 54 | **54** | **3.5x fewer** |
| Cold full indexing time | 83.27 s | 85.51 s | **22.49 s** | **3.70x faster** |
| Indexing throughput | 19.6 chunks/s | 19.1 chunks/s | **72.6 chunks/s** | **3.70x higher** |
| 38-question search Mean (3 repeats) | 124.4 ms | — | **17.4 ms** | **7.1x faster** |
| 38-question search P50 (3 repeats) | 139.2 ms | — | **17.5 ms** | **8.0x faster** |
| 38-question search P95 (3 repeats) | 202.4 ms | — | **36.2 ms** | **5.6x faster** |
| `flask-lexical-holdout-5` `embedding_ms` | ~115 ms | — | **13.0 ms** | **~8.8x faster** |
| `flask-lexical-holdout-5` `total_ms` | 142.48 ms | — | **29.39 ms** | **4.85x faster** |
| 38-question Recall@10 / MRR\* | 91.2% / 0.688 | — | **89.5% / 0.676** | -1.7 pt (34/38) |
| Total GPU VRAM (incl. Windows) | ~2.8 GiB | ~2.8 GiB | **3.37 GiB / 8.0 GiB** | No Ollama needed |

\* Note: Ollama `bge-m3` and upstream HuggingFace safetensors `BAAI/bge-m3` differ slightly in tokenization and truncation boundaries (`l4096`), causing a small delta on 1–2 edge queries; verify recall per dataset before replacing benchmark baselines.

## Live Web end-to-end check (`Start-CodeAtlas.ps1` with `cuda-bge-m3` + cloud `glm-5.3-flashx`)

- Flask cold Web index (`POST /repositories`): **22.96 s** (181 files, 1,633 chunks)
- `POST /search`: **43.7 ms** (HTTP round-trip, Rank 1 = `src/flask/json/provider.py`)
- `POST /ask/stream` (`flask-lexical-holdout-5`): `retrieval_ms = 34.93 ms`, `first_token_ms = 6.15 s`, `total_ms = 8.76 s`, `grounded = True`
- Local Ollama is not started at all when both `embeddingBackend: "cuda-bge-m3"` and cloud `chatProvider: "openai"` are active.

## Launcher configuration (`.codeatlas/local-launch.json`, gitignored)

```json
{
  "webPort": 8010,
  "embeddingBackend": "cuda-bge-m3",
  "gpuPython": "D:\\anaconda\\envs\\python312\\python.exe",
  "bgeModelDir": "D:\\llm\\hf_cache\\bge-m3-pinned",
  "embeddingPort": 8765,
  "chatProvider": "openai",
  "chatBaseUrl": "https://open.bigmodel.cn/api/paas/v4",
  "chatModel": "glm-5.3-flashx",
  "chatApiKey": "<your-api-key>"
}
```
