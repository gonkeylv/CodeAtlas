# Local BGE-M3 Retrieval + Cloud LLM (BigModel) Comparison

On an 8 GB VRAM single-GPU laptop (RTX 4060 Laptop), co-hosting local Ollama `bge-m3` (~1.60 GiB) and `qwen2.5:7b-instruct` (~5.35 GiB) alongside Windows desktop VRAM (~1.15 GiB) triggers ~17 s model swaps on alternating `/ask/stream` calls. Offloading chat generation to an OpenAI-compatible cloud LLM keeps `bge-m3` permanently resident on GPU (zero swap, ~70–150 ms retrieval) while streaming answers over HTTPS.

## Controlled 12-question fixed-evidence comparison

Same 12 ADK + Flask regression questions (`adk-lexical-holdout-1..6`, `flask-lexical-holdout-1..6`), identical retrieved context chunks (`top_k=8`, local BGE-M3 retrieval median `74.0 ms`), evaluated through `RepositoryAnswerer.stream_from_hits` with mandatory `audit_citations`:

| Chat Model & Prompt Style | Quota / Cost Tier | Citation Grounded (12 q) | TTFT Median | Total Median | Total Mean | Single-GPU Model Swap |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Local `qwen2.5:7b-instruct` (`baseline`, warm only) | Local (5.35 GiB VRAM) | 11/12 (91.7%) | 0.95 s | 6.60 s | 6.99 s | Yes (~17 s/turn on 8 GB GPU) |
| Cloud `glm-4-flash` (`baseline`) | Permanently free | 9/12 (75.0%) | 2.17 s | 17.00 s | 15.44 s | **None** |
| Cloud `glm-4-flash-250414` (`baseline`) | Permanently free | 11/12 (91.7%) | 1.19 s | 11.08 s | 10.83 s | **None** |
| Cloud `glm-4-flash-250414` (`compact`, 8K ctx / 512 tok) | Permanently free | 11/12 (91.7%) | 1.18 s | 6.78 s | 6.91 s | **None** |
| **Cloud `glm-5.3-flashx` (`baseline`)** | **Free resource pack** | **12/12 (100.0%)** | 5.08 s | **8.36 s** | **8.23 s** | **None** |

## Qualitative findings on tricky branch & missing-evidence cases

1. **`glm-5.3-flashx` (`baseline`)** achieved **12/12 (100%)** verified citations and the highest code-reasoning fidelity:
   - Correctly parsed negated branches on `flask-lexical-holdout-5` (`(self.compact is None and self._app.debug) or self.compact is False` -> `indent=2`, else `separators=(",", ":")`).
   - Correctly stated exact callback + signal ordering on `flask-lexical-holdout-4` (`request_tearing_down.send` fires after both blueprint and app teardown loops complete).
   - Explicitly reported missing dispatch excerpts on `flask-lexical-holdout-1` instead of conflating `_find_error_handler` with handler invocation.
2. **`glm-4-flash-250414`** is a strong permanently free fallback (`baseline` passed both `adk-lexical-holdout-6` and `flask-lexical-holdout-5`, though it occasionally misread teardown signal ordering on `flask-lexical-holdout-4`; `compact` was faster at 6.78 s median but inverted `compact is False` on `flask-lexical-holdout-5`).

## Launcher configuration (Local BGE-M3 + Cloud LLM)

`scripts/Start-CodeAtlas.ps1` keeps `bge-m3` resident in local Ollama (`OLLAMA_KEEP_ALIVE=10m`) and routes chat to a cloud OpenAI-compatible endpoint whenever `.codeatlas/local-launch.json` (gitignored) or environment variables (`BIGMODEL_API_KEY` / `CODEATLAS_CHAT_API_KEY`) configure it:

```json
{
  "models": "D:\\llm\\models",
  "chatProvider": "openai",
  "chatBaseUrl": "https://open.bigmodel.cn/api/paas/v4",
  "chatModel": "glm-5.3-flashx",
  "chatApiKey": "<your-api-key>",
  "ollamaKeepAlive": "10m"
}
```

To switch to the permanently free non-thinking model at any time, change `"chatModel"` to `"glm-4-flash-250414"` and restart `scripts/Start-CodeAtlas.ps1`.
