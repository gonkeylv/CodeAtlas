from __future__ import annotations

import argparse
import hashlib
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL = "BAAI/bge-m3"
# The upstream safetensors revision also works with the existing PyTorch 2.5 environment.
REVISION = "694b61558aea4ae2512ed8d0e189d5cf8adc2259"
WEIGHT_SHA256 = "993b2248881724788dcab8c644a91dfd63584b6e5604ff2037cb5541e1e38e7e"
MAX_INPUTS = 128


class EmbeddingRequest(BaseModel):
    model: str
    input: str | list[str]


class BgeM3Encoder:
    def __init__(
        self,
        *,
        cache_dir: Path | None,
        model_dir: Path | None,
        max_length: int,
        batch_tokens: int,
        pooling: str = "cls",
        max_batch_size: int = 32,
        revision: str | None = REVISION,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the BGE-M3 GPU service")
        self.torch = torch
        self.max_length = max_length
        self.batch_tokens = batch_tokens
        self.pooling = pooling
        self.max_batch_size = max_batch_size
        self.lock = Lock()
        source = str(model_dir) if model_dir is not None else MODEL
        load_kwargs = {"cache_dir": cache_dir, "local_files_only": model_dir is not None}
        if model_dir is None and revision is not None:
            load_kwargs["revision"] = revision
        self.tokenizer = AutoTokenizer.from_pretrained(source, **load_kwargs)
        self.model = (
            AutoModel.from_pretrained(
                source,
                **load_kwargs,
                use_safetensors=True,
                torch_dtype=torch.float16,
                attn_implementation="sdpa",
            )
            .to("cuda")
            .eval()
        )

    def embed(self, texts: list[str]) -> tuple[list[list[float]], int]:
        options = {"truncation": True, "max_length": self.max_length}
        encoded = self.tokenizer(texts, **options)
        lengths = [len(ids) for ids in encoded["input_ids"]]
        order = sorted(range(len(texts)), key=lengths.__getitem__)
        output: list[list[float]] = [[] for _ in texts]

        # Sorting within the request reduces padding while preserving response order.
        with self.lock, self.torch.inference_mode():
            start = 0
            while start < len(order):
                end = start + 1
                while (
                    end < len(order)
                    and end - start < self.max_batch_size
                    and lengths[order[end]] * (end - start + 1) <= self.batch_tokens
                ):
                    end += 1
                indices = order[start:end]
                items = [{key: values[i] for key, values in encoded.items()} for i in indices]
                batch = self.tokenizer.pad(items, padding=True, return_tensors="pt").to("cuda")
                hidden = self.model(**batch).last_hidden_state
                if self.pooling == "mean":
                    mask = batch["attention_mask"].unsqueeze(-1).type_as(hidden)
                    pooled = ((hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)).float()
                else:
                    pooled = hidden[:, 0].float()
                vectors = self.torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().tolist()
                for index, vector in zip(indices, vectors, strict=True):
                    output[index] = vector
                start = end
        return output, sum(lengths)


Embed = Callable[[list[str]], tuple[list[list[float]], int]]


def create_app(*, model_id: str, load: Callable[[], Embed]) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.embed = load()
        app.state.embed(["def warmup(): return True"])
        yield

    app = FastAPI(title="CodeAtlas BGE-M3 CUDA embeddings", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ready", "model": model_id}

    @app.post("/v1/embeddings")
    def embeddings(request: EmbeddingRequest) -> dict[str, object]:
        if request.model != model_id:
            raise HTTPException(404, f"Unknown model. Use {model_id}")
        texts = [request.input] if isinstance(request.input, str) else request.input
        if not 1 <= len(texts) <= MAX_INPUTS or any(not text.strip() for text in texts):
            raise HTTPException(422, f"Expected 1 to {MAX_INPUTS} non-empty strings")
        vectors, tokens = app.state.embed(texts)
        return {
            "object": "list",
            "model": model_id,
            "data": [
                {"object": "embedding", "index": index, "embedding": vector}
                for index, vector in enumerate(vectors)
            ],
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve BGE-M3 CUDA embeddings for CodeAtlas")
    model_source = parser.add_mutually_exclusive_group(required=True)
    model_source.add_argument("--cache-dir", type=Path)
    model_source.add_argument("--model-dir", type=Path)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--batch-tokens", type=int, default=8192)
    parser.add_argument("--max-batch-size", type=int, default=32)
    parser.add_argument("--pooling", choices=("cls", "mean"), default="cls")
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 2 <= args.max_length <= 8192:
        parser.error("--max-length must be between 2 and 8192")
    if args.batch_tokens < args.max_length:
        parser.error("--batch-tokens must be at least --max-length")
    if args.cache_dir is not None:
        # Configure the Hub before Transformers imports it.
        import os

        os.environ.setdefault("HF_HOME", str(args.cache_dir.resolve().parent))
    if args.model_dir is not None:
        weights = args.model_dir / "model.safetensors"
        if not weights.is_file():
            parser.error(f"Missing weights at {weights}")
        if args.model_id is None:
            with weights.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != WEIGHT_SHA256:
                    parser.error("Local weights do not match the pinned BGE-M3 revision")

    model_id = args.model_id or f"bge-m3-{REVISION}-l{args.max_length}"

    def load() -> Embed:
        return BgeM3Encoder(
            cache_dir=args.cache_dir,
            model_dir=args.model_dir,
            max_length=args.max_length,
            batch_tokens=args.batch_tokens,
            pooling=args.pooling,
            max_batch_size=args.max_batch_size,
            revision=None if args.model_id else REVISION,
        ).embed

    uvicorn.run(create_app(model_id=model_id, load=load), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
