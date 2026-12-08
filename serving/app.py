import os
import time
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

MODEL_DIR = os.getenv("TOKENIZER_DIR", "artifacts/best_model")
ONNX_PATH = os.getenv("ONNX_MODEL_PATH", "artifacts/reranker_int8.onnx")
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "256"))

app = FastAPI(title="custom-encoder-reranker", version="1.0.0")

tokenizer = None
session = None


class RerankRequest(BaseModel):
    query: str = Field(..., min_length=1)
    chunks: list[str] = Field(..., min_length=1, max_length=100)
    top_k: int = Field(default=5, ge=1, le=50)


class RankedChunk(BaseModel):
    index: int
    score: float
    text: str


class RerankResponse(BaseModel):
    results: list[RankedChunk]
    latency_ms: float


@app.on_event("startup")
def load_runtime() -> None:
    global tokenizer, session
    if os.path.exists(ONNX_PATH) and os.path.exists(MODEL_DIR):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = os.cpu_count() or 4
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        session = ort.InferenceSession(ONNX_PATH, sess_options=opts, providers=["CPUExecutionProvider"])


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ready" if session is not None else "model_not_loaded"}


@app.post("/rerank", response_model=RerankResponse)
def rerank(req: RerankRequest) -> RerankResponse:
    if session is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="ONNX model not loaded.")

    t0 = time.perf_counter()
    enc = tokenizer(
        [req.query] * len(req.chunks),
        req.chunks,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="np",
    )
    logits = session.run(
        None,
        {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)},
    )[0]
    probs = 1.0 / (1.0 + np.exp(-logits))

    k = min(req.top_k, len(req.chunks))
    top_idx = np.argsort(probs)[::-1][:k]

    results = [RankedChunk(index=int(i), score=round(float(probs[i]), 5), text=req.chunks[int(i)]) for i in top_idx]
    return RerankResponse(results=results, latency_ms=round((time.perf_counter() - t0) * 1000, 2))
