# custom-encoder-reranker

An independent, open-source reference implementation of a two-stage neural document reranking microservice—featuring custom BM25 hard-negative mining, domain-adapted Cross-Encoder fine-tuning on `BAAI/bge-reranker-base`, leak-free `NDCG@5` evaluation, and INT8 ONNX Runtime serving via FastAPI (zero PyTorch in production).

> **Note:** Built cleanly from scratch on the public **BeIR/FiQA-2018** financial Q&A benchmark to demonstrate production RAG reranking patterns without exposing any proprietary code or data.

## Architecture
1. **Stage 1 (Offline Mining):** BM25 retrieves Top-50 passages per query; 4 hard negatives are sampled per positive and split strictly by `query_id` (`GroupShuffleSplit`).
2. **Stage 2 (PyTorch Fine-Tuning):** `BAAI/bge-reranker-base` (12-layer encoder, 278M params) fine-tuned with `AdamW (lr=2e-5)`, `BCEWithLogitsLoss(pos_weight=4.0)`, dynamic batch padding, `torch.amp.autocast`, and gradient clipping.
3. **Stage 3 (INT8 ONNX Serving):** Exported with dynamic `batch_size`/`seq_len` axes, quantized to INT8, verified for Spearman rank parity vs. PyTorch, and served via FastAPI + NumPy.

## Measured Benchmarks (FiQA-2018 Validation Split)
*(Replace placeholders below with your actual `artifacts/metrics.json` & `artifacts/onnx_benchmark.json` output)*

| Variant | Runtime | Disk Size | Val `NDCG@5` | Val `MRR@5` | p95 Latency (50 chunks) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Zero-Shot `bge-reranker-base` | PyTorch FP32 | ~1,100 MB | `0.xxxx` | `0.xxxx` | `xxx ms` |
| **Fine-Tuned Reranker** | PyTorch FP32 | ~1,100 MB | `0.xxxx` | `0.xxxx` | `xxx ms` |
| **Production Quantized** | ONNX INT8 | `~280 MB` | `0.xxxx` | `0.xxxx` | `xx ms` |

## Quickstart
```bash
pip install -r requirements-train.txt
python -m src.data_prep --config configs/train_config.yaml
python -m src.train --config configs/train_config.yaml
python -m src.export_onnx --config configs/train_config.yaml
pytest -v
uvicorn serving.app:app --host 0.0.0.0 --port 8000
