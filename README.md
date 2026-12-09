# custom-encoder-reranker

An independent, open-source reference implementation of a two-stage neural document reranking pipeline for RAG—featuring BM25 4:1 hard-negative mining, PyTorch mixed-precision fine-tuning on `BAAI/bge-reranker-base`, leak-free `NDCG@5`/`MRR@5` evaluation, dynamic INT8 ONNX quantization, automated `pytest` verification, and a PyTorch-free FastAPI serving layer.

> **Note:** Built cleanly from scratch on the public **BeIR/FiQA-2018** financial Q&A benchmark to demonstrate production RAG reranking patterns without exposing any proprietary code or data.

---

## Pipeline Architecture

1. **Offline Hard-Negative Mining (`src/data_prep.py`):** Retrieves Top-50 BM25 candidates per query over 57,600 FiQA passages, samples 4 hard negatives per positive, and splits train/validation strictly by `query_id` (`GroupShuffleSplit`) to prevent query leakage.
2. **Mixed-Precision Fine-Tuning (`src/train.py`):** Fine-tunes `BAAI/bge-reranker-base` (12-layer Cross-Encoder, 278M parameters) using dynamic batch padding, `AdamW (lr=2e-5)`, `BCEWithLogitsLoss(pos_weight=4.0)`, `torch.amp.autocast` (FP16), `GradScaler`, and gradient clipping (`max_norm=1.0`).
3. **INT8 Export & Serving (`src/export_onnx.py`, `serving/app.py`):** Exports with dynamic `batch_size`/`seq_len` axes, applies dynamic INT8 quantization (`QUInt8`), validates Spearman rank parity against PyTorch, and serves `/rerank` via FastAPI + ONNX Runtime + NumPy (zero PyTorch runtime dependency).

---

## Measured Benchmarks (BeIR/FiQA-2018 Validation Split)

### 1. Offline Ranking Quality (Full Validation Split, 1,500-Query Subset)

| Stage | Train Loss | Val `NDCG@5` | Val `MRR@5` | Gain vs. Zero-Shot (`NDCG@5`) |
| :--- | :---: | :---: | :---: | :---: |
| Zero-Shot `BAAI/bge-reranker-base` | — | `0.6491` | `0.7297` | Baseline |
| Fine-Tuned — Epoch 1 | `0.8614` | `0.8500` | `0.9070` | `+0.2009` |
| **Fine-Tuned — Epoch 2 (Best)** | **`0.4784`** | **`0.8600`** | **`0.9114`** | **`+0.2109`** |

### 2. Model Compression, Parity & 50-Chunk Batch Latency (`max_length=256`)

| Variant & Hardware | Disk Size | 50-Query Slice `NDCG@5` | Spearman Parity vs. PyTorch | p50 Latency (50 chunks) | p95 Latency (50 chunks) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP16** (Colab NVIDIA T4 GPU) | `1,060.9 MB` | `0.8032` | `1.0000` | `144.82 ms` | `145.14 ms` |
| **ONNX Runtime INT8** (Colab 2-vCPU) | **`266.0 MB` (3.99x smaller)** | `0.7879` (`MRR@5: 0.8340`) | **`0.9728`** | `27,218.26 ms` | `27,524.43 ms` |

**Latency & Compression Analysis:**
* **Compression vs. Quality:** Dynamic INT8 quantization reduced artifact size by **74.9%** (`1,060.9 MB` -> `266.0 MB`) while preserving **0.9728 Spearman rank correlation** and limiting `NDCG@5` delta to `-0.0153` on the 50-query parity slice.
* **Hardware Bottleneck:** Running a 278M-parameter 12-layer Transformer over 50 concatenated query-passage pairs (`max_length=256`) is compute-bound on Colab's 2-vCPU VM (`~27.2s`), whereas T4 GPU FP16 sustains **`144.8 ms` p50 with near-zero tail jitter (`145.1 ms` p95)**. For sub-50ms production CPU serving, next steps are distilling to a 6-layer encoder (e.g., MiniLM), capping Stage-1 fan-in to Top-20 chunks, or deploying on AVX-512 VNNI CPUs / TensorRT FP16.

---

## Verification (`pytest`)

```text
tests/test_pipeline.py::test_group_split_prevents_query_leakage PASSED            [ 25%]
tests/test_pipeline.py::test_weighted_bce_loss_is_finite_and_differentiable PASSED [ 50%]
tests/test_pipeline.py::test_detach_cpu_numpy_bridge_does_not_throw PASSED        [ 75%]
tests/test_pipeline.py::test_ndcg_and_mrr_perfect_ranking PASSED                  [100%]
============================== 4 passed in 12.09s ==============================
```

---

## Quickstart

```bash
# 1. Install training & evaluation dependencies
pip install -r requirements-train.txt

# 2. Prepare FiQA dataset with 4:1 BM25 hard negatives & leak-free split
python -m src.data_prep --config configs/train_config.yaml

# 3. Fine-tune Cross-Encoder & evaluate NDCG@5 / MRR@5
python -m src.train --config configs/train_config.yaml

# 4. Export FP32 -> INT8 ONNX, verify parity & benchmark latency
python -m src.export_onnx --config configs/train_config.yaml

# 5. Run verification suite
python -m pytest -v

# 6. Start PyTorch-free FastAPI serving service
uvicorn serving.app:app --host 0.0.0.0 --port 8000
```