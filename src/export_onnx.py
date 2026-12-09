import argparse
import json
import os
import time
import yaml
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from scipy.stats import spearmanr
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.train import compute_ranking_metrics


class LogitsWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits.squeeze(-1)


def export_and_benchmark(config_path: str) -> None:
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    art_dir = cfg["artifact_dir"]
    model_dir = os.path.join(art_dir, "best_model")
    fp32_path = os.path.join(art_dir, "reranker_fp32.onnx")
    int8_path = os.path.join(art_dir, "reranker_int8.onnx")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    pt_model = AutoModelForSequenceClassification.from_pretrained(model_dir).cpu().eval()
    wrapped = LogitsWrapper(pt_model).eval()

    dummy = tokenizer(["sample query"] * 2, ["sample document"] * 2, padding=True, return_tensors="pt")

    print("Exporting PyTorch checkpoint to FP32 ONNX with dynamic axes...")
    torch.onnx.export(
        wrapped,
        (dummy["input_ids"], dummy["attention_mask"]),
        fp32_path,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size"},
        },
        opset_version=17,
        dynamo=False,
    )

    print("Applying dynamic INT8 quantization...")
    quantize_dynamic(model_input=fp32_path, model_output=int8_path, weight_type=QuantType.QUInt8)

    # Evaluate ONNX INT8 parity & NDCG@5 on validation set
    val_df = pd.read_parquet(os.path.join(cfg["data_dir"], "val.parquet"))
    sess = ort.InferenceSession(int8_path, providers=["CPUExecutionProvider"])

    pt_scores, onnx_scores = [], []
    bs = 64
    for i in range(0, len(val_df), bs):
        sub = val_df.iloc[i : i + bs]
        enc_pt = tokenizer(sub["query"].tolist(), sub["chunk"].tolist(), padding=True, truncation=True, max_length=cfg["max_length"], return_tensors="pt")
        with torch.inference_mode():
            pt_logits = wrapped(enc_pt["input_ids"], enc_pt["attention_mask"]).numpy()
        onnx_logits = sess.run(None, {"input_ids": enc_pt["input_ids"].numpy(), "attention_mask": enc_pt["attention_mask"].numpy()})[0]
        pt_scores.append(pt_logits)
        onnx_scores.append(onnx_logits)

    pt_all, onnx_all = np.concatenate(pt_scores), np.concatenate(onnx_scores)
    corr = float(spearmanr(pt_all, onnx_all).statistic)
    onnx_metrics = compute_ranking_metrics(val_df["query_id"].tolist(), val_df["label"].to_numpy(), 1 / (1 + np.exp(-onnx_all)), k=5)

    # Benchmark p50 / p95 latency on 50-candidate batches
    bench_enc = tokenizer(["what is capital gains tax?"] * 50, val_df["chunk"].iloc[:50].tolist(), padding=True, truncation=True, max_length=cfg["max_length"], return_tensors="np")
    ort_inputs = {"input_ids": bench_enc["input_ids"].astype(np.int64), "attention_mask": bench_enc["attention_mask"].astype(np.int64)}

    for _ in range(5):  # Warmup
        sess.run(None, ort_inputs)

    latencies_ms = []
    for _ in range(50):
        t0 = time.perf_counter()
        sess.run(None, ort_inputs)
        latencies_ms.append((time.perf_counter() - t0) * 1000)

    report = {
        "fp32_size_mb": round(os.path.getsize(fp32_path) / (1024 * 1024), 1),
        "int8_size_mb": round(os.path.getsize(int8_path) / (1024 * 1024), 1),
        "spearman_parity_vs_pytorch": round(corr, 4),
        "onnx_int8_ndcg_at_5": round(onnx_metrics["ndcg_at_5"], 4),
        "onnx_int8_mrr_at_5": round(onnx_metrics["mrr_at_5"], 4),
        "p50_latency_ms_50_chunks": round(float(np.percentile(latencies_ms, 50)), 2),
        "p95_latency_ms_50_chunks": round(float(np.percentile(latencies_ms, 95)), 2),
    }

    with open(os.path.join(art_dir, "onnx_benchmark.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_config.yaml")
    args = parser.parse_args()
    export_and_benchmark(args.config)
