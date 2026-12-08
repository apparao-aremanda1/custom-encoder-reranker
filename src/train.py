import argparse
import json
import os
import random
import yaml
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ndcg_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.dataset import RerankDataset, build_collate_fn


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_ranking_metrics(query_ids: list[str], labels: np.ndarray, probs: np.ndarray, k: int = 5) -> dict[str, float]:
    df = pd.DataFrame({"query_id": query_ids, "label": labels, "score": probs})
    ndcgs, mrrs = [], []

    for _, group in df.groupby("query_id"):
        y_true = group["label"].to_numpy()
        y_score = group["score"].to_numpy()
        if len(y_true) < 2 or y_true.sum() == 0:
            continue

        ndcgs.append(float(ndcg_score([y_true], [y_score], k=k)))

        order = np.argsort(y_score)[::-1][:k]
        ranked_labels = y_true[order]
        hits = np.where(ranked_labels > 0)[0]
        mrrs.append(1.0 / (hits[0] + 1) if len(hits) > 0 else 0.0)

    return {"ndcg_at_5": float(np.mean(ndcgs)), "mrr_at_5": float(np.mean(mrrs))}


def evaluate(model, loader, device: torch.device) -> dict[str, float]:
    model.eval()
    all_qids, all_labels, all_probs = [], [], []

    with torch.inference_mode():
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.squeeze(-1)
            # Safe bridge: detach from autograd -> move to CPU -> convert to NumPy
            probs_np = torch.sigmoid(logits).detach().cpu().numpy()

            all_qids.extend(batch["query_ids"])
            all_labels.append(batch["labels"].numpy())
            all_probs.append(probs_np)

    return compute_ranking_metrics(all_qids, np.concatenate(all_labels), np.concatenate(all_probs), k=5)


def train(config_path: str) -> None:
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    os.makedirs(cfg["artifact_dir"], exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    train_df = pd.read_parquet(os.path.join(cfg["data_dir"], "train.parquet"))
    val_df = pd.read_parquet(os.path.join(cfg["data_dir"], "val.parquet"))

    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
    collate_fn = build_collate_fn(tokenizer, max_length=cfg["max_length"])

    train_loader = DataLoader(
        RerankDataset(train_df),
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=2,
        pin_memory=use_amp,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        RerankDataset(val_df),
        batch_size=cfg["batch_size"] * 2,
        shuffle=False,
        num_workers=2,
        pin_memory=use_amp,
        collate_fn=collate_fn,
    )

    # CRITICAL ORDER: Move model to device FIRST, then initialize AdamW on GPU leaf params
    model = AutoModelForSequenceClassification.from_pretrained(cfg["base_model"], num_labels=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])

    total_steps = len(train_loader) * cfg["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * cfg["warmup_ratio"]), num_training_steps=total_steps
    )
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([cfg["pos_weight"]], device=device))
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    # Record zero-shot baseline before any gradient updates
    baseline_metrics = evaluate(model, val_loader, device)
    print(f"Zero-Shot Baseline -> NDCG@5: {baseline_metrics['ndcg_at_5']:.4f}, MRR@5: {baseline_metrics['mrr_at_5']:.4f}")

    best_ndcg = -1.0
    history = {"zero_shot": baseline_metrics, "epochs": []}
    best_dir = os.path.join(cfg["artifact_dir"], "best_model")

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.squeeze(-1)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        val_metrics = evaluate(model, val_loader, device)
        print(f"Epoch {epoch} | Train Loss: {avg_loss:.4f} | Val NDCG@5: {val_metrics['ndcg_at_5']:.4f} | MRR@5: {val_metrics['mrr_at_5']:.4f}")

        history["epochs"].append({"epoch": epoch, "train_loss": avg_loss, **val_metrics})

        if val_metrics["ndcg_at_5"] > best_ndcg:
            best_ndcg = val_metrics["ndcg_at_5"]
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)

    with open(os.path.join(cfg["artifact_dir"], "metrics.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"Best model saved to {best_dir} (NDCG@5={best_ndcg:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_config.yaml")
    args = parser.parse_args()
    train(args.config)
