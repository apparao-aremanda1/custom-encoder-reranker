import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit

from src.train import compute_ranking_metrics


def test_group_split_prevents_query_leakage():
    df = pd.DataFrame({
        "query_id": [f"q{i // 5}" for i in range(50)],
        "label": [1.0 if i % 5 == 0 else 0.0 for i in range(50)],
    })
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, val_idx = next(gss.split(df, df["label"], groups=df["query_id"]))
    assert set(df.iloc[train_idx]["query_id"]).isdisjoint(set(df.iloc[val_idx]["query_id"]))


def test_weighted_bce_loss_is_finite_and_differentiable():
    logits = torch.tensor([2.5, -1.2, 0.3, -3.0], requires_grad=True)
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([4.0]))

    loss = criterion(logits, labels)
    loss.backward()

    assert torch.isfinite(loss)
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_detach_cpu_numpy_bridge_does_not_throw():
    logits = torch.tensor([1.2, -0.5, 0.8], requires_grad=True)
    arr = torch.sigmoid(logits).detach().cpu().numpy()
    assert isinstance(arr, np.ndarray)
    assert np.all((arr >= 0.0) & (arr <= 1.0))


def test_ndcg_and_mrr_perfect_ranking():
    qids = ["q1", "q1", "q1", "q2", "q2", "q2"]
    labels = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    scores = np.array([0.95, 0.20, 0.10, 0.15, 0.90, 0.05])
    metrics = compute_ranking_metrics(qids, labels, scores, k=5)
    assert metrics["ndcg_at_5"] == 1.0
    assert metrics["mrr_at_5"] == 1.0
