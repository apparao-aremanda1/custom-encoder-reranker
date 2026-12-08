from typing import Any
import pandas as pd
import torch
from torch.utils.data import Dataset


class RerankDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.query_ids = df["query_id"].tolist()
        self.queries = df["query"].tolist()
        self.chunks = df["chunk"].tolist()
        self.labels = df["label"].astype("float32").tolist()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "query_id": self.query_ids[idx],
            "query": self.queries[idx],
            "chunk": self.chunks[idx],
            "label": self.labels[idx],
        }


def build_collate_fn(tokenizer, max_length: int = 256):
    """Pads dynamically to the longest sequence in each mini-batch rather than fixed 512."""
    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        queries = [item["query"] for item in batch]
        chunks = [item["chunk"] for item in batch]
        encoded = tokenizer(
            queries,
            chunks,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor([item["label"] for item in batch], dtype=torch.float32)
        encoded["query_ids"] = [item["query_id"] for item in batch]
        return encoded

    return collate_fn
