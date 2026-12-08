import argparse
import os
import re
import yaml
import numpy as np
import pandas as pd
from datasets import load_dataset
from rank_bm25 import BM25Okapi
from sklearn.model_selection import GroupShuffleSplit


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def simple_tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def prepare_data(config_path: str) -> None:
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    rng = np.random.default_rng(cfg["seed"])
    os.makedirs(cfg["data_dir"], exist_ok=True)

    print("Loading BeIR/fiqa corpus, queries, and qrels...")
    corpus_ds = load_dataset("BeIR/fiqa", "corpus")["corpus"]
    queries_ds = load_dataset("BeIR/fiqa", "queries")["queries"]
    qrels_ds = load_dataset("BeIR/fiqa-qrels")["train"]

    corpus_ids, corpus_texts = [], []
    corpus_map = {}
    for row in corpus_ds:
        cid = str(row["_id"])
        txt = clean_text(f"{row.get('title', '')} {row['text']}")
        if txt:
            corpus_ids.append(cid)
            corpus_texts.append(txt)
            corpus_map[cid] = txt

    query_map = {str(r["_id"]): clean_text(r["text"]) for r in queries_ds if clean_text(r["text"])}

    # Group positive corpus IDs per query
    pos_by_query: dict[str, set[str]] = {}
    for row in qrels_ds:
        if int(row["score"]) > 0:
            qid, cid = str(row["query-id"]), str(row["corpus-id"])
            if qid in query_map and cid in corpus_map:
                pos_by_query.setdefault(qid, set()).add(cid)

    all_qids = sorted(pos_by_query.keys())
    if cfg.get("max_queries"):
        all_qids = all_qids[: cfg["max_queries"]]

    print(f"Building BM25 index over {len(corpus_texts)} passages...")
    bm25 = BM25Okapi([simple_tokenize(t) for t in corpus_texts])

    records = []
    n_neg = cfg["negatives_per_positive"]
    for qid in all_qids:
        q_text = query_map[qid]
        pos_cids = pos_by_query[qid]

        # Retrieve top-50 BM25 candidates to mine hard negatives
        scores = bm25.get_scores(simple_tokenize(q_text))
        top_50_idx = np.argpartition(scores, -50)[-50:]
        top_50_idx = top_50_idx[np.argsort(scores[top_50_idx])[::-1]]

        hard_neg_cids = [corpus_ids[i] for i in top_50_idx if corpus_ids[i] not in pos_cids]

        for pos_cid in pos_cids:
            records.append({"query_id": qid, "chunk_id": pos_cid, "query": q_text, "chunk": corpus_map[pos_cid], "label": 1.0})

        needed_negs = min(len(hard_neg_cids), len(pos_cids) * n_neg)
        chosen_negs = rng.choice(hard_neg_cids, size=needed_negs, replace=False) if needed_negs > 0 else []
        for neg_cid in chosen_negs:
            records.append({"query_id": qid, "chunk_id": str(neg_cid), "query": q_text, "chunk": corpus_map[str(neg_cid)], "label": 0.0})

    df = pd.DataFrame(records).drop_duplicates(subset=["query_id", "chunk_id"]).reset_index(drop=True)

    # Leak-free split strictly grouped by query_id
    gss = GroupShuffleSplit(n_splits=1, test_size=cfg["val_size"], random_state=cfg["seed"])
    train_idx, val_idx = next(gss.split(df, df["label"], groups=df["query_id"]))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    assert set(train_df["query_id"]).isdisjoint(set(val_df["query_id"])), "Query leakage detected!"

    train_df.to_parquet(os.path.join(cfg["data_dir"], "train.parquet"), index=False)
    val_df.to_parquet(os.path.join(cfg["data_dir"], "val.parquet"), index=False)
    print(f"Saved train ({len(train_df)} rows) & val ({len(val_df)} rows). Pos rate: {df['label'].mean():.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_config.yaml")
    args = parser.parse_args()
    prepare_data(args.config)
