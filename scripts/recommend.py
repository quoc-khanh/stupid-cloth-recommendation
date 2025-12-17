#!/usr/bin/env python3
"""Simple CLI to query recommendations from saved embeddings."""
import os
import argparse
import torch
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--db', type=str, default='artifacts/embedding_db.pt')
    p.add_argument('--query_id', type=str, required=True)
    p.add_argument('--top_k', type=int, default=5)
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.db):
        raise FileNotFoundError(f"Embedding DB not found: {args.db}")
    blob = torch.load(args.db, weights_only=False)
    emb = blob['embeddings'].numpy()
    ids = blob['ids']
    labels = np.array(blob['labels'])

    if args.query_id not in ids:
        raise ValueError(f"Query ID {args.query_id} not in DB")
    qi = ids.index(args.query_id)
    sims = cosine_similarity(emb)[qi]
    top_idx = np.argsort(sims)[::-1]
    top_idx = [i for i in top_idx if i != qi][:args.top_k]

    print(f"Query: {ids[qi]} (label={labels[qi]})")
    for rank, i in enumerate(top_idx, start=1):
        print(f"Rank {rank}: id={ids[i]} label={labels[i]} sim={sims[i]:.4f}")


if __name__ == '__main__':
    main()
