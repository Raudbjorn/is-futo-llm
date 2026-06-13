#!/usr/bin/env python3
"""Tokenize IGC2024 corpora and chunk into fixed-length sequences for pretraining."""

import argparse
import sys
from pathlib import Path

import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from is_futo_llm.data_utils import iter_all_pretrain_texts
from is_futo_llm.tokenizer import load_tokenizer


def main():
    parser = argparse.ArgumentParser(description="Preprocess data for pretraining")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--tokenizer", type=str, default="data/processed/tokenizer.model")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--seq-length", type=int, default=512)
    parser.add_argument("--val-split", type=float, default=0.005)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sp = load_tokenizer(args.tokenizer)
    eos_id = sp.eos_id()

    print("Tokenizing pretrain corpus...")
    all_ids = []
    doc_count = 0
    for text in tqdm(iter_all_pretrain_texts(args.data_dir), desc="Documents"):
        ids = sp.encode(text, out_type=int)
        all_ids.extend(ids)
        all_ids.append(eos_id)
        doc_count += 1

    print(f"Tokenized {doc_count} documents → {len(all_ids)} tokens")

    # Chunk into seq_length sequences
    n_tokens = len(all_ids)
    n_seqs = n_tokens // args.seq_length
    trimmed = n_seqs * args.seq_length
    data = torch.tensor(all_ids[:trimmed], dtype=torch.int32)
    print(f"Chunked into {n_seqs} sequences of length {args.seq_length}")

    # Split train/val
    n_val = max(1, int(n_seqs * args.val_split))
    n_train = n_seqs - n_val
    train_data = data[: n_train * args.seq_length]
    val_data = data[n_train * args.seq_length :]

    train_path = args.output_dir / "pretrain_train.pt"
    val_path = args.output_dir / "pretrain_val.pt"
    torch.save(train_data, train_path)
    torch.save(val_data, val_path)
    print(f"Saved train ({n_train} seqs) → {train_path}")
    print(f"Saved val ({n_val} seqs) → {val_path}")


if __name__ == "__main__":
    main()
