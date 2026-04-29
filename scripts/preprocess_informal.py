#!/usr/bin/env python3
"""Preprocess informal corpora (IGC-Social, ISLC, Samrómur) for Stage 4 finetuning."""

import argparse
import sys
from pathlib import Path

import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from is_futo_llm.data_utils import iter_all_informal_texts
from is_futo_llm.tokenizer import load_tokenizer


def main():
    parser = argparse.ArgumentParser(description="Preprocess informal data for Stage 4")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--tokenizer", type=str, default="data/processed/tokenizer.model")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--seq-length", type=int, default=512)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sp = load_tokenizer(args.tokenizer)
    eos_id = sp.eos_id()

    print("Tokenizing informal corpora...")
    all_ids = []
    doc_count = 0
    for text in tqdm(iter_all_informal_texts(args.data_dir), desc="Documents"):
        ids = sp.encode(text, out_type=int)
        all_ids.extend(ids)
        all_ids.append(eos_id)
        doc_count += 1

    print(f"Tokenized {doc_count} documents → {len(all_ids)} tokens")

    n_tokens = len(all_ids)
    n_seqs = n_tokens // args.seq_length
    trimmed = n_seqs * args.seq_length
    data = torch.tensor(all_ids[:trimmed], dtype=torch.int32)
    print(f"Chunked into {n_seqs} sequences of length {args.seq_length}")

    output_path = args.output_dir / "informal_train.pt"
    torch.save(data, output_path)
    print(f"Saved → {output_path}")


if __name__ == "__main__":
    main()
