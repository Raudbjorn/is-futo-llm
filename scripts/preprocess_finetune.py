#!/usr/bin/env python3
"""Generate autocorrect training data for Stages 2 and 3."""

import argparse
import math
import random
import sys
from collections import Counter
from pathlib import Path

import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from is_futo_llm.autocorrect_format import (
    format_correction_labels,
    format_correction_pair,
)
from is_futo_llm.data_utils import iter_all_pretrain_texts
from is_futo_llm.keyboard_layout import KeyboardLayout
from is_futo_llm.misspelling import misspell_word
from is_futo_llm.tokenizer import load_tokenizer


def build_word_frequencies(data_dir: Path, max_docs: int = 500_000) -> Counter:
    """Build word frequency counts from the pretrain corpus."""
    freqs = Counter()
    for i, text in enumerate(iter_all_pretrain_texts(data_dir)):
        for word in text.split():
            word = word.strip(".,;:!?\"'()[]{}—–-")
            if len(word) >= 2:
                freqs[word] += 1
        if i >= max_docs:
            break
    return freqs


def generate_stage2_data(
    freqs: Counter,
    keyboard: KeyboardLayout,
    sp,
    num_samples: int = 500_000,
    max_seq_len: int = 64,
) -> tuple[list, list]:
    """Generate Stage 2: individual correction pairs."""
    words = list(freqs.keys())
    weights = [math.log(freqs[w] + 1) for w in words]
    total_weight = sum(weights)
    probs = [w / total_weight for w in weights]

    input_ids_list = []
    labels_list = []

    for _ in tqdm(range(num_samples), desc="Stage 2 pairs"):
        word = random.choices(words, weights=probs, k=1)[0]
        misspelled = misspell_word(word, keyboard)
        if misspelled is None:
            continue

        token_ids = format_correction_pair(misspelled, word, sp)
        if len(token_ids) > max_seq_len:
            continue

        labels = format_correction_labels(token_ids, sp, mask_input=True)

        pad_len = max_seq_len - len(token_ids)
        token_ids_padded = token_ids + [0] * pad_len
        labels_padded = labels + [-100] * pad_len

        input_ids_list.append(token_ids_padded)
        labels_list.append(labels_padded)

    return input_ids_list, labels_list


def generate_stage3_data(
    data_dir: Path,
    keyboard: KeyboardLayout,
    sp,
    num_passages: int = 200_000,
    seq_length: int = 512,
    corruption_rate: float = 0.3,
) -> tuple[list, list]:
    """Generate Stage 3: context passages with inline corrections."""
    input_ids_list = []
    labels_list = []

    xbu_id = sp.piece_to_id("<XBU>")
    xbc_id = sp.piece_to_id("<XBC>")
    xec_id = sp.piece_to_id("<XEC>")

    count = 0
    for text in iter_all_pretrain_texts(data_dir):
        if count >= num_passages:
            break

        words = text.split()
        if len(words) < 10:
            continue

        sequence_ids = []
        sequence_labels = []

        for word in words:
            if random.random() < corruption_rate and len(word) >= 3:
                misspelled = misspell_word(word, keyboard)
                if misspelled is not None:
                    from is_futo_llm.autocorrect_format import word_to_char_tokens

                    char_ids = []
                    for ct in word_to_char_tokens(misspelled):
                        cid = sp.piece_to_id(ct)
                        if cid != sp.unk_id():
                            char_ids.append(cid)

                    correct_ids = sp.encode(word + " ", out_type=int)
                    correction = [xbu_id] + char_ids + [xbc_id] + correct_ids + [xec_id]

                    input_portion = [xbu_id] + char_ids + [xbc_id]
                    mask = [-100] * len(input_portion)
                    target = correct_ids + [xec_id]

                    sequence_ids.extend(correction)
                    sequence_labels.extend(mask + target)
                    continue

            word_ids = sp.encode(word + " ", out_type=int)
            sequence_ids.extend(word_ids)
            sequence_labels.extend(word_ids)

        if len(sequence_ids) < 20:
            continue

        # Truncate or pad to seq_length
        sequence_ids = sequence_ids[:seq_length]
        sequence_labels = sequence_labels[:seq_length]
        pad_len = seq_length - len(sequence_ids)
        sequence_ids += [0] * pad_len
        sequence_labels += [-100] * pad_len

        input_ids_list.append(sequence_ids)
        labels_list.append(sequence_labels)
        count += 1

    return input_ids_list, labels_list


def main():
    parser = argparse.ArgumentParser(description="Generate finetuning data")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--tokenizer", type=str, default="data/processed/tokenizer.model")
    parser.add_argument("--layout", type=str, default="data/keyboard_layout.json")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--stage2-samples", type=int, default=500_000)
    parser.add_argument("--stage3-passages", type=int, default=200_000)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sp = load_tokenizer(args.tokenizer)
    keyboard = KeyboardLayout(args.layout)

    # Build word frequencies
    print("Building word frequencies...")
    freqs = build_word_frequencies(args.data_dir)
    print(f"  {len(freqs)} unique words")

    # Stage 2
    print("\nGenerating Stage 2 data (individual corrections)...")
    s2_input, s2_labels = generate_stage2_data(
        freqs, keyboard, sp, num_samples=args.stage2_samples
    )
    s2_path = args.output_dir / "finetune_stage2.pt"
    torch.save(
        {"input_ids": torch.tensor(s2_input, dtype=torch.int32),
         "labels": torch.tensor(s2_labels, dtype=torch.int32)},
        s2_path,
    )
    print(f"  Saved {len(s2_input)} pairs → {s2_path}")

    # Stage 3
    print("\nGenerating Stage 3 data (context passages)...")
    s3_input, s3_labels = generate_stage3_data(
        args.data_dir, keyboard, sp, num_passages=args.stage3_passages
    )
    s3_path = args.output_dir / "finetune_stage3.pt"
    torch.save(
        {"input_ids": torch.tensor(s3_input, dtype=torch.int32),
         "labels": torch.tensor(s3_labels, dtype=torch.int32)},
        s3_path,
    )
    print(f"  Saved {len(s3_input)} passages → {s3_path}")


if __name__ == "__main__":
    main()
