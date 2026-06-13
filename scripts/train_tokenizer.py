#!/usr/bin/env python3
"""Train SentencePiece tokenizer on IGC2024 Filtered data."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from is_futo_llm.data_utils import iter_all_pretrain_texts
from is_futo_llm.tokenizer import load_tokenizer, train_tokenizer, verify_char_contiguity


def write_training_sample(data_dir: Path, output_path: Path, max_lines: int = 5_000_000):
    """Write a text sample file for SentencePiece training."""
    print(f"Writing tokenizer training sample to {output_path}...")
    count = 0
    with open(output_path, "w", encoding="utf-8") as f:
        for text in iter_all_pretrain_texts(data_dir):
            f.write(text + "\n")
            count += 1
            if count >= max_lines:
                break
            if count % 500_000 == 0:
                print(f"  {count} documents written...")
    print(f"Wrote {count} documents.")
    return count


def main():
    parser = argparse.ArgumentParser(description="Train SentencePiece tokenizer")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--vocab-size", type=int, default=15008)
    parser.add_argument("--max-lines", type=int, default=5_000_000)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sample_path = args.output_dir / "tokenizer_sample.txt"
    model_prefix = str(args.output_dir / "tokenizer")

    write_training_sample(args.data_dir, sample_path, max_lines=args.max_lines)

    print(f"\nTraining tokenizer (vocab_size={args.vocab_size})...")
    train_tokenizer(
        input_path=str(sample_path),
        model_prefix=model_prefix,
        vocab_size=args.vocab_size,
    )

    model_path = model_prefix + ".model"
    print(f"\nVerifying tokenizer at {model_path}...")
    sp = load_tokenizer(model_path)
    print(f"  Vocab size: {sp.get_piece_size()}")
    verify_char_contiguity(sp)
    print("  CHAR token contiguity: OK")

    test_texts = [
        "Góðan daginn, hvernig hefur þú það?",
        "Ég er að fara í Reykjavík á morgun.",
        "Þetta er mjög áhugavert.",
    ]
    for text in test_texts:
        ids = sp.encode(text, out_type=int)
        pieces = sp.encode(text, out_type=str)
        print(f"\n  '{text}'")
        print(f"  → {pieces}")
        print(f"  → {ids}")

    print("\nTokenizer training complete!")


if __name__ == "__main__":
    main()
