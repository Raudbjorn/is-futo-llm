#!/usr/bin/env python3
"""Sanity checks for the trained model: generation, autocorrect, parameter counts."""

import argparse
import sys
from pathlib import Path

import torch
from transformers import LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from is_futo_llm.model import count_parameters
from is_futo_llm.tokenizer import load_tokenizer, verify_char_contiguity


def main():
    parser = argparse.ArgumentParser(description="Validate trained model")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/finetune_stage4")
    parser.add_argument("--tokenizer", type=str, default="data/processed/tokenizer.model")
    args = parser.parse_args()

    sp = load_tokenizer(args.tokenizer)

    print("=== Tokenizer Checks ===")
    print(f"Vocab size: {sp.get_piece_size()}")
    verify_char_contiguity(sp)
    print("CHAR token contiguity: OK")

    test_words = ["þetta", "Reykjavík", "eitthvað", "íslenska", "góðan"]
    for word in test_words:
        pieces = sp.encode(word, out_type=str)
        print(f"  '{word}' → {pieces}")

    print("\n=== Model Checks ===")
    model = LlamaForCausalLM.from_pretrained(args.checkpoint)
    params = count_parameters(model)
    print(f"Total parameters: {params['total']:,}")
    print(f"Unique parameters: {params['unique']:,}")
    print(f"Tied embeddings: {model.config.tie_word_embeddings}")

    print("\n=== Generation Test ===")
    model.eval()
    prompts = [
        "Góðan daginn, hvernig",
        "Ég er að fara í",
        "Veðrið er mjög",
    ]
    for prompt in prompts:
        input_ids = torch.tensor([sp.encode(prompt, out_type=int)])
        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=20,
                do_sample=True,
                temperature=0.8,
                top_p=0.9,
            )
        generated = sp.decode(output[0].tolist())
        print(f"  '{prompt}' → '{generated}'")

    print("\n=== Autocorrect Test ===")
    xbu_id = sp.piece_to_id("<XBU>")
    xbc_id = sp.piece_to_id("<XBC>")
    xec_id = sp.piece_to_id("<XEC>")
    print(f"  XBU={xbu_id}, XBC={xbc_id}, XEC={xec_id}")

    # Test: misspelled "hetta" → should correct to "þetta"
    from is_futo_llm.autocorrect_format import format_correction_pair
    test_correction = format_correction_pair("hetta", "þetta", sp)
    pieces = [sp.id_to_piece(tid) for tid in test_correction]
    print(f"  Correction format: {pieces}")

    print("\nValidation complete!")


if __name__ == "__main__":
    main()
