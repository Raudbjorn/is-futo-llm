#!/usr/bin/env python3
"""Convert trained HF model to GGUF with FUTO keyboard metadata.

Two-phase process:
1. Convert HF model to GGUF using llama.cpp's convert_hf_to_gguf.py
2. Inject keyboardlm.* metadata fields
"""

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from is_futo_llm.gguf_export import inject_keyboard_metadata, verify_gguf_metadata


def main():
    parser = argparse.ArgumentParser(description="Convert model to GGUF with keyboard metadata")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/finetune_stage4",
                        help="Final model checkpoint directory")
    parser.add_argument("--tokenizer-model", type=str, default="data/processed/tokenizer.model")
    parser.add_argument("--output", type=str, default="is-futo-keyboard.gguf")
    parser.add_argument("--llama-cpp-dir", type=str, default=None,
                        help="Path to llama.cpp repo (for convert_hf_to_gguf.py)")
    parser.add_argument("--skip-convert", action="store_true",
                        help="Skip HF→GGUF conversion, only inject metadata")
    parser.add_argument("--language", type=str, default="is")
    args = parser.parse_args()

    base_gguf = args.output.replace(".gguf", "_base.gguf")

    # Phase 1: HF → GGUF
    if not args.skip_convert:
        if args.llama_cpp_dir:
            convert_script = Path(args.llama_cpp_dir) / "convert_hf_to_gguf.py"
        else:
            convert_script = "convert_hf_to_gguf.py"

        print(f"Phase 1: Converting HF model to GGUF...")
        cmd = [
            sys.executable, str(convert_script),
            args.checkpoint,
            "--outfile", base_gguf,
            "--outtype", "f16",
        ]
        print(f"  Running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        print(f"  Base GGUF saved to {base_gguf}")
    else:
        print(f"Skipping conversion, using existing {base_gguf}")

    # Phase 2: Inject keyboard metadata
    print(f"\nPhase 2: Injecting FUTO keyboard metadata...")
    inject_keyboard_metadata(
        gguf_path=base_gguf,
        output_path=args.output,
        tokenizer_model_path=args.tokenizer_model,
        language=args.language,
    )
    print(f"  Final GGUF saved to {args.output}")

    # Verify
    print("\nVerifying metadata...")
    metadata = verify_gguf_metadata(args.output)
    for key in sorted(metadata.keys()):
        print(f"  {key}: present")

    required_keys = [
        "keyboardlm.languages",
        "keyboardlm.finetuning_count",
        "keyboardlm.features",
        "keyboardlm.ext_tokenizer_type",
        "keyboardlm.ext_tokenizer_data",
        "keyboardlm.history",
    ]
    missing = [k for k in required_keys if k not in metadata]
    if missing:
        print(f"\nWARNING: Missing metadata keys: {missing}")
        sys.exit(1)
    else:
        print("\nAll required metadata keys present!")


if __name__ == "__main__":
    main()
