#!/usr/bin/env python3
"""Stage 3: Finetune on context passages with inline corrections."""

import argparse
import sys
from pathlib import Path

import yaml
from transformers import LlamaForCausalLM, Trainer, TrainingArguments

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from is_futo_llm.training_utils import FinetuneDataset, CausalLMCollator


def main():
    parser = argparse.ArgumentParser(description="Stage 3: Context misspelling finetuning")
    parser.add_argument("--config", type=str, default="configs/finetune_config.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/finetune_stage2",
                        help="Stage 2 checkpoint directory")
    parser.add_argument("--train-data", type=str, default="data/processed/finetune_stage3.pt")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        all_cfg = yaml.safe_load(f)
    cfg = all_cfg["stage3"]

    print("Loading Stage 2 model...")
    model = LlamaForCausalLM.from_pretrained(args.checkpoint)

    print("Loading Stage 3 data...")
    dataset = FinetuneDataset(args.train_data)
    print(f"  {len(dataset)} context passages")

    output_dir = cfg.pop("output_dir", "checkpoints/finetune_stage3")
    cfg.pop("seq_length", None)

    training_args = TrainingArguments(
        output_dir=output_dir,
        **cfg,
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=CausalLMCollator(pad_token_id=0),
    )

    print("Starting Stage 3 finetuning...")
    trainer.train()
    trainer.save_model()
    print(f"Stage 3 complete! Model saved to {output_dir}")


if __name__ == "__main__":
    main()
