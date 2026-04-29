#!/usr/bin/env python3
"""Stage 2: Finetune on individual correction pairs."""

import argparse
import sys
from pathlib import Path

import yaml
from transformers import LlamaForCausalLM, Trainer, TrainingArguments

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from is_futo_llm.training_utils import FinetuneDataset, CausalLMCollator


def main():
    parser = argparse.ArgumentParser(description="Stage 2: Individual corrections finetuning")
    parser.add_argument("--config", type=str, default="configs/finetune_config.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/pretrain",
                        help="Pretrained model checkpoint directory")
    parser.add_argument("--train-data", type=str, default="data/processed/finetune_stage2.pt")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        all_cfg = yaml.safe_load(f)
    cfg = all_cfg["stage2"]

    print("Loading pretrained model...")
    model = LlamaForCausalLM.from_pretrained(args.checkpoint)
    print(f"  Parameters: {sum(p.numel() for p in set(model.parameters())):,}")

    print("Loading Stage 2 data...")
    dataset = FinetuneDataset(args.train_data)
    print(f"  {len(dataset)} correction pairs")

    output_dir = cfg.pop("output_dir", "checkpoints/finetune_stage2")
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

    print("Starting Stage 2 finetuning...")
    trainer.train()
    trainer.save_model()
    print(f"Stage 2 complete! Model saved to {output_dir}")


if __name__ == "__main__":
    main()
