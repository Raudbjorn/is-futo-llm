#!/usr/bin/env python3
"""Stage 4: Finetune on informal/conversational Icelandic data."""

import argparse
import sys
from pathlib import Path

import yaml
from transformers import LlamaForCausalLM, Trainer, TrainingArguments

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from is_futo_llm.training_utils import PretrainDataset, CausalLMCollator


def main():
    parser = argparse.ArgumentParser(description="Stage 4: Informal data finetuning")
    parser.add_argument("--config", type=str, default="configs/finetune_config.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/finetune_stage3",
                        help="Stage 3 checkpoint directory")
    parser.add_argument("--train-data", type=str, default="data/processed/informal_train.pt")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        all_cfg = yaml.safe_load(f)
    cfg = all_cfg["stage4"]

    print("Loading Stage 3 model...")
    model = LlamaForCausalLM.from_pretrained(args.checkpoint)
    print(f"  Parameters: {sum(p.numel() for p in set(model.parameters())):,}")

    seq_length = cfg.pop("seq_length", 512)

    print("Loading informal data...")
    dataset = PretrainDataset(args.train_data, seq_length=seq_length)
    print(f"  {len(dataset)} sequences")

    output_dir = cfg.pop("output_dir", "checkpoints/finetune_stage4")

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

    print("Starting Stage 4 finetuning (informal/conversational)...")
    trainer.train()
    trainer.save_model()
    print(f"Stage 4 complete! Model saved to {output_dir}")


if __name__ == "__main__":
    main()
