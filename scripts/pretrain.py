#!/usr/bin/env python3
"""Stage 1: Causal LM pretraining on IGC2024 Filtered data."""

import argparse
import sys
from pathlib import Path

import yaml
import torch
from transformers import Trainer, TrainingArguments

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from is_futo_llm.model import create_model
from is_futo_llm.training_utils import PretrainDataset, CausalLMCollator


def main():
    parser = argparse.ArgumentParser(description="Pretrain the Icelandic keyboard LM")
    parser.add_argument("--config", type=str, default="configs/pretrain_config.yaml")
    parser.add_argument("--model-config", type=str, default="configs/model_config.yaml")
    parser.add_argument("--train-data", type=str, default="data/processed/pretrain_train.pt")
    parser.add_argument("--val-data", type=str, default="data/processed/pretrain_val.pt")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        train_cfg = yaml.safe_load(f)

    seq_length = train_cfg.pop("seq_length", 512)

    print("Creating model...")
    model = create_model(args.model_config)
    param_count = sum(p.numel() for p in set(model.parameters()))
    print(f"  Parameters (unique): {param_count:,}")

    print("Loading datasets...")
    train_dataset = PretrainDataset(args.train_data, seq_length=seq_length)
    val_dataset = PretrainDataset(args.val_data, seq_length=seq_length)
    print(f"  Train: {len(train_dataset)} sequences")
    print(f"  Val: {len(val_dataset)} sequences")

    training_args = TrainingArguments(
        output_dir=train_cfg.pop("output_dir", "checkpoints/pretrain"),
        **train_cfg,
        remove_unused_columns=False,
        report_to="wandb" if _wandb_available() else "none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=CausalLMCollator(pad_token_id=0),
    )

    print("Starting pretraining...")
    trainer.train()
    trainer.save_model()
    print("Pretraining complete!")


def _wandb_available() -> bool:
    try:
        import wandb
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
