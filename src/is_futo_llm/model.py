"""Llama model configuration and initialization for the FUTO keyboard LM."""

from pathlib import Path

import yaml
from transformers import LlamaConfig, LlamaForCausalLM


def load_model_config(config_path: str = "configs/model_config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def create_config(config_path: str = "configs/model_config.yaml") -> LlamaConfig:
    cfg = load_model_config(config_path)
    return LlamaConfig(
        vocab_size=cfg["vocab_size"],
        hidden_size=cfg["hidden_size"],
        intermediate_size=cfg["intermediate_size"],
        num_hidden_layers=cfg["num_hidden_layers"],
        num_attention_heads=cfg["num_attention_heads"],
        max_position_embeddings=cfg["max_position_embeddings"],
        tie_word_embeddings=cfg.get("tie_word_embeddings", True),
        hidden_act=cfg.get("hidden_act", "silu"),
        rms_norm_eps=cfg.get("rms_norm_eps", 1e-5),
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
    )


def create_model(config_path: str = "configs/model_config.yaml") -> LlamaForCausalLM:
    config = create_config(config_path)
    model = LlamaForCausalLM(config)
    return model


def count_parameters(model: LlamaForCausalLM) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    unique = sum(p.numel() for p in set(model.parameters()))
    return {"total": total, "trainable": trainable, "unique": unique}
