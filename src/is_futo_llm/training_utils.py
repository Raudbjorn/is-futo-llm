"""Training utilities: data collators and metrics."""

from dataclasses import dataclass

import torch
from torch.utils.data import Dataset


class PretrainDataset(Dataset):
    """Memory-mapped dataset of pre-tokenized sequences stored as a flat int32 tensor."""

    def __init__(self, data_path: str, seq_length: int = 512):
        self.seq_length = seq_length
        self.data = torch.load(data_path, map_location="cpu", weights_only=True)
        self.num_sequences = len(self.data) // seq_length

    def __len__(self):
        return self.num_sequences

    def __getitem__(self, idx):
        start = idx * self.seq_length
        end = start + self.seq_length
        input_ids = self.data[start:end].long()
        return {"input_ids": input_ids, "labels": input_ids.clone()}


class FinetuneDataset(Dataset):
    """Dataset for finetuning with input_ids and labels (with optional masking)."""

    def __init__(self, data_path: str):
        data = torch.load(data_path, map_location="cpu", weights_only=True)
        self.input_ids = data["input_ids"]
        self.labels = data["labels"]

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx].long(),
            "labels": self.labels[idx].long(),
        }


@dataclass
class CausalLMCollator:
    """Collator that pads sequences and creates attention masks."""

    pad_token_id: int = 0

    def __call__(self, batch):
        input_ids = torch.stack([item["input_ids"] for item in batch])
        labels = torch.stack([item["labels"] for item in batch])
        attention_mask = (input_ids != self.pad_token_id).long()
        labels[labels == self.pad_token_id] = -100
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
