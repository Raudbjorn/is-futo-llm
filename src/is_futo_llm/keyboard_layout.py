"""Icelandic keyboard layout model with key positions and proximity lookup."""

import json
import math
from pathlib import Path


def load_layout(path: str = "data/keyboard_layout.json") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_key_positions(layout: dict) -> dict[str, tuple[float, float]]:
    """Build a mapping from character to (x, y) position on the keyboard."""
    positions = {}
    row_offsets = layout.get("row_offsets", [0.0, 0.25, 0.75])
    for row_idx, row in enumerate(layout["rows"]):
        y = float(row_idx)
        x_offset = row_offsets[row_idx] if row_idx < len(row_offsets) else 0.0
        for col_idx, key in enumerate(row):
            x = x_offset + float(col_idx)
            positions[key.lower()] = (x, y)
    return positions


def build_adjacency_map(positions: dict[str, tuple[float, float]], radius: float = 1.5) -> dict[str, list[str]]:
    """Build a mapping from each key to its nearby keys within radius."""
    adjacency = {}
    keys = list(positions.keys())
    for k in keys:
        kx, ky = positions[k]
        neighbors = []
        for other in keys:
            if other == k:
                continue
            ox, oy = positions[other]
            dist = math.sqrt((kx - ox) ** 2 + (ky - oy) ** 2)
            if dist <= radius:
                neighbors.append(other)
        adjacency[k] = neighbors
    return adjacency


class KeyboardLayout:
    """Icelandic keyboard layout with position and adjacency data."""

    def __init__(self, layout_path: str = "data/keyboard_layout.json"):
        self.layout = load_layout(layout_path)
        self.positions = build_key_positions(self.layout)
        self.adjacency = build_adjacency_map(self.positions)
        self.all_keys = list(self.positions.keys())

    def get_adjacent_keys(self, key: str) -> list[str]:
        return self.adjacency.get(key.lower(), [])

    def get_position(self, key: str) -> tuple[float, float] | None:
        return self.positions.get(key.lower())

    def distance(self, key1: str, key2: str) -> float:
        p1 = self.get_position(key1)
        p2 = self.get_position(key2)
        if p1 is None or p2 is None:
            return float("inf")
        return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
