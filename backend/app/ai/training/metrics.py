"""Simple metric helpers."""
from __future__ import annotations


def accuracy(pred: list[int], true: list[int]) -> float:
    if not pred or len(pred) != len(true):
        return 0.0
    return sum(int(a == b) for a, b in zip(pred, true)) / len(pred)
