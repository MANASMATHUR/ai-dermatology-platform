"""Simple in-process LRU for future ONNX tensor caching."""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Hashable


class InferenceCache:
    def __init__(self, max_items: int = 32):
        self._max = max_items
        self._data: "OrderedDict[Hashable, Any]" = OrderedDict()

    def get(self, key: Hashable) -> Any | None:
        if key not in self._data:
            return None
        self._data.move_to_end(key)
        return self._data[key]

    def set(self, key: Hashable, value: Any) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self._max:
            self._data.popitem(last=False)
