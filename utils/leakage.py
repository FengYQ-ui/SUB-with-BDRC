from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from collections.abc import Mapping
from typing import Any
GLOBAL_FORBIDDEN_KEYS = {'future_query', 'future_click', 'future_serp', 'clicked_ranks', 'clicked_binary_vector', 'true_clicks', 'stop_label', 'session_length', 'session_query_count', 'context_text'}

def forbidden_key_hits(value: Any, forbidden: set[str] | None=None) -> list[str]:
    blocked = forbidden or GLOBAL_FORBIDDEN_KEYS
    hits: set[str] = set()

    def visit(item: Any) -> None:
        if isinstance(item, Mapping):
            for key, child in item.items():
                if str(key) in blocked:
                    hits.add(str(key))
                visit(child)
        elif isinstance(item, list):
            for child in item:
                visit(child)
    visit(value)
    return sorted(hits)
