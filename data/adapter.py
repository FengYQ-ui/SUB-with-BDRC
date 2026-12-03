from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from collections.abc import Mapping
from typing import Any
from utils.io import read_jsonl
REQUIRED_FIELDS = {'session_id', 'turn_id', 'turn_position', 'task_description', 'current_query', 'previous_query', 'sanitized_observed_history_before_current_turn', 'sanitized_stop_history_through_current_turn', 'serp_results', 'serp_result_count', 'clicked_ranks', 'clicked_binary_vector', 'stop_label'}

def sample_id(row: Mapping[str, Any]) -> str:
    dataset_id = row.get('dataset_id') or 'userstudy'
    return f"{dataset_id}::{row.get('session_id')}::{row.get('turn_position')}"

def validate_row(row: Mapping[str, Any]) -> None:
    missing = sorted(REQUIRED_FIELDS - set(row))
    if missing:
        raise ValueError(f'{sample_id(row)} missing fields: {missing}')
    results = row['serp_results']
    if not isinstance(results, list):
        raise ValueError(f'{sample_id(row)} serp_results is not a list')
    depth = int(row['serp_result_count'])
    if not 4 <= depth <= 10 or depth != len(results):
        raise ValueError(f'{sample_id(row)} invalid SERP depth {depth}/{len(results)}')
    clicks = [int(rank) for rank in row['clicked_ranks']]
    if any((rank < 1 or rank > depth for rank in clicks)):
        raise ValueError(f'{sample_id(row)} clicked rank outside 1..{depth}')
    if len(row['clicked_binary_vector']) != depth:
        raise ValueError(f'{sample_id(row)} click vector length mismatch')
    if int(row['stop_label']) not in {0, 1}:
        raise ValueError(f'{sample_id(row)} invalid stop label')

def load_canonical(path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    for row in rows:
        validate_row(row)
    if len(rows) != 275:
        raise ValueError(f'Expected 275 turns, found {len(rows)}')
    return rows

def session_order(rows: list[dict[str, Any]]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for row in rows:
        session_id = str(row['session_id'])
        if session_id not in seen:
            seen.add(session_id)
            ordered.append(session_id)
    return ordered
