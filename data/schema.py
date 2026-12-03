from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from collections.abc import Mapping
from typing import Any
REQUIRED_FIELDS = {'dataset_id', 'session_id', 'turn_id', 'turn_position', 'task', 'current_query', 'visible_history', 'stored_serp', 'click_labels', 'stop_label'}
REQUIRED_RESULT_FIELDS = {'result_rank', 'title', 'snippet'}
HISTORY_FORBIDDEN_KEYS = {'future_query', 'future_click', 'future_serp', 'stop_label', 'click_labels', 'session_length', 'session_query_count', 'context_text'}

def unified_sample_id(row: Mapping[str, Any]) -> str:
    return f"{row.get('dataset_id')}::{row.get('session_id')}::{row.get('turn_position')}"

def _nested_key_hits(value: Any, blocked: set[str]) -> set[str]:
    hits: set[str] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            if str(key) in blocked:
                hits.add(str(key))
            hits.update(_nested_key_hits(child, blocked))
    elif isinstance(value, list):
        for child in value:
            hits.update(_nested_key_hits(child, blocked))
    return hits

def validate_unified_row(row: Mapping[str, Any], *, min_serp_results: int=1, max_serp_results: int=10) -> None:
    missing = sorted(REQUIRED_FIELDS - set(row))
    if missing:
        raise ValueError(f'{unified_sample_id(row)} missing required fields: {missing}')
    sid = unified_sample_id(row)
    for field in ('dataset_id', 'session_id', 'current_query'):
        if not str(row[field]).strip():
            raise ValueError(f'{sid} field {field!r} must be non-empty')
    if row['task'] is not None and (not str(row['task']).strip()):
        raise ValueError(f'{sid} task must be non-empty when provided')
    if row['turn_id'] is None or not str(row['turn_id']).strip():
        raise ValueError(f'{sid} turn_id must be non-empty')
    position = row['turn_position']
    if type(position) is not int or position < 1:
        raise ValueError(f'{sid} turn_position must be a positive integer')
    history = row['visible_history']
    if not isinstance(history, Mapping):
        raise ValueError(f'{sid} visible_history must be an object')
    if set(history) != {'previous_turns', 'current_observation'}:
        raise ValueError(f'{sid} visible_history must contain exactly previous_turns and current_observation')
    if not isinstance(history['previous_turns'], list):
        raise ValueError(f'{sid} visible_history.previous_turns must be a list')
    if not isinstance(history['current_observation'], Mapping):
        raise ValueError(f'{sid} visible_history.current_observation must be an object')
    hits = sorted(_nested_key_hits(history, HISTORY_FORBIDDEN_KEYS))
    if hits:
        raise ValueError(f'{sid} visible_history contains forbidden keys: {hits}')
    for index, turn in enumerate(history['previous_turns']):
        if not isinstance(turn, Mapping):
            raise ValueError(f'{sid} previous_turns[{index}] must be an object')
        turn_missing = {'turn_position', 'query', 'clicked_results'} - set(turn)
        if turn_missing:
            raise ValueError(f'{sid} previous_turns[{index}] missing fields: {sorted(turn_missing)}')
        if not isinstance(turn['clicked_results'], list):
            raise ValueError(f'{sid} previous_turns[{index}].clicked_results must be a list')
        if type(turn['turn_position']) is not int:
            raise ValueError(f'{sid} previous_turns[{index}].turn_position must be int')
    prior_positions = [turn['turn_position'] for turn in history['previous_turns']]
    if prior_positions != list(range(1, position)):
        raise ValueError(f'{sid} previous_turns must contain only complete history before the target turn; expected positions={list(range(1, position))}, actual={prior_positions}')
    if set(history['current_observation']) != {'clicked_results'}:
        raise ValueError(f'{sid} current_observation must contain exactly clicked_results')
    if not isinstance(history['current_observation']['clicked_results'], list):
        raise ValueError(f'{sid} current_observation.clicked_results must be a list')
    serp = row['stored_serp']
    if not isinstance(serp, list):
        raise ValueError(f'{sid} stored_serp must be a list')
    if not min_serp_results <= len(serp) <= max_serp_results:
        raise ValueError(f'{sid} stored_serp length {len(serp)} outside {min_serp_results}..{max_serp_results}')
    ranks: list[int] = []
    for index, result in enumerate(serp):
        if not isinstance(result, Mapping):
            raise ValueError(f'{sid} stored_serp[{index}] must be an object')
        result_missing = sorted(REQUIRED_RESULT_FIELDS - set(result))
        if result_missing:
            raise ValueError(f'{sid} stored_serp[{index}] missing fields: {result_missing}')
        rank = result['result_rank']
        if type(rank) is not int:
            raise ValueError(f'{sid} stored_serp[{index}].result_rank must be int')
        ranks.append(rank)
    expected_ranks = list(range(1, len(serp) + 1))
    if ranks != expected_ranks:
        raise ValueError(f'{sid} stored_serp result_rank must be contiguous 1-based order; expected={expected_ranks}, actual={ranks}')
    clicks = row['click_labels']
    if not isinstance(clicks, list) or any((type(rank) is not int for rank in clicks)):
        raise ValueError(f'{sid} click_labels must be a list of integer ranks')
    if len(clicks) != len(set(clicks)):
        raise ValueError(f'{sid} click_labels contains duplicate ranks')
    if any((rank not in expected_ranks for rank in clicks)):
        raise ValueError(f'{sid} click_labels contains ranks outside stored_serp')
    if row['stop_label'] not in {0, 1}:
        raise ValueError(f'{sid} stop_label must be 0 or 1')
    eligibility = row.get('module_eligibility')
    if eligibility is not None:
        if not isinstance(eligibility, Mapping):
            raise ValueError(f'{sid} module_eligibility must be an object')
        if set(eligibility) != {'query', 'click', 'stop'}:
            raise ValueError(f'{sid} module_eligibility must contain query, click and stop')
        if any((type(value) is not bool for value in eligibility.values())):
            raise ValueError(f'{sid} module_eligibility values must be boolean')
    if row.get('stop_label_type') not in {None, 'observed_session_end'}:
        raise ValueError(f'{sid} unsupported stop_label_type')

def validate_unified_dataset(rows: list[dict[str, Any]], *, min_serp_results: int=1, max_serp_results: int=10) -> None:
    if not rows:
        raise ValueError('Unified dataset is empty')
    seen: set[str] = set()
    last_position: dict[str, int] = {}
    dataset_ids: set[str] = set()
    for row in rows:
        validate_unified_row(row, min_serp_results=min_serp_results, max_serp_results=max_serp_results)
        sid = unified_sample_id(row)
        if sid in seen:
            raise ValueError(f'Duplicate sample_id: {sid}')
        seen.add(sid)
        dataset_ids.add(str(row['dataset_id']))
        session_id = str(row['session_id'])
        position = int(row['turn_position'])
        expected = last_position.get(session_id, 0) + 1
        if position != expected:
            raise ValueError(f'{sid} turn_position must follow session order; expected={expected}, actual={position}')
        last_position[session_id] = position
    if len(dataset_ids) != 1:
        raise ValueError(f'Expected one dataset_id, found {sorted(dataset_ids)}')
