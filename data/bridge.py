from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from typing import Any

def to_legacy_module_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Bridge the public unified schema to frozen module-facing field names."""
    converted: list[dict[str, Any]] = []
    for row in rows:
        history = row['visible_history']
        previous_turns = history['previous_turns']
        current_observation = history['current_observation']
        serp = [{'rank': result['result_rank'] - 1, 'title': result['title'], 'snippet': result['snippet'], 'url': result.get('url', '')} for result in row['stored_serp']]
        clicks = list(row['click_labels'])
        converted.append({'dataset_id': row['dataset_id'], 'session_id': row['session_id'], 'turn_id': row['turn_id'], 'turn_position': row['turn_position'], 'task_description': row['task'], 'current_query': row['current_query'], 'previous_query': previous_turns[-1]['query'] if previous_turns else None, 'sanitized_observed_history_before_current_turn': {'turns': previous_turns}, 'sanitized_stop_history_through_current_turn': {'observed_history_before_current_turn': previous_turns, 'current_turn_observation': {'turn_position': row['turn_position'], 'query': row['current_query'], 'clicked_results': current_observation['clicked_results']}}, 'serp_results': serp, 'serp_result_count': len(serp), 'clicked_ranks': clicks, 'clicked_binary_vector': [int(rank in set(clicks)) for rank in range(1, len(serp) + 1)], 'stop_label': row['stop_label'], 'module_eligibility': dict(row.get('module_eligibility') or {'query': True, 'click': True, 'stop': True})})
    return converted
