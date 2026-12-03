from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from data.prompt_views import clean_text, query_history_text
INPUT_WHITELIST = {'task_description', 'previous_query_or_none', 'observed_history_or_none'}
FORBIDDEN_SOURCE_FIELDS = {'current_query', 'future_query', 'future_click', 'future_serp', 'clicked_ranks', 'clicked_binary_vector', 'stop_label', 'session_query_count', 'context_text'}

def build_inputs(row: Mapping[str, Any]) -> dict[str, str]:
    return {'task_description': clean_text(row.get('task_description')), 'previous_query_or_none': clean_text(row.get('previous_query'), 'none'), 'observed_history_or_none': query_history_text(row)}

def render_prompt(row: Mapping[str, Any], prompt_path: Path) -> tuple[str, dict[str, str]]:
    inputs = build_inputs(row)
    if set(inputs) != INPUT_WHITELIST:
        raise ValueError('Query input whitelist violation')
    text = prompt_path.read_text(encoding='utf-8')
    for key, value in inputs.items():
        text = text.replace('{{' + key + '}}', value)
    unresolved = [token for token in ('{{task_description}}', '{{previous_query_or_none}}', '{{observed_history_or_none}}') if token in text]
    if unresolved:
        raise ValueError(f'Unresolved query prompt fields: {unresolved}')
    return (text.strip(), inputs)
