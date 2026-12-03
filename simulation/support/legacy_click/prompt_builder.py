from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from data.prompt_views import click_public_row, json_pretty
INPUT_WHITELIST = {'task_description', 'current_query', 'observed_history_before_current_turn', 'stored_serp_results'}
STAGE2_ADDITIONAL_FIELDS = {'stage1_per_result', 'stage1_candidate_pool'}
FORBIDDEN_FIELDS = {'clicked_ranks', 'clicked_binary_vector', 'true_clicks', 'stop_label', 'future_query', 'future_click', 'future_serp', 'generated_query', 'predicted_query', 'session_query_count', 'session_length', 'context_text'}

def render_template(template: str, values: Mapping[str, str]) -> str:
    rendered = template
    for key, value in values.items():
        rendered = rendered.replace('{{' + key + '}}', value)
    unresolved = sorted(set(re.findall('\\{\\{([a-zA-Z0-9_]+)\\}\\}', rendered)))
    if unresolved:
        raise ValueError(f'Unresolved prompt placeholders: {unresolved}')
    return rendered

def stage1_prompt(row: Mapping[str, Any], prompt_path: Path) -> tuple[str, dict[str, Any]]:
    public = click_public_row(row)
    inputs = {'task_description': public['task_description'], 'current_query': public['current_query'], 'observed_history_before_current_turn': public['observed_history_before_current_turn'], 'stored_serp_results': public['stored_serp_results']}
    if set(inputs) != INPUT_WHITELIST:
        raise ValueError('Click Stage 1 input whitelist violation')
    rendered = render_template(prompt_path.read_text(encoding='utf-8'), {'task_description': str(inputs['task_description']), 'current_query': str(inputs['current_query']), 'observed_history_before_current_turn': json_pretty(inputs['observed_history_before_current_turn']), 'stored_serp_results': json_pretty(inputs['stored_serp_results'])})
    return (rendered, public)

def stage2_prompt(row: Mapping[str, Any], stage1_output: Mapping[str, Any], prompt_path: Path) -> tuple[str, dict[str, Any]]:
    public = click_public_row(row)
    inputs = {'task_description': public['task_description'], 'current_query': public['current_query'], 'observed_history_before_current_turn': public['observed_history_before_current_turn'], 'stored_serp_results': public['stored_serp_results'], 'stage1_per_result': stage1_output['per_result'], 'stage1_candidate_pool': stage1_output['candidate_pool']}
    if set(inputs) != INPUT_WHITELIST | STAGE2_ADDITIONAL_FIELDS:
        raise ValueError('Click Stage 2 input whitelist violation')
    rendered = render_template(prompt_path.read_text(encoding='utf-8'), {key: str(value) if key in {'task_description', 'current_query'} else json_pretty(value) for key, value in inputs.items()})
    return (rendered, public)
