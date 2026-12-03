from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from data.prompt_views import clean_text, query_history_text, stop_history_text
STOP_INPUT_WHITELIST = {'task_description', 'current_query', 'observed_stop_history_through_current_turn'}
AUX_CLICK_INPUT_WHITELIST = {'task_description', 'current_query', 'turn_id', 'observed_history_before_current_turn', 'stored_serp_top10_title_snippet'}

def render(path: Path, replacements: dict[str, str]) -> str:
    text = path.read_text(encoding='utf-8')
    for key, value in replacements.items():
        text = text.replace('{{' + key + '}}', value)
    return text.strip()

def format_click_serp(row: Mapping[str, Any]) -> str:
    depth = len(row['serp_results'])
    lines = ['Replay SERP policy: variable_k.', f'This replay instance provides {depth} stored SERP results.', f'Available rank range: 1..{depth}.', 'Only ranks shown below are available; do not choose unlisted ranks.', '']
    for rank, item in enumerate(row['serp_results'], start=1):
        lines.append(f"{rank}. Title: {clean_text(item.get('title'), 'untitled')}\n   Snippet: {clean_text(item.get('snippet'))}")
    return '\n'.join(lines)

def stop_prompt(row: Mapping[str, Any], path: Path) -> tuple[str, dict[str, str]]:
    inputs = {'task_description': clean_text(row.get('task_description')), 'current_query': clean_text(row.get('current_query')), 'observed_stop_history_through_current_turn': stop_history_text(row)}
    if set(inputs) != STOP_INPUT_WHITELIST:
        raise ValueError('Stop input whitelist violation')
    return (render(path, inputs), inputs)

def auxiliary_click_prompt(row: Mapping[str, Any], path: Path) -> tuple[str, dict[str, str]]:
    inputs = {'task_description': clean_text(row.get('task_description')), 'current_query': clean_text(row.get('current_query')), 'turn_id': clean_text(row.get('turn_id')), 'observed_history_before_current_turn': query_history_text(row), 'stored_serp_top10_title_snippet': format_click_serp(row)}
    if set(inputs) != AUX_CLICK_INPUT_WHITELIST:
        raise ValueError('S4 auxiliary click input whitelist violation')
    return (render(path, inputs), inputs)
