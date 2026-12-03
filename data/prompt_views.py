from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import json
import urllib.parse
from collections.abc import Mapping
from typing import Any

def clean_text(value: Any, fallback: str='') -> str:
    text = '' if value is None else str(value).strip()
    return text or fallback

def history_turns(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    observed = row.get('sanitized_observed_history_before_current_turn')
    if isinstance(observed, Mapping) and isinstance(observed.get('turns'), list):
        return [item for item in observed['turns'] if isinstance(item, dict)]
    history = row.get('history_before_t')
    return [item for item in history or [] if isinstance(item, dict)]

def clicked_titles(items: Any, limit: int=5) -> list[str]:
    if not isinstance(items, list):
        return []
    return [clean_text(item.get('title'))[:160] for item in items if isinstance(item, Mapping) and clean_text(item.get('title'))][:limit]

def query_history_text(row: Mapping[str, Any]) -> str:
    turns = history_turns(row)
    if not turns:
        return 'none'
    lines: list[str] = []
    for item in turns:
        query = clean_text(item.get('query'), 'none')
        position = clean_text(item.get('turn_position'), clean_text(item.get('turn_id'), '?'))
        titles = clicked_titles(item.get('clicked_results'))
        title_text = '; '.join(titles) if titles else 'none'
        lines.append(f'Prior turn {position}: query={query}; observed clicked result titles={title_text}')
    return '\n'.join(lines)

def source_host(url: Any) -> str:
    return urllib.parse.urlparse(str(url or '')).hostname or ''

def click_public_row(row: Mapping[str, Any]) -> dict[str, Any]:
    serp = [{'rank': rank, 'title': clean_text(item.get('title')), 'snippet': clean_text(item.get('snippet')), 'source': source_host(item.get('url'))} for rank, item in enumerate(row['serp_results'], start=1)]
    safe_turns: list[dict[str, Any]] = []
    for turn in history_turns(row):
        observed_results = [{'title': clean_text(item.get('title')), 'snippet': clean_text(item.get('snippet'))} for item in turn.get('clicked_results') or [] if isinstance(item, Mapping)]
        safe_turns.append({'turn_position': turn.get('turn_position'), 'query': clean_text(turn.get('query')), 'observed_results': observed_results})
    return {'sample_id': f"userstudy::{row['session_id']}::{row['turn_position']}", 'session_id': str(row['session_id']), 'turn_id': row['turn_id'], 'turn_position': row['turn_position'], 'task_description': clean_text(row['task_description']), 'current_query': clean_text(row['current_query']), 'observed_history_before_current_turn': {'turns': safe_turns}, 'stored_serp_results': serp, 'visible_ranks': [item['rank'] for item in serp]}

def format_serp_for_stop(row: Mapping[str, Any]) -> str:
    lines: list[str] = []
    for rank, item in enumerate(row['serp_results'], start=1):
        lines.append(f"{rank}. Title: {clean_text(item.get('title'), 'untitled')}\n   Snippet: {clean_text(item.get('snippet'))}")
    return '\n'.join(lines) if lines else 'none'

def current_clicked_title_summary(row: Mapping[str, Any]) -> str:
    stop_history = row.get('sanitized_stop_history_through_current_turn')
    current = stop_history.get('current_turn_observation') if isinstance(stop_history, Mapping) else None
    titles = clicked_titles(current.get('clicked_results') if isinstance(current, Mapping) else None, limit=8)
    return '\n'.join((f'- {title}' for title in titles)) if titles else 'none'

def stop_history_text(row: Mapping[str, Any]) -> str:
    return '\n\n'.join(['Observed history before current turn:\n' + query_history_text(row), 'Current logged query:\n' + clean_text(row.get('current_query'), 'none'), 'Current stored SERP title/snippet only:\n' + format_serp_for_stop(row), 'Current observed clicked result title summaries:\n' + current_clicked_title_summary(row)])

def json_pretty(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)
