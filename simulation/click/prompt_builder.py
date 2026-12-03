from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from utils.hashing import sha256_file, sha256_text
from utils.leakage import GLOBAL_FORBIDDEN_KEYS, forbidden_key_hits
from data.adapter import sample_id
from data.prompt_views import clean_text, json_pretty, source_host
ROOT = __import__('project_paths').ROOT
DEFAULT_PROMPT_PATH = ROOT / 'prompt/click/click-C30.txt'
PLACEHOLDERS = ('task_description', 'observed_history_before_current_turn', 'current_query', 'current_serp')
FORBIDDEN_INPUT_KEYS = set(GLOBAL_FORBIDDEN_KEYS) | {'click_labels', 'future_query', 'future_serp', 'predicted_click', 'predicted_stop', 'old_click_prediction'}

def rank_position_map(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Map source rank identifiers to one-based display positions.

    Frozen UserStudy rows store ``serp_results[*].rank`` as the adapter's
    zero-based source field. Prompt ranks, parser ranks, and ``clicked_ranks``
    follow display order ``1..K``. The position term uses that same display
    index ``i``. Source ranks are kept for audit and are never rewritten.
    """
    results = row.get('serp_results') or []
    if not isinstance(results, list) or not results:
        raise ValueError(f'{sample_id(row)} serp_results must be a non-empty list')
    mapping: list[dict[str, Any]] = []
    for display_position, item in enumerate(results, start=1):
        if not isinstance(item, Mapping):
            raise ValueError(f'{sample_id(row)} serp_results must contain objects')
        mapping.append({'rank': display_position, 'display_position': display_position, 'source_rank': item.get('rank')})
    return mapping

def canonical_visible_ranks(row: Mapping[str, Any]) -> list[int]:
    return [item['rank'] for item in rank_position_map(row)]

def display_position_for_rank(mapping: list[Mapping[str, Any]], rank: int) -> int:
    for item in mapping:
        if int(item['rank']) == int(rank):
            return int(item['display_position'])
    raise KeyError(f'rank {rank} is not in the canonical display map')

def _history_turns(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    observed = row.get('sanitized_observed_history_before_current_turn')
    if not isinstance(observed, Mapping) or not isinstance(observed.get('turns'), list):
        raise ValueError(f'{sample_id(row)} missing sanitized_observed_history_before_current_turn.turns')
    return [item for item in observed['turns'] if isinstance(item, dict)]

def _clicked_observations(turn: Mapping[str, Any]) -> list[dict[str, str]]:
    values: list[dict[str, str]] = []
    for item in turn.get('clicked_results') or []:
        if isinstance(item, Mapping):
            values.append({'title': clean_text(item.get('title')), 'snippet': clean_text(item.get('snippet'))})
    return values

def observable_input(row: Mapping[str, Any]) -> dict[str, Any]:
    mapping = rank_position_map(row)
    current_position = int(row['turn_position'])
    history: list[dict[str, Any]] = []
    for turn in _history_turns(row):
        turn_position = turn.get('turn_position')
        if type(turn_position) is not int:
            raise ValueError(f'{sample_id(row)} history turn_position must be an integer')
        if turn_position >= current_position:
            raise ValueError(f'{sample_id(row)} history turn {turn_position} is not strictly before the current turn')
        history.append({'turn_position': turn_position, 'query': clean_text(turn.get('query')), 'observed_clicked_results': _clicked_observations(turn)})
    current_serp = []
    for item, placed in zip(row.get('serp_results') or [], mapping):
        current_serp.append({'rank': placed['rank'], 'title': clean_text(item.get('title')), 'snippet': clean_text(item.get('snippet')), 'source': source_host(item.get('url'))})
    value = {'task_description': clean_text(row.get('task_description'), clean_text(row.get('task'))), 'current_query': clean_text(row.get('current_query')), 'observed_history_before_current_turn': history, 'current_serp': current_serp}
    if not value['task_description'] or not value['current_query']:
        raise ValueError(f'{sample_id(row)} task_description and current_query must be non-empty')
    _validate_observable(value, mapping)
    return value

def _nested_keys(value: Any) -> set[str]:
    if isinstance(value, Mapping):
        return {str(key) for key in value} | set().union(*(_nested_keys(child) for child in value.values()))
    if isinstance(value, list):
        return set().union(*(_nested_keys(child) for child in value)) if value else set()
    return set()

def _validate_observable(value: Mapping[str, Any], mapping: list[Mapping[str, Any]]) -> None:
    if set(value) != {'task_description', 'current_query', 'observed_history_before_current_turn', 'current_serp'}:
        raise ValueError('C30 input keys do not match click-C30.txt placeholders')
    hits = forbidden_key_hits(value, FORBIDDEN_INPUT_KEYS)
    extra = sorted(_nested_keys(value) & FORBIDDEN_INPUT_KEYS)
    blocked = sorted(set(hits) | set(extra))
    if blocked:
        raise ValueError(f'forbidden C30 input fields: {blocked}')
    ranks = [item['rank'] for item in value['current_serp']]
    expected = [item['rank'] for item in mapping]
    if ranks != expected:
        raise ValueError('visible result ranks must follow canonical display order')
    if ranks != list(range(1, len(ranks) + 1)):
        raise ValueError('C30 prompt ranks must be contiguous one-based display positions')

def render_prompt(template: str, input_value: Mapping[str, Any]) -> str:
    rendered = template
    replacements = {'task_description': str(input_value['task_description']), 'current_query': str(input_value['current_query']), 'observed_history_before_current_turn': json_pretty(input_value['observed_history_before_current_turn']), 'current_serp': json_pretty(input_value['current_serp'])}
    for key, text in replacements.items():
        rendered = rendered.replace('{{' + key + '}}', text)
    unresolved = sorted(set(re.findall('\\{\\{([a-zA-Z0-9_]+)\\}\\}', rendered)))
    if unresolved:
        raise ValueError(f'unresolved prompt placeholders: {unresolved}')
    return rendered

def build_prompt(row: Mapping[str, Any], prompt_path: Path=DEFAULT_PROMPT_PATH) -> tuple[str, dict[str, Any], dict[str, str]]:
    if not prompt_path.is_file():
        raise FileNotFoundError(f'C30 prompt does not exist: {prompt_path}')
    mapping = rank_position_map(row)
    observable = observable_input(row)
    template = prompt_path.read_text(encoding='utf-8')
    rendered = render_prompt(template, observable)
    return (rendered, observable, {'prompt_path': str(prompt_path.resolve()), 'prompt_file_sha256': sha256_file(prompt_path), 'rendered_prompt_sha256': sha256_text(rendered), 'placeholders': list(PLACEHOLDERS), 'rank_position_map': mapping, 'visible_ranks': [item['rank'] for item in mapping]})

def history_snippet_alignment(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare C30 history snippets with previous-turn stored SERP text.

    This does not compare current-turn click labels with stop-module
    current_turn_observation. That is a different time window.
    """
    by_session: dict[str, dict[int, Mapping[str, Any]]] = {}
    for row in rows:
        by_session.setdefault(str(row['session_id']), {})[int(row['turn_position'])] = row
    truncated: list[dict[str, Any]] = []
    title_missing: list[str] = []
    current_turn_in_history: list[str] = []
    for row in rows:
        target_id = sample_id(row)
        current_position = int(row['turn_position'])
        for turn in _history_turns(row):
            turn_position = turn.get('turn_position')
            if turn_position == current_position:
                current_turn_in_history.append(target_id)
            previous = by_session.get(str(row['session_id']), {}).get(int(turn_position))
            if previous is None:
                title_missing.append(target_id)
                continue
            previous_pairs = {(clean_text(item.get('title')), clean_text(item.get('snippet'))) for item in previous.get('serp_results') or [] if isinstance(item, Mapping)}
            previous_titles = {clean_text(item.get('title')) for item in previous.get('serp_results') or [] if isinstance(item, Mapping)}
            for item in _clicked_observations(turn):
                pair = (item['title'], item['snippet'])
                if pair in previous_pairs:
                    continue
                if item['title'] in previous_titles:
                    truncated.append({'target_id': target_id, 'history_turn_position': turn_position, 'title': item['title'], 'history_snippet_chars': len(item['snippet']), 'status': 'same_title_different_snippet_than_previous_serp_field'})
                else:
                    title_missing.append(target_id)
    unique_truncated = sorted({item['target_id'] for item in truncated})
    return {'current_turn_clicks_present_in_history': current_turn_in_history, 'history_title_not_in_previous_serp': sorted(set(title_missing)), 'history_snippet_differs_from_previous_serp_same_title': truncated, 'history_snippet_differs_target_ids': unique_truncated, 'uses_sanitized_history_as_stored': True, 'compares_against_stop_current_observation': False}
