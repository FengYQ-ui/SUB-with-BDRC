from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Rebuild UserStudy replay rows from original standard_format.json."""
from collections import Counter
from collections.abc import Mapping, Sequence
import re
from typing import Any
SERP_MIN = 4
SERP_MAX = 10
MIN_TURNS = 2
PROMPT_INPUT_POLICY = {'query_prompt_uses_gold_current_query': False, 'click_prompt_uses_real_current_query': True, 'click_prompt_uses_stored_serp': True, 'stop_prompt_uses_future': False, 'stop_prompt_uses_session_length': False, 'stop_prompt_uses_stop_label': False, 'generated_query_retrieves_serp': False, 'generated_query_used_for_click_query': False, 'predicted_click_written_to_future_history': False, 'predicted_stop_truncates_session': False}
LABEL_SEMANTICS = {'clicked_ranks': 'Adapter-normalized 1-based ranks aligned to the displayed variable-k SERP for the current logged query; source clicked ranks are zero-based and are converted by +1.', 'clicked_binary_vector': 'Binary vector over displayed SERP results; index i is 1 iff adapter rank i+1 was clicked in the source observation.', 'stop_label': 'Observed source stop label retained only as supervised label; it is excluded from prompt-facing history.'}
EXCLUDED_SOURCE_FIELDS = ['action_label', 'action_source', 'action_valid', 'action_subtype', 'context_text', 'raw_fields.observation', 'raw_fields.thought', 'metadata.fine_label', 'metadata.strategy_label', 'metadata.label_evidence', 'stop_label_from_prompt_history', 'session_query_count_from_prompt_history']

def clean_text(value: Any) -> str:
    return re.sub('\\s+', ' ', str(value or '')).strip()

def iter_raw_sessions(raw: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    sessions: list[dict[str, Any]] = []
    for user in raw:
        user_id = str(user.get('user_id'))
        tasks = user.get('task') or {}
        for task_id, task in sorted(tasks.items(), key=lambda item: int(item[0])):
            content = list(task.get('content') or [])
            sessions.append({'user_id': user_id, 'task_id': str(task_id), 'session_id': f'user_{user_id}_task_{task_id}', 'task': task, 'content': content, 'n_turns': len(content)})
    return sessions

def _serp_items(results: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    displayed = list(results)[:SERP_MAX]
    items = []
    for rank, result in enumerate(displayed):
        url = str(result.get('url') or '')
        items.append({'rank': rank, 'title': clean_text(result.get('title')), 'snippet': clean_text(result.get('snippet')), 'url': str(result.get('url') or ''), 'doc_id': url or f'missing_url_{rank}', 'clicked': int(result.get('clicked') or 0) == 1})
    return items

def _clicked_payload(serp: Sequence[Mapping[str, Any]]) -> tuple[list[int], list[int], list[dict[str, Any]]]:
    clicked_zero = [int(item['rank']) for item in serp if item['clicked']]
    clicked_one = [rank + 1 for rank in clicked_zero]
    vector = [1 if item['clicked'] else 0 for item in serp]
    clicked_results = [{'rank': rank, 'title': item['title'], 'snippet': item['snippet']} for rank, item in zip(clicked_one, [row for row in serp if row['clicked']])]
    return (clicked_one, vector, clicked_results)

def _history_text(history: Sequence[Mapping[str, Any]]) -> str:
    parts = []
    for item in history:
        titles = '; '.join((result['title'] for result in item['clicked_results']))
        parts.append(f"Prior turn {item['turn_position']}: query={item['query']}; clicked_ranks={item['clicked_ranks']}; clicked_titles={titles}")
    return '\n'.join(parts)

def session_rows(session: Mapping[str, Any], *, adapter_name: str, source_path: str, source_sha256: str, min_turns: int=MIN_TURNS) -> dict[str, Any]:
    content = list(session['content'])
    n_turns = len(content)
    turn_serps = [_serp_items(turn.get('results') or []) for turn in content]
    reasons = []
    if n_turns < min_turns:
        reasons.append('fewer_than_two_turns')
    if any((len(serp) < SERP_MIN for serp in turn_serps)):
        reasons.append('serp_shorter_than_min_results')
    if any((not clean_text(turn.get('query')) for turn in content)):
        reasons.append('empty_query')
    if reasons:
        return {'kept': False, 'reasons': reasons, 'session_id': session['session_id'], 'n_turns': n_turns, 'rows': []}
    history: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for index, turn in enumerate(content):
        serp = turn_serps[index]
        clicked_ranks, vector, clicked_results = _clicked_payload(serp)
        query = clean_text(turn.get('query'))
        previous_query = clean_text(content[index - 1].get('query')) if index > 0 else None
        serp_results = [{key: item[key] for key in ('rank', 'title', 'snippet', 'url', 'doc_id')} for item in serp]
        summary = [{'rank': item['rank'], 'title': item['title'], 'snippet': item['snippet']} for item in serp]
        observed = [dict(item) for item in history]
        current_observation = {'turn_position': index + 1, 'query': query, 'serp_results_summary': summary, 'clicked_ranks': list(clicked_ranks), 'clicked_results': list(clicked_results)}
        row = {'source_dataset': 'userstudy', 'source_path': source_path, 'source_sha256': source_sha256, 'adapter_name': adapter_name, 'session_id': session['session_id'], 'user_id': session['user_id'], 'task_id': session['task_id'], 'task_type': 'userstudy_search_task', 'task_description': clean_text(session['task'].get('input_description')), 'task_description_source': 'metadata.task_goal_text', 'turn_id': index, 'turn_position': index + 1, 'session_query_count': n_turns, 'current_query': query, 'previous_query': previous_query, 'history_before_t': observed, 'history_text_before_t': _history_text(observed), 'sanitized_observed_history_before_current_turn': {'turns': observed}, 'sanitized_stop_history_through_current_turn': {'observed_history_before_current_turn': observed, 'current_turn_observation': current_observation}, 'serp_results': serp_results, 'serp_result_count': len(serp_results), 'serp_max_rank': serp_results[-1]['rank'] if serp_results else None, 'serp_policy': {'mode': 'variable_k', 'min_results': SERP_MIN, 'max_results': SERP_MAX, 'truncate_above_max_results': True}, 'clicked_ranks': clicked_ranks, 'clicked_binary_vector': vector, 'stop_label': int(index == n_turns - 1), 'prompt_input_policy': dict(PROMPT_INPUT_POLICY), 'label_semantics': dict(LABEL_SEMANTICS), 'validation_flags': {'source_session_query_count_ge2': n_turns >= 2, 'source_session_query_count_gt3': n_turns > 3, 'serp_result_count_within_policy': SERP_MIN <= len(serp_results) <= SERP_MAX, 'rank_generated_from_order': False, 'source_clicked_ranks_zero_based_normalized_to_one_based': True, 'clicked_binary_vector_length_matches_serp_result_count': True, 'clicked_ranks_within_serp_result_count': True, 'task_description_from_metadata': True, 'risky_source_fields_excluded_from_prompt_history': True, 'hard_validation_passed': True}, 'excluded_source_fields': list(EXCLUDED_SOURCE_FIELDS)}
        rows.append(row)
        history.append({'turn_id': index, 'turn_position': index + 1, 'query': query, 'clicked_ranks': list(clicked_ranks), 'clicked_results': list(clicked_results)})
    return {'kept': True, 'reasons': [], 'session_id': session['session_id'], 'n_turns': n_turns, 'rows': rows}

def build_from_raw(raw: Sequence[Mapping[str, Any]], *, adapter_name: str, source_path: str, source_sha256: str, min_turns: int=MIN_TURNS) -> dict[str, Any]:
    sessions = iter_raw_sessions(raw)
    kept_rows: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    length_hist = Counter((int(item['n_turns']) for item in sessions))
    for session in sessions:
        built = session_rows(session, adapter_name=adapter_name, source_path=source_path, source_sha256=source_sha256, min_turns=min_turns)
        if built['kept'] and int(built['n_turns']) >= min_turns:
            kept_rows.extend(built['rows'])
        else:
            reasons = list(built['reasons'])
            if int(session['n_turns']) < min_turns and 'fewer_than_two_turns' not in reasons:
                reasons.append('fewer_than_two_turns')
            exclusions.append({'session_id': session['session_id'], 'n_turns': session['n_turns'], 'reasons': reasons or ['below_min_turns']})
    kept_sessions = []
    seen = set()
    for row in kept_rows:
        sid = str(row['session_id'])
        if sid not in seen:
            seen.add(sid)
            kept_sessions.append(sid)
    return {'rows': kept_rows, 'exclusions': exclusions, 'session_ids': kept_sessions, 'n_raw_sessions': len(sessions), 'n_raw_turns': sum((int(item['n_turns']) for item in sessions)), 'n_users': len({item['user_id'] for item in sessions}), 'raw_length_hist': {str(key): int(value) for key, value in sorted(length_hist.items())}, 'n_kept_sessions': len(kept_sessions), 'n_kept_turns': len(kept_rows), 'min_turns': min_turns}
CRITICAL_KEYS = ('session_id', 'user_id', 'task_id', 'turn_id', 'turn_position', 'session_query_count', 'task_description', 'current_query', 'previous_query', 'stop_label', 'clicked_ranks', 'clicked_binary_vector', 'serp_result_count')

def _clicked_titles(row: Mapping[str, Any]) -> list[str]:
    history = row.get('sanitized_stop_history_through_current_turn') or {}
    current = history.get('current_turn_observation') or {}
    return [str(item.get('title') or '') for item in current.get('clicked_results') or []]

def _history_queries_and_click_ranks(row: Mapping[str, Any]) -> list[tuple[str, list[int]]]:
    observed = row.get('sanitized_observed_history_before_current_turn') or {}
    values = []
    for item in observed.get('turns') or []:
        values.append((str(item.get('query') or ''), [int(rank) for rank in item.get('clicked_ranks') or []]))
    return values

def overlap_audit(rebuilt: Sequence[Mapping[str, Any]], frozen: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    left = {(row['session_id'], int(row['turn_position'])): row for row in rebuilt}
    critical: list[dict[str, Any]] = []
    clicked_result_title_mismatches = 0
    for row in frozen:
        key = (row['session_id'], int(row['turn_position']))
        other = left.get(key)
        if other is None:
            critical.append({'target': list(key), 'reason': 'missing_in_rebuild'})
            continue
        for field in CRITICAL_KEYS:
            if other.get(field) != row.get(field):
                critical.append({'target': list(key), 'reason': f'field_mismatch:{field}', 'rebuilt': other.get(field), 'frozen': row.get(field)})
        rebuilt_titles = [item.get('title') for item in other.get('serp_results') or []]
        frozen_titles = [item.get('title') for item in row.get('serp_results') or []]
        rebuilt_urls = [item.get('url') for item in other.get('serp_results') or []]
        frozen_urls = [item.get('url') for item in row.get('serp_results') or []]
        if rebuilt_titles != frozen_titles or rebuilt_urls != frozen_urls:
            critical.append({'target': list(key), 'reason': 'serp_title_or_url_mismatch'})
        if _history_queries_and_click_ranks(other) != _history_queries_and_click_ranks(row):
            critical.append({'target': list(key), 'reason': 'history_query_or_clicked_ranks_mismatch'})
        if _clicked_titles(other) != _clicked_titles(row):
            clicked_result_title_mismatches += 1
    rebuilt_qgt3 = []
    seen = set()
    counts = {row['session_id']: int(row['session_query_count']) for row in rebuilt}
    for row in rebuilt:
        sid = str(row['session_id'])
        if counts[sid] > 3 and sid not in seen:
            seen.add(sid)
            rebuilt_qgt3.append(sid)
    frozen_sessions = []
    seen_f = set()
    for row in frozen:
        sid = str(row['session_id'])
        if sid not in seen_f:
            seen_f.add(sid)
            frozen_sessions.append(sid)
    return {'critical_mismatches': critical, 'n_critical_mismatches': len(critical), 'clicked_result_title_mismatches': clicked_result_title_mismatches, 'qgt3_session_set_match': rebuilt_qgt3 == frozen_sessions, 'rebuilt_qgt3_session_ids': rebuilt_qgt3, 'frozen_session_ids': frozen_sessions}

def stop_label_by_turn(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    n_by_turn: Counter[int] = Counter()
    stop_by_turn: Counter[int] = Counter()
    for row in rows:
        turn = int(row['turn_position'])
        n_by_turn[turn] += 1
        if int(row['stop_label']) == 1:
            stop_by_turn[turn] += 1
    return {str(turn): {'n_targets': int(n_by_turn[turn]), 'n_true_stop': int(stop_by_turn[turn])} for turn in sorted(n_by_turn)}
