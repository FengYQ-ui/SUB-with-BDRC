from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import re
from collections import defaultdict
from typing import Any
FROZEN_THRESHOLD = 1.75

def standard_output(output: dict[str, Any] | None) -> dict[str, Any]:
    return ((output or {}).get('parsed_output') or {}).get('standard') or {}

def click_api_payload(output: dict[str, Any] | None) -> dict[str, Any]:
    payload = ((output or {}).get('api_call') or {}).get('parsed') or {}
    return payload if isinstance(payload, dict) else {}

def normalize_query(value: Any) -> str:
    return re.sub('\\s+', '', str(value or '')).lower()

def repeated_query(row: dict[str, Any]) -> bool:
    return bool(normalize_query(row.get('current_query')) and normalize_query(row.get('current_query')) == normalize_query(row.get('previous_query')))

def rows_by_session(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row['session_id'])].append(row)
    for session_id in grouped:
        grouped[session_id] = sorted(grouped[session_id], key=lambda item: int(item['turn_position']))
    return grouped

def prior_click_count(row: dict[str, Any], grouped: dict[str, list[dict[str, Any]]], window: int=2) -> int:
    position = int(row['turn_position'])
    previous = [item for item in grouped[str(row['session_id'])] if int(item['turn_position']) < position][-window:]
    return sum((len(item['clicked_ranks']) for item in previous))

def original_click_ranks(output: dict[str, Any] | None, row: dict[str, Any]) -> list[int]:
    depth = int(row['serp_result_count'])
    standard = standard_output(output)
    raw = standard.get('predicted_raw_ranks_one_based') or standard.get('predicted_ranks') or []
    return sorted({int(rank) for rank in raw if 1 <= int(rank) <= depth})

def per_result_features(output: dict[str, Any] | None, row: dict[str, Any]) -> list[dict[str, Any]]:
    depth = int(row['serp_result_count'])
    payload = click_api_payload(output)
    features: list[dict[str, Any]] = []
    for item in payload.get('per_result') or []:
        if not isinstance(item, dict):
            continue
        try:
            rank = int(item.get('rank'))
        except (TypeError, ValueError):
            continue
        if 1 <= rank <= depth:
            features.append({'rank': rank, 'relevance': str(item.get('relevance') or '').lower(), 'evidence': str(item.get('evidence') or '').lower(), 'novelty': str(item.get('novelty') or '').lower(), 'slot': str(item.get('slot') or '').lower(), 'decision': str(item.get('decision') or '').lower()})
    if features:
        seen = {item['rank'] for item in features}
        features.extend(({'rank': rank, 'relevance': '', 'evidence': '', 'novelty': '', 'slot': '', 'decision': 'skip'} for rank in range(1, depth + 1) if rank not in seen))
        return sorted(features, key=lambda item: item['rank'])
    original = set(original_click_ranks(output, row))
    return [{'rank': rank, 'relevance': 'medium' if rank in original else '', 'evidence': 'usable' if rank in original else '', 'novelty': 'new', 'slot': '', 'decision': 'click' if rank in original else 'skip'} for rank in range(1, depth + 1)]

def low_new_evidence(output: dict[str, Any] | None, row: dict[str, Any]) -> bool:
    features = per_result_features(output, row)
    if not features:
        return True
    strong_new = [item for item in features[:3] if item['evidence'] in {'strong', 'usable'} and item['novelty'] != 'repeated' and (item['relevance'] in {'high', 'medium'})]
    return len(strong_new) == 0

def stop_pred(output: dict[str, Any] | None) -> int:
    try:
        return int(standard_output(output).get('s2d_plus_g2_stop_prediction') or 0)
    except (TypeError, ValueError):
        return 0

def semantic_depth_score(row: dict[str, Any], original_stop: dict[str, Any] | None, no_progress_stop: dict[str, Any] | None, click_output: dict[str, Any] | None, grouped: dict[str, list[dict[str, Any]]]) -> float:
    position = int(row['turn_position'])
    score = 1.15 * stop_pred(no_progress_stop) + 0.85 * stop_pred(original_stop)
    if position >= 4:
        score += 1.85
    if position >= 5:
        score += 0.55
    if position >= 6:
        score += 0.25
    if repeated_query(row):
        score += 0.35
    previous_clicks = prior_click_count(row, grouped, window=2)
    if previous_clicks >= 3:
        score += 0.35
    elif previous_clicks == 0 and position < 4:
        score -= 0.25
    if low_new_evidence(click_output, row):
        score += 0.25 if position >= 4 else -0.15
    if len(original_click_ranks(click_output, row)) >= 4 and position >= 4:
        score += 0.15
    if position < 3:
        score -= 1.25
    return score
