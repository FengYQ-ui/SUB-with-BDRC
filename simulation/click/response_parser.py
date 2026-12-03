from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import copy
import json
import math
import re
from collections.abc import Mapping
from typing import Any
JUDGMENT_KEYS = ('rank', 'need_match', 'opening_reason', 'history_effect', 'opening_score')
SCORE_MIN = -3.0
SCORE_MAX = 3.0

def parse_json_object(raw_text: str) -> tuple[dict[str, Any] | None, bool]:
    text = str(raw_text or '').strip()
    try:
        value = json.loads(text)
        return (value if isinstance(value, dict) else None, False)
    except json.JSONDecodeError:
        candidate = re.sub('^```(?:json)?', '', text, flags=re.I).strip()
        candidate = re.sub('```$', '', candidate).strip()
        try:
            value = json.loads(candidate)
            return (value if isinstance(value, dict) else None, True)
        except json.JSONDecodeError:
            return (None, True)

def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and (not isinstance(value, bool)) and math.isfinite(float(value))

def at_most_one_decimal(value: float) -> bool:
    quantized = round(float(value), 1)
    return math.isclose(float(value), quantized, rel_tol=0.0, abs_tol=1e-08)

def _required_string(item: Mapping[str, Any], key: str, errors: list[str], prefix: str) -> None:
    if not isinstance(item.get(key), str) or not str(item.get(key)).strip():
        errors.append(f'{prefix}.{key}:required_nonempty_string')

def validate_judgments(payload: Mapping[str, Any], visible_ranks: list[int]) -> list[str]:
    errors: list[str] = []
    if set(payload) != {'result_judgments'}:
        errors.append('root:wrong_keys')
    judgments = payload.get('result_judgments')
    if not isinstance(judgments, list):
        errors.append('result_judgments:wrong_type')
        return errors
    ranks: list[Any] = []
    for index, item in enumerate(judgments):
        prefix = f'result_judgments[{index}]'
        if not isinstance(item, Mapping) or set(item) != set(JUDGMENT_KEYS):
            errors.append(f'{prefix}:wrong_keys')
            continue
        rank = item.get('rank')
        ranks.append(rank)
        if type(rank) is not int or rank < 1:
            errors.append(f'{prefix}.rank:invalid')
        for key in ('need_match', 'opening_reason', 'history_effect'):
            _required_string(item, key, errors, prefix)
        score = item.get('opening_score')
        if isinstance(score, bool) or not _finite_number(score):
            errors.append(f'{prefix}.opening_score:finite_number')
            continue
        number = float(score)
        if not SCORE_MIN <= number <= SCORE_MAX:
            errors.append(f'{prefix}.opening_score:range')
        if not at_most_one_decimal(number):
            errors.append(f'{prefix}.opening_score:max_one_decimal')
    if ranks != list(visible_ranks):
        errors.append('result_judgments:rank_coverage_or_order')
    if all((type(rank) is int for rank in ranks)) and len(ranks) != len(set(ranks)):
        errors.append('result_judgments:duplicate_rank')
    extra = [rank for rank in ranks if type(rank) is int and rank not in set(visible_ranks)]
    missing = [rank for rank in visible_ranks if rank not in set(ranks)]
    if extra:
        errors.append('result_judgments:extra_rank')
    if missing:
        errors.append('result_judgments:missing_rank')
    return errors

def parse_response(raw_text: str, visible_ranks: list[int]) -> dict[str, Any]:
    payload, format_repair = parse_json_object(raw_text)
    if payload is None:
        return {'parse_success': False, 'parse_status': 'not_json_object', 'format_repair_used': format_repair, 'errors': ['root:not_json_object'], 'raw_output': None, 'output': None}
    errors = validate_judgments(payload, visible_ranks)
    if errors:
        return {'parse_success': False, 'parse_status': 'failed_validation', 'format_repair_used': format_repair, 'errors': errors, 'raw_output': copy.deepcopy(payload), 'output': None}
    judgments = [{'rank': int(item['rank']), 'need_match': str(item['need_match']).strip(), 'opening_reason': str(item['opening_reason']).strip(), 'history_effect': str(item['history_effect']).strip(), 'opening_score': float(item['opening_score'])} for item in payload['result_judgments']]
    judgments.sort(key=lambda item: item['rank'])
    return {'parse_success': True, 'parse_status': 'success', 'format_repair_used': format_repair, 'errors': [], 'raw_output': copy.deepcopy(payload), 'output': {'result_judgments': judgments}}
