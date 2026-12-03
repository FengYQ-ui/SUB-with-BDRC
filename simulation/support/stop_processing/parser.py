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
ROOT_KEYS = ('processing_effort', 'effort_basis', 'continuation_benefit', 'benefit_basis')
G_MIN, G_MAX = (0.0, 3.0)
V_MIN, V_MAX = (0.0, 3.0)

def _strip_trailing_commas(text: str) -> str:
    """Remove commas that appear immediately before } or ], ignoring commas inside strings."""
    out: list[str] = []
    in_string = False
    escape = False
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if in_string:
            out.append(char)
            if escape:
                escape = False
            elif char == '\\':
                escape = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            out.append(char)
            index += 1
            continue
        if char == ',':
            lookahead = index + 1
            while lookahead < length and text[lookahead] in ' \t\r\n':
                lookahead += 1
            if lookahead < length and text[lookahead] in '}]':
                index += 1
                continue
        out.append(char)
        index += 1
    return ''.join(out)

def parse_json_object(raw_text: str) -> tuple[dict[str, Any] | None, bool]:
    text = str(raw_text or '').strip()
    try:
        value = json.loads(text)
        return (value if isinstance(value, dict) else None, False)
    except json.JSONDecodeError:
        pass
    fenced = re.sub('^```(?:json)?', '', text, flags=re.I).strip()
    fenced = re.sub('```$', '', fenced).strip()
    candidates = [fenced, _strip_trailing_commas(fenced), _strip_trailing_commas(text)]
    seen: set[str] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        try:
            value = json.loads(candidate)
            return (value if isinstance(value, dict) else None, True)
        except json.JSONDecodeError:
            continue
    return (None, True)

def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and (not isinstance(value, bool)) and math.isfinite(float(value))

def at_most_one_decimal(value: float) -> bool:
    quantized = round(float(value), 1)
    return math.isclose(float(value), quantized, rel_tol=0.0, abs_tol=1e-08)

def _string_field(payload: Mapping[str, Any], key: str, *, errors: list[str]) -> str | None:
    value = payload.get(key)
    if not isinstance(value, str):
        errors.append(f'{key}:required_string')
        return None
    text = value.strip()
    if not text:
        errors.append(f'{key}:required_nonempty_string')
        return None
    return text

def _score_field(payload: Mapping[str, Any], key: str, *, low: float, high: float, errors: list[str]) -> float | None:
    value = payload.get(key)
    if isinstance(value, str):
        errors.append(f'{key}:numeric_string_rejected')
        return None
    if isinstance(value, bool) or not _finite_number(value):
        errors.append(f'{key}:finite_number')
        return None
    number = float(value)
    if not low <= number <= high:
        errors.append(f'{key}:range')
        return None
    if not at_most_one_decimal(number):
        errors.append(f'{key}:max_one_decimal')
        return None
    return number

def human_review_flags(output: Mapping[str, Any]) -> list[str]:
    flags: list[str] = []
    if float(output.get('processing_effort', 0.0)) == 0.0:
        flags.append('zero_processing_effort')
    if float(output.get('continuation_benefit', 0.0)) == 0.0:
        flags.append('zero_continuation_benefit')
    return flags

def validate_payload(payload: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    if set(payload) != set(ROOT_KEYS):
        errors.append('root:wrong_keys')
    _score_field(payload, 'processing_effort', low=G_MIN, high=G_MAX, errors=errors)
    _string_field(payload, 'effort_basis', errors=errors)
    _score_field(payload, 'continuation_benefit', low=V_MIN, high=V_MAX, errors=errors)
    _string_field(payload, 'benefit_basis', errors=errors)
    return errors

def parse_response(raw_text: str) -> dict[str, Any]:
    payload, format_repair = parse_json_object(raw_text)
    if payload is None:
        return {'parse_success': False, 'parse_status': 'not_json_object', 'format_repair_used': format_repair, 'errors': ['root:not_json_object'], 'raw_output': None, 'output': None, 'human_review_flags': []}
    errors = validate_payload(payload)
    if errors:
        return {'parse_success': False, 'parse_status': 'failed_validation', 'format_repair_used': format_repair, 'errors': errors, 'raw_output': copy.deepcopy(payload), 'output': None, 'human_review_flags': []}
    output = {'processing_effort': float(payload['processing_effort']), 'effort_basis': str(payload['effort_basis']).strip(), 'continuation_benefit': float(payload['continuation_benefit']), 'benefit_basis': str(payload['benefit_basis']).strip()}
    return {'parse_success': True, 'parse_status': 'success', 'format_repair_used': format_repair, 'errors': [], 'raw_output': copy.deepcopy(payload), 'output': output, 'human_review_flags': human_review_flags(output)}
