from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Parsers for need-record and stop-decision JSON."""
import re
from collections.abc import Mapping, Sequence
from typing import Any
from simulation.support.stop_processing.parser import parse_json_object
NEED_KEYS = ('session_need', 'current_focus', 'expected_answer', 'uncertain_points', 'updates')
STOP_KEYS = ('decision', 'reason', 'evidence_ids')
DECISIONS = {'STOP', 'CONTINUE'}
MAX_SHORT_FIELD_SENTENCES = 2
MAX_UNCERTAIN_POINTS = 3
MAX_UPDATES = 3
MAX_REASON_SENTENCES = 2

def sentence_count(text: Any) -> int:
    value = str(text or '').strip()
    if not value:
        return 0
    parts = re.split('[.!?。！？]+', value)
    return len([part for part in parts if part.strip()])

def _string_list(value: Any, field: str, errors: list[str]) -> list[str]:
    if not isinstance(value, list):
        errors.append(f'{field}:not_list')
        return []
    items: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            errors.append(f'{field}[{index}]:not_nonempty_string')
            continue
        items.append(item.strip())
    if len(items) != len(set(items)):
        errors.append(f'{field}:duplicate')
    return items

def _validate_evidence_ids(evidence_ids: Sequence[str], allowed: set[str] | None, field: str) -> dict[str, Any]:
    unknown = [item for item in evidence_ids if allowed is not None and item not in allowed]
    return {'n': len(evidence_ids), 'unknown': unknown, 'all_allowed': not unknown, 'field': field}

def parse_need_record(raw_text: str, *, allowed_evidence_ids: set[str] | None=None) -> dict[str, Any]:
    payload, repaired = parse_json_object(raw_text)
    errors: list[str] = []
    flags: list[str] = []
    if payload is None:
        return {'parse_success': False, 'parse_status': 'json_parse_error', 'format_repair_used': repaired, 'errors': ['root:not_json_object'], 'quality_flags': [], 'output': None, 'evidence_audit': None}
    extra = sorted(set(payload) - set(NEED_KEYS))
    missing = [key for key in NEED_KEYS if key not in payload]
    if extra:
        errors.append(f'root:unexpected_fields:{extra}')
    if missing:
        errors.append(f'root:missing_fields:{missing}')
    for key in ('session_need', 'current_focus', 'expected_answer'):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            errors.append(f'{key}:required_string')
        elif sentence_count(value) > MAX_SHORT_FIELD_SENTENCES:
            flags.append(f'{key}:more_than_{MAX_SHORT_FIELD_SENTENCES}_sentences')
    uncertain = payload.get('uncertain_points')
    if not isinstance(uncertain, list) or any((not isinstance(item, str) for item in uncertain)):
        errors.append('uncertain_points:must_be_string_list')
        uncertain_items: list[str] = []
    else:
        uncertain_items = [str(item) for item in uncertain]
        if len(uncertain_items) > MAX_UNCERTAIN_POINTS:
            flags.append('uncertain_points:more_than_3')
    updates = payload.get('updates')
    parsed_updates: list[dict[str, Any]] = []
    evidence_audits: list[dict[str, Any]] = []
    if not isinstance(updates, list):
        errors.append('updates:not_list')
    else:
        if len(updates) > MAX_UPDATES:
            flags.append('updates:more_than_3')
        for index, item in enumerate(updates):
            prefix = f'updates[{index}]'
            if not isinstance(item, Mapping) or set(item) != {'change', 'evidence_ids'}:
                errors.append(f'{prefix}:wrong_keys')
                continue
            if not isinstance(item.get('change'), str) or not str(item.get('change')).strip():
                errors.append(f'{prefix}.change:required_string')
            evidence_ids = _string_list(item.get('evidence_ids'), f'{prefix}.evidence_ids', errors)
            audit = _validate_evidence_ids(evidence_ids, allowed_evidence_ids, f'{prefix}.evidence_ids')
            if not audit['all_allowed']:
                flags.append(f'{prefix}.evidence_ids:unknown')
            evidence_audits.append(audit)
            parsed_updates.append({'change': str(item.get('change') or '').strip(), 'evidence_ids': evidence_ids})
    output = None
    if not errors:
        output = {'session_need': str(payload.get('session_need')).strip(), 'current_focus': str(payload.get('current_focus')).strip(), 'expected_answer': str(payload.get('expected_answer')).strip(), 'uncertain_points': uncertain_items, 'updates': parsed_updates}
    return {'parse_success': not errors, 'parse_status': 'success' if not errors else 'failed_validation', 'format_repair_used': repaired, 'errors': errors, 'quality_flags': flags, 'output': output, 'evidence_audit': evidence_audits}

def parse_stop_decision(raw_text: str, *, allowed_evidence_ids: set[str] | None=None) -> dict[str, Any]:
    payload, repaired = parse_json_object(raw_text)
    errors: list[str] = []
    flags: list[str] = []
    if payload is None:
        return {'parse_success': False, 'parse_status': 'json_parse_error', 'format_repair_used': repaired, 'errors': ['root:not_json_object'], 'quality_flags': [], 'output': None, 'decision': None, 'predicted_stop': None, 'evidence_audit': None}
    extra = sorted(set(payload) - set(STOP_KEYS))
    missing = [key for key in STOP_KEYS if key not in payload]
    if extra:
        errors.append(f'root:unexpected_fields:{extra}')
    if missing:
        errors.append(f'root:missing_fields:{missing}')
    decision = payload.get('decision')
    if decision not in DECISIONS:
        errors.append('decision:invalid')
        decision = None
    reason = payload.get('reason')
    if not isinstance(reason, str) or not reason.strip():
        errors.append('reason:required_string')
        reason_text = ''
    else:
        reason_text = reason.strip()
        if sentence_count(reason_text) > MAX_REASON_SENTENCES:
            flags.append('reason:more_than_2_sentences')
    evidence_ids = _string_list(payload.get('evidence_ids'), 'evidence_ids', errors)
    audit = _validate_evidence_ids(evidence_ids, allowed_evidence_ids, 'evidence_ids')
    if not audit['all_allowed']:
        flags.append('evidence_ids:unknown')
    output = None
    if not errors:
        output = {'decision': decision, 'reason': reason_text, 'evidence_ids': evidence_ids}
    return {'parse_success': not errors, 'parse_status': 'success' if not errors else 'failed_validation', 'format_repair_used': repaired, 'errors': errors, 'quality_flags': flags, 'output': output, 'decision': decision if not errors else None, 'predicted_stop': int(decision == 'STOP') if decision is not None and (not errors) else None, 'evidence_audit': audit}
