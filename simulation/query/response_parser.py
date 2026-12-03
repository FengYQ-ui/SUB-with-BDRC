from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import re
from typing import Any
SYNTAX_TYPES = {'add', 'delete', 'change', 'repeat', 'other'}
FORBIDDEN_OUTPUT_FIELDS = ['Progress', 'progress_summary', 'acquired_information', 'current_gap', 'information_gap', 'next_search_goal', 'cognitive_state', 'Cognitive state', 'intent_type', 'Intent type']

def clean_prediction_text(value: Any) -> str:
    text = '' if value is None else str(value).strip()
    return re.sub('^[`\'\\"]+|[`\'\\"]+$', '', text).strip()

def extract_labeled_field(raw_text: str | None, field: str, next_fields: list[str]) -> str | None:
    if not raw_text:
        return None
    text = str(raw_text).strip()
    line_pattern = re.compile(f'^\\s*{re.escape(field)}\\s*[:：锛歖]\\s*(.*)$', flags=re.IGNORECASE)
    for line in text.splitlines():
        match = line_pattern.match(line)
        if match:
            return clean_prediction_text(match.group(1))
    next_pattern = '|'.join((re.escape(item) for item in next_fields))
    if next_fields:
        pattern = f'{re.escape(field)}\\s*[:：锛歖]\\s*(.*?)(?=(?:{next_pattern})\\s*[:：锛歖]|$)'
    else:
        pattern = f'{re.escape(field)}\\s*[:：锛歖]\\s*(.*?)$'
    match = re.search(pattern, text, flags=re.IGNORECASE | re.S)
    return clean_prediction_text(match.group(1)) if match else None

def output_field_hits(raw_text: str | None, fields: list[str]) -> list[str]:
    text = str(raw_text or '')
    return [field for field in fields if re.search(f'^\\s*{re.escape(field)}\\s*[:：锛歖]', text, flags=re.IGNORECASE | re.MULTILINE)]

def normalize_syntax(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = re.sub('[\\s_-]+', ' ', str(value).strip('`\'" ').lower())
    return normalized if normalized in SYNTAX_TYPES else None

def parse_syntax_only_query(raw_text: str | None) -> dict[str, Any]:
    fields = ['Syntactic type', 'Rationale', 'Query']
    values = {field: extract_labeled_field(raw_text, field, fields[index + 1:]) for index, field in enumerate(fields)}
    query = values.get('Query') or ''
    syntax_raw = values.get('Syntactic type')
    syntax_type = normalize_syntax(syntax_raw)
    forbidden = output_field_hits(raw_text, FORBIDDEN_OUTPUT_FIELDS)
    missing = [field for field in fields if not values.get(field)]
    invalid = [{'field': 'Syntactic type', 'value': syntax_raw}] if syntax_raw and syntax_type is None else []
    errors: list[str] = []
    if missing:
        errors.append('missing_fields:' + ','.join(missing))
    if invalid:
        errors.append('invalid_syntax_type:' + str(syntax_raw))
    if forbidden:
        errors.append('forbidden_fields:' + ','.join(forbidden))
    format_success = not missing and (not forbidden)
    label_success = syntax_type is not None
    return {'task_type': 'query', 'variant': 'syntax_only_query', 'parse_success': bool(query) and format_success and label_success, 'format_parse_success': format_success, 'label_parse_success': label_success, 'prediction': query, 'query': query, 'empty_prediction': not bool(query), 'syntax_type_raw': syntax_raw, 'syntax_type': syntax_type, 'syntactic_type': syntax_type, 'syntax_type_parse_success': label_success, 'invalid_labels': invalid, 'invalid_syntax_type': syntax_raw if syntax_raw and syntax_type is None else None, 'rationale': values.get('Rationale'), 'rationale_parse_success': bool(values.get('Rationale')), 'missing_fields': missing, 'forbidden_fields': forbidden, 'error': ';'.join(errors) if errors else None}
