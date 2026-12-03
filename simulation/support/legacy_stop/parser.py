from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import json
import re
from typing import Any

def clean_text(value: Any) -> str:
    return '' if value is None else str(value).strip()

def parse_json_like(raw_text: str | None) -> Any:
    text = clean_text(raw_text)
    if not text:
        return None
    candidate = text
    if candidate.startswith('```'):
        candidate = re.sub('^```(?:json)?', '', candidate, flags=re.I).strip()
        candidate = re.sub('```$', '', candidate).strip()
    try:
        return json.loads(candidate)
    except Exception:
        starts = [i for i in (candidate.find('{'), candidate.find('[')) if i >= 0]
        end = max(candidate.rfind('}'), candidate.rfind(']'))
        if not starts or end <= min(starts):
            return None
        try:
            return json.loads(candidate[min(starts):end + 1])
        except Exception:
            return None

def stop_value_from_any(value: Any) -> tuple[int | None, bool]:
    if value is None:
        return (None, False)
    if isinstance(value, bool):
        return (int(value), True)
    try:
        number = int(value)
        if number in {0, 1}:
            return (number, True)
    except Exception:
        pass
    if isinstance(value, dict):
        for key in ('decision', 'stop', 'prediction', 'answer', '判断'):
            if key in value:
                return stop_value_from_any(value[key])
        return (None, False)
    text = clean_text(value).lower()
    labeled = re.findall('(?:decision|prediction|answer|判断)\\s*[:：]\\s*([^\\n\\r]+)', text, flags=re.I)
    if labeled:
        return stop_value_from_any(labeled[-1])
    hits: list[tuple[int, int]] = []
    for token in ('停止搜索', '结束搜索', 'stop search', 'stop'):
        index = text.rfind(token)
        if index >= 0:
            hits.append((index, 1))
    for token in ('继续搜索', 'continue search', 'keep searching', 'continue'):
        index = text.rfind(token)
        if index >= 0:
            hits.append((index, 0))
    return (sorted(hits)[-1][1], True) if hits else (None, False)

def parse_stop(raw_text: str | None, turn_position: int, *, forbid_progress_keys: bool) -> dict[str, Any]:
    payload = parse_json_like(raw_text)
    forbidden_keys = {'progress', 'coverage', 'gap', 'stage', 'evidence_sufficiency'}
    forbidden = sorted({str(key).strip().lower() for key in payload} & forbidden_keys) if isinstance(payload, dict) and forbid_progress_keys else []
    prediction, recognized = stop_value_from_any(payload)
    if not recognized:
        prediction, recognized = stop_value_from_any(raw_text)
    g2_applied = prediction == 1 and turn_position < 2
    g2_prediction = 0 if g2_applied else prediction
    success = bool(recognized and prediction is not None and (not forbidden))
    return {'parse_success': success, 'prediction': prediction, 's2d_plus_g2_stop_prediction': g2_prediction, 'g2_override': g2_applied, 'forbidden_no_progress_keys': forbidden, 'error': None if success else 'forbidden_no_progress_keys:' + ','.join(forbidden) if forbidden else 'no_stop_decision_found'}

def parse_auxiliary_click(raw_text: str | None, depth: int) -> dict[str, Any]:
    payload = parse_json_like(raw_text)
    if not isinstance(payload, dict):
        return {'parse_success': False, 'payload': {}, 'predicted_ranks': []}
    raw_ranks = payload.get('final_clicks')
    if not isinstance(raw_ranks, list):
        return {'parse_success': False, 'payload': payload, 'predicted_ranks': []}
    ranks = sorted({int(rank) for rank in raw_ranks if str(rank).lstrip('-').isdigit() and 1 <= int(rank) <= depth})
    invalid = [rank for rank in raw_ranks if not str(rank).lstrip('-').isdigit() or not 1 <= int(rank) <= depth]
    return {'parse_success': not invalid, 'payload': payload, 'predicted_ranks': ranks, 'invalid_ranks': invalid}
