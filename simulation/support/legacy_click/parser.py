from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import json
import re
from collections.abc import Mapping
from typing import Any

def parse_json_like(raw_text: Any) -> Mapping[str, Any] | None:
    text = str(raw_text or '').strip()
    if text.startswith('```'):
        text = re.sub('^```(?:json)?', '', text, flags=re.I).strip()
        text = re.sub('```$', '', text).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        starts = [index for index in (text.find('{'), text.find('[')) if index >= 0]
        end = max(text.rfind('}'), text.rfind(']'))
        if not starts or end <= min(starts):
            return None
        try:
            value = json.loads(text[min(starts):end + 1])
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, Mapping) else None

def effective_raw_response(record: Mapping[str, Any]) -> str:
    if record.get('repair_attempted') and record.get('repair_consistency_success'):
        return str(record.get('repair_raw_output') or '')
    return str(record.get('initial_raw_output') or record.get('raw_response') or '')

def validate_stage1(payload: Mapping[str, Any], visible_ranks: list[int], schema: Mapping[str, Any]) -> None:
    if set(payload) != {'per_result', 'candidate_pool', 'candidate_summary'}:
        raise ValueError('Stage 1 top-level keys do not match frozen schema')
    if not isinstance(payload['per_result'], list):
        raise ValueError('Stage 1 per_result must be a list')
    if not isinstance(payload['candidate_pool'], list):
        raise ValueError('Stage 1 candidate_pool must be a list')
    if not isinstance(payload['candidate_summary'], str) or not payload['candidate_summary']:
        raise ValueError('Stage 1 candidate_summary must be non-empty')
    required = {'rank', 'relevance', 'evidence', 'novelty', 'contribution_type', 'candidate_strength', 'candidate_status', 'reason'}
    enums = {'relevance': {'high', 'medium', 'low'}, 'evidence': {'strong', 'usable', 'weak', 'none'}, 'novelty': {'new', 'repeated', 'unclear'}, 'contribution_type': {'direct', 'specific_detail', 'complementary', 'comparison', 'confirmation', 'limited'}, 'candidate_strength': {'strong', 'possible', 'unlikely'}, 'candidate_status': {'candidate', 'exclude'}}
    for item in payload['per_result']:
        if not isinstance(item, Mapping) or set(item) != required:
            raise ValueError('Stage 1 per_result keys do not match frozen schema')
        if type(item['rank']) is not int or item['rank'] < 1:
            raise ValueError('Stage 1 rank must be a positive integer')
        if not isinstance(item['reason'], str) or not item['reason']:
            raise ValueError('Stage 1 reason must be non-empty')
        for key, allowed in enums.items():
            if item[key] not in allowed:
                raise ValueError(f'Stage 1 invalid {key}: {item[key]}')
        expected_status = 'candidate' if item['candidate_strength'] in {'strong', 'possible'} else 'exclude'
        if item['candidate_status'] != expected_status:
            raise ValueError('Stage 1 strength/status inconsistency')
    per_result = payload['per_result']
    ranks = [item['rank'] for item in per_result]
    if ranks != visible_ranks:
        raise ValueError(f'Stage 1 ranks must equal visible ranks: {ranks}')
    if len(ranks) != len(set(ranks)):
        raise ValueError('Stage 1 duplicate ranks')
    pool = payload['candidate_pool']
    expected = sorted((item['rank'] for item in per_result if item['candidate_status'] == 'candidate'))
    if pool != expected:
        raise ValueError(f'Stage 1 candidate_pool mismatch: {pool} != {expected}')

def parse_stage1(raw_text: Any, visible_ranks: list[int], schema: Mapping[str, Any]) -> dict[str, Any]:
    payload = parse_json_like(raw_text)
    if payload is None:
        return {'parse_success': False, 'output': None, 'errors': ['no_json_object']}
    try:
        validate_stage1(payload, visible_ranks, schema)
        return {'parse_success': True, 'output': dict(payload), 'errors': []}
    except Exception as exc:
        return {'parse_success': False, 'output': dict(payload), 'errors': [str(exc)]}

def validate_stage2(payload: Mapping[str, Any], candidate_pool: list[int], schema: Mapping[str, Any]) -> None:
    if set(payload) != {'candidate_assessments', 'behavior_summary'}:
        raise ValueError('Stage 2 top-level keys do not match frozen schema')
    if not isinstance(payload['candidate_assessments'], list):
        raise ValueError('Stage 2 candidate_assessments must be a list')
    if not isinstance(payload['behavior_summary'], str) or not payload['behavior_summary']:
        raise ValueError('Stage 2 behavior_summary must be non-empty')
    required = {'rank', 'examination_likelihood', 'behavioral_attractiveness', 'marginal_value', 'behavioral_priority', 'click_propensity_score', 'score_confidence', 'reason'}
    levels = {'high', 'medium', 'low'}
    for item in payload['candidate_assessments']:
        if not isinstance(item, Mapping) or set(item) != required:
            raise ValueError('Stage 2 assessment keys do not match frozen schema')
        if type(item['rank']) is not int or item['rank'] < 1:
            raise ValueError('Stage 2 rank must be a positive integer')
        if type(item['click_propensity_score']) is not int or not 0 <= item['click_propensity_score'] <= 10:
            raise ValueError('Stage 2 score must be an integer within 0..10')
        for key in ('examination_likelihood', 'behavioral_attractiveness', 'marginal_value', 'behavioral_priority', 'score_confidence'):
            if item[key] not in levels:
                raise ValueError(f'Stage 2 invalid {key}: {item[key]}')
        if not isinstance(item['reason'], str) or not item['reason']:
            raise ValueError('Stage 2 reason must be non-empty')
    assessments = payload['candidate_assessments']
    ranks = [item['rank'] for item in assessments]
    if ranks != candidate_pool:
        raise ValueError(f'candidate_assessments must exactly follow candidate_pool; expected={candidate_pool}, actual={ranks}')
    if len(ranks) != len(set(ranks)):
        raise ValueError('Stage 2 duplicate ranks')

def parse_stage2(raw_text: Any, candidate_pool: list[int], schema: Mapping[str, Any]) -> dict[str, Any]:
    payload = parse_json_like(raw_text)
    if payload is None:
        return {'parse_success': False, 'output': None, 'errors': ['no_json_object']}
    try:
        validate_stage2(payload, candidate_pool, schema)
        return {'parse_success': True, 'output': dict(payload), 'errors': []}
    except Exception as exc:
        return {'parse_success': False, 'output': dict(payload), 'errors': [str(exc)]}

def repair_prompt(stage: str, raw: str, schema: Mapping[str, Any], errors: list[str]) -> str:
    return '\n'.join([f'Repair only JSON, Schema, or consistency errors in {stage}.', 'Keep the original behavioral judgments and scores unchanged whenever present.', 'Return strict JSON only, with no markdown or explanation.', '', 'Original output:', raw, '', 'Required JSON Schema:', json.dumps(schema, ensure_ascii=False, indent=2), '', 'Validator errors:', json.dumps(errors, ensure_ascii=False, indent=2)])
