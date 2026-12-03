from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any
from data.adapter import sample_id
from simulation.support.stop_processing.prompt_builder import MATERIAL_COUNT_SOURCE, MATERIAL_SCOPE, MATERIAL_UNIT, turn_material
PREFIX_BLOCKED = 'blocked_by_earlier_incomplete_turn'

def parsed_scores(item: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(item, Mapping):
        return None
    output = item.get('output') or (item.get('parsed') or {}).get('output')
    if not item.get('parse_success', bool(output)) or not isinstance(output, Mapping):
        return None
    try:
        g_t = float(output['processing_effort'])
        v_t = float(output['continuation_benefit'])
    except (KeyError, TypeError, ValueError):
        return None
    return {'g_t': g_t, 'v_t': v_t, 'effort_basis': str(output.get('effort_basis') or '').strip(), 'benefit_basis': str(output.get('benefit_basis') or '').strip(), 'human_review_flags': item.get('human_review_flags') or [], 'prompt_file_sha256': item.get('prompt_file_sha256'), 'request_hash': item.get('request_hash')}

def accumulate_session_features(rows: Sequence[Mapping[str, Any]], parsed_by_id: Mapping[str, Mapping[str, Any]], *, expected_ids: Sequence[str] | None=None) -> dict[str, Any]:
    """Rebuild M_t and G_t from per-turn increments.

    Historical totals are never re-added. A failed or missing prefix turn blocks
    later official cumulative features until that turn is filled and this function
    is run again. v_t is the current-turn continuation benefit and is not summed.
    Missing observations are not treated as empty material. Failed LLM outputs
    are not treated as continue.
    """
    ordered = list(rows)
    required = list(expected_ids) if expected_ids is not None else [sample_id(row) for row in ordered]
    by_session: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in ordered:
        by_session[str(row['session_id'])].append(row)
    features: list[dict[str, Any]] = []
    materials: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    complete_ids: list[str] = []
    failed_ids: list[str] = []
    blocked_ids: list[str] = []
    unavailable_ids: list[str] = []
    for session_id in sorted(by_session, key=lambda key: ordered.index(by_session[key][0])):
        turns = sorted(by_session[session_id], key=lambda item: int(item['turn_position']))
        positions = [int(item['turn_position']) for item in turns]
        expected_positions = list(range(1, len(turns) + 1))
        if positions != expected_positions:
            for row in turns:
                target_id = sample_id(row)
                issues.append({'target_id': target_id, 'session_id': session_id, 'turn_position': int(row['turn_position']), 'reason': 'session_turn_positions_are_not_a_contiguous_prefix'})
                failed_ids.append(target_id)
            continue
        M_t = 0
        G_t = 0.0
        prefix_ok = True
        for row in turns:
            target_id = sample_id(row)
            material = turn_material(row)
            materials.append({'target_id': target_id, 'session_id': session_id, 'turn_position': int(row['turn_position']), **material})
            parsed = parsed_scores(parsed_by_id.get(target_id))
            if material.get('availability') != 'observed' or not material.get('material_countable'):
                prefix_ok = False
                unavailable_ids.append(target_id)
                failed_ids.append(target_id)
                issues.append({'target_id': target_id, 'session_id': session_id, 'turn_position': int(row['turn_position']), 'reason': 'missing_observation_not_treated_as_empty'})
                continue
            if parsed is None:
                prefix_ok = False
                failed_ids.append(target_id)
                issues.append({'target_id': target_id, 'session_id': session_id, 'turn_position': int(row['turn_position']), 'reason': 'llm_output_missing_or_invalid', 'failed_does_not_default_continue': True})
                continue
            if not prefix_ok:
                blocked_ids.append(target_id)
                issues.append({'target_id': target_id, 'session_id': session_id, 'turn_position': int(row['turn_position']), 'reason': PREFIX_BLOCKED, 'later_success_preserved_until_rebuild': True})
                continue
            m_t = int(material['m_t'])
            g_t = float(parsed['g_t'])
            v_t = float(parsed['v_t'])
            M_t += m_t
            G_t += g_t
            record = {'target_id': target_id, 'dataset_id': row.get('dataset_id') or 'userstudy', 'session_id': session_id, 'turn_id': row.get('turn_id'), 'turn_position': int(row['turn_position']), 'm_t': m_t, 'g_t': g_t, 'v_t': v_t, 'M_t': int(M_t), 'G_t': float(G_t), 'continuation_benefit': v_t, 'processing_effort': g_t, 'effort_basis': parsed['effort_basis'], 'benefit_basis': parsed['benefit_basis'], 'true_stop': int(row['stop_label']), 'prefix_complete': True, 'material_unit': MATERIAL_UNIT, 'material_source': MATERIAL_COUNT_SOURCE, 'material_scope': MATERIAL_SCOPE, 'v_t_not_accumulated': True, 'increments_only': True, 'human_review_flags': parsed['human_review_flags'], 'prompt_file_sha256': parsed.get('prompt_file_sha256'), 'request_hash': parsed.get('request_hash')}
            features.append(record)
            complete_ids.append(target_id)
    by_id = {item['target_id']: item for item in features}
    ordered_features = [by_id[target_id] for target_id in required if target_id in by_id]
    missing = [target_id for target_id in required if target_id not in by_id]
    extra = sorted(set(by_id) - set(required))
    complete = not issues and (not missing) and (not extra) and (len(ordered_features) == len(required))
    return {'complete': complete, 'samples': ordered_features, 'materials': materials, 'issues': issues, 'complete_target_ids': complete_ids, 'failed_target_ids': failed_ids, 'blocked_target_ids': blocked_ids, 'unavailable_observation_target_ids': unavailable_ids, 'missing_target_ids': missing, 'extra_target_ids': extra, 'n_expected': len(required), 'n_valid': len(ordered_features), 'rebuilds_from_increments': True, 'does_not_readd_historical_totals': True, 'v_t_not_accumulated': True, 'missing_observation_not_treated_as_empty': True, 'failed_does_not_default_continue': True, 'later_success_preserved_until_rebuild': True}
