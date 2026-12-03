from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from collections import defaultdict
from collections.abc import Mapping
from typing import Any
from data.preparation.tiangong_qref.adapter import CLICK_INELIGIBILITY_REASONS, EXCLUSION_REASONS
REQUIRED_ROW_FIELDS = {'schema_version', 'dataset_id', 'sample_id', 'session_id', 'turn_id', 'original_turn_position', 'turn_position', 'history_gap', 'task', 'task_available', 'task_provenance', 'current_query', 'visible_history', 'stored_serp', 'click_labels', 'query_evaluation_eligible', 'click_evaluation_eligible', 'stop_label', 'stop_label_type', 'stop_evaluation_eligible', 'is_original_session_end'}
HISTORY_FORBIDDEN_KEYS = {'future_query', 'future_click', 'future_serp', 'future_observation', 'click_labels', 'stop_label', 'session_length', 'session_query_count', 'context_text'}

def _nested_key_hits(value: Any, blocked: set[str]) -> set[str]:
    hits: set[str] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            if str(key) in blocked:
                hits.add(str(key))
            hits.update(_nested_key_hits(child, blocked))
    elif isinstance(value, list):
        for child in value:
            hits.update(_nested_key_hits(child, blocked))
    return hits

def validate_row(row: dict[str, Any], *, minimum_results: int, maximum_results: int | None) -> None:
    missing = sorted(REQUIRED_ROW_FIELDS - set(row))
    if missing:
        raise ValueError(f"{row.get('sample_id')} missing fields: {missing}")
    sample_id = str(row['sample_id'])
    if row['dataset_id'] != 'tiangong_qref':
        raise ValueError(f'{sample_id} has unexpected dataset_id')
    if not str(row['session_id']).strip():
        raise ValueError(f'{sample_id} has empty session_id')
    if row['turn_id'] is None or not str(row['turn_id']).strip():
        raise ValueError(f'{sample_id} has empty turn_id')
    if type(row['original_turn_position']) is not int:
        raise ValueError(f'{sample_id} original_turn_position must be int')
    if type(row['turn_position']) is not int or row['turn_position'] < 1:
        raise ValueError(f'{sample_id} turn_position must be positive int')
    if not str(row['current_query']).strip():
        raise ValueError(f'{sample_id} has empty current_query')
    if row['task'] is not None:
        raise ValueError(f'{sample_id} task must remain null')
    if row['task_available'] is not False:
        raise ValueError(f'{sample_id} task_available must be false')
    if row['task_provenance'] != 'not_provided_by_dataset':
        raise ValueError(f'{sample_id} has invalid task provenance')
    if row['query_evaluation_eligible'] != (row['turn_position'] >= 2):
        raise ValueError(f'{sample_id} query eligibility is inconsistent')
    history = row['visible_history']
    if not isinstance(history, Mapping):
        raise ValueError(f'{sample_id} visible_history must be an object')
    if set(history) != {'previous_turns', 'current_observation'}:
        raise ValueError(f'{sample_id} visible_history has unexpected keys')
    previous = history['previous_turns']
    if not isinstance(previous, list):
        raise ValueError(f'{sample_id} previous_turns must be a list')
    expected_positions = list(range(1, row['turn_position']))
    actual_positions = [item.get('turn_position') for item in previous]
    if actual_positions != expected_positions:
        raise ValueError(f'{sample_id} history positions {actual_positions} do not equal {expected_positions}')
    current = history['current_observation']
    if not isinstance(current, Mapping) or set(current) != {'clicked_results'}:
        raise ValueError(f'{sample_id} invalid current_observation')
    if not isinstance(current['clicked_results'], list):
        raise ValueError(f'{sample_id} current clicks must be a list')
    history_hits = sorted(_nested_key_hits(history, HISTORY_FORBIDDEN_KEYS))
    if history_hits:
        raise ValueError(f'{sample_id} visible_history contains forbidden keys: {history_hits}')
    serp = row['stored_serp']
    if not isinstance(serp, list):
        raise ValueError(f'{sample_id} stored_serp must be a list')
    if len(serp) < minimum_results:
        raise ValueError(f'{sample_id} has {len(serp)} results, minimum is {minimum_results}')
    if maximum_results is not None and len(serp) > maximum_results:
        raise ValueError(f'{sample_id} has {len(serp)} results, maximum is {maximum_results}')
    expected_ranks = list(range(1, len(serp) + 1))
    actual_ranks = [item.get('result_rank') for item in serp]
    if actual_ranks != expected_ranks:
        raise ValueError(f'{sample_id} result ranks are not contiguous one-based')
    original_ranks: list[int] = []
    for result in serp:
        if not isinstance(result, Mapping):
            raise ValueError(f'{sample_id} has a non-object SERP result')
        if not str(result.get('title') or '').strip():
            raise ValueError(f'{sample_id} has a result without title')
        if not str(result.get('url') or '').strip():
            raise ValueError(f'{sample_id} has a result without URL')
        if result.get('snippet') is not None:
            raise ValueError(f'{sample_id} fabricated a result snippet')
        if result.get('snippet_available') is not False:
            raise ValueError(f'{sample_id} has invalid snippet availability')
        original_rank = result.get('original_result_rank')
        if type(original_rank) is not int or original_rank < 1:
            raise ValueError(f'{sample_id} has invalid original_result_rank')
        original_ranks.append(original_rank)
    if original_ranks != sorted(original_ranks):
        raise ValueError(f'{sample_id} changed original result ordering')
    clicks = row['click_labels']
    if not isinstance(clicks, list) or any((type(rank) is not int for rank in clicks)):
        raise ValueError(f'{sample_id} click_labels must be integer list')
    if clicks != sorted(set(clicks)):
        raise ValueError(f'{sample_id} click_labels must be sorted and unique')
    if any((rank not in expected_ranks for rank in clicks)):
        raise ValueError(f'{sample_id} click_labels outside visible 1..K')
    reasons = row.get('click_ineligibility_reasons')
    if not isinstance(reasons, list):
        raise ValueError(f'{sample_id} click reasons must be a list')
    unknown = set(reasons) - CLICK_INELIGIBILITY_REASONS
    if unknown:
        raise ValueError(f'{sample_id} unknown click reasons: {sorted(unknown)}')
    if row['click_evaluation_eligible'] != (not reasons):
        raise ValueError(f'{sample_id} click eligibility/reasons disagree')
    if 'clicked_result_outside_top10' in reasons:
        observations = current['clicked_results']
        if not any((item.get('mapping_status') == 'mapped_outside_top10' for item in observations if isinstance(item, Mapping))):
            raise ValueError(f'{sample_id} hides its mapped click outside top 10')
    if row['stop_label'] not in {0, 1}:
        raise ValueError(f'{sample_id} stop_label must be binary')
    if row['stop_label_type'] != 'observed_session_end':
        raise ValueError(f'{sample_id} has invalid stop label semantics')
    if bool(row['stop_label']) != bool(row['is_original_session_end']):
        raise ValueError(f'{sample_id} fabricated or lost stop label')

def validate_dataset(rows: list[dict[str, Any]], *, minimum_results: int, maximum_results: int | None, minimum_turns: int=2) -> None:
    if not rows:
        raise ValueError('Prepared TianGong dataset is empty')
    sessions: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[str] = set()
    for row in rows:
        validate_row(row, minimum_results=minimum_results, maximum_results=maximum_results)
        if row['sample_id'] in seen:
            raise ValueError(f"Duplicate sample_id: {row['sample_id']}")
        seen.add(row['sample_id'])
        sessions[str(row['session_id'])].append(row)
    for session_id, items in sessions.items():
        if len(items) < minimum_turns:
            raise ValueError(f'{session_id} has fewer than {minimum_turns} valid turns')
        positions = [row['turn_position'] for row in items]
        if positions != list(range(1, len(items) + 1)):
            raise ValueError(f'{session_id} turn positions are not continuous')
        for index, row in enumerate(items):
            history = row['visible_history']['previous_turns']
            expected = items[:index]
            if len(history) != len(expected):
                raise ValueError(f"{row['sample_id']} history length mismatch")
            for historical, prior_row in zip(history, expected):
                if historical['turn_id'] != prior_row['turn_id']:
                    raise ValueError(f"{row['sample_id']} history contains a non-prior turn")
                if historical['query'] != prior_row['current_query']:
                    raise ValueError(f"{row['sample_id']} history query mismatch")
                if historical['original_turn_position'] != prior_row['original_turn_position']:
                    raise ValueError(f"{row['sample_id']} history original position mismatch")
        endpoint_rows = [row for row in items if row['is_original_session_end']]
        eligible_values = {bool(row['stop_evaluation_eligible']) for row in items}
        if len(eligible_values) != 1:
            raise ValueError(f'{session_id} stop eligibility varies by turn')
        stop_eligible = eligible_values.pop()
        if stop_eligible:
            if len(endpoint_rows) != 1 or endpoint_rows[0] is not items[-1]:
                raise ValueError(f'{session_id} eligible stop endpoint is not original final')
        elif endpoint_rows:
            raise ValueError(f'{session_id} has endpoint row but is stop-ineligible')

def validate_paired_versions(canonical_rows: list[dict[str, Any]], experiment_rows: list[dict[str, Any]]) -> None:
    validate_dataset(canonical_rows, minimum_results=4, maximum_results=None)
    validate_dataset(experiment_rows, minimum_results=4, maximum_results=10)
    canonical_by_id = {row['sample_id']: row for row in canonical_rows}
    experiment_by_id = {row['sample_id']: row for row in experiment_rows}
    if list(canonical_by_id) != list(experiment_by_id):
        raise ValueError('Canonical and experiment sample IDs/order differ')
    for sample_id, canonical in canonical_by_id.items():
        experiment = experiment_by_id[sample_id]
        expected_results = canonical['stored_serp'][:10]
        expected_original_ranks = [result['original_result_rank'] for result in expected_results]
        actual_original_ranks = [result['original_result_rank'] for result in experiment['stored_serp']]
        if actual_original_ranks != expected_original_ranks:
            raise ValueError(f'{sample_id} top-10 truncation is not deterministic')
        canonical_visible_clicks = [rank for rank in canonical['click_labels'] if rank <= 10]
        if experiment['click_labels'] != canonical_visible_clicks:
            raise ValueError(f'{sample_id} click remapping differs across versions')
        outside = any((rank > 10 for rank in canonical['click_labels']))
        if outside and (experiment['click_evaluation_eligible'] or 'clicked_result_outside_top10' not in experiment['click_ineligibility_reasons']):
            raise ValueError(f'{sample_id} outside-top10 click was converted to a negative')

def validate_excluded_turns(rows: list[dict[str, Any]]) -> None:
    for index, row in enumerate(rows, start=1):
        required = {'session_id', 'turn_id', 'original_turn_position', 'source_list_position', 'exclusion_reason', 'exclusion_reasons', 'raw_serp_count', 'cleaned_valid_serp_count'}
        missing = required - set(row)
        if missing:
            raise ValueError(f'excluded turn {index} missing fields: {sorted(missing)}')
        reasons = row['exclusion_reasons']
        if not reasons or row['exclusion_reason'] != reasons[0]:
            raise ValueError(f'excluded turn {index} has invalid reasons')
        unknown = set(reasons) - EXCLUSION_REASONS
        if unknown:
            raise ValueError(f'excluded turn {index} unknown reasons: {sorted(unknown)}')

def validate_fixed_ids(fixed_ids: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    sample_ids = [row['sample_id'] for row in rows]
    session_ids: list[str] = []
    for row in rows:
        if row['session_id'] not in session_ids:
            session_ids.append(row['session_id'])
    if fixed_ids['sample_ids'] != sample_ids:
        raise ValueError('Fixed sample ID list differs from experiment dataset')
    if fixed_ids['session_ids'] != session_ids:
        raise ValueError('Fixed session ID list differs from experiment dataset')
    if fixed_ids['development_session_ids']:
        raise ValueError('External evaluation split must not tune on TianGong')
    if fixed_ids['heldout_test_session_ids'] != session_ids:
        raise ValueError('External heldout IDs do not cover every final session')
    for field, eligibility in (('query_evaluation_sample_ids', 'query_evaluation_eligible'), ('click_evaluation_sample_ids', 'click_evaluation_eligible'), ('stop_evaluation_sample_ids', 'stop_evaluation_eligible')):
        expected = [row['sample_id'] for row in rows if row[eligibility]]
        if fixed_ids[field] != expected:
            raise ValueError(f'{field} does not match row eligibility')
