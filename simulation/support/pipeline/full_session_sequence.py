from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from collections import defaultdict
from collections.abc import Iterable, Mapping
from copy import deepcopy
from typing import Any
from utils.hashing import sha256_json
SCHEMA_VERSION = 'FULL_STORED_SERP_SESSION_SEQUENCE_v1'

def _sample_id(row: Mapping[str, Any]) -> str:
    return str(row.get('sample_id') or f"{row['dataset_id']}::{row['session_id']}::{row['turn_position']}")

def _task(row: Mapping[str, Any]) -> Any:
    return row.get('task', row.get('task_description'))

def _clicks(row: Mapping[str, Any]) -> list[int]:
    values = row.get('click_labels', row.get('clicked_ranks', []))
    return [int(value) for value in values]

def _previous_turns(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    history = row.get('visible_history') or {}
    if 'previous_turns' in history:
        return deepcopy(history['previous_turns'])
    sanitized = row.get('sanitized_observed_history_before_current_turn') or {}
    return deepcopy(sanitized.get('turns') or [])

def _current_clicked_results(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    history = row.get('visible_history') or {}
    current = history.get('current_observation') or {}
    if 'clicked_results' in current:
        return deepcopy(current['clicked_results'])
    sanitized = row.get('sanitized_stop_history_through_current_turn') or {}
    current = sanitized.get('current_turn_observation') or {}
    return deepcopy(current.get('clicked_results') or [])

def _request_contract(module: str, row: Mapping[str, Any], *, method_binding: Mapping[str, Any]) -> dict[str, Any]:
    """Return the public, label-free target contract used by offline planning.

    This is deliberately a target-level hash, not a claim that a concrete HTTP
    request has already been rendered. In particular, Click stage 2 depends on
    stage 1 output and therefore cannot have a final HTTP request hash before
    inference.
    """
    common = {'schema_version': 'STORED_SERP_TARGET_REQUEST_CONTRACT_v1', 'module': module, 'sample_id': _sample_id(row), 'dataset_id': str(row['dataset_id']), 'session_id': str(row['session_id']), 'turn_id': str(row['turn_id']), 'turn_position': int(row['turn_position']), 'method_binding': deepcopy(dict(method_binding))}
    previous_turns = _previous_turns(row)
    if module == 'query':
        public_input = {'task': _task(row), 'previous_query': previous_turns[-1].get('query') if previous_turns else None, 'observed_history_before_current_turn': previous_turns}
    elif module == 'click':
        public_input = {'task': _task(row), 'reference_current_query': row['current_query'], 'observed_history_before_current_turn': previous_turns, 'stored_serp': deepcopy(row['stored_serp']), 'stored_serp_source_query': row['current_query']}
    elif module == 'stop':
        public_input = {'task': _task(row), 'reference_current_query': row['current_query'], 'observed_history_before_current_turn': previous_turns, 'current_logged_clicked_results': _current_clicked_results(row), 'stored_serp': deepcopy(row['stored_serp']), 'stored_serp_source_query': row['current_query']}
    else:
        raise ValueError(f'Unknown module: {module}')
    return {**common, 'public_input': public_input}

def _request_id(module: str, row: Mapping[str, Any]) -> str:
    return f'{module}::{_sample_id(row)}'

def build_turn_plan(row: Mapping[str, Any], *, method_bindings: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    position = int(row['turn_position'])
    if position < 1:
        raise ValueError(f'Invalid turn_position: {position}')
    query_is_target = position > 1
    contracts = {module: _request_contract(module, row, method_binding=method_bindings[module]) for module in ('click', 'stop')}
    if query_is_target:
        contracts['query'] = _request_contract('query', row, method_binding=method_bindings['query'])
    request_hash = {module: sha256_json(contract) for module, contract in contracts.items()}
    return {'dataset_id': str(row['dataset_id']), 'session_id': str(row['session_id']), 'turn_id': str(row['turn_id']), 'turn_position': position, 'task': _task(row), 'reference_query': row['current_query'], 'predicted_query': None, 'query_prediction_role': 'predicted_reformulation' if query_is_target else 'reference_initial_query', 'stored_serp': deepcopy(row['stored_serp']), 'stored_serp_source_query': row['current_query'], 'reference_clicks': _clicks(row), 'predicted_clicks': None, 'reference_stop': int(row['stop_label']), 'predicted_stop': None, 'query_request_id': _request_id('query', row) if query_is_target else None, 'click_request_id': _request_id('click', row), 'stop_request_id': _request_id('stop', row), 'request_hash': {'query': request_hash.get('query'), 'click': request_hash['click'], 'stop': request_hash['stop']}, 'request_hash_kind': 'offline_target_contract_sha256_not_http_request_hash', 'parse_status': {'query': 'not_applicable_reference_initial_query' if not query_is_target else 'not_run', 'click': 'not_run', 'stop': 'not_run'}, 'retry_count': {'query': None if not query_is_target else 0, 'click': 0, 'stop': 0}, 'raw_response_reference': {'query': None, 'click': None, 'stop': None}, 'history_source': 'reference_log_prefix_only', 'serp_replay_mode': 'stored_serp_no_retrieval'}

def build_session_sequences(rows: Iterable[Mapping[str, Any]], *, method_bindings: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    order: list[tuple[str, str]] = []
    for row in rows:
        key = (str(row['dataset_id']), str(row['session_id']))
        if key not in grouped:
            order.append(key)
        grouped[key].append(row)
    sequences: list[dict[str, Any]] = []
    for dataset_id, session_id in order:
        session_rows = sorted(grouped[dataset_id, session_id], key=lambda item: int(item['turn_position']))
        positions = [int(row['turn_position']) for row in session_rows]
        if positions != list(range(1, len(session_rows) + 1)):
            raise ValueError(f'Non-contiguous session {dataset_id}/{session_id}: {positions}')
        turns = [build_turn_plan(row, method_bindings=method_bindings) for row in session_rows]
        sequences.append({'schema_version': SCHEMA_VERSION, 'dataset_id': dataset_id, 'session_id': session_id, 'task': turns[0]['task'], 'turn_count': len(turns), 'query_target_count': max(0, len(turns) - 1), 'click_target_count': len(turns), 'stop_target_count': len(turns), 'execution_mode': 'stored_serp_log_replay', 'termination_policy': 'replay_all_logged_turns_ignore_predicted_stop', 'turns': turns})
    return sequences

def _prediction_index(records: Iterable[Mapping[str, Any]], module: str) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    for record in records:
        key = str(record['sample_id'])
        if key in result:
            raise ValueError(f'Duplicate {module} prediction: {key}')
        result[key] = record
    return result

def _parse_status(record: Mapping[str, Any]) -> str:
    if 'parse_status' in record:
        return str(record['parse_status'])
    if 'parse_success' in record:
        return 'success' if bool(record['parse_success']) else 'failed'
    return 'unknown'

def _retry_count(record: Mapping[str, Any]) -> int:
    if 'retry_count' in record:
        return int(record['retry_count'])
    attempts = record.get('attempts')
    if isinstance(attempts, list):
        return max(0, len(attempts) - 1)
    return 0

def merge_predictions(sequences: Iterable[Mapping[str, Any]], *, query_predictions: Iterable[Mapping[str, Any]]=(), click_predictions: Iterable[Mapping[str, Any]]=(), stop_predictions: Iterable[Mapping[str, Any]]=(), require_complete: bool=True) -> list[dict[str, Any]]:
    """Merge module outputs without altering history, SERPs, or turn count."""
    indexes = {'query': _prediction_index(query_predictions, 'query'), 'click': _prediction_index(click_predictions, 'click'), 'stop': _prediction_index(stop_predictions, 'stop')}
    used = {module: set() for module in indexes}
    merged = deepcopy(list(sequences))
    missing: list[str] = []
    for session in merged:
        original_turn_count = int(session['turn_count'])
        for turn in session['turns']:
            sample = '::'.join([str(turn['dataset_id']), str(turn['session_id']), str(turn['turn_position'])])
            modules = ['click', 'stop']
            if turn['query_prediction_role'] == 'predicted_reformulation':
                modules.insert(0, 'query')
            for module in modules:
                record = indexes[module].get(sample)
                if record is None:
                    missing.append(f'{module}::{sample}')
                    continue
                used[module].add(sample)
                turn['parse_status'][module] = _parse_status(record)
                turn['retry_count'][module] = _retry_count(record)
                turn['raw_response_reference'][module] = record.get('raw_response_reference')
                if module == 'query':
                    turn['predicted_query'] = record.get('predicted_query')
                elif module == 'click':
                    turn['predicted_clicks'] = record.get('final_clicks', record.get('predicted_clicks'))
                else:
                    turn['predicted_stop'] = record.get('predicted_stop')
        if len(session['turns']) != original_turn_count:
            raise AssertionError('Prediction merge changed logged session length')
    unexpected = sorted((f'{module}::{sample}' for module, index in indexes.items() for sample in set(index) - used[module]))
    if require_complete and (missing or unexpected):
        raise ValueError(f'Incomplete prediction merge: missing={len(missing)}, unexpected={len(unexpected)}; first_missing={missing[:3]}, first_unexpected={unexpected[:3]}')
    for session in merged:
        session['merge_status'] = 'complete' if not missing and (not unexpected) else 'partial'
    return merged
