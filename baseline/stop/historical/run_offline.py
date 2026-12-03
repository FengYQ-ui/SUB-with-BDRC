from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
ROOT = __import__('project_paths').ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from utils.hashing import sha256_file, sha256_json
from utils.io import read_json, read_jsonl, write_json, write_jsonl
from evaluation.metrics.usimagent_aligned_v1 import coverage_audit, require_complete_coverage, stop_metrics
BASE = ROOT / 'outputs' / 'evaluation' / 'tiangong155_thuir155_usimagent_aligned_v1'
STOP_OUT = BASE / 'traditional_stop_baselines_userstudy_dev_v1'
CLICK_OUT = ROOT / 'analysis' / 'traditional_click_userstudy_dev_feasibility_v2'
TARGETS = BASE / 'preflight_v2' / 'final_target_manifest.jsonl'
PLAN = BASE / 'preflight_v2' / 'final_session_execution_plan.jsonl'
USERSTUDY = ROOT / 'data' / 'processed' / 'canonical_replay_adapter_userstudy_qgt3_variable_k_v1.jsonl'
USER_SPLIT = ROOT / 'data' / 'splits' / 'session_split_v1.json'
SIMPLE_FREEZE = BASE / 'simple_baselines_v1' / 'simple_baseline_freeze_manifest.json'
SIMPLE_LEDGER = BASE / 'simple_baselines_v1' / 'artifact_ledger.json'
SIMPLE_CANDIDATES = BASE / 'simple_baselines_v1' / 'click_training_candidate_sessions.jsonl'
FORMAL_PREDICTION_FREEZE = BASE / 'formal_run_v1' / 'evaluation_predictions' / 'prediction_freeze_manifest.json'
FORMAL_METRICS_FREEZE = BASE / 'formal_metrics_frozen_v1' / 'formal_metrics_freeze_manifest.json'
TIANGONG_POOL = ROOT / 'data/preparation/tiangong_qref/artifacts/processed/tiangong_qref_strict_complete_4to10_v1.jsonl'
THUIR_POOL = ROOT / 'data' / 'processed' / 'thuir_usefulness_top10_v2' / 'thuir_module_top10_safe_unified_v1.jsonl'
USIM2_ROOT = Path('D:\\State Transition simulation\\state transition test\\references\\USimAgent2.0-master\\USimAgent2.0-master')
USIM2_STOP = USIM2_ROOT / 'baseline' / 'stop' / 'simulate.py'
USIM2_CLICK = USIM2_ROOT / 'baseline' / 'click' / 'simulate-pyclick.py'
USIM2_UTILS = USIM2_ROOT / 'baseline' / 'click' / 'pyclick' / 'utils' / 'Utils.py'
USIM2_PARAM_CONTAINER = USIM2_ROOT / 'baseline' / 'click' / 'pyclick' / 'click_models' / 'ParamContainer.py'
EVALUATOR_SOURCE = ROOT / 'evaluation/metrics/usimagent_aligned_v1.py'
FORMAL_EVALUATOR = ROOT / 'experiments/final_experiment_freeze_decision_v1/run_frozen_evaluation_views_v1.py'
EXPECTED_TARGET_SHA = '426e2dba796c44809e3c339f70114e6a31f0f0361a0de72fc5a4bc1d69f0a6f0'
EXPECTED_USERSTUDY_SHA = '711d1ad16f8a149a56228065f0a324231bcb2090e6789672b79f69cb5609c579'
EXPECTED_SPLIT_SHA = '416463206ea961429e47a9f5e8a610e99ec54e31bc4dcf8b1e2a7a1d8089fc2f'
METHODS = ('satisfaction', 'frustration', 'f_and_s')

def fail(message: str) -> None:
    raise RuntimeError(message)

def file_record(path: Path) -> dict[str, Any]:
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': sha256_file(path)}

def write_text_new(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f'Refusing to overwrite: {path}')
    path.write_text(text, encoding='utf-8', newline='\n')

def normalize_text(value: Any) -> str:
    return re.sub('\\s+', ' ', unicodedata.normalize('NFKC', str(value or '')).casefold()).strip()

def sha256_obj(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()

def formal_protection() -> dict[str, Any]:
    prediction_freeze = read_json(FORMAL_PREDICTION_FREEZE)
    metrics_freeze = read_json(FORMAL_METRICS_FREEZE)
    simple_freeze = read_json(SIMPLE_FREEZE)
    checks: dict[str, Any] = {}
    for group, records in (('formal_predictions', prediction_freeze['published_files']), ('formal_metrics', metrics_freeze['frozen_core_files']), ('simple_predictions', simple_freeze['predictions']), ('simple_metrics', simple_freeze['metrics'])):
        checks[group] = {}
        for name, record in records.items():
            path = Path(record['path'])
            actual = sha256_file(path)
            checks[group][name] = {'path': str(path), 'expected_sha256': record['sha256'], 'actual_sha256': actual, 'unchanged': actual == record['sha256']}
    checks['simple_freeze_manifest'] = file_record(SIMPLE_FREEZE)
    checks['simple_artifact_ledger'] = file_record(SIMPLE_LEDGER)
    unchanged = all((item['unchanged'] for group in ('formal_predictions', 'formal_metrics', 'simple_predictions', 'simple_metrics') for item in checks[group].values()))
    if not unchanged:
        fail('A protected formal/simple-baseline artifact changed')
    return {'status': 'pass', 'checks': checks}

def validate_sources() -> dict[str, Any]:
    if sha256_file(TARGETS) != EXPECTED_TARGET_SHA:
        fail('Frozen target manifest hash changed')
    if sha256_file(USERSTUDY) != EXPECTED_USERSTUDY_SHA:
        fail('Canonical UserStudy data hash changed')
    if sha256_file(USER_SPLIT) != EXPECTED_SPLIT_SHA:
        fail('UserStudy split hash changed')
    return {'target_manifest': file_record(TARGETS), 'execution_plan': file_record(PLAN), 'userstudy_canonical': file_record(USERSTUDY), 'userstudy_split': file_record(USER_SPLIT), 'usimagent2_stop_source': file_record(USIM2_STOP), 'usimagent2_click_source': file_record(USIM2_CLICK), 'usimagent2_query_filter_source': file_record(USIM2_UTILS), 'usimagent2_parameter_container_source': file_record(USIM2_PARAM_CONTAINER), 'stop_evaluator_source': file_record(EVALUATOR_SOURCE), 'formal_evaluator': file_record(FORMAL_EVALUATOR)}

def group(rows: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        result[str(row['session_id'])].append(row)
    for values in result.values():
        values.sort(key=lambda row: int(row['turn_position']))
    return dict(result)

def userstudy_session_record(session_id: str, rows: list[dict[str, Any]], role: str) -> dict[str, Any]:
    clicks = [list(map(int, row['clicked_binary_vector'])) for row in rows]
    identity = {'normalized_task': normalize_text(rows[0]['task_description']), 'normalized_query_sequence': [normalize_text(row['current_query']) for row in rows], 'turn_count': len(rows), 'click_sequence': clicks}
    return {'schema_version': 'USERSTUDY_BASELINE_PARAMETER_DATA_v1', 'dataset_id': 'userstudy_qgt3_variable_k', 'session_id': session_id, 'statistical_role': role, 'turn_count': len(rows), 'serp_result_items': sum((len(row['clicked_binary_vector']) for row in rows)), 'clicked_result_items': sum((sum(vector) for vector in clicks)), 'unclicked_result_items': sum((len(vector) - sum(vector) for vector in clicks)), 'normalized_query_sequence': identity['normalized_query_sequence'], 'normalized_task': identity['normalized_task'], 'click_sequence_fingerprint': sha256_obj(clicks), 'content_fingerprint': sha256_obj(identity), 'source_data_sha256': EXPECTED_USERSTUDY_SHA, 'source_split_sha256': EXPECTED_SPLIT_SHA}

def build_userstudy_manifests() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    rows = read_jsonl(USERSTUDY)
    grouped = group(rows)
    split = read_json(USER_SPLIT)
    dev_ids = list(map(str, split['development_session_ids']))
    held_ids = list(map(str, split['heldout_test_session_ids']))
    if len(grouped) != 58 or len(rows) != 275 or len(dev_ids) != 20 or (len(held_ids) != 38):
        fail('UserStudy 58/275 or split 20/38 identity mismatch')
    if set(dev_ids) & set(held_ids) or set(dev_ids) | set(held_ids) != set(grouped):
        fail('UserStudy split session IDs do not form an exact partition')
    if sum((len(grouped[sid]) for sid in dev_ids)) != 89 or sum((len(grouped[sid]) for sid in held_ids)) != 186:
        fail('UserStudy split turn counts do not match 89/186')
    dev = [userstudy_session_record(sid, grouped[sid], 'UserStudy development data / baseline parameter-estimation data') for sid in dev_ids]
    held = [userstudy_session_record(sid, grouped[sid], 'UserStudy held-out internal validation data; no threshold estimation or retuning') for sid in held_ids]
    return (dev, held, grouped)

def freeze_thresholds(dev_manifest: list[dict[str, Any]]) -> dict[str, Any]:
    clicked = sum((row['clicked_result_items'] for row in dev_manifest))
    unclicked = sum((row['unclicked_result_items'] for row in dev_manifest))
    results = clicked + unclicked
    sessions = len(dev_manifest)
    satisfaction = clicked / sessions
    frustration = unclicked / sessions
    if (sessions, sum((row['turn_count'] for row in dev_manifest)), results, clicked, unclicked) != (20, 89, 840, 148, 692):
        fail('Unexpected UserStudy development threshold sufficient statistics')
    if satisfaction != 7.4 or frustration != 34.6:
        fail('Unexpected traditional Stop threshold values')
    return {'schema_version': 'TRADITIONAL_STOP_THRESHOLD_FREEZE_v1', 'status': 'frozen_before_transfer_evaluation', 'training_role': 'UserStudy development data / baseline parameter-estimation data', 'development_sessions': sessions, 'development_turns': 89, 'total_result_items': results, 'clicked_result_items': clicked, 'unclicked_result_items': unclicked, 'satisfaction_threshold': satisfaction, 'frustration_threshold': frustration, 'threshold_numeric_policy': 'retain Python float division result; no rounding, floor or ceiling', 'comparison_operator': '>=', 'count_unit': 'unique visible SERP result binary state per turn; clicked or unclicked', 'current_turn_included': True, 'decision_time': 'after observing current logged query, stored SERP and logged clicks; before any future turn', 'empty_serp_policy': 'adds zero clicked and zero unclicked results', 'zero_click_policy': 'all visible results add to unclicked count', 'duplicate_click_policy': 'collapse to one clicked state per visible result rank', 'f_and_s_rule': 'int(cumulative_clicked >= satisfaction_threshold) OR int(cumulative_unclicked >= frustration_threshold)', 'source_code': file_record(USIM2_STOP), 'source_lines': {'thresholds': '44-46', 'current_turn_accumulation': '64-68', 'comparisons': '70-73'}, 'forbidden_training_data': ['UserStudy held-out 38/186', 'TianGong formal 155', 'THUIR formal 155']}

def predict_value(method: str, cumulative_clicked: int, cumulative_unclicked: int, thresholds: dict[str, Any]) -> int:
    sat = int(cumulative_clicked >= float(thresholds['satisfaction_threshold']))
    frus = int(cumulative_unclicked >= float(thresholds['frustration_threshold']))
    if method == 'satisfaction':
        return sat
    if method == 'frustration':
        return frus
    if method == 'f_and_s':
        return int(bool(sat or frus))
    raise ValueError(method)

def build_formal_stop_predictions(stop_targets: list[dict[str, Any]], thresholds: dict[str, Any]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], dict[str, Any]]:
    plan_index: dict[tuple[str, str, int], dict[str, Any]] = {}
    for session in read_jsonl(PLAN):
        for turn in session['turns']:
            plan_key = (str(turn['dataset_id']), str(turn['session_id']), int(turn['turn_position']))
            if plan_key in plan_index:
                fail(f'Duplicate execution-plan turn: {plan_key}')
            plan_index[plan_key] = turn
    ordered = sorted(stop_targets, key=lambda row: (str(row['dataset_id']), str(row['session_id']), int(row['turn_position'])))
    predictions: dict[str, list[dict[str, Any]]] = {method: [] for method in METHODS}
    state: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: {'clicked': 0, 'unclicked': 0, 'last_turn': 0})
    for target in ordered:
        session_key = (str(target['dataset_id']), str(target['session_id']))
        position = int(target['turn_position'])
        current = state[session_key]
        if position != current['last_turn'] + 1:
            fail(f'Noncontiguous formal Stop target history for {session_key}: {position}')
        plan_turn = plan_index[session_key[0], session_key[1], position]
        if str(plan_turn['request_hash']['stop']) != str(target['request_hash']):
            fail(f'Stop target/execution-plan request hash mismatch for {session_key} turn {position}')
        clicks = set(map(int, plan_turn.get('reference_clicks') or []))
        depth = len(plan_turn['stored_serp'])
        if any((rank < 1 or rank > depth for rank in clicks)):
            fail(f'Click outside current stored SERP for {session_key} turn {position}')
        current['clicked'] += len(clicks)
        current['unclicked'] += depth - len(clicks)
        current['last_turn'] = position
        for method in METHODS:
            identity = {'method': method, 'dataset_id': session_key[0], 'session_id': session_key[1], 'turn_position': position, 'cumulative_clicked': current['clicked'], 'cumulative_unclicked': current['unclicked'], 'satisfaction_threshold': thresholds['satisfaction_threshold'], 'frustration_threshold': thresholds['frustration_threshold']}
            predictions[method].append({'schema_version': 'TRADITIONAL_STOP_PREDICTION_v1', 'baseline': {'satisfaction': 'Satisfaction', 'frustration': 'Frustration', 'f_and_s': 'F&S'}[method], 'dataset_id': session_key[0], 'session_id': session_key[1], 'turn_id': str(target['turn_id']), 'turn_position': position, 'request_id': str(target['request_id']), 'request_hash': str(target['request_hash']), 'baseline_request_hash': sha256_json(identity), 'cumulative_clicked_result_items_through_current_turn': current['clicked'], 'cumulative_unclicked_result_items_through_current_turn': current['unclicked'], 'predicted_stop': predict_value(method, current['clicked'], current['unclicked'], thresholds), 'parse_success': True, 'parse_status': 'deterministic_rule_success', 'retry_count': 0, 'api_called': False, 'llm_called': False, 'history_contract': 'reference log through current turn only; no future turn, session length, stop label or predicted click'})
    audits = {}
    metrics = {}
    references = {('stop', str(row['dataset_id']), str(row['session_id']), int(row['turn_position'])): row for row in stop_targets}
    for method, rows in predictions.items():
        audit, actual = coverage_audit(stop_targets, {'stop': rows})
        require_complete_coverage(audit)
        if audit['totals']['parse_failure']:
            fail(f'Parse failure in {method}')
        audits[method] = audit
        metrics[method] = {}
        for dataset in ('tiangong_qref', 'thuir_usefulness_official_v1'):
            records = []
            for key, reference in references.items():
                if key[1] != dataset:
                    continue
                pred = actual[key]
                records.append({'session_id': key[2], 'turn_position': key[3], 'reference_stop': int(reference['reference_stop']), 'predicted_stop': int(pred['predicted_stop'])})
            metric = stop_metrics(records)
            metrics[method][dataset] = {'strict_coverage': metric, 'valid_only': metric, 'coverage': {'theoretical_targets': len(records), 'parse_success': len(records), 'parse_failure': 0, 'strict_denominator': len(records), 'valid_only_denominator': len(records)}}
    return (predictions, audits, metrics)

def heldout_internal_validation(held_manifest: list[dict[str, Any]], grouped: dict[str, list[dict[str, Any]]], thresholds: dict[str, Any]) -> dict[str, Any]:
    output = {'role': 'UserStudy held-out internal validation; evaluated only after thresholds frozen; no retuning', 'sessions': len(held_manifest), 'turns': sum((row['turn_count'] for row in held_manifest)), 'thresholds_unchanged': True, 'metrics': {}}
    for method in METHODS:
        records = []
        for session in held_manifest:
            clicked = unclicked = 0
            for row in grouped[session['session_id']]:
                vector = list(map(int, row['clicked_binary_vector']))
                clicked += sum(vector)
                unclicked += len(vector) - sum(vector)
                records.append({'session_id': session['session_id'], 'turn_position': int(row['turn_position']), 'reference_stop': int(row['stop_label']), 'predicted_stop': predict_value(method, clicked, unclicked, thresholds)})
        output['metrics'][method] = stop_metrics(records)
    return output

def candidate_session_from_rows(dataset: str, session_id: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = sorted(rows, key=lambda row: int(row['turn_position']))
    queries = [normalize_text(row['current_query']) for row in rows]
    task = normalize_text(rows[0].get('task'))
    clicks = []
    for row in rows:
        ranks = set(map(int, row.get('click_labels') or []))
        clicks.append([int(rank in ranks) for rank in range(1, len(row['stored_serp']) + 1)])
    identity = {'normalized_task': task, 'normalized_query_sequence': queries, 'turn_count': len(rows), 'click_sequence': clicks}
    return {'schema_version': 'TRADITIONAL_CLICK_TRAINING_CANDIDATE_v2', 'dataset_id': dataset, 'session_id': session_id, 'turn_count': len(rows), 'normalized_query_sequence': queries, 'normalized_task': task, 'click_sequence_fingerprint': sha256_obj(clicks), 'content_fingerprint': sha256_obj(identity), 'source_kind': {'tiangong_qref': 'B', 'thuir_usefulness_official_v1': 'C'}[dataset]}

def build_training_candidates(dev_manifest: list[dict[str, Any]], grouped_user: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, list[dict[str, Any]]]]]:
    candidates: dict[str, list[dict[str, Any]]] = {'A': [{**row, 'source_kind': 'A'} for row in dev_manifest], 'B': [], 'C': []}
    simple_rows = read_jsonl(SIMPLE_CANDIDATES)
    expected_ids: dict[str, set[str]] = defaultdict(set)
    for row in simple_rows:
        expected_ids[str(row['dataset_id'])].add(str(row['session_id']))
    pools = {'tiangong_qref': TIANGONG_POOL, 'thuir_usefulness_official_v1': THUIR_POOL}
    raw_grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for dataset, path in pools.items():
        selected = [row for row in read_jsonl(path) if str(row['session_id']) in expected_ids[dataset]]
        raw_grouped[dataset] = group(selected)
        if set(raw_grouped[dataset]) != expected_ids[dataset]:
            fail(f'Simple-baseline candidate IDs cannot be reconstructed for {dataset}')
        key = 'B' if dataset == 'tiangong_qref' else 'C'
        candidates[key] = [candidate_session_from_rows(dataset, sid, rows) for sid, rows in raw_grouped[dataset].items()]
        candidates[key].sort(key=lambda row: row['session_id'])
    if (len(candidates['A']), sum((x['turn_count'] for x in candidates['A']))) != (20, 89):
        fail('A candidate count mismatch')
    if (len(candidates['B']), sum((x['turn_count'] for x in candidates['B']))) != (1071, 3153):
        fail('B candidate count mismatch')
    if (len(candidates['C']), sum((x['turn_count'] for x in candidates['C']))) != (68, 363):
        fail('C candidate count mismatch')
    raw_grouped['userstudy_qgt3_variable_k'] = {row['session_id']: grouped_user[row['session_id']] for row in dev_manifest}
    return (candidates, raw_grouped)

def formal_session_fingerprints() -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    sessions = {'tiangong_qref': [], 'thuir_usefulness_official_v1': []}
    raw: dict[str, list[dict[str, Any]]] = {}
    for session in read_jsonl(PLAN):
        dataset = str(session['dataset_id'])
        turns = sorted(session['turns'], key=lambda row: int(row['turn_position']))
        clicks = []
        for turn in turns:
            ranks = set(map(int, turn.get('reference_clicks') or []))
            clicks.append([int(rank in ranks) for rank in range(1, len(turn['stored_serp']) + 1)])
        identity = {'normalized_task': normalize_text(session.get('task')), 'normalized_query_sequence': [normalize_text(turn['reference_query']) for turn in turns], 'turn_count': len(turns), 'click_sequence': clicks}
        sessions[dataset].append({'dataset_id': dataset, 'session_id': str(session['session_id']), 'turn_count': len(turns), 'normalized_query_sequence': identity['normalized_query_sequence'], 'normalized_task': identity['normalized_task'], 'click_sequence_fingerprint': sha256_obj(clicks), 'content_fingerprint': sha256_obj(identity)})
        raw[f"{dataset}::{session['session_id']}"] = turns
    return (sessions, raw)

def overlap_and_exclusions(candidates: dict[str, list[dict[str, Any]]], formal: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    sets = {'A': candidates['A'], 'B': candidates['B'], 'C': candidates['C'], 'formal_tiangong': formal['tiangong_qref'], 'formal_thuir': formal['thuir_usefulness_official_v1']}
    comparisons = (('A', 'formal_tiangong'), ('A', 'formal_thuir'), ('A', 'B'), ('A', 'C'), ('B', 'formal_tiangong'), ('C', 'formal_thuir'))
    details = []
    exclude: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for left, right in comparisons:
        right_ids = {row['session_id']: row for row in sets[right]}
        right_fp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in sets[right]:
            right_fp[row['content_fingerprint']].append(row)
        id_pairs = []
        content_pairs = []
        for row in sets[left]:
            if row['session_id'] in right_ids:
                id_pairs.append({'left': row['session_id'], 'right': row['session_id']})
                if left in {'A', 'B', 'C'}:
                    exclude[left][row['session_id']].append(f'session_id_overlap_with_{right}')
            for match in right_fp.get(row['content_fingerprint'], []):
                content_pairs.append({'left': row['session_id'], 'right': match['session_id'], 'content_fingerprint': row['content_fingerprint']})
                if left in {'A', 'B', 'C'}:
                    exclude[left][row['session_id']].append(f'content_overlap_with_{right}')
                if right in {'A', 'B', 'C'}:
                    exclude[right][match['session_id']].append(f'content_overlap_with_{left}')
        details.append({'left': left, 'right': right, 'session_id_overlap_count': len(id_pairs), 'content_overlap_count': len(content_pairs), 'session_id_pairs': id_pairs, 'content_pairs': content_pairs})
    effective = {}
    for name in ('A', 'B', 'C'):
        effective[name] = [row for row in candidates[name] if row['session_id'] not in exclude[name]]
    return (effective, {'schema_version': 'TRADITIONAL_CLICK_CONTENT_OVERLAP_AUDIT_v2', 'comparisons': details, 'candidate_exclusions': {name: dict(values) for name, values in exclude.items()}, 'original_counts': {name: {'sessions': len(candidates[name]), 'turns': sum((x['turn_count'] for x in candidates[name]))} for name in ('A', 'B', 'C')}, 'effective_counts': {name: {'sessions': len(effective[name]), 'turns': sum((x['turn_count'] for x in effective[name]))} for name in ('A', 'B', 'C')}})

def doc_identity(item: dict[str, Any]) -> str:
    return str(item.get('title') or '') + str(item.get('snippet') or '')

def rows_for_effective(effective: dict[str, list[dict[str, Any]]], raw_grouped: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, list[dict[str, Any]]]:
    result = {'A': [], 'B': [], 'C': []}
    source_dataset = {'A': 'userstudy_qgt3_variable_k', 'B': 'tiangong_qref', 'C': 'thuir_usefulness_official_v1'}
    for name in result:
        for session in effective[name]:
            result[name].extend(raw_grouped[source_dataset[name]][session['session_id']])
    return result

def row_query(row: dict[str, Any]) -> str:
    return str(row['current_query'])

def row_serp(row: dict[str, Any]) -> list[dict[str, Any]]:
    return list(row.get('serp_results') or row.get('stored_serp') or [])

def click_coverage_audit(effective: dict[str, list[dict[str, Any]]], raw_grouped: dict[str, dict[str, list[dict[str, Any]]]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    effective_rows = rows_for_effective(effective, raw_grouped)
    formal_plan = read_jsonl(PLAN)
    configs = {'tiangong_qref': (effective_rows['A'] + effective_rows['B'], 449, 'A+B'), 'thuir_usefulness_official_v1': (effective_rows['A'] + effective_rows['C'], 554, 'A+C')}
    output = {}
    model_rows = []
    for dataset, (train_rows, expected_turns, label) in configs.items():
        train_queries_exact = {row_query(row) for row in train_rows}
        train_queries_normalized = {normalize_text(row_query(row)) for row in train_rows}
        train_qd_exact = {(row_query(row), doc_identity(item)) for row in train_rows for item in row_serp(row)}
        train_qd_normalized = {(normalize_text(row_query(row)), normalize_text(doc_identity(item))) for row in train_rows for item in row_serp(row)}
        turns = [turn for session in formal_plan if session['dataset_id'] == dataset for turn in session['turns']]
        if len(turns) != expected_turns:
            fail(f'Formal click turn count mismatch for {dataset}')
        query_seen_exact = []
        query_seen_normalized = []
        qd_total = qd_seen_exact = qd_seen_normalized = 0
        all_qd_exact_turns = all_qd_norm_turns = 0
        deleted = []
        for turn in turns:
            query = str(turn['reference_query'])
            seen_exact = query in train_queries_exact
            seen_norm = normalize_text(query) in train_queries_normalized
            query_seen_exact.append(seen_exact)
            query_seen_normalized.append(seen_norm)
            pairs_exact = [(query, doc_identity(item)) for item in turn['stored_serp']]
            pairs_norm = [(normalize_text(query), normalize_text(doc_identity(item))) for item in turn['stored_serp']]
            qd_total += len(pairs_exact)
            qd_seen_exact += sum((pair in train_qd_exact for pair in pairs_exact))
            qd_seen_normalized += sum((pair in train_qd_normalized for pair in pairs_norm))
            all_qd_exact_turns += int(all((pair in train_qd_exact for pair in pairs_exact)))
            all_qd_norm_turns += int(all((pair in train_qd_normalized for pair in pairs_norm)))
            if not seen_exact:
                deleted.append({'dataset_id': dataset, 'session_id': str(turn['session_id']), 'turn_position': int(turn['turn_position']), 'query': query, 'reason': 'query identity absent from training; Utils.filter_sessions removes target'})
        retained = sum(query_seen_exact)
        output[dataset] = {'training_configuration': label, 'training_sessions': len(effective['A']) + len(effective['B' if dataset == 'tiangong_qref' else 'C']), 'training_turns': len(train_rows), 'formal_targets': expected_turns, 'train_seen_query_exact_targets': retained, 'train_seen_query_exact_coverage': retained / expected_turns, 'train_seen_query_normalized_targets': sum(query_seen_normalized), 'train_seen_query_normalized_coverage': sum(query_seen_normalized) / expected_turns, 'train_seen_query_document_exact_result_items': qd_seen_exact, 'train_seen_query_document_normalized_result_items': qd_seen_normalized, 'formal_result_items': qd_total, 'train_seen_query_document_exact_coverage': qd_seen_exact / qd_total, 'train_seen_query_document_normalized_coverage': qd_seen_normalized / qd_total, 'formal_targets_with_all_query_documents_seen_exact': all_qd_exact_turns, 'formal_targets_with_all_query_documents_seen_normalized': all_qd_norm_turns, 'original_runner_retained_targets': retained, 'original_runner_deleted_targets': expected_turns - retained, 'deleted_targets': deleted, 'joint_train_valid_test_id_construction_in_upstream': True, 'unseen_query_native_parameter_container': 'lazy default parameters exist, but frozen runner removes unseen queries before prediction; using defaults would be a new fallback path', 'full_prediction_possible_without_new_fallback': retained == expected_turns}
        for model in ('PBM', 'UBM', 'DCM', 'DBN'):
            model_rows.append({'dataset_id': dataset, 'training_configuration': label, 'model': model, 'formal_targets': expected_turns, 'train_seen_query_targets': retained, 'train_seen_query_coverage': retained / expected_turns, 'train_seen_query_document_result_items': qd_seen_exact, 'formal_result_items': qd_total, 'train_seen_query_document_coverage': qd_seen_exact / qd_total, 'original_runner_retained_targets': retained, 'deleted_targets': expected_turns - retained, 'unseen_query_frozen_prediction_definition': 'no; runner filters it out', 'complete_formal_prediction': retained == expected_turns, 'formal_metrics_run': False, 'blocker': 'incomplete coverage plus upstream joint train/valid/test ID construction; no artificial fallback authorized'})
    return (output, model_rows)

def main() -> int:
    if STOP_OUT.exists() or CLICK_OUT.exists():
        fail(f'Refusing to overwrite versioned outputs: stop={STOP_OUT.exists()} click={CLICK_OUT.exists()}')
    source_records = validate_sources()
    protection_before = formal_protection()
    dev_manifest, held_manifest, grouped_user = build_userstudy_manifests()
    thresholds = freeze_thresholds(dev_manifest)
    targets = read_jsonl(TARGETS)
    stop_targets = [row for row in targets if row['module'] == 'stop']
    if len(stop_targets) != 1003:
        fail('Formal Stop target count is not 1003')
    predictions, coverage, metrics = build_formal_stop_predictions(stop_targets, thresholds)
    heldout_validation = heldout_internal_validation(held_manifest, grouped_user, thresholds)
    candidates, raw_grouped = build_training_candidates(dev_manifest, grouped_user)
    formal_sessions, _ = formal_session_fingerprints()
    effective, overlap = overlap_and_exclusions(candidates, formal_sessions)
    click_coverage, model_rows = click_coverage_audit(effective, raw_grouped)
    if any((row['complete_formal_prediction'] for row in model_rows)):
        fail('Unexpected click model full-coverage status; explicit execution decision required')
    STOP_OUT.mkdir(parents=True, exist_ok=False)
    (STOP_OUT / 'predictions').mkdir()
    (STOP_OUT / 'metrics').mkdir()
    CLICK_OUT.mkdir(parents=True, exist_ok=False)
    write_jsonl(STOP_OUT / 'userstudy_development_manifest.jsonl', dev_manifest)
    write_jsonl(STOP_OUT / 'userstudy_heldout_manifest.jsonl', held_manifest)
    dev_file = file_record(STOP_OUT / 'userstudy_development_manifest.jsonl')
    held_file = file_record(STOP_OUT / 'userstudy_heldout_manifest.jsonl')
    thresholds['development_manifest'] = dev_file
    thresholds['heldout_manifest_not_used_for_thresholds'] = held_file
    write_json(STOP_OUT / 'threshold_freeze.json', thresholds)
    for method in METHODS:
        write_jsonl(STOP_OUT / 'predictions' / f'{method}_stop_predictions.jsonl', predictions[method])
        write_json(STOP_OUT / 'metrics' / f'{method}_metrics_by_dataset.json', metrics[method])
        write_json(STOP_OUT / 'metrics' / f'{method}_coverage_audit.json', coverage[method])
    write_json(STOP_OUT / 'userstudy_heldout_internal_validation.json', heldout_validation)
    write_json(STOP_OUT / 'source_and_code_hashes.json', source_records)
    write_json(STOP_OUT / 'formal_and_simple_protection_before.json', protection_before)
    for name in ('A', 'B', 'C'):
        write_jsonl(CLICK_OUT / f'training_candidate_{name}.jsonl', candidates[name])
        write_jsonl(CLICK_OUT / f'training_candidate_{name}_effective.jsonl', effective[name])
    write_json(CLICK_OUT / 'content_overlap_and_exclusion_audit.json', overlap)
    write_json(CLICK_OUT / 'coverage_audit.json', click_coverage)
    write_jsonl(CLICK_OUT / 'deleted_formal_targets_if_original_runner_used.jsonl', [row for dataset in click_coverage.values() for row in dataset['deleted_targets']])
    with (CLICK_OUT / 'coverage_by_model.csv').open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(model_rows[0]))
        writer.writeheader()
        writer.writerows(model_rows)
    write_json(CLICK_OUT / 'coverage_by_model.json', {'models': model_rows})
    write_json(CLICK_OUT / 'source_and_code_hashes.json', source_records)
    protection_after = formal_protection()
    write_json(STOP_OUT / 'formal_and_simple_protection_after.json', protection_after)
    write_json(CLICK_OUT / 'formal_and_simple_protection_after.json', protection_after)
    prediction_records = {method: file_record(STOP_OUT / 'predictions' / f'{method}_stop_predictions.jsonl') for method in METHODS}
    metric_records = {method: file_record(STOP_OUT / 'metrics' / f'{method}_metrics_by_dataset.json') for method in METHODS}
    run_manifest = {'schema_version': 'TRADITIONAL_STOP_BASELINES_USERSTUDY_DEV_v1', 'status': 'complete_and_frozen', 'created_at_utc': datetime.now(timezone.utc).isoformat(), 'data_roles': {'development': 'UserStudy development data / baseline parameter-estimation data; 20 sessions / 89 turns', 'heldout': 'UserStudy held-out internal validation data; 38 sessions / 186 turns; not used for thresholds'}, 'thresholds': {'satisfaction': thresholds['satisfaction_threshold'], 'frustration': thresholds['frustration_threshold']}, 'formal_targets': {'TianGong': 449, 'THUIR': 554, 'total': 1003}, 'predictions': prediction_records, 'metrics': metric_records, 'target_manifest': file_record(TARGETS), 'evaluator': file_record(EVALUATOR_SOURCE), 'formal_main_protection': protection_after, 'simple_baselines_v1_modified': False, 'api_calls': 0, 'llm_calls': 0, 'live_search_calls': 0}
    write_json(STOP_OUT / 'run_manifest.json', run_manifest)
    feasibility = {'schema_version': 'TRADITIONAL_CLICK_USERSTUDY_DEV_FEASIBILITY_v2', 'status': 'blocked_at_coverage_audit_no_formal_metrics_generated', 'training_configs': {'TianGong': 'A+B', 'THUIR': 'A+C'}, 'overlap_audit': overlap, 'coverage': click_coverage, 'decision_conditions': {'no_formal_labels_for_training': True, 'no_joint_train_valid_test_id_construction': False, 'no_formal_target_deletion': False, 'no_new_fallback': True, 'both_datasets_complete': False, 'core_model_definition_unchanged': True}, 'decision': 'do_not_run_PBM_UBM_DCM_DBN_formal_metrics', 'api_calls': 0, 'llm_calls': 0, 'live_search_calls': 0}
    write_json(CLICK_OUT / 'feasibility_decision.json', feasibility)
    report = f"# Traditional click feasibility audit v2\n\nStatus: **blocked at coverage audit; PBM/UBM/DCM/DBN were not trained and no partial formal metrics were generated**.\n\n- A: UserStudy development data / baseline parameter-estimation data, {len(effective['A'])} sessions / {sum((x['turn_count'] for x in effective['A']))} turns.\n- B: TianGong formal-disjoint click-valid pool, {len(effective['B'])} sessions / {sum((x['turn_count'] for x in effective['B']))} turns.\n- C: THUIR formal-disjoint click-valid pool, {len(effective['C'])} sessions / {sum((x['turn_count'] for x in effective['C']))} turns.\n- Session-ID and content-fingerprint exclusions are recorded in `content_overlap_and_exclusion_audit.json`; formal targets were never removed.\n\n## Original runner coverage\n\n- TianGong A+B: {click_coverage['tiangong_qref']['original_runner_retained_targets']}/449 retained; {click_coverage['tiangong_qref']['original_runner_deleted_targets']} deleted because their query identity is unseen in training.\n- THUIR A+C: {click_coverage['thuir_usefulness_official_v1']['original_runner_retained_targets']}/554 retained; {click_coverage['thuir_usefulness_official_v1']['original_runner_deleted_targets']} deleted for the same reason.\n\nPBM, UBM, DCM and DBN share this coverage because `Utils.filter_sessions` runs before model construction. The PyClick parameter container can lazily instantiate defaults for unseen query-document pairs, but the frozen runner never invokes that path for unseen queries. Treating it as a fallback would be a new method rule. The upstream runner also builds query/document IDs from the full evaluated dataset before splitting. Conditions 2, 3 and 5 therefore fail; formal metrics are prohibited.\n"
    write_text_new(CLICK_OUT / 'feasibility_report.md', report)
    stop_summary_lines = []
    for method in METHODS:
        for dataset in ('tiangong_qref', 'thuir_usefulness_official_v1'):
            value = metrics[method][dataset]['strict_coverage']
            stop_summary_lines.append(f"| {method} | {dataset} | {value['n']} | {value['accuracy']:.9f} | {value['precision']:.9f} | {value['recall']:.9f} | {value['f1']:.9f} |")
    stop_report = f'# Traditional Stop baselines — UserStudy-development thresholds\n\nThresholds were frozen exclusively on **UserStudy development data / baseline parameter-estimation data (20 sessions / 89 turns)**: Satisfaction `7.4`, Frustration `34.6`. UserStudy held-out 38/186 was evaluated only after freezing and did not change either threshold.\n\n| Method | Dataset | Turns | Accuracy | Precision | Recall | F1 |\n|---|---|---:|---:|---:|---:|---:|\n{chr(10).join(stop_summary_lines)}\n\nAll three methods cover 1,003/1,003 formal Stop targets, with zero missing, extra, duplicate, request-hash mismatch or parse failure. API/LLM/live-search calls: 0/0/0.\n'
    write_text_new(STOP_OUT / 'results_summary.md', stop_report)
    for directory in (STOP_OUT, CLICK_OUT):
        artifacts = [file_record(path) for path in sorted(directory.rglob('*')) if path.is_file() and path.name != 'artifact_ledger.json']
        write_json(directory / 'artifact_ledger.json', {'schema_version': 'OFFLINE_TRADITIONAL_BASELINE_ARTIFACT_LEDGER_v1', 'status': 'complete', 'artifacts': artifacts, 'api_calls': 0, 'llm_calls': 0, 'live_search_calls': 0})
    print(json.dumps({'status': 'complete', 'thresholds': {'satisfaction': thresholds['satisfaction_threshold'], 'frustration': thresholds['frustration_threshold']}, 'prediction_sha256': {name: record['sha256'] for name, record in prediction_records.items()}, 'metric_sha256': {name: record['sha256'] for name, record in metric_records.items()}, 'click_models_run': 0, 'api_calls': 0, 'llm_calls': 0, 'live_search_calls': 0}, ensure_ascii=False, indent=2))
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
