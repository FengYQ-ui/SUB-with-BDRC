from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Re-estimate Satisfaction/Frustration/F&S on the frozen 166-session stop development list.

Does not call an API, does not overwrite historical predictions, and does not
select a threshold version from external test scores.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any
ROOT = __import__('project_paths').ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from utils.hashing import sha256_file, sha256_json
from utils.io import read_json, read_jsonl, write_json, write_jsonl
from simulation.stop.evaluate import condition_metrics
OUT = Path(__file__).resolve().parent
QGE2 = ROOT / 'data' / 'processed' / 'canonical_replay_adapter_userstudy_qge2_variable_k_v1.jsonl'
QGE2_SPLIT = ROOT / 'data' / 'splits' / 'session_split_userstudy_qge2_v1.json'
QGT3 = ROOT / 'data' / 'processed' / 'canonical_replay_adapter_userstudy_qgt3_variable_k_v1.jsonl'
QGT3_SPLIT = ROOT / 'data' / 'splits' / 'session_split_v1.json'
OLD_FREEZE = ROOT / 'outputs' / 'evaluation' / 'tiangong155_thuir155_usimagent_aligned_v1' / 'traditional_stop_baselines_userstudy_dev_v1' / 'threshold_freeze.json'
TARGETS = ROOT / 'outputs' / 'evaluation' / 'tiangong155_thuir155_usimagent_aligned_v1' / 'preflight_v2' / 'final_target_manifest.jsonl'
PLAN = ROOT / 'outputs' / 'evaluation' / 'tiangong155_thuir155_usimagent_aligned_v1' / 'preflight_v2' / 'final_session_execution_plan.jsonl'
DYNAMIC_PREDICTIONS = (ROOT / 'outputs' / 'stop_need_tracking' / 'dynamic_thuir_main_155_v1' / 'predictions_dynamic.jsonl', ROOT / 'outputs' / 'stop_need_tracking' / 'dynamic_tiangong_pilot20_v1' / 'predictions_dynamic.jsonl', ROOT / 'outputs' / 'stop_need_tracking' / 'dynamic_tiangong_main155_excluding_pilot20_v1' / 'predictions_dynamic.jsonl')
FIXED_DEPTH_PREDICTIONS = ROOT / 'outputs' / 'evaluation' / 'tiangong155_thuir155_usimagent_aligned_v1' / 'formal_baselines_offline_v1' / 's5_fixed_depth_4' / 'stop_predictions.jsonl'
JOINT_115 = ROOT / 'experiments' / 'stop_need_tracking' / 'frozen_v1' / 'inventories' / 'session_ids.json'
OLD_SATISFACTION = 7.4
OLD_FRUSTRATION = 34.6

def fail(message: str) -> None:
    raise RuntimeError(message)

def read_rows(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path)

def turn_count(row: dict[str, Any]) -> dict[str, Any]:
    """Count one turn by display rank. Invalid turns stay in the record."""
    problems: list[str] = []
    serp = row.get('serp_results')
    if not isinstance(serp, list) or not serp:
        return {'valid': False, 'problems': ['serp_results_missing_or_empty'], 'serp_length': 0, 'click_set_size': 0, 'unclicked': 0, 'duplicate_display_ranks_collapsed': 0}
    stored_ranks = [item.get('rank') if isinstance(item, dict) else None for item in serp]
    if stored_ranks != list(range(len(serp))):
        problems.append('serp_rank_not_zero_based_contiguous')
    expected = list(range(1, len(serp) + 1))
    declared = row.get('serp_result_count')
    if declared is not None and int(declared) != len(serp):
        problems.append('serp_result_count_mismatch')
    clicked_raw = row.get('clicked_ranks')
    if not isinstance(clicked_raw, list):
        problems.append('clicked_ranks_not_a_list')
        clicked_raw = []
    seen: set[int] = set()
    duplicates = 0
    unresolved = 0
    for rank in clicked_raw:
        if type(rank) is not int or rank not in set(expected):
            unresolved += 1
            continue
        if rank in seen:
            duplicates += 1
            continue
        seen.add(rank)
    if unresolved:
        problems.append('unresolved_or_out_of_range_clicks')
    vector = row.get('clicked_binary_vector')
    if not isinstance(vector, list) or len(vector) != len(serp):
        problems.append('clicked_binary_vector_length_mismatch')
    else:
        vector_ranks = {index + 1 for index, value in enumerate(vector) if int(value) == 1}
        if vector_ranks != seen:
            problems.append('binary_vector_disagrees_with_deduped_display_ranks')
    return {'valid': not problems, 'problems': problems, 'serp_length': len(serp), 'click_set_size': len(seen), 'unclicked': len(serp) - len(seen), 'duplicate_display_ranks_collapsed': duplicates, 'unresolved_clicks': unresolved}

def session_record(session_id: str, rows: list[dict[str, Any]], source: str) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: int(row['turn_position']))
    positions = [int(row['turn_position']) for row in ordered]
    problems: list[str] = []
    if positions != list(range(1, len(ordered) + 1)):
        problems.append('turn_positions_not_contiguous')
    turns = []
    clicked = unclicked = results = duplicates = unresolved = 0
    invalid_turns = 0
    for row in ordered:
        counted = turn_count(row)
        turns.append({'turn_position': int(row['turn_position']), **counted})
        if not counted['valid']:
            invalid_turns += 1
        clicked += counted['click_set_size']
        unclicked += counted['unclicked']
        results += counted['serp_length']
        duplicates += counted['duplicate_display_ranks_collapsed']
        unresolved += counted['unresolved_clicks']
        problems.extend((f"t{row['turn_position']}:{item}" for item in counted['problems']))
    return {'session_id': session_id, 'source': source, 'valid': not problems, 'problems': problems, 'turn_count': len(ordered), 'result_items': results, 'clicked_result_items': clicked, 'unclicked_result_items': unclicked, 'invalid_turns': invalid_turns, 'duplicate_display_ranks_collapsed': duplicates, 'unresolved_clicks': unresolved, 'turns': turns}

def summarize(records: list[dict[str, Any]], name: str) -> dict[str, Any]:
    sessions = len(records)
    turns = sum((row['turn_count'] for row in records))
    results = sum((row['result_items'] for row in records))
    clicked = sum((row['clicked_result_items'] for row in records))
    unclicked = sum((row['unclicked_result_items'] for row in records))
    invalid = [row['session_id'] for row in records if not row['valid']]
    return {'name': name, 'sessions': sessions, 'turns': turns, 'result_items': results, 'clicked_result_items': clicked, 'unclicked_result_items': unclicked, 'mean_turns_per_session': turns / sessions if sessions else None, 'mean_results_per_session': results / sessions if sessions else None, 'satisfaction_threshold': clicked / sessions if sessions else None, 'frustration_threshold': unclicked / sessions if sessions else None, 'invalid_sessions': invalid, 'invalid_session_count': len(invalid), 'thresholds_use_every_listed_session': len(invalid) == 0}

def load_development(path: Path, split_path: Path, key: str) -> tuple[list[str], dict[str, list[dict[str, Any]]]]:
    split = read_json(split_path)
    ids = [str(item) for item in split[key]]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_rows(path):
        grouped[str(row['session_id'])].append(row)
    missing = [sid for sid in ids if sid not in grouped]
    if missing:
        fail(f'development list missing from adapter: {missing[:5]}')
    return (ids, grouped)

def external_turns() -> list[dict[str, Any]]:
    targets = [row for row in read_rows(TARGETS) if row.get('module') == 'stop']
    by_key = {(str(row['dataset_id']), str(row['session_id']), int(row['turn_position'])): row for row in targets}
    if len(by_key) != len(targets):
        fail('duplicate stop targets in the frozen manifest')
    plan_index: dict[tuple[str, str, int], dict[str, Any]] = {}
    for session in read_rows(PLAN):
        for turn in session['turns']:
            key = (str(turn['dataset_id']), str(turn['session_id']), int(turn['turn_position']))
            if key in plan_index:
                fail(f'duplicate execution-plan turn: {key}')
            plan_index[key] = turn
    rows = []
    for key, target in sorted(by_key.items(), key=lambda item: (item[0][0], item[0][1], item[0][2])):
        turn = plan_index.get(key)
        if turn is None:
            fail(f'stop target missing from execution plan: {key}')
        serp = list(turn['stored_serp'])
        ranks = [item.get('result_rank') for item in serp]
        if ranks != list(range(1, len(ranks) + 1)):
            fail(f'external SERP display ranks are not 1..K: {key}')
        clicks = [int(rank) for rank in turn.get('reference_clicks') or []]
        if any((rank < 1 or rank > len(serp) for rank in clicks)):
            fail(f'external click outside stored SERP: {key}')
        rows.append({'dataset_id': key[0], 'session_id': key[1], 'turn_id': str(target['turn_id']), 'turn_position': key[2], 'request_id': str(target['request_id']), 'target_id': f'{key[0]}::{key[1]}::{key[2]}', 'true_stop': int(target['reference_stop']), 'serp_length': len(serp), 'click_set_size': len(set(clicks))})
    return rows

def predict(rows: list[dict[str, Any]], method: str, satisfaction: float, frustration: float) -> list[dict[str, Any]]:
    state: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: {'clicked': 0, 'unclicked': 0, 'last': 0})
    ordered = sorted(rows, key=lambda row: (row['dataset_id'], row['session_id'], row['turn_position']))
    output = []
    for row in ordered:
        key = (row['dataset_id'], row['session_id'])
        current = state[key]
        if row['turn_position'] != current['last'] + 1:
            fail(f"external stop history is not contiguous: {key} turn {row['turn_position']}")
        current['clicked'] += row['click_set_size']
        current['unclicked'] += row['serp_length'] - row['click_set_size']
        current['last'] = row['turn_position']
        sat = int(current['clicked'] >= satisfaction)
        frus = int(current['unclicked'] >= frustration)
        if method == 'satisfaction':
            predicted = sat
        elif method == 'frustration':
            predicted = frus
        elif method == 'f_and_s':
            predicted = int(bool(sat or frus))
        else:
            fail(method)
        output.append({'method': method, 'threshold_version': 'qge2_166_mean' if (satisfaction, frustration) != (OLD_SATISFACTION, OLD_FRUSTRATION) else 'userstudy20_frozen', 'target_id': row['target_id'], 'dataset_id': row['dataset_id'], 'session_id': row['session_id'], 'turn_id': row['turn_id'], 'turn_position': row['turn_position'], 'request_id': row['request_id'], 'true_stop': row['true_stop'], 'predicted_stop': predicted, 'parse_success': True, 'cumulative_clicked_result_items': current['clicked'], 'cumulative_unclicked_result_items': current['unclicked'], 'satisfaction_threshold': satisfaction, 'frustration_threshold': frustration, 'comparison': '>=', 'f_and_s_rule': 'OR', 'filled_as_continue': False})
    return output

def load_dynamic() -> list[dict[str, Any]]:
    rows = []
    seen = set()
    for path in DYNAMIC_PREDICTIONS:
        for row in read_rows(path):
            key = str(row['target_id'])
            if key in seen:
                fail(f'duplicate Dynamic target: {key}')
            seen.add(key)
            rows.append(row)
    return rows

def load_fixed_depth(external: list[dict[str, Any]]) -> list[dict[str, Any]]:
    raw = {(str(row['dataset_id']), str(row['session_id']), int(row['turn_position'])): row for row in read_rows(FIXED_DEPTH_PREDICTIONS)}
    output = []
    for row in external:
        source = raw[row['dataset_id'], row['session_id'], row['turn_position']]
        predicted = int(source['predicted_stop'])
        if predicted != int(row['turn_position'] >= 4):
            fail(f"stored Fixed-Depth-4 prediction drifted: {row['target_id']}")
        output.append({'method': 'fixed_query_turn_4', 'not_upstream_result_count_fixed_depth': True, 'rule': 'stop = int(turn_position >= 4)', 'target_id': row['target_id'], 'dataset_id': row['dataset_id'], 'session_id': row['session_id'], 'turn_position': row['turn_position'], 'true_stop': row['true_stop'], 'predicted_stop': predicted, 'parse_success': True, 'filled_as_continue': False})
    return output

def metric_view(records: list[dict[str, Any]], dataset_id: str | None=None) -> dict[str, Any]:
    selected = [row for row in records if dataset_id is None or row['dataset_id'] == dataset_id]
    expected: dict[str, int] = defaultdict(int)
    for row in selected:
        expected[str(row['session_id'])] += 1
    metrics = condition_metrics(selected, expected_turns_by_session=expected)
    timing = metrics['session_timing_on_complete_successes']
    turn = metrics['turn_metrics_on_successes']
    return {'dataset_id': dataset_id or 'external_all', 'coverage': metrics['coverage'], 'n_complete_sessions': metrics['n_complete_sessions'], 'incomplete_session_ids': metrics['incomplete_session_ids'], 'turn': {key: turn[key] for key in ('n', 'tp', 'fp', 'fn', 'tn', 'precision', 'recall', 'f1', 'accuracy')}, 'timing': {key: timing[key] for key in ('n_sessions', 'on_time', 'early', 'never_stop', 'unexpected_after_true_end')}}

def slim_session(row: dict[str, Any]) -> dict[str, Any]:
    return {key: row[key] for key in row if key != 'turns'}

def main() -> int:
    if any((path.exists() for path in (OUT / 'threshold_freeze.json', OUT / 'development_session_counts.jsonl', OUT / 'predictions'))):
        fail(f'refusing to overwrite existing audit outputs in {OUT}')
    new_ids, qge2 = load_development(QGE2, QGE2_SPLIT, 'development_session_ids')
    old_ids, qgt3 = load_development(QGT3, QGT3_SPLIT, 'development_session_ids')
    if len(new_ids) != 166 or len(old_ids) != 20:
        fail(f'unexpected development sizes: new={len(new_ids)} old={len(old_ids)}')
    if not set(old_ids) <= set(new_ids):
        fail('the original 20 development sessions are not inside the 166-session list')
    joint_ids = set(read_json(JOINT_115)['session_ids']) if JOINT_115.is_file() else set()
    new_records = [session_record(sid, qge2[sid], 'qge2_166') for sid in new_ids]
    old_records = [session_record(sid, qgt3[sid], 'qgt3_20') for sid in old_ids]
    new_summary = summarize(new_records, 'qge2_development_166')
    old_summary = summarize(old_records, 'qgt3_development_20')
    new_summary['mean_turns_per_session'] = new_summary['turns'] / new_summary['sessions']
    old_summary['mean_turns_per_session'] = old_summary['turns'] / old_summary['sessions']
    if new_summary['invalid_session_count'] or old_summary['invalid_session_count']:
        write_json(OUT / 'invalid_development_sessions.json', {'qge2_166': [row for row in new_records if not row['valid']], 'qgt3_20': [row for row in old_records if not row['valid']], 'thresholds_not_frozen': True, 'sessions_not_deleted': True})
        fail('invalid development sessions were recorded and not deleted; thresholds were not frozen')
    if abs(old_summary['satisfaction_threshold'] - OLD_SATISFACTION) > 1e-12 or abs(old_summary['frustration_threshold'] - OLD_FRUSTRATION) > 1e-12:
        fail('recount of the original 20 sessions does not reproduce 7.4 and 34.6')
    frozen_old = read_json(OLD_FREEZE)
    if float(frozen_old['satisfaction_threshold']) != OLD_SATISFACTION or float(frozen_old['frustration_threshold']) != OLD_FRUSTRATION:
        fail('historical threshold file drifted')
    satisfaction = new_summary['satisfaction_threshold']
    frustration = new_summary['frustration_threshold']
    external = external_turns()
    dynamic = load_dynamic()
    dynamic_by_id = {row['target_id']: row for row in dynamic}
    missing_dynamic = [row['target_id'] for row in external if row['target_id'] not in dynamic_by_id]
    extra_dynamic = sorted(set(dynamic_by_id) - {row['target_id'] for row in external})
    label_mismatch = [row['target_id'] for row in external if row['target_id'] in dynamic_by_id and int(dynamic_by_id[row['target_id']]['true_stop']) != row['true_stop']]
    if missing_dynamic or extra_dynamic or label_mismatch:
        fail(f'Dynamic target alignment failed: missing={len(missing_dynamic)} extra={len(extra_dynamic)} label_mismatch={len(label_mismatch)}')
    methods = ('satisfaction', 'frustration', 'f_and_s')
    new_predictions = {method: predict(external, method, satisfaction, frustration) for method in methods}
    old_predictions = {method: predict(external, method, OLD_SATISFACTION, OLD_FRUSTRATION) for method in methods}
    fixed = load_fixed_depth(external)
    datasets = ('tiangong_qref', 'thuir_usefulness_official_v1')
    views = {}
    for method in methods:
        views[f'{method}__qge2_166'] = {'all': metric_view(new_predictions[method]), **{dataset: metric_view(new_predictions[method], dataset) for dataset in datasets}}
        views[f'{method}__userstudy20_frozen'] = {'all': metric_view(old_predictions[method]), **{dataset: metric_view(old_predictions[method], dataset) for dataset in datasets}}
    dynamic_rows = []
    for row in external:
        source = dynamic_by_id[row['target_id']]
        dynamic_rows.append({**source, 'dataset_id': row['dataset_id']})
    views['dynamic_existing'] = {'all': metric_view(dynamic_rows), **{dataset: metric_view(dynamic_rows, dataset) for dataset in datasets}}
    views['fixed_query_turn_4_existing'] = {'all': metric_view(fixed), **{dataset: metric_view(fixed, dataset) for dataset in datasets}, 'definition': 'stop = int(turn_position >= 4); query-turn index; not upstream cumulative result-count Fixed depth'}
    dynamic_failed = [row['target_id'] for row in dynamic_rows if not (row.get('parse_success') and row.get('predicted_stop') in {0, 1})]
    coverage = {'external_stop_targets': len(external), 'by_dataset': {dataset: sum((row['dataset_id'] == dataset for row in external)) for dataset in datasets}, 'dynamic_targets': len(dynamic_rows), 'dynamic_failed_targets': dynamic_failed, 'dynamic_failure_count': len(dynamic_failed), 'joint_success_equals_full_external_set': len(dynamic_failed) == 0, 'threshold_version_not_selected_by_test_score': True, 'development_not_replaced_by_joint_115': True, 'joint_115_session_count_not_used_for_thresholds': len(joint_ids)}
    freeze = {'schema_version': 'TRADITIONAL_STOP_QGE2_166_THRESHOLD_FREEZE_v1', 'development_list': 'session_split_userstudy_qge2_v1.json development_session_ids', 'development_list_sha256': sha256_file(QGE2_SPLIT), 'development_session_ids_sha256': sha256_json(new_ids), 'development_adapter_sha256': sha256_file(QGE2), 'sessions': 166, 'turns': new_summary['turns'], 'result_items': new_summary['result_items'], 'clicked_result_items': new_summary['clicked_result_items'], 'unclicked_result_items': new_summary['unclicked_result_items'], 'mean_turns_per_session': new_summary['mean_turns_per_session'], 'satisfaction_threshold': satisfaction, 'frustration_threshold': frustration, 'comparison_operator': '>=', 'f_and_s_rule': 'OR', 'no_rounding': True, 'no_f1_threshold_search': True, 'invalid_sessions_deleted': 0, 'not_the_115_joint_success_subset': True, 'old_thresholds_retained_for_transfer': {'satisfaction_threshold': OLD_SATISFACTION, 'frustration_threshold': OLD_FRUSTRATION, 'source_sessions': 20, 'source_turns': old_summary['turns']}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'predictions').mkdir()
    write_jsonl(OUT / 'development_session_counts.jsonl', [slim_session(row) for row in new_records])
    write_jsonl(OUT / 'old_development_session_counts.jsonl', [slim_session(row) for row in old_records])
    write_json(OUT / 'development_count_comparison.json', {'new': new_summary, 'old': old_summary})
    write_json(OUT / 'threshold_freeze.json', freeze)
    write_json(OUT / 'external_coverage.json', coverage)
    write_json(OUT / 'metrics.json', views)
    for method, rows in new_predictions.items():
        write_jsonl(OUT / 'predictions' / f'{method}_qge2_166.jsonl', rows)
    for method, rows in old_predictions.items():
        write_jsonl(OUT / 'predictions' / f'{method}_userstudy20_frozen.jsonl', rows)
    write_jsonl(OUT / 'predictions' / 'fixed_query_turn_4_existing.jsonl', fixed)
    print(json.dumps({'new': {key: new_summary[key] for key in ('sessions', 'turns', 'result_items', 'clicked_result_items', 'unclicked_result_items', 'mean_turns_per_session', 'satisfaction_threshold', 'frustration_threshold', 'invalid_session_count')}, 'old': {key: old_summary[key] for key in ('sessions', 'turns', 'result_items', 'clicked_result_items', 'unclicked_result_items', 'mean_turns_per_session', 'satisfaction_threshold', 'frustration_threshold', 'invalid_session_count')}, 'external_targets': len(external), 'dynamic_failures': len(dynamic_failed)}, ensure_ascii=False, indent=2))
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
