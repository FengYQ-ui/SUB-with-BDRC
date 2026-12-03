from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Adapt frozen TianGong/THUIR click targets to the C30 WP-R replay contract.

This is a transfer supplement on existing frozen evaluation sets. It does not
retune WP-R, does not use Query targets, and does not invent missing rows.

HISTORICAL_TRANSFER_DECISION is UserStudy A20 WP-R. It is not the current
paper click method. The current method is dataset-specific and is read from
configs/current_methods.json by src.click_c30.current_method.
"""
import json
import math
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any
HISTORICAL_TRANSFER_DECISION = 'WP-R'
from simulation.click.decision import METHOD as C30_METHOD
from simulation.click.learning import UnfittedParametersError, assert_development_parameter_source, read_fitted_parameters
from simulation.click.position_rule import METHOD_NAMES, N_MAX, S_MAX, wpr_constraint_value
from simulation.click.prompt_builder import DEFAULT_PROMPT_PATH, build_prompt, canonical_visible_ranks, history_snippet_alignment, observable_input, rank_position_map
from utils.hashing import sha256_file
from utils.io import read_json, read_jsonl
from utils.leakage import GLOBAL_FORBIDDEN_KEYS, forbidden_key_hits
from data.adapter import sample_id
from data.bridge import to_legacy_module_rows
from data.prompt_views import clean_text
from data.splits import load_split
ROOT = __import__('project_paths').ROOT
TASK_UNAVAILABLE = 'TASK_UNAVAILABLE'
FROZEN_CLICK_MANIFEST = ROOT / 'outputs' / 'evaluation' / 'tiangong155_thuir155_usimagent_aligned_v1' / 'preflight_v2' / 'final_target_manifest.jsonl'
TG_UNIFIED = ROOT / 'outputs' / 'sampling' / 'tiangong_155_stratified_random_v1' / 'selected_turns_unified.jsonl'
TH_UNIFIED = ROOT / 'data' / 'processed' / 'thuir_usefulness_top10_v2' / 'thuir_module_top10_safe_unified_v1.jsonl'
C25_TRANSFER_PATH = ROOT / 'outputs' / 'evaluation' / 'tiangong155_thuir155_usimagent_aligned_v1' / 'formal_run_v1' / 'evaluation_predictions' / 'click_predictions.jsonl'
DEV_EXPERIMENT = ROOT / 'analysis' / 'c30_offline_decision_layer_p_w_wp_wpr_v1'
DEV_GENERATE = ROOT / 'outputs' / 'click_c30' / 'development_generate_v1'
DEV_LEARN = ROOT / 'outputs' / 'click_c30' / 'development_learn_v1'
DEV_FINAL_PARAMS = DEV_EXPERIMENT / 'final_parameters.json'
DEV_C30_PARAMS = DEV_LEARN / 'c30_parameters.json'
USERSTUDY_SPLIT = ROOT / 'data' / 'splits' / 'session_split_v1.json'
USERSTUDY_HELDOUT_GENERATE = ROOT / 'outputs' / 'click_c30' / 'userstudy_heldout_generate_v1'
C25_THRESHOLD = 7
DATASETS: dict[str, dict[str, Any]] = {'tiangong': {'key': 'tiangong', 'dataset_id': 'tiangong_qref', 'label': 'TianGong', 'expected_sessions': 155, 'expected_targets': 449, 'unified_path': TG_UNIFIED, 'generate_dir': ROOT / 'outputs' / 'click_c30' / 'tiangong_transfer_generate_v1', 'split_name': 'tiangong_transfer', 'task_expected_unavailable': True, 'display_name': 'TianGong'}, 'thuir': {'key': 'thuir', 'dataset_id': 'thuir_usefulness_official_v1', 'label': 'THUIR', 'expected_sessions': 155, 'expected_targets': 554, 'unified_path': TH_UNIFIED, 'generate_dir': ROOT / 'outputs' / 'click_c30' / 'thuir_transfer_generate_v1', 'split_name': 'thuir_transfer', 'task_expected_unavailable': False, 'display_name': 'THUIR'}}
FORBIDDEN_OBSERVABLE = set(GLOBAL_FORBIDDEN_KEYS) | {'click_labels', 'future_query', 'future_serp', 'predicted_click', 'predicted_stop', 'old_click_prediction', 'reference_clicks', 'evaluation_only', 'query_satisfaction', 'task_satisfaction'}

def same_number(left: Any, right: Any) -> bool:
    return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=0.0)

def resolve_dataset_keys(name: str | None) -> list[str]:
    if name in {None, '', 'all'}:
        return ['tiangong', 'thuir']
    if name not in DATASETS:
        raise ValueError(f'unknown transfer dataset: {name}')
    return [name]

def unified_sample_id(row: Mapping[str, Any]) -> str:
    return f"{row['dataset_id']}::{row['session_id']}::{row['turn_position']}"

def load_frozen_click_targets(dataset_id: str, manifest_path: Path=FROZEN_CLICK_MANIFEST) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    click_rows: list[dict[str, Any]] = []
    ignored = {'query': 0, 'stop': 0, 'other': 0}
    for item in read_jsonl(manifest_path):
        if item.get('dataset_id') != dataset_id:
            continue
        module = item.get('module')
        if module == 'click':
            click_rows.append(item)
        elif module in ignored:
            ignored[module] += 1
        else:
            ignored['other'] += 1
    ids = [unified_sample_id(item) for item in click_rows]
    return (click_rows, {'dataset_id': dataset_id, 'n_click_targets': len(click_rows), 'n_click_sessions': len({item['session_id'] for item in click_rows}), 'unique_ids': len(set(ids)), 'duplicate_ids': len(ids) - len(set(ids)), 'query_targets_ignored': ignored['query'], 'stop_targets_ignored': ignored['stop'], 'other_modules_ignored': ignored['other'], 'used_query_targets': False})

def index_unified_rows(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    duplicates: list[str] = []
    n = 0
    for row in read_jsonl(path):
        n += 1
        key = unified_sample_id(row)
        if key in by_id:
            duplicates.append(key)
        by_id[key] = row
    return (by_id, {'path': str(path.as_posix()), 'n_source_rows': n, 'n_indexed': len(by_id), 'duplicate_ids': duplicates})

def convert_unified_to_c30(unified: Mapping[str, Any], *, frozen_target: Mapping[str, Any] | None=None) -> dict[str, Any]:
    legacy = to_legacy_module_rows([dict(unified)])[0]
    stored = list(unified.get('stored_serp') or [])
    if len(legacy['serp_results']) != len(stored):
        raise ValueError(f'{unified_sample_id(unified)} stored_serp / serp_results length mismatch')
    for dest, src in zip(legacy['serp_results'], stored):
        dest['original_result_rank'] = src.get('original_result_rank', src.get('result_rank'))
        source_id = src.get('source_result_id')
        if source_id in {None, ''}:
            source_id = src.get('docno')
        dest['source_result_id'] = source_id
        dest['result_rank'] = src.get('result_rank')
        if dest.get('snippet') is None:
            dest['snippet'] = ''
    task_text = clean_text(legacy.get('task_description'))
    if not task_text:
        legacy['task_description'] = TASK_UNAVAILABLE
        legacy['task_unavailable_applied'] = True
        legacy['task_source'] = 'literal_TASK_UNAVAILABLE_because_dataset_task_empty'
    else:
        legacy['task_unavailable_applied'] = False
        legacy['task_source'] = 'dataset_task'
    if frozen_target is not None:
        legacy['frozen_request_id'] = frozen_target.get('request_id')
        legacy['frozen_module'] = frozen_target.get('module')
        if list(frozen_target.get('reference_clicks') or []) != list(legacy.get('clicked_ranks') or []):
            raise ValueError(f'{unified_sample_id(unified)} reference_clicks != click_labels')
    legacy['transfer_source_schema'] = unified.get('schema_version')
    return legacy

def transfer_rank_position_map(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    mapping = rank_position_map(row)
    results = list(row.get('serp_results') or [])
    enriched: list[dict[str, Any]] = []
    for item, src in zip(mapping, results):
        original = src.get('original_result_rank')
        if original is None:
            original = src.get('result_rank')
        if original is None and src.get('rank') is not None:
            original = int(src['rank']) + 1
        enriched.append({'rank': item['rank'], 'display_position': item['display_position'], 'source_rank': item.get('source_rank'), 'original_result_rank': original, 'source_result_id': src.get('source_result_id'), 'result_rank': src.get('result_rank')})
    return enriched

def load_dataset_bundle(dataset_key: str) -> dict[str, Any]:
    spec = DATASETS[dataset_key]
    targets, module_audit = load_frozen_click_targets(spec['dataset_id'])
    unified_by_id, source_audit = index_unified_rows(spec['unified_path'])
    missing: list[str] = []
    rows: list[dict[str, Any]] = []
    for target in targets:
        key = unified_sample_id(target)
        unified = unified_by_id.get(key)
        if unified is None:
            missing.append(key)
            continue
        rows.append(convert_unified_to_c30(unified, frozen_target=target))
    expected_ids = [sample_id(row) for row in rows]
    joined = set(expected_ids)
    unused_source = [key for key in unified_by_id if key.startswith(f"{spec['dataset_id']}::") and key not in joined]
    unique_sessions = list(dict.fromkeys((str(row['session_id']) for row in rows)))
    return {'spec': spec, 'dataset_key': dataset_key, 'rows': rows, 'rows_by_id': {sample_id(row): row for row in rows}, 'expected_ids': expected_ids, 'unique_sessions': unique_sessions, 'frozen_targets': targets, 'module_audit': module_audit, 'source_audit': source_audit, 'missing_source_ids': missing, 'n_unused_unified_rows': len(unused_source), 'unused_unified_rows_not_evaluated': True, 'query_targets_not_used': True}

def source_selected_params() -> dict[str, Any]:
    payload = read_json(DEV_FINAL_PARAMS)
    selected = {}
    for name in METHOD_NAMES:
        selected[name] = dict(payload[name]['selected'])
    c30 = read_json(DEV_C30_PARAMS)
    selected['C30'] = {'alpha': c30['parameters']['alpha'], 'beta': c30['parameters']['beta'], 'b': c30['parameters']['b'], 'theta': c30['parameters']['theta'], 'C': c30['parameters']['C']}
    return {'selected': selected, 'c30_payload': c30, 'pw_payload': payload}

def verify_frozen_parameters(config: Mapping[str, Any]) -> dict[str, Any]:
    sources = source_selected_params()
    frozen = config['frozen_development_parameters']
    mismatches = []
    missing = []
    for name, expected in frozen.items():
        got = sources['selected'].get(name)
        if got is None:
            missing.append(name)
            continue
        for key, value in expected.items():
            if key not in got:
                missing.append(f'{name}.{key}')
                continue
            if not same_number(got[key], value):
                mismatches.append({'key': f'{name}.{key}', 'frozen': value, 'source': got[key]})
    split = load_split(USERSTUDY_SPLIT)
    c30_ok = True
    c30_error = None
    try:
        assert_development_parameter_source(sources['c30_payload'], split)
        loaded = read_fitted_parameters(DEV_C30_PARAMS)
        for key in ('alpha', 'beta', 'b', 'theta'):
            if not same_number(loaded[key], frozen['C30'][key]):
                mismatches.append({'key': f'C30.loaded.{key}', 'frozen': frozen['C30'][key], 'source': loaded[key]})
    except (UnfittedParametersError, ValueError) as exc:
        c30_ok = False
        c30_error = str(exc)
    wpr = frozen['WP-R']
    constraint = wpr_constraint_value(wpr['tau'], wpr['gamma'], config['n_max'])
    return {'matched': not mismatches and (not missing) and c30_ok, 'mismatches': mismatches, 'missing': missing, 'c30_parameter_file_readable': c30_ok, 'c30_error': c30_error, 'heldout_used_on_c30_file': bool(sources['c30_payload'].get('heldout_used')), 'transfer_data_not_used_for_parameter_selection': True, 'wpr_constraint_value': constraint, 'wpr_feasible': constraint < S_MAX, 'gamma_nonnegative': all((float(frozen[name].get('gamma', 0.0)) >= 0 for name in ('W', 'WP', 'WP-R'))), 'loaded_from_source': sources['selected'], 'apply_from_saved_files_not_rounded_report_values': True, 'n_max': config['n_max'], 'n_max_not_retuned_on_transfer': True, 'source_paths': {'pw': str(DEV_FINAL_PARAMS.as_posix()), 'c30': str(DEV_C30_PARAMS.as_posix())}}

def _leak_tokens(dumped: str) -> list[str]:
    hits = []
    for token in ('clicked_ranks', 'click_labels', 'stop_label', 'context_text', 'session_query_count', 'session_length', 'predicted_click', 'predicted_stop', 'reference_clicks', 'future_query'):
        if token in dumped:
            hits.append(token)
    return hits

def audit_dataset_inputs(bundle: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    spec = bundle['spec']
    issues: list[dict[str, Any]] = []
    input_failures: list[dict[str, Any]] = []
    depths: list[int] = []
    task_unavailable = 0
    task_present = 0
    prompt_sha = sha256_file(DEFAULT_PROMPT_PATH)
    if prompt_sha != config['prompt']['file_sha256']:
        issues.append({'issue': 'prompt_hash_mismatch', 'stored': config['prompt']['file_sha256'], 'current': prompt_sha})
    expected_sessions = spec['expected_sessions']
    expected_targets = spec['expected_targets']
    unique_ids = len(set(bundle['expected_ids'])) == len(bundle['expected_ids'])
    if not unique_ids:
        issues.append({'issue': 'duplicate_target_id'})
    if bundle['missing_source_ids']:
        issues.append({'issue': 'frozen_click_targets_missing_from_unified', 'ids': bundle['missing_source_ids'][:20]})
    if bundle['module_audit']['duplicate_ids']:
        issues.append({'issue': 'duplicate_frozen_click_ids'})
    counts_match = unique_ids and (not bundle['missing_source_ids']) and (len(bundle['rows']) == expected_targets) and (len(bundle['unique_sessions']) == expected_sessions) and (bundle['module_audit']['n_click_targets'] == expected_targets) and (bundle['module_audit']['n_click_sessions'] == expected_sessions) and (bundle['module_audit']['query_targets_ignored'] >= 0) and (not bundle['module_audit']['used_query_targets'])
    if not counts_match:
        issues.append({'issue': 'frozen_click_count_mismatch', 'n_rows': len(bundle['rows']), 'n_sessions': len(bundle['unique_sessions']), 'expected_targets': expected_targets, 'expected_sessions': expected_sessions})
    for row in bundle['rows']:
        target_id = sample_id(row)
        mapping = transfer_rank_position_map(row)
        visible = canonical_visible_ranks(row)
        depths.append(len(visible))
        source_ok = all((item.get('rank') == index for index, item in enumerate(row['serp_results'])))
        display_ok = [item['display_position'] for item in mapping] == list(range(1, len(mapping) + 1))
        rank_ok = [item['rank'] for item in mapping] == visible == list(range(1, len(mapping) + 1))
        original_ok = True
        for item in mapping:
            src = row['serp_results'][int(item['display_position']) - 1]
            want = src.get('original_result_rank')
            if want is None:
                want = src.get('result_rank')
            if item.get('original_result_rank') != want:
                original_ok = False
                break
            if item.get('source_rank') != src.get('rank'):
                original_ok = False
                break
        if not source_ok or not display_ok or (not rank_ok) or (not original_ok):
            input_failures.append({'target_id': target_id, 'reason': 'rank_or_display_position_mapping'})
            continue
        if row.get('task_unavailable_applied'):
            task_unavailable += 1
            if row.get('task_description') != TASK_UNAVAILABLE:
                input_failures.append({'target_id': target_id, 'reason': 'task_unavailable_not_literal'})
            if clean_text(row.get('current_query')) == TASK_UNAVAILABLE:
                input_failures.append({'target_id': target_id, 'reason': 'task_synthesized_from_query'})
        else:
            task_present += 1
            if row.get('task_description') == TASK_UNAVAILABLE:
                input_failures.append({'target_id': target_id, 'reason': 'real_task_replaced_with_unavailable'})
        try:
            observable = observable_input(row)
            prompt, _, meta = build_prompt(row, DEFAULT_PROMPT_PATH)
        except Exception as exc:
            input_failures.append({'target_id': target_id, 'reason': 'input_build_failed', 'error': str(exc)})
            continue
        blocked = forbidden_key_hits(observable, FORBIDDEN_OBSERVABLE)
        if blocked:
            input_failures.append({'target_id': target_id, 'reason': 'forbidden_input_fields', 'fields': blocked})
        leaked = _leak_tokens(json_dumps(observable) + '\n' + prompt)
        if leaked:
            input_failures.append({'target_id': target_id, 'reason': 'leaked_tokens', 'fields': leaked})
        if '{{' in prompt:
            input_failures.append({'target_id': target_id, 'reason': 'unresolved_placeholder'})
        if meta['prompt_file_sha256'] != prompt_sha:
            input_failures.append({'target_id': target_id, 'reason': 'prompt_file_sha256_mismatch'})
        history_positions = [int(item['turn_position']) for item in observable['observed_history_before_current_turn']]
        if any((position >= int(row['turn_position']) for position in history_positions)):
            input_failures.append({'target_id': target_id, 'reason': 'current_or_future_history'})
        if len(observable['current_serp']) != len(visible):
            input_failures.append({'target_id': target_id, 'reason': 'not_all_visible_results_scored'})
    if spec['task_expected_unavailable'] and task_present:
        issues.append({'issue': 'tiangong_unexpected_real_task', 'n': task_present})
    if not spec['task_expected_unavailable'] and task_unavailable:
        issues.append({'issue': 'thuir_unexpected_task_unavailable', 'n': task_unavailable})
    history = history_snippet_alignment(bundle['rows'])
    if history['current_turn_clicks_present_in_history']:
        issues.append({'issue': 'current_turn_in_history', 'target_ids': history['current_turn_clicks_present_in_history']})
    if input_failures:
        issues.append({'issue': 'input_build_or_mapping', 'n': len(input_failures), 'failures': input_failures[:30]})
    session_sizes: dict[str, int] = defaultdict(int)
    for row in bundle['rows']:
        session_sizes[str(row['session_id'])] += 1
    smoke_session = None
    smoke_with_history = None
    if bundle['unique_sessions']:
        smoke_session = min(bundle['unique_sessions'], key=lambda sid: (session_sizes[sid], bundle['unique_sessions'].index(sid)))
        with_history = [sid for sid in bundle['unique_sessions'] if session_sizes[sid] >= 2]
        if with_history:
            smoke_with_history = min(with_history, key=lambda sid: (session_sizes[sid], bundle['unique_sessions'].index(sid)))
    return {'dataset_key': bundle['dataset_key'], 'dataset_id': spec['dataset_id'], 'label': spec['label'], 'n_sessions': len(bundle['unique_sessions']), 'n_targets': len(bundle['rows']), 'expected_sessions': expected_sessions, 'expected_targets': expected_targets, 'unique_target_ids': unique_ids, 'counts_match_frozen_click_manifest': counts_match, 'query_targets_ignored': bundle['module_audit']['query_targets_ignored'], 'stop_targets_ignored': bundle['module_audit']['stop_targets_ignored'], 'n_unused_unified_rows': bundle['n_unused_unified_rows'], 'missing_source_ids': bundle['missing_source_ids'], 'task_unavailable_n': task_unavailable, 'task_present_n': task_present, 'task_unavailable_literal': TASK_UNAVAILABLE, 'task_not_synthesized_from_query_or_clicks': True, 'min_visible': min(depths) if depths else None, 'max_visible': max(depths) if depths else None, 'n_max': config['n_max'], 'n_max_matches_contract': config['n_max'] == N_MAX and (not depths or max(depths) <= N_MAX), 'n_max_not_retuned_on_transfer': True, 'history_audit': {'current_turn_in_history': history['current_turn_clicks_present_in_history'], 'history_title_not_in_previous_serp': history['history_title_not_in_previous_serp'], 'history_snippet_differs_target_ids': history['history_snippet_differs_target_ids'], 'uses_sanitized_history_as_stored': True, 'current_observation_not_used': True, 'note': 'history_snippet_differs is an audit flag, not a reason to drop sessions'}, 'input_failures': input_failures, 'issues': issues, 'split_ok_without_deletion': counts_match and (not input_failures) and (not bundle['missing_source_ids']), 'smoke_session_id': smoke_session, 'smoke_session_turns': session_sizes.get(str(smoke_session), 0) if smoke_session else 0, 'smoke_with_history_session_id': smoke_with_history, 'smoke_with_history_turns': session_sizes.get(str(smoke_with_history), 0) if smoke_with_history else 0, 'session_turn_counts': dict(session_sizes), 'not_a_new_blind_test': True}

def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)

def audit_c25(bundle: Mapping[str, Any], path: Path=C25_TRANSFER_PATH) -> dict[str, Any]:
    expected_ids = list(bundle['expected_ids'])
    if not path.is_file():
        return {'available': False, 'path': str(path.as_posix()), 'complete': False, 'missing_ids': expected_ids, 'prediction_field': 'predicted_clicks', 'do_not_impute_missing_as_empty': True, 'do_not_rerun_c25': True}
    records: dict[str, dict[str, Any]] = {}
    duplicates: list[str] = []
    thresholds: dict[Any, int] = defaultdict(int)
    for item in read_jsonl(path):
        target_id = str(item.get('sample_id') or item.get('target_id') or '')
        if not target_id:
            continue
        if target_id in records:
            duplicates.append(target_id)
        records[target_id] = item
        thresholds[item.get('selection_threshold')] += 1
    missing: list[str] = []
    field_missing: list[str] = []
    invalid: list[str] = []
    empty_legal: list[str] = []
    threshold_mismatch: list[str] = []
    metric_rows: list[dict[str, Any]] = []
    for row in bundle['rows']:
        target_id = sample_id(row)
        visible = canonical_visible_ranks(row)
        if target_id not in records:
            missing.append(target_id)
            continue
        item = records[target_id]
        if item.get('selection_threshold') not in {None, C25_THRESHOLD}:
            threshold_mismatch.append(target_id)
        if 'predicted_clicks' not in item or item.get('predicted_clicks') is None:
            field_missing.append(target_id)
            continue
        predicted = [int(rank) for rank in item.get('predicted_clicks')]
        if any((rank not in visible for rank in predicted)):
            invalid.append(target_id)
            continue
        if not predicted:
            empty_legal.append(target_id)
        metric_rows.append({'target_id': target_id, 'session_id': row['session_id'], 'turn_position': row['turn_position'], 'visible_ranks': visible, 'rank_position_map': transfer_rank_position_map(row), 'predicted_clicks': predicted, 'clicked_ranks': predicted, 'true_clicks': list(row['clicked_ranks']), 'parse_success': True, 'method': 'C25', 'selection_threshold_recorded': item.get('selection_threshold')})
    complete = not missing and (not field_missing) and (not invalid) and (not duplicates) and (len(metric_rows) == len(expected_ids))
    return {'available': True, 'path': str(path.as_posix()), 'prediction_field': 'predicted_clicks', 'n_expected': len(expected_ids), 'n_valid': len(metric_rows), 'missing_ids': missing, 'n_missing': len(missing), 'field_missing_ids': field_missing, 'n_field_missing': len(field_missing), 'invalid_ids': invalid, 'n_invalid': len(invalid), 'duplicate_ids': duplicates, 'legal_empty_click_ids': empty_legal, 'n_legal_empty': len(empty_legal), 'selection_threshold_counts': {str(key): value for key, value in thresholds.items()}, 'selection_threshold_expected': C25_THRESHOLD, 'n_threshold_mismatch': len(threshold_mismatch), 'complete': complete, 'predictions': metric_rows if complete else [], 'do_not_impute_missing_as_empty': True, 'do_not_shrink_common_target_set': True, 'do_not_rerun_c25': True, 'do_not_convert_c25_scores_into_c30_opening_score': True, 'c25_prompt_and_pipeline_differ_from_c30': True, 'caveat': 'C25 prompt and generation pipeline differ from C30; do not attribute all WP-R vs C25 differences to the eligibility constraint'}
PROTECTED_PATHS = (DEV_GENERATE, DEV_LEARN, DEV_EXPERIMENT, ROOT / 'analysis' / 'c30_position_penalty_llm_score_diagnosis_v1', ROOT / 'analysis' / 'c30_wpr_userstudy_heldout_supplement_v1', USERSTUDY_HELDOUT_GENERATE, C25_TRANSFER_PATH, FROZEN_CLICK_MANIFEST, TG_UNIFIED, TH_UNIFIED, ROOT / 'outputs' / 'frozen_reference', ROOT / 'outputs' / 'evaluation' / 'tiangong155_thuir155_usimagent_aligned_v1' / 'formal_run_v1')

def assert_protected_output(path: Path) -> None:
    resolved = path.resolve()
    for protected in PROTECTED_PATHS:
        root = protected.resolve()
        if resolved == root or (root.is_dir() and root in resolved.parents):
            raise SystemExit(f'refusing to write into protected artifact: {path}')
        if root.is_file() and resolved == root:
            raise SystemExit(f'refusing to overwrite protected file: {path}')
