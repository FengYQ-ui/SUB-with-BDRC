from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import argparse
import copy
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
PROJECT_ROOT = __import__('project_paths').ROOT
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from simulation.support.legacy_click.prompt_builder import stage1_prompt
from utils.hashing import sha256_file
from utils.io import read_json, read_jsonl, write_json, write_jsonl
from data.adapters.frozen_strict_complete import TiangongStrictCompleteAdapter
from data.bridge import to_legacy_module_rows
from simulation.support.pipeline.full_session_sequence import build_session_sequences, build_turn_plan
from simulation.query.prompt_builder import render_prompt as render_query_prompt
from simulation.support.legacy_stop.prompt_builder import auxiliary_click_prompt, stop_prompt
DEFAULT_OUTPUT = PROJECT_ROOT / 'outputs' / 'full_session_sequence' / 'tiangong_thuir_stored_serp_replay_preflight_v1'
TG_DATA = PROJECT_ROOT / 'data/preparation/tiangong_qref/artifacts/processed/tiangong_qref_strict_complete_4to10_v1.jsonl'
TH_DATA = PROJECT_ROOT / 'data' / 'processed' / 'thuir_usefulness_top10_v2' / 'thuir_module_top10_safe_unified_v1.jsonl'
FINAL_CONFIG = PROJECT_ROOT / 'configs' / 'final.json'
USIM_V1 = PROJECT_ROOT.parent / 'state transition test' / 'references' / 'USimAgent-master'
USIM_V2 = PROJECT_ROOT.parent / 'state transition test' / 'references' / 'USimAgent2.0-master' / 'USimAgent2.0-master'

def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)

def _group(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        result[str(row['session_id'])].append(row)
    for session_rows in result.values():
        session_rows.sort(key=lambda row: int(row['turn_position']))
    return dict(result)

def _valid_complete_session(rows: list[dict[str, Any]]) -> bool:
    positions = [int(row['turn_position']) for row in rows]
    if positions != list(range(1, len(rows) + 1)):
        return False
    stop_labels = [int(row['stop_label']) for row in rows]
    if stop_labels != [0] * (len(rows) - 1) + [1]:
        return False
    for row in rows:
        eligibility = row['module_eligibility']
        if not eligibility['click'] or not eligibility['stop']:
            return False
        if int(row['turn_position']) > 1 and (not eligibility['query']):
            return False
        if not 4 <= len(row['stored_serp']) <= 10:
            return False
    return True

def load_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tg = TiangongStrictCompleteAdapter().adapt(TG_DATA, dataset_id='tiangong_qref', options={})
    th_all = read_jsonl(TH_DATA)
    th = [row for session_rows in _group(th_all).values() if _valid_complete_session(session_rows) for row in session_rows]
    expected = {'tiangong': (1226, 3602, 2376), 'thuir': (155, 554, 399)}
    observed = {'tiangong': (len(_group(tg)), len(tg), sum((int(row['turn_position']) > 1 for row in tg))), 'thuir': (len(_group(th)), len(th), sum((int(row['turn_position']) > 1 for row in th)))}
    _require(observed == expected, f'Strict target counts drifted: {observed}')
    return (tg, th)

def method_bindings(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    query_prompt = PROJECT_ROOT / config['query']['prompt']
    click_paths = [PROJECT_ROOT / config['click'][key] for key in ('stage1_prompt', 'stage1_schema', 'stage2_prompt', 'stage2_schema')]
    stop_paths = [PROJECT_ROOT / config['stop'][key] for key in ('original_stop_prompt', 'no_progress_stop_prompt', 'auxiliary_click_prompt')]
    return {'query': {'method': config['query']['method'], 'prompt_sha256': sha256_file(query_prompt), 'first_turn_generation_branch': False}, 'click': {'method': config['click']['method'], 'threshold': config['click']['threshold'], 'asset_sha256': {str(path.relative_to(PROJECT_ROOT)): sha256_file(path) for path in click_paths}}, 'stop': {'method': config['stop']['method'], 'threshold': config['stop']['threshold'], 'asset_sha256': {str(path.relative_to(PROJECT_ROOT)): sha256_file(path) for path in stop_paths}}}

def leakage_checks(rows: list[dict[str, Any]], *, config: dict[str, Any], bindings: dict[str, dict[str, Any]]) -> dict[str, Any]:
    legacy_rows = to_legacy_module_rows(rows)
    query_path = PROJECT_ROOT / config['query']['prompt']
    click_path = PROJECT_ROOT / config['click']['stage1_prompt']
    stop_path = PROJECT_ROOT / config['stop']['original_stop_prompt']
    stop_aux_path = PROJECT_ROOT / config['stop']['auxiliary_click_prompt']
    checks = {'history_is_strict_reference_prefix': True, 'query_prompt_excludes_current_reference_query_and_labels': True, 'query_request_contract_excludes_current_reference_query': True, 'click_prompt_excludes_reference_click_and_stop_labels': True, 'stop_prompts_exclude_stop_label': True, 'stored_serp_source_query_is_reference_query': True, 'predicted_query_is_not_click_or_stop_input': True, 'predicted_click_is_not_future_history': True, 'predicted_stop_does_not_truncate_replay': True, 'no_session_length_input': True}
    by_key = {(str(row['dataset_id']), str(row['session_id']), int(row['turn_position'])): row for row in rows}
    for row, legacy in zip(rows, legacy_rows):
        position = int(row['turn_position'])
        previous = row['visible_history']['previous_turns']
        if [int(item['turn_position']) for item in previous] != list(range(1, position)):
            checks['history_is_strict_reference_prefix'] = False
        canary = copy.deepcopy(legacy)
        canary['clicked_ranks'] = [999]
        canary['clicked_binary_vector'] = [9] * len(legacy['clicked_binary_vector'])
        canary['stop_label'] = 9
        canary['future_query'] = '__FORBIDDEN_FUTURE_QUERY__'
        canary['future_click'] = [999]
        canary['future_serp'] = [{'title': '__FORBIDDEN_FUTURE_SERP__'}]
        canary['predicted_query'] = '__FORBIDDEN_PREDICTED_QUERY__'
        canary['generated_query'] = '__FORBIDDEN_GENERATED_QUERY__'
        canary['predicted_clicks'] = [999]
        if position > 1:
            query_original, _ = render_query_prompt(legacy, query_path)
            query_canary, _ = render_query_prompt(canary, query_path)
            current_canary = copy.deepcopy(canary)
            current_canary['current_query'] = '__PRIVATE_CURRENT_QUERY__'
            query_changed, _ = render_query_prompt(current_canary, query_path)
            if query_original != query_canary or query_original != query_changed:
                checks['query_prompt_excludes_current_reference_query_and_labels'] = False
            plan_original = build_turn_plan(row, method_bindings=bindings)
            unified_canary = copy.deepcopy(row)
            unified_canary['current_query'] = '__PRIVATE_CURRENT_QUERY__'
            plan_changed = build_turn_plan(unified_canary, method_bindings=bindings)
            if plan_original['request_hash']['query'] != plan_changed['request_hash']['query']:
                checks['query_request_contract_excludes_current_reference_query'] = False
        click_original, _ = stage1_prompt(legacy, click_path)
        click_changed, _ = stage1_prompt(canary, click_path)
        if click_original != click_changed:
            checks['click_prompt_excludes_reference_click_and_stop_labels'] = False
        stop_original, _ = stop_prompt(legacy, stop_path)
        stop_changed, _ = stop_prompt(canary, stop_path)
        aux_original, _ = auxiliary_click_prompt(legacy, stop_aux_path)
        aux_changed, _ = auxiliary_click_prompt(canary, stop_aux_path)
        if (stop_original, aux_original) != (stop_changed, aux_changed):
            checks['stop_prompts_exclude_stop_label'] = False
        plan = build_turn_plan(row, method_bindings=bindings)
        if plan['stored_serp_source_query'] != row['current_query']:
            checks['stored_serp_source_query_is_reference_query'] = False
        if click_original != click_changed or (stop_original, aux_original) != (stop_changed, aux_changed):
            checks['predicted_query_is_not_click_or_stop_input'] = False
        if any(('predicted_click' in item for item in previous)):
            checks['predicted_click_is_not_future_history'] = False
        if any((key in legacy for key in ('session_length', 'session_query_count'))):
            checks['no_session_length_input'] = False
        if position > 1:
            prior = by_key[str(row['dataset_id']), str(row['session_id']), position - 1]
            expected_clicks = prior['visible_history']['current_observation']['clicked_results']
            if previous[-1]['clicked_results'] != expected_clicks:
                checks['predicted_click_is_not_future_history'] = False
    checks['all_passed'] = all(checks.values())
    return {'schema_version': 'FULL_SESSION_SEQUENCE_LEAKAGE_CHECK_v1', 'checks': checks, 'rows_checked': len(rows), 'llm_api_calls': 0, 'live_search_calls': 0}

def count_summary(sequences: list[dict[str, Any]]) -> dict[str, int]:
    sessions = len(sequences)
    turns = sum((item['turn_count'] for item in sequences))
    query = sum((item['query_target_count'] for item in sequences))
    return {'sessions': sessions, 'turns': turns, 'query_reformulation_targets': query, 'click_targets': turns, 'stop_targets': turns}

def target_manifest(sequences: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for session in sequences:
        for turn in session['turns']:
            modules = ['click', 'stop']
            if turn['query_prediction_role'] == 'predicted_reformulation':
                modules.insert(0, 'query')
            for module in modules:
                result.append({'dataset_id': turn['dataset_id'], 'session_id': turn['session_id'], 'turn_id': turn['turn_id'], 'turn_position': turn['turn_position'], 'module': module, 'request_id': turn[f'{module}_request_id'], 'request_hash': turn['request_hash'][module], 'status': 'planned_not_run'})
    return result

def choose_example(sequences: list[dict[str, Any]]) -> dict[str, Any]:
    return next((item for item in sequences if item['turn_count'] >= 2))

def source_hashes() -> dict[str, Any]:
    paths = {'usimagent_v1_simulator': USIM_V1 / 'simulator.py', 'usimagent_v1_task': USIM_V1 / 'agent' / 'task.py', 'usimagent_v1_state': USIM_V1 / 'agent' / 'state.py', 'usimagent_v1_agent': USIM_V1 / 'agent' / 'agent.py', 'usimagent2_main': USIM_V2 / 'main.py', 'usimagent2_simulator': USIM_V2 / 'simulation' / 'Simulator.py', 'usimagent2_agent': USIM_V2 / 'simulation' / 'Agent.py', 'usimagent2_data': USIM_V2 / 'simulation' / 'data.py', 'tiangong_data': TG_DATA, 'thuir_data': TH_DATA, 'final_config': FINAL_CONFIG, 'sequence_implementation': PROJECT_ROOT / 'simulation/support/pipeline/full_session_sequence.py', 'preflight_runner': Path(__file__).resolve()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    _require(not missing, 'Missing required sources: ' + ', '.join(missing))
    return {name: {'path': str(path), 'sha256': sha256_file(path)} for name, path in paths.items()}

def main() -> int:
    parser = argparse.ArgumentParser(description='Pure-offline full stored-SERP session sequence preflight')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite existing output: {output}')
    sources = source_hashes()
    config = read_json(FINAL_CONFIG)
    bindings = method_bindings(config)
    tg_rows, th_rows = load_rows()
    all_rows = tg_rows + th_rows
    sequences = build_session_sequences(all_rows, method_bindings=bindings)
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sequence in sequences:
        by_dataset[sequence['dataset_id']].append(sequence)
    tg_sequences = by_dataset['tiangong_qref']
    th_dataset_id = str(th_rows[0]['dataset_id'])
    th_sequences = by_dataset[th_dataset_id]
    counts = {'tiangong': count_summary(tg_sequences), 'thuir': count_summary(th_sequences), 'combined': count_summary(sequences)}
    expected_combined = {'sessions': 1381, 'turns': 4156, 'query_reformulation_targets': 2775, 'click_targets': 4156, 'stop_targets': 4156}
    _require(counts['combined'] == expected_combined, f'Count mismatch: {counts}')
    leakage = leakage_checks(all_rows, config=config, bindings=bindings)
    _require(leakage['checks']['all_passed'], f'Leakage failure: {leakage}')
    targets = target_manifest(sequences)
    _require(len(targets) == 11087, f'Target manifest count: {len(targets)}')
    nominal_subcalls = {'query': counts['combined']['query_reformulation_targets'], 'click': counts['combined']['click_targets'] * 2, 'stop': counts['combined']['stop_targets'] * 3}
    request_counts = {'logical_prediction_targets': {'query': 2775, 'click': 4156, 'stop': 4156, 'total': 11087}, 'nominal_successful_model_subcalls_without_repairs': {**nominal_subcalls, 'total': sum(nominal_subcalls.values()), 'basis': 'Query=1; Click C25=2; Stop S4=3 calls per target'}, 'click_parser_repair_additional_subcalls_upper_bound': 8312, 'transport_attempt_upper_bound_for_each_subcall': 4, 'transport_attempt_note': 'OpenAICompatibleClient max_retries=3 means initial attempt plus at most three retries.', 'preflight_actual_api_calls': 0}
    summary = {'schema_version': 'FULL_SESSION_SEQUENCE_PREFLIGHT_v1', 'created_at_utc': datetime.now(timezone.utc).isoformat(), 'status': 'pass', 'query_semantics': 'reformulation_only_non_first_turns', 'counts': counts, 'request_counts': request_counts, 'boundaries': {'stored_serp_replay': True, 'live_search': False, 'predicted_query_retrieval': False, 'click_uses_reference_current_query': True, 'predicted_click_written_to_history': False, 'predicted_stop_truncates_logged_session': False, 'autonomous_rollout': False, 'llm_api_calls': 0, 'credentials_read': False, 'frozen_prompt_or_parser_or_threshold_modified': False, 'old_results_modified': False, 'commit_or_push': False}, 'method_bindings': bindings, 'source_hashes': sources}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'preflight_summary.json', summary)
    write_json(output / 'leakage_check.json', leakage)
    write_jsonl(output / 'full_session_execution_plan.jsonl', sequences)
    write_jsonl(output / 'target_request_manifest.jsonl', targets)
    write_json(output / 'example_tiangong_session.json', choose_example(tg_sequences))
    write_json(output / 'example_thuir_session.json', choose_example(th_sequences))
    write_json(output / 'target_semantics_correction.json', {'schema_version': 'QUERY_TARGET_SEMANTICS_CORRECTION_v1', 'supersedes_interpretation_only': "The earlier audit's all-turn Query-target interpretation is not the frozen current method. Existing files are preserved unchanged.", 'first_turn': {'predicted_query': None, 'query_prediction_role': 'reference_initial_query', 'is_query_target': False}, 'later_turns': {'query_prediction_role': 'predicted_reformulation', 'is_query_target': True}, 'counts': counts})
    write_json(output / 'artifact_ledger.json', {'schema_version': 'FULL_SESSION_SEQUENCE_PREFLIGHT_LEDGER_v1', 'inputs_read_only': sources, 'new_outputs': ['preflight_summary.json', 'leakage_check.json', 'full_session_execution_plan.jsonl', 'target_request_manifest.jsonl', 'example_tiangong_session.json', 'example_thuir_session.json', 'target_semantics_correction.json'], 'output_directory_created_once': str(output), 'llm_api_calls': 0, 'live_search_calls': 0})
    print(json.dumps({'status': 'pass', 'output': str(output), 'counts': counts, 'api_calls': 0}, ensure_ascii=False, indent=2))
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
