from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import argparse
import copy
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
ROOT = __import__('project_paths').ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.evaluation.build_tiangong155_thuir155_evaluation_preflight_v1 import build_targets, load_final_rows
from experiments.full_session_sequence.run_full_session_sequence_preflight_v1 import FINAL_CONFIG, method_bindings
from utils.api_client import OpenAICompatibleClient, ProviderConfig
from utils.hashing import sha256_file
from utils.io import read_json, read_jsonl, write_json, write_jsonl
from data.bridge import to_legacy_module_rows
from evaluation.metrics.usimagent_aligned_v1 import coverage_audit, require_complete_coverage
from simulation.support.pipeline.full_session_sequence import build_session_sequences, merge_predictions
from simulation.support.pipeline.module_runner import run_click_dataset, run_query_dataset, run_stop_dataset
BASE = ROOT / 'outputs' / 'evaluation' / 'tiangong155_thuir155_usimagent_aligned_v1'
DEFAULT_PREFLIGHT = BASE / 'preflight_no_reuse_v1'
EXPECTED_SOURCE_PLAN_SHA256 = '9df0ef5e22de033c1aa267de7d86bdc2072f9ca832d964e33ca72bd6e661da71'
EXPECTED_SOURCE_TARGET_SHA256 = '426e2dba796c44809e3c339f70114e6a31f0f0361a0de72fc5a4bc1d69f0a6f0'
EXPECTED_PROVIDER = {'provider_type': 'openai_compatible', 'base_url': 'https://sub2api.wisebox.ai/v1', 'model': 'gpt-5.5', 'temperature': 0}
EXPECTED_COUNTS = {'query': 693, 'click': 1003, 'stop': 1003}

def key(module: str, dataset: str, session: str, position: int) -> tuple[str, str, str, int]:
    return (module, dataset, session, position)

def http_retries(call: dict[str, Any] | None) -> int:
    attempts = (call or {}).get('attempts')
    return max(0, len(attempts) - 1) if isinstance(attempts, list) else 0

def enrich_predictions(module: str, predictions: list[dict[str, Any]], raw_path: Path) -> list[dict[str, Any]]:
    latest = {str(row['sample_id']): row for row in read_jsonl(raw_path)}
    result = []
    for prediction in predictions:
        item = copy.deepcopy(prediction)
        raw = latest.get(str(item['sample_id'])) or {}
        retries = 0
        repairs = 0
        if module == 'query':
            retries += http_retries(raw.get('call') or {})
        elif module == 'click':
            for stage in ('stage1', 'stage2'):
                value = raw.get(stage) or {}
                retries += http_retries(value.get('call'))
                if value.get('repair'):
                    repairs += 1
                    retries += http_retries((value['repair'] or {}).get('call'))
        else:
            for stage in ('auxiliary_click', 'original_stop', 'no_progress_stop'):
                retries += http_retries((raw.get(stage) or {}).get('call'))
        item['retry_count'] = retries + repairs
        item['retry_breakdown'] = {'transport_retries': retries, 'parser_repair_calls': repairs}
        item['raw_response_reference'] = f"{raw_path.resolve()}#sample_id={item['sample_id']}"
        result.append(item)
    return result

def normalize_prediction(module: str, prediction: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    value = {'sample_id': prediction['sample_id'], 'dataset_id': target['dataset_id'], 'session_id': target['session_id'], 'turn_id': target['turn_id'], 'turn_position': target['turn_position'], 'request_id': target['request_id'], 'request_hash': target['request_hash'], 'request_hash_kind': 'offline_target_contract_sha256_not_http_request_hash', 'parse_success': bool(prediction.get('parse_success')), 'raw_response_reference': prediction.get('raw_response_reference'), 'retry_count': int(prediction.get('retry_count') or 0), 'retry_breakdown': prediction.get('retry_breakdown') or {'transport_retries': 0, 'parser_repair_calls': 0}, 'historical_prediction_reused': False}
    if module == 'query':
        parsed = prediction.get('parsed') or {}
        value.update({'predicted_query': prediction.get('predicted_query'), 'predicted_operation': parsed.get('syntax_type') or parsed.get('syntactic_type')})
    elif module == 'click':
        value.update({'predicted_clicks': prediction.get('final_clicks', []), 'click_propensity_scores': prediction.get('click_propensity_scores'), 'selection_threshold': 7, 'max_clicks': None})
    else:
        value.update({'predicted_stop': prediction.get('predicted_stop'), 's4_score': prediction.get('s4_score'), 's4_threshold': 1.75})
    return value

def guarded_inputs(preflight: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    manifest = read_json(preflight / 'no_reuse_preflight_manifest.json')
    pending = read_jsonl(preflight / 'pending_target_execution_plan.jsonl')
    provider_freeze = read_json(preflight / 'provider_and_generation_freeze.json')
    if manifest.get('status') != 'pass_zero_api_calls' or manifest['counts'] != {'sessions': 310, 'turns': 1003, 'query': 693, 'click': 1003, 'stop': 1003, 'logical_targets': 2699, 'pending': 2699, 'historical_reuse': 0}:
        raise RuntimeError('No-reuse preflight status/count mismatch')
    if provider_freeze['provider'] != {**EXPECTED_PROVIDER, 'credentials_source': 'current_process_OPENAI_API_KEY_only', 'credentials_stored': False}:
        raise RuntimeError('Provider freeze mismatch')
    if len(pending) != 2699 or any((row['execution_status'] != 'pending' or row['historical_prediction_reuse_allowed'] for row in pending)):
        raise RuntimeError('No-reuse pending plan is invalid')
    source = BASE / 'preflight_v2'
    if sha256_file(source / 'final_session_execution_plan.jsonl') != EXPECTED_SOURCE_PLAN_SHA256 or sha256_file(source / 'final_target_manifest.jsonl') != EXPECTED_SOURCE_TARGET_SHA256:
        raise RuntimeError('Frozen preflight_v2 hashes changed')
    config = read_json(FINAL_CONFIG)
    tg, th = load_final_rows()
    rows = tg + th
    plan = build_session_sequences(rows, method_bindings=method_bindings(config))
    targets = build_targets(plan)
    if plan != read_jsonl(source / 'final_session_execution_plan.jsonl') or targets != read_jsonl(source / 'final_target_manifest.jsonl'):
        raise RuntimeError('Recomputed inputs differ from preflight_v2')
    target_keys = [key(str(row['module']), str(row['dataset_id']), str(row['session_id']), int(row['turn_position'])) for row in targets]
    pending_keys = [(str(row['target_key']['module']), str(row['target_key']['dataset_id']), str(row['target_key']['session_id']), int(row['target_key']['turn_position'])) for row in pending]
    if target_keys != pending_keys or any((target['request_hash'] != item['target_request_hash'] for target, item in zip(targets, pending))):
        raise RuntimeError('Pending target key/hash binding mismatch')
    if dict(Counter((str(row['module']) for row in targets))) != {'click': 1003, 'stop': 1003, 'query': 693}:
        raise RuntimeError('Target counts changed')
    return (rows, plan, targets, config)

def module_failures(result: dict[str, Any]) -> list[str]:
    return [str(row['sample_id']) for row in result['predictions'] if not row.get('parse_success')]

def root_manifest_start(output: Path, preflight: Path, provider: ProviderConfig, *, resume: bool) -> dict[str, Any]:
    path = output / 'run_manifest.json'
    public_provider = {**EXPECTED_PROVIDER, 'api_key_configured': True, 'credentials_stored': False}
    if resume:
        if not path.is_file():
            raise FileNotFoundError(f'Resume requested but root manifest is missing: {path}')
        manifest = read_json(path)
        checks = [manifest.get('schema_version') == 'TIANGONG155_THUIR155_FORMAL_NO_REUSE_v1', manifest.get('provider') == public_provider, manifest.get('preflight', {}).get('sha256') == sha256_file(preflight / 'artifact_ledger.json'), manifest.get('historical_prediction_reuse') == 0, manifest.get('logical_targets') == 2699]
        if not all(checks):
            raise RuntimeError('Root resume manifest binding mismatch')
        if manifest.get('status') in {'complete', 'frozen'}:
            raise RuntimeError('Completed/frozen no-reuse run cannot be resumed')
        manifest.update({'status': 'running', 'resumed_at_utc': datetime.now(timezone.utc).isoformat(), 'resume_count': int(manifest.get('resume_count') or 0) + 1})
    else:
        if output.exists():
            raise FileExistsError(f'Refusing to overwrite no-reuse formal output: {output}')
        output.mkdir(parents=True, exist_ok=False)
        manifest = {'schema_version': 'TIANGONG155_THUIR155_FORMAL_NO_REUSE_v1', 'status': 'running', 'started_at_utc': datetime.now(timezone.utc).isoformat(), 'resume_count': 0, 'provider': public_provider, 'preflight': {'path': str(preflight), 'sha256': sha256_file(preflight / 'artifact_ledger.json')}, 'source_target_manifest': {'path': str(BASE / 'preflight_v2' / 'final_target_manifest.jsonl'), 'sha256': EXPECTED_SOURCE_TARGET_SHA256}, 'logical_targets': 2699, 'target_counts': EXPECTED_COUNTS, 'historical_prediction_reuse': 0, 'boundaries': {'stored_serp_replay': True, 'live_search': False, 'autonomous_rollout': False, 'predicted_query_retrieval': False, 'predicted_query_used_for_click_or_stop': False, 'predicted_click_written_to_history': False, 'predicted_stop_truncates_session': False}, 'credentials_stored': False}
    write_json(path, manifest)
    return manifest

def main() -> int:
    parser = argparse.ArgumentParser(description='First formal 310-session prediction runner with zero historical reuse')
    parser.add_argument('--preflight-dir', type=Path, default=DEFAULT_PREFLIGHT)
    parser.add_argument('--output-dir', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight-only', action='store_true')
    mode.add_argument('--run-api', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    preflight = args.preflight_dir.resolve()
    rows, plan, targets, config = guarded_inputs(preflight)
    if args.preflight_only:
        print(json.dumps({'status': 'pass', 'all_targets_pending': 2699, 'counts': EXPECTED_COUNTS, 'historical_reuse': 0, 'provider': EXPECTED_PROVIDER, 'api_key_configured': bool(os.environ.get('OPENAI_API_KEY')), 'api_calls': 0}, ensure_ascii=False, indent=2))
        return 0
    missing = [name for name in ('OPENAI_API_KEY', 'OPENAI_BASE_URL', 'OPENAI_MODEL') if not os.environ.get(name)]
    if missing:
        raise RuntimeError('Missing current-process environment variables: ' + ', '.join(missing))
    provider = ProviderConfig.from_environment()
    if provider.base_url != EXPECTED_PROVIDER['base_url'] or provider.model != EXPECTED_PROVIDER['model']:
        raise RuntimeError(f"Provider/model mismatch; required base_url={EXPECTED_PROVIDER['base_url']} model={EXPECTED_PROVIDER['model']}")
    output = args.output_dir.resolve()
    manifest = root_manifest_start(output, preflight, provider, resume=args.resume)
    client = OpenAICompatibleClient(provider)
    legacy = to_legacy_module_rows(rows)
    by_identity = {(str(row['dataset_id']), str(row['session_id']), int(row['turn_position'])): row for row in legacy}
    module_rows = {module: [by_identity[str(target['dataset_id']), str(target['session_id']), int(target['turn_position'])] for target in targets if target['module'] == module] for module in ('query', 'click', 'stop')}
    if {module: len(values) for module, values in module_rows.items()} != EXPECTED_COUNTS:
        raise RuntimeError('Formal module row counts changed')
    common = {'mode': 'api', 'split': 'tiangong155_thuir155_formal_no_reuse_v1', 'data_path': preflight / 'pending_target_execution_plan.jsonl', 'provider_metadata': {**provider.public_metadata(), 'base_url': EXPECTED_PROVIDER['base_url'], 'temperature': 0}, 'client': client, 'resume': args.resume}
    results: dict[str, dict[str, Any]] = {}
    try:
        results['query'] = run_query_dataset(module_rows['query'], **common, prompt_path=ROOT / config['query']['prompt'], output_dir=output / 'modules' / 'query', replay=None, max_tokens=700)
        failures = module_failures(results['query'])
        if failures:
            raise RuntimeError(f'Query parse failures require resume: {len(failures)}')
        results['click'] = run_click_dataset(module_rows['click'], **common, stage1_prompt_path=ROOT / config['click']['stage1_prompt'], stage1_schema_path=ROOT / config['click']['stage1_schema'], stage2_prompt_path=ROOT / config['click']['stage2_prompt'], stage2_schema_path=ROOT / config['click']['stage2_schema'], output_dir=output / 'modules' / 'click', replay_stage1=None, replay_stage2=None, threshold=7, threshold_source='frozen_formal_threshold', threshold_candidates=None, max_tokens=1800)
        failures = module_failures(results['click'])
        if failures:
            raise RuntimeError(f'Click parse failures require resume: {len(failures)}')
        results['stop'] = run_stop_dataset(module_rows['stop'], **common, original_prompt_path=ROOT / config['stop']['original_stop_prompt'], no_progress_prompt_path=ROOT / config['stop']['no_progress_stop_prompt'], auxiliary_prompt_path=ROOT / config['stop']['auxiliary_click_prompt'], output_dir=output / 'modules' / 'stop', replay=None, threshold=1.75, threshold_source='frozen_formal_threshold', threshold_candidates=None, max_tokens=900)
        failures = module_failures(results['stop'])
        if failures:
            raise RuntimeError(f'Stop parse failures require resume: {len(failures)}')
        target_index = {key(str(row['module']), str(row['dataset_id']), str(row['session_id']), int(row['turn_position'])): row for row in targets}
        combined: dict[str, list[dict[str, Any]]] = {}
        for module in ('query', 'click', 'stop'):
            enriched = enrich_predictions(module, results[module]['predictions'], output / 'modules' / module / 'raw_responses.jsonl')
            normalized = []
            for prediction in enriched:
                dataset, session, position = str(prediction['sample_id']).rsplit('::', 2)
                target = target_index[key(module, dataset, session, int(position))]
                normalized.append(normalize_prediction(module, prediction, target))
            normalized.sort(key=lambda row: (str(row['dataset_id']), str(row['session_id']), int(row['turn_position'])))
            combined[module] = normalized
        audit, _ = coverage_audit(targets, combined)
        require_complete_coverage(audit)
        if audit['totals']['parse_failure']:
            raise RuntimeError(f"Parse failures remain after normalization: {audit['totals']['parse_failure']}")
        staging = output / 'prediction_staging'
        staging.mkdir(parents=True, exist_ok=True)
        for module, values in combined.items():
            write_jsonl(staging / f'{module}_predictions.jsonl', values)
        write_json(staging / 'coverage_audit.json', audit)
        merged = merge_predictions(plan, query_predictions=combined['query'], click_predictions=combined['click'], stop_predictions=combined['stop'], require_complete=True)
        write_jsonl(staging / 'full_session_sequences.jsonl', merged)
        manifest.update({'status': 'candidate_complete_pending_freeze_audit', 'completed_at_utc': datetime.now(timezone.utc).isoformat(), 'prediction_counts': {module: len(values) for module, values in combined.items()}, 'parse_failures': 0, 'coverage_status': audit['status']})
        write_json(output / 'run_manifest.json', manifest)
    except Exception as exc:
        manifest.update({'status': 'failed_closed_resume_required', 'failed_at_utc': datetime.now(timezone.utc).isoformat(), 'error_type': type(exc).__name__, 'error_message': str(exc)[:1000]})
        write_json(output / 'run_manifest.json', manifest)
        raise
    print(json.dumps({'status': 'candidate_complete_pending_freeze_audit', 'output': str(output), 'counts': EXPECTED_COUNTS, 'historical_reuse': 0}, ensure_ascii=False, indent=2))
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
