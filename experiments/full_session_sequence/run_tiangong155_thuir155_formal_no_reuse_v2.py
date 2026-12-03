from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import copy
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
ROOT = __import__('project_paths').ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import experiments.full_session_sequence.run_tiangong155_thuir155_formal_no_reuse_v1 as core
from utils.hashing import sha256_file
from utils.io import read_json, read_jsonl, write_json
BASE = ROOT / 'outputs' / 'evaluation' / 'tiangong155_thuir155_usimagent_aligned_v1'
EXPECTED_PROVIDER = {'provider_type': 'openai_compatible', 'base_url': 'https://aiapi.world/v1', 'model': 'gpt-5.5', 'temperature': 0}
DEFAULT_PREFLIGHT = BASE / 'preflight_no_reuse_v2'
SPLIT = 'tiangong155_thuir155_formal_no_reuse_v2'
AMENDED_LEDGER = 'artifact_ledger_v2_1.json'

def guarded_inputs(preflight: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    manifest = read_json(preflight / 'no_reuse_preflight_manifest.json')
    pending = read_jsonl(preflight / 'pending_target_execution_plan.jsonl')
    provider_freeze = read_json(preflight / 'provider_and_generation_freeze.json')
    expected_counts = {'sessions': 310, 'turns': 1003, 'query': 693, 'click': 1003, 'stop': 1003, 'logical_targets': 2699, 'pending': 2699, 'historical_reuse': 0}
    if manifest.get('status') != 'pass_zero_api_calls_provider_corrected' or manifest.get('counts') != expected_counts:
        raise RuntimeError('No-reuse v2 preflight status/count mismatch')
    expected_freeze = {**EXPECTED_PROVIDER, 'credentials_source': 'current_process_OPENAI_API_KEY_only', 'credentials_stored': False}
    if provider_freeze.get('provider') != expected_freeze:
        raise RuntimeError('Provider v2 freeze mismatch')
    amended_ledger = read_json(preflight / AMENDED_LEDGER)
    runner_path = Path(__file__).resolve()
    runner_entries = [row for row in amended_ledger.get('source_files', []) if Path(row['path']).resolve() == runner_path]
    if amended_ledger.get('status') != 'pass' or len(runner_entries) != 1 or runner_entries[0]['sha256'] != sha256_file(runner_path):
        raise RuntimeError('Amended v2.1 preflight ledger/runner binding mismatch')
    if len(pending) != 2699 or any((row['execution_status'] != 'pending' or row['historical_prediction_reuse_allowed'] for row in pending)):
        raise RuntimeError('No-reuse v2 pending plan is invalid')
    source = BASE / 'preflight_v2'
    if sha256_file(source / 'final_session_execution_plan.jsonl') != core.EXPECTED_SOURCE_PLAN_SHA256 or sha256_file(source / 'final_target_manifest.jsonl') != core.EXPECTED_SOURCE_TARGET_SHA256:
        raise RuntimeError('Frozen preflight_v2 hashes changed')
    config = read_json(core.FINAL_CONFIG)
    tg, th = core.load_final_rows()
    rows = tg + th
    plan = core.build_session_sequences(rows, method_bindings=core.method_bindings(config))
    targets = core.build_targets(plan)
    if plan != read_jsonl(source / 'final_session_execution_plan.jsonl') or targets != read_jsonl(source / 'final_target_manifest.jsonl'):
        raise RuntimeError('Recomputed v2 inputs differ from preflight_v2')
    target_keys = [core.key(str(row['module']), str(row['dataset_id']), str(row['session_id']), int(row['turn_position'])) for row in targets]
    pending_keys = [(str(row['target_key']['module']), str(row['target_key']['dataset_id']), str(row['target_key']['session_id']), int(row['target_key']['turn_position'])) for row in pending]
    if target_keys != pending_keys or any((target['request_hash'] != item['target_request_hash'] for target, item in zip(targets, pending))):
        raise RuntimeError('Pending v2 target key/hash binding mismatch')
    if dict(Counter((str(row['module']) for row in targets))) != {'click': 1003, 'stop': 1003, 'query': 693}:
        raise RuntimeError('Target counts changed')
    return (rows, plan, targets, config)

def root_manifest_start(output: Path, preflight: Path, provider: Any, *, resume: bool) -> dict[str, Any]:
    path = output / 'run_manifest.json'
    public_provider = {**EXPECTED_PROVIDER, 'api_key_configured': True, 'credentials_stored': False}
    if resume:
        if not path.is_file():
            raise FileNotFoundError(f'Resume requested but root manifest is missing: {path}')
        manifest = read_json(path)
        checks = [manifest.get('schema_version') == 'TIANGONG155_THUIR155_FORMAL_NO_REUSE_v2', manifest.get('provider') == public_provider, manifest.get('preflight', {}).get('sha256') == sha256_file(preflight / AMENDED_LEDGER), manifest.get('historical_prediction_reuse') == 0, manifest.get('logical_targets') == 2699]
        if not all(checks):
            raise RuntimeError('Root resume manifest binding mismatch')
        if manifest.get('status') in {'complete', 'frozen'}:
            raise RuntimeError('Completed/frozen v2 run cannot be resumed')
        manifest.update({'status': 'running', 'resumed_at_utc': datetime.now(timezone.utc).isoformat(), 'resume_count': int(manifest.get('resume_count') or 0) + 1})
    else:
        if output.exists():
            raise FileExistsError(f'Refusing to overwrite v2 formal output: {output}')
        output.mkdir(parents=True, exist_ok=False)
        manifest = {'schema_version': 'TIANGONG155_THUIR155_FORMAL_NO_REUSE_v2', 'status': 'running', 'started_at_utc': datetime.now(timezone.utc).isoformat(), 'resume_count': 0, 'provider': public_provider, 'preflight': {'path': str(preflight), 'ledger': AMENDED_LEDGER, 'sha256': sha256_file(preflight / AMENDED_LEDGER)}, 'source_target_manifest': {'path': str(BASE / 'preflight_v2' / 'final_target_manifest.jsonl'), 'sha256': core.EXPECTED_SOURCE_TARGET_SHA256}, 'logical_targets': 2699, 'target_counts': core.EXPECTED_COUNTS, 'historical_prediction_reuse': 0, 'superseded_failed_run': {'path': str((BASE / 'formal_run_no_reuse_v1').resolve()), 'prediction_reuse': 0}, 'boundaries': {'stored_serp_replay': True, 'live_search': False, 'autonomous_rollout': False, 'predicted_query_retrieval': False, 'predicted_query_used_for_click_or_stop': False, 'predicted_click_written_to_history': False, 'predicted_stop_truncates_session': False}, 'credentials_stored': False}
    write_json(path, manifest)
    return manifest

def split_wrapper(function: Callable[..., Any]) -> Callable[..., Any]:

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        updated = copy.copy(kwargs)
        updated['split'] = SPLIT
        return function(*args, **updated)
    return wrapped
core.DEFAULT_PREFLIGHT = DEFAULT_PREFLIGHT
core.EXPECTED_PROVIDER = EXPECTED_PROVIDER
core.guarded_inputs = guarded_inputs
core.root_manifest_start = root_manifest_start
core.run_query_dataset = split_wrapper(core.run_query_dataset)
core.run_click_dataset = split_wrapper(core.run_click_dataset)
core.run_stop_dataset = split_wrapper(core.run_stop_dataset)
if __name__ == '__main__':
    raise SystemExit(core.main())
