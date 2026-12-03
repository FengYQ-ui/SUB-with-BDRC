from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import argparse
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
from baseline.usimagent import core
from experiments.full_session_sequence.run_tiangong155_thuir155_formal_no_reuse_v2_2 import DisconnectRetryClient
from utils.api_client import ProviderConfig

class FormalTransport:

    def __init__(self, provider: ProviderConfig):
        self.client = DisconnectRetryClient(provider)

    def send(self, prompt: str, *, max_tokens: int) -> dict[str, Any]:
        return self.client.chat(prompt, max_tokens=max_tokens, timeout=120, max_retries=3)

def verify_preflight(preflight: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    manifest = core.read_json(preflight / 'preflight_manifest.json')
    if manifest.get('status') != 'pass' or manifest.get('counts') != {'logical_targets': 2699, 'planned_first_attempt_calls': 5398, 'query': 693, 'click': 1003, 'stop': 1003}:
        raise RuntimeError('Formal run blocked: preflight status/counts are not frozen PASS')
    if any((not value for name, value in manifest['gates'].items() if name != 'usimagent_v1_logic_mixed')) or manifest['gates'].get('usimagent_v1_logic_mixed'):
        raise RuntimeError('Formal run blocked: a preflight hard gate is not PASS')
    for item in manifest['adapter_code']:
        path = Path(item['path'])
        if not path.is_file() or core.sha256_file(path) != item['sha256']:
            raise RuntimeError(f'Adapter code changed after preflight: {path}')
    for item in manifest['formal_transport_dependencies']:
        path = Path(item['path'])
        if not path.is_file() or core.sha256_file(path) != item['sha256']:
            raise RuntimeError(f'Formal transport dependency changed after preflight: {path}')
    evaluator = manifest['frozen_evaluation_dependency']
    evaluator_path = Path(evaluator['path'])
    if not evaluator_path.is_file() or core.sha256_file(evaluator_path) != evaluator['sha256']:
        raise RuntimeError(f'Frozen evaluator changed after preflight: {evaluator_path}')
    for item in manifest['prompts'].values():
        path = Path(item['path'])
        if not path.is_file() or core.sha256_file(path) != item['sha256']:
            raise RuntimeError(f'Official Prompt changed after preflight: {path}')
    for name, item in manifest['inputs'].items():
        path = Path(item['path'])
        if not path.is_file() or core.sha256_file(path) != item['sha256']:
            raise RuntimeError(f'Frozen target/config changed after preflight: {path}')
    targets = core.read_json(preflight / 'target_inventory.json')
    calls = core.read_json(preflight / 'planned_call_inventory.json')
    if len(targets) != 2699 or len(calls) != 5398:
        raise RuntimeError('Preflight inventories changed')
    if core.sha256_json([row['planned_call_id'] for row in calls]) != manifest['planned_call_order_hash']:
        raise RuntimeError('Planned-call order hash mismatch')
    if core.sha256_json([row['static_plan_hash'] for row in calls]) != manifest['static_plan_root_hash']:
        raise RuntimeError('Static-plan root hash mismatch')
    return (manifest, targets, calls)

def aggregate_predictions(run_dir: Path, targets: list[dict[str, Any]], calls: list[dict[str, Any]]) -> dict[str, Any]:
    by_target: dict[str, dict[str, dict[str, Any]]] = {}
    for plan in calls:
        path = core.checkpoint_path(run_dir, plan)
        if not path.is_file():
            continue
        by_target.setdefault(plan['target_id'], {})[plan['stage']] = core.read_json(path)
    predictions = {'query': [], 'click': [], 'stop': []}
    parse_failures = []
    for target in targets:
        pair = by_target.get(target['target_id'], {})
        if 'action' not in pair:
            continue
        action = pair['action']
        parsed = action.get('parsed')
        row = {'sample_id': f"{target['dataset_id']}::{target['session_id']}::{target['turn_position']}", 'target_id': target['target_id'], 'dataset_id': target['dataset_id'], 'session_id': target['session_id'], 'turn_id': target['turn_id'], 'turn_position': target['turn_position'], 'module': target['module'], 'source_target_request_hash': target['source_target_request_hash'], 'thought_request_hash': pair.get('thought', {}).get('request_hash'), 'action_request_hash': action.get('request_hash'), 'parse_success': bool(action.get('parse_success')), 'parse_status': action.get('parse_status'), 'raw_response_reference': str(core.checkpoint_path(run_dir, next((plan for plan in calls if plan['target_id'] == target['target_id'] and plan['stage'] == 'action'))))}
        if target['module'] == 'query':
            row['predicted_query'] = parsed
        elif target['module'] == 'click':
            row['predicted_clicks'] = (parsed or {}).get('clicked_ranks') if isinstance(parsed, dict) else None
            row['predicted_click_binary_vector'] = (parsed or {}).get('binary_vector') if isinstance(parsed, dict) else None
        else:
            row['predicted_stop'] = parsed
        predictions[target['module']].append(row)
        if not action.get('parse_success'):
            parse_failures.append(target['target_id'])
    out = run_dir / 'evaluation_predictions'
    out.mkdir(parents=True, exist_ok=True)
    for module, rows in predictions.items():
        core.atomic_write_jsonl(out / f'{module}_predictions.jsonl', rows)
    return {'prediction_counts': {module: len(rows) for module, rows in predictions.items()}, 'parse_failures': parse_failures}

def main() -> int:
    parser = argparse.ArgumentParser(description='Formal resumable USimAgent2.0 core-six-prompt replay runner')
    parser.add_argument('--preflight-dir', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--run-api', action='store_true', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--canary', action='store_true')
    args = parser.parse_args()
    preflight = args.preflight_dir.resolve()
    run_dir = args.run_dir.resolve()
    manifest, target_inventory, calls = verify_preflight(preflight)
    if not os.environ.get('OPENAI_API_KEY'):
        raise RuntimeError('OPENAI_API_KEY is absent in the current process')
    provider = ProviderConfig.from_environment()
    if provider.base_url != core.MODEL_CONFIG['base_url'] or provider.model != core.MODEL_CONFIG['model']:
        raise RuntimeError('Provider/model environment differs from frozen preflight')
    if run_dir.exists() and (not args.resume):
        raise FileExistsError(f'Run directory exists; use --resume only after verifying it: {run_dir}')
    if not run_dir.exists() and args.resume:
        raise FileNotFoundError(f'Cannot resume absent run directory: {run_dir}')
    if not run_dir.exists():
        run_dir.mkdir(parents=True, exist_ok=False)
    run_manifest_path = run_dir / 'run_manifest.json'
    if run_manifest_path.is_file():
        run_manifest = core.read_json(run_manifest_path)
        if run_manifest.get('preflight_manifest_sha256') != core.sha256_file(preflight / 'preflight_manifest.json') or run_manifest.get('status') in {'complete', 'frozen'}:
            raise RuntimeError('Resume manifest mismatch or completed run')
        run_manifest['resume_count'] = int(run_manifest.get('resume_count', 0)) + 1
        run_manifest['resumed_at_utc'] = datetime.now(timezone.utc).isoformat()
    else:
        run_manifest = {'schema_version': 'USIMAGENT2_CORE_SIX_PROMPT_REPLAY_RUN_v1', 'status': 'running', 'started_at_utc': datetime.now(timezone.utc).isoformat(), 'resume_count': 0, 'preflight_manifest_path': str((preflight / 'preflight_manifest.json').resolve()), 'preflight_manifest_sha256': core.sha256_file(preflight / 'preflight_manifest.json'), 'provider': {**core.MODEL_CONFIG, 'api_key_configured': True, 'credentials_stored': False}, 'logical_targets': 2699, 'planned_first_attempt_calls': 5398, 'actual_api_attempts': 0, 'successful_api_calls': 0, 'transport_retry_attempts': 0, 'parse_failures': 0}
    core.atomic_write_json(run_manifest_path, run_manifest)
    source_targets, _, turn_index = core.load_frozen_targets()
    source_by_id = {row['request_id']: row for row in source_targets}
    call_pairs: dict[str, dict[str, dict[str, Any]]] = {}
    for row in calls:
        call_pairs.setdefault(row['target_id'], {})[row['stage']] = row
    selected = target_inventory
    if args.canary:
        seen = set()
        selected = []
        for target in target_inventory:
            key = (target['dataset_id'], target['module'])
            if key not in seen:
                seen.add(key)
                selected.append(target)
        if len(selected) != 6:
            raise RuntimeError(f'Expected six canary targets, found {len(selected)}')
    transport = FormalTransport(provider)
    try:
        for ordinal, item in enumerate(selected, 1):
            target = source_by_id[item['target_id']]
            identity = (str(target['dataset_id']), str(target['session_id']), int(target['turn_position']))
            turn, prior = turn_index[identity]
            result = core.execute_target(target, turn, prior, call_pairs[item['target_id']], transport, run_dir)
            if not result['action'].get('parse_success'):
                raise RuntimeError(f"Official action parser failed; raw response preserved: {target['request_id']}")
            if ordinal % 25 == 0 or ordinal == len(selected):
                print(json.dumps({'completed_in_this_invocation': ordinal, 'selected': len(selected), 'last_target': item['target_id']}, ensure_ascii=False), flush=True)
    finally:
        checkpoints = [core.read_json(path) for path in run_dir.rglob('*.json') if 'checkpoints' in path.parts]
        attempts = sum((len(row.get('attempts') or []) for row in checkpoints))
        successful = sum((bool(row.get('transport_success')) for row in checkpoints))
        retries = sum((max(0, len(row.get('attempts') or []) - 1) for row in checkpoints))
        parse_failures = sum((not row.get('parse_success') for row in checkpoints if row.get('stage') == 'action'))
        completed_targets = len({row['target_id'] for row in checkpoints if row.get('stage') == 'action' and row.get('transport_success')})
        run_manifest.update({'status': 'canary_complete' if args.canary else 'running', 'actual_api_attempts': attempts, 'successful_api_calls': successful, 'transport_retry_attempts': retries, 'parse_failures': parse_failures, 'completed_logical_targets': completed_targets, 'updated_at_utc': datetime.now(timezone.utc).isoformat()})
        core.atomic_write_json(run_manifest_path, run_manifest)
    if args.canary:
        return 0
    summary = aggregate_predictions(run_dir, target_inventory, calls)
    complete = summary['prediction_counts'] == core.EXPECTED_COUNTS and (not summary['parse_failures'])
    run_manifest.update({'status': 'complete' if complete else 'incomplete', 'prediction_summary': summary, 'completed_at_utc': datetime.now(timezone.utc).isoformat()})
    core.atomic_write_json(run_manifest_path, run_manifest)
    return 0 if complete else 2
if __name__ == '__main__':
    raise SystemExit(main())
