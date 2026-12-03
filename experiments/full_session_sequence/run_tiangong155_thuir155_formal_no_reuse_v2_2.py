from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import http.client
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
ROOT = __import__('project_paths').ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import experiments.full_session_sequence.run_tiangong155_thuir155_formal_no_reuse_v1 as core
import experiments.full_session_sequence.run_tiangong155_thuir155_formal_no_reuse_v2 as v2
from utils.api_client import OpenAICompatibleClient
from utils.hashing import sha256_file
from utils.io import read_json, write_json
AMENDED_LEDGER = 'artifact_ledger_v2_2.json'
SCHEMA = 'TIANGONG155_THUIR155_FORMAL_NO_REUSE_v2_2'
BASE_GUARD = v2.guarded_inputs

class DisconnectRetryClient(OpenAICompatibleClient):
    """Preserve the frozen payload while making RemoteDisconnected retryable."""

    def chat(self, prompt: str, *, max_tokens: int, timeout: int=120, max_retries: int=3) -> dict[str, Any]:
        attempts: list[dict[str, Any]] = []
        last_error_type = 'RemoteDisconnected'
        last_error_message = 'Remote end closed connection without response'
        for attempt in range(1, max_retries + 2):
            started = time.perf_counter()
            try:
                result = super().chat(prompt, max_tokens=max_tokens, timeout=timeout, max_retries=0)
                inner = list(result.get('attempts') or [])
                if inner:
                    record = dict(inner[-1])
                    record['attempt'] = attempt
                    attempts.append(record)
                else:
                    attempts.append({'attempt': attempt, 'success': bool(result.get('success')), 'latency_seconds': round(time.perf_counter() - started, 4)})
                if result.get('success'):
                    return {**result, 'attempts': attempts}
                last_error_type = str(result.get('error_type') or 'RequestFailure')
                last_error_message = str(result.get('error_message') or 'Request failed')
            except (http.client.RemoteDisconnected, ConnectionResetError) as exc:
                last_error_type = type(exc).__name__
                last_error_message = str(exc)
                attempts.append({'attempt': attempt, 'success': False, 'error_type': last_error_type, 'latency_seconds': round(time.perf_counter() - started, 4)})
            if attempt <= max_retries:
                time.sleep(min(2 ** (attempt - 1), 30))
        return {'success': False, 'raw_response': '', 'attempts': attempts, 'error_type': last_error_type, 'error_message': last_error_message[:500]}

def guarded_inputs(preflight: Path):
    result = BASE_GUARD(preflight)
    ledger = read_json(preflight / AMENDED_LEDGER)
    runner = Path(__file__).resolve()
    entries = [row for row in ledger.get('source_files', []) if Path(row['path']).resolve() == runner]
    if ledger.get('status') != 'pass' or len(entries) != 1 or entries[0]['sha256'] != sha256_file(runner):
        raise RuntimeError('v2.2 transport amendment/runner binding mismatch')
    return result

def root_manifest_start(output: Path, preflight: Path, provider: Any, *, resume: bool) -> dict[str, Any]:
    path = output / 'run_manifest.json'
    public_provider = {**v2.EXPECTED_PROVIDER, 'api_key_configured': True, 'credentials_stored': False}
    ledger_hash = sha256_file(preflight / AMENDED_LEDGER)
    if resume:
        if not path.is_file():
            raise FileNotFoundError(f'Resume requested but root manifest is missing: {path}')
        manifest = read_json(path)
        allowed_schemas = {'TIANGONG155_THUIR155_FORMAL_NO_REUSE_v2', SCHEMA}
        allowed_ledgers = {sha256_file(preflight / v2.AMENDED_LEDGER), ledger_hash}
        checks = [manifest.get('schema_version') in allowed_schemas, manifest.get('provider') == public_provider, manifest.get('preflight', {}).get('sha256') in allowed_ledgers, manifest.get('historical_prediction_reuse') == 0, manifest.get('logical_targets') == 2699]
        if not all(checks):
            raise RuntimeError('v2.2 root resume manifest binding mismatch')
        if manifest.get('status') in {'complete', 'frozen'}:
            raise RuntimeError('Completed/frozen run cannot be resumed')
        manifest.update({'schema_version': SCHEMA, 'status': 'running', 'resumed_at_utc': datetime.now(timezone.utc).isoformat(), 'resume_count': int(manifest.get('resume_count') or 0) + 1, 'preflight': {'path': str(preflight), 'ledger': AMENDED_LEDGER, 'sha256': ledger_hash}, 'transport_revision': {'name': 'remote_disconnect_retry_v2_2', 'max_retries': 3, 'request_payload_changed': False}})
    else:
        if output.exists():
            raise FileExistsError(f'Refusing to overwrite v2.2 formal output: {output}')
        output.mkdir(parents=True, exist_ok=False)
        manifest = {'schema_version': SCHEMA, 'status': 'running', 'started_at_utc': datetime.now(timezone.utc).isoformat(), 'resume_count': 0, 'provider': public_provider, 'preflight': {'path': str(preflight), 'ledger': AMENDED_LEDGER, 'sha256': ledger_hash}, 'source_target_manifest': {'path': str(v2.BASE / 'preflight_v2' / 'final_target_manifest.jsonl'), 'sha256': core.EXPECTED_SOURCE_TARGET_SHA256}, 'logical_targets': 2699, 'target_counts': core.EXPECTED_COUNTS, 'historical_prediction_reuse': 0, 'transport_revision': {'name': 'remote_disconnect_retry_v2_2', 'max_retries': 3, 'request_payload_changed': False}, 'boundaries': {'stored_serp_replay': True, 'live_search': False, 'autonomous_rollout': False, 'predicted_query_retrieval': False, 'predicted_query_used_for_click_or_stop': False, 'predicted_click_written_to_history': False, 'predicted_stop_truncates_session': False}, 'credentials_stored': False}
    write_json(path, manifest)
    return manifest
core.guarded_inputs = guarded_inputs
core.root_manifest_start = root_manifest_start
core.OpenAICompatibleClient = DisconnectRetryClient
if __name__ == '__main__':
    raise SystemExit(core.main())
