from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import json
import re
from pathlib import Path
from typing import Any
from simulation.click.decision import METHOD, SCORING_VERSION, apply_decision, degeneracy_report
from simulation.click.export import export_run
from simulation.click.learning import ALLOWED_PARAMETER_STATUS, C_CANDIDATES, IncompleteCoverageError, UnfittedParametersError, assert_development_parameter_source, audit_parsed_coverage, extra_decision_stats, jsonl_paths, oof_and_final, read_fitted_parameters, write_learned_parameters
from simulation.click.response_parser import parse_response
from simulation.click.prompt_builder import DEFAULT_PROMPT_PATH, build_prompt, canonical_visible_ranks, history_snippet_alignment, rank_position_map
from utils.api_client import OpenAICompatibleClient
from utils.env_provider import load_provider_from_env_file
from utils.hashing import sha256_file, sha256_json
from utils.io import read_json, read_jsonl, write_json, write_jsonl
from data.adapter import load_canonical, sample_id, session_order
from data.splits import load_split, select_split
from evaluation.metrics.click_metrics import click_metrics
ROOT = __import__('project_paths').ROOT
DEFAULT_DATA = ROOT / 'data' / 'processed' / 'canonical_replay_adapter_userstudy_qgt3_variable_k_v1.jsonl'
DEFAULT_SPLIT = ROOT / 'data' / 'splits' / 'session_split_v1.json'
DEFAULT_OUTPUT = ROOT / 'outputs' / 'click_c30'
DEFAULT_ENV_FILE = ROOT / '.env'
DEFAULT_C25 = ROOT / 'outputs' / 'frozen_reference' / 'click' / 'full275_outputs_v1.jsonl'
SMOKE_SESSION_IDS = ['user_0_task_1']
INFERENCE = {'temperature': 0, 'stream': True, 'max_tokens': 2200, 'max_retries': 3, 'timeout_seconds': 120}

class CacheSourceMismatchError(RuntimeError):
    """Existing checkpoints do not match the current C30 prompt/request binding."""

def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    temporary.replace(path)

def _safe_name(value: str) -> str:
    return re.sub('[^A-Za-z0-9_.-]+', '__', value)

def load_method_config(prompt_path: Path=DEFAULT_PROMPT_PATH, env_file: Path=DEFAULT_ENV_FILE) -> dict[str, Any]:
    if prompt_path.resolve() != DEFAULT_PROMPT_PATH.resolve():
        raise ValueError('C30 must use prompts/click/click-C30.txt')
    if not prompt_path.is_file():
        raise FileNotFoundError(f'C30 prompt does not exist: {prompt_path}')
    config = {'method': METHOD, 'scoring_version': SCORING_VERSION, 'prompt_path': str(prompt_path.resolve()), 'prompt_file_sha256': sha256_file(prompt_path), 'C_grid': list(C_CANDIDATES), 'inference': dict(INFERENCE), 'decision': 'z = alpha * s + b - beta * ln(i); click iff z > theta', 'data_contract': 'task_description,observed_history_before_current_turn,current_query,current_serp', 'env_file': str(env_file.resolve()), 'no_candidate_pool': True, 'no_pairwise_relations': True, 'no_click_cap': True, 'empty_single_and_multi_click_allowed': True}
    config['config_hash'] = sha256_json({key: value for key, value in config.items() if key != 'config_hash'})
    return config

def implementation_hashes() -> dict[str, str]:
    paths = {'prompt_builder': ROOT / 'simulation/click/prompt_builder.py', 'parser': ROOT / 'simulation/click/response_parser.py', 'decision': ROOT / 'simulation/click/decision.py', 'learning': ROOT / 'simulation/click/learning.py', 'runner': ROOT / 'simulation/click/runner.py', 'export': ROOT / 'simulation/click/export.py', 'prompt': DEFAULT_PROMPT_PATH}
    return {key: sha256_file(path) for key, path in paths.items()}

def _provider(env_file: Path) -> OpenAICompatibleClient:
    provider, _ = load_provider_from_env_file(env_file)
    return OpenAICompatibleClient(provider)

def _rows(data_path: Path, split_path: Path, split_name: str) -> list[dict[str, Any]]:
    rows = load_canonical(data_path)
    split = load_split(split_path)
    return select_split(rows, split, split_name)

def parse_session_ids(raw: str | None) -> list[str] | None:
    if raw is None or not str(raw).strip():
        return None
    values = [item.strip() for item in str(raw).split(',') if item.strip()]
    return values or None

def _filter_session_ids(rows: list[dict[str, Any]], session_ids: list[str] | None, split_name: str) -> list[dict[str, Any]]:
    if not session_ids:
        return rows
    wanted = [str(item) for item in session_ids]
    wanted_set = set(wanted)
    selected = [row for row in rows if str(row['session_id']) in wanted_set]
    present = {str(row['session_id']) for row in selected}
    missing = [item for item in wanted if item not in present]
    if missing:
        raise ValueError(f'session_ids not in {split_name}: {missing}')
    return selected

def verify_data_and_split(*, data_path: Path=DEFAULT_DATA, split_path: Path=DEFAULT_SPLIT) -> dict[str, Any]:
    rows = load_canonical(data_path)
    split = load_split(split_path)
    development_ids = [str(item) for item in split['development_session_ids']]
    heldout_ids = [str(item) for item in split['heldout_test_session_ids']]
    order = session_order(rows)
    development_rows = select_split(rows, split, 'development')
    heldout_rows = select_split(rows, split, 'heldout_test')
    return {'api_called': False, 'project_data_path': str(data_path.resolve()), 'project_data_sha256': sha256_file(data_path), 'split_path': str(split_path.resolve()), 'sessions': len(order), 'turns': len(rows), 'development_sessions': len(development_ids), 'development_turns': len(development_rows), 'heldout_test_sessions': len(heldout_ids), 'heldout_test_turns': len(heldout_rows), 'development_is_canonical_first20': development_ids == order[:20], 'heldout_is_canonical_remaining38': heldout_ids == order[20:], 'session_overlap': sorted(set(development_ids) & set(heldout_ids)), 'counts_match_expected': len(order) == 58 and len(rows) == 275 and (len(development_ids) == 20) and (len(development_rows) == 89) and (len(heldout_ids) == 38) and (len(heldout_rows) == 186) and (not set(development_ids) & set(heldout_ids)), 'source_rank_is_zero_based': all((item.get('rank') == index for row in rows for index, item in enumerate(row['serp_results']))), 'display_position_is_one_based_list_order': True}

def cache_binding(config: dict[str, Any], prompt_meta: dict[str, Any], request_hash: str) -> dict[str, str]:
    return {'method': METHOD, 'prompt_file_sha256': prompt_meta['prompt_file_sha256'], 'rendered_prompt_sha256': prompt_meta['rendered_prompt_sha256'], 'request_hash': request_hash, 'config_hash': config['config_hash']}

def target_request_pack(row: dict[str, Any], config: dict[str, Any], model: str) -> dict[str, Any]:
    prompt, observable, prompt_meta = build_prompt(row, Path(config['prompt_path']))
    request_payload = {'model': model, 'messages': [{'role': 'user', 'content': prompt}], **INFERENCE}
    request_hash = sha256_json(request_payload)
    mapping = rank_position_map(row)
    return {'prompt': prompt, 'observable': observable, 'prompt_meta': prompt_meta, 'request_payload': request_payload, 'request_hash': request_hash, 'binding': cache_binding(config, prompt_meta, request_hash), 'visible_ranks': [item['rank'] for item in mapping], 'rank_position_map': mapping}

def _checkpoint_path(output_dir: Path, target_id: str) -> Path:
    return output_dir / 'checkpoints' / (_safe_name(target_id) + '.json')

def _checkpoint_reusable(old: dict[str, Any], binding: dict[str, str]) -> tuple[bool, str | None]:
    stored = old.get('cache_binding')
    if not isinstance(stored, dict) or not stored:
        return (False, 'missing_cache_binding')
    if old.get('method') not in {None, METHOD} and old.get('method') != METHOD:
        return (False, 'method_mismatch')
    for key, value in binding.items():
        if stored.get(key) != value:
            return (False, f'binding_mismatch:{key}')
    return (True, None)

def _transport_success(checkpoint: dict[str, Any]) -> bool:
    transport = checkpoint.get('transport') or {}
    if 'success' in transport:
        return bool(transport.get('success'))
    attempts = checkpoint.get('attempts') or []
    return any((bool((item.get('transport') or {}).get('success')) for item in attempts))

def first_legal_attempt(checkpoint: dict[str, Any]) -> dict[str, Any] | None:
    for attempt in checkpoint.get('attempts') or []:
        parsed = attempt.get('parsed') or {}
        transport = attempt.get('transport') or {}
        if transport.get('success') and parsed.get('parse_success') and attempt.get('raw_response'):
            return attempt
    parsed = checkpoint.get('parsed') or {}
    if _transport_success(checkpoint) and parsed.get('parse_success') and checkpoint.get('raw_response'):
        return {'raw_response': checkpoint.get('raw_response'), 'parsed': parsed, 'transport': checkpoint.get('transport') or {}}
    return None

def _checkpoint_generation_complete(checkpoint: dict[str, Any]) -> bool:
    return first_legal_attempt(checkpoint) is not None

def classify_generate_error(target_id: str, checkpoint: dict[str, Any] | None) -> dict[str, Any] | None:
    if checkpoint is None:
        return {'target_id': target_id, 'error_class': 'missing_checkpoint', 'errors': ['incomplete_generate'], 'transport_success': False, 'parse_success': False}
    if _checkpoint_generation_complete(checkpoint):
        return None
    parsed = checkpoint.get('parsed') or {}
    transport = checkpoint.get('transport') or {}
    if not _transport_success(checkpoint):
        detail = transport.get('error_type') or transport.get('error_message') or 'transport_failure'
        return {'target_id': target_id, 'error_class': 'transport_failure', 'errors': [str(detail)], 'transport_success': False, 'parse_success': bool(parsed.get('parse_success'))}
    return {'target_id': target_id, 'error_class': 'parse_failure', 'errors': parsed.get('errors') or ['parse_failure'], 'transport_success': True, 'parse_success': False}

def inspect_generate_coverage(output_dir: Path, rows: list[dict[str, Any]], *, config: dict[str, Any] | None=None, model: str | None=None) -> dict[str, Any]:
    complete: list[str] = []
    failed: list[dict[str, Any]] = []
    missing: list[str] = []
    mismatched: list[dict[str, Any]] = []
    for row in rows:
        target_id = sample_id(row)
        checkpoint_path = _checkpoint_path(output_dir, target_id)
        if not checkpoint_path.is_file():
            missing.append(target_id)
            continue
        checkpoint = json.loads(checkpoint_path.read_text(encoding='utf-8'))
        if config is not None and model is not None:
            pack = target_request_pack(row, config, model)
            reusable, reason = _checkpoint_reusable(checkpoint, pack['binding'])
            if not reusable:
                mismatched.append({'target_id': target_id, 'reason': reason, 'has_raw_response': bool(checkpoint.get('raw_response'))})
                continue
        classified = classify_generate_error(target_id, checkpoint)
        if classified:
            failed.append(classified)
        else:
            complete.append(target_id)
    return {'complete_target_ids': complete, 'failed': failed, 'missing_target_ids': missing, 'mismatched': mismatched, 'n_expected': len(rows), 'n_complete': len(complete), 'n_failed': len(failed), 'n_missing': len(missing), 'n_mismatched': len(mismatched), 'complete': len(complete) == len(rows) and (not failed) and (not missing) and (not mismatched), 'binding_verified': config is not None and model is not None}

def select_pending_rows(rows: list[dict[str, Any]], coverage: dict[str, Any], *, retry_failed: bool, limit: int | None=None) -> list[dict[str, Any]]:
    blocked = {item['target_id'] for item in coverage['mismatched']}
    done = set(coverage['complete_target_ids'])
    failed_ids = {item['target_id'] for item in coverage['failed']}
    missing = set(coverage['missing_target_ids'])
    if retry_failed:
        wanted = failed_ids
    else:
        wanted = missing
    pending = [row for row in rows if sample_id(row) in wanted and sample_id(row) not in done and (sample_id(row) not in blocked)]
    if limit is None:
        return pending
    if limit < 0:
        raise ValueError('--limit must be >= 0')
    return pending[:limit]

def coverage_counts(coverage: dict[str, Any]) -> dict[str, Any]:
    return {'total': coverage['n_expected'], 'success': coverage['n_complete'], 'failed': coverage['n_failed'], 'missing': coverage['n_missing'], 'source_mismatch': coverage['n_mismatched'], 'duplicates': 0, 'transport_failures': sum((1 for item in coverage['failed'] if item.get('error_class') == 'transport_failure')), 'parse_failures': sum((1 for item in coverage['failed'] if item.get('error_class') == 'parse_failure')), 'remaining': coverage['n_failed'] + coverage['n_missing'] + coverage['n_mismatched'], 'complete': coverage['complete'], 'success_ids': list(coverage['complete_target_ids']), 'failed_ids': [item['target_id'] for item in coverage['failed']], 'missing_ids': list(coverage['missing_target_ids']), 'mismatch_ids': [item['target_id'] for item in coverage['mismatched']]}

def write_coverage_lists(output_dir: Path, coverage: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / 'missing_targets.jsonl', [{'target_id': target_id, 'status': 'missing'} for target_id in coverage['missing_target_ids']])
    write_jsonl(output_dir / 'failed_targets.jsonl', coverage['failed'])
    if coverage['mismatched']:
        write_jsonl(output_dir / 'cache_invalid.jsonl', coverage['mismatched'])
    _atomic_json(output_dir / 'coverage.json', {key: value for key, value in coverage.items()})

def write_generate_artifacts(output_dir: Path, rows: list[dict[str, Any]], cache_invalid: list[dict[str, Any]], *, split_name: str, api_called: bool, config: dict[str, Any] | None=None) -> dict[str, Any]:
    parsed_rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    complete = 0
    for row in rows:
        target_id = sample_id(row)
        checkpoint_path = _checkpoint_path(output_dir, target_id)
        visible_ranks = canonical_visible_ranks(row)
        mapping = rank_position_map(row)
        if not checkpoint_path.is_file():
            errors.append(classify_generate_error(target_id, None))
            continue
        checkpoint = json.loads(checkpoint_path.read_text(encoding='utf-8'))
        legal = first_legal_attempt(checkpoint)
        parsed = (legal or {}).get('parsed') or checkpoint.get('parsed') or {}
        parsed_rows.append({'method': METHOD, 'target_id': target_id, 'session_id': row['session_id'], 'turn_id': row['turn_id'], 'turn_position': row['turn_position'], 'visible_ranks': visible_ranks, 'rank_position_map': mapping, 'output': parsed.get('output') if legal else None, 'parse_success': bool(legal), 'errors': [] if legal else parsed.get('errors') or ['incomplete_generate'], 'raw_response': (legal or checkpoint).get('raw_response'), 'attempts': checkpoint.get('attempts') or [], 'request_hash': checkpoint.get('request_hash'), 'prompt_file_sha256': (checkpoint.get('prompt_meta') or {}).get('prompt_file_sha256') or (config or {}).get('prompt_file_sha256'), 'synthetic': False})
        classified = classify_generate_error(target_id, checkpoint)
        if classified:
            errors.append(classified)
        else:
            complete += 1
    write_jsonl(output_dir / 'parsed.jsonl', parsed_rows)
    write_jsonl(output_dir / 'errors.jsonl', errors)
    write_jsonl(output_dir / 'cache_invalid.jsonl', cache_invalid)
    summary = {'method': METHOD, 'stage': 'generate', 'split': split_name, 'targets': len(rows), 'parsed': complete, 'failures': len(errors), 'missing_checkpoints': sum((1 for item in errors if item.get('error_class') == 'missing_checkpoint')), 'transport_failures': sum((1 for item in errors if item.get('error_class') == 'transport_failure')), 'parse_failures': sum((1 for item in errors if item.get('error_class') == 'parse_failure')), 'cache_invalid': len(cache_invalid), 'complete': complete == len(rows) and (not errors), 'progress_source': 'checkpoints', 'api_called': api_called, 'scored': False, 'parameters_status': 'not_applied', 'limit_cannot_mark_split_complete': True}
    _atomic_json(output_dir / 'run_summary.json', summary)
    return summary

def dry_run(*, data_path: Path=DEFAULT_DATA, split_path: Path=DEFAULT_SPLIT, split_name: str='development', output_dir: Path=DEFAULT_OUTPUT / 'dry_run', env_file: Path=DEFAULT_ENV_FILE, rows: list[dict[str, Any]] | None=None) -> dict[str, Any]:
    config = load_method_config(env_file=env_file)
    split_rows = list(rows) if rows is not None else _rows(data_path, split_path, split_name)
    model = 'model_unresolved_dry_run'
    env_error = None
    try:
        provider, _ = load_provider_from_env_file(env_file)
        model = provider.model
    except Exception as exc:
        env_error = str(exc)
    requests = []
    for row in split_rows:
        pack = target_request_pack(row, config, model)
        requests.append({'target_id': sample_id(row), 'session_id': row['session_id'], 'turn_id': row['turn_id'], 'turn_position': row['turn_position'], 'observable_input': pack['observable'], 'rank_position_map': pack['rank_position_map'], 'visible_ranks': pack['visible_ranks'], 'prompt_path': pack['prompt_meta']['prompt_path'], 'prompt_file_sha256': pack['prompt_meta']['prompt_file_sha256'], 'rendered_prompt_sha256': pack['prompt_meta']['rendered_prompt_sha256'], 'request_hash': pack['request_hash'], 'api_called': False})
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / 'requests.jsonl', requests)
    if rows is None:
        data_audit = verify_data_and_split(data_path=data_path, split_path=split_path)
    else:
        data_audit = {'skipped': True, 'reason': 'explicit_rows_provided', 'targets': len(split_rows), 'sessions': len({row['session_id'] for row in split_rows}), 'api_called': False}
    history_audit = history_snippet_alignment(split_rows)
    _atomic_json(output_dir / 'config_snapshot.json', {**config, 'implementation_hashes': implementation_hashes(), 'api_called': False, 'data_audit': data_audit, 'model': model, 'env_error': env_error})
    summary = {'method': METHOD, 'split': split_name, 'targets': len(split_rows), 'sessions': len({row['session_id'] for row in split_rows}), 'api_called': False, 'prompt_path': config['prompt_path'], 'prompt_file_sha256': config['prompt_file_sha256'], 'all_rendered_placeholders_resolved': True, 'data_audit': data_audit, 'history_audit': {'current_turn_in_history': history_audit['current_turn_clicks_present_in_history'], 'history_title_not_in_previous_serp': history_audit['history_title_not_in_previous_serp'], 'history_snippet_differs_target_ids': history_audit['history_snippet_differs_target_ids'], 'uses_sanitized_history_as_stored': True, 'stop_current_observation_not_used': True}, 'smoke_session_ids': SMOKE_SESSION_IDS, 'model': model, 'env_error': env_error}
    _atomic_json(output_dir / 'dry_run_summary.json', summary)
    return summary

def generate_targets(*, data_path: Path=DEFAULT_DATA, split_path: Path=DEFAULT_SPLIT, split_name: str='development', output_dir: Path=DEFAULT_OUTPUT / 'generate', resume: bool=True, retry_failed: bool=False, limit: int | None=None, env_file: Path | None=None, session_ids: list[str] | None=None, client: OpenAICompatibleClient | None=None, rows: list[dict[str, Any]] | None=None) -> dict[str, Any]:
    env_path = env_file or DEFAULT_ENV_FILE
    config = load_method_config(env_file=env_path)
    split_rows = list(rows) if rows is not None else _rows(data_path, split_path, split_name)
    attempt_rows = _filter_session_ids(split_rows, session_ids, split_name)
    resolved_client = client or _provider(env_path)
    model = resolved_client.config.model
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json(output_dir / 'config_snapshot.json', {**config, 'implementation_hashes': implementation_hashes(), 'provider': resolved_client.config.public_metadata(), 'api_called': False, 'stage': 'generate', 'split_targets': len(split_rows), 'session_ids': session_ids, 'limit': limit, 'retry_failed': retry_failed})
    coverage = inspect_generate_coverage(output_dir, split_rows, config=config, model=model)
    if coverage['mismatched']:
        write_coverage_lists(output_dir, coverage)
        summary = write_generate_artifacts(output_dir, split_rows, coverage['mismatched'], split_name=split_name, api_called=False, config=config)
        summary['complete'] = False
        summary['blocked'] = True
        summary['block_reason'] = 'cache_source_mismatch'
        _atomic_json(output_dir / 'run_summary.json', summary)
        raise CacheSourceMismatchError(f"existing checkpoints do not match current C30 prompt/request binding; refuse to overwrite. mismatched={len(coverage['mismatched'])}")
    pending_rows = select_pending_rows(attempt_rows, coverage, retry_failed=retry_failed, limit=None)
    to_run = pending_rows if limit is None else pending_rows[:limit]
    api_called = False
    for row in to_run:
        target_id = sample_id(row)
        checkpoint_path = _checkpoint_path(output_dir, target_id)
        pack = target_request_pack(row, config, model)
        old = json.loads(checkpoint_path.read_text(encoding='utf-8')) if checkpoint_path.is_file() else None
        if old is not None:
            reusable, reason = _checkpoint_reusable(old, pack['binding'])
            if not reusable:
                raise CacheSourceMismatchError(f'checkpoint source mismatch for {target_id}: {reason}')
            if _checkpoint_generation_complete(old):
                continue
            if not retry_failed and classify_generate_error(target_id, old):
                if classify_generate_error(target_id, old)['error_class'] == 'parse_failure':
                    continue
        result = resolved_client.chat(pack['prompt'], max_tokens=INFERENCE['max_tokens'], timeout=INFERENCE['timeout_seconds'], max_retries=INFERENCE['max_retries'], stream=INFERENCE['stream'])
        api_called = True
        transport = {key: value for key, value in result.items() if key != 'raw_response'}
        transport_ok = bool(result.get('success'))
        raw = str(result.get('raw_response') or '')
        parsed = {'parse_success': False, 'errors': ['skipped_parse_after_transport_failure'], 'output': None}
        if transport_ok:
            parsed = parse_response(raw, pack['visible_ranks'])
        attempt = {'attempt_index': len((old or {}).get('attempts') or []) + 1, 'raw_response': raw, 'transport': transport, 'parsed': parsed}
        attempts = list((old or {}).get('attempts') or [])
        attempts.append(attempt)
        legal = first_legal_attempt({'attempts': attempts, 'parsed': parsed, 'transport': transport, 'raw_response': raw})
        chosen = legal or attempt
        checkpoint = {'method': METHOD, 'target_id': target_id, 'session_id': row['session_id'], 'turn_id': row['turn_id'], 'turn_position': row['turn_position'], 'request_hash': pack['request_hash'], 'config_hash': config['config_hash'], 'cache_binding': pack['binding'], 'implementation_hashes': implementation_hashes(), 'prompt_meta': pack['prompt_meta'], 'observable_input': pack['observable'], 'request_payload': pack['request_payload'], 'rank_position_map': pack['rank_position_map'], 'visible_ranks': pack['visible_ranks'], 'attempts': attempts, 'raw_response': chosen.get('raw_response'), 'transport': chosen.get('transport'), 'parsed': chosen.get('parsed'), 'completed': legal is not None, 'stage': 'generate', 'synthetic': False}
        _atomic_json(checkpoint_path, checkpoint)
        write_generate_artifacts(output_dir, split_rows, [], split_name=split_name, api_called=True, config=config)
    summary = write_generate_artifacts(output_dir, split_rows, [], split_name=split_name, api_called=api_called, config=config)
    final_coverage = inspect_generate_coverage(output_dir, split_rows, config=config, model=model)
    write_coverage_lists(output_dir, final_coverage)
    counts = coverage_counts(final_coverage)
    summary.update({'limit': limit, 'session_ids': session_ids, 'retry_failed': retry_failed, 'resume': resume, 'attempted_this_run': len(to_run), 'pending_before_run': len(pending_rows), 'complete': final_coverage['complete'], 'parsed': final_coverage['n_complete'], 'failures': counts['failed'], 'missing_checkpoints': final_coverage['n_missing'], 'transport_failures': counts['transport_failures'], 'parse_failures': counts['parse_failures'], 'success': counts['success'], 'missing': counts['missing'], 'source_mismatch': counts['source_mismatch'], 'failed_ids': counts['failed_ids'], 'missing_ids': counts['missing_ids']})
    _atomic_json(output_dir / 'run_summary.json', summary)
    return summary

def check_targets(*, data_path: Path=DEFAULT_DATA, split_path: Path=DEFAULT_SPLIT, split_name: str='development', output_dir: Path=DEFAULT_OUTPUT / 'generate', env_file: Path | None=None, session_ids: list[str] | None=None, rows: list[dict[str, Any]] | None=None) -> dict[str, Any]:
    env_path = env_file or DEFAULT_ENV_FILE
    config = load_method_config(env_file=env_path)
    split_rows = list(rows) if rows is not None else _rows(data_path, split_path, split_name)
    attempt_rows = _filter_session_ids(split_rows, session_ids, split_name)
    if rows is None:
        data_audit = verify_data_and_split(data_path=data_path, split_path=split_path)
    else:
        data_audit = {'skipped': True, 'reason': 'explicit_rows_provided', 'targets': len(split_rows), 'sessions': len({row['session_id'] for row in split_rows}), 'api_called': False}
    model = None
    env_error = None
    try:
        provider, _ = load_provider_from_env_file(env_path)
        model = provider.model
    except Exception as exc:
        env_error = str(exc)
    coverage = inspect_generate_coverage(output_dir, split_rows, config=config, model=model)
    subset_coverage = inspect_generate_coverage(output_dir, attempt_rows, config=config, model=model)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_coverage_lists(output_dir, coverage)
    summary = {'method': METHOD, 'stage': 'check', 'split': split_name, 'targets': len(split_rows), 'subset_targets': len(attempt_rows), 'session_ids': session_ids, 'complete': coverage['complete'], 'subset_complete': subset_coverage['complete'], 'sample': coverage_counts(subset_coverage), 'split_progress': coverage_counts(coverage), 'binding_verified': coverage['binding_verified'], 'env_error': env_error, 'api_called': False, 'scored': False, 'data_audit': data_audit}
    _atomic_json(output_dir / 'check_summary.json', summary)
    return summary

def _write_parsed_audit(output_dir: Path, audit: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {key: value for key, value in audit.items() if key != 'samples'}
    payload['official_metrics_written'] = False
    _atomic_json(output_dir / 'coverage_incomplete.json', payload)
    write_jsonl(output_dir / 'missing_targets.jsonl', [{'target_id': target_id, 'status': 'missing'} for target_id in audit.get('missing_target_ids') or []])
    write_jsonl(output_dir / 'failed_targets.jsonl', [{'target_id': target_id, 'status': 'invalid'} for target_id in audit.get('failed_target_ids') or []])

def reparse_checkpoints(*, source_dir: Path, output_dir: Path, data_path: Path=DEFAULT_DATA, split_path: Path=DEFAULT_SPLIT, split_name: str='development') -> dict[str, Any]:
    config = load_method_config()
    rows = _rows(data_path, split_path, split_name)
    parsed_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for row in rows:
        target_id = sample_id(row)
        checkpoint_path = _checkpoint_path(source_dir, target_id)
        visible_ranks = canonical_visible_ranks(row)
        mapping = rank_position_map(row)
        if not checkpoint_path.is_file():
            skipped.append({'target_id': target_id, 'reason': 'missing_checkpoint'})
            continue
        old = json.loads(checkpoint_path.read_text(encoding='utf-8'))
        prompt_sha = (old.get('prompt_meta') or {}).get('prompt_file_sha256')
        if prompt_sha != config['prompt_file_sha256']:
            skipped.append({'target_id': target_id, 'reason': 'prompt_file_mismatch', 'stored': prompt_sha, 'current': config['prompt_file_sha256']})
            continue
        attempts = list(old.get('attempts') or [])
        if old.get('raw_response') and (not attempts):
            attempts = [{'raw_response': old.get('raw_response'), 'transport': old.get('transport') or {'success': True}}]
        chosen = None
        parsed_attempts = []
        for attempt in attempts:
            raw = attempt.get('raw_response')
            if not raw:
                parsed_attempts.append({'reason': 'no_raw_response', 'parse_success': False})
                continue
            parsed = parse_response(str(raw), visible_ranks)
            record = {**attempt, 'parsed': parsed}
            parsed_attempts.append(record)
            if chosen is None and parsed.get('parse_success') and (attempt.get('transport') or {}).get('success', True):
                chosen = record
        parsed_rows.append({'method': METHOD, 'target_id': target_id, 'session_id': row['session_id'], 'turn_id': row['turn_id'], 'turn_position': row['turn_position'], 'visible_ranks': visible_ranks, 'rank_position_map': mapping, 'output': None if chosen is None else chosen['parsed']['output'], 'parse_success': chosen is not None, 'errors': [] if chosen is not None else ['no_legal_attempt'], 'raw_response': None if chosen is None else chosen.get('raw_response'), 'attempts': parsed_attempts, 'request_hash': old.get('request_hash'), 'prompt_file_sha256': prompt_sha, 'reparsing_from': str(checkpoint_path), 'synthetic': False})
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / 'parsed.jsonl', parsed_rows)
    write_jsonl(output_dir / 'cache_invalid.jsonl', skipped)
    success = sum((1 for item in parsed_rows if item['parse_success']))
    summary = {'method': METHOD, 'stage': 'reparse', 'reparsing': len(parsed_rows), 'success': success, 'failed': len(parsed_rows) - success, 'not_reusable': len(skipped), 'api_called': False, 'first_legal_attempt_wins': True}
    _atomic_json(output_dir / 'run_summary.json', summary)
    return summary

def _c25_metrics(rows: list[dict[str, Any]], expected_ids: list[str], c25_path: Path) -> dict[str, Any]:
    if not c25_path.is_file():
        return {'available': False, 'path': str(c25_path)}
    records = {str(item.get('sample_id') or item.get('target_id')): item for item in read_jsonl(c25_path)}
    metric_rows = []
    missing = []
    invalid = []
    by_id = {sample_id(row): row for row in rows}
    for target_id in expected_ids:
        if target_id not in records:
            missing.append(target_id)
            continue
        row = by_id[target_id]
        visible = canonical_visible_ranks(row)
        predicted = [int(rank) for rank in records[target_id].get('final_clicks') or []]
        if any((rank not in visible for rank in predicted)):
            invalid.append(target_id)
            continue
        metric_rows.append({'visible_ranks': visible, 'predicted_clicks': predicted, 'true_clicks': list(row['clicked_ranks']), 'parse_success': True})
    complete = not missing and (not invalid) and (len(metric_rows) == len(expected_ids))
    metrics = None
    if complete:
        annotated = []
        for target_id in expected_ids:
            row = by_id[target_id]
            predicted = [int(rank) for rank in records[target_id].get('final_clicks') or []]
            annotated.append({'visible_ranks': canonical_visible_ranks(row), 'predicted_clicks': predicted, 'true_clicks': list(row['clicked_ranks']), 'parse_success': True, 'rank_position_map': rank_position_map(row)})
        metrics = {**click_metrics(annotated), **extra_decision_stats(annotated)}
    return {'available': True, 'path': str(c25_path.resolve()), 'method': 'C25_candidate_click_propensity_threshold_v1', 'n_expected': len(expected_ids), 'n_valid': len(metric_rows), 'missing': missing, 'invalid': invalid, 'complete': complete, 'metrics': metrics, 'identity_from_canonical_targets': True, 'split_field_not_trusted': True, 'caveat': 'C25 prompt and pipeline also differ from C30; do not attribute all deltas to the position term'}

def learn_parameters(*, data_path: Path=DEFAULT_DATA, split_path: Path=DEFAULT_SPLIT, parsed_path: Path | list[Path], output_dir: Path, c25_path: Path | None=DEFAULT_C25, run_command: list[str] | None=None) -> dict[str, Any]:
    config = load_method_config()
    split = load_split(split_path)
    development_ids = [str(item) for item in split['development_session_ids']]
    ordered_rows = _rows(data_path, split_path, 'development')
    expected_ids = [sample_id(row) for row in ordered_rows]
    rows = {sample_id(row): row for row in ordered_rows}
    parsed_paths = jsonl_paths(parsed_path)
    audit = audit_parsed_coverage(parsed_paths, rows, expected_ids=expected_ids, prompt_file_sha256=config['prompt_file_sha256'])
    if not audit['complete']:
        _write_parsed_audit(output_dir, audit)
        raise IncompleteCoverageError('parsed outputs are incomplete or mismatched; refuse learning. ' + '; '.join(audit['issues'][:12]), audit=audit)
    result = oof_and_final(audit['samples'], development_ids)
    result['source'] = {'data_path': str(data_path.resolve()), 'data_sha256': sha256_file(data_path), 'run_command': run_command, 'parsed_paths': [str(path.resolve()) for path in parsed_paths], 'parsed_sha256': {str(path.resolve()): sha256_file(path) for path in parsed_paths}, 'split_path': str(split_path.resolve()), 'prompt_file_sha256': config['prompt_file_sha256'], 'config_hash': config['config_hash'], 'implementation_hashes': implementation_hashes(), 'n_targets': len(expected_ids), 'development_session_ids': development_ids, 'heldout_used': False, 'eval_data_hash_need_not_match_development_hash': True}
    if c25_path is not None:
        result['c25_reference'] = _c25_metrics(ordered_rows, expected_ids, c25_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    parameters_path = output_dir / 'c30_parameters.json'
    write_learned_parameters(result, parameters_path)
    scored = score_samples(audit['samples'], result['parameters'], ordered_rows, output_dir, variants=result['variants'])
    summary = {'parameters_path': str(parameters_path.resolve()), 'parameters_status': result['parameters_status'], 'scoring_version': result['scoring_version'], 'parameters': result['parameters'], 'C_grid': list(C_CANDIDATES), 'api_called': False, 'heldout_used': False, 'n_targets': len(expected_ids), 'coverage': 1.0, 'oof': {name: report['oof'] for name, report in result['variants'].items()}, 'final_fit': result['final_fit'], 'final_degeneracy': result['variants']['C30']['final_degeneracy'], 'c25_reference': result.get('c25_reference'), 'metrics_path': scored['metrics_path']}
    _atomic_json(output_dir / 'run_summary.json', summary)
    return summary

def score_samples(samples: list[dict[str, Any]], parameters: dict[str, float], ordered_rows: list[dict[str, Any]], output_dir: Path, *, variants: dict[str, Any] | None=None) -> dict[str, Any]:
    rows_by_id = {sample_id(row): row for row in ordered_rows}
    predictions = []
    metric_rows = []
    for sample in samples:
        row = rows_by_id[sample['target_id']]
        decision = apply_decision(sample['judgments'], sample['rank_position_map'], alpha=parameters['alpha'], beta=parameters['beta'], intercept=parameters['b'], threshold=parameters['theta'])
        prediction = {'method': METHOD, 'target_id': sample['target_id'], 'session_id': row['session_id'], 'turn_id': row['turn_id'], 'turn_position': row['turn_position'], 'visible_ranks': sample['visible_ranks'], 'rank_position_map': sample['rank_position_map'], 'clicked_ranks': decision['clicked_ranks'], 'predicted_clicks': decision['clicked_ranks'], 'true_clicks': list(row['clicked_ranks']), 'per_result': decision['per_result'], 'parameters': decision['parameters'], 'parse_success': True, 'synthetic': False}
        predictions.append(prediction)
        metric_rows.append({'visible_ranks': sample['visible_ranks'], 'predicted_clicks': decision['clicked_ranks'], 'true_clicks': list(row['clicked_ranks']), 'parse_success': True, 'rank_position_map': sample['rank_position_map']})
    metrics = {**click_metrics(metric_rows), **extra_decision_stats(metric_rows), 'coverage': 1.0, 'degeneracy': degeneracy_report(alpha=parameters['alpha'], beta=parameters['beta'], intercept=parameters['b'], threshold=parameters['theta'], display_positions=[int(item['display_position']) for sample in samples for item in sample['rank_position_map']]), 'b_minus_theta': parameters['b'] - parameters['theta'], 'scoring_version': SCORING_VERSION}
    if variants:
        metrics['variant_oof'] = {name: report['oof'] for name, report in variants.items()}
        metrics['variant_final'] = {name: report['final_development_parameters'] for name, report in variants.items()}
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / 'predictions.jsonl', predictions)
    _atomic_json(output_dir / 'metrics.json', metrics)
    return {'metrics_path': str((output_dir / 'metrics.json').resolve()), 'predictions': len(predictions), 'metrics': metrics}

def score_parsed(*, data_path: Path=DEFAULT_DATA, split_path: Path=DEFAULT_SPLIT, split_name: str='development', parsed_path: Path | list[Path], parameters_path: Path, output_dir: Path, c25_path: Path | None=None) -> dict[str, Any]:
    split = load_split(split_path)
    parameter_payload = read_json(parameters_path)
    assert_development_parameter_source(parameter_payload, split)
    parameters = read_fitted_parameters(parameters_path)
    stored_prompt = (parameter_payload.get('source') or {}).get('prompt_file_sha256')
    config = load_method_config()
    if stored_prompt not in {None, '', config['prompt_file_sha256']}:
        raise UnfittedParametersError('parameters were fitted under a different C30 prompt')
    ordered_rows = _rows(data_path, split_path, split_name)
    expected_ids = [sample_id(row) for row in ordered_rows]
    rows = {sample_id(row): row for row in ordered_rows}
    audit = audit_parsed_coverage(jsonl_paths(parsed_path), rows, expected_ids=expected_ids, prompt_file_sha256=config['prompt_file_sha256'])
    if not audit['complete']:
        _write_parsed_audit(output_dir, audit)
        raise IncompleteCoverageError('parsed outputs are incomplete or mismatched; refuse official scoring. ' + '; '.join(audit['issues'][:12]), audit=audit)
    scored = score_samples(audit['samples'], parameters, ordered_rows, output_dir, variants=parameter_payload.get('variants'))
    if c25_path is not None:
        scored['metrics']['c25_reference'] = _c25_metrics(ordered_rows, expected_ids, c25_path)
        _atomic_json(output_dir / 'metrics.json', scored['metrics'])
    summary = {'method': METHOD, 'stage': 'score', 'split': split_name, 'predictions': scored['predictions'], 'complete': True, 'api_called': False, 'parameters_path': str(parameters_path.resolve()), 'parameters': parameters, 'eval_data_hash_need_not_match_development_hash': True, 'official_metrics_written': True}
    _atomic_json(output_dir / 'run_summary.json', summary)
    return summary

def synthetic_fixture(output_dir: Path) -> dict[str, Any]:
    """Write clearly marked artificial outputs. Not an experimental result."""
    from simulation.click.response_parser import parse_response
    mapping = [{'rank': index, 'display_position': index, 'source_rank': index - 1} for index in range(1, 6)]
    raw = json.dumps({'result_judgments': [{'rank': rank, 'need_match': 'SYNTHETIC need match.', 'opening_reason': 'SYNTHETIC opening reason.', 'history_effect': 'SYNTHETIC history effect.', 'opening_score': score} for rank, score in ((1, 2.0), (2, 0.5), (3, -1.0), (4, 3.0), (5, 1.5))]}, ensure_ascii=False)
    parsed = parse_response(raw, [1, 2, 3, 4, 5])
    decision = apply_decision(parsed['output']['result_judgments'], mapping, alpha=1.0, beta=0.5, intercept=0.0, threshold=0.2)
    prediction = {'method': METHOD, 'target_id': 'synthetic::fixture_session::1', 'session_id': 'fixture_session', 'turn_id': 'synthetic-1', 'turn_position': 1, 'visible_ranks': [1, 2, 3, 4, 5], 'rank_position_map': mapping, 'clicked_ranks': decision['clicked_ranks'], 'predicted_clicks': decision['clicked_ranks'], 'true_clicks': [1, 4], 'per_result': decision['per_result'], 'parameters': decision['parameters'], 'parse_success': True, 'synthetic': True, 'not_an_experimental_result': True, 'raw_response': raw}
    empty_raw = json.dumps({'result_judgments': [{'rank': rank, 'need_match': 'SYNTHETIC skip.', 'opening_reason': 'SYNTHETIC no reason to open.', 'history_effect': 'SYNTHETIC earlier observations suffice.', 'opening_score': -3.0} for rank in range(1, 6)]}, ensure_ascii=False)
    empty_parsed = parse_response(empty_raw, [1, 2, 3, 4, 5])
    empty_decision = apply_decision(empty_parsed['output']['result_judgments'], mapping, alpha=1.0, beta=0.5, intercept=0.0, threshold=0.2)
    empty_prediction = {'method': METHOD, 'target_id': 'synthetic::fixture_session::2', 'session_id': 'fixture_session', 'turn_id': 'synthetic-2', 'turn_position': 2, 'visible_ranks': [1, 2, 3, 4, 5], 'rank_position_map': mapping, 'clicked_ranks': empty_decision['clicked_ranks'], 'predicted_clicks': empty_decision['clicked_ranks'], 'true_clicks': [], 'per_result': empty_decision['per_result'], 'parameters': empty_decision['parameters'], 'parse_success': True, 'synthetic': True, 'not_an_experimental_result': True, 'raw_response': empty_raw}
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = [prediction, empty_prediction]
    write_jsonl(output_dir / 'predictions.jsonl', predictions)
    write_jsonl(output_dir / 'parsed.jsonl', [{'method': METHOD, 'target_id': item['target_id'], 'session_id': item['session_id'], 'turn_position': item['turn_position'], 'visible_ranks': item['visible_ranks'], 'rank_position_map': item['rank_position_map'], 'output': {'result_judgments': item['per_result']}, 'parse_success': True, 'synthetic': True, 'not_an_experimental_result': True, 'raw_response': item['raw_response']} for item in predictions])
    exported = export_run(output_dir / 'predictions.jsonl', output_dir / 'display')
    summary = {'method': METHOD, 'stage': 'synthetic_fixture', 'synthetic': True, 'not_an_experimental_result': True, 'targets': 2, 'api_called': False, 'export': exported}
    _atomic_json(output_dir / 'run_summary.json', summary)
    return summary
