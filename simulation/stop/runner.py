from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Generate, cache, and evaluate the four need-tracking stop conditions."""
import json
import re
from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import Any
from utils.api_client import OpenAICompatibleClient
from utils.env_provider import load_provider_from_env_file
from utils.hashing import sha256_file, sha256_json
from utils.io import write_json, write_jsonl
from data.adapter import sample_id, session_order
from simulation.stop.data import CONDITIONS, CONDITION_LABELS, PILOT_SESSION_IDS, QGE2_DATA, QGE2_SPLIT, ROOT, call_volume_estimate, group_sessions, load_pilot_session_ids, load_qge2_rows, load_qge2_split, select_rows, split_audit, target_inventory, verify_pilot_in_development
from simulation.stop.encoding import MissingClickObservation, build_registry, need_observable, stop_observable
from simulation.stop.anti_early_stop import AntiEarlyStopArbiter, ClickObservationUnavailable, continuation_after_llm, observed_click_inputs
from simulation.stop.evaluate import evaluate_run
from simulation.stop.parser import parse_need_record, parse_stop_decision
from simulation.stop.prompt_builder import NEED_PROMPT_PATH, STOP_PROMPT_PATH, build_need_prompt, build_stop_prompt, inspect_stop_prompt_contract
from simulation.stop.review import review_need_quality
from simulation.stop.shared_request import BINDING_KEYS_NOT_IN_MODEL, StopShareIndex, complete_request_id, complete_request_identity, id_from_checkpoint, revalidate_legal_stop, select_primary_candidate
METHOD = 'stop_need_tracking_v1'
METHOD_NAME_ZH = '动态信息需求更新辅助的停止预测'
DEFAULT_ENV_FILE = ROOT / '.env'
DEFAULT_OUTPUT = ROOT / 'outputs' / 'stop_need_tracking' / 'pilot_v1'
DEFAULT_ANALYSIS = ROOT / 'analysis' / 'stop_need_tracking' / 'pilot_v1'
S34_CONFIG = ROOT / 'outputs' / 'stop_s34' / 'expanded_development_v1' / 'config_snapshot.json'
INFERENCE = {'temperature': 0, 'stream': True, 'max_tokens': 2200, 'max_retries': 3, 'timeout_seconds': 120, 'reasoning_effort': 'low'}
REQUEST_KEYS = ('model', 'messages', 'temperature', 'stream', 'max_tokens', 'reasoning_effort')
PROTECTED_OUTPUTS = (ROOT / 'outputs' / 'stop_s30', ROOT / 'outputs' / 'stop_s32', ROOT / 'outputs' / 'stop_s33', ROOT / 'outputs' / 'stop_s34', ROOT / 'outputs' / 'stop_processing_effort_v1', ROOT / 'outputs' / 'stop_evidence_update_v1', ROOT / 'outputs' / 'query', ROOT / 'outputs' / 'click_c30', ROOT / 'outputs' / 'frozen_reference')
SOURCE_FILES = {'data': ROOT / 'simulation/stop/data.py', 'evidence': ROOT / 'simulation/stop/evidence.py', 'encoding': ROOT / 'simulation/stop/encoding.py', 'parser': ROOT / 'simulation/stop/parser.py', 'prompt_builder': ROOT / 'simulation/stop/prompt_builder.py', 'runner': ROOT / 'simulation/stop/runner.py', 'evaluate': ROOT / 'simulation/stop/evaluate.py', 'shared_request': ROOT / 'simulation/stop/shared_request.py', 'need_prompt': NEED_PROMPT_PATH, 'stop_prompt': STOP_PROMPT_PATH}

class CacheSourceMismatchError(RuntimeError):
    """Existing checkpoints do not match the current prompt/request binding."""

def _safe_name(value: str) -> str:
    return re.sub('[^A-Za-z0-9_.-]+', '__', value)

def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    temporary.replace(path)

def assert_not_protected_output(output_dir: Path) -> None:
    resolved = output_dir.resolve()
    for path in PROTECTED_OUTPUTS:
        root = path.resolve()
        if resolved == root or root in resolved.parents:
            raise ValueError(f'refusing to write into protected output: {path}')

def implementation_hashes() -> dict[str, str]:
    return {key: sha256_file(path) for key, path in SOURCE_FILES.items() if path.is_file()}

def load_method_config(env_file: Path=DEFAULT_ENV_FILE) -> dict[str, Any]:
    if not NEED_PROMPT_PATH.is_file() or not STOP_PROMPT_PATH.is_file():
        missing = [str(path) for path in (NEED_PROMPT_PATH, STOP_PROMPT_PATH) if not path.is_file()]
        raise FileNotFoundError(f'required prompts missing: {missing}')
    config = {'method': METHOD, 'method_name_zh': METHOD_NAME_ZH, 'need_prompt_path': str(NEED_PROMPT_PATH.resolve()), 'stop_prompt_path': str(STOP_PROMPT_PATH.resolve()), 'need_prompt_sha256': sha256_file(NEED_PROMPT_PATH), 'stop_prompt_sha256': sha256_file(STOP_PROMPT_PATH), 'inference': dict(INFERENCE), 'inference_source': str(S34_CONFIG.resolve()) if S34_CONFIG.is_file() else 'stop_s33_r1_s34_reused_values', 's34_generate_inference_reused': True, 'env_file': str(env_file.resolve()), 'data_path': str(QGE2_DATA.resolve()), 'split_path': str(QGE2_SPLIT.resolve()), 'conditions': list(CONDITIONS), 'no_threshold_search': True, 'no_classifier_training': True, 'not_oof': True, 'no_predicted_click_input': True, 'predicted_stop_does_not_truncate': True, 'stop_does_not_write_need_state': True, 'does_not_replace_default_stop_method': True, 'does_not_modify_query_or_click': True, 'prompt_contract': inspect_stop_prompt_contract()}
    config['config_hash'] = sha256_json({key: value for key, value in config.items() if key != 'config_hash'})
    return config

def _provider(env_file: Path) -> OpenAICompatibleClient:
    provider, _ = load_provider_from_env_file(env_file)
    return OpenAICompatibleClient(provider)

def request_pack(prompt: str, observable: dict[str, Any], prompt_meta: dict[str, Any], *, model: str, stage: str, condition: str | None, config: dict[str, Any]) -> dict[str, Any]:
    request_payload = {'model': model, 'messages': [{'role': 'user', 'content': prompt}], 'temperature': INFERENCE['temperature'], 'stream': INFERENCE['stream'], 'max_tokens': INFERENCE['max_tokens'], 'reasoning_effort': INFERENCE['reasoning_effort']}
    if set(request_payload) != set(REQUEST_KEYS):
        raise ValueError('request payload keys drifted from the S33/S34 request contract')
    request_hash = sha256_json(request_payload)
    identity = complete_request_identity(request_payload, stage=stage)
    shared_id = complete_request_id(identity)
    return {'prompt': prompt, 'observable': observable, 'prompt_meta': prompt_meta, 'request_payload': request_payload, 'request_hash': request_hash, 'complete_request_identity': identity, 'complete_request_id': shared_id, 'binding': {'method': METHOD, 'stage': stage, 'condition': condition, 'prompt_file_sha256': prompt_meta['prompt_file_sha256'], 'rendered_prompt_sha256': prompt_meta['rendered_prompt_sha256'], 'input_sha256': prompt_meta['input_sha256'], 'request_hash': request_hash, 'config_hash': config['config_hash'], 'inference': dict(INFERENCE)}}

def need_checkpoint_path(output_dir: Path, session_id: str, turn_position: int) -> Path:
    return output_dir / 'checkpoints' / 'need' / f'{_safe_name(session_id)}__t{int(turn_position):02d}.json'

def stop_checkpoint_path(output_dir: Path, condition: str, target_id: str) -> Path:
    return output_dir / 'checkpoints' / 'stop' / condition / f'{_safe_name(target_id)}.json'

def _read_checkpoint(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding='utf-8'))

def _checkpoint_reusable(old: dict[str, Any], binding: dict[str, Any]) -> tuple[bool, str | None]:
    stored = old.get('cache_binding')
    if not isinstance(stored, dict) or not stored:
        return (False, 'missing_cache_binding')
    if old.get('method') not in {None, METHOD}:
        return (False, 'method_mismatch')
    for key, value in binding.items():
        if key in BINDING_KEYS_NOT_IN_MODEL:
            continue
        if stored.get(key) != value:
            return (False, f'binding_mismatch:{key}')
    return (True, None)

def _transport_success(checkpoint: dict[str, Any]) -> bool:
    transport = checkpoint.get('transport') or {}
    if 'success' in transport:
        return bool(transport.get('success'))
    return False

def first_legal_attempt(checkpoint: dict[str, Any] | None) -> dict[str, Any] | None:
    if not checkpoint:
        return None
    for attempt in checkpoint.get('attempts') or []:
        parsed = attempt.get('parsed') or {}
        transport = attempt.get('transport') or {}
        if transport.get('success') and parsed.get('parse_success') and attempt.get('raw_response'):
            return attempt
    parsed = checkpoint.get('parsed') or {}
    if _transport_success(checkpoint) and parsed.get('parse_success') and checkpoint.get('raw_response'):
        return {'raw_response': checkpoint.get('raw_response'), 'parsed': parsed, 'transport': checkpoint.get('transport') or {}}
    return None

def classify_error(target_id: str, checkpoint: dict[str, Any] | None) -> dict[str, Any] | None:
    if checkpoint is None:
        return {'target_id': target_id, 'error_class': 'missing_checkpoint', 'errors': ['incomplete_generate'], 'parse_success': False}
    status = checkpoint.get('status')
    if status in {'need_update_failed', 'blocked_by_prior_need_failure', 'observation_unavailable', 'request_build_error'}:
        return {'target_id': target_id, 'error_class': status, 'errors': checkpoint.get('errors') or [status], 'parse_success': False}
    if first_legal_attempt(checkpoint) is not None:
        return None
    parsed = checkpoint.get('parsed') or {}
    if not _transport_success(checkpoint):
        transport = checkpoint.get('transport') or {}
        return {'target_id': target_id, 'error_class': 'transport_failure', 'errors': [str(transport.get('error_type') or transport.get('error_message') or 'transport_failure')], 'parse_success': False}
    return {'target_id': target_id, 'error_class': 'parse_failure', 'errors': parsed.get('errors') or ['parse_failure'], 'parse_success': False}

def _call_model(client: OpenAICompatibleClient, prompt: str) -> dict[str, Any]:
    result = client.chat(prompt, max_tokens=int(INFERENCE['max_tokens']), timeout=int(INFERENCE['timeout_seconds']), max_retries=int(INFERENCE['max_retries']), stream=bool(INFERENCE['stream']), reasoning_effort=str(INFERENCE['reasoning_effort']))
    transport = {key: value for key, value in result.items() if key != 'raw_response'}
    return {'transport': transport, 'raw_response': str(result.get('raw_response') or ''), 'success': bool(result.get('success'))}

def _append_attempt(old: dict[str, Any] | None, attempt: dict[str, Any]) -> list[dict[str, Any]]:
    attempts = list((old or {}).get('attempts') or [])
    attempts.append(attempt)
    return attempts

def write_prompt(output_dir: Path, kind: str, name: str, prompt: str) -> None:
    path = output_dir / 'prompts' / kind / f'{_safe_name(name)}.txt'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(prompt, encoding='utf-8')

def need_success(checkpoint: dict[str, Any] | None) -> bool:
    return bool(checkpoint and first_legal_attempt(checkpoint) is not None)

def load_need_output(output_dir: Path, session_id: str, turn_position: int) -> dict[str, Any] | None:
    checkpoint = _read_checkpoint(need_checkpoint_path(output_dir, session_id, turn_position))
    legal = first_legal_attempt(checkpoint) if checkpoint else None
    if not legal:
        return None
    return (legal.get('parsed') or {}).get('output')

def generate_need_turn(row: dict[str, Any], previous: dict[str, Any] | None, *, output_dir: Path, config: dict[str, Any], model: str, client: OpenAICompatibleClient | None, retry_failed: bool) -> dict[str, Any]:
    session_id = str(row['session_id'])
    turn_position = int(row['turn_position'])
    path = need_checkpoint_path(output_dir, session_id, turn_position)
    registry = build_registry(row)
    observable = need_observable(row, previous, registry)
    prompt, meta = build_need_prompt(observable)
    pack = request_pack(prompt, observable, meta, model=model, stage='need_update', condition=None, config=config)
    old = _read_checkpoint(path)
    if old is not None and (not old.get('cache_binding')) and (old.get('status') in {'blocked_by_prior_need_failure', 'need_update_failed'}):
        old = None
    if old is not None:
        reusable, reason = _checkpoint_reusable(old, pack['binding'])
        if not reusable:
            raise CacheSourceMismatchError(f'need checkpoint mismatch {session_id} t{turn_position}: {reason}')
        if need_success(old):
            return old
        classified = classify_error(f'need::{session_id}::{turn_position}', old)
        if classified and classified['error_class'] in {'parse_failure', 'transport_failure'} and (not retry_failed):
            return old
    if client is None:
        raise RuntimeError('API client is required to generate a missing need record')
    result = _call_model(client, pack['prompt'])
    parsed = {'parse_success': False, 'errors': ['skipped_parse_after_transport_failure'], 'output': None}
    if result['success']:
        parsed = parse_need_record(result['raw_response'], allowed_evidence_ids=registry.allowed_ids(max_turn_position=turn_position, scope='need'))
    attempt = {'attempt_index': len((old or {}).get('attempts') or []) + 1, 'raw_response': result['raw_response'], 'transport': result['transport'], 'parsed': parsed}
    attempts = _append_attempt(old, attempt)
    legal = first_legal_attempt({'attempts': attempts, 'parsed': parsed, 'transport': result['transport'], 'raw_response': result['raw_response']})
    chosen = legal or attempt
    checkpoint = {'method': METHOD, 'stage': 'need_update', 'session_id': session_id, 'turn_position': turn_position, 'target_id': sample_id(row), 'status': 'success' if legal else 'parse_failure' if result['success'] else 'transport_failure', 'cache_binding': pack['binding'], 'prompt_meta': pack['prompt_meta'], 'observable_input': pack['observable'], 'request_payload': pack['request_payload'], 'request_hash': pack['request_hash'], 'allowed_evidence_ids': sorted(registry.allowed_ids(max_turn_position=turn_position, scope='need')), 'evidence_catalog': registry.records(), 'attempts': attempts, 'raw_response': chosen.get('raw_response'), 'transport': chosen.get('transport'), 'parsed': chosen.get('parsed'), 'previous_need_state_was_null': previous is None, 'stop_does_not_write_this_record': True, 'api_called': True}
    _atomic_json(path, checkpoint)
    write_prompt(output_dir, 'need', f'{session_id}__t{turn_position:02d}', pack['prompt'])
    return checkpoint

def write_need_blocked(row: dict[str, Any], *, output_dir: Path, error_class: str, errors: list[str], previous_not_reused: bool) -> dict[str, Any]:
    path = need_checkpoint_path(output_dir, str(row['session_id']), int(row['turn_position']))
    checkpoint = {'method': METHOD, 'stage': 'need_update', 'session_id': str(row['session_id']), 'turn_position': int(row['turn_position']), 'target_id': sample_id(row), 'status': error_class, 'errors': errors, 'parse_success': False, 'parsed': {'parse_success': False, 'output': None, 'errors': errors}, 'previous_need_state_not_silently_reused': previous_not_reused, 'api_called': False, 'attempts': []}
    _atomic_json(path, checkpoint)
    return checkpoint

def generate_stop_turn(row: dict[str, Any], condition: str, need_record: dict[str, Any] | None, *, output_dir: Path, config: dict[str, Any], model: str, client: OpenAICompatibleClient | None, retry_failed: bool, status: str | None=None, errors: list[str] | None=None, share_index: StopShareIndex | None=None) -> dict[str, Any]:
    target_id = sample_id(row)
    path = stop_checkpoint_path(output_dir, condition, target_id)
    if status is not None:
        existing = _read_checkpoint(path)
        if first_legal_attempt(existing) is not None:
            return existing
        checkpoint = {'method': METHOD, 'stage': 'stop_decision', 'condition': condition, 'target_id': target_id, 'session_id': str(row['session_id']), 'turn_position': int(row['turn_position']), 'status': status, 'errors': errors or [status], 'parse_success': False, 'predicted_stop': None, 'decision': None, 'current_need_state': None if condition == 'direct' else need_record, 'api_called': False, 'attempts': [], 'stop_does_not_write_need_state': True}
        _atomic_json(path, checkpoint)
        return checkpoint
    mask = condition == 'dynamic_masked'
    current_need = None if condition == 'direct' else need_record
    try:
        registry = build_registry(row)
        observable = stop_observable(row, current_need, mask_unclicked=mask, registry=registry)
        prompt, meta = build_stop_prompt(observable)
    except MissingClickObservation:
        return generate_stop_turn(row, condition, need_record, output_dir=output_dir, config=config, model=model, client=None, retry_failed=retry_failed, status='observation_unavailable', errors=['current click observation unavailable; refusing to encode as empty list'], share_index=share_index)
    pack = request_pack(prompt, observable, meta, model=model, stage='stop_decision', condition=condition, config=config)
    old = _read_checkpoint(path)
    if old is not None and (not old.get('cache_binding')) and (old.get('status') in {'need_update_failed', 'blocked_by_prior_need_failure', 'observation_unavailable', 'request_build_error'}):
        old = None
    if old is not None:
        reusable, reason = _checkpoint_reusable(old, pack['binding'])
        if not reusable:
            raise CacheSourceMismatchError(f'stop checkpoint mismatch {condition} {target_id}: {reason}')
        if first_legal_attempt(old) is not None:
            return old
        classified = classify_error(target_id, old)
        if classified and classified['error_class'] in {'parse_failure', 'transport_failure'} and (not retry_failed):
            return old
    shared = _reuse_shared_stop_if_available(pack, row, condition, current_need, registry=registry, mask=mask, path=path, share_index=share_index, output_dir=output_dir)
    if shared is not None:
        return shared
    if client is None:
        raise RuntimeError(f'API client is required to generate stop {condition} {target_id}')
    result = _call_model(client, pack['prompt'])
    scope = 'stop_masked' if mask else 'stop_full'
    parsed = {'parse_success': False, 'errors': ['skipped_parse_after_transport_failure'], 'output': None, 'predicted_stop': None}
    if result['success']:
        parsed = parse_stop_decision(result['raw_response'], allowed_evidence_ids=registry.allowed_ids(max_turn_position=int(row['turn_position']), scope=scope))
    attempt = {'attempt_index': len((old or {}).get('attempts') or []) + 1, 'raw_response': result['raw_response'], 'transport': result['transport'], 'parsed': parsed}
    attempts = _append_attempt(old, attempt)
    legal = first_legal_attempt({'attempts': attempts, 'parsed': parsed, 'transport': result['transport'], 'raw_response': result['raw_response']})
    chosen = legal or attempt
    chosen_parsed = chosen.get('parsed') or parsed
    checkpoint = {'method': METHOD, 'stage': 'stop_decision', 'condition': condition, 'condition_label': CONDITION_LABELS[condition], 'target_id': target_id, 'session_id': str(row['session_id']), 'turn_position': int(row['turn_position']), 'status': 'success' if legal else 'parse_failure' if result['success'] else 'transport_failure', 'cache_binding': pack['binding'], 'prompt_meta': pack['prompt_meta'], 'observable_input': pack['observable'], 'request_payload': pack['request_payload'], 'request_hash': pack['request_hash'], 'complete_request_id': pack['complete_request_id'], 'complete_request_identity': pack['complete_request_identity'], 'original_request_hash_not_rewritten': True, 'allowed_evidence_ids': sorted(registry.allowed_ids(max_turn_position=int(row['turn_position']), scope=scope)), 'current_need_state': current_need, 'need_record_source_turn': None if condition == 'direct' else 1 if condition == 'fixed' else int(row['turn_position']), 'attempts': attempts, 'raw_response': chosen.get('raw_response'), 'transport': chosen.get('transport'), 'parsed': chosen_parsed, 'decision': chosen_parsed.get('decision'), 'predicted_stop': chosen_parsed.get('predicted_stop'), 'parse_success': bool(chosen_parsed.get('parse_success')), 'stop_does_not_write_need_state': True, 'api_called': True}
    _atomic_json(path, checkpoint)
    write_prompt(output_dir, f'stop_{condition}', target_id, pack['prompt'])
    if share_index is not None:
        share_index.register(checkpoint, path)
    return checkpoint

def _reuse_shared_stop_if_available(pack: Mapping[str, Any], row: Mapping[str, Any], condition: str, current_need: dict[str, Any] | None, *, registry: Any, mask: bool, path: Path, share_index: StopShareIndex | None, output_dir: Path) -> dict[str, Any] | None:
    request_id = pack.get('complete_request_id')
    if not request_id or share_index is None:
        return None
    try:
        rel = str(path.resolve().relative_to(ROOT.resolve())).replace('\\', '/')
    except ValueError:
        rel = str(path).replace('\\', '/')
    found = share_index.find(str(request_id), exclude_path=rel)
    chosen = select_primary_candidate(found)
    if not chosen:
        return None
    source_path = ROOT / str(chosen['path'])
    if not source_path.is_file():
        source_path = Path(str(chosen['path']))
    source = _read_checkpoint(source_path)
    scope = 'stop_masked' if mask else 'stop_full'
    allowed = registry.allowed_ids(max_turn_position=int(row['turn_position']), scope=scope)
    legal = revalidate_legal_stop(source, allowed_evidence_ids=allowed)
    if not legal:
        return None
    parsed = legal['parsed']
    checkpoint = {'method': METHOD, 'stage': 'stop_decision', 'condition': condition, 'condition_label': CONDITION_LABELS[condition], 'target_id': sample_id(row), 'session_id': str(row['session_id']), 'turn_position': int(row['turn_position']), 'status': 'success', 'cache_binding': pack['binding'], 'prompt_meta': pack['prompt_meta'], 'observable_input': pack['observable'], 'request_payload': pack['request_payload'], 'request_hash': pack['request_hash'], 'complete_request_id': pack['complete_request_id'], 'complete_request_identity': pack['complete_request_identity'], 'original_request_hash_not_rewritten': True, 'allowed_evidence_ids': sorted(allowed), 'current_need_state': current_need, 'need_record_source_turn': None if condition == 'direct' else 1 if condition == 'fixed' else int(row['turn_position']), 'attempts': [{'attempt_index': 1, 'raw_response': legal['raw_response'], 'transport': legal.get('transport') or {}, 'parsed': parsed, 'reused_shared_stop_response': True}], 'raw_response': legal['raw_response'], 'transport': legal.get('transport') or {}, 'parsed': parsed, 'decision': parsed.get('decision'), 'predicted_stop': parsed.get('predicted_stop'), 'parse_success': True, 'stop_does_not_write_need_state': True, 'api_called': False, 'reused_shared_stop_response': True, 'reused_from': {'condition': chosen.get('condition'), 'target_id': chosen.get('target_id'), 'path': chosen.get('path'), 'complete_request_id': request_id, 'original_request_hash': pack['request_hash'], 'selection_rule': chosen.get('selection_rule')}}
    _atomic_json(path, checkpoint)
    write_prompt(output_dir, f'stop_{condition}', sample_id(row), pack['prompt'])
    share_index.register(checkpoint, path)
    return checkpoint

def process_session(session_rows: list[dict[str, Any]], *, output_dir: Path, config: dict[str, Any], model: str, client: OpenAICompatibleClient | None, retry_failed: bool, share_index: StopShareIndex | None=None, conditions: Sequence[str] | None=None) -> dict[str, Any]:
    active_conditions = tuple(CONDITIONS if conditions is None else conditions)
    unknown = [name for name in active_conditions if name not in CONDITIONS]
    if unknown:
        raise ValueError(f'unknown stop conditions: {unknown}')
    session_id = str(session_rows[0]['session_id'])
    previous: dict[str, Any] | None = None
    blocked = False
    need_states: list[dict[str, Any] | None] = []
    api_called = 0
    for row in session_rows:
        if blocked:
            write_need_blocked(row, output_dir=output_dir, error_class='blocked_by_prior_need_failure', errors=['prior need update did not succeed; refusing to reuse the last successful record as if it were updated'], previous_not_reused=True)
            need_states.append(None)
            continue
        need_ckpt = generate_need_turn(row, previous, output_dir=output_dir, config=config, model=model, client=client, retry_failed=retry_failed)
        if need_ckpt.get('api_called'):
            api_called += 1
        if need_success(need_ckpt):
            output = first_legal_attempt(need_ckpt)['parsed']['output']
            previous = output
            need_states.append(output)
        else:
            blocked = True
            need_states.append(None)
    first_need = need_states[0] if need_states else None
    stopped_conditions: set[str] = set()
    arbiter = AntiEarlyStopArbiter()
    n_overturned = 0
    if share_index is None:
        share_index = StopShareIndex(output_dir, root=ROOT)
        share_index.load()
    for index, row in enumerate(session_rows):
        try:
            current_clicks, historical_clicks_count = observed_click_inputs(row)
        except ClickObservationUnavailable:
            current_clicks = None
            historical_clicks_count = 0
        dynamic_need = need_states[index]
        for condition in active_conditions:
            if condition in stopped_conditions:
                continue
            if condition == 'direct':
                checkpoint = generate_stop_turn(row, condition, None, output_dir=output_dir, config=config, model=model, client=client, retry_failed=retry_failed, share_index=share_index)
            else:
                required = first_need if condition == 'fixed' else dynamic_need
                if required is None:
                    need_ckpt = _read_checkpoint(need_checkpoint_path(output_dir, str(row['session_id']), 1 if condition == 'fixed' else int(row['turn_position'])))
                    error_class = str((need_ckpt or {}).get('status') or 'need_update_failed')
                    if error_class not in {'need_update_failed', 'blocked_by_prior_need_failure', 'parse_failure', 'transport_failure'}:
                        error_class = 'need_update_failed'
                    if error_class in {'parse_failure', 'transport_failure'}:
                        error_class = 'need_update_failed'
                    checkpoint = generate_stop_turn(row, condition, None, output_dir=output_dir, config=config, model=model, client=None, retry_failed=retry_failed, status=error_class, errors=[error_class], share_index=share_index)
                else:
                    checkpoint = generate_stop_turn(row, condition, required, output_dir=output_dir, config=config, model=model, client=client, retry_failed=retry_failed, share_index=share_index)
            llm_decision = checkpoint.get('decision') if checkpoint.get('parse_success') else None
            gate = continuation_after_llm(llm_decision if isinstance(llm_decision, str) else None, current_clicks, historical_clicks_count, int(row['turn_position']), arbiter)
            checkpoint['arbiter'] = gate
            checkpoint['generator_loop_not_modified'] = False
            _atomic_json(stop_checkpoint_path(output_dir, condition, sample_id(row)), checkpoint)
            if gate['overturned']:
                n_overturned += 1
                print(f"overturn {sample_id(row)} {condition}: {gate['reason']}", flush=True)
            if gate['break_session']:
                stopped_conditions.add(condition)
    return {'session_id': session_id, 'conditions': list(active_conditions), 'api_called': api_called, 'generator_loop_not_modified': False, 'arbiter_gates_break': True, 'break_only_when_final_decision_is_stop': True, 'n_overturned': n_overturned}

def collect_stop_records(output_dir: Path, rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_condition: dict[str, list[dict[str, Any]]] = {name: [] for name in CONDITIONS}
    for condition in CONDITIONS:
        for row in rows:
            target_id = sample_id(row)
            checkpoint = _read_checkpoint(stop_checkpoint_path(output_dir, condition, target_id))
            classified = classify_error(target_id, checkpoint)
            parsed = (checkpoint or {}).get('parsed') or {}
            legal = first_legal_attempt(checkpoint) if checkpoint else None
            success = legal is not None
            output = (legal or {}).get('parsed', {}).get('output') if success else None
            by_condition[condition].append({'method': METHOD, 'condition': condition, 'condition_label': CONDITION_LABELS[condition], 'target_id': target_id, 'session_id': str(row['session_id']), 'turn_position': int(row['turn_position']), 'parse_success': success, 'predicted_stop': (legal or {}).get('parsed', {}).get('predicted_stop') if success else None, 'decision': (legal or {}).get('parsed', {}).get('decision') if success else None, 'true_stop': int(row['stop_label']), 'error_class': None if success else (classified or {}).get('error_class'), 'errors': [] if success else (classified or {}).get('errors') or parsed.get('errors') or ['incomplete'], 'quality_flags': ((legal or {}).get('parsed') or parsed).get('quality_flags') or [], 'reason': (output or {}).get('reason') if output else None, 'evidence_ids': (output or {}).get('evidence_ids') if output else None, 'current_need_state': (checkpoint or {}).get('current_need_state'), 'n_attempts': len((checkpoint or {}).get('attempts') or []), 'usage': ((legal or checkpoint or {}).get('transport') or {}).get('usage') or {}, 'request_hash': (checkpoint or {}).get('request_hash'), 'complete_request_id': (checkpoint or {}).get('complete_request_id') or id_from_checkpoint(checkpoint)})
    return by_condition

def collect_need_records(output_dir: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records = []
    for row in rows:
        checkpoint = _read_checkpoint(need_checkpoint_path(output_dir, str(row['session_id']), int(row['turn_position'])))
        legal = first_legal_attempt(checkpoint) if checkpoint else None
        output = (legal or {}).get('parsed', {}).get('output') if legal else None
        records.append({'session_id': str(row['session_id']), 'turn_position': int(row['turn_position']), 'target_id': sample_id(row), 'parse_success': legal is not None, 'status': (checkpoint or {}).get('status'), 'output': output, 'quality_flags': ((legal or {}).get('parsed') or {}).get('quality_flags') or [], 'previous_need_state_was_null': (checkpoint or {}).get('previous_need_state_was_null'), 'api_called': (checkpoint or {}).get('api_called')})
    return records

def write_run_artifacts(output_dir: Path, analysis_dir: Path, rows: list[dict[str, Any]], *, config: dict[str, Any], target_set: str, api_called: bool, include_bootstrap: bool=True) -> dict[str, Any]:
    by_condition = collect_stop_records(output_dir, rows)
    need_records = collect_need_records(output_dir, rows)
    for condition, records in by_condition.items():
        write_jsonl(output_dir / f'predictions_{condition}.jsonl', records)
    write_jsonl(output_dir / 'need_records.jsonl', need_records)
    metrics = evaluate_run(by_condition, rows, include_bootstrap=include_bootstrap)
    write_json(output_dir / 'metrics.json', metrics)
    review = review_need_quality(need_records, by_condition, rows)
    write_json(output_dir / 'need_quality_review.json', review)
    coverage = {name: metrics['conditions'][name]['coverage'] for name in CONDITIONS}
    summary = {'method': METHOD, 'target_set': target_set, 'n_sessions': len({row['session_id'] for row in rows}), 'n_targets': len(rows), 'api_called': api_called, 'coverage': coverage, 'call_volume': call_volume_estimate(len({row['session_id'] for row in rows}), len(rows)), 'not_oof': True, 'heldout_not_run': True, 'does_not_replace_default_stop_method': True}
    write_json(output_dir / 'run_summary.json', summary)
    analysis_dir.mkdir(parents=True, exist_ok=True)
    write_json(analysis_dir / 'metrics.json', metrics)
    write_json(analysis_dir / 'need_quality_review.json', review)
    write_json(analysis_dir / 'run_summary.json', summary)
    write_jsonl(analysis_dir / 'need_records.jsonl', need_records)
    for condition, records in by_condition.items():
        write_jsonl(analysis_dir / f'predictions_{condition}.jsonl', records)
    return summary

def check_targets(*, output_dir: Path=DEFAULT_OUTPUT, analysis_dir: Path=DEFAULT_ANALYSIS, target_set: str='reading8', split_name: str='development', env_file: Path=DEFAULT_ENV_FILE) -> dict[str, Any]:
    assert_not_protected_output(output_dir)
    config = load_method_config(env_file=env_file)
    rows_all = load_qge2_rows()
    split = load_qge2_split()
    audit = split_audit(rows_all, split)
    selected = select_rows(rows_all, split, split_name=split_name, target_set=target_set)
    if target_set == 'reading8':
        verify_pilot_in_development(split, load_pilot_session_ids())
    inventories = target_inventory(selected)
    leaks: list[str] = []
    audits = []
    grouped = group_sessions(selected)
    for sid in session_order(selected):
        previous = None
        for index, row in enumerate(grouped[sid]):
            registry = build_registry(row)
            need_obs = need_observable(row, previous, registry)
            prompt, _ = build_need_prompt(need_obs)
            if int(row['turn_position']) == 1 and need_obs['previous_need_state'] is not None:
                leaks.append(f'{sample_id(row)} first-turn previous_need_state is not null')
            for condition in CONDITIONS:
                need_state = None if condition == 'direct' else need_obs['previous_need_state'] if False else {'session_need': 'placeholder', 'current_focus': 'placeholder', 'expected_answer': 'placeholder', 'uncertain_points': [], 'updates': []}
                if condition == 'direct':
                    need_state = None
                elif condition == 'fixed' and index > 0:
                    need_state = {'session_need': 'frozen first-turn placeholder', 'current_focus': 'frozen', 'expected_answer': 'frozen', 'uncertain_points': [], 'updates': [{'change': 'init', 'evidence_ids': []}]}
                stop_obs = stop_observable(row, need_state, mask_unclicked=condition == 'dynamic_masked', registry=build_registry(row))
                stop_prompt, _ = build_stop_prompt(stop_obs)
                if condition == 'direct' and stop_obs['current_need_state'] is not None:
                    leaks.append(f'{sample_id(row)} Direct current_need_state is not null')
                if 'stop_label' in stop_prompt or 'future_query' in stop_prompt:
                    leaks.append(sample_id(row))
            previous = {'session_need': 'updated placeholder', 'current_focus': 'updated', 'expected_answer': 'updated', 'uncertain_points': [], 'updates': []}
            audits.append({'target_id': sample_id(row), 'session_id': sid, 'turn_position': row['turn_position'], 'n_serp': len(row['serp_results']), 'padded_to_10': False, 'need_history_turns': len(need_obs['query_click_history']['turns'])})
    full_dev = split_audit(rows_all, split)
    estimate_dev = call_volume_estimate(audit['n_development_sessions'], audit['n_development_turns'])
    estimate_pilot = call_volume_estimate(len(set(PILOT_SESSION_IDS)), len(selected) if target_set == 'reading8' else 24)
    output_dir.mkdir(parents=True, exist_ok=True)
    analysis_dir.mkdir(parents=True, exist_ok=True)
    summary = {'method': METHOD, 'stage': 'check', 'api_called': False, 'split_audit': full_dev, 'prompt_contract': config['prompt_contract'], 'pilot_session_ids': list(load_pilot_session_ids()), 'target_set': target_set, 'inventory': inventories, 'n_audited': len(audits), 'leak_problems': leaks, 'safe_to_generate': not leaks, 'call_volume_pilot': estimate_pilot, 'call_volume_full_development': estimate_dev, 'heldout_not_run': True, 'config_hash': config['config_hash'], 'implementation_hashes': implementation_hashes()}
    write_json(output_dir / 'check_summary.json', summary)
    write_json(output_dir / 'config_snapshot.json', {**config, 'implementation_hashes': implementation_hashes()})
    write_json(analysis_dir / 'check_summary.json', summary)
    write_json(analysis_dir / 'split_audit.json', full_dev)
    write_json(analysis_dir / 'prompt_contract.json', config['prompt_contract'])
    write_json(analysis_dir / 'call_volume_estimate.json', {'pilot_reading8': estimate_pilot, 'full_development_166': estimate_dev, 'heldout_not_estimated_for_execution': True})
    return summary

def generate_targets(*, output_dir: Path=DEFAULT_OUTPUT, analysis_dir: Path=DEFAULT_ANALYSIS, target_set: str='reading8', split_name: str='development', env_file: Path | None=None, retry_failed: bool=False, client: OpenAICompatibleClient | None=None, dry_run: bool=False) -> dict[str, Any]:
    assert_not_protected_output(output_dir)
    env_path = env_file or DEFAULT_ENV_FILE
    config = load_method_config(env_file=env_path)
    check = check_targets(output_dir=output_dir, analysis_dir=analysis_dir, target_set=target_set, split_name=split_name, env_file=env_path)
    if not check['safe_to_generate']:
        raise ValueError(f"refusing to call API because check found leakage: {check['leak_problems']}")
    rows = select_rows(load_qge2_rows(), load_qge2_split(), split_name=split_name, target_set=target_set)
    grouped = group_sessions(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    if dry_run:
        model = 'dry_run'
        active_client = None
    else:
        active_client = client or _provider(env_path)
        model = active_client.config.model
    write_json(output_dir / 'config_snapshot.json', {**config, 'implementation_hashes': implementation_hashes(), 'provider': None if dry_run else active_client.config.public_metadata(), 'model': model, 'api_called': False, 'target_set': target_set, 'n_targets': len(rows), 'retry_failed': retry_failed, 'dry_run': dry_run})
    if dry_run:
        for sid in session_order(rows):
            previous = None
            for index, row in enumerate(grouped[sid]):
                registry = build_registry(row)
                need_obs = need_observable(row, previous, registry)
                prompt, meta = build_need_prompt(need_obs)
                write_prompt(output_dir, 'need_dry_run', f"{sid}__t{int(row['turn_position']):02d}", prompt)
                first_placeholder = {'session_need': 'dry-run first-turn need', 'current_focus': 'dry-run', 'expected_answer': 'dry-run', 'uncertain_points': [], 'updates': []}
                dynamic_placeholder = {'session_need': f"dry-run turn {row['turn_position']}", 'current_focus': 'dry-run', 'expected_answer': 'dry-run', 'uncertain_points': [], 'updates': []}
                for condition in CONDITIONS:
                    need_state = None if condition == 'direct' else first_placeholder if condition == 'fixed' else dynamic_placeholder
                    stop_obs = stop_observable(row, need_state, mask_unclicked=condition == 'dynamic_masked', registry=build_registry(row))
                    stop_prompt, _ = build_stop_prompt(stop_obs)
                    write_prompt(output_dir, f'stop_{condition}_dry_run', sample_id(row), stop_prompt)
                previous = dynamic_placeholder
        summary = {'method': METHOD, 'stage': 'dry_run', 'api_called': False, 'n_targets': len(rows), 'target_set': target_set}
        write_json(output_dir / 'run_summary.json', summary)
        return summary
    api_called = False
    share_index = StopShareIndex(output_dir, root=ROOT)
    share_index.load()
    for sid in session_order(rows):
        process_session(grouped[sid], output_dir=output_dir, config=config, model=model, client=active_client, retry_failed=retry_failed, share_index=share_index)
        api_called = True
        write_run_artifacts(output_dir, analysis_dir, rows, config=config, target_set=target_set, api_called=True, include_bootstrap=False)
    summary = write_run_artifacts(output_dir, analysis_dir, rows, config=config, target_set=target_set, api_called=api_called, include_bootstrap=True)
    snapshot = json.loads((output_dir / 'config_snapshot.json').read_text(encoding='utf-8'))
    snapshot['api_called'] = api_called
    snapshot['provider'] = active_client.config.public_metadata()
    write_json(output_dir / 'config_snapshot.json', snapshot)
    return summary
