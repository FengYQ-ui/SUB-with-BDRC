from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""TianGong 155 Dual-Path OR stop-stage run (frozen exploratory method).

Reads official Dynamic need checkpoints only. Does not call need update.
Does not write into official Dynamic directories. Does not replace Dynamic.
Stored decisions are raw. Failures are not filled as CONTINUE.
"""
import argparse
import json
import os
import re
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
ROOT = __import__('project_paths').ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from utils.api_client import OpenAICompatibleClient, ProviderConfig
from utils.env_provider import read_env_file
from utils.hashing import sha256_file, sha256_json
from utils.io import write_json, write_jsonl
from data.adapter import sample_id
from simulation.stop.dynamic_external import collect_dynamic_records, load_tiangong_from_list, project_rows
from simulation.stop.encoding import build_registry, public_need_record, stop_observable
from simulation.stop.evaluate import condition_metrics
from simulation.stop.prompt_builder import build_stop_prompt
from simulation.stop.runner import DEFAULT_ENV_FILE, INFERENCE, METHOD, _atomic_json, _call_model, _checkpoint_reusable, _read_checkpoint, first_legal_attempt, need_checkpoint_path, request_pack, stop_checkpoint_path
from simulation.support.stop_processing.parser import parse_json_object
PILOT = ROOT / 'outputs' / 'stop_need_tracking' / 'dynamic_tiangong_pilot20_v1'
REST = ROOT / 'outputs' / 'stop_need_tracking' / 'dynamic_tiangong_main155_excluding_pilot20_v1'
PILOT_LIST = ROOT / 'analysis' / 'mg_m_s4_depth_transfer_pilot_v1' / 'sampling' / 'tiangong_selected_sessions.json'
REST_LIST = ROOT / 'analysis' / 'stop_need_tracking' / 'dynamic_tiangong_main155_excluding_pilot20_v1' / 'session_list.json'
STOP_PROMPT = ROOT / 'prompt/stop/dual_path_stop_v1.txt'
FREEZE = ROOT / 'experiments' / 'stop_need_tracking' / 'dual_path_or_frozen_v1'
OUTPUT = ROOT / 'outputs' / 'stop_need_tracking' / 'run_english_tiangong'
ANALYSIS = ROOT / 'analysis' / 'stop_need_tracking' / 'run_english_tiangong'
OFFICIAL_DIRS = (PILOT, REST)
CONDITION = 'dual_dynamic'
EXPECTED_MODEL = 'gpt-5.6-sol'
EXPECTED_HOST = 'aiapi.world'
EXPECTED_PROMPT_SHA = 'b7cac9030d43fbf16e847de5febff69ab3ef972f2491404f77ab86ccf95ad20e'
WORKERS = 4
LABELS = {'likely', 'unlikely', 'uncertain'}
DUAL_KEYS = ('information_based_stop', 'information_evidence_ids', 'information_reason', 'low_return_based_stop', 'low_return_evidence_ids', 'low_return_reason')
SEMANTIC_BANS = ('patience', 'remaining time', 'every query', 'all possible queries', 'automatically sufficient', 'automatically enough', 'the click proves', 'title is enough', 'page says', 'the full article')
BLOCK_MARKERS = ('insufficient_user_quota', '额度不足', 'model_not_found', 'No available channel', 'HTTP Error 401', 'HTTP Error 402', 'HTTP Error 403', 'HTTP Error 429')
RUN = {'model': '', 'host': ''}
_INDEX_LOCK = threading.Lock()
_EVAL_LOCK = threading.Lock()
_INFLIGHT: dict[str, threading.Event] = {}

def dual_sentence_count(text: Any) -> int:
    """Count sentences without treating decimals or dotted identifiers as boundaries."""
    value = str(text or '').strip()
    if not value:
        return 0
    masked = re.sub('\\d+\\.\\d+', lambda match: match.group(0).replace('.', '\x00'), value)
    masked = re.sub('(?<=[A-Za-z0-9])\\.(?=[A-Za-z])', '\x00', masked)
    parts = re.split('[.!?。！？]+', masked)
    return len([part for part in parts if part.strip()])

def programmatic_or(information: str, low_return: str) -> str:
    if information == 'likely' or low_return == 'likely':
        return 'STOP'
    return 'CONTINUE'

def observable_evidence_ids(observable: dict[str, Any]) -> set[str]:
    copied = {key: value for key, value in observable.items() if key != 'current_need_state'}
    return set(re.findall('obs:[A-Za-z0-9_.:-]+', json.dumps(copied, ensure_ascii=False)))

def parse_dual(raw_text: str, allowed_ids: set[str]) -> dict[str, Any]:
    payload, repaired = parse_json_object(raw_text)
    errors: list[str] = []
    if payload is None:
        return {'parse_success': False, 'errors': ['root:not_json_object'], 'output': None, 'predicted_stop': None, 'decision': None}
    extra = sorted(set(payload) - set(DUAL_KEYS))
    missing = [key for key in DUAL_KEYS if key not in payload]
    if extra:
        errors.append(f'unexpected_fields:{extra}')
    if missing:
        errors.append(f'missing_fields:{missing}')
    output: dict[str, Any] = {}
    for label_key, evidence_key, reason_key in (('information_based_stop', 'information_evidence_ids', 'information_reason'), ('low_return_based_stop', 'low_return_evidence_ids', 'low_return_reason')):
        label = payload.get(label_key)
        if label not in LABELS:
            errors.append(f'{label_key}:invalid')
        reason = payload.get(reason_key)
        if not isinstance(reason, str) or dual_sentence_count(reason) != 1 or len(reason.split()) > 25:
            errors.append(f'{reason_key}:not_one_sentence_of_at_most_25_words')
        evidence = payload.get(evidence_key)
        if not isinstance(evidence, list) or any((not isinstance(item, str) for item in evidence)):
            errors.append(f'{evidence_key}:not_string_list')
            evidence = []
        if label in {'likely', 'unlikely'} and (not evidence):
            errors.append(f'{evidence_key}:required_for_definite_label')
        unknown = sorted(set(evidence) - allowed_ids)
        if unknown:
            errors.append(f'{evidence_key}:not_observable:{unknown}')
        lowered = str(reason or '').lower()
        if any((term in lowered for term in SEMANTIC_BANS)):
            errors.append(f'{reason_key}:semantic_ban')
        output[label_key] = label
        output[evidence_key] = evidence
        output[reason_key] = reason
    success = not errors and all((output.get(key) in LABELS for key in ('information_based_stop', 'low_return_based_stop')))
    decision = programmatic_or(output['information_based_stop'], output['low_return_based_stop']) if success else None
    return {'parse_success': success, 'format_repair_used': repaired, 'errors': errors, 'output': output if success else None, 'decision': decision, 'predicted_stop': None if decision is None else int(decision == 'STOP')}

def load_provider(env_file: Path) -> tuple[ProviderConfig, dict[str, Any]]:
    values = read_env_file(env_file)
    key = values.get('OPENAI_API_KEY')
    base_url = values.get('OPENAI_BASE_URL')
    file_model = values.get('OPENAI_MODEL')
    if not key or not base_url:
        raise RuntimeError(f'missing OPENAI configuration in {env_file}')
    parsed = urlparse(str(base_url))
    if parsed.netloc != EXPECTED_HOST:
        raise RuntimeError(f'refusing provider host={parsed.netloc!r}; required {EXPECTED_HOST}')
    provider = ProviderConfig(str(key), str(base_url).rstrip('/'), EXPECTED_MODEL)
    return (provider, {'model': EXPECTED_MODEL, 'env_file_model': str(file_model), 'host': parsed.netloc, 'model_override': str(file_model) != EXPECTED_MODEL, 'process_environment_ignored': bool(os.environ.get('OPENAI_MODEL') and os.environ.get('OPENAI_MODEL') != EXPECTED_MODEL)})

def refuse_official_write(path: Path) -> None:
    resolved = path.resolve()
    for official in OFFICIAL_DIRS:
        official_resolved = official.resolve()
        if resolved == official_resolved or official_resolved in resolved.parents:
            raise RuntimeError(f'refusing to write into official Dynamic results: {official_resolved}')

def group_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row['session_id'])].append(row)
    for session_rows in grouped.values():
        session_rows.sort(key=lambda item: int(item['turn_position']))
    return dict(grouped)

def load_rows() -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Path]]:
    pilot_raw, pilot_audit = load_tiangong_from_list(PILOT_LIST)
    rest_raw, rest_audit = load_tiangong_from_list(REST_LIST)
    pilot_ids = set(pilot_audit['session_ids_sorted'])
    rest_ids = set(rest_audit['session_ids_sorted'])
    if pilot_ids & rest_ids:
        raise RuntimeError('official TianGong session lists overlap')
    projected, projection = project_rows(pilot_raw + rest_raw)
    official_by_session = {sid: PILOT for sid in pilot_ids}
    official_by_session.update({sid: REST for sid in rest_ids})
    audit = {'dataset_id': 'tiangong_qref', 'adapter_path': pilot_audit['adapter_path'], 'n_sessions': len(official_by_session), 'n_turns': len(projected), 'pilot_sessions': len(pilot_ids), 'rest_sessions': len(rest_ids)}
    if audit['n_sessions'] != 155 or audit['n_turns'] != 449:
        raise RuntimeError(f'unexpected TianGong coverage: {audit}')
    return (projected, audit, projection, official_by_session)

def saved_need(official_dir: Path, session_id: str, turn_position: int) -> dict[str, Any] | None:
    checkpoint = _read_checkpoint(need_checkpoint_path(official_dir, session_id, turn_position))
    legal = first_legal_attempt(checkpoint)
    output = (legal or {}).get('parsed', {}).get('output')
    if not isinstance(output, dict):
        return None
    return public_need_record(output)

def experiment_config(dataset_audit: dict[str, Any], condition: str=CONDITION) -> dict[str, Any]:
    if condition not in {CONDITION, 'dual_fixed', 'dual_noneed'}:
        raise ValueError(condition)
    prompt_sha = sha256_file(STOP_PROMPT)
    if prompt_sha != EXPECTED_PROMPT_SHA:
        raise RuntimeError(f'dual-path prompt hash mismatch: {prompt_sha}')
    freeze_sha = sha256_file(FREEZE / 'prompts' / 'dual_path_stop_v1.txt')
    if freeze_sha != prompt_sha:
        raise RuntimeError('freeze prompt mirror differs from prompt/stop/dual_path_stop_v1.txt')
    config = {'method': METHOD, 'experiment': 'run_english_tiangong', 'method_id': 'dual_path_or_v1', 'dataset_id': dataset_audit['dataset_id'], 'condition': condition, 'stop_prompt_path': str(STOP_PROMPT.resolve()), 'stop_prompt_sha256': prompt_sha, 'decision_rule': 'programmatic_OR_likely', 'need_update_called': False, 'need_source': 'official dynamic need checkpoints, read only', 'model': RUN['model'], 'inference': dict(INFERENCE), 'stored_decision_is_raw': True, 'failed_call_not_filled_as_continue': True, 'does_not_replace_default_stop_method': True, 'official_dynamic_outputs_read_only': [str(path.relative_to(ROOT)).replace('\\', '/') for path in OFFICIAL_DIRS], 'freeze_archive': str(FREEZE.relative_to(ROOT)).replace('\\', '/')}
    config['config_hash'] = sha256_json({key: value for key, value in config.items() if key != 'config_hash'})
    return config

def build_pack(row: dict[str, Any], need: dict[str, Any] | None, *, config: dict[str, Any], condition: str=CONDITION) -> tuple[dict[str, Any], Any, set[str]]:
    if condition == 'dual_noneed' and need is not None:
        raise RuntimeError(f'{sample_id(row)} Dual-NoNeed received a need record')
    registry = build_registry(row)
    observable = stop_observable(row, need, mask_unclicked=False, registry=registry)
    if condition == 'dual_noneed' and observable.get('current_need_state') is not None:
        raise RuntimeError(f'{sample_id(row)} Dual-NoNeed did not receive null')
    prompt, meta = build_stop_prompt(observable, STOP_PROMPT)
    if 'stop_label' in prompt:
        raise RuntimeError(f'stop label leaked into prompt for {sample_id(row)}')
    pack = request_pack(prompt, observable, meta, model=RUN['model'], stage='stop_decision', condition=condition, config=config)
    return (pack, registry, observable_evidence_ids(observable))

def blocked(result: dict[str, Any]) -> bool:
    transport = result.get('transport') or {}
    blob = ' '.join((str(transport.get(key) or '') for key in ('error_type', 'error_message', 'error_body_excerpt')))
    return any((marker in blob for marker in BLOCK_MARKERS))

def index_existing() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for condition in (CONDITION, 'dual_fixed', 'dual_noneed'):
        folder = OUTPUT / 'checkpoints' / 'stop' / condition
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob('*.json')):
            checkpoint = _read_checkpoint(path)
            if checkpoint and first_legal_attempt(checkpoint) and checkpoint.get('complete_request_id'):
                found.setdefault(str(checkpoint['complete_request_id']), path)
    return found

def write_checkpoint(path: Path, checkpoint: dict[str, Any]) -> None:
    refuse_official_write(path)
    _atomic_json(path, checkpoint)

def remember_request(request_index: dict[str, Path], request_id: str, path: Path) -> None:
    with _INDEX_LOCK:
        request_index.setdefault(request_id, path)

def begin_request(request_index: dict[str, Path], request_id: str, path: Path) -> tuple[str, threading.Event | None, Path | None]:
    with _INDEX_LOCK:
        source = request_index.get(request_id)
        if source is not None and source.resolve() != path.resolve():
            return ('ready', None, source)
        event = _INFLIGHT.get(request_id)
        if event is None:
            event = threading.Event()
            _INFLIGHT[request_id] = event
            return ('owner', event, None)
        return ('wait', event, None)

def finish_request(request_id: str, event: threading.Event) -> None:
    with _INDEX_LOCK:
        _INFLIGHT.pop(request_id, None)
    event.set()

def checkpoint_from_attempt(row: dict[str, Any], need: dict[str, Any] | None, pack: dict[str, Any], registry: Any, chosen: dict[str, Any], *, reused_from: str | None, api_called: bool, attempts: list[dict[str, Any]] | None=None, status: str='success', condition: str=CONDITION, source_turn: int | None=None) -> dict[str, Any]:
    parsed = chosen.get('parsed') or {}
    stored_attempts = attempts or [{'attempt_index': 1, 'raw_response': chosen.get('raw_response'), 'transport': chosen.get('transport') or {}, 'parsed': parsed, 'generation_model': RUN['model']}]
    decision = parsed.get('decision')
    if decision is None and isinstance(parsed.get('output'), dict):
        info = parsed['output'].get('information_based_stop')
        low = parsed['output'].get('low_return_based_stop')
        if info in LABELS and low in LABELS and parsed.get('parse_success'):
            decision = programmatic_or(info, low)
    predicted = parsed.get('predicted_stop')
    if predicted is None and decision in {'STOP', 'CONTINUE'}:
        predicted = int(decision == 'STOP')
    return {'method': METHOD, 'experiment': 'run_english_tiangong', 'method_id': 'dual_path_or_v1', 'stage': 'stop_decision', 'condition': condition, 'target_id': sample_id(row), 'session_id': str(row['session_id']), 'turn_position': int(row['turn_position']), 'true_stop': int(row['stop_label']), 'status': status, 'cache_binding': pack['binding'], 'prompt_meta': pack['prompt_meta'], 'request_payload': pack['request_payload'], 'request_hash': pack['request_hash'], 'complete_request_id': pack['complete_request_id'], 'allowed_evidence_ids': sorted(registry.allowed_ids(max_turn_position=int(row['turn_position']), scope='stop_full')), 'current_need_state': need, 'need_record_source_turn': None if condition == 'dual_noneed' else int(row['turn_position'] if source_turn is None else source_turn), 'need_update_called': False, 'attempts': stored_attempts, 'raw_response': chosen.get('raw_response'), 'transport': chosen.get('transport') or {}, 'parsed': parsed, 'decision': decision, 'predicted_stop': predicted, 'parse_success': bool(parsed.get('parse_success')), 'filled_as_continue': False, 'stop_does_not_write_need_state': True, 'api_called': api_called, 'reused_identical_request': reused_from, 'generation_model': RUN['model']}

def generate_one(row: dict[str, Any], need: dict[str, Any] | None, *, config: dict[str, Any], client: OpenAICompatibleClient, request_index: dict[str, Path], condition: str=CONDITION, source_turn: int | None=None) -> tuple[dict[str, Any], str]:
    target_id = sample_id(row)
    path = stop_checkpoint_path(OUTPUT, condition, target_id)
    refuse_official_write(path)
    pack, registry, allowed = build_pack(row, need, config=config, condition=condition)
    old = _read_checkpoint(path)
    if old is not None:
        reusable, reason = _checkpoint_reusable(old, pack['binding'])
        if not reusable:
            raise RuntimeError(f'stop checkpoint mismatch {target_id}: {reason}')
        if first_legal_attempt(old) is not None:
            remember_request(request_index, str(old.get('complete_request_id') or pack['complete_request_id']), path)
            return (old, 'skipped_legal')
    request_id = str(pack['complete_request_id'])
    while True:
        state, event, source = begin_request(request_index, request_id, path)
        if state == 'wait':
            assert event is not None
            event.wait()
            continue
        if state == 'ready':
            assert source is not None
            shared = _read_checkpoint(source)
            legal_shared = first_legal_attempt(shared)
            if legal_shared is not None:
                checkpoint = checkpoint_from_attempt(row, need, pack, registry, legal_shared, reused_from=str(source.relative_to(ROOT)).replace('\\', '/'), api_called=False, condition=condition, source_turn=source_turn)
                write_checkpoint(path, checkpoint)
                remember_request(request_index, request_id, path)
                return (checkpoint, 'reused_identical_request')
            with _INDEX_LOCK:
                if request_index.get(request_id) == source:
                    request_index.pop(request_id, None)
            continue
        break
    assert event is not None
    try:
        result = _call_model(client, pack['prompt'])
        raw_text = str(result.get('raw_response') or '')
        if result['success']:
            parsed = parse_dual(raw_text, allowed)
            if parsed.get('parse_success') and int(row['turn_position']) == 1:
                reason = str((parsed.get('output') or {}).get('low_return_reason') or '').lower()
                if any((term in reason for term in ('repeatedly', 'several attempts', 'kept failing', 'continued blockage'))):
                    parsed = {'parse_success': False, 'errors': ['turn1_invented_blockage_history'], 'output': parsed.get('output'), 'predicted_stop': None, 'decision': None}
        else:
            parsed = {'parse_success': False, 'errors': ['skipped_parse_after_transport_failure'], 'output': None, 'predicted_stop': None, 'decision': None}
        attempt = {'attempt_index': len((old or {}).get('attempts') or []) + 1, 'raw_response': raw_text, 'transport': result['transport'], 'parsed': parsed, 'generation_model': RUN['model']}
        attempts = list((old or {}).get('attempts') or [])
        attempts.append(attempt)
        legal = first_legal_attempt({'attempts': attempts, 'parsed': parsed, 'transport': result['transport'], 'raw_response': raw_text})
        chosen = legal or attempt
        checkpoint = checkpoint_from_attempt(row, need, pack, registry, chosen, reused_from=None, api_called=True, attempts=attempts, status='success' if legal else 'parse_failure' if result['success'] else 'transport_failure', condition=condition, source_turn=source_turn)
        write_checkpoint(path, checkpoint)
        if legal:
            remember_request(request_index, request_id, path)
            return (checkpoint, 'api_success')
        if blocked(result):
            return (checkpoint, 'blocked')
        return (checkpoint, 'failed_kept')
    finally:
        finish_request(request_id, event)

def collect_records(rows: list[dict[str, Any]], condition: str=CONDITION) -> list[dict[str, Any]]:
    records = []
    for row in rows:
        target = sample_id(row)
        checkpoint = _read_checkpoint(stop_checkpoint_path(OUTPUT, condition, target))
        legal = first_legal_attempt(checkpoint) if checkpoint else None
        success = legal is not None
        output = (legal or {}).get('parsed', {}).get('output') if success else None
        decision = (legal or {}).get('parsed', {}).get('decision') if success else None
        predicted = (legal or {}).get('parsed', {}).get('predicted_stop') if success else None
        if predicted is None and decision in {'STOP', 'CONTINUE'}:
            predicted = int(decision == 'STOP')
        records.append({'method': 'dual_path_or_v1', 'experiment': 'run_english_tiangong', 'condition': condition, 'target_id': target, 'session_id': str(row['session_id']), 'turn_position': int(row['turn_position']), 'parse_success': success, 'predicted_stop': predicted if predicted in {0, 1} else None, 'decision': decision, 'true_stop': int(row['stop_label']), 'filled_as_continue': False, 'generation_model': RUN['model'], 'information_based_stop': output.get('information_based_stop') if isinstance(output, dict) else None, 'low_return_based_stop': output.get('low_return_based_stop') if isinstance(output, dict) else None})
    return records

def recode_turn1(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    derived = []
    changed = 0
    for row in records:
        item = dict(row)
        item['predicted_stop_raw'] = item.get('predicted_stop')
        item['first_turn_forced_continue'] = False
        if item.get('parse_success') and int(item['turn_position']) == 1 and (item.get('predicted_stop') == 1):
            item['predicted_stop'] = 0
            item['decision'] = 'CONTINUE'
            item['first_turn_forced_continue'] = True
            changed += 1
        derived.append(item)
    return (derived, changed)

def metric_block(records: list[dict[str, Any]], expected: dict[str, int]) -> dict[str, Any]:
    metrics = condition_metrics(records, expected_turns_by_session=expected)
    timing = metrics['session_timing_on_complete_successes']
    return {'coverage': metrics['coverage'], 'turn_metrics_on_successes': metrics['turn_metrics_on_successes'], 'session_timing_on_complete_successes': {key: value for key, value in timing.items() if key != 'examples'}, 'n_complete_sessions': metrics['n_complete_sessions'], 'incomplete_session_count': len(metrics['incomplete_session_ids'])}

def write_evaluation(rows: list[dict[str, Any]], official_by_session: dict[str, Path], *, complete: bool) -> dict[str, Any]:
    grouped = group_rows(rows)
    expected = {sid: len(session_rows) for sid, session_rows in grouped.items()}
    records = collect_records(rows, CONDITION)
    raw = metric_block(records, expected)
    dynamic_complete = bool(records) and all((item.get('parse_success') and item.get('predicted_stop') in {0, 1} for item in records))
    r1_records, r1_changed = recode_turn1(records)
    r1 = metric_block(r1_records, expected)
    official = []
    for official_dir in OFFICIAL_DIRS:
        subset = [row for row in rows if official_by_session[str(row['session_id'])] == official_dir]
        official.extend(collect_dynamic_records(official_dir, subset))
    official_r1, official_changed = recode_turn1(official)
    summary = {'experiment': 'run_english_tiangong', 'method_id': 'dual_path_or_v1', 'dataset': 'TianGong', 'model': RUN['model'], 'stop_prompt': 'prompt/stop/dual_path_stop_v1.txt', 'stop_prompt_sha256': sha256_file(STOP_PROMPT), 'need_records': 'official Dynamic checkpoints, not regenerated', 'condition': CONDITION, 'generation_complete': dynamic_complete, 'stored_decision': 'raw STOP/CONTINUE', 'paper_comparable_evaluation': 'turn-1 STOP recoded as CONTINUE; true labels unchanged', 'turn1_raw_stop_changed_to_continue': r1_changed, 'results_raw': raw, 'results_first_turn_recoded': r1, 'official_s35_dynamic_reference': {'label': 'official_s35_dynamic_read_only', 'raw': metric_block(official, expected), 'first_turn_recoded': metric_block(official_r1, expected), 'turn1_raw_stop_changed_to_continue': official_changed}, 'does_not_replace_frozen_dynamic': True}
    extra_rules = {'dual_fixed': 'session turn-1 public need on every turn; task, query, history, SERP, and current clicks still update', 'dual_noneed': 'current_need_state is JSON null; task, query, history, SERP, and current clicks still update'}
    for extra, rule in extra_rules.items():
        folder = OUTPUT / 'checkpoints' / 'stop' / extra
        if not folder.is_dir() or not any(folder.glob('*.json')):
            continue
        extra_records = collect_records(rows, extra)
        extra_complete = bool(extra_records) and all((item.get('parse_success') and item.get('predicted_stop') in {0, 1} for item in extra_records))
        summary[f'{extra}_need_rule'] = rule
        summary[f'{extra}_generation_complete'] = extra_complete
        summary[f'results_{extra}_raw'] = metric_block(extra_records, expected)
        for directory in (OUTPUT, ANALYSIS):
            write_jsonl(directory / f'predictions_{extra}.jsonl', extra_records)
    for directory in (OUTPUT, ANALYSIS):
        refuse_official_write(directory)
        directory.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUTPUT / 'predictions_dual_dynamic.jsonl', records)
    write_jsonl(ANALYSIS / 'predictions_dual_dynamic.jsonl', records)
    write_json(OUTPUT / 'metrics.json', summary)
    write_json(ANALYSIS / 'metrics.json', summary)
    return summary

def preflight(rows: list[dict[str, Any]], config: dict[str, Any], official_by_session: dict[str, Path]) -> dict[str, Any]:
    grouped = group_rows(rows)
    missing = []
    for sid, session_rows in grouped.items():
        official_dir = official_by_session[sid]
        for row in session_rows:
            if saved_need(official_dir, sid, int(row['turn_position'])) is None:
                missing.append(f"{sid}:{int(row['turn_position'])}")
    sample = next(iter(grouped.values()))[0]
    sample_need = saved_need(official_by_session[str(sample['session_id'])], str(sample['session_id']), int(sample['turn_position']))
    if sample_need is None:
        raise RuntimeError('sample need missing')
    pack, _registry, _allowed = build_pack(sample, sample_need, config=config)
    return {'api_called': False, 'n_sessions': len(grouped), 'n_turns': len(rows), 'condition': config['condition'], 'stop_prompt_sha256': config['stop_prompt_sha256'], 'missing_dynamic_need_count': len(missing), 'missing_dynamic_need_targets': missing[:20], 'sample_rendered': sample_id(sample), 'need_update_called': False, 'safe_to_generate': not missing, 'unique_stop_requests': len(rows)}

def generate(rows: list[dict[str, Any]], config: dict[str, Any], client: OpenAICompatibleClient, official_by_session: dict[str, Path], condition: str=CONDITION) -> dict[str, Any]:
    for path in (OUTPUT, ANALYSIS):
        refuse_official_write(path)
        path.mkdir(parents=True, exist_ok=True)
    request_index = index_existing()
    counts = {'api_success': 0, 'reused_identical_request': 0, 'skipped_legal': 0, 'failed_kept': 0, 'blocked': 0}
    stopped = None
    jobs = []
    for row in rows:
        sid = str(row['session_id'])
        if condition == 'dual_noneed':
            need = None
            source_turn = None
        else:
            source_turn = 1 if condition == 'dual_fixed' else int(row['turn_position'])
            need = saved_need(official_by_session[sid], sid, source_turn)
            if need is None:
                raise RuntimeError(f'official need missing for {sid} t{source_turn}')
        jobs.append((row, need, source_turn))
    done = 0
    total = len(jobs)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(generate_one, row, need, config=config, client=client, request_index=request_index, condition=condition, source_turn=source_turn): sample_id(row) for row, need, source_turn in jobs}
        for future in as_completed(futures):
            target = futures[future]
            checkpoint, kind = future.result()
            counts[kind] = counts.get(kind, 0) + 1
            done += 1
            if kind == 'blocked' and stopped is None:
                stopped = f'blocked at {target}'
            if done % 20 == 0 or stopped or done == total:
                progress = {'condition': condition, 'stop_targets_seen': done, 'stop_targets_expected': total, 'counts': counts, 'workers': WORKERS, 'stopped': stopped}
                with _EVAL_LOCK:
                    write_json(OUTPUT / 'progress.json', progress)
                    print(json.dumps(progress, ensure_ascii=False), flush=True)
                    write_evaluation(rows, official_by_session, complete=False)
    complete = stopped is None and counts['failed_kept'] == 0 and (done == total)
    summary = write_evaluation(rows, official_by_session, complete=complete)
    summary['counts'] = counts
    summary['stopped'] = stopped
    summary['active_condition'] = condition
    summary_name = 'run_summary.json' if condition == CONDITION else f'run_summary_{condition}.json'
    write_json(OUTPUT / summary_name, summary)
    write_json(ANALYSIS / summary_name, summary)
    if condition != CONDITION:
        summary['generation_complete'] = bool(summary.get(f'{condition}_generation_complete'))
    return summary

def fixed_request_audit(rows: list[dict[str, Any]], official_by_session: dict[str, Path], fixed_config: dict[str, Any], dynamic_config: dict[str, Any]) -> dict[str, Any]:
    index = index_existing()
    turn1_prompt_matches = 0
    reusable = 0
    new_ids: set[str] = set()
    for row in rows:
        sid = str(row['session_id'])
        official = official_by_session[sid]
        turn1 = saved_need(official, sid, 1)
        current = saved_need(official, sid, int(row['turn_position']))
        if turn1 is None or current is None:
            raise RuntimeError(f'official need missing for {sid}')
        fixed_pack, _registry, _allowed = build_pack(row, turn1, config=fixed_config, condition='dual_fixed')
        if int(row['turn_position']) == 1:
            dynamic_pack, _registry, _allowed = build_pack(row, current, config=dynamic_config, condition=CONDITION)
            if fixed_pack['prompt'] != dynamic_pack['prompt'] or fixed_pack['complete_request_id'] != dynamic_pack['complete_request_id']:
                raise RuntimeError(f'turn-1 Dual-Fixed request differs from Dual-Dynamic for {sid}')
            turn1_prompt_matches += 1
        request_id = str(fixed_pack['complete_request_id'])
        if request_id in index:
            reusable += 1
        else:
            new_ids.add(request_id)
    return {'turn1_matches_dual_dynamic': turn1_prompt_matches, 'reusable_identical_requests': reusable, 'new_unique_requests': len(new_ids)}

def need_section(prompt: str) -> str:
    marker = 'Current need record:\n'
    start = prompt.index(marker) + len(marker)
    end = prompt.index('\n\nINFORMATION-BASED TENDENCY', start)
    return prompt[start:end].strip()

def noneed_request_audit(rows: list[dict[str, Any]], official_by_session: dict[str, Path], noneed_config: dict[str, Any]) -> dict[str, Any]:
    index = index_existing()
    new_ids: set[str] = set()
    reusable = 0
    for row in rows:
        sid = str(row['session_id'])
        official = official_by_session[sid]
        current = saved_need(official, sid, int(row['turn_position']))
        if current is None or not current.get('session_need'):
            raise RuntimeError(f'official need missing for {sid}')
        pack, _registry, _allowed = build_pack(row, None, config=noneed_config, condition='dual_noneed')
        section = need_section(pack['prompt'])
        if section != 'null':
            raise RuntimeError('frozen dual-path prompt did not render current_need_state as null; prompt was not modified')
        if str(current['session_need']) in pack['prompt']:
            raise RuntimeError(f"Dual-NoNeed retained need-record text for {sid} t{row['turn_position']}")
        request_id = str(pack['complete_request_id'])
        if request_id in index:
            reusable += 1
        else:
            new_ids.add(request_id)
    return {'null_need_section': 'null', 'reusable_identical_requests': reusable, 'new_unique_requests': len(new_ids)}

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('check', 'run'), required=True)
    parser.add_argument('--condition', choices=(CONDITION, 'dual_fixed', 'dual_noneed'), default=CONDITION)
    parser.add_argument('--env-file', type=Path, default=DEFAULT_ENV_FILE)
    args = parser.parse_args()
    provider, public_provider = load_provider(args.env_file)
    RUN['model'] = provider.model
    RUN['host'] = public_provider['host']
    rows, audit, projection, official_by_session = load_rows()
    config = experiment_config(audit, args.condition)
    if args.mode == 'check':
        summary = preflight(rows, config, official_by_session)
        summary['provider'] = public_provider
        summary['projection_task_unavailable_turns'] = projection.get('task_unavailable_turns')
        if args.condition == 'dual_fixed':
            summary['dual_fixed_request_audit'] = fixed_request_audit(rows, official_by_session, config, experiment_config(audit, CONDITION))
        if args.condition == 'dual_noneed':
            summary['dual_noneed_request_audit'] = noneed_request_audit(rows, official_by_session, config)
        ANALYSIS.mkdir(parents=True, exist_ok=True)
        refuse_official_write(ANALYSIS)
        write_json(ANALYSIS / 'check_summary.json', summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if not summary['safe_to_generate']:
            raise SystemExit(2)
        return
    summary = preflight(rows, config, official_by_session)
    if args.condition == 'dual_fixed':
        summary['dual_fixed_request_audit'] = fixed_request_audit(rows, official_by_session, config, experiment_config(audit, CONDITION))
    if args.condition == 'dual_noneed':
        summary['dual_noneed_request_audit'] = noneed_request_audit(rows, official_by_session, config)
    if not summary['safe_to_generate']:
        raise RuntimeError(f'preflight failed: {summary}')
    for directory in (OUTPUT, ANALYSIS):
        refuse_official_write(directory)
        directory.mkdir(parents=True, exist_ok=True)
    snapshot_name = 'config_snapshot.json' if args.condition == CONDITION else f'config_snapshot_{args.condition}.json'
    write_json(OUTPUT / snapshot_name, {'provider': public_provider, 'inference': dict(INFERENCE), 'condition': args.condition, 'need_record_source': {'dual_dynamic': 'current_turn', 'dual_fixed': 'turn_1', 'dual_noneed': None}[args.condition], 'stop_prompt_sha256': config['stop_prompt_sha256'], 'need_update_called': False, 'projection': projection, 'preflight': summary, 'freeze_archive': str(FREEZE.relative_to(ROOT)).replace('\\', '/')})
    client = OpenAICompatibleClient(provider)
    result = generate(rows, config, client, official_by_session, condition=args.condition)
    print(json.dumps({'condition': args.condition, 'counts': result['counts'], 'stopped': result['stopped'], 'generation_complete': result['generation_complete'], 'results_raw': result.get('results_raw') if args.condition == CONDITION else result.get(f'results_{args.condition}_raw')}, ensure_ascii=False, indent=2))
    if result['stopped'] or not result['generation_complete']:
        raise SystemExit(2)
if __name__ == '__main__':
    main()
