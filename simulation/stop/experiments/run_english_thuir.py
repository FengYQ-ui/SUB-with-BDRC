from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""THUIR main-155 dual-path stop ablation.

Uses the completed TianGong dual-path prompt, parser, and programmatic OR.
Need records are read from the official Dynamic THUIR checkpoints.
Stop calls use gpt-5.6-sol. Official Dynamic outputs are not modified.
"""
import argparse
import importlib.util
import json
import os
import shutil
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
from simulation.stop.dynamic_external import load_thuir_main_rows, project_rows
from simulation.stop.encoding import build_registry, public_need_record, stop_observable
from simulation.stop.evaluate import condition_metrics
from simulation.stop.parser import parse_stop_decision
from simulation.stop.prompt_builder import STOP_PLACEHOLDERS, build_stop_prompt, prompt_meta, render_prompt
from simulation.stop.runner import DEFAULT_ENV_FILE, INFERENCE, METHOD, _atomic_json, _call_model, _checkpoint_reusable, _read_checkpoint, first_legal_attempt, need_checkpoint_path, request_pack, stop_checkpoint_path
_PARSER_PATH = ROOT / 'simulation/stop/experiments/run_english_tiangong.py'
_spec = importlib.util.spec_from_file_location('run_english_tiangong', _PARSER_PATH)
if _spec is None or _spec.loader is None:
    raise RuntimeError(f'cannot load TianGong dual-path parser: {_PARSER_PATH}')
_tiangong = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tiangong)
parse_dual = _tiangong.parse_dual
programmatic_or = _tiangong.programmatic_or
OFFICIAL = ROOT / 'outputs' / 'stop_need_tracking' / 'dynamic_thuir_main_155_v1'
DUAL_PROMPT = ROOT / 'prompt/stop/dual_path_stop_v1.txt'
ORIGINAL_PROMPT = ROOT / 'prompt/stop/need_conditioned_stop_v1-s35.txt'
TIANGONG_PROMPT_COPY = ROOT / 'experiments' / 'stop_need_tracking' / 'dual_path_or_frozen_v1' / 'prompts' / 'dual_path_stop_v1.txt'
TIANGONG_CONFIG = ROOT / 'outputs' / 'stop_need_tracking' / 'run_english_tiangong' / 'config_snapshot.json'
ARCHIVE = ROOT / 'experiments' / 'stop_need_tracking' / 'dual_path_or_frozen_v1' / 'thuir_main_155_archive'
OUTPUT = ROOT / 'outputs' / 'stop_need_tracking' / 'run_english_thuir'
ANALYSIS = ROOT / 'analysis' / 'stop_need_tracking' / 'run_english_thuir'
EXPECTED_DUAL_SHA = 'b7cac9030d43fbf16e847de5febff69ab3ef972f2491404f77ab86ccf95ad20e'
EXPECTED_ORIGINAL_SHA = '649652d73840ea036df996bbba652470d6de2b23b8d2f742ae42e9d8c625f205'
EXPECTED_MODEL = 'gpt-5.6-sol'
EXPECTED_HOST = 'aiapi.world'
CONDITIONS = ('dual_dynamic', 'dual_fixed', 'dual_noneed', 'original_need')
DUAL_CONDITIONS = {'dual_dynamic', 'dual_fixed', 'dual_noneed'}
WORKERS = 4
BLOCK_MARKERS = ('insufficient_user_quota', '额度不足', 'model_not_found', 'No available channel', 'HTTP Error 401', 'HTTP Error 402', 'HTTP Error 403', 'HTTP Error 429')
RUN = {'model': '', 'host': ''}
_INDEX_LOCK = threading.Lock()
_EVAL_LOCK = threading.Lock()
_INFLIGHT: dict[str, threading.Event] = {}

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
    official = OFFICIAL.resolve()
    if resolved == official or official in resolved.parents:
        raise RuntimeError(f'refusing to write into official Dynamic results: {official}')

def group_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row['session_id'])].append(row)
    for session_rows in grouped.values():
        session_rows.sort(key=lambda item: int(item['turn_position']))
    return dict(grouped)

def saved_need(session_id: str, turn_position: int) -> dict[str, Any] | None:
    checkpoint = _read_checkpoint(need_checkpoint_path(OFFICIAL, session_id, turn_position))
    legal = first_legal_attempt(checkpoint)
    output = (legal or {}).get('parsed', {}).get('output')
    if not isinstance(output, dict):
        return None
    return public_need_record(output)

def need_for(condition: str, session_id: str, turn_position: int, turn1: dict[str, Any]) -> dict[str, Any] | None:
    if condition == 'dual_noneed':
        return None
    if condition == 'dual_fixed':
        return turn1
    if condition in {'dual_dynamic', 'original_need'}:
        need = saved_need(session_id, turn_position)
        if need is None:
            raise RuntimeError(f'official need missing for {session_id} t{turn_position}')
        return need
    raise ValueError(condition)

def verify_sources() -> dict[str, Any]:
    dual_sha = sha256_file(DUAL_PROMPT)
    original_sha = sha256_file(ORIGINAL_PROMPT)
    copy_sha = sha256_file(TIANGONG_PROMPT_COPY)
    if dual_sha != EXPECTED_DUAL_SHA or copy_sha != dual_sha:
        raise RuntimeError(f'dual-path prompt is not the completed TianGong file: {dual_sha} copy={copy_sha}')
    if original_sha != EXPECTED_ORIGINAL_SHA:
        raise RuntimeError(f's35 stop prompt hash mismatch: {original_sha}')
    dual_text = DUAL_PROMPT.read_text(encoding='utf-8')
    if '{current_need_state}' not in dual_text:
        raise RuntimeError('frozen dual-path prompt has no current_need_state placeholder; null is unsupported and the prompt was not modified')
    tiangong_config = json.loads(TIANGONG_CONFIG.read_text(encoding='utf-8'))
    inference = {key: INFERENCE[key] for key in ('temperature', 'stream', 'max_tokens', 'reasoning_effort', 'max_retries', 'timeout_seconds')}
    archived = {key: tiangong_config['inference'][key] for key in inference}
    if archived != inference:
        raise RuntimeError(f'current INFERENCE differs from the completed TianGong snapshot: {archived} vs {inference}')
    return {'dual_prompt': 'prompt/stop/dual_path_stop_v1.txt', 'dual_prompt_sha256': dual_sha, 'dual_prompt_archive_copy': str(TIANGONG_PROMPT_COPY.relative_to(ROOT)).replace('\\', '/'), 'original_prompt': 'prompt/stop/need_conditioned_stop_v1-s35.txt', 'original_prompt_sha256': original_sha, 'parser': 'scripts/stop_need_tracking/run_english_tiangong.py:parse_dual', 'parser_sha256': sha256_file(_PARSER_PATH), 'decision_rule': 'programmatic_OR_likely', 'null_rendering': 'json null through the existing {current_need_state} placeholder; prompt text was not edited', 'inference': inference, 'model': EXPECTED_MODEL, 'tiangong_config_snapshot': str(TIANGONG_CONFIG.relative_to(ROOT)).replace('\\', '/')}

def archive_sources(sources: dict[str, Any]) -> None:
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(DUAL_PROMPT, ARCHIVE / 'dual_path_stop_v1.txt')
    shutil.copyfile(ORIGINAL_PROMPT, ARCHIVE / 'need_conditioned_stop_v1-s35.txt')
    shutil.copyfile(_PARSER_PATH, ARCHIVE / 'run_english_tiangong.py')
    write_json(ARCHIVE / 'EFFECTIVE_CONFIG.json', sources)

def experiment_config(dataset_audit: dict[str, Any], sources: dict[str, Any]) -> dict[str, Any]:
    config = {'method': METHOD, 'experiment': 'run_english_thuir', 'method_id': 'dual_path_or_v1', 'dataset_id': dataset_audit['dataset_id'], 'formal_name': 'THUIR Usefulness User Study Data', 'conditions': list(CONDITIONS), 'sources': sources, 'need_update_called': False, 'need_source': 'official THUIR Dynamic need checkpoints, read only', 'model': RUN['model'], 'inference': sources['inference'], 'stored_decision_is_raw': True, 'failed_call_not_filled_as_continue': True, 'does_not_replace_default_stop_method': True, 'official_dynamic_output_read_only': str(OFFICIAL.relative_to(ROOT)).replace('\\', '/')}
    config['config_hash'] = sha256_json({key: value for key, value in config.items() if key != 'config_hash'})
    return config

def need_section(prompt: str, following: str) -> str:
    marker = 'Current need record:\n'
    start = prompt.index(marker) + len(marker)
    end = prompt.index(following, start)
    return prompt[start:end].strip()

def build_pack(row: dict[str, Any], need: dict[str, Any] | None, *, condition: str, config: dict[str, Any]) -> tuple[dict[str, Any], Any, set[str]]:
    registry = build_registry(row)
    observable = stop_observable(row, need, mask_unclicked=False, registry=registry)
    if condition == 'dual_noneed' and observable.get('current_need_state') is not None:
        raise RuntimeError(f'{sample_id(row)} Dual-NoNeed did not receive null')
    prompt_path = ORIGINAL_PROMPT if condition == 'original_need' else DUAL_PROMPT
    if condition == 'original_need':
        prompt, meta = build_stop_prompt(observable, prompt_path)
    else:
        prompt = render_prompt(prompt_path.read_text(encoding='utf-8'), observable, STOP_PLACEHOLDERS)
        meta = prompt_meta(prompt_path, prompt, observable)
    if 'stop_label' in prompt:
        raise RuntimeError(f'stop label leaked into prompt for {sample_id(row)} {condition}')
    pack = request_pack(prompt, observable, meta, model=RUN['model'], stage='stop_decision', condition=condition, config=config)
    allowed = _tiangong.observable_evidence_ids(observable)
    return (pack, registry, allowed)

def apply_turn1_blockage_rule(parsed: dict[str, Any], turn_position: int) -> dict[str, Any]:
    if parsed.get('parse_success') and int(turn_position) == 1:
        reason = str((parsed.get('output') or {}).get('low_return_reason') or '').lower()
        if any((term in reason for term in ('repeatedly', 'several attempts', 'kept failing', 'continued blockage'))):
            return {'parse_success': False, 'errors': ['turn1_invented_blockage_history'], 'output': parsed.get('output'), 'predicted_stop': None, 'decision': None}
    return parsed

def blocked(result: dict[str, Any]) -> bool:
    transport = result.get('transport') or {}
    blob = ' '.join((str(transport.get(key) or '') for key in ('error_type', 'error_message', 'error_body_excerpt')))
    return any((marker in blob for marker in BLOCK_MARKERS))

def index_existing() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for condition in CONDITIONS:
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

def checkpoint_from_attempt(row: dict[str, Any], condition: str, need: dict[str, Any] | None, pack: dict[str, Any], registry: Any, chosen: dict[str, Any], *, reused_from: str | None, api_called: bool, attempts: list[dict[str, Any]] | None=None, status: str='success') -> dict[str, Any]:
    parsed = chosen.get('parsed') or {}
    stored_attempts = attempts or [{'attempt_index': 1, 'raw_response': chosen.get('raw_response'), 'transport': chosen.get('transport') or {}, 'parsed': parsed, 'generation_model': RUN['model']}]
    decision = parsed.get('decision')
    predicted = parsed.get('predicted_stop')
    if predicted is None and decision in {'STOP', 'CONTINUE'}:
        predicted = int(decision == 'STOP')
    return {'method': METHOD, 'experiment': 'run_english_thuir', 'method_id': 'dual_path_or_v1', 'stage': 'stop_decision', 'condition': condition, 'target_id': sample_id(row), 'session_id': str(row['session_id']), 'turn_position': int(row['turn_position']), 'true_stop': int(row['stop_label']), 'status': status, 'cache_binding': pack['binding'], 'prompt_meta': pack['prompt_meta'], 'request_payload': pack['request_payload'], 'request_hash': pack['request_hash'], 'complete_request_id': pack['complete_request_id'], 'allowed_evidence_ids': sorted(registry.allowed_ids(max_turn_position=int(row['turn_position']), scope='stop_full')), 'current_need_state': need, 'need_record_source_turn': None if condition == 'dual_noneed' else 1 if condition == 'dual_fixed' else int(row['turn_position']), 'need_update_called': False, 'attempts': stored_attempts, 'raw_response': chosen.get('raw_response'), 'transport': chosen.get('transport') or {}, 'parsed': parsed, 'decision': decision, 'predicted_stop': predicted, 'parse_success': bool(parsed.get('parse_success')), 'filled_as_continue': False, 'stop_does_not_write_need_state': True, 'api_called': api_called, 'reused_identical_request': reused_from, 'generation_model': RUN['model']}

def generate_one(row: dict[str, Any], condition: str, need: dict[str, Any] | None, *, config: dict[str, Any], client: OpenAICompatibleClient, request_index: dict[str, Path]) -> tuple[dict[str, Any], str]:
    target_id = sample_id(row)
    path = stop_checkpoint_path(OUTPUT, condition, target_id)
    refuse_official_write(path)
    pack, registry, allowed = build_pack(row, need, condition=condition, config=config)
    old = _read_checkpoint(path)
    if old is not None:
        reusable, reason = _checkpoint_reusable(old, pack['binding'])
        if not reusable:
            raise RuntimeError(f'stop checkpoint mismatch {condition} {target_id}: {reason}')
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
                checkpoint = checkpoint_from_attempt(row, condition, need, pack, registry, legal_shared, reused_from=str(source.relative_to(ROOT)).replace('\\', '/'), api_called=False)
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
            if condition in DUAL_CONDITIONS:
                parsed = apply_turn1_blockage_rule(parse_dual(raw_text, allowed), int(row['turn_position']))
            else:
                parsed = parse_stop_decision(raw_text, allowed_evidence_ids=allowed)
        else:
            parsed = {'parse_success': False, 'errors': ['skipped_parse_after_transport_failure'], 'output': None, 'predicted_stop': None, 'decision': None}
        attempt = {'attempt_index': len((old or {}).get('attempts') or []) + 1, 'raw_response': raw_text, 'transport': result['transport'], 'parsed': parsed, 'generation_model': RUN['model']}
        attempts = list((old or {}).get('attempts') or [])
        attempts.append(attempt)
        legal = first_legal_attempt({'attempts': attempts, 'parsed': parsed, 'transport': result['transport'], 'raw_response': raw_text})
        chosen = legal or attempt
        checkpoint = checkpoint_from_attempt(row, condition, need, pack, registry, chosen, reused_from=None, api_called=True, attempts=attempts, status='success' if legal else 'parse_failure' if result['success'] else 'transport_failure')
        write_checkpoint(path, checkpoint)
        if legal:
            remember_request(request_index, request_id, path)
            return (checkpoint, 'api_success')
        if blocked(result):
            return (checkpoint, 'blocked')
        return (checkpoint, 'failed_kept')
    finally:
        finish_request(request_id, event)

def collect_records(condition: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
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
        records.append({'method': 'dual_path_or_v1' if condition in DUAL_CONDITIONS else 'need_conditioned_stop_v1_s35', 'experiment': 'run_english_thuir', 'condition': condition, 'target_id': target, 'session_id': str(row['session_id']), 'turn_position': int(row['turn_position']), 'parse_success': success, 'predicted_stop': predicted if predicted in {0, 1} else None, 'decision': decision, 'true_stop': int(row['stop_label']), 'filled_as_continue': False, 'generation_model': RUN['model'], 'information_based_stop': output.get('information_based_stop') if isinstance(output, dict) else None, 'low_return_based_stop': output.get('low_return_based_stop') if isinstance(output, dict) else None})
    return records

def metric_block(records: list[dict[str, Any]], expected: dict[str, int]) -> dict[str, Any]:
    metrics = condition_metrics(records, expected_turns_by_session=expected)
    timing = metrics['session_timing_on_complete_successes']
    return {'coverage': metrics['coverage'], 'turn_metrics_on_successes': metrics['turn_metrics_on_successes'], 'session_timing_on_complete_successes': {key: value for key, value in timing.items() if key != 'examples'}, 'n_complete_sessions': metrics['n_complete_sessions'], 'incomplete_session_count': len(metrics['incomplete_session_ids'])}

def write_evaluation(rows: list[dict[str, Any]], *, complete: bool) -> dict[str, Any]:
    grouped = group_rows(rows)
    expected = {sid: len(session_rows) for sid, session_rows in grouped.items()}
    by_condition = {name: collect_records(name, rows) for name in CONDITIONS}
    summary = {'experiment': 'run_english_thuir', 'formal_name': 'THUIR Usefulness User Study Data', 'model': RUN['model'], 'conditions': list(CONDITIONS), 'generation_complete': complete, 'stored_decision': 'raw STOP/CONTINUE', 'need_records': 'official Dynamic checkpoints, not regenerated', 'results': {name: metric_block(records, expected) for name, records in by_condition.items()}, 'does_not_replace_frozen_dynamic': True}
    for directory in (OUTPUT, ANALYSIS):
        refuse_official_write(directory)
        directory.mkdir(parents=True, exist_ok=True)
    for name, records in by_condition.items():
        write_jsonl(OUTPUT / f'predictions_{name}.jsonl', records)
        write_jsonl(ANALYSIS / f'predictions_{name}.jsonl', records)
    write_json(OUTPUT / 'metrics.json', summary)
    write_json(ANALYSIS / 'metrics.json', summary)
    return summary

def preflight(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    grouped = group_rows(rows)
    missing = []
    for sid, session_rows in grouped.items():
        for row in session_rows:
            if saved_need(sid, int(row['turn_position'])) is None:
                missing.append(f"{sid}:{int(row['turn_position'])}")
    sample_rows = next(iter(grouped.values()))
    sample = sample_rows[0]
    turn1 = saved_need(str(sample['session_id']), 1)
    if turn1 is None:
        raise RuntimeError('sample turn-1 need missing')
    dynamic_need = saved_need(str(sample['session_id']), int(sample['turn_position']))
    dynamic_pack, _registry, _allowed = build_pack(sample, dynamic_need, condition='dual_dynamic', config=config)
    original_pack, _registry, _allowed = build_pack(sample, dynamic_need, condition='original_need', config=config)
    noneed_pack, _registry, _allowed = build_pack(sample, None, condition='dual_noneed', config=config)
    dynamic_need_text = need_section(dynamic_pack['prompt'], '\n\nINFORMATION-BASED TENDENCY')
    original_need_text = need_section(original_pack['prompt'], '\n\nINSTRUCTIONS')
    noneed_text = need_section(noneed_pack['prompt'], '\n\nINFORMATION-BASED TENDENCY')
    if dynamic_need_text != original_need_text:
        raise RuntimeError('Dual-Dynamic and Original-Need do not render the same N_t')
    if noneed_text != 'null':
        raise RuntimeError('frozen dual-path prompt did not render current_need_state as null; prompt was not modified')
    if dynamic_need and dynamic_need.get('session_need') and (str(dynamic_need['session_need']) in noneed_text):
        raise RuntimeError('Dual-NoNeed retained need-record text')
    seen: set[str] = set()
    for sid, session_rows in grouped.items():
        first = saved_need(sid, 1)
        if first is None:
            continue
        for row in session_rows:
            for condition in CONDITIONS:
                need = need_for(condition, sid, int(row['turn_position']), first)
                built, _registry, _allowed = build_pack(row, need, condition=condition, config=config)
                seen.add(str(built['complete_request_id']))
    return {'api_called': False, 'formal_name': 'THUIR Usefulness User Study Data', 'n_sessions': len(grouped), 'n_turns': len(rows), 'conditions': list(CONDITIONS), 'missing_need_count': len(missing), 'missing_need_targets': missing[:20], 'null_need_section': noneed_text, 'same_nt_for_dual_dynamic_and_original_need': True, 'unique_stop_requests_after_identical_reuse': len(seen), 'upper_bound_calls': len(rows) * len(CONDITIONS), 'safe_to_generate': not missing}

def generate(rows: list[dict[str, Any]], config: dict[str, Any], client: OpenAICompatibleClient) -> dict[str, Any]:
    for path in (OUTPUT, ANALYSIS):
        refuse_official_write(path)
        path.mkdir(parents=True, exist_ok=True)
    grouped = group_rows(rows)
    request_index = index_existing()
    counts = {'api_success': 0, 'reused_identical_request': 0, 'skipped_legal': 0, 'failed_kept': 0, 'blocked': 0}
    jobs = []
    for sid, session_rows in grouped.items():
        turn1 = saved_need(sid, 1)
        if turn1 is None:
            raise RuntimeError(f'official turn-1 need missing for {sid}')
        for row in session_rows:
            for condition in CONDITIONS:
                jobs.append((row, condition, need_for(condition, sid, int(row['turn_position']), turn1)))
    done = 0
    total = len(jobs)
    stopped = None
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(generate_one, row, condition, need, config=config, client=client, request_index=request_index): (sample_id(row), condition) for row, condition, need in jobs}
        for future in as_completed(futures):
            target, condition = futures[future]
            _checkpoint, kind = future.result()
            counts[kind] = counts.get(kind, 0) + 1
            done += 1
            if kind == 'blocked' and stopped is None:
                stopped = f'blocked at {target} {condition}'
            if done % 40 == 0 or stopped or done == total:
                progress = {'stop_targets_seen': done, 'stop_targets_expected': total, 'counts': counts, 'workers': WORKERS, 'stopped': stopped}
                with _EVAL_LOCK:
                    write_json(OUTPUT / 'progress.json', progress)
                    print(json.dumps(progress, ensure_ascii=False), flush=True)
                    write_evaluation(rows, complete=False)
    complete = stopped is None and counts['failed_kept'] == 0 and (done == total)
    summary = write_evaluation(rows, complete=complete)
    summary['counts'] = counts
    summary['stopped'] = stopped
    write_json(OUTPUT / 'run_summary.json', summary)
    write_json(ANALYSIS / 'run_summary.json', summary)
    return summary

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('check', 'run'), required=True)
    parser.add_argument('--env-file', type=Path, default=DEFAULT_ENV_FILE)
    args = parser.parse_args()
    provider, public_provider = load_provider(args.env_file)
    RUN['model'] = provider.model
    RUN['host'] = public_provider['host']
    raw_rows, audit = load_thuir_main_rows()
    rows, projection = project_rows(raw_rows)
    if audit['n_sessions'] != 155 or audit['n_turns'] != 554 or len(rows) != 554:
        raise RuntimeError(f"unexpected THUIR coverage: {audit['n_sessions']} sessions, {len(rows)} turns")
    sources = verify_sources()
    archive_sources(sources)
    config = experiment_config(audit, sources)
    summary = preflight(rows, config)
    summary['provider'] = public_provider
    summary['projection'] = projection
    summary['sources'] = sources
    if args.mode == 'check':
        ANALYSIS.mkdir(parents=True, exist_ok=True)
        refuse_official_write(ANALYSIS)
        write_json(ANALYSIS / 'check_summary.json', summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if not summary['safe_to_generate']:
            raise SystemExit(2)
        return
    if not summary['safe_to_generate']:
        raise RuntimeError(f'preflight failed: {summary}')
    for directory in (OUTPUT, ANALYSIS):
        refuse_official_write(directory)
        directory.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / 'config_snapshot.json', {'provider': public_provider, 'inference': sources['inference'], 'conditions': list(CONDITIONS), 'sources': sources, 'preflight': summary, 'projection': projection})
    client = OpenAICompatibleClient(provider)
    result = generate(rows, config, client)
    print(json.dumps({'counts': result['counts'], 'stopped': result['stopped'], 'generation_complete': result['generation_complete']}, ensure_ascii=False, indent=2))
    if result['stopped'] or not result['generation_complete']:
        raise SystemExit(2)
if __name__ == '__main__':
    main()
