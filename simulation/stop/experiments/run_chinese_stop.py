from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Dual-NoNeed on TianGong 155 and THUIR 155 with the Chinese dual-path prompt.

The prompt file is read as-is. This script does not insert a need record and
does not write into the English gpt-5.6-sol dual-path outputs.
Stored decisions are raw STOP/CONTINUE. Failures are not filled as CONTINUE.
"""
import argparse
import importlib.util
import json
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
ROOT = __import__('project_paths').ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.model_preexperiment_v1.run import FlashCompatibleClient, activate_alias
from utils.hashing import sha256_file, sha256_json
from utils.io import write_json, write_jsonl
from data.adapter import sample_id
from simulation.stop.dynamic_external import load_thuir_main_rows, load_tiangong_from_list, project_rows
from data.prompt_views import json_pretty
from simulation.stop.encoding import PROMPT_LEAK_MARKERS, build_registry, public_need_record, stop_observable
from simulation.stop.evaluate import condition_metrics
from simulation.stop.prompt_builder import prompt_meta
from simulation.stop.runner import INFERENCE, METHOD, _atomic_json, _call_model, _checkpoint_reusable, _read_checkpoint, first_legal_attempt, need_checkpoint_path, request_pack, stop_checkpoint_path
from simulation.support.stop_processing.parser import parse_json_object
_PARSER_PATH = ROOT / 'simulation/stop/experiments/run_english_tiangong.py'
_spec = importlib.util.spec_from_file_location('run_english_tiangong', _PARSER_PATH)
if _spec is None or _spec.loader is None:
    raise RuntimeError(f'cannot load dual-path helpers: {_PARSER_PATH}')
_tiangong = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tiangong)
dual_sentence_count = _tiangong.dual_sentence_count
programmatic_or = _tiangong.programmatic_or
observable_evidence_ids = _tiangong.observable_evidence_ids
DATASET_PROMPTS = {'tiangong': ROOT / 'prompt/stop/dual_path_stop_ch_tiangong.txt', 'thuir': ROOT / 'prompt/stop/dual_path_stop_ch_thuir.txt'}
EXPECTED_PROMPT_SHA = {'tiangong': '3f6dd2218db9f23ae39afabdb65feaf2e1ff3345e4f668b20a11969936438af4', 'thuir': '2caf924ba62e78666290bc9855c19220d00200f23a33f0432dd00097ea472c2c'}
DATASET_REUSE = {'tiangong': 'dual_path_or_noneed_zh_qwen_prompt6_sample20_v1', 'thuir': 'dual_path_or_noneed_zh_qwen_prompt5_sample20_v1'}
THUIR_CORESAT_PROMPT = ROOT / 'prompt/stop/dual_path_stop_ch_thuir_coresat.txt'
THUIR_CORESAT_SHA = 'e8f5ca41476884f32eb1c9118766692bb5480852e0380b226c5479bcb6424fe7'
CORESAT_REUSE = ('dual_path_or_noneed_zh_qwen_tcs20_v1', 'dual_path_or_noneed_zh_qwen_tcs20b_v1')
CORESAT_FULL_EXPERIMENT = 'dual_path_or_noneed_zh_qwen_tcs155_v1'
CORESAT_REUSE_TURNS = 138
PROMPT = DATASET_PROMPTS['tiangong']
PLACEHOLDERS = ('task_description', 'query_click_history', 'current_serp', 'current_clicks')
CONDITION = 'dual_noneed'
MODEL = 'qwen3.8-flash'
EXPERIMENT = 'dual_path_or_noneed_zh_qwen_split_full_v1'
SAMPLE_REUSE = 'dual_path_or_noneed_zh_qwen_prompt4_sample20_v1'
SAMPLE = {'n': 0, 'seed': 20261030, 'session_ids': [], 'exclude_held': False, 'coresat_full': False}
WORKERS = 4
LABELS = {'likely', 'unlikely', 'uncertain'}
DUAL_KEYS = ('information_based_stop', 'information_evidence_ids', 'information_reason', 'low_return_based_stop', 'low_return_evidence_ids', 'low_return_reason')
SEMANTIC_BANS = ('patience', 'remaining time', 'every query', 'all possible queries', '耐心', '剩余时间', '所有查询')
TURN1_ASSERTIONS = ('repeatedly', 'several attempts', 'kept failing', 'continued blockage', '多次尝试', '反复失败', '一直失败')
TURN1_NEGATED_BLOCKAGE = ('无持续受阻', '没有持续受阻', '并未持续受阻')
BLOCK_MARKERS = ('insufficient_user_quota', '额度不足', 'model_not_found', 'No available channel', 'HTTP Error 401', 'HTTP Error 402', 'HTTP Error 403', 'HTTP Error 429')
PROTECTED = (ROOT / 'outputs' / 'stop_need_tracking' / 'dynamic_tiangong_pilot20_v1', ROOT / 'outputs' / 'stop_need_tracking' / 'dynamic_tiangong_main155_excluding_pilot20_v1', ROOT / 'outputs' / 'stop_need_tracking' / 'dynamic_thuir_main_155_v1', ROOT / 'outputs' / 'stop_need_tracking' / 'run_english_tiangong', ROOT / 'outputs' / 'stop_need_tracking' / 'run_english_thuir', ROOT / 'analysis' / 'stop_need_tracking' / 'run_english_tiangong', ROOT / 'analysis' / 'stop_need_tracking' / 'run_english_thuir', ROOT / 'outputs' / 'stop_need_tracking' / 'run_chinese_stop', ROOT / 'analysis' / 'stop_need_tracking' / 'run_chinese_stop', ROOT / 'outputs' / 'stop_need_tracking' / 'dual_path_or_noneed_zh_qwen_prompt2_sample20_v1', ROOT / 'analysis' / 'stop_need_tracking' / 'dual_path_or_noneed_zh_qwen_prompt2_sample20_v1', ROOT / 'outputs' / 'stop_need_tracking' / 'dual_path_or_noneed_zh_qwen_prompt3_sample20_v1', ROOT / 'analysis' / 'stop_need_tracking' / 'dual_path_or_noneed_zh_qwen_prompt3_sample20_v1', ROOT / 'outputs' / 'stop_need_tracking' / SAMPLE_REUSE, ROOT / 'analysis' / 'stop_need_tracking' / SAMPLE_REUSE, ROOT / 'outputs' / 'stop_need_tracking' / 'dual_path_or_noneed_zh_qwen_prompt5_sample20_v1', ROOT / 'analysis' / 'stop_need_tracking' / 'dual_path_or_noneed_zh_qwen_prompt5_sample20_v1', ROOT / 'outputs' / 'stop_need_tracking' / 'dual_path_or_noneed_zh_qwen_prompt6_sample20_v1', ROOT / 'analysis' / 'stop_need_tracking' / 'dual_path_or_noneed_zh_qwen_prompt6_sample20_v1', ROOT / 'outputs' / 'stop_need_tracking' / 'dual_path_or_noneed_zh_qwen_prompt7_sample20_v1', ROOT / 'analysis' / 'stop_need_tracking' / 'dual_path_or_noneed_zh_qwen_prompt7_sample20_v1', ROOT / 'outputs' / 'stop_need_tracking' / 'dual_path_or_noneed_zh_qwen_prompt8_sample20_v1', ROOT / 'analysis' / 'stop_need_tracking' / 'dual_path_or_noneed_zh_qwen_prompt8_sample20_v1', ROOT / 'outputs' / 'stop_need_tracking' / 'dual_path_or_noneed_zh_qwen_tcs20_v1', ROOT / 'analysis' / 'stop_need_tracking' / 'dual_path_or_noneed_zh_qwen_tcs20_v1', ROOT / 'outputs' / 'stop_need_tracking' / 'dual_path_or_noneed_zh_qwen_tcs20b_v1', ROOT / 'analysis' / 'stop_need_tracking' / 'dual_path_or_noneed_zh_qwen_tcs20b_v1', ROOT / 'outputs' / 'stop_need_tracking' / 'dual_path_or_noneed_zh_qwen_split_full_v1', ROOT / 'analysis' / 'stop_need_tracking' / 'dual_path_or_noneed_zh_qwen_split_full_v1')
HELD_OUT_THUIR = ('thuir_session_07489d4a9037988f6c90', 'thuir_session_09cdcafe819d132a7ad4', 'thuir_session_1c7bab0cad15b87fcf51', 'thuir_session_3499e4d703b1c247ee79', 'thuir_session_3e3fec4ce5dd860730a8', 'thuir_session_3e518cf81ff8cddf3c69', 'thuir_session_452396beb2e56e615c95', 'thuir_session_5b3a529378410b8691e4', 'thuir_session_6fc1258b83a627776aa9', 'thuir_session_71e0ef3ffaf9888e7a61', 'thuir_session_78a562e93191e4855b27', 'thuir_session_7b94db30104c8760ea18', 'thuir_session_909c2eff443e6dd10993', 'thuir_session_92e22c15a1ae6c271e03', 'thuir_session_96782b044268ea0da51a', 'thuir_session_b0435e2d14ffdbe7b576', 'thuir_session_da3437112268a15c16a5', 'thuir_session_e344af63ca9fddd5c1ef', 'thuir_session_e8e1d0d25a7b0dc89b6a', 'thuir_session_fc13fed6f7f6f2521f4b')
PILOT = PROTECTED[0]
REST = PROTECTED[1]
THUIR_OFFICIAL = PROTECTED[2]
PILOT_LIST = ROOT / 'analysis' / 'mg_m_s4_depth_transfer_pilot_v1' / 'sampling' / 'tiangong_selected_sessions.json'
REST_LIST = ROOT / 'analysis' / 'stop_need_tracking' / 'dynamic_tiangong_main155_excluding_pilot20_v1' / 'session_list.json'
RUN = {'model': '', 'host': ''}
_EVAL_LOCK = threading.Lock()

def refuse_protected_write(path: Path) -> None:
    resolved = path.resolve()
    for protected in PROTECTED:
        root = protected.resolve()
        if resolved == root or root in resolved.parents:
            raise RuntimeError(f'refusing to write into protected results: {root}')

def experiment_name() -> str:
    if SAMPLE['coresat_full']:
        return CORESAT_FULL_EXPERIMENT
    if SAMPLE['n']:
        tag = 'b' if SAMPLE['exclude_held'] else ''
        return f"dual_path_or_noneed_zh_qwen_tcs{SAMPLE['n']}{tag}_v1"
    return EXPERIMENT

def output_dirs(dataset: str) -> tuple[Path, Path]:
    output = ROOT / 'outputs' / 'stop_need_tracking' / experiment_name() / dataset
    analysis = ROOT / 'analysis' / 'stop_need_tracking' / experiment_name() / dataset
    refuse_protected_write(output)
    refuse_protected_write(analysis)
    return (output, analysis)

def chinese_char_count(text: str) -> int:
    return len(re.findall('[\\u4e00-\\u9fff]', text))

def reason_within_limit(reason: str) -> bool:
    """One sentence: at most 35 Chinese characters and at most 25 English words."""
    if not isinstance(reason, str) or dual_sentence_count(reason) != 1:
        return False
    cjk = chinese_char_count(reason)
    english_words = re.findall("[A-Za-z0-9]+(?:'[A-Za-z]+)?", reason)
    if cjk > 35 or len(english_words) > 25:
        return False
    return cjk > 0 or len(english_words) > 0

def turn1_invents_blockage(reason: str) -> bool:
    """Reject a first-turn claim of continued blockage, not a denial of it."""
    text = str(reason or '').lower()
    if any((term in text for term in TURN1_ASSERTIONS)):
        return True
    if '持续受阻' not in text:
        return False
    denied = text
    for phrase in TURN1_NEGATED_BLOCKAGE:
        denied = denied.replace(phrase, '')
    return '持续受阻' in denied

def parse_dual_zh(raw_text: str, allowed_ids: set[str]) -> dict[str, Any]:
    payload, repaired = parse_json_object(raw_text)
    errors: list[str] = []
    if payload is None:
        return {'parse_success': False, 'errors': ['root:not_json_object'], 'output': None, 'predicted_stop': None, 'decision': None, 'format_repair_used': False}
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
        if not reason_within_limit(reason):
            errors.append(f'{reason_key}:not_one_sentence_within_bilingual_limit')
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

def parser_self_check() -> None:
    allowed = {'obs:demo:1:t01:query'}
    short = {'information_based_stop': 'uncertain', 'information_evidence_ids': [], 'information_reason': '当前结果没有给出可核对的具体答案。', 'low_return_based_stop': 'likely', 'low_return_evidence_ids': ['obs:demo:1:t01:query'], 'low_return_reason': '这一轮查询没有带来可继续追踪的结果。'}
    parsed = parse_dual_zh(json.dumps(short, ensure_ascii=False), allowed)
    if parsed['decision'] != 'STOP' or not parsed['parse_success']:
        raise RuntimeError(f'parser self-check failed on a legal OR stop: {parsed}')
    short['information_reason'] = '停' * 36
    too_long = parse_dual_zh(json.dumps(short, ensure_ascii=False), allowed)
    if too_long['parse_success']:
        raise RuntimeError('parser accepted a reason longer than 35 Chinese characters')
    short['information_reason'] = 'The clicked result does not answer the question.'
    english = parse_dual_zh(json.dumps(short, ensure_ascii=False), allowed)
    if not english['parse_success']:
        raise RuntimeError(f'parser rejected a short English reason: {english}')
    short['information_reason'] = ' '.join(['word'] * 26) + '.'
    too_many_words = parse_dual_zh(json.dumps(short, ensure_ascii=False), allowed)
    if too_many_words['parse_success']:
        raise RuntimeError('parser accepted an English reason longer than 25 words')
    if programmatic_or('uncertain', 'unlikely') != 'CONTINUE':
        raise RuntimeError('programmatic OR drifted')
    if turn1_invents_blockage('首轮已有相关点击，无持续受阻历史。'):
        raise RuntimeError('a denial of continued blockage was treated as invented history')
    if not turn1_invents_blockage('用户持续受阻，因此结束搜索。'):
        raise RuntimeError('an asserted blockage history was accepted')

def thuir_coresat_active(dataset: str) -> bool:
    return dataset == 'thuir' and bool(SAMPLE['n'] or SAMPLE['coresat_full'])

def use_dataset_prompt(dataset: str) -> None:
    global PROMPT
    if thuir_coresat_active(dataset):
        PROMPT = THUIR_CORESAT_PROMPT
    else:
        PROMPT = DATASET_PROMPTS[dataset]

def prompt_contract(dataset: str) -> dict[str, Any]:
    use_dataset_prompt(dataset)
    if not PROMPT.is_file():
        raise FileNotFoundError(PROMPT)
    text = PROMPT.read_text(encoding='utf-8')
    if '{current_need_state}' in text:
        raise RuntimeError('Chinese prompt contains a need placeholder; this run expects the supplied NoNeed text and will not edit it')
    missing = [key for key in PLACEHOLDERS if '{' + key + '}' not in text]
    if missing:
        raise RuntimeError(f'Chinese prompt is missing placeholders: {missing}')
    digest = sha256_file(PROMPT)
    if thuir_coresat_active(dataset):
        if digest != THUIR_CORESAT_SHA:
            raise RuntimeError(f'THUIR coresat prompt sha {digest} does not match the selected version')
    elif digest != EXPECTED_PROMPT_SHA[dataset]:
        raise RuntimeError(f'{dataset} prompt sha {digest} does not match the selected version')
    return {'prompt_path': PROMPT.relative_to(ROOT).as_posix(), 'prompt_sha256': digest, 'prompt_edited': False}

def load_dataset(dataset: str) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Path]]:
    if dataset == 'tiangong':
        pilot_raw, pilot_audit = load_tiangong_from_list(PILOT_LIST)
        rest_raw, rest_audit = load_tiangong_from_list(REST_LIST)
        pilot_ids = set(pilot_audit['session_ids_sorted'])
        rest_ids = set(rest_audit['session_ids_sorted'])
        if pilot_ids & rest_ids:
            raise RuntimeError('official TianGong session lists overlap')
        projected, projection = project_rows(pilot_raw + rest_raw)
        official = {sid: PILOT for sid in pilot_ids}
        official.update({sid: REST for sid in rest_ids})
        audit = {'dataset_id': 'tiangong_qref', 'formal_name': 'TianGong', 'n_sessions': len(official), 'n_turns': len(projected), 'projection': projection}
        if audit['n_sessions'] != 155 or audit['n_turns'] != 449:
            raise RuntimeError(f'unexpected TianGong coverage: {audit}')
        return (projected, audit, official)
    if dataset == 'thuir':
        raw, audit = load_thuir_main_rows()
        projected, projection = project_rows(raw)
        if audit['n_sessions'] != 155 or audit['n_turns'] != 554 or len(projected) != 554:
            raise RuntimeError(f"unexpected THUIR coverage: {audit['n_sessions']} sessions, {len(projected)} turns")
        official = {str(row['session_id']): THUIR_OFFICIAL for row in projected}
        wrapped = {'dataset_id': audit['dataset_id'], 'formal_name': audit['formal_name'], 'n_sessions': 155, 'n_turns': 554, 'projection': projection}
        return (projected, wrapped, official)
    raise ValueError(dataset)

def apply_sample(rows: list[dict[str, Any]], official: dict[str, Path]) -> tuple[list[dict[str, Any]], dict[str, Path]]:
    if not SAMPLE['n']:
        SAMPLE['session_ids'] = []
        return (rows, official)
    population = sorted({str(row['session_id']) for row in rows})
    if SAMPLE['exclude_held']:
        held = set(HELD_OUT_THUIR)
        missing = held - set(population)
        if missing:
            raise RuntimeError(f'held-out sessions missing from population: {sorted(missing)}')
        population = [sid for sid in population if sid not in held]
    if SAMPLE['n'] > len(population):
        raise RuntimeError(f"sample {SAMPLE['n']} exceeds {len(population)} sessions")
    chosen = sorted(random.Random(SAMPLE['seed']).sample(population, SAMPLE['n']))
    SAMPLE['session_ids'] = chosen
    chosen_set = set(chosen)
    filtered = [row for row in rows if str(row['session_id']) in chosen_set]
    return (filtered, {sid: official[sid] for sid in chosen})

def saved_need(official_dir: Path, session_id: str, turn_position: int) -> dict[str, Any] | None:
    checkpoint = _read_checkpoint(need_checkpoint_path(official_dir, session_id, turn_position))
    legal = first_legal_attempt(checkpoint)
    output = (legal or {}).get('parsed', {}).get('output')
    if not isinstance(output, dict):
        return None
    return public_need_record(output)

def render_chinese(observable: dict[str, Any]) -> str:
    template = PROMPT.read_text(encoding='utf-8')
    missing = [key for key in PLACEHOLDERS if key not in observable]
    if missing:
        raise ValueError(f'missing prompt fields: {missing}')

    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        value = observable[key]
        if key == 'task_description':
            return str(value)
        return json_pretty(value)
    rendered = re.sub('\\{(' + '|'.join(PLACEHOLDERS) + ')\\}', replace, template)
    leftover = re.findall('\\{(' + '|'.join(PLACEHOLDERS) + ')\\}', rendered)
    if leftover:
        raise ValueError(f'unresolved prompt placeholders: {leftover}')
    leaked = [marker for marker in PROMPT_LEAK_MARKERS if rendered.count(marker) > template.count(marker)]
    if leaked:
        raise ValueError(f'rendered prompt contains leak markers: {leaked}')
    return rendered

def build_pack(row: dict[str, Any], config: dict[str, Any]) -> tuple[dict[str, Any], set[str]]:
    registry = build_registry(row)
    observable = stop_observable(row, None, mask_unclicked=False, registry=registry)
    if observable.get('current_need_state') is not None:
        raise RuntimeError(f'{sample_id(row)} Dual-NoNeed observable is not null')
    prompt = render_chinese(observable)
    if '{current_need_state}' in prompt or 'Current need record:' in prompt:
        raise RuntimeError(f'need slot leaked into Chinese prompt for {sample_id(row)}')
    if 'stop_label' in prompt:
        raise RuntimeError(f'stop label leaked into prompt for {sample_id(row)}')
    meta = prompt_meta(PROMPT, prompt, observable)
    pack = request_pack(prompt, observable, meta, model=RUN['model'], stage='stop_decision', condition=CONDITION, config=config)
    return (pack, observable_evidence_ids(observable))

def experiment_config(dataset: str, audit: dict[str, Any], prompt_info: dict[str, Any]) -> dict[str, Any]:
    config = {'method': METHOD, 'experiment': experiment_name(), 'method_id': 'dual_path_or_v1', 'condition': CONDITION, 'dataset': dataset, 'dataset_id': audit['dataset_id'], 'formal_name': audit['formal_name'], 'need_rule': 'no need record is rendered; the Chinese prompt has no current_need_state slot and was not edited', 'decision_rule': 'programmatic_OR_likely', 'reason_rule': 'one sentence; at most 35 Chinese characters and at most 25 English words', 'model': MODEL, 'model_alias': 'model1', 'reasoning_effort_recorded_in_request_pack': INFERENCE['reasoning_effort'], 'reasoning_effort_sent_to_provider': None, 'inference_http': {key: INFERENCE[key] for key in ('temperature', 'stream', 'max_tokens', 'max_retries', 'timeout_seconds')}, 'need_update_called': False, 'stored_decision_is_raw': True, 'failed_call_not_filled_as_continue': True, 'no_first_turn_mask': True, 'does_not_replace_frozen_dynamic': True, 'does_not_overwrite_english_dual_path_outputs': True, 'prompt': prompt_info, 'sample_sessions': SAMPLE['n'] or None, 'sample_seed': SAMPLE['seed'] if SAMPLE['n'] else None, 'sample_excludes_held_out_probe': bool(SAMPLE['exclude_held']) if SAMPLE['n'] else None, 'sample_session_ids': list(SAMPLE['session_ids']) if SAMPLE['n'] else None}
    if SAMPLE['coresat_full']:
        config['thuir_coresat_full'] = True
        config['coresat_reused_from'] = list(CORESAT_REUSE)
    config['config_hash'] = sha256_json({key: value for key, value in config.items() if key != 'config_hash'})
    return config

def noneed_audit(rows: list[dict[str, Any]], official: dict[str, Path], config: dict[str, Any]) -> dict[str, Any]:
    checked = 0
    for row in rows:
        sid = str(row['session_id'])
        need = saved_need(official[sid], sid, int(row['turn_position']))
        if need is None or not need.get('session_need'):
            raise RuntimeError(f"official need missing for absence audit {sid} t{row['turn_position']}")
        pack, _allowed = build_pack(row, config)
        if str(need['session_need']) in pack['prompt']:
            raise RuntimeError(f"Dual-NoNeed retained need-record text for {sid} t{row['turn_position']}")
        checked += 1
    return {'turns_checked_against_official_need_text': checked, 'need_text_absent': True, 'need_update_called': False}

def blocked(result: dict[str, Any]) -> bool:
    transport = result.get('transport') or {}
    blob = ' '.join((str(transport.get(key) or '') for key in ('error_type', 'error_message', 'error_body_excerpt')))
    return any((marker in blob for marker in BLOCK_MARKERS))

def checkpoint_from_attempt(row: dict[str, Any], pack: dict[str, Any], attempt: dict[str, Any], attempts: list[dict[str, Any]], status: str, api_called: bool) -> dict[str, Any]:
    parsed = attempt.get('parsed') or {}
    decision = parsed.get('decision')
    predicted = parsed.get('predicted_stop')
    return {'method': METHOD, 'experiment': experiment_name(), 'method_id': 'dual_path_or_v1', 'stage': 'stop_decision', 'condition': CONDITION, 'target_id': sample_id(row), 'session_id': str(row['session_id']), 'turn_position': int(row['turn_position']), 'true_stop': int(row['stop_label']), 'status': status, 'cache_binding': pack['binding'], 'prompt_meta': pack['prompt_meta'], 'request_payload': pack['request_payload'], 'complete_request_id': pack['complete_request_id'], 'current_need_state': None, 'need_record_source_turn': None, 'need_update_called': False, 'attempts': attempts, 'raw_response': attempt.get('raw_response'), 'transport': attempt.get('transport') or {}, 'parsed': parsed, 'decision': decision, 'predicted_stop': predicted, 'parse_success': bool(parsed.get('parse_success')), 'filled_as_continue': False, 'stop_does_not_write_need_state': True, 'api_called': api_called, 'generation_model': RUN['model']}

def generate_one(row: dict[str, Any], *, config: dict[str, Any], client: FlashCompatibleClient, output: Path, stop_now: threading.Event) -> tuple[dict[str, Any] | None, str]:
    target = sample_id(row)
    path = stop_checkpoint_path(output, CONDITION, target)
    refuse_protected_write(path)
    pack, allowed = build_pack(row, config)
    old = _read_checkpoint(path)
    if old is not None:
        reusable, reason = _checkpoint_reusable(old, pack['binding'])
        if not reusable:
            raise RuntimeError(f'stop checkpoint mismatch {target}: {reason}')
        if first_legal_attempt(old) is not None:
            return (old, 'skipped_legal')
    if stop_now.is_set():
        return (None, 'not_started')
    result = _call_model(client, pack['prompt'])
    raw_text = str(result.get('raw_response') or '')
    if result['success']:
        parsed = parse_dual_zh(raw_text, allowed)
        if parsed.get('parse_success') and int(row['turn_position']) == 1:
            reason = str((parsed.get('output') or {}).get('low_return_reason') or '').lower()
            if turn1_invents_blockage(reason):
                parsed = {'parse_success': False, 'errors': ['turn1_invented_blockage_history'], 'output': parsed.get('output'), 'predicted_stop': None, 'decision': None, 'format_repair_used': parsed.get('format_repair_used', False)}
    else:
        parsed = {'parse_success': False, 'errors': ['skipped_parse_after_transport_failure'], 'output': None, 'predicted_stop': None, 'decision': None}
    attempt = {'attempt_index': len((old or {}).get('attempts') or []) + 1, 'raw_response': raw_text, 'transport': result['transport'], 'parsed': parsed, 'generation_model': RUN['model']}
    attempts = list((old or {}).get('attempts') or [])
    attempts.append(attempt)
    legal = first_legal_attempt({'attempts': attempts, 'parsed': parsed, 'transport': result['transport'], 'raw_response': raw_text})
    chosen = legal or attempt
    status = 'ok' if legal else 'transport_failure' if not result['success'] else 'parse_failure'
    checkpoint = checkpoint_from_attempt(row, pack, chosen, attempts, status, True)
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(path, checkpoint)
    if legal:
        return (checkpoint, 'api_success')
    if blocked(result):
        stop_now.set()
        return (checkpoint, 'blocked')
    return (checkpoint, 'failed_kept')

def collect_records(rows: list[dict[str, Any]], output: Path) -> list[dict[str, Any]]:
    records = []
    for row in rows:
        target = sample_id(row)
        checkpoint = _read_checkpoint(stop_checkpoint_path(output, CONDITION, target))
        legal = first_legal_attempt(checkpoint) if checkpoint else None
        output_fields = (legal or {}).get('parsed', {}).get('output') if legal else None
        decision = (legal or {}).get('parsed', {}).get('decision') if legal else None
        predicted = (legal or {}).get('parsed', {}).get('predicted_stop') if legal else None
        if predicted is None and decision in {'STOP', 'CONTINUE'}:
            predicted = int(decision == 'STOP')
        records.append({'method': 'dual_path_or_v1', 'experiment': experiment_name(), 'condition': CONDITION, 'target_id': target, 'session_id': str(row['session_id']), 'turn_position': int(row['turn_position']), 'parse_success': legal is not None, 'predicted_stop': predicted if predicted in {0, 1} else None, 'decision': decision, 'true_stop': int(row['stop_label']), 'filled_as_continue': False, 'generation_model': RUN['model'], 'information_based_stop': output_fields.get('information_based_stop') if isinstance(output_fields, dict) else None, 'low_return_based_stop': output_fields.get('low_return_based_stop') if isinstance(output_fields, dict) else None})
    return records

def write_evaluation(dataset: str, rows: list[dict[str, Any]], output: Path, analysis: Path) -> dict[str, Any]:
    expected: dict[str, int] = {}
    for row in rows:
        expected[str(row['session_id'])] = expected.get(str(row['session_id']), 0) + 1
    records = collect_records(rows, output)
    metrics = condition_metrics(records, expected_turns_by_session=expected)
    timing = metrics['session_timing_on_complete_successes']
    summary = {'experiment': experiment_name(), 'dataset': dataset, 'condition': CONDITION, 'model': RUN['model'], 'generation_complete': bool(records) and all((item.get('parse_success') and item.get('predicted_stop') in {0, 1} for item in records)), 'stored_decision': 'raw STOP/CONTINUE', 'no_first_turn_mask': True, 'does_not_replace_frozen_dynamic': True, 'coverage': metrics['coverage'], 'turn_metrics_on_successes': metrics['turn_metrics_on_successes'], 'session_timing_on_complete_successes': {key: value for key, value in timing.items() if key != 'examples'}, 'n_complete_sessions': metrics['n_complete_sessions'], 'incomplete_session_count': len(metrics['incomplete_session_ids'])}
    for directory in (output, analysis):
        refuse_protected_write(directory)
        directory.mkdir(parents=True, exist_ok=True)
        write_jsonl(directory / 'predictions_dual_noneed.jsonl', records)
        write_json(directory / 'metrics.json', summary)
    return summary

def preflight(dataset: str) -> dict[str, Any]:
    parser_self_check()
    prompt_info = prompt_contract(dataset)
    rows, audit, official = load_dataset(dataset)
    rows, official = apply_sample(rows, official)
    audit = dict(audit)
    audit['n_sessions'] = len({str(row['session_id']) for row in rows})
    audit['n_turns'] = len(rows)
    config = experiment_config(dataset, audit, prompt_info)
    audit_result = noneed_audit(rows, official, config)
    sample_pack, _allowed = build_pack(rows[0], config)
    return {'api_called': False, 'dataset': dataset, 'n_sessions': audit['n_sessions'], 'n_turns': audit['n_turns'], 'condition': CONDITION, 'model': RUN['model'], 'host': RUN['host'], 'prompt': prompt_info, 'need_audit': audit_result, 'sample_target': sample_id(rows[0]), 'projection': audit['projection'], 'safe_to_generate': True, 'config_hash': config['config_hash'], 'sample_session_ids': list(SAMPLE['session_ids']), 'sample_seed': SAMPLE['seed'] if SAMPLE['n'] else None}

def reuse_source_names(dataset: str) -> list[str]:
    if SAMPLE['coresat_full'] and dataset == 'thuir':
        return list(CORESAT_REUSE)
    return [DATASET_REUSE[dataset]]

def reuse_sample_checkpoints(dataset: str, output: Path, config_hash: str) -> int:
    """Copy legal sample checkpoints for this dataset's prompt without a new API call.

    The sample binding differs only by config_hash. The rendered prompt and request
    payload stay as stored. Source checkpoints are not modified.
    """
    prompt_sha = sha256_file(PROMPT)
    seen: dict[str, str] = {}
    reused = 0
    for source_name in reuse_source_names(dataset):
        source = ROOT / 'outputs' / 'stop_need_tracking' / source_name / dataset / 'checkpoints' / 'stop' / CONDITION
        if not source.is_dir():
            raise RuntimeError(f'missing sample checkpoints for {dataset}: {source}')
        for path in sorted(source.glob('*.json')):
            if path.name in seen:
                raise RuntimeError(f'duplicate checkpoint {path.name} in {seen[path.name]} and {source_name}')
            seen[path.name] = source_name
            payload = json.loads(path.read_text(encoding='utf-8'))
            binding = payload.get('cache_binding')
            if first_legal_attempt(payload) is None or not isinstance(binding, dict):
                continue
            if binding.get('prompt_file_sha256') != prompt_sha:
                raise RuntimeError(f'sample checkpoint prompt does not match the current prompt: {path.name}')
            dest = output / 'checkpoints' / 'stop' / CONDITION / path.name
            refuse_protected_write(dest)
            if dest.is_file():
                reused += 1
                continue
            copied = dict(payload)
            copied['cache_binding'] = dict(binding)
            copied['cache_binding']['config_hash'] = config_hash
            copied['experiment'] = experiment_name()
            copied['reused_from_experiment'] = source_name
            copied['reused_from_config_hash'] = binding.get('config_hash')
            dest.parent.mkdir(parents=True, exist_ok=True)
            _atomic_json(dest, copied)
            reused += 1
    return reused

def assert_reused_bindings(rows: list[dict[str, Any]], output: Path, config: dict[str, Any]) -> int:
    checked = 0
    for row in rows:
        path = stop_checkpoint_path(output, CONDITION, sample_id(row))
        old = _read_checkpoint(path)
        if old is None or not old.get('reused_from_experiment'):
            continue
        pack, _allowed = build_pack(row, config)
        reusable, reason = _checkpoint_reusable(old, pack['binding'])
        if not reusable:
            raise RuntimeError(f'reused checkpoint is not reusable for {sample_id(row)}: {reason}')
        checked += 1
    return checked

def generate(dataset: str) -> dict[str, Any]:
    prompt_info = prompt_contract(dataset)
    rows, audit, official = load_dataset(dataset)
    rows, official = apply_sample(rows, official)
    audit = dict(audit)
    audit['n_sessions'] = len({str(row['session_id']) for row in rows})
    audit['n_turns'] = len(rows)
    config = experiment_config(dataset, audit, prompt_info)
    noneed_audit(rows, official, config)
    output, analysis = output_dirs(dataset)
    output.mkdir(parents=True, exist_ok=True)
    analysis.mkdir(parents=True, exist_ok=True)
    reused = 0 if SAMPLE['n'] else reuse_sample_checkpoints(dataset, output, config['config_hash'])
    checked = 0 if SAMPLE['n'] else assert_reused_bindings(rows, output, config)
    expected_reuse = {'tiangong': 64, 'thuir': CORESAT_REUSE_TURNS if SAMPLE['coresat_full'] else 73}
    if not SAMPLE['n'] and checked != expected_reuse[dataset]:
        raise RuntimeError(f'{dataset} reused {checked} checkpoints, expected {expected_reuse[dataset]}')
    print(json.dumps({'dataset': dataset, 'reused_sample_checkpoints': reused, 'reused_bindings_checked': checked, 'turns': len(rows)}, ensure_ascii=False), flush=True)
    write_json(output / 'config_snapshot.json', {'provider': {'model': RUN['model'], 'host': RUN['host'], 'model_alias': 'model1'}, 'condition': CONDITION, 'prompt': prompt_info, 'inference_recorded_in_request_pack': dict(INFERENCE), 'reasoning_effort_sent_to_provider': None, 'config': config})
    client = FlashCompatibleClient(activate_alias('model1')[0])
    counts = {'api_success': 0, 'skipped_legal': 0, 'failed_kept': 0, 'blocked': 0, 'not_started': 0}
    stop_now = threading.Event()
    done = 0
    total = len(rows)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(generate_one, row, config=config, client=client, output=output, stop_now=stop_now): sample_id(row) for row in rows}
        for future in as_completed(futures):
            _checkpoint, kind = future.result()
            counts[kind] = counts.get(kind, 0) + 1
            done += 1
            if done % 20 == 0 or stop_now.is_set() or done == total:
                progress = {'dataset': dataset, 'condition': CONDITION, 'stop_targets_seen': done, 'stop_targets_expected': total, 'counts': counts, 'workers': WORKERS, 'stopped': stop_now.is_set()}
                with _EVAL_LOCK:
                    write_json(output / 'progress.json', progress)
                    print(json.dumps(progress, ensure_ascii=False), flush=True)
    summary = write_evaluation(dataset, rows, output, analysis)
    summary['counts'] = counts
    summary['reused_sample_checkpoints'] = reused
    summary['stopped'] = stop_now.is_set()
    write_json(output / 'run_summary.json', summary)
    write_json(analysis / 'run_summary.json', summary)
    return summary

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('check', 'run'), required=True)
    parser.add_argument('--dataset', choices=('tiangong', 'thuir', 'both'), required=True)
    parser.add_argument('--sessions', type=int, default=0)
    parser.add_argument('--seed', type=int, default=20261030)
    parser.add_argument('--exclude-held', action='store_true')
    parser.add_argument('--coresat-full', action='store_true')
    args = parser.parse_args()
    if args.sessions < 0:
        raise RuntimeError('--sessions must be non-negative')
    if args.exclude_held and args.dataset != 'thuir':
        raise RuntimeError('--exclude-held is only defined for the THUIR coresat probe')
    if args.coresat_full and (args.dataset != 'thuir' or args.sessions):
        raise RuntimeError('--coresat-full runs the full THUIR set with the coresat prompt')
    SAMPLE['n'] = args.sessions
    SAMPLE['seed'] = args.seed
    SAMPLE['exclude_held'] = args.exclude_held
    SAMPLE['coresat_full'] = args.coresat_full
    provider, public = activate_alias('model1')
    if provider.model != MODEL:
        raise RuntimeError(f'model1 resolved to {provider.model}, expected {MODEL}')
    RUN['model'] = provider.model
    RUN['host'] = urlparse(provider.base_url).netloc
    public['host'] = RUN['host']
    datasets = ('tiangong', 'thuir') if args.dataset == 'both' else (args.dataset,)
    if args.mode == 'check':
        summaries = [preflight(dataset) for dataset in datasets]
        for dataset, summary in zip(datasets, summaries):
            _output, analysis = output_dirs(dataset)
            analysis.mkdir(parents=True, exist_ok=True)
            write_json(analysis / 'check_summary.json', summary)
        print(json.dumps(summaries if len(summaries) > 1 else summaries[0], ensure_ascii=False, indent=2))
        return
    exit_code = 0
    for dataset in datasets:
        summary = generate(dataset)
        print(json.dumps({'dataset': dataset, 'counts': summary['counts'], 'generation_complete': summary['generation_complete'], 'stopped': summary['stopped'], 'turn_metrics_on_successes': summary['turn_metrics_on_successes'], 'session_timing_on_complete_successes': summary['session_timing_on_complete_successes']}, ensure_ascii=False, indent=2))
        if summary['stopped']:
            raise SystemExit(2)
        if not summary['generation_complete']:
            exit_code = 2
    if exit_code:
        raise SystemExit(exit_code)
if __name__ == '__main__':
    main()
