from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Dynamic-only stop runs on frozen external replay sets.

This entry does not call ``process_session``. That loop still applies the
anti-early-stop arbiter and skips later turns after a final STOP. The paper
Dynamic protocol keeps every recorded turn, writes raw STOP/CONTINUE, and
does not fill a failure as CONTINUE.
"""
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from simulation.click.transfer_replay import TASK_UNAVAILABLE
from utils.hashing import sha256_file, sha256_json
from utils.io import read_json, read_jsonl, write_json, write_jsonl
from data.adapter import sample_id
from data.prompt_views import clean_text
from simulation.stop.encoding import PROMPT_LEAK_MARKERS, build_registry, need_observable, stop_observable
from simulation.stop.evaluate import condition_metrics
from simulation.stop.prompt_builder import NEED_PROMPT_PATH, STOP_PROMPT_PATH, build_need_prompt, build_stop_prompt, inspect_stop_prompt_contract
from simulation.stop.runner import DEFAULT_ENV_FILE, INFERENCE, METHOD, assert_not_protected_output, classify_error, first_legal_attempt, generate_need_turn, generate_stop_turn, load_method_config, need_checkpoint_path, need_success, stop_checkpoint_path, write_need_blocked, write_prompt, _provider, _read_checkpoint
ROOT = __import__('project_paths').ROOT
CONDITION = 'dynamic'
EXPECTED_NEED_SHA256 = '0fd4806adb1ecd592da27c61f5791970acff858bdd12b54523ee0c52a2f9313e'
EXPECTED_STOP_SHA256 = '649652d73840ea036df996bbba652470d6de2b23b8d2f742ae42e9d8c625f205'
EXPECTED_INFERENCE = {'temperature': 0, 'stream': True, 'max_tokens': 2200, 'max_retries': 3, 'timeout_seconds': 120, 'reasoning_effort': 'low'}
EXPECTED_MODEL = 'gpt-5.5'
THUIR_ADAPTER = ROOT / 'data' / 'processed' / 'thuir_usefulness_top10_v2' / 'thuir_module_top10_safe_unified_v1.jsonl'
THUIR_MANIFEST = ROOT / 'outputs' / 'evaluation' / 'tiangong155_thuir155_usimagent_aligned_v1' / 'preflight_v2' / 'final_target_manifest.jsonl'
THUIR_SELECTION_CODE = 'scripts/full_session_sequence/run_full_session_sequence_preflight_v1.py:_valid_complete_session'
THUIR_EXPECTED_SESSIONS = 155
THUIR_EXPECTED_TURNS = 554
THUIR_OUTPUT = ROOT / 'outputs' / 'stop_need_tracking' / 'dynamic_thuir_main_155_v1'
THUIR_ANALYSIS = ROOT / 'analysis' / 'stop_need_tracking' / 'dynamic_thuir_main_155_v1'
TIANGONG_MAIN_ADAPTER = ROOT / 'outputs' / 'sampling' / 'tiangong_155_stratified_random_v1' / 'selected_turns_unified.jsonl'
TIANGONG_STRICT_ADAPTER = ROOT / 'data/preparation/tiangong_qref/artifacts/processed/tiangong_qref_strict_complete_4to10_v1.jsonl'
TIANGONG_EXPANDED_ADAPTER = ROOT / 'analysis' / 'mg_expanded_development_v1' / 'data' / 'new_tiangong_s31.jsonl'
TIANGONG_ADAPTERS = (('tiangong_main_155', TIANGONG_MAIN_ADAPTER), ('tiangong_strict_complete_4to10', TIANGONG_STRICT_ADAPTER), ('tiangong_expanded_development_slice', TIANGONG_EXPANDED_ADAPTER))
TIANGONG_CANDIDATE_AUDIT = ROOT / 'analysis' / 'stop_need_tracking' / 'dynamic_tiangong_candidate_audit_v1'
USERSTUDY_SPLIT = ROOT / 'data' / 'splits' / 'session_split_userstudy_qge2_v1.json'
NEED_TRACKING_DEV_SESSIONS = ROOT / 'experiments' / 'stop_need_tracking' / 'frozen_v1' / 'inventories' / 'session_ids.json'
THUIR_PILOT20 = ROOT / 'analysis' / 'mg_m_s4_depth_transfer_pilot_v1' / 'sampling' / 'thuir_selected_sessions.json'
TIANGONG_CANDIDATES = ({'candidate_id': 'formal_batch1_runner_order_20', 'path': ROOT / 'outputs' / 'cross_dataset_transfer' / 'tiangong_gpt-5.5_final_only_manifest_v2' / 'batch_001_20_sessions' / 'selected_sessions.json', 'id_field': 'session_ids_in_order', 'declared_adapter': 'tiangong_strict_complete_4to10', 'role': 'first 20 sessions in the frozen formal runner order of the strict-complete adapter; a batch, not the full external set'}, {'candidate_id': 's4_depth_transfer_pilot_seed_20260912', 'path': ROOT / 'analysis' / 'mg_m_s4_depth_transfer_pilot_v1' / 'sampling' / 'tiangong_selected_sessions.json', 'id_field': 'selected_session_ids_sorted', 'declared_adapter': 'tiangong_main_155', 'role': '20 sessions drawn with random.Random(20260912) from the 155; used by the S4 depth-transfer pilot and the task-missing fill pilot'}, {'candidate_id': 'dynamic_probe_file_order_10', 'path': ROOT / 'analysis' / 'stop_need_tracking' / 'tiangong10_dynamic_v1' / 'SESSION_MANIFEST.json', 'id_field': 'session_ids', 'declared_adapter': 'tiangong_expanded_development_slice', 'role': '10 sessions, file-order prefix of the expanded-development TianGong slice; already used for a Dynamic probe; not 20'}, {'candidate_id': 'expanded_development_new_20', 'path': ROOT / 'analysis' / 'mg_expanded_development_v1' / 'sampling' / 'fixed_new_session_manifest.jsonl', 'id_field': 'jsonl_session_id', 'declared_adapter': 'tiangong_expanded_development_slice', 'role': '20 sessions sampled for expanded development after excluding the formal 155 and earlier pilots; not a frozen test list'})
EXTRA_PROTECTED_OUTPUTS = (ROOT / 'outputs' / 'stop_need_tracking' / 'development_v1', ROOT / 'outputs' / 'stop_need_tracking' / 'pilot_v1', ROOT / 'outputs' / 'stop_need_tracking' / 'tiangong10_dynamic_v1', ROOT / 'analysis' / 'stop_need_tracking' / 'development_v1', ROOT / 'analysis' / 'stop_need_tracking' / 'development_review_v1', ROOT / 'experiments' / 'stop_need_tracking' / 'frozen_v1', ROOT / 'experiments' / 'stop_direct_clip' / 'frozen_v1')
PROMPT_EXTRA_LEAK_TOKENS = ('click_labels', 'evaluation_only', 'task_satisfaction', 'query_satisfaction', 'question_answer')

def assert_external_output(output_dir: Path) -> None:
    assert_not_protected_output(output_dir)
    resolved = output_dir.resolve()
    for path in EXTRA_PROTECTED_OUTPUTS:
        root = path.resolve()
        if resolved == root or root in resolved.parents:
            raise ValueError(f'refusing to write into protected output: {path}')

def _group(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    order: list[str] = []
    for row in rows:
        sid = str(row['session_id'])
        if sid not in grouped:
            order.append(sid)
        grouped[sid].append(dict(row))
    for sid in order:
        grouped[sid].sort(key=lambda item: int(item['turn_position']))
    return {sid: grouped[sid] for sid in order}

def thuir_main_session(rows: Sequence[Mapping[str, Any]]) -> bool:
    """Same whole-session gate as the frozen thuir_main_155 view."""
    positions = [int(row['turn_position']) for row in rows]
    if positions != list(range(1, len(rows) + 1)):
        return False
    stops = [int(row['stop_label']) for row in rows]
    if stops != [0] * (len(rows) - 1) + [1]:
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

def load_thuir_main_rows(path: Path=THUIR_ADAPTER) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw = read_jsonl(path)
    grouped = _group(raw)
    selected: list[dict[str, Any]] = []
    session_ids: list[str] = []
    for sid, session_rows in grouped.items():
        if thuir_main_session(session_rows):
            session_ids.append(sid)
            selected.extend(session_rows)
    manifest_keys = {(str(row['session_id']), int(row['turn_position'])) for row in read_jsonl(THUIR_MANIFEST) if row.get('dataset_id') == 'thuir_usefulness_official_v1' and row.get('module') == 'stop'}
    selected_keys = {(str(row['session_id']), int(row['turn_position'])) for row in selected}
    audit = {'formal_name': 'THUIR Usefulness User Study Data', 'dataset_id': 'thuir_usefulness_official_v1', 'view': 'thuir_main_155', 'not_kdd19': True, 'adapter_path': str(path.relative_to(ROOT)).replace('\\', '/'), 'adapter_sha256': sha256_file(path), 'selection_code': THUIR_SELECTION_CODE, 'selection_rule': 'Whole sessions from the top-10 unified adapter whose turns are contiguous from 1, whose stop label is 0 until the last turn and 1 on the last turn, whose click and stop eligibility are true, whose query eligibility is true after turn 1, and whose stored SERP length is between 4 and 10. This is the existing thuir_main_155 gate, not a new sample.', 'frozen_stop_manifest': str(THUIR_MANIFEST.relative_to(ROOT)).replace('\\', '/'), 'frozen_stop_manifest_sha256': sha256_file(THUIR_MANIFEST), 'manifest_stop_targets_match': selected_keys == manifest_keys, 'n_sessions': len(session_ids), 'n_turns': len(selected), 'expected_sessions': THUIR_EXPECTED_SESSIONS, 'expected_turns': THUIR_EXPECTED_TURNS, 'session_ids_file_order': session_ids, 'session_ids_sorted': sorted(session_ids), 'session_ids_sorted_sha256': sha256_json(sorted(session_ids))}
    if not audit['manifest_stop_targets_match']:
        raise ValueError('THUIR strict sessions do not match the frozen stop-target manifest')
    if audit['n_sessions'] != THUIR_EXPECTED_SESSIONS or audit['n_turns'] != THUIR_EXPECTED_TURNS:
        raise ValueError(f"THUIR main view drifted: sessions={audit['n_sessions']} turns={audit['n_turns']}")
    return (selected, audit)

def _serp_rank_ok(stored: Sequence[Mapping[str, Any]]) -> bool:
    ranks = [item.get('result_rank') for item in stored]
    return ranks == list(range(1, len(ranks) + 1))

def _map_clicks(clicks: Sequence[Mapping[str, Any]] | None, stored: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    by_title_url: dict[tuple[Any, Any], list[int]] = defaultdict(list)
    for item in stored:
        by_title_url[item.get('title'), item.get('url')].append(int(item['result_rank']))
    mapped: list[dict[str, Any]] = []
    seen: set[int] = set()
    stats = {'duplicate_display_ranks_collapsed': 0, 'unresolved_clicks': 0}
    for click in clicks or []:
        if type(click.get('result_rank')) is int:
            display = int(click['result_rank'])
        elif type(click.get('rank')) is int:
            display = int(click['rank'])
        else:
            hits = by_title_url.get((click.get('title'), click.get('url'))) or []
            if len(hits) != 1:
                stats['unresolved_clicks'] += 1
                continue
            display = hits[0]
        if display not in set(range(1, len(stored) + 1)):
            stats['unresolved_clicks'] += 1
            continue
        if display in seen:
            stats['duplicate_display_ranks_collapsed'] += 1
            continue
        seen.add(display)
        mapped.append({'rank': display, 'title': click.get('title'), 'snippet': click.get('snippet'), 'url': click.get('url') if 'url' in click else None})
    return (mapped, stats)

def _stored_serp(stored: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not _serp_rank_ok(stored):
        raise ValueError('stored SERP result_rank is not the contiguous display order 1..K')
    items: list[dict[str, Any]] = []
    for item in stored:
        projected = {'rank': int(item['result_rank']) - 1, 'title': item.get('title'), 'snippet': item.get('snippet'), 'url': item.get('url') if 'url' in item else None}
        items.append(projected)
    return items

def project_session(session_rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Map one stored-SERP session onto the need-tracking row fields.

    Display rank is the dataset ``result_rank``. Clicks keep title, snippet, and
    url from the click record. A repeated click on the same display rank is
    collapsed because the encoder records each display rank once. Clicks that
    cannot be placed on the stored SERP are counted and are not given an
    invented result.
    """
    ordered = sorted(session_rows, key=lambda row: int(row['turn_position']))
    positions = [int(row['turn_position']) for row in ordered]
    if positions != list(range(1, len(ordered) + 1)):
        raise ValueError(f"{ordered[0]['session_id']} turn positions are not 1..n")
    projected_clicks: dict[int, list[dict[str, Any]]] = {}
    stats = {'duplicate_display_ranks_collapsed': 0, 'unresolved_clicks': 0, 'empty_stored_serp_turns': 0, 'task_unavailable_turns': 0, 'snippet_null_results': 0, 'click_label_set_mismatches': 0}
    for row in ordered:
        stored = list(row.get('stored_serp') or [])
        if not stored:
            stats['empty_stored_serp_turns'] += 1
            raise ValueError(f'{sample_id(row)} stored SERP is empty; refusing to invent results')
        current = (row.get('visible_history') or {}).get('current_observation') or {}
        clicks = current.get('clicked_results')
        if not isinstance(clicks, list):
            raise ValueError(f'{sample_id(row)} current clicked_results is not a list')
        mapped, click_stats = _map_clicks(clicks, stored)
        stats['duplicate_display_ranks_collapsed'] += click_stats['duplicate_display_ranks_collapsed']
        stats['unresolved_clicks'] += click_stats['unresolved_clicks']
        if 'click_labels' in row:
            labels = {int(rank) for rank in row.get('click_labels') or []}
            if {item['rank'] for item in mapped} != labels:
                stats['click_label_set_mismatches'] += 1
        projected_clicks[int(row['turn_position'])] = mapped
        stats['snippet_null_results'] += sum((item.get('snippet') is None for item in stored))
        if not clean_text(row.get('task'), clean_text(row.get('task_description'))):
            stats['task_unavailable_turns'] += 1
    if stats['unresolved_clicks'] or stats['click_label_set_mismatches']:
        raise ValueError(f"{ordered[0]['session_id']} click projection does not match stored SERP: {stats}")
    projected: list[dict[str, Any]] = []
    for row in ordered:
        position = int(row['turn_position'])
        history_turns = []
        for earlier in ordered:
            earlier_pos = int(earlier['turn_position'])
            if earlier_pos >= position:
                break
            history_turns.append({'turn_position': earlier_pos, 'query': earlier.get('current_query'), 'clicked_results': projected_clicks[earlier_pos]})
        task_text = clean_text(row.get('task'), clean_text(row.get('task_description')))
        projected.append({'dataset_id': row['dataset_id'], 'session_id': str(row['session_id']), 'turn_id': row.get('turn_id'), 'turn_position': position, 'task_description': task_text, 'current_query': row.get('current_query'), 'sanitized_observed_history_before_current_turn': {'turns': history_turns}, 'sanitized_stop_history_through_current_turn': {'observed_history_before_current_turn': history_turns, 'current_turn_observation': {'turn_position': position, 'query': row.get('current_query'), 'clicked_results': projected_clicks[position]}}, 'serp_results': _stored_serp(list(row.get('stored_serp') or [])), 'serp_result_count': len(row.get('stored_serp') or []), 'stop_label': int(row['stop_label'])})
    return (projected, stats)

def project_rows(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped = _group(rows)
    projected: list[dict[str, Any]] = []
    totals = {'duplicate_display_ranks_collapsed': 0, 'unresolved_clicks': 0, 'empty_stored_serp_turns': 0, 'task_unavailable_turns': 0, 'snippet_null_results': 0, 'click_label_set_mismatches': 0}
    for session_rows in grouped.values():
        session_projected, stats = project_session(session_rows)
        projected.extend(session_projected)
        for key in totals:
            totals[key] += int(stats[key])
    return (projected, totals)

def _placeholder_need(turn_position: int) -> dict[str, Any]:
    return {'session_need': f'offline-check turn {turn_position}', 'current_focus': 'offline-check', 'expected_answer': 'offline-check', 'uncertain_points': [], 'updates': []}

def offline_protocol_audit(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grouped = _group(rows)
    leaks: list[str] = []
    visited_plan: list[str] = []
    for sid, session_rows in grouped.items():
        previous = None
        session_plan: list[str] = []
        for index, row in enumerate(session_rows):
            registry = build_registry(row)
            need = need_observable(row, previous, registry)
            if int(row['turn_position']) == 1 and need['previous_need_state'] is not None:
                leaks.append(f'{sample_id(row)} first-turn previous_need_state is not null')
            if index > 0 and need['previous_need_state'] is None:
                leaks.append(f'{sample_id(row)} later turn lost the previous need record in the offline plan')
            need_prompt, _ = build_need_prompt(need)
            stop = stop_observable(row, _placeholder_need(int(row['turn_position'])), mask_unclicked=False, registry=build_registry(row))
            stop_prompt, _ = build_stop_prompt(stop)
            for prompt in (need_prompt, stop_prompt):
                for token in PROMPT_LEAK_MARKERS + PROMPT_EXTRA_LEAK_TOKENS:
                    if token in prompt:
                        leaks.append(f'{sample_id(row)} rendered prompt contains {token}')
                        break
            current = int(row['turn_position'])
            history_positions = [int(turn['turn_position']) for turn in need['query_click_history']['turns']]
            if history_positions[-1] != current or any((pos >= current for pos in history_positions[:-1])):
                leaks.append(f'{sample_id(row)} history is not a strict prefix')
            if stop['current_need_state'] is None:
                leaks.append(f'{sample_id(row)} dynamic stop observable dropped the need record')
            target = sample_id(row)
            visited_plan.append(target)
            session_plan.append(target)
            previous = _placeholder_need(current)
        if session_plan != [sample_id(row) for row in session_rows]:
            leaks.append(f'{sid} execution plan dropped a recorded turn')
    contract = inspect_stop_prompt_contract()
    prompt_hashes = {'need_prompt_sha256': sha256_file(NEED_PROMPT_PATH), 'stop_prompt_sha256': sha256_file(STOP_PROMPT_PATH)}
    if prompt_hashes['need_prompt_sha256'] != EXPECTED_NEED_SHA256:
        leaks.append('need prompt sha256 drifted')
    if prompt_hashes['stop_prompt_sha256'] != EXPECTED_STOP_SHA256:
        leaks.append('stop prompt sha256 drifted')
    if INFERENCE != EXPECTED_INFERENCE:
        leaks.append('inference constants drifted')
    return {'api_called': False, 'condition': CONDITION, 'conditions_not_run': ['direct', 'fixed', 'dynamic_masked'], 'arbiter_used': False, 'protection_turns_used': False, 'predicted_stop_truncates_recorded_prefix': False, 'failure_not_filled_as_continue': True, 'stop_decision_not_written_to_need_record': True, 'n_turns_planned': len(visited_plan), 'n_sessions_planned': len(grouped), 'unique_model_requests_if_every_need_succeeds': len(visited_plan) * 2, 'request_accounting': {'need_update_requests': len(visited_plan), 'stop_decision_requests': len(visited_plan), 'cache_hits_not_included': True, 'http_retries_not_included': True, 'blocked_turns_do_not_call_the_model': True}, 'prompt_hashes': prompt_hashes, 'prompt_contract': contract, 'inference': dict(INFERENCE), 'expected_model': EXPECTED_MODEL, 'model_checked_at_generate_from_env': True, 'task_unavailable_marker': TASK_UNAVAILABLE, 'leak_problems': leaks, 'safe_to_generate': not leaks}

def overlap_with_prior_use(session_ids: Sequence[str]) -> dict[str, Any]:
    wanted = set(session_ids)
    split = read_json(USERSTUDY_SPLIT)
    development = set((str(item) for item in split.get('development_session_ids') or []))
    heldout = set((str(item) for item in split.get('heldout_test_session_ids') or []))
    frozen = set((str(item) for item in read_json(NEED_TRACKING_DEV_SESSIONS).get('session_ids') or []))
    pilot = read_json(THUIR_PILOT20)
    pilot_ids = [str(item) for item in pilot.get('selected_session_ids_sorted') or []]
    return {'userstudy_qge2_development_overlap': sorted(wanted & development), 'userstudy_qge2_heldout_overlap': sorted(wanted & heldout), 'need_tracking_frozen_development_115_overlap': sorted(wanted & frozen), 'thuir_s4_depth_pilot_20': {'path': str(THUIR_PILOT20.relative_to(ROOT)).replace('\\', '/'), 'n_sessions': len(pilot_ids), 'overlap_session_ids': sorted(wanted & set(pilot_ids)), 'n_overlap': len(wanted & set(pilot_ids)), 'used_for': 'S4 depth-transfer pilot, task-context ABC pilot, and the traditional-stop comparison on this fixed 20. These sessions stay in the full test list.'}, 'dynamic_prompt_was_not_selected_on_these_sessions': True}

def external_config(dataset_audit: Mapping[str, Any], *, env_file: Path) -> dict[str, Any]:
    base = load_method_config(env_file=env_file)
    config = {**base, 'condition': CONDITION, 'conditions': [CONDITION], 'dataset_id': dataset_audit['dataset_id'], 'data_path': str((ROOT / dataset_audit['adapter_path']).resolve()), 'split_path': dataset_audit.get('frozen_stop_manifest') or dataset_audit.get('session_list_path'), 'arbiter_used': False, 'protection_turns_used': False, 'predicted_stop_does_not_truncate': True, 'does_not_modify_query_or_click': True, 'does_not_replace_default_stop_method': True}
    config['config_hash'] = sha256_json({key: value for key, value in config.items() if key != 'config_hash'})
    return config

def _session_turn_counts(rows: Sequence[Mapping[str, Any]], session_ids: Sequence[str]) -> dict[str, int]:
    counts = {sid: 0 for sid in session_ids}
    for row in rows:
        sid = str(row['session_id'])
        if sid in counts:
            counts[sid] += 1
    return counts

def write_inventory(analysis_dir: Path, name: str, payload: Mapping[str, Any]) -> Path:
    analysis_dir.mkdir(parents=True, exist_ok=True)
    path = analysis_dir / name
    write_json(path, dict(payload))
    recorded = dict(payload)
    recorded['inventory_sha256'] = sha256_file(path)
    write_json(path, recorded)
    return path

def check_thuir(*, output_dir: Path=THUIR_OUTPUT, analysis_dir: Path=THUIR_ANALYSIS, env_file: Path=DEFAULT_ENV_FILE) -> dict[str, Any]:
    assert_external_output(output_dir)
    assert_external_output(analysis_dir)
    raw, dataset_audit = load_thuir_main_rows()
    projected, projection = project_rows(raw)
    protocol = offline_protocol_audit(projected)
    overlap = overlap_with_prior_use(dataset_audit['session_ids_sorted'])
    turns_by_session = _session_turn_counts(projected, dataset_audit['session_ids_file_order'])
    inventory = {**dataset_audit, 'turns_by_session': turns_by_session, 'projection': projection, 'task_unavailable_policy': f'Empty dataset task text is left empty on the row. The existing encoder renders it as the marker {TASK_UNAVAILABLE}. No task text is fetched or written in.', 'click_projection_policy': 'Display rank is stored result_rank. Clicks are placed by result_rank when that field exists, otherwise by a unique title+url match onto the stored SERP. Duplicate clicks on one display rank are collapsed. Unmapped clicks are not assigned an invented rank. click_labels are compared as a set and are not model input.', 'overlap': overlap, 'protocol': {key: value for key, value in protocol.items() if key not in {'prompt_contract'}}}
    path = write_inventory(analysis_dir, 'session_inventory.json', inventory)
    summary = {'method': METHOD, 'stage': 'check', 'dataset_id': dataset_audit['dataset_id'], 'formal_name': dataset_audit['formal_name'], 'n_sessions': dataset_audit['n_sessions'], 'n_turns': dataset_audit['n_turns'], 'inventory_path': str(path.relative_to(ROOT)).replace('\\', '/'), 'inventory_sha256': sha256_file(path), 'adapter_sha256': dataset_audit['adapter_sha256'], 'manifest_stop_targets_match': dataset_audit['manifest_stop_targets_match'], 'projection': projection, 'safe_to_generate': protocol['safe_to_generate'], 'leak_problems': protocol['leak_problems'], 'unique_model_requests_if_every_need_succeeds': protocol['unique_model_requests_if_every_need_succeeds'], 'api_called': False, 'arbiter_used': False, 'output_dir': str(output_dir.relative_to(ROOT)).replace('\\', '/'), 'analysis_dir': str(analysis_dir.relative_to(ROOT)).replace('\\', '/')}
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / 'check_summary.json', summary)
    write_json(analysis_dir / 'check_summary.json', summary)
    write_json(output_dir / 'config_snapshot.json', external_config(dataset_audit, env_file=env_file))
    if not protocol['safe_to_generate']:
        raise ValueError(f"offline protocol check failed: {protocol['leak_problems'][:12]}")
    return summary

def _load_dataset(dataset: str, session_list: Path | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if dataset == 'thuir':
        if session_list is not None:
            raise ValueError('THUIR main 155 does not take a replacement session list')
        return load_thuir_main_rows()
    if dataset != 'tiangong':
        raise ValueError(f'unknown dataset {dataset}')
    if session_list is None:
        raise ValueError('TianGong has no single verified 20-session list; pass --session-list only after one is confirmed')
    return load_tiangong_from_list(session_list)

def _ids_from_candidate(path: Path, id_field: str) -> list[str]:
    if id_field == 'jsonl_session_id':
        return [str(row['session_id']) for row in read_jsonl(path)]
    payload = read_json(path)
    values = payload.get(id_field)
    if not isinstance(values, list) or not values:
        raise ValueError(f'{path} is missing {id_field}')
    return [str(item) for item in values]

def _adapter_index(path: Path) -> dict[str, list[dict[str, Any]]]:
    if not path.is_file():
        return {}
    return _group(read_jsonl(path))

def _tiangong_indexes() -> dict[str, dict[str, list[dict[str, Any]]]]:
    return {name: _adapter_index(path) for name, path in TIANGONG_ADAPTERS}

def _adapters_containing(session_ids: Sequence[str], indexes: Mapping[str, Mapping[str, list[dict[str, Any]]]]) -> list[str]:
    return [name for name, rows in indexes.items() if all((sid in rows for sid in session_ids))]

def audit_tiangong_candidates(analysis_dir: Path=TIANGONG_CANDIDATE_AUDIT) -> dict[str, Any]:
    assert_external_output(analysis_dir)
    indexes = _tiangong_indexes()
    userstudy = overlap_with_prior_use([])
    described = []
    id_sets: dict[str, set[str]] = {}
    for spec in TIANGONG_CANDIDATES:
        path = Path(spec['path'])
        ids = _ids_from_candidate(path, str(spec['id_field']))
        id_sets[str(spec['candidate_id'])] = set(ids)
        containing = _adapters_containing(ids, indexes)
        declared = str(spec['declared_adapter'])
        declared_rows = indexes.get(declared) or {}
        turns = sum((len(declared_rows[sid]) for sid in ids)) if declared in containing else None
        described.append({'candidate_id': spec['candidate_id'], 'role': spec['role'], 'path': str(path.relative_to(ROOT)).replace('\\', '/'), 'sha256': sha256_file(path), 'n_sessions': len(ids), 'session_ids': ids, 'declared_adapter': declared, 'declared_adapter_contains_all': declared in containing, 'declared_adapter_path': str(dict(TIANGONG_ADAPTERS)[declared].relative_to(ROOT)).replace('\\', '/'), 'n_turns_on_declared_adapter': turns, 'adapters_containing_all_ids': containing, 'n_in_tiangong_main_155': sum((sid in indexes['tiangong_main_155'] for sid in ids)), 'n_in_strict_complete': sum((sid in indexes['tiangong_strict_complete_4to10'] for sid in ids)), 'n_in_expanded_development_slice': sum((sid in indexes['tiangong_expanded_development_slice'] for sid in ids))})
    pairwise = []
    keys = list(id_sets)
    for left_index, left in enumerate(keys):
        for right in keys[left_index + 1:]:
            pairwise.append({'left': left, 'right': right, 'n_intersection': len(id_sets[left] & id_sets[right]), 'intersection': sorted(id_sets[left] & id_sets[right])})
    payload = {'decision': 'not_selected', 'reason': 'The repository has more than one TianGong list of about 20 sessions, and those lists are not the same set. This run does not choose one and does not backfill from another split.', 'formal_name': 'TianGong', 'dataset_id': 'tiangong_qref', 'official_155_adapter': str(TIANGONG_MAIN_ADAPTER.relative_to(ROOT)).replace('\\', '/'), 'official_155_sessions': len(indexes['tiangong_main_155']), 'official_155_turns': sum((len(rows) for rows in indexes['tiangong_main_155'].values())), 'strict_complete_adapter': str(TIANGONG_STRICT_ADAPTER.relative_to(ROOT)).replace('\\', '/'), 'strict_complete_sessions': len(indexes['tiangong_strict_complete_4to10']), 'candidates': described, 'pairwise_intersections': pairwise, 'userstudy_development_overlap_expected_empty': userstudy['userstudy_qge2_development_overlap'] == [], 'api_called': False}
    write_inventory(analysis_dir, 'candidate_audit.json', payload)
    return payload

def load_tiangong_from_list(session_list: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    known_spec = next((spec for spec in TIANGONG_CANDIDATES if Path(spec['path']).resolve() == session_list.resolve()), None)
    pinned_adapter = None
    if known_spec is not None:
        session_ids = _ids_from_candidate(session_list, str(known_spec['id_field']))
    else:
        payload = read_json(session_list)
        if payload.get('adapter_name'):
            pinned_adapter = str(payload['adapter_name'])
        if 'session_ids' in payload:
            session_ids = [str(item) for item in payload['session_ids']]
        elif 'session_ids_in_order' in payload:
            session_ids = [str(item) for item in payload['session_ids_in_order']]
        elif 'selected_session_ids_sorted' in payload:
            session_ids = [str(item) for item in payload['selected_session_ids_sorted']]
        else:
            raise ValueError(f'{session_list} has no session id field this runner can verify')
    if len(session_ids) != len(set(session_ids)):
        raise ValueError(f'{session_list} contains duplicate session ids')
    indexes = _tiangong_indexes()
    containing = _adapters_containing(session_ids, indexes)
    known = {Path(spec['path']).resolve(): str(spec['declared_adapter']) for spec in TIANGONG_CANDIDATES}
    declared = known.get(session_list.resolve())
    if declared is not None:
        if declared not in containing:
            raise ValueError(f'{session_list} is not fully contained in its declared adapter {declared}')
        adapter_name = declared
    elif pinned_adapter is not None:
        if pinned_adapter not in dict(TIANGONG_ADAPTERS):
            raise ValueError(f'unknown TianGong adapter {pinned_adapter}')
        if pinned_adapter not in containing:
            raise ValueError(f'{session_list} is not fully contained in pinned adapter {pinned_adapter}')
        adapter_name = pinned_adapter
    elif len(containing) == 1:
        adapter_name = containing[0]
    else:
        raise ValueError(f"session list is not contained in exactly one TianGong adapter (matches={containing or ['none']}); refusing to combine adapters or backfill")
    adapter = dict(TIANGONG_ADAPTERS)[adapter_name]
    source = indexes[adapter_name]
    rows: list[dict[str, Any]] = []
    for sid in session_ids:
        rows.extend(source[sid])
    audit = {'formal_name': 'TianGong', 'dataset_id': 'tiangong_qref', 'adapter_path': str(adapter.relative_to(ROOT)).replace('\\', '/'), 'adapter_sha256': sha256_file(adapter), 'session_list_path': str(session_list.resolve()), 'session_list_sha256': sha256_file(session_list), 'session_ids_file_order': session_ids, 'session_ids_sorted': sorted(session_ids), 'n_sessions': len(session_ids), 'n_turns': len(rows), 'not_a_newly_drawn_sample': True}
    return (rows, audit)

def process_dynamic_session(session_rows: list[dict[str, Any]], *, output_dir: Path, config: dict[str, Any], model: str, client: Any, retry_failed: bool) -> dict[str, Any]:
    """Update the need record and predict stop on every recorded turn.

    A STOP decision does not drop later turns. A failed need update blocks later
    model calls in that session and is not stored as CONTINUE.
    """
    previous: dict[str, Any] | None = None
    blocked = False
    block_reason = 'need_update_failed'
    visited: list[int] = []
    api_calls = 0
    for row in session_rows:
        visited.append(int(row['turn_position']))
        if blocked:
            write_need_blocked(row, output_dir=output_dir, error_class='blocked_by_prior_need_failure', errors=['prior need update did not succeed; refusing to reuse the last successful record'], previous_not_reused=True)
            generate_stop_turn(row, CONDITION, None, output_dir=output_dir, config=config, model=model, client=None, retry_failed=retry_failed, status=block_reason, errors=[block_reason], share_index=None)
            continue
        checkpoint = generate_need_turn(row, previous, output_dir=output_dir, config=config, model=model, client=client, retry_failed=retry_failed)
        if checkpoint.get('api_called'):
            api_calls += 1
        if need_success(checkpoint):
            previous = first_legal_attempt(checkpoint)['parsed']['output']
            need_state = previous
        else:
            blocked = True
            classified = classify_error(sample_id(row), checkpoint)
            block_reason = str((classified or {}).get('error_class') or checkpoint.get('status') or 'need_update_failed')
            if block_reason in {'parse_failure', 'transport_failure'}:
                block_reason = 'need_update_failed'
            need_state = None
        if need_state is None:
            generate_stop_turn(row, CONDITION, None, output_dir=output_dir, config=config, model=model, client=None, retry_failed=retry_failed, status=block_reason, errors=[block_reason], share_index=None)
            continue
        stop_checkpoint = generate_stop_turn(row, CONDITION, need_state, output_dir=output_dir, config=config, model=model, client=client, retry_failed=retry_failed, share_index=None)
        if stop_checkpoint.get('api_called'):
            api_calls += 1
    expected = [int(row['turn_position']) for row in session_rows]
    if visited != expected:
        raise RuntimeError('dynamic session did not visit every recorded turn')
    return {'session_id': str(session_rows[0]['session_id']), 'visited_turns': visited, 'api_calls_marked': api_calls, 'arbiter_used': False, 'truncated': False}

def collect_dynamic_records(output_dir: Path, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    records = []
    for row in rows:
        target = sample_id(row)
        checkpoint = _read_checkpoint(stop_checkpoint_path(output_dir, CONDITION, target))
        classified = classify_error(target, checkpoint)
        legal = first_legal_attempt(checkpoint) if checkpoint else None
        success = legal is not None
        output = (legal or {}).get('parsed', {}).get('output') if success else None
        predicted = (legal or {}).get('parsed', {}).get('predicted_stop') if success else None
        records.append({'method': METHOD, 'condition': CONDITION, 'target_id': target, 'session_id': str(row['session_id']), 'turn_position': int(row['turn_position']), 'parse_success': success, 'predicted_stop': predicted if predicted in {0, 1} else None, 'decision': (legal or {}).get('parsed', {}).get('decision') if success else None, 'true_stop': int(row['stop_label']), 'error_class': None if success else (classified or {}).get('error_class'), 'errors': [] if success else (classified or {}).get('errors') or ['incomplete'], 'reason': (output or {}).get('reason') if isinstance(output, dict) else None, 'evidence_ids': (output or {}).get('evidence_ids') if isinstance(output, dict) else None, 'filled_as_continue': False})
    return records

def evaluate_dynamic(output_dir: Path, analysis_dir: Path, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    records = collect_dynamic_records(output_dir, rows)
    expected: dict[str, int] = defaultdict(int)
    for row in rows:
        expected[str(row['session_id'])] += 1
    metrics = condition_metrics(records, expected_turns_by_session=expected)
    failed = [item for item in records if item.get('predicted_stop') not in {0, 1}]
    if any((item.get('predicted_stop') == 0 and item.get('parse_success') is False for item in failed)):
        raise ValueError('a failed target was stored as CONTINUE')
    summary = {'method': METHOD, 'condition': CONDITION, 'api_called': False, 'n_sessions': len(expected), 'n_turns': len(rows), 'coverage': metrics['coverage'], 'turn_metrics_on_successes': metrics['turn_metrics_on_successes'], 'session_timing_on_complete_successes': {key: value for key, value in metrics['session_timing_on_complete_successes'].items() if key != 'examples'}, 'incomplete_session_ids': metrics['incomplete_session_ids'], 'failures_not_silently_dropped': True, 'never_stop_not_counted_as_late_stop': True, 'no_stop_filled_on_true_last_turn': True, 'late_stop_not_inferred_after_recorded_history': True, 'arbiter_used': False}
    output_dir.mkdir(parents=True, exist_ok=True)
    analysis_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / 'predictions_dynamic.jsonl', records)
    write_json(output_dir / 'metrics.json', summary)
    write_jsonl(analysis_dir / 'predictions_dynamic.jsonl', records)
    write_json(analysis_dir / 'metrics.json', summary)
    return summary

def dry_run_dynamic(rows: Sequence[Mapping[str, Any]], *, output_dir: Path, analysis_dir: Path, dataset_audit: Mapping[str, Any]) -> dict[str, Any]:
    assert_external_output(output_dir)
    protocol = offline_protocol_audit(rows)
    if not protocol['safe_to_generate']:
        raise ValueError(f"refusing dry-run: {protocol['leak_problems'][:12]}")
    grouped = _group(rows)
    for session_rows in grouped.values():
        previous = None
        for row in session_rows:
            need = need_observable(row, previous, build_registry(row))
            prompt, _ = build_need_prompt(need)
            write_prompt(output_dir, 'need_dry_run', f"{row['session_id']}__t{int(row['turn_position']):02d}", prompt)
            stop = stop_observable(row, _placeholder_need(int(row['turn_position'])), mask_unclicked=False, registry=build_registry(row))
            stop_prompt, _ = build_stop_prompt(stop)
            write_prompt(output_dir, 'stop_dynamic_dry_run', sample_id(row), stop_prompt)
            previous = _placeholder_need(int(row['turn_position']))
    summary = {'method': METHOD, 'stage': 'dry_run', 'api_called': False, 'dataset_id': dataset_audit['dataset_id'], 'n_sessions': dataset_audit['n_sessions'], 'n_turns': dataset_audit['n_turns'], 'unique_model_requests_if_every_need_succeeds': dataset_audit['n_turns'] * 2, 'arbiter_used': False, 'conditions_not_run': ['direct', 'fixed', 'dynamic_masked'], 'output_dir': str(output_dir)}
    write_json(output_dir / 'dry_run_summary.json', summary)
    write_json(analysis_dir / 'dry_run_summary.json', summary)
    return summary

def generate_dynamic(*, dataset: str, output_dir: Path, analysis_dir: Path, session_list: Path | None, env_file: Path, retry_failed: bool) -> dict[str, Any]:
    assert_external_output(output_dir)
    assert_external_output(analysis_dir)
    raw, dataset_audit = _load_dataset(dataset, session_list)
    projected, projection = project_rows(raw)
    protocol = offline_protocol_audit(projected)
    if not protocol['safe_to_generate']:
        raise ValueError(f"refusing to call API: {protocol['leak_problems'][:12]}")
    config = external_config(dataset_audit, env_file=env_file)
    client = _provider(env_file)
    model = client.config.model
    if model != EXPECTED_MODEL:
        raise RuntimeError(f'refusing to generate with model {model!r}; frozen model is {EXPECTED_MODEL}')
    write_json(output_dir / 'config_snapshot.json', {**config, 'model': model, 'api_called': False, 'retry_failed': retry_failed, 'projection': projection, 'provider_model_only': model})
    grouped = _group(projected)
    for session_rows in grouped.values():
        process_dynamic_session(session_rows, output_dir=output_dir, config=config, model=model, client=client, retry_failed=retry_failed)
    summary = evaluate_dynamic(output_dir, analysis_dir, projected)
    summary['api_called'] = True
    summary['model'] = model
    summary['retry_failed'] = retry_failed
    write_json(output_dir / 'run_summary.json', summary)
    write_json(analysis_dir / 'run_summary.json', summary)
    return summary

def run_check_or_dry(*, dataset: str, mode: str, output_dir: Path, analysis_dir: Path, session_list: Path | None, env_file: Path) -> dict[str, Any]:
    if dataset == 'thuir' and mode == 'check' and (session_list is None):
        return check_thuir(output_dir=output_dir, analysis_dir=analysis_dir, env_file=env_file)
    raw, dataset_audit = _load_dataset(dataset, session_list)
    projected, projection = project_rows(raw)
    protocol = offline_protocol_audit(projected)
    summary = {'method': METHOD, 'stage': mode, 'api_called': False, 'dataset_audit': dataset_audit, 'projection': projection, 'safe_to_generate': protocol['safe_to_generate'], 'leak_problems': protocol['leak_problems'], 'unique_model_requests_if_every_need_succeeds': protocol['unique_model_requests_if_every_need_succeeds']}
    if not protocol['safe_to_generate']:
        raise ValueError(f"offline protocol check failed: {protocol['leak_problems'][:12]}")
    if mode == 'check':
        write_json(analysis_dir / 'check_summary.json', summary)
        write_json(output_dir / 'check_summary.json', summary)
        return summary
    return dry_run_dynamic(projected, output_dir=output_dir, analysis_dir=analysis_dir, dataset_audit=dataset_audit)

def run_evaluate(*, dataset: str, output_dir: Path, analysis_dir: Path, session_list: Path | None) -> dict[str, Any]:
    raw, _audit = _load_dataset(dataset, session_list)
    projected, _stats = project_rows(raw)
    return evaluate_dynamic(output_dir, analysis_dir, projected)

def json_ready(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)
