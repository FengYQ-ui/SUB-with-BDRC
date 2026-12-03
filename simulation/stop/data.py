from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""QGE2 data loading, frozen split audit, and the prior 8-session reading sample."""
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from utils.hashing import sha256_file
from utils.io import read_json, read_jsonl
from data.adapter import sample_id, session_order, validate_row
ROOT = __import__('project_paths').ROOT
QGE2_DATA = ROOT / 'data' / 'processed' / 'canonical_replay_adapter_userstudy_qge2_variable_k_v1.jsonl'
QGE2_SPLIT = ROOT / 'data' / 'splits' / 'session_split_userstudy_qge2_v1.json'
QGT3_SPLIT = ROOT / 'data' / 'splits' / 'session_split_v1.json'
PILOT_MANIFEST = ROOT / 'analysis' / 'stop_gain_cost_evidence_v2' / 'SAMPLE_MANIFEST.json'
EXPECTED_SESSIONS = 204
EXPECTED_TURNS = 640
EXPECTED_DEV_SESSIONS = 166
EXPECTED_DEV_TURNS = 454
EXPECTED_HELDOUT_SESSIONS = 38
EXPECTED_HELDOUT_TURNS = 186
EXPECTED_PILOT_SESSIONS = 8
EXPECTED_PILOT_TURNS = 24
PILOT_SESSION_IDS = ('user_8_task_9', 'user_19_task_1', 'user_17_task_8', 'user_30_task_7', 'user_13_task_4', 'user_1_task_4', 'user_0_task_5', 'user_2_task_1')
CONDITIONS = ('direct', 'fixed', 'dynamic', 'dynamic_masked')
CONDITION_LABELS = {'direct': 'Direct', 'fixed': 'Fixed', 'dynamic': 'Dynamic', 'dynamic_masked': 'Dynamic-Masked'}

def length_group(n_turns: int) -> str:
    if n_turns == 2:
        return 'len2'
    if n_turns == 3:
        return 'len3'
    return 'len_ge4'

def load_qge2_rows(path: Path=QGE2_DATA) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    for row in rows:
        validate_row(row)
    if len(rows) != EXPECTED_TURNS:
        raise ValueError(f'QGE2 expected {EXPECTED_TURNS} turns, found {len(rows)}')
    return rows

def load_qge2_split(path: Path=QGE2_SPLIT, *, qgt3_path: Path=QGT3_SPLIT) -> dict[str, Any]:
    split = read_json(path)
    old = read_json(qgt3_path)
    if set(split['development_session_ids']) & set(split['heldout_test_session_ids']):
        raise ValueError('QGE2 split overlap')
    if len(split['development_session_ids']) != EXPECTED_DEV_SESSIONS:
        raise ValueError('QGE2 development must contain 166 sessions')
    if len(split['heldout_test_session_ids']) != EXPECTED_HELDOUT_SESSIONS:
        raise ValueError('QGE2 held-out must contain 38 sessions')
    if list(split['heldout_test_session_ids']) != list(old['heldout_test_session_ids']):
        raise ValueError('QGE2 held-out session ids are not the frozen qgt3 38')
    if not set(old['development_session_ids']) <= set(split['development_session_ids']):
        raise ValueError('frozen qgt3 development sessions missing from QGE2 development')
    return split

def split_rows(rows: Sequence[Mapping[str, Any]], split: Mapping[str, Any], name: str) -> list[dict[str, Any]]:
    if name == 'development':
        ids = list(split['development_session_ids'])
        expected = EXPECTED_DEV_TURNS
    elif name == 'heldout_test':
        ids = list(split['heldout_test_session_ids'])
        expected = EXPECTED_HELDOUT_TURNS
    else:
        raise ValueError(f'unknown split {name}')
    selected = [dict(row) for row in rows if str(row['session_id']) in set(ids)]
    if session_order(selected) != ids:
        raise ValueError(f'{name} does not follow split session order')
    if len(selected) != expected:
        raise ValueError(f'{name} expected {expected} targets, found {len(selected)}')
    return selected

def group_sessions(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row['session_id'])].append(dict(row))
    for sid, items in grouped.items():
        items.sort(key=lambda item: int(item['turn_position']))
        grouped[sid] = items
    return dict(grouped)

def session_lengths(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    lengths: dict[str, int] = {}
    for row in rows:
        lengths[str(row['session_id'])] = int(row['session_query_count'])
    return lengths

def length_hist(ids: Sequence[str], lengths: Mapping[str, int]) -> dict[str, int]:
    return {str(key): int(value) for key, value in Counter((lengths[sid] for sid in ids if sid in lengths)).items()}

def split_audit(rows: Sequence[Mapping[str, Any]], split: Mapping[str, Any]) -> dict[str, Any]:
    lengths = session_lengths(rows)
    qge2_ids = session_order(list(rows))
    qge2_dev = list(split['development_session_ids'])
    qge2_held = list(split['heldout_test_session_ids'])
    assigned = set(qge2_dev) | set(qge2_held)
    return {'adapter_path': str(QGE2_DATA.resolve()), 'adapter_sha256': sha256_file(QGE2_DATA), 'split_path': str(QGE2_SPLIT.resolve()), 'split_sha256': sha256_file(QGE2_SPLIT), 'adapter_sessions': len(qge2_ids), 'adapter_turns': len(rows), 'n_development_sessions': len(qge2_dev), 'n_heldout_sessions': len(qge2_held), 'n_development_turns': sum((lengths[sid] for sid in qge2_dev)), 'n_heldout_turns': sum((lengths[sid] for sid in qge2_held)), 'development_length_hist': length_hist(qge2_dev, lengths), 'heldout_length_hist': length_hist(qge2_held, lengths), 'unassigned_session_ids': [sid for sid in qge2_ids if sid not in assigned], 'length_distribution_note': 'Development is dominated by 2-turn and 3-turn sessions; held-out 38 are all length >= 4. Split is kept frozen; sessions are not reallocated.', 'do_not_reallocate_sessions': True, 'heldout_not_run_in_this_experiment': True}

def load_pilot_session_ids(path: Path=PILOT_MANIFEST) -> list[str]:
    if path.is_file():
        payload = read_json(path)
        selected = [str(item) for item in payload.get('selected_session_ids') or []]
        if selected:
            if selected != list(PILOT_SESSION_IDS):
                raise ValueError(f'pilot session ids drifted from analysis/stop_gain_cost_evidence_v2/SAMPLE_MANIFEST.json: {selected}')
            return selected
    return list(PILOT_SESSION_IDS)

def verify_pilot_in_development(split: Mapping[str, Any], session_ids: Sequence[str]) -> dict[str, Any]:
    development = set(split['development_session_ids'])
    heldout = set(split['heldout_test_session_ids'])
    missing = [sid for sid in session_ids if sid not in development]
    leaked = [sid for sid in session_ids if sid in heldout]
    if missing or leaked:
        raise ValueError(f'pilot sessions are not a development subset: missing={missing} heldout={leaked}')
    if len(session_ids) != EXPECTED_PILOT_SESSIONS:
        raise ValueError(f'pilot expected {EXPECTED_PILOT_SESSIONS} sessions, found {len(session_ids)}')
    return {'session_ids': list(session_ids), 'n_sessions': len(session_ids), 'all_in_qge2_development': True, 'heldout_used': False, 'reselected_by_model_performance': False, 'source': 'analysis/stop_gain_cost_evidence_v2/SAMPLE_MANIFEST.json', 'seed': 20260917}

def select_rows(rows: Sequence[Mapping[str, Any]], split: Mapping[str, Any], *, split_name: str='development', session_ids: Sequence[str] | None=None, target_set: str='reading8') -> list[dict[str, Any]]:
    selected = split_rows(rows, split, split_name)
    if target_set == 'reading8':
        if split_name != 'development':
            raise ValueError('reading8 is defined on the QGE2 development split only')
        allowed = list(session_ids or load_pilot_session_ids())
        verify_pilot_in_development(split, allowed)
        selected = [row for row in selected if str(row['session_id']) in set(allowed)]
        if len(selected) != EXPECTED_PILOT_TURNS:
            raise ValueError(f'reading8 expected {EXPECTED_PILOT_TURNS} turns, found {len(selected)}')
    elif target_set == 'development':
        if split_name != 'development':
            raise ValueError('target_set=development requires split_name=development')
        if session_ids:
            allowed = {str(item) for item in session_ids}
            selected = [row for row in selected if str(row['session_id']) in allowed]
    else:
        raise ValueError(f'unknown target_set {target_set}')
    order = {sid: index for index, sid in enumerate(session_order(selected))}
    selected.sort(key=lambda row: (order[str(row['session_id'])], int(row['turn_position'])))
    return selected

def target_inventory(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grouped = group_sessions(rows)
    sessions = []
    for sid in session_order(list(rows)):
        items = grouped[sid]
        n_turns = len(items)
        sessions.append({'session_id': sid, 'n_turns': n_turns, 'length_group': length_group(n_turns), 'target_ids': [sample_id(row) for row in items]})
    return {'n_sessions': len(sessions), 'n_targets': len(rows), 'sessions': sessions, 'length_group_counts': dict(Counter((item['length_group'] for item in sessions)))}

def call_volume_estimate(n_sessions: int, n_turns: int) -> dict[str, Any]:
    need_calls = n_turns
    stop_calls = n_turns * len(CONDITIONS)
    return {'n_sessions': n_sessions, 'n_turns': n_turns, 'need_update_calls': need_calls, 'stop_calls_per_condition': n_turns, 'stop_calls_all_conditions': stop_calls, 'unique_api_calls': need_calls + stop_calls, 'stop_calls_if_independent': stop_calls, 'first_turn_fixed_dynamic_stop_shareable': n_sessions, 'unique_stop_calls_if_identical_first_turn_shared': stop_calls - n_sessions, 'first_turn_need_shared_by_fixed_and_dynamic': n_sessions, 'dynamic_masked_reuses_dynamic_need_records': True, 'direct_does_not_call_need_update': True, 'note': 'Need updates are generated once per turn and shared: Fixed freezes the first-turn record; Dynamic and Dynamic-Masked use the per-turn record. Direct skips need calls. Network retries are extra. Failures are not regenerated because a prediction looks poor.'}
