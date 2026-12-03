from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import argparse
import csv
import hashlib
import json
import math
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
PROJECT_ROOT = __import__('project_paths').ROOT
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from experiments.full_session_sequence.run_full_session_sequence_preflight_v1 import TH_DATA, TG_DATA, load_rows
from utils.hashing import sha256_file
from utils.io import write_json, write_jsonl
from data.adapters.frozen_strict_complete import TiangongStrictCompleteAdapter
SALT = 'tiangong_155_stratified_v1_20260801'
SAMPLE_SIZE = 155
DEFAULT_OUTPUT = PROJECT_ROOT / 'outputs' / 'sampling' / 'tiangong_155_stratified_random_v1'
STRATA = ('turns_2', 'turns_3', 'turns_4', 'turns_5_plus')

def canonical_session_id(value: Any) -> str:
    result = unicodedata.normalize('NFC', str(value).strip())
    if not result:
        raise ValueError('Empty session ID')
    return result

def stratum(turn_count: int) -> str:
    if turn_count == 2:
        return 'turns_2'
    if turn_count == 3:
        return 'turns_3'
    if turn_count == 4:
        return 'turns_4'
    if turn_count >= 5:
        return 'turns_5_plus'
    raise ValueError(f'Session below two turns: {turn_count}')

def selection_hash(session_id: str) -> str:
    return hashlib.sha256(f'{SALT}|{session_id}'.encode('utf-8')).hexdigest()

def group_rows(rows: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        result[canonical_session_id(row['session_id'])].append(row)
    for session_rows in result.values():
        session_rows.sort(key=lambda row: int(row['turn_position']))
    return dict(result)

def validate_candidate_sessions(grouped: dict[str, list[dict[str, Any]]]) -> None:
    if len(grouped) != 1226:
        raise RuntimeError(f'Expected 1226 candidate sessions, got {len(grouped)}')
    if sum((len(rows) for rows in grouped.values())) != 3602:
        raise RuntimeError('Expected 3602 candidate turns')
    for session_id, rows in grouped.items():
        positions = [int(row['turn_position']) for row in rows]
        if positions != list(range(1, len(rows) + 1)):
            raise RuntimeError(f'Non-contiguous candidate session {session_id}')
        if any((not 4 <= len(row['stored_serp']) <= 10 for row in rows)):
            raise RuntimeError(f'Invalid candidate SERP depth: {session_id}')

def allocate(grouped: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    counts = Counter((stratum(len(rows)) for rows in grouped.values()))
    base = {name: math.floor(SAMPLE_SIZE * counts[name] / len(grouped)) for name in STRATA}
    remainder = SAMPLE_SIZE - sum(base.values())
    fractions = {name: SAMPLE_SIZE * counts[name] / len(grouped) - base[name] for name in STRATA}
    order = sorted(STRATA, key=lambda name: (-fractions[name], name))
    quota = dict(base)
    for name in order[:remainder]:
        quota[name] += 1
    return [{'stratum': name, 'candidate_sessions': counts[name], 'exact_quota': SAMPLE_SIZE * counts[name] / len(grouped), 'floor_quota': base[name], 'fractional_remainder': fractions[name], 'remainder_priority': order.index(name) + 1, 'allocated_sessions': quota[name]} for name in STRATA]

def manifests(grouped: dict[str, list[dict[str, Any]]], allocation: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    quotas = {row['stratum']: int(row['allocated_sessions']) for row in allocation}
    candidates: list[dict[str, Any]] = []
    for session_id in sorted(grouped):
        rows = grouped[session_id]
        candidates.append({'schema_version': 'TIANGONG_155_CANDIDATE_SESSION_v1', 'dataset_id': str(rows[0]['dataset_id']), 'session_id': session_id, 'canonical_session_id': session_id, 'session_turn_count': len(rows), 'stratum': stratum(len(rows)), 'selection_hash': selection_hash(session_id), 'turn_keys': [{'turn_id': str(row['turn_id']), 'turn_position': int(row['turn_position'])} for row in rows]})
    selected_keys: set[str] = set()
    for name in STRATA:
        ranked = sorted((row for row in candidates if row['stratum'] == name), key=lambda row: (row['selection_hash'], row['canonical_session_id']))
        selected_keys.update((row['canonical_session_id'] for row in ranked[:quotas[name]]))
    selected = [{**row, 'selection_status': 'selected'} for row in candidates if row['canonical_session_id'] in selected_keys]
    excluded = [{**row, 'selection_status': 'excluded_by_hash_rank'} for row in candidates if row['canonical_session_id'] not in selected_keys]
    return (candidates, selected, excluded)

def canonical_manifest_hash(rows: list[dict[str, Any]]) -> str:
    payload = ''.join((json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n' for row in rows))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()

def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)

def query_length(value: Any) -> int:
    return sum((not char.isspace() for char in str(value or '')))

def diagnostics(scope: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped = group_rows(rows)
    result: list[dict[str, Any]] = []

    def add(metric: str, bucket: str, count: int, denominator: int, notes: str) -> None:
        result.append({'scope': scope, 'metric': metric, 'bucket': bucket, 'count': count, 'denominator': denominator, 'rate': count / denominator if denominator else 0.0, 'notes': notes})
    diagnostic_strata = ('turns_1', *STRATA)
    lengths = Counter(('turns_1' if len(value) == 1 else stratum(len(value)) for value in grouped.values()))
    for name in diagnostic_strata:
        add('session_turn_count', name, lengths[name], len(grouped), 'session unit')
    add('total', 'sessions', len(grouped), len(grouped), 'descriptive')
    add('total', 'turns', len(rows), len(rows), 'descriptive')
    add('total', 'query_reformulation_targets', len(rows) - len(grouped), len(rows), 'non-first turns only')
    serp = Counter((len(row['stored_serp']) for row in rows))
    for depth in range(4, 11):
        add('serp_depth', str(depth), serp[depth], len(rows), 'turn unit')
    qlens = Counter((query_length(row['current_query']) for row in rows))
    for bucket, count in sorted(qlens.items()):
        add('query_length_nonspace_chars', str(bucket), count, len(rows), 'turn unit')
    zero_click = sum((not row['click_labels'] for row in rows))
    add('click_diagnostic', 'zero_click_turns', zero_click, len(rows), 'post-selection only')
    add('click_diagnostic', 'actual_clicks', sum((len(row['click_labels']) for row in rows)), len(rows), 'count is not target count')
    task_present = sum((bool(row.get('task')) for row in rows))
    add('task_availability', 'task_present_turns', task_present, len(rows), 'legal field')
    return result

def sampling_report(summary: dict[str, Any], allocation: list[dict[str, Any]]) -> str:
    lines = ['# TianGong 155-session deterministic stratified sample v1', '', 'Selection used session turn count only. Click labels, prediction results, metrics, old-result reuse, and expected difficulty were not read by the selection function.', '', f'Fixed salt: `{SALT}`.', '', '| Stratum | Candidates | Exact quota | Floor | Final |', '|---|---:|---:|---:|---:|']
    for row in allocation:
        lines.append(f"| {row['stratum']} | {row['candidate_sessions']} | {row['exact_quota']:.8f} | {row['floor_quota']} | {row['allocated_sessions']} |")
    lines.extend(['', f"Selected sessions: **{summary['selected']['sessions']}**; turns: **{summary['selected']['turns']}**; Query reformulation targets: **{summary['selected']['query_reformulation_targets']}**.", '', 'The TianGong sample and THUIR each contain 155 sessions, but this does not imply equal turn, SERP, query-length, click, task, or topic distributions.', '', 'All determinism, uniqueness, completeness, turn-continuity, and SERP-depth gates passed. No API, LLM, or live-search call was made.'])
    return '\n'.join(lines) + '\n'

def main() -> int:
    parser = argparse.ArgumentParser(description='Deterministic TianGong 155-session stratified sample')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite existing output: {output}')
    tg_rows = TiangongStrictCompleteAdapter().adapt(TG_DATA, dataset_id='tiangong_qref', options={})
    grouped = group_rows(tg_rows)
    validate_candidate_sessions(grouped)
    allocation = allocate(grouped)
    candidates1, selected1, excluded1 = manifests(grouped, allocation)
    candidates2, selected2, excluded2 = manifests(grouped, allocation)
    if (candidates1, selected1, excluded1) != (candidates2, selected2, excluded2):
        raise RuntimeError('Repeated in-memory sampling differs')
    if canonical_manifest_hash(selected1) != canonical_manifest_hash(selected2):
        raise RuntimeError('Repeated selected-manifest hash differs')
    selected_ids = {row['canonical_session_id'] for row in selected1}
    selected_rows = [row for row in tg_rows if canonical_session_id(row['session_id']) in selected_ids]
    selected_grouped = group_rows(selected_rows)
    validate_candidate_sessions(grouped)
    if len(selected_grouped) != SAMPLE_SIZE or len(selected_ids) != SAMPLE_SIZE:
        raise RuntimeError('Sample does not contain exactly 155 unique sessions')
    for session_id, rows in selected_grouped.items():
        if len(rows) != next((item['session_turn_count'] for item in selected1 if item['session_id'] == session_id)):
            raise RuntimeError(f'Partial selected session: {session_id}')
    _, th_rows = load_rows()
    comparison = diagnostics('tiangong_all_1226', tg_rows) + diagnostics('tiangong_selected_155', selected_rows) + diagnostics('thuir_strict_155', th_rows)
    selected_summary = {'sessions': len(selected_grouped), 'turns': len(selected_rows), 'query_reformulation_targets': len(selected_rows) - len(selected_grouped), 'click_targets': len(selected_rows), 'stop_targets': len(selected_rows), 'stored_serp_results': sum((len(row['stored_serp']) for row in selected_rows))}
    summary = {'schema_version': 'TIANGONG_155_STRATIFIED_RANDOM_SAMPLE_v1', 'created_at_utc': datetime.now(timezone.utc).isoformat(), 'status': 'pass', 'salt': SALT, 'candidate': {'sessions': len(grouped), 'turns': len(tg_rows)}, 'selected': selected_summary, 'selected_session_ids': [row['session_id'] for row in selected1], 'canonical_candidate_manifest_sha256': canonical_manifest_hash(candidates1), 'canonical_selected_manifest_sha256': canonical_manifest_hash(selected1), 'determinism': {'same_input_sampled_twice_in_memory': True, 'selected_rows_equal': True, 'selected_canonical_manifest_hash_equal': True}, 'gates': {'exactly_155_sessions': True, 'no_duplicate_sessions': True, 'whole_sessions_only': True, 'continuous_unique_turns': True, 'all_serp_depths_4_to_10': True}, 'boundaries': {'selection_variable': 'session_turn_count_only', 'label_or_prediction_based_selection': False, 'api_calls': 0, 'llm_calls': 0, 'live_search_calls': 0}}
    protocol = {'schema_version': 'TIANGONG_155_STRATIFIED_RANDOM_PROTOCOL_v1', 'source': {'path': str(TG_DATA.resolve()), 'sha256': sha256_file(TG_DATA)}, 'sample_size': SAMPLE_SIZE, 'strata': list(STRATA), 'allocation': 'floor(155*N_h/1226), then descending fractional remainder, ties by stratum name', 'canonical_session_id': 'Unicode NFC of stripped string session_id', 'within_stratum_rank': "ascending SHA256(salt + '|' + canonical_session_id), then canonical ID", 'salt': SALT, 'forbidden_selection_fields': ['click labels/count/zero-click', 'query operation/category', 'non-identity result labels', 'predictions and metrics', 'difficulty', 'old-result success or reusability']}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'sampling_protocol.json', protocol)
    write_csv(output / 'stratum_allocation.csv', allocation, ['stratum', 'candidate_sessions', 'exact_quota', 'floor_quota', 'fractional_remainder', 'remainder_priority', 'allocated_sessions'])
    write_jsonl(output / 'candidate_session_manifest.jsonl', candidates1)
    write_jsonl(output / 'selected_session_manifest.jsonl', selected1)
    write_jsonl(output / 'excluded_session_manifest.jsonl', excluded1)
    write_jsonl(output / 'selected_turns_unified.jsonl', selected_rows)
    write_csv(output / 'sample_distribution_comparison.csv', comparison, ['scope', 'metric', 'bucket', 'count', 'denominator', 'rate', 'notes'])
    summary['files'] = {'candidate_manifest_sha256': sha256_file(output / 'candidate_session_manifest.jsonl'), 'selected_manifest_sha256': sha256_file(output / 'selected_session_manifest.jsonl'), 'selected_turns_sha256': sha256_file(output / 'selected_turns_unified.jsonl'), 'sampling_script_sha256': sha256_file(Path(__file__).resolve())}
    write_json(output / 'sample_summary.json', summary)
    (output / 'sampling_report.md').write_text(sampling_report(summary, allocation), encoding='utf-8', newline='\n')
    write_json(output / 'artifact_ledger.json', {'schema_version': 'TIANGONG_155_SAMPLING_ARTIFACT_LEDGER_v1', 'inputs_read_only': {'tiangong': {'path': str(TG_DATA), 'sha256': sha256_file(TG_DATA)}, 'thuir_diagnostics_only': {'path': str(TH_DATA), 'sha256': sha256_file(TH_DATA)}}, 'implementation': {'path': str(Path(__file__).resolve()), 'sha256': sha256_file(Path(__file__).resolve())}, 'outputs': {path.name: sha256_file(path) for path in output.iterdir() if path.is_file() and path.name != 'artifact_ledger.json'}, 'api_calls': 0, 'llm_calls': 0, 'live_search_calls': 0, 'overwrite_policy': 'output directory must not exist'})
    print(json.dumps({'status': 'pass', 'output': str(output), 'selected': selected_summary, 'allocation': allocation, 'api_calls': 0}, ensure_ascii=False, indent=2))
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
