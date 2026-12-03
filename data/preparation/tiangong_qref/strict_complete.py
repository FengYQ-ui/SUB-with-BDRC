from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import argparse
import hashlib
import itertools
import json
import os
import statistics
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
STRICT_OUTPUT_NAMES = {'dataset': 'processed/tiangong_qref_strict_complete_4to10_v1.jsonl', 'excluded_sessions': 'audit/strict_complete_excluded_sessions_v1.jsonl', 'statistics': 'audit/strict_complete_statistics_v1.json', 'report': 'audit/strict_complete_processing_report_v1.md', 'shared_ids': 'splits/strict_complete_shared_evaluation_ids_v1.json', 'manifest': 'manifests/strict_complete_manifest_v1.json'}
STRICT_REASON_ORDER = ('click_rank_unmappable', 'clicked_result_outside_top10', 'click_evaluation_ineligible', 'history_gap', 'incomplete_original_turn_sequence', 'original_session_endpoint_missing', 'stop_evaluation_ineligible', 'invalid_experiment_turn_or_filtered_raw_turn', 'fewer_than_two_valid_turns', 'other_module_reliability_issue')
HISTORY_FORBIDDEN_KEYS = {'future_query', 'future_click', 'future_serp', 'future_observation', 'click_labels', 'stop_label', 'session_length', 'session_query_count', 'context_text'}

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f'{path}:{line_number} is not a JSON object')
            rows.append(value)
    return rows

def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2) + '\n'

def _jsonl_text(rows: list[dict[str, Any]]) -> str:
    return ''.join((json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n' for row in rows))

def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp')
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8', newline='\n') as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

def _integer(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None

def _id_key(value: Any) -> str:
    return '' if value is None else str(value)

def _distribution(values: list[int]) -> dict[str, Any]:
    if not values:
        return {'count': 0, 'minimum': None, 'maximum': None, 'mean': None, 'median': None, 'distribution': {}}
    return {'count': len(values), 'minimum': min(values), 'maximum': max(values), 'mean': round(statistics.mean(values), 6), 'median': statistics.median(values), 'distribution': {str(key): int(value) for key, value in sorted(Counter(values).items())}}

def _nested_key_hits(value: Any, blocked: set[str]) -> set[str]:
    hits: set[str] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            if str(key) in blocked:
                hits.add(str(key))
            hits.update(_nested_key_hits(child, blocked))
    elif isinstance(value, list):
        for child in value:
            hits.update(_nested_key_hits(child, blocked))
    return hits

def _raw_session_index(source: Any) -> tuple[dict[str, dict[str, Any]], int]:
    if not isinstance(source, list):
        raise ValueError('Raw TianGong source must be a top-level list')
    index: dict[str, dict[str, Any]] = {}
    duplicates = 0
    for source_session_position, session in enumerate(source, start=1):
        if not isinstance(session, dict):
            continue
        session_id = str(session.get('session_id') or '').strip()
        if not session_id:
            continue
        if session_id in index:
            duplicates += 1
            continue
        turns = session.get('queries')
        raw_turns = turns if isinstance(turns, list) else []
        orderable: list[tuple[int, int, int, Any]] = []
        reliable_order = True
        for source_turn_position, turn in enumerate(raw_turns, start=1):
            if not isinstance(turn, dict):
                reliable_order = False
                continue
            timestamp = _integer(turn.get('start_timestamp'))
            turn_id = _integer(turn.get('query_id'))
            if timestamp is None or turn_id is None:
                reliable_order = False
                continue
            orderable.append((timestamp, turn_id, source_turn_position, turn.get('query_id')))
        if reliable_order and len(orderable) == len(raw_turns):
            ordered = sorted(orderable, key=lambda item: item[:3])
            turn_ids = [item[3] for item in ordered]
        else:
            turn_ids = [turn.get('query_id') if isinstance(turn, dict) else None for turn in raw_turns]
        index[session_id] = {'source_session_position': source_session_position, 'raw_turn_count': len(raw_turns), 'raw_turn_ids': turn_ids, 'reliable_order': reliable_order}
    return (index, duplicates)

def _row_problem_codes(row: dict[str, Any], prior_rows: list[dict[str, Any]]) -> list[str]:
    problems: list[str] = []
    if not str(row.get('current_query') or '').strip():
        problems.append('empty_query')
    if _integer(row.get('start_timestamp')) is None or row.get('turn_id') is None or row.get('turn_order_source') != 'start_timestamp_then_query_id':
        problems.append('unreliable_turn_order')
    serp = row.get('stored_serp')
    if not isinstance(serp, list) or not 4 <= len(serp) <= 10:
        problems.append('serp_length_outside_4to10')
    else:
        expected_ranks = list(range(1, len(serp) + 1))
        if [item.get('result_rank') for item in serp] != expected_ranks:
            problems.append('non_contiguous_result_rank')
        if any((not isinstance(item, dict) or not str(item.get('url') or '').strip() or (not str(item.get('title') or '').strip()) for item in serp)):
            problems.append('invalid_result_fields')
    history = row.get('visible_history')
    previous = history.get('previous_turns') if isinstance(history, dict) else None
    if not isinstance(previous, list):
        problems.append('invalid_visible_history')
    else:
        expected_ids = [_id_key(item.get('turn_id')) for item in prior_rows]
        actual_ids = [_id_key(item.get('turn_id')) for item in previous]
        expected_positions = list(range(1, int(row.get('turn_position') or 0)))
        actual_positions = [item.get('turn_position') for item in previous]
        if actual_ids != expected_ids or actual_positions != expected_positions:
            problems.append('incomplete_or_nonprior_visible_history')
        if _nested_key_hits(history, HISTORY_FORBIDDEN_KEYS):
            problems.append('future_or_label_field_in_visible_history')
    if row.get('task') is not None:
        problems.append('fabricated_task')
    if row.get('task_available') is not False:
        problems.append('invalid_task_availability')
    expected_query_eligible = int(row.get('turn_position') or 0) >= 2
    if row.get('query_evaluation_eligible') is not expected_query_eligible:
        problems.append('invalid_query_eligibility')
    return list(dict.fromkeys(problems))

def _outside_top10_events(row: dict[str, Any]) -> int:
    history = row.get('visible_history')
    current = history.get('current_observation') if isinstance(history, dict) else None
    clicks = current.get('clicked_results') if isinstance(current, dict) else None
    if not isinstance(clicks, list):
        return 0
    return sum((isinstance(item, dict) and item.get('mapping_status') == 'mapped_outside_top10' for item in clicks))

def build_strict_audit(*, experiment_rows: list[dict[str, Any]], excluded_turns: list[dict[str, Any]], raw_source: Any) -> dict[str, Any]:
    raw_sessions, duplicate_raw_session_ids = _raw_session_index(raw_source)
    experiment_by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in experiment_rows:
        experiment_by_session[str(row['session_id'])].append(row)
    for rows in experiment_by_session.values():
        rows.sort(key=lambda item: int(item['turn_position']))
    excluded_turns_by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in excluded_turns:
        session_id = str(item.get('session_id') or '')
        if session_id:
            excluded_turns_by_session[session_id].append(item)
    strict_rows: list[dict[str, Any]] = []
    excluded_sessions: list[dict[str, Any]] = []
    reason_session_sets: dict[str, set[str]] = {reason: set() for reason in STRICT_REASON_ORDER}
    session_reason_map: dict[str, list[str]] = {}
    before_lengths: list[int] = []
    after_lengths: list[int] = []
    for session_id, rows in experiment_by_session.items():
        before_lengths.append(len(rows))
        raw = raw_sessions.get(session_id)
        raw_turn_count = int(raw['raw_turn_count']) if raw else 0
        raw_turn_ids = list(raw['raw_turn_ids']) if raw else []
        raw_turn_keys = [_id_key(value) for value in raw_turn_ids]
        experiment_turn_ids = [row.get('turn_id') for row in rows]
        experiment_turn_keys = [_id_key(value) for value in experiment_turn_ids]
        original_positions = [row.get('original_turn_position') for row in rows]
        click_unmappable_rows = [row for row in rows if 'click_rank_unmappable' in (row.get('click_ineligibility_reasons') or []) or int(row.get('unmapped_click_event_count') or 0) > 0]
        outside_rows = [row for row in rows if 'clicked_result_outside_top10' in (row.get('click_ineligibility_reasons') or []) or _outside_top10_events(row) > 0]
        click_ineligible_rows = [row for row in rows if row.get('click_evaluation_eligible') is not True]
        history_gap_rows = [row for row in rows if row.get('history_gap') is True]
        stop_ineligible_rows = [row for row in rows if row.get('stop_evaluation_eligible') is not True]
        endpoint_rows = [row for row in rows if row.get('is_original_session_end') is True]
        endpoint_missing = len(endpoint_rows) != 1 or endpoint_rows[0] is not rows[-1] or endpoint_rows[0].get('stop_label') != 1
        complete_sequence = bool(raw and raw.get('reliable_order') is True and (len(rows) == raw_turn_count) and (original_positions == list(range(1, raw_turn_count + 1))) and (experiment_turn_keys == raw_turn_keys))
        missing_raw_turn_ids = [value for value, key in zip(raw_turn_ids, raw_turn_keys) if key not in set(experiment_turn_keys)]
        row_problem_map: dict[str, list[str]] = {}
        for index, row in enumerate(rows):
            problems = _row_problem_codes(row, rows[:index])
            if problems:
                row_problem_map[_id_key(row.get('turn_id'))] = problems
        invalid_or_filtered = bool(row_problem_map or missing_raw_turn_ids)
        other_problem_codes: list[str] = []
        if raw is None:
            other_problem_codes.append('missing_raw_session')
        elif raw.get('reliable_order') is not True:
            other_problem_codes.append('unreliable_raw_turn_order')
        if len(rows) < 2:
            other_problem_codes.append('fewer_than_two_valid_turns')
        if any((bool(row.get('stop_label')) != bool(row.get('is_original_session_end')) for row in rows)):
            other_problem_codes.append('stop_label_endpoint_mismatch')
        if sum((int(row.get('stop_label') or 0) for row in rows)) != 1:
            other_problem_codes.append('invalid_stop_positive_count')
        flags = {'click_rank_unmappable': bool(click_unmappable_rows), 'clicked_result_outside_top10': bool(outside_rows), 'click_evaluation_ineligible': bool(click_ineligible_rows), 'history_gap': bool(history_gap_rows), 'incomplete_original_turn_sequence': not complete_sequence, 'original_session_endpoint_missing': endpoint_missing, 'stop_evaluation_ineligible': bool(stop_ineligible_rows), 'invalid_experiment_turn_or_filtered_raw_turn': invalid_or_filtered, 'fewer_than_two_valid_turns': len(rows) < 2, 'other_module_reliability_issue': bool(other_problem_codes)}
        reasons = [reason for reason in STRICT_REASON_ORDER if flags[reason]]
        session_reason_map[session_id] = reasons
        for reason in reasons:
            reason_session_sets[reason].add(session_id)
        if not reasons:
            strict_rows.extend(rows)
            after_lengths.append(len(rows))
            continue
        excluded_audit_items = excluded_turns_by_session.get(session_id, [])
        problem_turn_ids = {row.get('turn_id') for row in click_unmappable_rows + outside_rows + click_ineligible_rows + history_gap_rows + stop_ineligible_rows}
        problem_turn_ids.update(missing_raw_turn_ids)
        problem_turn_ids.update((item.get('turn_id') for item in excluded_audit_items))
        problem_turn_ids.update((row.get('turn_id') for row in rows if _id_key(row.get('turn_id')) in row_problem_map))
        problem_turn_ids.discard(None)
        ordered_problem_ids = [turn_id for turn_id in raw_turn_ids + experiment_turn_ids if turn_id in problem_turn_ids]
        ordered_problem_ids = list(dict.fromkeys(ordered_problem_ids))
        excluded_sessions.append({'schema_version': 'TIANGONG_QREF_STRICT_EXCLUDED_SESSION_v1', 'dataset_id': 'tiangong_qref', 'session_id': session_id, 'raw_turn_count': raw_turn_count, 'experiment_turn_count': len(rows), 'exclusion_reasons': reasons, 'problematic_turn_ids': ordered_problem_ids, 'click_rank_unmappable_count': len(click_unmappable_rows), 'click_rank_unmappable_event_count': sum((int(row.get('unmapped_click_event_count') or 0) for row in click_unmappable_rows)), 'clicked_result_outside_top10_count': len(outside_rows), 'clicked_result_outside_top10_event_count': sum((_outside_top10_events(row) for row in outside_rows)), 'history_gap_count': len(history_gap_rows), 'original_endpoint_missing': endpoint_missing, 'stop_evaluation_ineligible_count': len(stop_ineligible_rows), 'missing_raw_turn_ids': missing_raw_turn_ids, 'invalid_turn_problem_codes': row_problem_map, 'other_problem_codes': other_problem_codes, 'condition_flags': flags, 'overlap': {'reason_count': len(reasons), 'has_multiple_reasons': len(reasons) > 1, 'reasons': reasons, 'reason_pairs': [[left, right] for left, right in itertools.combinations(reasons, 2)]}})
    strict_by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in strict_rows:
        strict_by_session[str(row['session_id'])].append(row)
    shared_session_ids = list(strict_by_session)
    all_sample_ids = [row['sample_id'] for row in strict_rows]
    query_target_ids = [row['sample_id'] for row in strict_rows if int(row['turn_position']) >= 2]
    common_turn_ids = list(query_target_ids)
    shared_ids = {'schema_version': 'TIANGONG_QREF_STRICT_SHARED_EVALUATION_IDS_v1', 'dataset_id': 'tiangong_qref', 'split_policy': 'single_shared_complete_session_set_for_all_modules_and_baselines', 'shared_session_ids': shared_session_ids, 'module_shared_session_ids': {'query': list(shared_session_ids), 'click': list(shared_session_ids), 'stop': list(shared_session_ids)}, 'query_target_turn_ids': query_target_ids, 'click_target_turn_ids': list(all_sample_ids), 'stop_target_turn_ids': list(all_sample_ids), 'common_turn_ids': common_turn_ids, 'turn_ids_by_session': {session_id: [row['turn_id'] for row in rows] for session_id, rows in strict_by_session.items()}}
    nonzero_reason_sets = {reason: session_ids for reason, session_ids in reason_session_sets.items() if session_ids}
    pairwise_overlap: dict[str, int] = {}
    for left, right in itertools.combinations(nonzero_reason_sets, 2):
        overlap = nonzero_reason_sets[left] & nonzero_reason_sets[right]
        if overlap:
            pairwise_overlap[f'{left} & {right}'] = len(overlap)
    exact_combinations = Counter((' + '.join(reasons) for reasons in session_reason_map.values() if reasons))
    reason_count_distribution = Counter((len(reasons) for reasons in session_reason_map.values() if reasons))
    strict_click_counts = [len(row['click_labels']) for row in strict_rows]
    condition_counts = {reason: len(reason_session_sets[reason]) for reason in STRICT_REASON_ORDER}
    raw_sessions_not_in_candidate = sorted(set(raw_sessions) - set(experiment_by_session), key=lambda value: int(value) if value.isdigit() else value)
    statistics_payload = {'schema_version': 'TIANGONG_QREF_STRICT_COMPLETE_STATISTICS_v1', 'dataset_id': 'tiangong_qref', 'candidate_universe': 'sessions present in tiangong_qref_experiment_4to10_v1', 'raw_source': {'sessions': len(raw_sessions), 'duplicate_session_id_conflicts': duplicate_raw_session_ids, 'sessions_not_in_experiment_candidate': len(raw_sessions_not_in_candidate), 'session_ids_not_in_experiment_candidate': raw_sessions_not_in_candidate}, 'before_strict_filter': {'sessions': len(experiment_by_session), 'turns': len(experiment_rows), 'results': sum((len(row['stored_serp']) for row in experiment_rows)), 'session_length': _distribution(before_lengths)}, 'condition_session_counts': condition_counts, 'overlap': {'pairwise_session_intersections': pairwise_overlap, 'exact_reason_combination_counts': {key: int(value) for key, value in sorted(exact_combinations.items())}, 'exclusion_reason_count_per_session': {str(key): int(value) for key, value in sorted(reason_count_distribution.items())}, 'sessions_with_multiple_reasons': sum((len(reasons) > 1 for reasons in session_reason_map.values()))}, 'strict_exclusion': {'excluded_sessions_union': len(excluded_sessions), 'retained_sessions': len(shared_session_ids)}, 'strict_dataset': {'sessions': len(shared_session_ids), 'turns': len(strict_rows), 'results': sum((len(row['stored_serp']) for row in strict_rows)), 'session_length': _distribution(after_lengths), 'query_target_turns': len(query_target_ids), 'click_target_turns': len(all_sample_ids), 'stop_target_turns': len(all_sample_ids), 'common_turn_ids': len(common_turn_ids)}, 'strict_clicks': {'positive_turns': sum((bool(value) for value in strict_click_counts)), 'no_click_turns': sum((not value for value in strict_click_counts)), 'positive_result_labels': sum(strict_click_counts), 'negative_displayed_result_labels': sum((len(row['stored_serp']) - len(row['click_labels']) for row in strict_rows)), 'click_count_per_turn': {str(key): int(value) for key, value in sorted(Counter(strict_click_counts).items())}}, 'boundaries': {'stored_serp_replay': True, 'generated_query_retrieval': False, 'predicted_click_written_to_future_history': False, 'predicted_stop_truncates_session': False, 'autonomous_rollout': False, 'api_calls': 0}}
    return {'strict_rows': strict_rows, 'excluded_sessions': excluded_sessions, 'shared_ids': shared_ids, 'statistics': statistics_payload, 'raw_session_index': raw_sessions}

def validate_strict_outputs(*, strict_rows: list[dict[str, Any]], shared_ids: dict[str, Any], raw_session_index: dict[str, dict[str, Any]]) -> None:
    if not strict_rows:
        raise ValueError('Strict TianGong dataset is empty')
    modules = shared_ids['module_shared_session_ids']
    shared = shared_ids['shared_session_ids']
    if not modules['query'] == modules['click'] == modules['stop'] == shared:
        raise ValueError('Module shared_session_ids differ')
    by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in strict_rows:
        by_session[str(row['session_id'])].append(row)
    if list(by_session) != shared:
        raise ValueError('Strict rows and shared_session_ids differ')
    all_ids = [row['sample_id'] for row in strict_rows]
    query_ids = [row['sample_id'] for row in strict_rows if int(row['turn_position']) >= 2]
    if shared_ids['query_target_turn_ids'] != query_ids:
        raise ValueError('Query target IDs differ from position>=2')
    if shared_ids['common_turn_ids'] != query_ids:
        raise ValueError('common_turn_ids differ from position>=2')
    if shared_ids['click_target_turn_ids'] != all_ids:
        raise ValueError('Click target IDs do not cover all strict turns')
    if shared_ids['stop_target_turn_ids'] != all_ids:
        raise ValueError('Stop target IDs do not cover all strict turns')
    for session_id, rows in by_session.items():
        rows.sort(key=lambda item: int(item['turn_position']))
        raw = raw_session_index[session_id]
        if len(rows) < 2 or len(rows) != int(raw['raw_turn_count']):
            raise ValueError(f'{session_id} is not a complete >=2-turn session')
        expected_positions = list(range(1, len(rows) + 1))
        if [row['turn_position'] for row in rows] != expected_positions:
            raise ValueError(f'{session_id} has noncontinuous turn_position')
        if [row['original_turn_position'] for row in rows] != expected_positions:
            raise ValueError(f'{session_id} does not retain every original position')
        if [_id_key(row['turn_id']) for row in rows] != [_id_key(value) for value in raw['raw_turn_ids']]:
            raise ValueError(f'{session_id} differs from raw turn sequence')
        for index, row in enumerate(rows):
            if row['history_gap']:
                raise ValueError(f"{row['sample_id']} has history_gap")
            if row['click_evaluation_eligible'] is not True:
                raise ValueError(f"{row['sample_id']} is click-ineligible")
            if row['click_ineligibility_reasons']:
                raise ValueError(f"{row['sample_id']} has click issues")
            if int(row.get('unmapped_click_event_count') or 0):
                raise ValueError(f"{row['sample_id']} has unmapped clicks")
            if _outside_top10_events(row):
                raise ValueError(f"{row['sample_id']} has outside-top10 click")
            if row['stop_evaluation_eligible'] is not True:
                raise ValueError(f"{row['sample_id']} is stop-ineligible")
            serp = row['stored_serp']
            if not 4 <= len(serp) <= 10:
                raise ValueError(f"{row['sample_id']} SERP outside 4..10")
            ranks = [item['result_rank'] for item in serp]
            if ranks != list(range(1, len(serp) + 1)):
                raise ValueError(f"{row['sample_id']} ranks are invalid")
            if any((rank not in ranks for rank in row['click_labels'])):
                raise ValueError(f"{row['sample_id']} click label outside 1..K")
            problems = _row_problem_codes(row, rows[:index])
            if problems:
                raise ValueError(f"{row['sample_id']} row problems: {problems}")
        if [row['stop_label'] for row in rows[:-1]] != [0] * (len(rows) - 1):
            raise ValueError(f'{session_id} has a fabricated early stop')
        if rows[-1]['stop_label'] != 1 or rows[-1]['is_original_session_end'] is not True:
            raise ValueError(f'{session_id} lacks its original endpoint stop')

def _output_paths(output_root: Path) -> dict[str, Path]:
    return {name: output_root / relative for name, relative in STRICT_OUTPUT_NAMES.items()}

def _file_entry(path: Path, output_root: Path, *, records: int | None) -> dict[str, Any]:
    value: dict[str, Any] = {'path': path.relative_to(output_root).as_posix(), 'bytes': path.stat().st_size, 'sha256': sha256_file(path)}
    if records is not None:
        value['records'] = records
    return value

def _report(statistics_payload: dict[str, Any], output_entries: dict[str, dict[str, Any]]) -> str:
    before = statistics_payload['before_strict_filter']
    conditions = statistics_payload['condition_session_counts']
    overlap = statistics_payload['overlap']
    strict = statistics_payload['strict_dataset']
    clicks = statistics_payload['strict_clicks']
    raw = statistics_payload['raw_source']
    condition_lines = '\n'.join((f'| `{key}` | {value} |' for key, value in conditions.items()))
    pair_lines = '\n'.join((f'| `{key}` | {value} |' for key, value in overlap['pairwise_session_intersections'].items()))
    if not pair_lines:
        pair_lines = '| none | 0 |'
    combination_lines = '\n'.join((f'| `{key}` | {value} |' for key, value in overlap['exact_reason_combination_counts'].items()))
    output_lines = '\n'.join((f"| `{item['path']}` | `{item['sha256']}` | {item['bytes']} |" for item in output_entries.values()))
    return f"# TianGong QRef Strict Complete Session Report v1\n\n## Scope\n\nThe strict candidate universe is the {before['sessions']} sessions already\npresent in `tiangong_qref_experiment_4to10_v1.jsonl`. The raw source contains\n{raw['sessions']} sessions; {raw['sessions_not_in_experiment_candidate']}\nsessions had already been completely removed before this strict filtering and\nare not counted again in the strict exclusion union.\n\nStrict filtering first constructs the union of every problematic session ID,\nthen filters the experiment dataset once at session level. It never removes an\nindividual problem turn while retaining the rest of that session.\n\nNo click is fuzzily mapped, no result or task is invented, no click or stop\nlabel is changed, and the output remains stored-SERP replay. Real API calls:\n**No**.\n\n## Session-level condition counts\n\n| Condition | Affected sessions |\n|---|---:|\n{condition_lines}\n\nThe condition counts overlap and must not be added. Their deduplicated union\nexcludes {statistics_payload['strict_exclusion']['excluded_sessions_union']}\ncandidate sessions.\n\n## Non-zero pairwise overlaps\n\n| Condition pair | Shared sessions |\n|---|---:|\n{pair_lines}\n\n## Exact reason combinations\n\n| Exact combination | Sessions |\n|---|---:|\n{combination_lines}\n\nSessions with more than one exclusion reason:\n{overlap['sessions_with_multiple_reasons']}.\n\n## Strict dataset size\n\n| Measure | Before strict filter | Strict output |\n|---|---:|---:|\n| Sessions | {before['sessions']} | {strict['sessions']} |\n| Turns | {before['turns']} | {strict['turns']} |\n| Displayed results | {before['results']} | {strict['results']} |\n\nBefore session length: min={before['session_length']['minimum']},\nmax={before['session_length']['maximum']},\nmean={before['session_length']['mean']},\nmedian={before['session_length']['median']}.\n\nAfter session length: min={strict['session_length']['minimum']},\nmax={strict['session_length']['maximum']},\nmean={strict['session_length']['mean']},\nmedian={strict['session_length']['median']}.\n\n## Shared sessions and target turns\n\n- Shared sessions for Query, Click, Stop and all baselines:\n  {strict['sessions']}\n- Query target turns (`turn_position >= 2`):\n  {strict['query_target_turns']}\n- Click target turns: {strict['click_target_turns']}\n- Stop target turns: {strict['stop_target_turns']}\n- Common paired-analysis turns (`turn_position >= 2`):\n  {strict['common_turn_ids']}\n\n## Click labels\n\n- Turns with at least one click: {clicks['positive_turns']}\n- No-click turns: {clicks['no_click_turns']}\n- Positive result labels: {clicks['positive_result_labels']}\n- Negative labels derived only from real unclicked displayed results:\n  {clicks['negative_displayed_result_labels']}\n- Per-turn click-count distribution:\n  `{json.dumps(clicks['click_count_per_turn'], ensure_ascii=False)}`\n\n## Integrity\n\n| Output | SHA-256 | Bytes |\n|---|---|---:|\n{output_lines}\n\nThe manifest hashes the report and all earlier outputs. Its own final hash is\nreported externally to avoid circular self-reference.\n\n## Strict assertions\n\n- All sessions retain every raw search turn in reliable order and have at\n  least two turns.\n- Every SERP contains 4-10 real displayed results with continuous one-based\n  ranks.\n- Every click is uniquely mapped inside the displayed top 10.\n- No `click_rank_unmappable`, outside-top-10 click, history gap, or missing\n  original endpoint remains.\n- Every row is Click-eligible and Stop-eligible.\n- Only each raw session's true final turn has\n  `stop_label=1 / observed_session_end`.\n- Visible prior history exactly matches earlier turns and contains no future\n  or label keys.\n- Query targets exclude only the task-null first turn; Click and Stop retain\n  every strict turn.\n- API calls: zero.\n"

def write_strict_outputs(*, audit: dict[str, Any], output_root: Path, raw_input: Path, experiment_path: Path, excluded_turns_path: Path) -> dict[str, Any]:
    output_root = output_root.resolve()
    paths = _output_paths(output_root)
    existing = [path for path in paths.values() if path.exists()]
    if existing:
        raise FileExistsError('Strict versioned outputs already exist and will not be overwritten:\n' + '\n'.join((f'- {path}' for path in existing)))
    strict_rows = audit['strict_rows']
    excluded_sessions = audit['excluded_sessions']
    shared_ids = audit['shared_ids']
    statistics_payload = audit['statistics']
    validate_strict_outputs(strict_rows=strict_rows, shared_ids=shared_ids, raw_session_index=audit['raw_session_index'])
    input_paths = {'raw_input': raw_input.resolve(), 'experiment_v1': experiment_path.resolve(), 'excluded_turns_v1': excluded_turns_path.resolve()}
    input_hashes_before = {name: sha256_file(path) for name, path in input_paths.items()}
    _atomic_write_text(paths['dataset'], _jsonl_text(strict_rows))
    _atomic_write_text(paths['excluded_sessions'], _jsonl_text(excluded_sessions))
    _atomic_write_text(paths['shared_ids'], _json_text(shared_ids))
    preliminary = {'dataset': _file_entry(paths['dataset'], output_root, records=len(strict_rows)), 'excluded_sessions': _file_entry(paths['excluded_sessions'], output_root, records=len(excluded_sessions)), 'shared_ids': _file_entry(paths['shared_ids'], output_root, records=None)}
    input_hashes_after = {name: sha256_file(path) for name, path in input_paths.items()}
    if input_hashes_before != input_hashes_after:
        raise RuntimeError('A strict input file changed during processing')
    statistics_payload['integrity'] = {'inputs': {name: {'file_name': path.name, 'bytes': path.stat().st_size, 'sha256_before': input_hashes_before[name], 'sha256_after': input_hashes_after[name], 'unchanged': True, 'absolute_path_persisted': False} for name, path in input_paths.items()}, 'outputs_available_before_statistics': preliminary}
    _atomic_write_text(paths['statistics'], _json_text(statistics_payload))
    report_entries = {**preliminary, 'statistics': _file_entry(paths['statistics'], output_root, records=None)}
    _atomic_write_text(paths['report'], _report(statistics_payload, report_entries))
    manifest_entries = {**report_entries, 'report': _file_entry(paths['report'], output_root, records=None)}
    implementation_path = Path(__file__).resolve()
    manifest = {'schema_version': 'TIANGONG_QREF_STRICT_COMPLETE_MANIFEST_v1', 'status': 'complete', 'created_at_utc': datetime.now(timezone.utc).isoformat(), 'dataset_id': 'tiangong_qref', 'candidate_universe': 'tiangong_qref_experiment_4to10_v1 sessions', 'inputs': statistics_payload['integrity']['inputs'], 'implementation': {'file_name': implementation_path.name, 'bytes': implementation_path.stat().st_size, 'sha256': sha256_file(implementation_path)}, 'outputs': manifest_entries, 'validation': {'single_session_union_filter': 'passed', 'shared_session_ids_equal': 'passed', 'complete_raw_turn_sequence': 'passed', 'click_mapping': 'passed', 'serp_and_rank': 'passed', 'history_no_future': 'passed', 'original_stop_endpoint': 'passed'}, 'evaluation_protocol': 'stored_serp_replay', 'network': {'api_calls': 0, 'live_search_calls': 0, 'credentials_read': False, 'credentials_stored': False}, 'self_hash_policy': 'manifest SHA-256 is computed after writing and not embedded to avoid circular self-reference'}
    _atomic_write_text(paths['manifest'], _json_text(manifest))
    return {'statistics': statistics_payload, 'outputs': {**manifest_entries, 'manifest': _file_entry(paths['manifest'], output_root, records=None)}, 'api_called': False}

def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Audit or generate the TianGong strict complete-session stored-SERP replay dataset without API calls')
    parser.add_argument('--raw-input', type=Path, required=True)
    parser.add_argument('--experiment-path', type=Path, required=True)
    parser.add_argument('--excluded-turns-path', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--audit-only', action='store_true')
    action.add_argument('--generate', action='store_true')
    return parser

def main() -> None:
    args = _parser().parse_args()
    with args.raw_input.open('r', encoding='utf-8') as handle:
        raw_source = json.load(handle)
    experiment_rows = read_jsonl(args.experiment_path)
    excluded_turns = read_jsonl(args.excluded_turns_path)
    audit = build_strict_audit(experiment_rows=experiment_rows, excluded_turns=excluded_turns, raw_source=raw_source)
    if args.audit_only:
        print(json.dumps(audit['statistics'], ensure_ascii=False, indent=2))
        return
    summary = write_strict_outputs(audit=audit, output_root=args.output_root, raw_input=args.raw_input, experiment_path=args.experiment_path, excluded_turns_path=args.excluded_turns_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
