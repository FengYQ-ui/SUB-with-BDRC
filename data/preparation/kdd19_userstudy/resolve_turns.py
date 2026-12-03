from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import json
from collections import Counter, defaultdict
from typing import Any
from data.preparation.kdd19_userstudy.resolution_common import derived_session_id, derived_turn_id, normalize_query, normalize_space, session_key, stable_json_hash

def _source_ref(row: dict[str, Any]) -> dict[str, Any]:
    return {'table': row['__source_table__'], 'source_row_number': row['__source_row_number__'], 'source_id': normalize_space(row.get('id'))}

def resolve_turns(tables: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    tasks = {normalize_space(row.get('task_id')): row for row in tables['anno_task.csv']}
    session_rows = tables['anno_sessionannotation.csv']
    logs_by_session: defaultdict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    qsat_by_session: defaultdict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in tables['anno_log.csv']:
        logs_by_session[session_key(row.get('studentID'), row.get('task_id'))].append(row)
    for row in tables['anno_querysatisfaction.csv']:
        qsat_by_session[session_key(row.get('studentID'), row.get('task_id'))].append(row)
    turns_by_session: dict[str, list[dict[str, Any]]] = {}
    comparisons: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    aggregate = Counter()
    qsat_to_log_offsets: list[int] = []
    ordered_sessions = sorted(session_rows, key=lambda row: (normalize_space(row.get('studentID')), normalize_space(row.get('task_id'))))
    for session_row in ordered_sessions:
        student, task_id = session_key(session_row.get('studentID'), session_row.get('task_id'))
        sid = derived_session_id(student, task_id)
        task = tasks.get(task_id)
        provided_initial_query = normalize_space(task.get('init_query')) if task else ''
        logs = sorted(logs_by_session.get((student, task_id), []), key=lambda row: (row.get('__timestamp__') if row.get('__timestamp__') is not None else 10 ** 20, row['__source_row_number__']))
        reform_events = [row for row in logs if normalize_space(row.get('action')) == 'QUERY_REFORM']
        begin_events = [row for row in logs if normalize_space(row.get('action')) == 'BEGIN_SEARCH']
        log_position_by_source_row = {row['__source_row_number__']: index for index, row in enumerate(logs)}
        log_turns: list[dict[str, Any]] = []
        seed_evidence: list[dict[str, Any]] = []
        if begin_events and reform_events and provided_initial_query:
            first_begin = begin_events[0]
            first_reform = reform_events[0]
            old_query = normalize_space(first_reform.get('__payload__', {}).get('OLD_QUERY'))
            if not normalize_space(first_begin.get('query')) and first_begin.get('__timestamp__') is not None and (first_reform.get('__timestamp__') is not None) and (first_begin['__timestamp__'] < first_reform['__timestamp__']) and (normalize_query(old_query) == normalize_query(provided_initial_query)):
                seed_evidence = [_source_ref(first_begin), _source_ref(first_reform)]
                log_turns.append({'dataset': 'kdd19_userstudy', 'derived_session_id': sid, 'source_student_id': student, 'source_task_id': task_id, 'session_id_derivation': 'sha256(source_student_id + NUL + source_task_id)[:20]', 'session_id_is_derived': True, 'task_scenario': normalize_space(task.get('content')) if task else None, 'task_question': normalize_space(task.get('question')) if task else None, 'provided_initial_query': provided_initial_query, 'derived_turn_id': derived_turn_id(sid, 'observed_seed', first_begin.get('id'), first_begin.get('__timestamp__')), 'query': provided_initial_query, 'query_timestamp': first_begin['__timestamp__'], 'query_origin': 'provided_seed', 'turn_resolution_method': 'initial_empty_begin_search_plus_first_reform_old_query_matches_provided_seed', 'turn_mapping_ambiguous': False, 'begin_search_confirmation_count': 1, 'query_satisfaction_match_count': 0, 'query_satisfaction_source_refs': [], 'source_record_ids': seed_evidence, 'query_evaluation_eligible_candidate': False})
        for index, reform in enumerate(reform_events):
            start = reform.get('__timestamp__')
            next_start = reform_events[index + 1].get('__timestamp__') if index + 1 < len(reform_events) else None
            new_query = normalize_space(reform.get('__payload__', {}).get('NEW_QUERY'))
            matching_begins = [row for row in begin_events if row.get('__timestamp__') is not None and start is not None and (row['__timestamp__'] >= start) and (next_start is None or row['__timestamp__'] < next_start) and (normalize_query(row.get('query')) == normalize_query(new_query))]
            primary_confirmation_begins = []
            for begin in matching_begins:
                position = log_position_by_source_row[begin['__source_row_number__']]
                previous = logs[position - 1] if position else None
                if previous is not None and previous['__source_row_number__'] == reform['__source_row_number__'] and (normalize_space(previous.get('action')) == 'QUERY_REFORM'):
                    primary_confirmation_begins.append(begin)
            ambiguous = start is None or not new_query or len(primary_confirmation_begins) != 1
            source_refs = [_source_ref(reform)] + [_source_ref(row) for row in primary_confirmation_begins]
            turn = {'dataset': 'kdd19_userstudy', 'derived_session_id': sid, 'source_student_id': student, 'source_task_id': task_id, 'session_id_derivation': 'sha256(source_student_id + NUL + source_task_id)[:20]', 'session_id_is_derived': True, 'task_scenario': normalize_space(task.get('content')) if task else None, 'task_question': normalize_space(task.get('question')) if task else None, 'provided_initial_query': provided_initial_query, 'derived_turn_id': derived_turn_id(sid, 'query_reform', reform.get('id'), start), 'query': new_query, 'query_timestamp': start, 'query_origin': 'user_submitted' if new_query else 'uncertain', 'turn_resolution_method': 'query_reform_new_query_confirmed_by_unique_following_begin_search' if not ambiguous else 'query_reform_candidate_with_nonunique_or_missing_begin_confirmation', 'turn_mapping_ambiguous': ambiguous, 'begin_search_confirmation_count': len(primary_confirmation_begins), 'same_query_begin_search_count_before_next_reform': len(matching_begins), 'query_satisfaction_match_count': 0, 'query_satisfaction_source_refs': [], 'source_record_ids': source_refs, 'query_evaluation_eligible_candidate': bool(new_query and (not ambiguous))}
            log_turns.append(turn)
            if ambiguous:
                issues.append({'derived_session_id': sid, 'derived_turn_id': turn['derived_turn_id'], 'issue_code': 'turn_mapping_ambiguous', 'details': {'query_missing': not bool(new_query), 'timestamp_missing': start is None, 'begin_search_confirmation_count': len(primary_confirmation_begins), 'same_query_begin_search_count_before_next_reform': len(matching_begins)}, 'source_record_ids': source_refs})
        log_turns.sort(key=lambda turn: (turn['query_timestamp'] if turn['query_timestamp'] is not None else 10 ** 20, turn['derived_turn_id']))
        for position, turn in enumerate(log_turns, start=1):
            turn['turn_position'] = position
        qsat_rows = sorted(qsat_by_session.get((student, task_id), []), key=lambda row: (row.get('__timestamp__') if row.get('__timestamp__') is not None else 10 ** 20, row['__source_row_number__']))
        qsat_candidates = [{'query': normalize_space(row.get('query')), 'timestamp': row.get('__timestamp__'), 'source_ref': _source_ref(row), 'matched_turn_id': None, 'mapping_status': None} for row in qsat_rows]
        user_turns = [turn for turn in log_turns if turn['query_origin'] == 'user_submitted']
        qsat_sequence_norm = [normalize_query(candidate['query']) for candidate in qsat_candidates]
        log_sequence_norm = [normalize_query(turn['query']) for turn in user_turns]
        mapping_by_qsat_index: dict[int, tuple[int, str]] = {}
        if qsat_sequence_norm == log_sequence_norm:
            mapping_by_qsat_index = {index: (index, 'exact_query_sequence_position') for index in range(len(qsat_candidates))}
        else:
            used_log_indexes: set[int] = set()
            for q_index, qsat in enumerate(qsat_candidates):
                exact = [index for index, turn in enumerate(user_turns) if index not in used_log_indexes and normalize_query(turn['query']) == normalize_query(qsat['query']) and (turn['query_timestamp'] == qsat['timestamp'])]
                if len(exact) == 1:
                    mapping_by_qsat_index[q_index] = (exact[0], 'exact_query_and_timestamp')
                    used_log_indexes.add(exact[0])
            remaining_q = [index for index in range(len(qsat_candidates)) if index not in mapping_by_qsat_index]
            remaining_log = [index for index in range(len(user_turns)) if index not in used_log_indexes]

            def greedy_forward() -> dict[int, int]:
                result: dict[int, int] = {}
                minimum_position = 0
                for q_index in remaining_q:
                    for position in range(minimum_position, len(remaining_log)):
                        log_index = remaining_log[position]
                        if normalize_query(qsat_candidates[q_index]['query']) == normalize_query(user_turns[log_index]['query']):
                            result[q_index] = log_index
                            minimum_position = position + 1
                            break
                return result

            def greedy_backward() -> dict[int, int]:
                result: dict[int, int] = {}
                maximum_position = len(remaining_log) - 1
                for q_index in reversed(remaining_q):
                    for position in range(maximum_position, -1, -1):
                        log_index = remaining_log[position]
                        if normalize_query(qsat_candidates[q_index]['query']) == normalize_query(user_turns[log_index]['query']):
                            result[q_index] = log_index
                            maximum_position = position - 1
                            break
                return result
            forward = greedy_forward()
            backward = greedy_backward()
            for q_index in remaining_q:
                if q_index in forward and q_index in backward and (forward[q_index] == backward[q_index]):
                    mapping_by_qsat_index[q_index] = (forward[q_index], 'exact_query_unique_monotonic_sequence_alignment')
        for q_index, qsat in enumerate(qsat_candidates):
            mapped_pair = mapping_by_qsat_index.get(q_index)
            if mapped_pair is not None:
                log_index, status = mapped_pair
                matched = user_turns[log_index]
                qsat['matched_turn_id'] = matched['derived_turn_id']
                qsat['mapping_status'] = status
                matched['query_satisfaction_match_count'] += 1
                matched['query_satisfaction_source_refs'].append(qsat['source_ref'])
                if qsat['timestamp'] is not None and matched['query_timestamp'] is not None:
                    qsat_to_log_offsets.append(qsat['timestamp'] - matched['query_timestamp'])
            else:
                candidate_indexes = [index for index, turn in enumerate(user_turns) if normalize_query(turn['query']) == normalize_query(qsat['query'])]
                qsat['mapping_status'] = 'turn_mapping_ambiguous' if candidate_indexes else 'satisfaction_without_log_turn'
                issues.append({'derived_session_id': sid, 'derived_turn_id': None, 'issue_code': qsat['mapping_status'], 'details': {'candidate_turn_ids': [user_turns[index]['derived_turn_id'] for index in candidate_indexes], 'query': qsat['query'], 'timestamp': qsat['timestamp'], 'fixed_time_tolerance_used': False}, 'source_record_ids': [qsat['source_ref']]})
        for turn in user_turns:
            if turn['query_satisfaction_match_count'] == 0:
                issues.append({'derived_session_id': sid, 'derived_turn_id': turn['derived_turn_id'], 'issue_code': 'log_turn_without_satisfaction', 'details': {'query': turn['query'], 'timestamp': turn['query_timestamp']}, 'source_record_ids': turn['source_record_ids']})
            elif turn['query_satisfaction_match_count'] > 1:
                turn['turn_mapping_ambiguous'] = True
                turn['query_evaluation_eligible_candidate'] = False
                issues.append({'derived_session_id': sid, 'derived_turn_id': turn['derived_turn_id'], 'issue_code': 'multiple_satisfaction_rows_for_log_turn', 'details': {'match_count': turn['query_satisfaction_match_count']}, 'source_record_ids': turn['query_satisfaction_source_refs']})
        turns_by_session[sid] = log_turns
        qsat_sequence = [candidate['query'] for candidate in qsat_candidates]
        log_sequence = [turn['query'] for turn in user_turns]
        repeated_query_count = sum((count - 1 for count in Counter((normalize_query(q) for q in log_sequence)).values() if count > 1))
        comparison = {'derived_session_id': sid, 'source_task_id': task_id, 'query_satisfaction_turn_count': len(qsat_candidates), 'log_event_user_turn_count': len(user_turns), 'observed_seed_turn_count': sum((turn['query_origin'] == 'provided_seed' for turn in log_turns)), 'query_satisfaction_sequence_json': json.dumps(qsat_sequence, ensure_ascii=False, separators=(',', ':')), 'log_event_sequence_json': json.dumps(log_sequence, ensure_ascii=False, separators=(',', ':')), 'query_satisfaction_sequence_sha256': stable_json_hash(qsat_sequence), 'log_event_sequence_sha256': stable_json_hash(log_sequence), 'sequence_exact_match': qsat_sequence == log_sequence, 'mapped_satisfaction_count': sum((candidate['matched_turn_id'] is not None for candidate in qsat_candidates)), 'satisfaction_without_log_count': sum((candidate['mapping_status'] == 'satisfaction_without_log_turn' for candidate in qsat_candidates)), 'ambiguous_satisfaction_mapping_count': sum((candidate['mapping_status'] == 'turn_mapping_ambiguous' for candidate in qsat_candidates)), 'log_turn_without_satisfaction_count': sum((turn['query_satisfaction_match_count'] == 0 for turn in user_turns)), 'repeated_user_query_occurrence_count': repeated_query_count, 'provided_initial_query_observed_as_seed': bool(seed_evidence), 'recommended_anchor': 'log_event_QUERY_REFORM_with_BEGIN_SEARCH_confirmation'}
        comparisons.append(comparison)
        aggregate.update({'sessions': 1, 'qsat_turn_candidates': len(qsat_candidates), 'log_user_turn_candidates': len(user_turns), 'observed_seed_turns': comparison['observed_seed_turn_count'], 'sequence_exact_match_sessions': int(comparison['sequence_exact_match']), 'sessions_with_repeated_query': int(repeated_query_count > 0), 'mapped_satisfaction_rows': comparison['mapped_satisfaction_count'], 'satisfaction_without_log_rows': comparison['satisfaction_without_log_count'], 'ambiguous_satisfaction_rows': comparison['ambiguous_satisfaction_mapping_count'], 'log_turns_without_satisfaction': comparison['log_turn_without_satisfaction_count'], 'ambiguous_log_turns': sum((turn['turn_mapping_ambiguous'] for turn in user_turns))})
    turn_lengths = [len(turns) for turns in turns_by_session.values()]
    user_lengths = [sum((turn['query_origin'] == 'user_submitted' for turn in turns)) for turns in turns_by_session.values()]
    offset_sorted = sorted(qsat_to_log_offsets)

    def percentile(values: list[int], fraction: float) -> int | None:
        if not values:
            return None
        return values[round((len(values) - 1) * fraction)]
    statistics = {'schema_version': 'KDD19_CANDIDATE_TURN_STATISTICS_v1', 'candidate_only': True, 'recommended_rule': {'user_turn_anchor': 'QUERY_REFORM.NEW_QUERY', 'confirmation': 'exact normalized query in unique following BEGIN_SEARCH before next QUERY_REFORM', 'seed_rule': 'initial empty BEGIN_SEARCH plus first QUERY_REFORM.OLD_QUERY equal to provided_initial_query', 'duplicate_query_rule': 'preserve every distinct timestamped submission', 'time_tolerance_ms': None}, 'counts': dict(aggregate), 'session_turn_length_distribution': dict(sorted(Counter(turn_lengths).items())), 'session_user_turn_length_distribution': dict(sorted(Counter(user_lengths).items())), 'query_satisfaction_minus_submission_ms': {'count': len(offset_sorted), 'minimum': min(offset_sorted) if offset_sorted else None, 'p25': percentile(offset_sorted, 0.25), 'median': percentile(offset_sorted, 0.5), 'p75': percentile(offset_sorted, 0.75), 'maximum': max(offset_sorted) if offset_sorted else None, 'fixed_tolerance_used': False}, 'issue_counts': dict(sorted(Counter((row['issue_code'] for row in issues)).items())), 'observation': None, 'api_called': False}
    return (turns_by_session, comparisons, issues, statistics)
