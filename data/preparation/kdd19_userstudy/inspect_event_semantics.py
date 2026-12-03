from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from collections import Counter, defaultdict
from typing import Any
from data.preparation.kdd19_userstudy.resolution_common import normalize_query, normalize_space, parse_payload_pairs, session_key
SEMANTIC_INTERPRETATIONS = {'BEGIN_SEARCH': ('search_result_view_start_candidate', 'Payload has startTime; non-empty query values are checked against preceding QUERY_REFORM.NEW_QUERY, while empty values mark the initial interface state.'), 'QUERY_REFORM': ('query_submission_candidate', 'Payload carries OLD_QUERY and NEW_QUERY and is followed by matching BEGIN_SEARCH events in the same participant-task sequence.'), 'CLICK': ('result_click', 'Payload carries result/page/rank/src and occurs inside a search interval.'), 'HOVER': ('result_hover', 'Payload carries result/page/rank/src but no click assertion.'), 'JUMP_IN': ('page_or_focus_entry', 'Payload has no result identity; meaning is limited to page/focus entry evidence.'), 'JUMP_OUT': ('page_or_focus_exit', 'Payload has no result identity; it may support dwell pairing only when uniquely paired.'), 'MOUSE_MOVE': ('pointer_motion', 'Payload carries FROM/TO coordinates and duration-like fields.'), 'SCROLL': ('scroll_motion', 'Payload carries FROM/TO coordinates without result identity.'), 'GOTO_PAGE': ('serp_pagination', 'Payload carries FROM and TO values naming result pages.'), 'OVER': ('client_over_event', 'Payload carries client_time; it is not independently treated as a session endpoint.'), 'SEARCH_END': ('explicit_search_end_candidate', 'Payload has an explicit end action, but it is accepted as a session endpoint only when no later search activity contradicts it.')}

def inspect_event_semantics(logs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    by_action: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    by_session: defaultdict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in logs:
        action = normalize_space(row.get('action'))
        by_action[action].append(row)
        by_session[session_key(row.get('studentID'), row.get('task_id'))].append(row)
    predecessor: defaultdict[str, Counter[str]] = defaultdict(Counter)
    successor: defaultdict[str, Counter[str]] = defaultdict(Counter)
    same_millisecond_groups = 0
    same_millisecond_events = 0
    same_millisecond_cross_action_groups = 0
    source_order_violations = 0
    timestamp_order_violations = 0
    session_event_counts: list[int] = []
    jump_unique_pair_durations: list[int] = []
    jump_unmatched_in_events = 0
    jump_unmatched_out_events = 0
    jump_ambiguous_events = 0
    for session_rows in by_session.values():
        ordered = sorted(session_rows, key=lambda row: row['__source_row_number__'])
        session_event_counts.append(len(ordered))
        timestamps: list[int] = []
        timestamp_groups: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
        for index, row in enumerate(ordered):
            action = normalize_space(row.get('action'))
            if index:
                previous_action = normalize_space(ordered[index - 1].get('action'))
                predecessor[action][previous_action] += 1
                successor[previous_action][action] += 1
            timestamp = row.get('__timestamp__')
            if timestamp is not None:
                timestamps.append(timestamp)
                timestamp_groups[timestamp].append(row)
        source_numbers = [row['__source_row_number__'] for row in ordered]
        source_order_violations += sum((right <= left for left, right in zip(source_numbers, source_numbers[1:])))
        timestamp_order_violations += sum((right < left for left, right in zip(timestamps, timestamps[1:])))
        for group in timestamp_groups.values():
            if len(group) > 1:
                same_millisecond_groups += 1
                same_millisecond_events += len(group)
                if len({normalize_space(row.get('action')) for row in group}) > 1:
                    same_millisecond_cross_action_groups += 1
        open_jump_in: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in ordered:
            action = normalize_space(row.get('action'))
            query_key = normalize_query(row.get('query'))
            if action == 'JUMP_IN':
                open_jump_in[query_key].append(row)
            elif action == 'JUMP_OUT':
                candidates = open_jump_in.get(query_key, [])
                if len(candidates) == 1:
                    start = candidates[0].get('__timestamp__')
                    end = row.get('__timestamp__')
                    if start is not None and end is not None and (end >= start):
                        jump_unique_pair_durations.append(end - start)
                    else:
                        jump_ambiguous_events += 2
                elif not candidates:
                    jump_unmatched_out_events += 1
                else:
                    jump_ambiguous_events += len(candidates) + 1
                open_jump_in[query_key] = []
        jump_unmatched_in_events += sum((len(candidates) for candidates in open_jump_in.values()))
    rows: list[dict[str, Any]] = []
    schemas: dict[str, Any] = {}
    for action in sorted(by_action):
        action_rows = by_action[action]
        timestamps = [row['__timestamp__'] for row in action_rows if row.get('__timestamp__') is not None]
        key_counts: Counter[str] = Counter()
        structure_counts: Counter[tuple[str, ...]] = Counter()
        for row in action_rows:
            pairs = parse_payload_pairs(row.get('content'))
            keys = tuple((key for key, _ in pairs))
            structure_counts[keys] += 1
            key_counts.update(set(keys))
        payload_action_matches = sum((normalize_space(row.get('__payload__', {}).get('ACTION')) == action for row in action_rows))
        query_column_count = sum((bool(normalize_space(row.get('query'))) for row in action_rows))
        payload_query_count = sum((bool(normalize_space(row.get('__payload__', {}).get('QUERY'))) for row in action_rows))
        url_count = sum((any((normalize_space(row.get('__payload__', {}).get(key)) for key in ('src', 'url', 'target', 'dest'))) for row in action_rows))
        result_count = sum((bool(normalize_space(row.get('__payload__', {}).get('result'))) for row in action_rows))
        rank_count = sum((bool(normalize_space(row.get('__payload__', {}).get('rank'))) for row in action_rows))
        page_count = sum((any((normalize_space(row.get('__payload__', {}).get(key)) for key in ('page', 'FROM', 'TO'))) for row in action_rows))
        interpretation, evidence = SEMANTIC_INTERPRETATIONS.get(action, ('unknown_raw_event', 'No interpretation beyond the observed payload structure is asserted.'))
        rows.append({'action': action, 'event_count': len(action_rows), 'payload_action_match_count': payload_action_matches, 'payload_action_match_ratio': round(payload_action_matches / len(action_rows), 8), 'timestamp_parse_count': len(timestamps), 'timestamp_parse_ratio': round(len(timestamps) / len(action_rows), 8), 'timestamp_min_epoch_ms': min(timestamps) if timestamps else '', 'timestamp_max_epoch_ms': max(timestamps) if timestamps else '', 'column_query_nonempty_count': query_column_count, 'payload_query_nonempty_count': payload_query_count, 'url_payload_count': url_count, 'result_id_payload_count': result_count, 'rank_payload_count': rank_count, 'page_or_boundary_payload_count': page_count, 'most_common_predecessor': predecessor[action].most_common(1)[0][0] if predecessor[action] else '', 'most_common_successor': successor[action].most_common(1)[0][0] if successor[action] else '', 'interpretation': interpretation, 'evidence': evidence})
        schemas[action] = {'event_count': len(action_rows), 'payload_key_presence': {key: {'count': count, 'ratio': round(count / len(action_rows), 8)} for key, count in sorted(key_counts.items())}, 'payload_structures': [{'keys_in_order': list(keys), 'count': count} for keys, count in structure_counts.most_common()], 'interpretation': interpretation, 'interpretation_evidence': evidence, 'values_redacted': True}
    sequence_audit = {'schema_version': 'KDD19_EVENT_SEQUENCE_AUDIT_v1', 'event_count': len(logs), 'session_candidate_count': len(by_session), 'session_event_count_min': min(session_event_counts), 'session_event_count_max': max(session_event_counts), 'same_millisecond': {'groups': same_millisecond_groups, 'events_in_groups': same_millisecond_events, 'cross_action_groups': same_millisecond_cross_action_groups, 'tie_break_rule': 'original_source_row_number_then_source_id'}, 'source_order_violations': source_order_violations, 'timestamp_decrease_count_in_source_order': timestamp_order_violations, 'action_predecessors': {action: dict(counts.most_common()) for action, counts in sorted(predecessor.items())}, 'action_successors': {action: dict(counts.most_common()) for action, counts in sorted(successor.items())}, 'jump_in_out_pairing_audit': {'method': 'same participant-task and exact normalized query; pair only when exactly one open JUMP_IN precedes JUMP_OUT', 'unique_pair_count': len(jump_unique_pair_durations), 'unmatched_jump_in_event_count': jump_unmatched_in_events, 'unmatched_jump_out_event_count': jump_unmatched_out_events, 'ambiguous_event_count': jump_ambiguous_events, 'duration_ms_summary_for_unique_pairs': {'minimum': min(jump_unique_pair_durations) if jump_unique_pair_durations else None, 'median': sorted(jump_unique_pair_durations)[len(jump_unique_pair_durations) // 2] if jump_unique_pair_durations else None, 'mean': round(sum(jump_unique_pair_durations) / len(jump_unique_pair_durations), 8) if jump_unique_pair_durations else None, 'maximum': max(jump_unique_pair_durations) if jump_unique_pair_durations else None}, 'dwell_time_field_generated': False, 'ambiguous_pairs_not_imputed': True}, 'api_called': False}
    payload_schema = {'schema_version': 'KDD19_LOG_PAYLOAD_SCHEMA_v1', 'parser': {'record_separator': 'tab', 'key_value_separator': 'first_equals', 'timestamp_keys': ['TIME', 'TIMESTAMP'], 'values_redacted': True}, 'actions': schemas, 'api_called': False}
    return (rows, payload_schema, sequence_audit)
