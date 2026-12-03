from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from collections import Counter, defaultdict
from typing import Any
from data.preparation.kdd19_userstudy.resolution_common import derived_session_id, normalize_space, session_key

def analyze_endpoints(tables: dict[str, list[dict[str, Any]]], turns_by_session: dict[str, list[dict[str, Any]]], turn_comparisons: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, dict[str, Any]]]:
    comparison_by_sid = {row['derived_session_id']: row for row in turn_comparisons}
    grouped: dict[str, defaultdict[tuple[str, str], list[dict[str, Any]]]] = {}
    for table_name in ('anno_log.csv', 'anno_querysatisfaction.csv', 'anno_questionnaireanswer.csv', 'anno_sessionannotation.csv'):
        mapping: defaultdict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in tables[table_name]:
            mapping[session_key(row.get('studentID'), row.get('task_id'))].append(row)
        grouped[table_name] = mapping
    participant_session_starts: defaultdict[str, list[tuple[int, str]]] = defaultdict(list)
    for sid, turns in turns_by_session.items():
        if not turns:
            continue
        timestamps = [turn['query_timestamp'] for turn in turns if turn.get('query_timestamp') is not None]
        if timestamps:
            participant_session_starts[turns[0]['source_student_id']].append((min(timestamps), sid))
    for values in participant_session_starts.values():
        values.sort()
    evidence_rows: list[dict[str, Any]] = []
    endpoint_by_session: dict[str, dict[str, Any]] = {}
    for session_row in sorted(tables['anno_sessionannotation.csv'], key=lambda row: (normalize_space(row.get('studentID')), normalize_space(row.get('task_id')))):
        student, task_id = session_key(session_row.get('studentID'), session_row.get('task_id'))
        sid = derived_session_id(student, task_id)
        logs = grouped['anno_log.csv'].get((student, task_id), [])
        qsat = grouped['anno_querysatisfaction.csv'].get((student, task_id), [])
        questionnaire = grouped['anno_questionnaireanswer.csv'].get((student, task_id), [])
        annotations = grouped['anno_sessionannotation.csv'].get((student, task_id), [])
        turns = sorted(turns_by_session.get(sid, []), key=lambda turn: (turn['query_timestamp'] if turn['query_timestamp'] is not None else 10 ** 20, turn['derived_turn_id']))
        explicit_end_rows = [row for row in logs if normalize_space(row.get('action')) == 'SEARCH_END' and row.get('__timestamp__') is not None]
        log_timestamps = [row['__timestamp__'] for row in logs if row.get('__timestamp__') is not None]
        qsat_timestamps = [row['__timestamp__'] for row in qsat if row.get('__timestamp__') is not None]
        questionnaire_timestamps = [row['__timestamp__'] for row in questionnaire if row.get('__timestamp__') is not None]
        annotation_timestamps = [row['__timestamp__'] for row in annotations if row.get('__timestamp__') is not None]
        last_turn_timestamp = max((turn['query_timestamp'] for turn in turns if turn.get('query_timestamp') is not None), default=None)
        last_log_timestamp = max(log_timestamps, default=None)
        last_qsat_timestamp = max(qsat_timestamps, default=None)
        last_questionnaire_timestamp = max(questionnaire_timestamps, default=None)
        annotation_timestamp = annotation_timestamps[0] if len(annotation_timestamps) == 1 else None
        next_session_start = None
        participant_starts = participant_session_starts.get(student, [])
        for start, other_sid in participant_starts:
            if other_sid != sid and last_turn_timestamp is not None and (start > last_turn_timestamp):
                next_session_start = start
                break
        comparison = comparison_by_sid.get(sid, {})
        sequence_consistent = bool(comparison.get('sequence_exact_match', False))
        contradictions: list[str] = []
        if explicit_end_rows:
            explicit_timestamp = max((row['__timestamp__'] for row in explicit_end_rows))
            later_search_rows = [row for row in logs if row.get('__timestamp__') is not None and row['__timestamp__'] > explicit_timestamp and (normalize_space(row.get('action')) in {'QUERY_REFORM', 'BEGIN_SEARCH', 'CLICK'})]
            if later_search_rows:
                contradictions.append('search_activity_after_search_end')
        if annotation_timestamp is not None and last_turn_timestamp is not None and (annotation_timestamp < last_turn_timestamp):
            contradictions.append('session_annotation_before_last_turn')
        if next_session_start is not None and annotation_timestamp is not None and (next_session_start < annotation_timestamp):
            contradictions.append('next_session_starts_before_session_annotation')
        evidence_codes: list[str] = []
        endpoint_timestamp: int | None = None
        if contradictions:
            classification = 'contradictory_endpoint'
        elif explicit_end_rows:
            classification = 'explicit_confirmed'
            endpoint_timestamp = max((row['__timestamp__'] for row in explicit_end_rows))
            evidence_codes.append('explicit_search_end_event')
            if annotation_timestamp is not None and annotation_timestamp >= endpoint_timestamp:
                evidence_codes.append('later_session_annotation')
        else:
            annotation_after_log = annotation_timestamp is not None and last_log_timestamp is not None and (annotation_timestamp >= last_log_timestamp)
            annotation_after_qsat = annotation_timestamp is not None and (last_qsat_timestamp is None or annotation_timestamp >= last_qsat_timestamp)
            terminal_questionnaire = last_questionnaire_timestamp is not None and last_turn_timestamp is not None and (last_questionnaire_timestamp >= last_turn_timestamp)
            no_overlap = next_session_start is None or annotation_timestamp is None or next_session_start >= annotation_timestamp
            if len(annotation_timestamps) == 1 and annotation_after_log and annotation_after_qsat and terminal_questionnaire and no_overlap and sequence_consistent:
                classification = 'strongly_inferred_completed'
                endpoint_timestamp = annotation_timestamp
                evidence_codes.extend(['unique_session_annotation_after_all_log_events', 'session_annotation_after_query_satisfaction', 'questionnaire_event_after_last_turn', 'no_next_session_overlap', 'query_satisfaction_log_sequence_exact_match'])
            else:
                classification = 'uncertain_endpoint'
                if len(annotation_timestamps) != 1:
                    evidence_codes.append('missing_or_nonunique_session_annotation_timestamp')
                if not annotation_after_log:
                    evidence_codes.append('session_annotation_not_after_all_log_events')
                if not annotation_after_qsat:
                    evidence_codes.append('session_annotation_not_after_query_satisfaction')
                if not terminal_questionnaire:
                    evidence_codes.append('no_terminal_questionnaire_evidence')
                if not no_overlap:
                    evidence_codes.append('next_session_overlap')
                if not sequence_consistent:
                    evidence_codes.append('query_satisfaction_log_sequence_mismatch')
        row = {'schema_version': 'KDD19_SESSION_ENDPOINT_EVIDENCE_v1', 'candidate_only': True, 'derived_session_id': sid, 'source_student_id': student, 'source_task_id': task_id, 'endpoint_classification': classification, 'endpoint_timestamp': endpoint_timestamp, 'evidence_codes': evidence_codes, 'contradiction_codes': contradictions, 'explicit_search_end_event_count': len(explicit_end_rows), 'last_turn_timestamp': last_turn_timestamp, 'last_log_timestamp': last_log_timestamp, 'last_query_satisfaction_timestamp': last_qsat_timestamp, 'last_questionnaire_timestamp': last_questionnaire_timestamp, 'session_annotation_timestamp': annotation_timestamp, 'next_participant_session_start_timestamp': next_session_start, 'query_satisfaction_and_log_sequence_exact_match': comparison.get('sequence_exact_match'), 'observed_session_end_semantics': 'observed_session_end_only', 'not_information_need_satisfaction': True, 'source_record_ids': {'search_end': [{'table': row['__source_table__'], 'source_row_number': row['__source_row_number__'], 'source_id': normalize_space(row.get('id'))} for row in explicit_end_rows], 'session_annotation': [{'table': item['__source_table__'], 'source_row_number': item['__source_row_number__'], 'source_id': normalize_space(item.get('id'))} for item in annotations]}}
        evidence_rows.append(row)
        endpoint_by_session[sid] = row
        eligible = classification in {'explicit_confirmed', 'strongly_inferred_completed'}
        for turn in turns:
            turn['endpoint_evidence'] = {'classification': classification, 'evidence_codes': evidence_codes, 'endpoint_timestamp': endpoint_timestamp}
            turn['stop_evaluation_eligible_candidate'] = bool(eligible and (not turn.get('turn_mapping_ambiguous')))
            turn['observed_session_end'] = 0
        if turns and eligible:
            turns[-1]['observed_session_end'] = 1
    classifications = Counter((row['endpoint_classification'] for row in evidence_rows))
    statistics = {'schema_version': 'KDD19_SESSION_ENDPOINT_STATISTICS_v1', 'candidate_only': True, 'session_count': len(evidence_rows), 'classification_counts': dict(sorted(classifications.items())), 'explicit_search_end_event_count': sum((row['explicit_search_end_event_count'] for row in evidence_rows)), 'eligible_session_count': sum((row['endpoint_classification'] in {'explicit_confirmed', 'strongly_inferred_completed'} for row in evidence_rows)), 'stop_label_semantics': 'observed_session_end', 'last_row_alone_confirms_endpoint': False, 'api_called': False}
    return (evidence_rows, statistics, endpoint_by_session)
