from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from data.preparation.kdd19_userstudy.analyze_endpoints import analyze_endpoints
from data.preparation.kdd19_userstudy.build_resolution_pilot import OUTPUTS as STAGE_TWO_OUTPUTS, _frozen_hashes, _historical_hashes, _session_projection, _tiangong_strict_hashes
from data.preparation.kdd19_userstudy.map_clicks import map_clicks
from data.preparation.kdd19_userstudy.reconstruct_serp_instances import reconstruct_serp_instances
from data.preparation.kdd19_userstudy.resolution_common import derived_session_id, json_text, jsonl_text, load_source_tables, normalize_query, normalize_space, sha256_file, snapshot_files, write_new_or_replace
from data.preparation.kdd19_userstudy.resolve_turns import resolve_turns
AUDIT_OUTPUTS = {'pagination_audit': 'resolution/kdd19_pagination_session_audit_v1.json', 'paginated_sessions': 'resolution/kdd19_paginated_sessions_v1.jsonl', 'projection_v2': 'resolution/kdd19_strict_complete_projection_v2.json', 'selection_bias': 'audit/kdd19_strict_selection_bias_audit_v1.json', 'selection_bias_report': 'audit/kdd19_strict_selection_bias_report_v1.md'}
FORMAL_OUTPUTS = {'dataset': 'processed/kdd19_userstudy_strict_complete_4to10_v1.jsonl', 'schema': 'processed/kdd19_userstudy_strict_complete_4to10_schema_v1.json', 'exclusions': 'processed/kdd19_userstudy_strict_complete_exclusions_v1.jsonl', 'manifest': 'manifests/kdd19_userstudy_strict_complete_4to10_manifest_v1.json', 'leakage_audit': 'audits/kdd19_userstudy_strict_complete_leakage_audit_v1.json'}
PRIMARY_PAGINATION_DETECTORS = ('goto_page_event', 'click_payload_page_gt1', 'other_payload_page_gt1', 'explicit_page_target_gt1')

def _int_page(value: Any) -> int | None:
    text = normalize_space(value)
    if not text:
        return None
    match = re.fullmatch('(?:page[_\\s-]*)?(\\d+)', text, flags=re.I)
    return int(match.group(1)) if match else None

def _explicit_page_target(value: Any) -> int | None:
    text = normalize_space(value)
    patterns = ('(?:^|[_/=\\s-])page[_\\s-]*(\\d+)(?:$|[&/?_\\s-])', '(?:^|[?&])page=(\\d+)(?:$|&)', '(?:^|[_/=\\s-])p[_\\s-]*(\\d+)(?:$|[&/?_\\s-])')
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.I)
        if match:
            return int(match.group(1))
    return None

def detect_pagination_sessions(logs: Iterable[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    evidence_by_session: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    goto_event_count = 0
    click_page_gt1_count = 0
    other_page_gt1_count = 0
    for row in logs:
        student = normalize_space(row.get('studentID'))
        task_id = normalize_space(row.get('task_id'))
        if not student or not task_id:
            continue
        sid = derived_session_id(student, task_id)
        action = normalize_space(row.get('action')).upper()
        payload = {normalize_space(key).casefold(): normalize_space(value) for key, value in row.get('__payload__', {}).items()}
        detectors: set[str] = set()
        page_value = _int_page(payload.get('page'))
        if action == 'GOTO_PAGE':
            goto_event_count += 1
            detectors.add('goto_page_event')
        if action == 'CLICK' and page_value is not None and (page_value > 1):
            click_page_gt1_count += 1
            detectors.add('click_payload_page_gt1')
        if action != 'CLICK' and page_value is not None and (page_value > 1):
            other_page_gt1_count += 1
            detectors.add('other_payload_page_gt1')
        explicit_targets: list[dict[str, Any]] = []
        for key, value in payload.items():
            if key not in {'to', 'from', 'url', 'target', 'page', 'current_page'}:
                continue
            detected_page = _explicit_page_target(value)
            if action != 'GOTO_PAGE' and detected_page is not None and (detected_page > 1):
                detectors.add('explicit_page_target_gt1')
                explicit_targets.append({'payload_key': key, 'page': detected_page})
        if detectors:
            evidence_by_session[sid].append({'source_row_number': row['__source_row_number__'], 'source_id': normalize_space(row.get('id')), 'timestamp': row.get('__timestamp__'), 'action': action, 'query': normalize_space(row.get('query')), 'detectors': sorted(detectors), 'payload_page': page_value, 'explicit_page_targets': explicit_targets})
    sessions: dict[str, dict[str, Any]] = {}
    detector_sessions: defaultdict[str, set[str]] = defaultdict(set)
    for sid, evidence in sorted(evidence_by_session.items()):
        detectors = sorted({detector for item in evidence for detector in item['detectors']})
        for detector in detectors:
            detector_sessions[detector].add(sid)
        source_student_id = ''
        source_task_id = ''
        first = next((row for row in logs if derived_session_id(row.get('studentID'), row.get('task_id')) == sid), None)
        if first:
            source_student_id = normalize_space(first.get('studentID'))
            source_task_id = normalize_space(first.get('task_id'))
        sessions[sid] = {'schema_version': 'KDD19_PAGINATED_SESSION_v1', 'derived_session_id': sid, 'source_student_id': source_student_id, 'source_task_id': source_task_id, 'pagination_detected': True, 'exclusion_reason_code': 'pagination_detected', 'detectors': detectors, 'evidence_event_count': len(evidence), 'evidence': sorted(evidence, key=lambda item: (item['timestamp'] if item['timestamp'] is not None else 10 ** 20, item['source_row_number'])), 'page_level_serp_reconstructed': False, 'partial_session_retained': False, 'whole_session_excluded': True}
    goto_sessions = detector_sessions['goto_page_event']
    click_sessions = detector_sessions['click_payload_page_gt1']
    other_sessions = detector_sessions['other_payload_page_gt1'] | detector_sessions['explicit_page_target_gt1']
    evidence_type_count = {sid: sum((sid in goto_sessions, sid in click_sessions, sid in other_sessions)) for sid in sessions}
    statistics_payload = {'goto_page_event_count': goto_event_count, 'goto_page_distinct_session_count': len(goto_sessions), 'click_page_gt1_event_count': click_page_gt1_count, 'click_page_gt1_distinct_session_count': len(click_sessions), 'other_explicit_page_gt1_event_count': other_page_gt1_count, 'other_explicit_page_gt1_distinct_session_count': len(other_sessions), 'pagination_distinct_session_count': len(sessions), 'only_goto_page_session_count': sum((sid in goto_sessions and sid not in click_sessions and (sid not in other_sessions) for sid in sessions)), 'only_click_page_gt1_session_count': sum((sid in click_sessions and sid not in goto_sessions and (sid not in other_sessions) for sid in sessions)), 'only_other_explicit_page_session_count': sum((sid in other_sessions and sid not in goto_sessions and (sid not in click_sessions) for sid in sessions)), 'multiple_evidence_type_session_count': sum((count >= 2 for count in evidence_type_count.values()))}
    return (sessions, statistics_payload)

def _counter_distribution(values: Iterable[int]) -> dict[str, int]:
    return {str(key): count for key, count in sorted(Counter(values).items())}

def _numeric_summary(values: Iterable[int]) -> dict[str, Any]:
    items = list(values)
    if not items:
        return {'count': 0, 'min': None, 'max': None, 'mean': None, 'median': None}
    return {'count': len(items), 'min': min(items), 'max': max(items), 'mean': round(statistics.fmean(items), 8), 'median': statistics.median(items)}

def _pairwise_overlap(reason_sessions: dict[str, set[str]]) -> dict[str, int]:
    result: dict[str, int] = {}
    names = sorted(reason_sessions)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            count = len(reason_sessions[left] & reason_sessions[right])
            if count:
                result[f'{left} & {right}'] = count
    return result

def _load_pipeline(source_root: Path) -> dict[str, Any]:
    tables = load_source_tables(source_root)
    turns_by_session, comparisons, turn_issues, turn_statistics = resolve_turns(tables)
    instances, serp_statistics, serp_conflicts, turn_serp_join = reconstruct_serp_instances(tables['anno_searchresult.csv'], turns_by_session)
    endpoint_rows, endpoint_statistics, endpoints = analyze_endpoints(tables, turns_by_session, comparisons)
    click_mappings, click_statistics, unmapped_clicks = map_clicks(tables['anno_log.csv'], turns_by_session, instances, endpoints)
    v1_projection, v1_exclusions, v1_reasons = _session_projection(turns_by_session, comparisons, endpoints, click_mappings, {instance['serp_instance_id']: instance for instance in instances})
    pagination, pagination_counts = detect_pagination_sessions(tables['anno_log.csv'])
    return {'tables': tables, 'turns_by_session': turns_by_session, 'comparisons': comparisons, 'turn_issues': turn_issues, 'turn_statistics': turn_statistics, 'instances': instances, 'instance_by_id': {instance['serp_instance_id']: instance for instance in instances}, 'serp_statistics': serp_statistics, 'serp_conflicts': serp_conflicts, 'turn_serp_join': turn_serp_join, 'endpoint_rows': endpoint_rows, 'endpoint_statistics': endpoint_statistics, 'endpoints': endpoints, 'click_mappings': click_mappings, 'click_statistics': click_statistics, 'unmapped_clicks': unmapped_clicks, 'v1_projection': v1_projection, 'v1_exclusions': v1_exclusions, 'v1_reasons': v1_reasons, 'pagination': pagination, 'pagination_counts': pagination_counts}

def _build_projection_v2(bundle: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    turns_by_session = bundle['turns_by_session']
    pagination_ids = set(bundle['pagination'])
    reasons_by_session = {sid: set(bundle['v1_reasons'].get(sid, [])) for sid in turns_by_session}
    for sid in pagination_ids:
        reasons_by_session[sid].add('pagination_detected')
    click_by_turn: defaultdict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for mapping in bundle['click_mappings']:
        if mapping.get('derived_turn_id'):
            click_by_turn[mapping['derived_session_id'], mapping['derived_turn_id']].append(mapping)
    retained_ids = sorted((sid for sid, reasons in reasons_by_session.items() if not reasons))
    excluded_ids = sorted(set(turns_by_session) - set(retained_ids))
    reason_sessions: defaultdict[str, set[str]] = defaultdict(set)
    exclusions: list[dict[str, Any]] = []
    for sid in excluded_ids:
        reasons = sorted(reasons_by_session[sid])
        for reason in reasons:
            reason_sessions[reason].add(sid)
        turns = sorted(turns_by_session[sid], key=lambda item: item['turn_position'])
        v1_record = next((row for row in bundle['v1_exclusions'] if row['derived_session_id'] == sid), {})
        problem_turn_ids = set(v1_record.get('problem_turn_ids', []))
        if sid in pagination_ids:
            problem_turn_ids.update((turn['derived_turn_id'] for turn in turns))
        exclusions.append({'schema_version': 'KDD19_STRICT_COMPLETE_EXCLUDED_SESSION_v1', 'derived_session_id': sid, 'source_student_id': turns[0]['source_student_id'] if turns else None, 'source_task_id': turns[0]['source_task_id'] if turns else None, 'candidate_turn_count': len(turns), 'exclusion_reason_codes': reasons, 'problem_turn_ids': sorted(problem_turn_ids), 'reason_overlap_count': len(reasons), 'pagination_detected': sid in pagination_ids, 'whole_session_excluded': True})
    result_count = 0
    positive = 0
    negative = 0
    no_click_turns = 0
    retained_lengths: list[int] = []
    for sid in retained_ids:
        turns = turns_by_session[sid]
        retained_lengths.append(len(turns))
        for turn in turns:
            instance = bundle['instance_by_id'][turn['serp_instance_id']]
            k = min(10, instance['result_count'])
            result_count += k
            labels = {mapping['mapped_rank_one_based'] for mapping in click_by_turn[sid, turn['derived_turn_id']] if mapping['mapped_unique'] and mapping['mapped_rank_one_based'] is not None and (mapping['mapped_rank_one_based'] <= 10)}
            positive += len(labels)
            negative += k - len(labels)
            no_click_turns += not labels
    retained_turn_count = sum((len(turns_by_session[sid]) for sid in retained_ids))
    pagination_overlap_v1 = {reason: len(pagination_ids & sessions) for reason, sessions in sorted({reason: {sid for sid, reasons in bundle['v1_reasons'].items() if reason in reasons} for reason in {reason for reasons in bundle['v1_reasons'].values() for reason in reasons}}.items()) if pagination_ids & sessions}
    projection = {'schema_version': 'KDD19_STRICT_COMPLETE_PROJECTION_v2', 'projection_only': True, 'formal_dataset_created': False, 'whole_session_filtering': True, 'pagination_policy': 'exclude_entire_session_on_verified_pagination', 'candidate_session_count': len(turns_by_session), 'projected_excluded_session_count': len(excluded_ids), 'projected_retained_session_count': len(retained_ids), 'projected_retained_turn_count': retained_turn_count, 'projected_retained_result_count_after_deterministic_top10': result_count, 'projected_shared_session_count_query_click_stop': len(retained_ids), 'projected_targets': {'query_user_submitted_target_turn_count': retained_turn_count, 'click_target_turn_count': retained_turn_count, 'stop_target_turn_count': retained_turn_count, 'three_module_common_user_submitted_turn_count': retained_turn_count}, 'projected_click_examples': {'positive_rank_labels': positive, 'negative_displayed_results': negative, 'turns_without_positive_click': no_click_turns}, 'pagination_distinct_session_count': len(pagination_ids), 'pagination_candidate_turn_count': sum((len(turns_by_session[sid]) for sid in pagination_ids)), 'pagination_overlap_with_projection_v1_reasons': pagination_overlap_v1, 'pagination_sessions_previously_retained_by_v1': len(pagination_ids - set(bundle['v1_reasons'])), 'projection_v1_to_v2_delta': {'retained_session_count': len(retained_ids) - bundle['v1_projection']['projected_retained_session_count'], 'retained_turn_count': retained_turn_count - bundle['v1_projection']['projected_retained_turn_count'], 'retained_result_count': result_count - bundle['v1_projection']['projected_retained_result_count_after_deterministic_top10']}, 'exclusion_reason_session_counts': {reason: len(sessions) for reason, sessions in sorted(reason_sessions.items())}, 'pairwise_reason_overlap_session_counts': _pairwise_overlap(reason_sessions), 'candidate_session_length_distribution': _counter_distribution((len(turns) for turns in turns_by_session.values())), 'projected_retained_session_length_distribution': _counter_distribution(retained_lengths), 'projected_retained_session_ids': retained_ids, 'observation': None, 'api_called': False, 'model_called': False}
    return (projection, exclusions)

def _build_pagination_audit(bundle: dict[str, Any], projection: dict[str, Any]) -> dict[str, Any]:
    counts = dict(bundle['pagination_counts'])
    counts.update({'schema_version': 'KDD19_PAGINATION_SESSION_AUDIT_v1', 'decision': 'exclude_entire_session', 'goto_page_is_not_a_query_turn': True, 'serp_length_gt10_alone_is_not_pagination': True, 'multiple_begin_search_alone_is_not_pagination': True, 'page_level_serp_reconstructed': False, 'paginated_session_candidate_turn_count': projection['pagination_candidate_turn_count'], 'overlap_with_projection_v1_exclusion_reasons': projection['pagination_overlap_with_projection_v1_reasons'], 'post_pagination_projection': {'retained_session_count': projection['projected_retained_session_count'], 'retained_turn_count': projection['projected_retained_turn_count'], 'retained_result_count': projection['projected_retained_result_count_after_deterministic_top10'], 'query_target_count': projection['projected_targets']['query_user_submitted_target_turn_count'], 'click_target_count': projection['projected_targets']['click_target_turn_count'], 'stop_target_count': projection['projected_targets']['stop_target_turn_count']}, 'api_called': False, 'model_called': False})
    return counts

def _group_statistics(session_ids: set[str], bundle: dict[str, Any], reasons: dict[str, list[str]]) -> dict[str, Any]:
    turns_by_session = bundle['turns_by_session']
    comparison_by_sid = {row['derived_session_id']: row for row in bundle['comparisons']}
    endpoint_by_sid = bundle['endpoints']
    clicks_by_sid = Counter((mapping['derived_session_id'] for mapping in bundle['click_mappings']))
    participant_ids = {turns_by_session[sid][0]['source_student_id'] for sid in session_ids if turns_by_session[sid]}
    task_ids = {turns_by_session[sid][0]['source_task_id'] for sid in session_ids if turns_by_session[sid]}
    lengths = [len(turns_by_session[sid]) for sid in session_ids]
    query_counts = [sum((turn['query_origin'] == 'user_submitted' for turn in turns_by_session[sid])) for sid in session_ids]
    serp_lengths = [turn['serp_result_count'] for sid in session_ids for turn in turns_by_session[sid] if turn.get('serp_instance_id')]
    repeated_sessions = {sid for sid in session_ids if comparison_by_sid[sid]['repeated_user_query_occurrence_count'] > 0}
    reason_counts = Counter((reason for sid in session_ids for reason in reasons.get(sid, [])))
    return {'session_count': len(session_ids), 'participant_count': len(participant_ids), 'participant_ids': sorted(participant_ids), 'task_count': len(task_ids), 'task_ids': sorted(task_ids), 'session_length_summary': _numeric_summary(lengths), 'session_length_distribution': _counter_distribution(lengths), 'query_count': sum(query_counts), 'query_count_per_session_summary': _numeric_summary(query_counts), 'repeated_query_session_count': len(repeated_sessions), 'repeated_query_session_ratio': round(len(repeated_sessions) / len(session_ids), 8) if session_ids else None, 'click_event_count': sum((clicks_by_sid[sid] for sid in session_ids)), 'click_event_per_session_summary': _numeric_summary((clicks_by_sid[sid] for sid in session_ids)), 'uniquely_joined_serp_length_summary': _numeric_summary(serp_lengths), 'endpoint_type_counts': dict(sorted(Counter((endpoint_by_sid[sid]['endpoint_classification'] for sid in session_ids)).items())), 'pagination_session_count': len(session_ids & set(bundle['pagination'])), 'pagination_session_ratio': round(len(session_ids & set(bundle['pagination'])) / len(session_ids), 8) if session_ids else None, 'major_exclusion_reason_counts': dict(sorted(reason_counts.items()))}

def _build_selection_bias(bundle: dict[str, Any], projection: dict[str, Any], exclusions: list[dict[str, Any]]) -> dict[str, Any]:
    retained = set(projection['projected_retained_session_ids'])
    all_sessions = set(bundle['turns_by_session'])
    excluded = all_sessions - retained
    reasons = {row['derived_session_id']: row['exclusion_reason_codes'] for row in exclusions}
    task_candidate = Counter((turns[0]['source_task_id'] for turns in bundle['turns_by_session'].values() if turns))
    task_retained = Counter((bundle['turns_by_session'][sid][0]['source_task_id'] for sid in retained if bundle['turns_by_session'][sid]))
    per_task = {}
    for task_id in sorted(task_candidate):
        total = task_candidate[task_id]
        kept = task_retained[task_id]
        per_task[task_id] = {'candidate_session_count': total, 'retained_session_count': kept, 'excluded_session_count': total - kept, 'retention_rate': round(kept / total, 8)}
    reason_sessions: defaultdict[str, set[str]] = defaultdict(set)
    for sid, session_reasons in reasons.items():
        for reason in session_reasons:
            reason_sessions[reason].add(sid)
    return {'schema_version': 'KDD19_STRICT_SELECTION_BIAS_AUDIT_v1', 'comparison': 'projection_v2_retained_vs_whole_session_excluded', 'retained': _group_statistics(retained, bundle, reasons), 'excluded': _group_statistics(excluded, bundle, reasons), 'overall': _group_statistics(all_sessions, bundle, reasons), 'task_retention': per_task, 'participant_overlap_count': len(set(_group_statistics(retained, bundle, reasons)['participant_ids']) & set(_group_statistics(excluded, bundle, reasons)['participant_ids'])), 'exclusion_reason_session_counts': {reason: len(sessions) for reason, sessions in sorted(reason_sessions.items())}, 'exclusion_reason_pairwise_overlap_session_counts': _pairwise_overlap(reason_sessions), 'interpretation': {'strict_filter_is_selection_neutral': False, 'reason': 'Strict relationship, endpoint, click and pagination requirements select a non-random subset; all reported comparisons must be retained.', 'external_evaluation_only': True, 'development_or_test_split_created': False}, 'api_called': False, 'model_called': False}

def _selection_bias_report(audit: dict[str, Any]) -> str:
    retained = audit['retained']
    excluded = audit['excluded']
    task_lines = '\n'.join((f"- Task {task}: {values['retained_session_count']}/{values['candidate_session_count']} retained ({values['retention_rate']:.2%})" for task, values in audit['task_retention'].items()))
    return f"# KDD19 UserStudy strict-complete selection-bias audit v1\n\n## Decision\n\nThe strict-complete subset is **not selection-neutral**. It is an external-only\nevaluation subset selected by verified turn boundaries, unique stored SERPs,\nuniquely mapped clicks, reliable endpoints, and the absence of verified pagination.\n\n## Coverage\n\n- Retained sessions: {retained['session_count']}\n- Excluded sessions: {excluded['session_count']}\n- Retained participants: {retained['participant_count']}\n- Excluded participants: {excluded['participant_count']}\n- Retained tasks: {retained['task_count']}\n- Excluded tasks: {excluded['task_count']}\n- Participant overlap: {audit['participant_overlap_count']}\n\n## Session and interaction differences\n\n- Retained session length: `{json.dumps(retained['session_length_summary'], ensure_ascii=False, sort_keys=True)}`\n- Excluded session length: `{json.dumps(excluded['session_length_summary'], ensure_ascii=False, sort_keys=True)}`\n- Retained repeated-query session ratio: {retained['repeated_query_session_ratio']}\n- Excluded repeated-query session ratio: {excluded['repeated_query_session_ratio']}\n- Retained click events: {retained['click_event_count']}\n- Excluded click events: {excluded['click_event_count']}\n- Retained joined-SERP length: `{json.dumps(retained['uniquely_joined_serp_length_summary'], ensure_ascii=False, sort_keys=True)}`\n- Excluded joined-SERP length: `{json.dumps(excluded['uniquely_joined_serp_length_summary'], ensure_ascii=False, sort_keys=True)}`\n- Retained pagination sessions: {retained['pagination_session_count']}\n- Excluded pagination sessions: {excluded['pagination_session_count']}\n\n## Task retention\n\n{task_lines}\n\n## Interpretation boundary\n\nThe retained sample must not be described as a random or fully representative\nsample of the original study. Pagination sessions are excluded in full; SERPs\nlonger than ten without pagination evidence are deterministically truncated to\ntop 10. No API or model was called.\n"

def _write_audit_phase(artifact_root: Path, bundle: dict[str, Any], replace_existing: bool) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    projection, exclusions = _build_projection_v2(bundle)
    pagination_audit = _build_pagination_audit(bundle, projection)
    selection_bias = _build_selection_bias(bundle, projection, exclusions)
    payloads = {AUDIT_OUTPUTS['pagination_audit']: json_text(pagination_audit), AUDIT_OUTPUTS['paginated_sessions']: jsonl_text((bundle['pagination'][sid] for sid in sorted(bundle['pagination']))), AUDIT_OUTPUTS['projection_v2']: json_text(projection), AUDIT_OUTPUTS['selection_bias']: json_text(selection_bias), AUDIT_OUTPUTS['selection_bias_report']: _selection_bias_report(selection_bias)}
    for relative, payload in payloads.items():
        write_new_or_replace(artifact_root / relative, payload, replace_existing=replace_existing)
    return (projection, exclusions, selection_bias)

def validate_audit_gate(artifact_root: Path, bundle: dict[str, Any]) -> dict[str, Any]:
    for relative in AUDIT_OUTPUTS.values():
        path = artifact_root / relative
        if not path.exists() or path.stat().st_size == 0:
            raise AssertionError(f'Missing or empty audit gate output: {relative}')
    pagination = json.loads((artifact_root / AUDIT_OUTPUTS['pagination_audit']).read_text(encoding='utf-8'))
    projection = json.loads((artifact_root / AUDIT_OUTPUTS['projection_v2']).read_text(encoding='utf-8'))
    bias = json.loads((artifact_root / AUDIT_OUTPUTS['selection_bias']).read_text(encoding='utf-8'))
    jsonl_sessions = [json.loads(line) for line in (artifact_root / AUDIT_OUTPUTS['paginated_sessions']).read_text(encoding='utf-8').splitlines() if line]
    checks = {'pagination_count_reconciles': pagination['pagination_distinct_session_count'] == len(jsonl_sessions) == len(bundle['pagination']), 'projection_whole_session_filtering': projection['whole_session_filtering'], 'pagination_entire_session_policy': projection['pagination_policy'] == 'exclude_entire_session_on_verified_pagination', 'selection_bias_partition_reconciles': bias['retained']['session_count'] + bias['excluded']['session_count'] == bias['overall']['session_count'], 'no_api': not (pagination['api_called'] or projection['api_called'] or bias['api_called']), 'no_model': not (pagination['model_called'] or projection['model_called'] or bias['model_called'])}
    if not all(checks.values()):
        raise AssertionError(f'Audit gate failed: {checks}')
    return checks

def _build_records(bundle: dict[str, Any], retained_ids: list[str]) -> list[dict[str, Any]]:
    click_by_turn: defaultdict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for mapping in bundle['click_mappings']:
        if mapping.get('derived_turn_id'):
            click_by_turn[mapping['derived_session_id'], mapping['derived_turn_id']].append(mapping)
    records: list[dict[str, Any]] = []
    for sid in retained_ids:
        turns = sorted(bundle['turns_by_session'][sid], key=lambda item: item['turn_position'])
        history: list[dict[str, Any]] = []
        for turn in turns:
            instance = bundle['instance_by_id'][turn['serp_instance_id']]
            results = []
            for result in instance['results'][:10]:
                original_rank = result['canonical_rank_candidate_one_based']
                results.append({'result_rank': len(results) + 1, 'original_result_rank': original_rank, 'source_result_id': result['source_result_id'], 'title': result['title'], 'snippet': result['snippet'], 'url': result['url']})
            mappings = click_by_turn[sid, turn['derived_turn_id']]
            labels = sorted({mapping['mapped_rank_one_based'] for mapping in mappings if mapping['mapped_unique'] and mapping['mapped_rank_one_based'] is not None and (mapping['mapped_rank_one_based'] <= 10)})
            record = {'schema_version': 'KDD19_USERSTUDY_STRICT_COMPLETE_4TO10_v1', 'dataset': 'kdd19_userstudy', 'evaluation_policy': 'external_evaluation_only', 'external_evaluation_only': True, 'replay_mode': 'stored_serp', 'generated_query_used_for_retrieval': False, 'session_id': sid, 'source_student_id': turn['source_student_id'], 'source_task_id': turn['source_task_id'], 'turn_id': turn['derived_turn_id'], 'turn_position': turn['turn_position'], 'query_origin': turn['query_origin'], 'task': {'scenario': turn['task_scenario'], 'question': turn['task_question'], 'provenance': 'anno_task.csv'}, 'visible_history': [dict(item) for item in history], 'current_query': turn['query'], 'stored_serp': results, 'observation': None, 'module_eligibility': {'query': turn['query_origin'] == 'user_submitted', 'click': True, 'stop': True}, 'evaluation_targets': {'query': turn['query'], 'click_labels': labels, 'stop': {'label_type': 'observed_session_end', 'value': turn['observed_session_end']}}, 'model_visible_field_policy': {'query': ['task', 'visible_history'], 'click': ['task', 'visible_history', 'current_query', 'stored_serp'], 'stop': ['task', 'visible_history', 'current_query', 'stored_serp', 'current_turn_observed_clicks'], 'evaluation_targets_visible': False}}
            records.append(record)
            history.append({'turn_id': turn['derived_turn_id'], 'turn_position': turn['turn_position'], 'query': turn['query'], 'observed_clicked_result_ranks': labels, 'observation': None})
    return records

def _schema() -> dict[str, Any]:
    return {'$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'KDD19 UserStudy strict complete stored-SERP turn', 'schema_version': 'KDD19_USERSTUDY_STRICT_COMPLETE_4TO10_SCHEMA_v1', 'type': 'object', 'required': ['session_id', 'turn_id', 'turn_position', 'task', 'visible_history', 'current_query', 'stored_serp', 'observation', 'module_eligibility', 'evaluation_targets'], 'properties': {'session_id': {'type': 'string', 'minLength': 1}, 'turn_id': {'type': 'string', 'minLength': 1}, 'turn_position': {'type': 'integer', 'minimum': 1}, 'stored_serp': {'type': 'array', 'minItems': 4, 'maxItems': 10, 'items': {'type': 'object', 'required': ['result_rank', 'original_result_rank', 'source_result_id', 'title', 'snippet', 'url']}}, 'observation': {'type': 'null'}, 'external_evaluation_only': {'const': True}, 'replay_mode': {'const': 'stored_serp'}}, 'label_separation': {'evaluation_targets_are_model_visible': False, 'stop_label_semantics': 'observed_session_end'}, 'development_or_test_split_created': False}

def _validate_records(records: list[dict[str, Any]], retained_ids: list[str], pagination_ids: set[str]) -> dict[str, Any]:
    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record['session_id']].append(record)
    checks = {'shared_sessions_match_projection': set(grouped) == set(retained_ids), 'no_pagination_sessions': not set(grouped) & pagination_ids, 'all_sessions_at_least_two_turns': all((len(turns) >= 2 for turns in grouped.values())), 'serp_length_4_to_10': all((4 <= len(record['stored_serp']) <= 10 for record in records)), 'rank_continuous_one_based': all(([item['result_rank'] for item in record['stored_serp']] == list(range(1, len(record['stored_serp']) + 1)) for record in records)), 'click_labels_in_range': all((all((1 <= rank <= len(record['stored_serp']) for rank in record['evaluation_targets']['click_labels'])) for record in records)), 'history_has_only_prior_turns': all((all((item['turn_position'] < record['turn_position'] for item in record['visible_history'])) for record in records)), 'history_is_complete_prefix': all(([item['turn_position'] for item in record['visible_history']] == list(range(1, record['turn_position'])) for record in records)), 'observation_always_null': all((record['observation'] is None and all((item['observation'] is None for item in record['visible_history'])) for record in records)), 'evaluation_targets_not_model_visible': all((not record['model_visible_field_policy']['evaluation_targets_visible'] for record in records)), 'true_stop_only_at_last_turn': all((sum((record['evaluation_targets']['stop']['value'] for record in turns)) == 1 and max((record['turn_position'] for record in turns if record['evaluation_targets']['stop']['value'] == 1)) == max((record['turn_position'] for record in turns)) for turns in grouped.values())), 'external_evaluation_only': all((record['external_evaluation_only'] for record in records)), 'stored_serp_replay': all((record['replay_mode'] == 'stored_serp' and (not record['generated_query_used_for_retrieval']) for record in records))}
    if not all(checks.values()):
        raise AssertionError(f'Formal record validation failed: {checks}')
    return checks

def _protected_hashes(project_root: Path, source_root: Path, artifact_root: Path, legacy_root: Path) -> dict[str, dict[str, str]]:
    first_manifest = json.loads((artifact_root / 'manifests' / 'kdd19_source_inventory_manifest_v1.json').read_text(encoding='utf-8'))
    raw = {name: sha256_file(source_root / name) for name in first_manifest['source']['hashes_before']}
    stage_one = {metadata['path']: sha256_file(artifact_root / metadata['path']) for metadata in first_manifest['outputs'].values() if metadata['path'] != 'manifests/kdd19_source_inventory_manifest_v1.json'}
    stage_two = {relative: sha256_file(artifact_root / relative) for relative in STAGE_TWO_OUTPUTS.values()}
    return {'raw_source': raw, 'stage_one_outputs': stage_one, 'stage_two_outputs': stage_two, 'historical_kdd_assets': _historical_hashes(first_manifest, legacy_root), 'userstudy_frozen_assets': _frozen_hashes(project_root), 'tiangong_strict_assets': _tiangong_strict_hashes(project_root)}

def _write_formal_phase(project_root: Path, source_root: Path, artifact_root: Path, legacy_root: Path, bundle: dict[str, Any], projection: dict[str, Any], exclusions: list[dict[str, Any]], gate_checks: dict[str, Any], replace_existing: bool) -> dict[str, Any]:
    protected_before = _protected_hashes(project_root, source_root, artifact_root, legacy_root)
    retained_ids = projection['projected_retained_session_ids']
    records = _build_records(bundle, retained_ids)
    validation = _validate_records(records, retained_ids, set(bundle['pagination']))
    grouped = Counter((record['session_id'] for record in records))
    result_count = sum((len(record['stored_serp']) for record in records))
    positive = sum((len(record['evaluation_targets']['click_labels']) for record in records))
    no_click_turns = sum((not record['evaluation_targets']['click_labels'] for record in records))
    leakage_audit = {'schema_version': 'KDD19_USERSTUDY_STRICT_COMPLETE_LEAKAGE_AUDIT_v1', 'record_count': len(records), 'session_count': len(grouped), 'checks': validation, 'forbidden_model_visible_sources': {'satisfaction': False, 'relevance': False, 'questionnaire': False, 'session_score': False, 'future_query': False, 'future_click': False, 'stop_target': False, 'endpoint_evidence': False, 'session_total_length': False}, 'observation_always_null': True, 'api_called': False, 'model_called': False, 'credentials_read': False, 'credentials_stored': False}
    formal_payloads = {FORMAL_OUTPUTS['dataset']: jsonl_text(records), FORMAL_OUTPUTS['schema']: json_text(_schema()), FORMAL_OUTPUTS['exclusions']: jsonl_text(exclusions), FORMAL_OUTPUTS['leakage_audit']: json_text(leakage_audit)}
    for relative, payload in formal_payloads.items():
        write_new_or_replace(artifact_root / relative, payload, replace_existing=replace_existing)
    protected_after = _protected_hashes(project_root, source_root, artifact_root, legacy_root)
    if protected_before != protected_after:
        raise AssertionError('A protected raw, stage-one, stage-two, or frozen hash changed')
    output_hashes = {relative: sha256_file(artifact_root / relative) for relative in [*AUDIT_OUTPUTS.values(), FORMAL_OUTPUTS['dataset'], FORMAL_OUTPUTS['schema'], FORMAL_OUTPUTS['exclusions'], FORMAL_OUTPUTS['leakage_audit']]}
    manifest = {'schema_version': 'KDD19_USERSTUDY_STRICT_COMPLETE_MANIFEST_v1', 'status': 'complete', 'created_at_utc': datetime.now(timezone.utc).isoformat(), 'dataset_id': 'kdd19_userstudy', 'scope': 'strict_complete_whole_session_external_evaluation', 'source_absolute_path_persisted': False, 'formal_counts': {'session_count': len(grouped), 'turn_count': len(records), 'result_count': result_count, 'participant_count': len({record['source_student_id'] for record in records}), 'task_count': len({record['source_task_id'] for record in records}), 'query_target_count': len(records), 'click_target_count': len(records), 'stop_target_count': len(records), 'click_positive_rank_count': positive, 'click_negative_displayed_result_count': result_count - positive, 'no_click_turn_count': no_click_turns}, 'whole_session_filtering': True, 'pagination_sessions_excluded': len(bundle['pagination']), 'development_or_test_split_created': False, 'external_evaluation_only': True, 'stored_serp_replay': True, 'audit_gate_checks': gate_checks, 'formal_validation_checks': validation, 'protected_hashes_before': protected_before, 'protected_hashes_after': protected_after, 'protected_hashes_unchanged': True, 'outputs': {relative: {'sha256': digest, 'bytes': (artifact_root / relative).stat().st_size} for relative, digest in sorted(output_hashes.items())}, 'network': {'api_calls': 0, 'model_calls': 0, 'live_search_calls': 0, 'credentials_read': False, 'credentials_stored': False}, 'self_hash_policy': 'manifest SHA-256 is computed after writing and not embedded to avoid circular self-reference'}
    write_new_or_replace(artifact_root / FORMAL_OUTPUTS['manifest'], json_text(manifest), replace_existing=replace_existing)
    manifest['manifest_sha256'] = sha256_file(artifact_root / FORMAL_OUTPUTS['manifest'])
    return manifest

def run(project_root: Path, source_root: Path, artifact_root: Path, legacy_root: Path, phase: str, replace_existing: bool) -> dict[str, Any]:
    bundle = _load_pipeline(source_root)
    projection: dict[str, Any]
    exclusions: list[dict[str, Any]]
    selection_bias: dict[str, Any]
    if phase in {'audit', 'all'}:
        projection, exclusions, selection_bias = _write_audit_phase(artifact_root, bundle, replace_existing)
    else:
        projection = json.loads((artifact_root / AUDIT_OUTPUTS['projection_v2']).read_text(encoding='utf-8'))
        selection_bias = json.loads((artifact_root / AUDIT_OUTPUTS['selection_bias']).read_text(encoding='utf-8'))
        _, exclusions = _build_projection_v2(bundle)
    gate_checks = validate_audit_gate(artifact_root, bundle)
    result = {'phase': phase, 'projection': projection, 'selection_bias': selection_bias, 'audit_gate_checks': gate_checks, 'formal_manifest': None}
    if phase in {'finalize', 'all'}:
        result['formal_manifest'] = _write_formal_phase(project_root, source_root, artifact_root, legacy_root, bundle, projection, exclusions, gate_checks, replace_existing)
    return result

def main() -> None:
    parser = argparse.ArgumentParser(description='Build KDD19 strict-complete whole-session audit and dataset.')
    parser.add_argument('--project-root', type=Path, default=Path.cwd())
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--artifact-root', type=Path, required=True)
    parser.add_argument('--legacy-root', type=Path, required=True)
    parser.add_argument('--phase', choices=('audit', 'finalize', 'all'), default='all')
    parser.add_argument('--replace-existing', action='store_true')
    args = parser.parse_args()
    result = run(args.project_root.resolve(), args.source_root.resolve(), args.artifact_root.resolve(), args.legacy_root.resolve(), args.phase, args.replace_existing)
    print(json.dumps({'phase': result['phase'], 'retained_sessions': result['projection']['projected_retained_session_count'], 'retained_turns': result['projection']['projected_retained_turn_count'], 'retained_results': result['projection']['projected_retained_result_count_after_deterministic_top10'], 'formal_created': result['formal_manifest'] is not None, 'api_called': False, 'model_called': False}, ensure_ascii=False, sort_keys=True))
if __name__ == '__main__':
    main()
