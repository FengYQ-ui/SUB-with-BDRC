from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from data.preparation.kdd19_userstudy.analyze_endpoints import analyze_endpoints
from data.preparation.kdd19_userstudy.inspect_event_semantics import inspect_event_semantics
from data.preparation.kdd19_userstudy.map_clicks import map_clicks
from data.preparation.kdd19_userstudy.reconstruct_serp_instances import reconstruct_serp_instances
from data.preparation.kdd19_userstudy.resolution_common import csv_text, json_text, jsonl_text, load_source_tables, normalize_query, sha256_file, snapshot_files, write_new_or_replace
from data.preparation.kdd19_userstudy.resolve_turns import resolve_turns
OUTPUTS = {'action_semantics': 'resolution/kdd19_log_action_semantics_v1.csv', 'payload_schema': 'resolution/kdd19_log_payload_schema_v1.json', 'sequence_audit': 'resolution/kdd19_event_sequence_audit_v1.json', 'turn_comparison': 'resolution/kdd19_turn_reconstruction_comparison_v1.csv', 'turn_issues': 'resolution/kdd19_turn_mapping_issues_v1.jsonl', 'turn_statistics': 'resolution/kdd19_candidate_turn_statistics_v1.json', 'serp_instances': 'resolution/kdd19_serp_instances_candidate_v1.jsonl', 'serp_statistics': 'resolution/kdd19_serp_instance_statistics_v1.json', 'serp_conflicts': 'resolution/kdd19_serp_variant_conflicts_v1.jsonl', 'turn_serp_join': 'resolution/kdd19_turn_serp_join_audit_v1.csv', 'click_mapping': 'resolution/kdd19_click_mapping_candidate_v1.jsonl', 'click_statistics': 'resolution/kdd19_click_mapping_statistics_v1.json', 'unmapped_clicks': 'resolution/kdd19_unmapped_click_audit_v1.jsonl', 'endpoint_evidence': 'resolution/kdd19_session_endpoint_evidence_v1.jsonl', 'endpoint_statistics': 'resolution/kdd19_session_endpoint_statistics_v1.json', 'projection': 'resolution/kdd19_strict_complete_projection_v1.json', 'projected_excluded': 'resolution/kdd19_projected_excluded_sessions_v1.jsonl', 'pilot': 'pilot/kdd19_relationship_resolution_pilot_v1.jsonl', 'pilot_report': 'pilot/kdd19_relationship_resolution_pilot_report_v1.md'}

def _stage_one_hashes(artifact_root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for folder in ('inventory', 'audit', 'manifests'):
        path = artifact_root / folder
        if not path.exists():
            continue
        for item in sorted(path.rglob('*')):
            if item.is_file():
                result[item.relative_to(artifact_root).as_posix()] = sha256_file(item)
    return result

def _tiangong_strict_hashes(project_root: Path) -> dict[str, str]:
    base = project_root / 'dataset_preparation' / 'tiangong_qref' / 'artifacts'
    relatives = ['processed/tiangong_qref_strict_complete_4to10_v1.jsonl', 'audit/strict_complete_excluded_sessions_v1.jsonl', 'audit/strict_complete_statistics_v1.json', 'audit/strict_complete_processing_report_v1.md', 'splits/strict_complete_shared_evaluation_ids_v1.json', 'manifests/strict_complete_manifest_v1.json']
    return {relative: sha256_file(base / relative) for relative in relatives if (base / relative).exists()}

def _historical_hashes(first_stage_manifest: dict[str, Any], legacy_root: Path) -> dict[str, str]:
    expected = first_stage_manifest['historical_kdd_assets']['hashes_after']
    return {relative: sha256_file(legacy_root / relative) for relative in sorted(expected)}

def _frozen_hashes(project_root: Path) -> dict[str, str]:
    from experiments.verify_frozen_assets import EXPECTED
    return {relative: sha256_file(project_root / relative) for relative in sorted(EXPECTED)}

def _clicks_by_turn(mappings: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    result: defaultdict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for mapping in mappings:
        if mapping.get('derived_turn_id'):
            result[mapping['derived_session_id'], mapping['derived_turn_id']].append(mapping)
    return result

def _session_projection(turns_by_session: dict[str, list[dict[str, Any]]], comparisons: list[dict[str, Any]], endpoint_by_session: dict[str, dict[str, Any]], click_mappings: list[dict[str, Any]], instance_by_id: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, list[str]]]:
    comparison_by_sid = {row['derived_session_id']: row for row in comparisons}
    click_by_turn = _clicks_by_turn(click_mappings)
    excluded: list[dict[str, Any]] = []
    retained: list[str] = []
    reasons_by_session: dict[str, list[str]] = {}
    reason_sessions: defaultdict[str, set[str]] = defaultdict(set)
    retained_turns = 0
    retained_results = 0
    query_targets = 0
    click_targets = 0
    stop_targets = 0
    common_turns = 0
    click_positive = 0
    click_negative = 0
    no_click_turns = 0
    retained_lengths: list[int] = []
    candidate_lengths: list[int] = []
    for sid, turns in sorted(turns_by_session.items()):
        turns = sorted(turns, key=lambda turn: turn['turn_position'])
        candidate_lengths.append(len(turns))
        reasons: set[str] = set()
        problem_turn_ids: set[str] = set()
        comparison = comparison_by_sid.get(sid, {})
        endpoint = endpoint_by_session.get(sid, {})
        if any((not turn.get('task_scenario') or not turn.get('task_question') for turn in turns)):
            reasons.add('task_missing_or_conflict')
        if len(turns) < 2:
            reasons.add('fewer_than_2_candidate_turns')
        if any((turn.get('turn_mapping_ambiguous') for turn in turns)):
            reasons.add('turn_boundary_unresolved')
            problem_turn_ids.update((turn['derived_turn_id'] for turn in turns if turn.get('turn_mapping_ambiguous')))
        if not comparison.get('sequence_exact_match', False):
            reasons.add('query_sequence_incomplete')
        for turn in turns:
            turn_id = turn['derived_turn_id']
            if not turn.get('serp_instance_id'):
                reasons.add('turn_serp_not_unique')
                problem_turn_ids.add(turn_id)
                if turn.get('serp_assignment_ambiguous'):
                    reasons.add('serp_variant_not_unique')
            elif not turn.get('serp_rank_valid'):
                reasons.add('serp_rank_invalid_within_instance')
                problem_turn_ids.add(turn_id)
            elif turn.get('serp_result_count', 0) < 4:
                reasons.add('serp_under_4_results')
                problem_turn_ids.add(turn_id)
            for mapping in click_by_turn.get((sid, turn_id), []):
                if mapping['mapping_status'] == 'outside_top10':
                    reasons.add('clicked_result_outside_top10')
                    problem_turn_ids.add(turn_id)
                elif not mapping['mapped_unique']:
                    reasons.add('click_not_uniquely_mapped')
                    problem_turn_ids.add(turn_id)
                if mapping['turn_assignment_status'] != 'unique_time_interval_and_query':
                    reasons.add('click_turn_assignment_not_unique')
                    problem_turn_ids.add(turn_id)
        if any((mapping['derived_session_id'] == sid and mapping.get('derived_turn_id') is None for mapping in click_mappings)):
            reasons.add('click_turn_assignment_not_unique')
        if endpoint.get('endpoint_classification') not in {'explicit_confirmed', 'strongly_inferred_completed'}:
            reasons.add('endpoint_uncertain_or_conflicting')
        if reasons:
            for reason in reasons:
                reason_sessions[reason].add(sid)
            reasons_by_session[sid] = sorted(reasons)
            excluded.append({'schema_version': 'KDD19_PROJECTED_EXCLUDED_SESSION_v1', 'projection_only': True, 'derived_session_id': sid, 'source_student_id': turns[0]['source_student_id'] if turns else None, 'source_task_id': turns[0]['source_task_id'] if turns else None, 'candidate_turn_count': len(turns), 'exclusion_reason_codes': sorted(reasons), 'problem_turn_ids': sorted(problem_turn_ids), 'reason_overlap_count': len(reasons)})
            continue
        retained.append(sid)
        retained_lengths.append(len(turns))
        retained_turns += len(turns)
        for turn in turns:
            instance = instance_by_id[turn['serp_instance_id']]
            projected_k = min(10, instance['result_count'])
            retained_results += projected_k
            labels = {mapping['mapped_rank_one_based'] for mapping in click_by_turn.get((sid, turn['derived_turn_id']), []) if mapping['mapped_unique'] and mapping['mapped_rank_one_based'] is not None and (mapping['mapped_rank_one_based'] <= 10)}
            click_positive += len(labels)
            click_negative += projected_k - len(labels)
            if not labels:
                no_click_turns += 1
            if turn['query_origin'] == 'user_submitted':
                query_targets += 1
            click_targets += 1
            stop_targets += 1
            if turn['query_origin'] == 'user_submitted':
                common_turns += 1
    overlap: dict[str, int] = {}
    reason_names = sorted(reason_sessions)
    for index, left in enumerate(reason_names):
        for right in reason_names[index + 1:]:
            count = len(reason_sessions[left] & reason_sessions[right])
            if count:
                overlap[f'{left} & {right}'] = count
    projection = {'schema_version': 'KDD19_STRICT_COMPLETE_PROJECTION_v1', 'projection_only': True, 'formal_dataset_created': False, 'candidate_session_count': len(turns_by_session), 'projected_excluded_session_count': len(excluded), 'projected_retained_session_count': len(retained), 'projected_retained_turn_count': retained_turns, 'projected_retained_result_count_after_deterministic_top10': retained_results, 'projected_shared_session_count_query_click_stop': len(retained), 'projected_targets': {'provided_seed_turn_count_in_retained_sessions': sum((turn['query_origin'] == 'provided_seed' for sid in retained for turn in turns_by_session[sid])), 'query_user_submitted_target_turn_count': query_targets, 'click_target_turn_count': click_targets, 'stop_target_turn_count': stop_targets, 'three_module_common_user_submitted_turn_count': common_turns}, 'projected_click_examples': {'positive_rank_labels': click_positive, 'negative_displayed_results': click_negative, 'turns_without_positive_click': no_click_turns}, 'exclusion_reason_session_counts': {reason: len(sessions) for reason, sessions in sorted(reason_sessions.items())}, 'pairwise_reason_overlap_session_counts': overlap, 'candidate_session_length_distribution': dict(sorted(Counter(candidate_lengths).items())), 'projected_retained_session_length_distribution': dict(sorted(Counter(retained_lengths).items())), 'whole_session_filtering': True, 'observation': None, 'api_called': False}
    return (projection, excluded, reasons_by_session)

def _build_pilot(turns_by_session: dict[str, list[dict[str, Any]]], comparisons: list[dict[str, Any]], endpoint_by_session: dict[str, dict[str, Any]], click_mappings: list[dict[str, Any]], instance_by_id: dict[str, dict[str, Any]], reasons_by_session: dict[str, list[str]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    comparison_by_sid = {row['derived_session_id']: row for row in comparisons}
    click_by_turn = _clicks_by_turn(click_mappings)
    categories: defaultdict[str, list[str]] = defaultdict(list)
    for sid, turns in sorted(turns_by_session.items()):
        comparison = comparison_by_sid.get(sid, {})
        endpoint = endpoint_by_session.get(sid, {})
        if all((turn.get('serp_instance_id') and turn.get('serp_rank_valid') and (not turn.get('turn_mapping_ambiguous')) for turn in turns)):
            categories['ordinary_unique'].append(sid)
        if comparison.get('repeated_user_query_occurrence_count', 0):
            categories['repeated_query'].append(sid)
        if any((turn.get('raw_query_had_duplicate_ranks_before_blocking') for turn in turns)):
            categories['raw_duplicate_rank_query'].append(sid)
        if any((turn.get('serp_assignment_ambiguous') for turn in turns)):
            categories['serp_variant_conflict'].append(sid)
        session_mappings = [mapping for mapping in click_mappings if mapping['derived_session_id'] == sid]
        if any((not mapping['mapped_unique'] for mapping in session_mappings)):
            categories['unmapped_click'].append(sid)
        if any((mapping['outside_top10'] for mapping in session_mappings)):
            categories['outside_top10_click'].append(sid)
        if endpoint.get('endpoint_classification') == 'explicit_confirmed':
            categories['explicit_search_end'].append(sid)
        if endpoint.get('endpoint_classification') == 'strongly_inferred_completed':
            categories['strongly_inferred_endpoint'].append(sid)
        if not comparison.get('sequence_exact_match', False):
            categories['query_satisfaction_log_mismatch'].append(sid)
    selected: list[str] = []
    selected_categories: defaultdict[str, list[str]] = defaultdict(list)
    requested_categories = ['ordinary_unique', 'repeated_query', 'raw_duplicate_rank_query', 'serp_variant_conflict', 'unmapped_click', 'outside_top10_click', 'explicit_search_end', 'strongly_inferred_endpoint', 'query_satisfaction_log_mismatch']
    for category in requested_categories:
        if categories.get(category):
            sid = sorted(categories[category])[0]
            if sid not in selected:
                selected.append(sid)
            selected_categories[sid].append(category)
    pilot_rows: list[dict[str, Any]] = []
    for sid in selected:
        turns = sorted(turns_by_session[sid], key=lambda turn: turn['turn_position'])
        for turn in turns:
            instance = instance_by_id.get(turn.get('serp_instance_id')) if turn.get('serp_instance_id') else None
            turn_clicks = sorted(click_by_turn.get((sid, turn['derived_turn_id']), []), key=lambda mapping: (mapping['click_timestamp'] if mapping['click_timestamp'] is not None else 10 ** 20, mapping['click_source_row_number']))
            click_labels = sorted({mapping['mapped_rank_one_based'] for mapping in turn_clicks if mapping['mapped_unique'] and mapping['mapped_rank_one_based'] is not None})
            exclusion_codes = set(reasons_by_session.get(sid, []))
            if turn.get('turn_mapping_ambiguous'):
                exclusion_codes.add('turn_mapping_ambiguous')
            if not turn.get('serp_instance_id'):
                exclusion_codes.add('serp_not_uniquely_resolved')
            if any((not mapping['mapped_unique'] for mapping in turn_clicks)):
                exclusion_codes.add('click_not_uniquely_mapped')
            click_eligible = bool(instance and turn.get('serp_rank_valid') and all((mapping['mapped_unique'] and (not mapping['outside_top10']) for mapping in turn_clicks)))
            pilot_rows.append({'schema_version': 'KDD19_RELATIONSHIP_RESOLUTION_PILOT_v1', 'candidate_pilot_only': True, 'pilot_selection_categories': selected_categories[sid], 'dataset': turn['dataset'], 'derived_session_id': sid, 'source_student_id': turn['source_student_id'], 'source_task_id': turn['source_task_id'], 'session_id_derivation': turn['session_id_derivation'], 'session_id_is_derived': True, 'task_scenario': turn['task_scenario'], 'task_question': turn['task_question'], 'task_text_candidate': f"{turn['task_scenario']}\n\n{turn['task_question']}" if turn['task_scenario'] and turn['task_question'] else None, 'task_text_derivation': 'task_scenario + two_newlines + task_question', 'provided_initial_query': turn['provided_initial_query'], 'derived_turn_id': turn['derived_turn_id'], 'turn_position': turn['turn_position'], 'query': turn['query'], 'query_timestamp': turn['query_timestamp'], 'query_origin': turn['query_origin'], 'turn_resolution_method': turn['turn_resolution_method'], 'serp_instance_id': turn.get('serp_instance_id'), 'serp_resolution_method': turn.get('serp_resolution_method'), 'results': instance['results'] if instance else [], 'click_events': turn_clicks, 'click_labels': click_labels, 'observation': None, 'endpoint_evidence': turn.get('endpoint_evidence'), 'observed_session_end': turn.get('observed_session_end'), 'query_evaluation_eligible_candidate': turn.get('query_evaluation_eligible_candidate', False), 'click_evaluation_eligible_candidate': click_eligible, 'stop_evaluation_eligible_candidate': turn.get('stop_evaluation_eligible_candidate', False), 'exclusion_reason_codes': sorted(exclusion_codes), 'source_record_ids': turn['source_record_ids'], 'annotation_metadata': {'query_satisfaction_source_refs': turn['query_satisfaction_source_refs'], 'scores_excluded_from_model_visible_fields': True}, 'visible_history': None, 'prompt_input': None, 'future_information_included': False})
    pilot_stats = {'selected_session_count': len(selected), 'pilot_turn_count': len(pilot_rows), 'selection_category_candidate_counts': {category: len(categories.get(category, [])) for category in requested_categories}, 'selection_category_represented': {category: bool(categories.get(category)) for category in requested_categories}, 'selected_session_categories': dict(sorted(selected_categories.items()))}
    return (pilot_rows, pilot_stats)

def _pilot_report(action_rows: list[dict[str, Any]], turn_stats: dict[str, Any], serp_stats: dict[str, Any], click_stats: dict[str, Any], endpoint_stats: dict[str, Any], pilot_stats: dict[str, Any], projection: dict[str, Any], integrity: dict[str, Any]) -> str:
    action_lines = '\n'.join((f"- `{row['action']}`: {row['event_count']} events; {row['interpretation']}; timestamp parse {row['timestamp_parse_ratio']:.4f}" for row in action_rows))
    return f"# KDD19 Relationship Resolution Pilot v1\n\n## Scope\n\nThis is a deterministic candidate/pilot reconstruction only. It is not a\ncanonical dataset, strict-complete dataset, split, prediction file, or model\nevaluation. No API or live search was used.\n\n## Event semantics\n\n{action_lines}\n\n## Turn comparison and recommended rule\n\n- Query-satisfaction candidates: {turn_stats['counts']['qsat_turn_candidates']}\n- Log-event user-turn candidates: {turn_stats['counts']['log_user_turn_candidates']}\n- Observed seed candidates: {turn_stats['counts']['observed_seed_turns']}\n- Exact sequence-match sessions:\n  {turn_stats['counts']['sequence_exact_match_sessions']}\n- Recommended user-turn anchor: `QUERY_REFORM.NEW_QUERY`, confirmed by the\n  unique following `BEGIN_SEARCH` with the same normalized query before the\n  next reform.\n- Repeated query text is retained as distinct timestamped submissions.\n- No fixed time tolerance was used.\n\n## Independent SERP instances\n\n- Instances: {serp_stats['serp_instance_count']}\n- Results reconciled: {serp_stats['result_count_reconciles']}\n- Under 4 / 4–10 / over 10:\n  {serp_stats['result_count_summary']['instances_under_4']} /\n  {serp_stats['result_count_summary']['instances_4_to_10']} /\n  {serp_stats['result_count_summary']['instances_over_10']}\n- Identical repeated exact-query groups:\n  {serp_stats['identical_repeated_exact_query_count']}\n- Variant-conflict exact-query groups:\n  {serp_stats['serp_variant_conflict_exact_query_count']}\n- Candidate turn→SERP unique join ratio:\n  {serp_stats['turn_join']['unique_join_ratio']}\n\n## Click and endpoint evidence\n\n- Click events: {click_stats['click_event_count']}\n- Unique click→turn ratio: {click_stats['unique_turn_assignment_ratio']}\n- Unique click→rank ratio:\n  {click_stats['unique_result_mapping_ratio']}\n- Mapping status counts:\n  `{json.dumps(click_stats['mapping_status_counts'], ensure_ascii=False, sort_keys=True)}`\n- Endpoint classes:\n  `{json.dumps(endpoint_stats['classification_counts'], ensure_ascii=False, sort_keys=True)}`\n- Stop semantics are `observed_session_end` only.\n\n## Pilot\n\n- Sessions: {pilot_stats['selected_session_count']}\n- Turns: {pilot_stats['pilot_turn_count']}\n- Category coverage:\n  `{json.dumps(pilot_stats['selection_category_represented'], ensure_ascii=False, sort_keys=True)}`\n- `observation` is always null.\n- No visible history or prompt input was generated.\n\n## Strict-complete projection only\n\n- Candidate sessions: {projection['candidate_session_count']}\n- Projected retained sessions: {projection['projected_retained_session_count']}\n- Projected retained turns: {projection['projected_retained_turn_count']}\n- Projected retained top-10 results:\n  {projection['projected_retained_result_count_after_deterministic_top10']}\n- Projected exclusion reasons:\n  `{json.dumps(projection['exclusion_reason_session_counts'], ensure_ascii=False, sort_keys=True)}`\n\n## Integrity\n\n- Raw source unchanged: {integrity['raw_source_unchanged']}\n- Stage-one audit unchanged: {integrity['stage_one_audit_unchanged']}\n- Frozen UserStudy unchanged: {integrity['frozen_userstudy_unchanged']}\n- TianGong strict-complete v1 unchanged:\n  {integrity['tiangong_strict_unchanged']}\n- Historical KDD assets unchanged: {integrity['historical_kdd_unchanged']}\n- API calls: 0\n"

def run_pipeline(source_root: Path, artifact_root: Path, project_root: Path, legacy_root: Path, replace_existing: bool=False) -> dict[str, Any]:
    first_stage_manifest_path = artifact_root / 'manifests' / 'kdd19_source_inventory_manifest_v1.json'
    first_stage_manifest = json.loads(first_stage_manifest_path.read_text(encoding='utf-8'))
    raw_before = snapshot_files(source_root)
    stage_one_before = _stage_one_hashes(artifact_root)
    frozen_before = _frozen_hashes(project_root)
    tiangong_before = _tiangong_strict_hashes(project_root)
    historical_before = _historical_hashes(first_stage_manifest, legacy_root)
    tables = load_source_tables(source_root)
    action_rows, payload_schema, sequence_audit = inspect_event_semantics(tables['anno_log.csv'])
    turns_by_session, comparisons, turn_issues, turn_stats = resolve_turns(tables)
    instances, serp_stats, conflicts, join_rows = reconstruct_serp_instances(tables['anno_searchresult.csv'], turns_by_session)
    endpoint_rows, endpoint_stats, endpoint_by_session = analyze_endpoints(tables, turns_by_session, comparisons)
    click_mappings, click_stats, unmapped_clicks = map_clicks(tables['anno_log.csv'], turns_by_session, instances, endpoint_by_session)
    instance_by_id = {instance['serp_instance_id']: instance for instance in instances}
    projection, projected_excluded, reasons_by_session = _session_projection(turns_by_session, comparisons, endpoint_by_session, click_mappings, instance_by_id)
    pilot_rows, pilot_stats = _build_pilot(turns_by_session, comparisons, endpoint_by_session, click_mappings, instance_by_id, reasons_by_session)
    raw_after = snapshot_files(source_root)
    stage_one_after = _stage_one_hashes(artifact_root)
    frozen_after = _frozen_hashes(project_root)
    tiangong_after = _tiangong_strict_hashes(project_root)
    historical_after = _historical_hashes(first_stage_manifest, legacy_root)
    integrity = {'raw_source_unchanged': raw_before == raw_after, 'stage_one_audit_unchanged': stage_one_before == stage_one_after, 'frozen_userstudy_unchanged': frozen_before == frozen_after, 'tiangong_strict_unchanged': tiangong_before == tiangong_after, 'historical_kdd_unchanged': historical_before == historical_after}
    if not all(integrity.values()):
        raise RuntimeError(f'Protected-asset integrity failure: {integrity}')
    contents = {'action_semantics': csv_text(action_rows), 'payload_schema': json_text(payload_schema), 'sequence_audit': json_text(sequence_audit), 'turn_comparison': csv_text(comparisons), 'turn_issues': jsonl_text(turn_issues), 'turn_statistics': json_text(turn_stats), 'serp_instances': jsonl_text(instances), 'serp_statistics': json_text(serp_stats), 'serp_conflicts': jsonl_text(conflicts), 'turn_serp_join': csv_text(join_rows), 'click_mapping': jsonl_text(click_mappings), 'click_statistics': json_text(click_stats), 'unmapped_clicks': jsonl_text(unmapped_clicks), 'endpoint_evidence': jsonl_text(endpoint_rows), 'endpoint_statistics': json_text(endpoint_stats), 'projection': json_text(projection), 'projected_excluded': jsonl_text(projected_excluded), 'pilot': jsonl_text(pilot_rows), 'pilot_report': _pilot_report(action_rows, turn_stats, serp_stats, click_stats, endpoint_stats, pilot_stats, projection, integrity)}
    for key, relative in OUTPUTS.items():
        write_new_or_replace(artifact_root / relative, contents[key], replace_existing=replace_existing)
    output_hashes = {relative: sha256_file(artifact_root / relative) for relative in OUTPUTS.values()}
    return {'action_semantics': action_rows, 'turn_statistics': turn_stats, 'serp_statistics': serp_stats, 'click_statistics': click_stats, 'endpoint_statistics': endpoint_stats, 'pilot_statistics': pilot_stats, 'projection': projection, 'integrity': integrity, 'output_hashes': output_hashes, 'api_called': False, 'formal_dataset_created': False}

def main() -> None:
    parser = argparse.ArgumentParser(description='KDD19 deterministic relationship-resolution candidate/pilot pipeline')
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--artifact-root', type=Path, required=True)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--legacy-root', type=Path, required=True)
    parser.add_argument('--replace-existing', action='store_true')
    args = parser.parse_args()
    result = run_pipeline(source_root=args.source_root.resolve(), artifact_root=args.artifact_root.resolve(), project_root=args.project_root.resolve(), legacy_root=args.legacy_root.resolve(), replace_existing=args.replace_existing)
    print(json.dumps(result, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
