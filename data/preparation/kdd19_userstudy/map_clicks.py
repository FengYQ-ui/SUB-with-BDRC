from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from collections import Counter, defaultdict
from typing import Any
from data.preparation.kdd19_userstudy.resolution_common import explicit_redirect_targets, normalize_query, normalize_space, safe_normalize_url, session_key
MAPPED_STATUSES = {'exact_unique', 'normalized_unique', 'redirect_target_unique', 'outside_top10'}

def map_clicks(logs: list[dict[str, Any]], turns_by_session: dict[str, list[dict[str, Any]]], instances: list[dict[str, Any]], endpoint_by_session: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    instance_by_id = {instance['serp_instance_id']: instance for instance in instances}
    clicks_by_source_session: defaultdict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in logs:
        if normalize_space(row.get('action')) == 'CLICK':
            clicks_by_source_session[session_key(row.get('studentID'), row.get('task_id'))].append(row)
    mappings: list[dict[str, Any]] = []
    for sid, turns in sorted(turns_by_session.items()):
        if not turns:
            continue
        student = turns[0]['source_student_id']
        task_id = turns[0]['source_task_id']
        clicks = sorted(clicks_by_source_session.get((student, task_id), []), key=lambda row: (row.get('__timestamp__') if row.get('__timestamp__') is not None else 10 ** 20, row['__source_row_number__']))
        ordered_turns = sorted(turns, key=lambda turn: (turn['query_timestamp'] if turn['query_timestamp'] is not None else 10 ** 20, turn['derived_turn_id']))
        endpoint = endpoint_by_session.get(sid, {})
        endpoint_timestamp = endpoint.get('endpoint_timestamp') if endpoint.get('endpoint_classification') in {'explicit_confirmed', 'strongly_inferred_completed'} else None
        intervals: list[tuple[dict[str, Any], int, int | None]] = []
        for index, turn in enumerate(ordered_turns):
            start = turn.get('query_timestamp')
            if start is None:
                continue
            end = ordered_turns[index + 1].get('query_timestamp') if index + 1 < len(ordered_turns) else endpoint_timestamp
            if index + 1 == len(ordered_turns) and end is None:
                continue
            intervals.append((turn, start, end))
        for click in clicks:
            timestamp = click.get('__timestamp__')
            click_query = normalize_space(click.get('query'))
            interval_candidates = [turn for turn, start, end in intervals if timestamp is not None and timestamp >= start and (end is None or timestamp < end)]
            query_consistent_candidates = [turn for turn in interval_candidates if not click_query or normalize_query(click_query) == normalize_query(turn.get('query'))]
            if len(query_consistent_candidates) == 1:
                turn = query_consistent_candidates[0]
                turn_assignment_status = 'unique_time_interval_and_query'
            elif len(interval_candidates) == 1 and (not query_consistent_candidates):
                turn = None
                turn_assignment_status = 'query_conflicts_with_time_interval'
            elif len(query_consistent_candidates) > 1 or len(interval_candidates) > 1:
                turn = None
                turn_assignment_status = 'click_turn_ambiguous'
            else:
                turn = None
                turn_assignment_status = 'outside_confirmed_turn_intervals'
            payload = click.get('__payload__', {})
            raw_url = normalize_space(payload.get('src'))
            raw_rank = normalize_space(payload.get('rank'))
            mapping_status: str
            mapped_rank: int | None = None
            mapped_source_rank: int | None = None
            mapped_result_id: str | None = None
            match_method: str | None = None
            candidate_ranks: list[int] = []
            if turn is None:
                mapping_status = 'turn_assignment_ambiguous'
            elif not raw_url or not safe_normalize_url(raw_url):
                mapping_status = 'malformed_click_payload'
            elif turn.get('serp_assignment_ambiguous'):
                mapping_status = 'serp_assignment_ambiguous'
            elif not turn.get('serp_instance_id'):
                mapping_status = 'outside_candidate_serp'
            else:
                instance = instance_by_id[turn['serp_instance_id']]
                results = instance['results']
                exact_matches = [result for result in results if normalize_space(result.get('url')) == raw_url]
                if len(exact_matches) == 1:
                    matched = exact_matches[0]
                    mapping_status = 'exact_unique'
                    match_method = 'raw_url_exact'
                elif len(exact_matches) > 1:
                    matched = None
                    mapping_status = 'duplicate_url_multiple_ranks'
                    candidate_ranks = sorted((result['canonical_rank_candidate_one_based'] for result in exact_matches if result['canonical_rank_candidate_one_based'] is not None))
                else:
                    normalized_click = safe_normalize_url(raw_url)
                    normalized_matches = [result for result in results if safe_normalize_url(result.get('url')) == normalized_click]
                    if len(normalized_matches) == 1:
                        matched = normalized_matches[0]
                        mapping_status = 'normalized_unique'
                        match_method = 'safe_url_normalization'
                    elif len(normalized_matches) > 1:
                        matched = None
                        mapping_status = 'duplicate_url_multiple_ranks'
                        candidate_ranks = sorted((result['canonical_rank_candidate_one_based'] for result in normalized_matches if result['canonical_rank_candidate_one_based'] is not None))
                    else:
                        redirect_matches: list[dict[str, Any]] = []
                        for target in explicit_redirect_targets(raw_url):
                            normalized_target = safe_normalize_url(target)
                            redirect_matches.extend((result for result in results if safe_normalize_url(result.get('url')) == normalized_target))
                        unique_redirect = {result['source_row_number']: result for result in redirect_matches}
                        if len(unique_redirect) == 1:
                            matched = next(iter(unique_redirect.values()))
                            mapping_status = 'redirect_target_unique'
                            match_method = 'explicit_redirect_target_parameter'
                        elif len(unique_redirect) > 1:
                            matched = None
                            mapping_status = 'duplicate_url_multiple_ranks'
                            candidate_ranks = sorted((result['canonical_rank_candidate_one_based'] for result in unique_redirect.values() if result['canonical_rank_candidate_one_based'] is not None))
                        else:
                            matched = None
                            mapping_status = 'unmappable_url'
                if matched is not None:
                    mapped_rank = matched['canonical_rank_candidate_one_based']
                    mapped_source_rank = matched['source_rank_zero_based']
                    mapped_result_id = matched['source_result_id']
                    if mapped_rank is None:
                        mapping_status = 'outside_candidate_serp'
                    elif mapped_rank > 10:
                        mapping_status = 'outside_top10'
            mappings.append({'schema_version': 'KDD19_CLICK_MAPPING_CANDIDATE_v1', 'candidate_only': True, 'derived_session_id': sid, 'derived_turn_id': turn['derived_turn_id'] if turn is not None else None, 'turn_position': turn['turn_position'] if turn is not None else None, 'click_source_row_number': click['__source_row_number__'], 'click_source_id': normalize_space(click.get('id')), 'click_timestamp': timestamp, 'click_query': click_query, 'click_payload_rank': raw_rank, 'click_url': raw_url, 'turn_assignment_status': turn_assignment_status, 'serp_instance_id': turn.get('serp_instance_id') if turn is not None else None, 'mapping_status': mapping_status, 'match_method': match_method, 'mapped_source_rank_zero_based': mapped_source_rank, 'mapped_rank_one_based': mapped_rank, 'mapped_source_result_id': mapped_result_id, 'candidate_ranks_one_based': candidate_ranks, 'mapped_unique': mapping_status in MAPPED_STATUSES, 'outside_top10': mapping_status == 'outside_top10', 'unmapped_click_is_not_negative': mapping_status not in MAPPED_STATUSES, 'observation': None})
    mapping_counts = Counter((mapping['mapping_status'] for mapping in mappings))
    turn_assignment_counts = Counter((mapping['turn_assignment_status'] for mapping in mappings))
    mapped = [mapping for mapping in mappings if mapping['mapped_unique']]
    by_turn_rank: Counter[tuple[str, str, int]] = Counter(((mapping['derived_session_id'], mapping['derived_turn_id'], mapping['mapped_rank_one_based']) for mapping in mapped if mapping['mapped_rank_one_based'] is not None))
    duplicate_click_event_count = sum((count - 1 for count in by_turn_rank.values()))
    turns_with_clicks = {(mapping['derived_session_id'], mapping['derived_turn_id']) for mapping in mappings if mapping['derived_turn_id'] is not None}
    statistics = {'schema_version': 'KDD19_CLICK_MAPPING_STATISTICS_v1', 'candidate_only': True, 'click_event_count': len(mappings), 'unique_turn_assignment_count': sum((mapping['derived_turn_id'] is not None for mapping in mappings)), 'unique_turn_assignment_ratio': round(sum((mapping['derived_turn_id'] is not None for mapping in mappings)) / len(mappings), 8) if mappings else None, 'unique_result_mapping_count_including_outside_top10': len(mapped), 'unique_result_mapping_ratio': round(len(mapped) / len(mappings), 8) if mappings else None, 'mapping_status_counts': dict(sorted(mapping_counts.items())), 'turn_assignment_status_counts': dict(sorted(turn_assignment_counts.items())), 'outside_top10_click_event_count': mapping_counts['outside_top10'], 'duplicate_click_event_count_same_turn_rank': duplicate_click_event_count, 'unique_binary_positive_turn_rank_count': len(by_turn_rank), 'turns_with_any_click_event': len(turns_with_clicks), 'url_normalization_policy': {'host_casefold': True, 'remove_fragment': True, 'normalize_default_port': True, 'normalize_trailing_slash': True, 'normalize_equivalent_encoding': True, 'remove_query_parameter': False, 'domain_only_match': False, 'title_only_match': False, 'similarity_match': False}, 'api_called': False}
    unmapped = [mapping for mapping in mappings if mapping['mapping_status'] not in {'exact_unique', 'normalized_unique', 'redirect_target_unique'}]
    return (mappings, statistics, unmapped)
