from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from collections import Counter, defaultdict
from typing import Any
from data.preparation.kdd19_userstudy.resolution_common import normalize_query, normalize_space, parse_result_html, stable_json_hash

def _rank(value: Any) -> int | None:
    text = normalize_space(value)
    try:
        return int(text)
    except ValueError:
        return None

def reconstruct_serp_instances(search_rows: list[dict[str, Any]], turns_by_session: dict[str, list[dict[str, Any]]]) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    blocks: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for row in sorted(search_rows, key=lambda item: item['__source_row_number__']):
        raw_query = str(row.get('query') or '')
        query = normalize_space(raw_query)
        source_rank = _rank(row.get('rank'))
        boundary_reason: str | None = None
        if current is None:
            boundary_reason = 'file_start'
        elif raw_query != current['raw_query']:
            boundary_reason = 'raw_query_changed'
        elif source_rank == 0 and current['source_rows']:
            boundary_reason = 'rank_reset_to_zero'
        if boundary_reason is not None:
            current = {'raw_query': raw_query, 'query': query, 'normalized_query': normalize_query(query), 'boundary_reason': boundary_reason, 'source_rows': []}
            blocks.append(current)
        current['source_rows'].append(row)
    instances: list[dict[str, Any]] = []
    for block_index, block in enumerate(blocks, start=1):
        results: list[dict[str, Any]] = []
        for row in block['source_rows']:
            parsed = parse_result_html(row.get('content'))
            results.append({'source_row_number': row['__source_row_number__'], 'source_id': normalize_space(row.get('id')), 'source_query': str(row.get('query') or ''), 'source_result_id': normalize_space(row.get('result_id')), 'source_rank_zero_based': _rank(row.get('rank')), 'source_content': str(row.get('content') or ''), 'url': parsed['url'], 'title': parsed['title'], 'snippet': parsed['snippet']})
        ranks = [result['source_rank_zero_based'] for result in results]
        valid_ranks = [rank for rank in ranks if rank is not None]
        unique_rank = len(valid_ranks) == len(ranks) == len(set(valid_ranks))
        continuous_zero_based = unique_rank and sorted(valid_ranks) == list(range(len(valid_ranks)))
        for result in results:
            result['canonical_rank_candidate_one_based'] = result['source_rank_zero_based'] + 1 if continuous_zero_based else None
        fingerprint_payload = [{'source_rank_zero_based': result['source_rank_zero_based'], 'url': result['url'], 'title': result['title'], 'snippet': result['snippet'], 'source_result_id': result['source_result_id']} for result in results]
        fingerprint = stable_json_hash(fingerprint_payload)
        instance_id = f"kdd19_serp_{stable_json_hash([block['raw_query'], block_index, [r['source_row_number'] for r in results]])[:20]}"
        instances.append({'schema_version': 'KDD19_SERP_INSTANCE_CANDIDATE_v1', 'candidate_only': True, 'serp_instance_id': instance_id, 'source_block_position': block_index, 'source_block_boundary_reason': block['boundary_reason'], 'source_query': block['raw_query'], 'query': block['query'], 'normalized_query_auxiliary': block['normalized_query'], 'source_row_start': results[0]['source_row_number'], 'source_row_end': results[-1]['source_row_number'], 'result_count': len(results), 'rank_unique_within_instance': unique_rank, 'rank_continuous_zero_based_within_instance': continuous_zero_based, 'rank_conversion_rule': 'canonical_rank_candidate_one_based = source_rank_zero_based + 1' if continuous_zero_based else None, 'fingerprint_sha256': fingerprint, 'results': results})
    by_exact_query: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    by_normalized_query: defaultdict[str, set[str]] = defaultdict(set)
    for instance in instances:
        by_exact_query[instance['query']].append(instance)
        by_normalized_query[instance['normalized_query_auxiliary']].add(instance['query'])
    raw_ranks_by_exact_query: defaultdict[str, list[int]] = defaultdict(list)
    raw_ranks_by_normalized_query: defaultdict[str, list[int]] = defaultdict(list)
    for row in search_rows:
        rank = _rank(row.get('rank'))
        if rank is None:
            continue
        exact_query = normalize_space(row.get('query'))
        raw_ranks_by_exact_query[exact_query].append(rank)
        raw_ranks_by_normalized_query[normalize_query(exact_query)].append(rank)
    raw_exact_queries_with_duplicate_ranks = {query for query, ranks in raw_ranks_by_exact_query.items() if len(ranks) != len(set(ranks))}
    raw_normalized_queries_with_duplicate_ranks = {query for query, ranks in raw_ranks_by_normalized_query.items() if len(ranks) != len(set(ranks))}
    conflicts: list[dict[str, Any]] = []
    identical_repeated_query_count = 0
    variant_query_count = 0
    for query, group in sorted(by_exact_query.items()):
        by_fingerprint: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
        for instance in group:
            by_fingerprint[instance['fingerprint_sha256']].append(instance)
        for instance in group:
            instance['same_exact_query_instance_count'] = len(group)
            instance['same_exact_query_unique_fingerprint_count'] = len(by_fingerprint)
            instance['identical_repeated_serp'] = len(group) > 1 and len(by_fingerprint) == 1
            instance['serp_variant_conflict'] = len(by_fingerprint) > 1
            instance['identical_source_occurrence_count'] = len(by_fingerprint[instance['fingerprint_sha256']])
        if len(group) > 1 and len(by_fingerprint) == 1:
            identical_repeated_query_count += 1
        if len(by_fingerprint) > 1:
            variant_query_count += 1
            conflicts.append({'query': query, 'normalized_query_auxiliary': normalize_query(query), 'instance_count': len(group), 'unique_fingerprint_count': len(by_fingerprint), 'serp_instance_ids': [instance['serp_instance_id'] for instance in group], 'fingerprints': [{'fingerprint_sha256': fingerprint, 'source_occurrence_count': len(members), 'serp_instance_ids': [member['serp_instance_id'] for member in members]} for fingerprint, members in sorted(by_fingerprint.items())], 'issue_code': 'serp_variant_conflict', 'query_only_join_allowed': False})
    join_rows: list[dict[str, Any]] = []
    for sid, turns in sorted(turns_by_session.items()):
        for turn in turns:
            query = normalize_space(turn.get('query'))
            exact_instances = by_exact_query.get(query, [])
            fingerprints = {instance['fingerprint_sha256'] for instance in exact_instances}
            normalized_original_queries = by_normalized_query.get(normalize_query(query), set())
            selected: dict[str, Any] | None = None
            if exact_instances and len(fingerprints) == 1:
                selected = exact_instances[0]
                method = 'exact_query_unique_serp_instance' if len(exact_instances) == 1 else 'exact_query_identical_repeated_serp'
            elif exact_instances:
                method = 'exact_query_serp_variant_ambiguous'
            elif len(normalized_original_queries) == 1:
                method = 'normalized_query_auxiliary_match_not_joined'
            elif normalized_original_queries:
                method = 'normalized_query_multiple_original_queries_not_joined'
            else:
                method = 'no_serp_query_match'
            turn['serp_instance_id'] = selected['serp_instance_id'] if selected else None
            turn['serp_resolution_method'] = method
            turn['serp_assignment_ambiguous'] = method in {'exact_query_serp_variant_ambiguous', 'normalized_query_multiple_original_queries_not_joined'}
            turn['serp_rank_valid'] = bool(selected and selected['rank_unique_within_instance'] and selected['rank_continuous_zero_based_within_instance'])
            turn['serp_result_count'] = selected['result_count'] if selected else 0
            turn['raw_query_multiple_serp_blocks'] = len(exact_instances) > 1
            turn['raw_query_had_duplicate_ranks_before_blocking'] = query in raw_exact_queries_with_duplicate_ranks
            join_rows.append({'derived_session_id': sid, 'derived_turn_id': turn['derived_turn_id'], 'turn_position': turn['turn_position'], 'query_origin': turn['query_origin'], 'exact_query_instance_count': len(exact_instances), 'exact_query_unique_fingerprint_count': len(fingerprints), 'normalized_query_original_text_count': len(normalized_original_queries), 'serp_instance_id': turn['serp_instance_id'] or '', 'serp_resolution_method': method, 'serp_result_count': turn['serp_result_count'], 'serp_rank_valid': turn['serp_rank_valid'], 'turn_serp_unique_join': bool(selected)})
    lengths = [instance['result_count'] for instance in instances]
    length_counts = Counter(lengths)
    statistics = {'schema_version': 'KDD19_SERP_INSTANCE_STATISTICS_v1', 'candidate_only': True, 'source_result_row_count': len(search_rows), 'serp_instance_count': len(instances), 'exact_query_count': len(by_exact_query), 'normalized_query_count': len(by_normalized_query), 'result_count_reconciles': sum(lengths) == len(search_rows), 'result_count_distribution': dict(sorted(length_counts.items())), 'result_count_summary': {'minimum': min(lengths) if lengths else None, 'maximum': max(lengths) if lengths else None, 'mean': round(sum(lengths) / len(lengths), 8) if lengths else None, 'median': sorted(lengths)[len(lengths) // 2] if lengths and len(lengths) % 2 else sum(sorted(lengths)[len(lengths) // 2 - 1:len(lengths) // 2 + 1]) / 2 if lengths else None, 'instances_under_4': sum((length < 4 for length in lengths)), 'instances_4_to_10': sum((4 <= length <= 10 for length in lengths)), 'instances_over_10': sum((length > 10 for length in lengths))}, 'rank_quality': {'unique_and_continuous_zero_based_instances': sum((instance['rank_unique_within_instance'] and instance['rank_continuous_zero_based_within_instance'] for instance in instances)), 'duplicate_rank_instances': sum((not instance['rank_unique_within_instance'] for instance in instances)), 'noncontinuous_rank_instances': sum((not instance['rank_continuous_zero_based_within_instance'] for instance in instances)), 'raw_exact_queries_with_duplicate_ranks_before_blocking': len(raw_exact_queries_with_duplicate_ranks), 'raw_normalized_queries_with_duplicate_ranks_before_blocking': len(raw_normalized_queries_with_duplicate_ranks), 'raw_duplicate_rank_queries_resolved_to_independent_blocks_without_duplicate_instance_rank': sum((query in raw_exact_queries_with_duplicate_ranks and all((instance['rank_unique_within_instance'] for instance in by_exact_query[query])) for query in raw_exact_queries_with_duplicate_ranks))}, 'identical_repeated_exact_query_count': identical_repeated_query_count, 'serp_variant_conflict_exact_query_count': variant_query_count, 'turn_join': {'candidate_turn_count': len(join_rows), 'unique_join_count': sum((row['turn_serp_unique_join'] for row in join_rows)), 'unique_join_ratio': round(sum((row['turn_serp_unique_join'] for row in join_rows)) / len(join_rows), 8) if join_rows else None, 'method_counts': dict(sorted(Counter((row['serp_resolution_method'] for row in join_rows)).items()))}, 'canonical_rank_created': False, 'candidate_one_based_rank_created_only_for_valid_instances': True, 'api_called': False}
    return (instances, statistics, conflicts, join_rows)
