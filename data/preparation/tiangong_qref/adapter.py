from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import json
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from data.adapters.base import DatasetAdapter
EXCLUSION_REASONS = {'missing_session_id', 'missing_turn_order', 'empty_query', 'missing_serp', 'multiple_serp_conflict', 'insufficient_valid_results', 'invalid_result_fields', 'duplicate_turn_conflict', 'insufficient_valid_session_turns'}
CLICK_INELIGIBILITY_REASONS = {'click_rank_unmappable', 'clicked_result_outside_top10'}

@dataclass
class PreparationResult:
    canonical_rows: list[dict[str, Any]]
    experiment_rows: list[dict[str, Any]]
    excluded_turns: list[dict[str, Any]]
    statistics: dict[str, Any]
    fixed_ids: dict[str, Any]

def _text(value: Any) -> str:
    return '' if value is None else str(value).strip()

def _integer(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None

def _counter(counter: Counter[Any]) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(counter.items(), key=lambda item: str(item[0]))}

def _distribution(values: list[int]) -> dict[str, Any]:
    if not values:
        return {'count': 0, 'minimum': None, 'maximum': None, 'mean': None, 'median': None, 'distribution': {}, 'turns_4_to_10': 0, 'turns_over_10': 0, 'turns_under_4': 0}
    return {'count': len(values), 'minimum': min(values), 'maximum': max(values), 'mean': round(statistics.mean(values), 6), 'median': statistics.median(values), 'distribution': _counter(Counter(values)), 'turns_4_to_10': sum((4 <= value <= 10 for value in values)), 'turns_over_10': sum((value > 10 for value in values)), 'turns_under_4': sum((value < 4 for value in values))}

def _source_result(item: Any, original_result_rank: int) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(item, (list, tuple)) or len(item) < 2:
        return (None, 'malformed_result')
    url = _text(item[0])
    title = _text(item[1])
    if not url and (not title):
        return (None, 'missing_url_and_title')
    if not url:
        return (None, 'missing_url')
    if not title:
        return (None, 'missing_title')
    return ({'original_result_rank': original_result_rank, 'url': url, 'title': title, 'snippet': None, 'snippet_available': False, 'snippet_provenance': 'not_provided_by_dataset'}, None)

def _map_click(click: Any, valid_results: list[dict[str, Any]]) -> tuple[int | None, str, dict[str, Any]]:
    if not isinstance(click, dict):
        return (None, 'malformed_click', {'raw_click_id': None, 'url': None, 'title': None})
    href = _text(click.get('href'))
    title = _text(click.get('content'))
    url_matches = [result['result_rank'] for result in valid_results if href and result['url'] == href]
    title_matches = [result['result_rank'] for result in valid_results if title and result['title'] == title]
    url_unique = url_matches[0] if len(url_matches) == 1 else None
    title_unique = title_matches[0] if len(title_matches) == 1 else None
    if url_unique is not None and title_unique is not None:
        if url_unique == title_unique:
            rank, method = (url_unique, 'exact_url_title')
        else:
            rank, method = (None, 'url_title_conflict')
    elif url_unique is not None:
        if title_matches and url_unique not in title_matches:
            rank, method = (None, 'url_title_conflict')
        else:
            rank, method = (url_unique, 'exact_unique_url')
    elif title_unique is not None:
        if url_matches and title_unique not in url_matches:
            rank, method = (None, 'url_title_conflict')
        else:
            rank, method = (title_unique, 'exact_unique_title')
    elif len(url_matches) > 1 or len(title_matches) > 1:
        rank, method = (None, 'ambiguous_duplicate_display')
    else:
        rank, method = (None, 'no_exact_display_match')
    audit = {'raw_click_id': click.get('id'), 'url': href or None, 'title': title or None, 'mapping_method': method, 'url_match_ranks': url_matches, 'title_match_ranks': title_matches}
    return (rank, method, audit)

def _clicked_observation(click_audit: dict[str, Any], results_by_rank: dict[int, dict[str, Any]], *, visible_limit: int | None) -> dict[str, Any]:
    clean_rank = click_audit.get('mapped_clean_result_rank')
    result = results_by_rank.get(clean_rank) if isinstance(clean_rank, int) else None
    if result is None:
        return {'result_rank': None, 'original_result_rank': None, 'title': click_audit.get('title'), 'snippet': None, 'url': click_audit.get('url'), 'mapping_status': 'unmappable', 'mapping_method': click_audit.get('mapping_method')}
    visible = visible_limit is None or clean_rank <= visible_limit
    return {'result_rank': clean_rank if visible else None, 'original_result_rank': result['original_result_rank'], 'title': result['title'], 'snippet': result['snippet'], 'url': result['url'], 'mapping_status': 'mapped' if visible else 'mapped_outside_top10', 'mapping_method': click_audit.get('mapping_method')}

def _output_results(results: list[dict[str, Any]], *, limit: int | None) -> list[dict[str, Any]]:
    selected = results if limit is None else results[:limit]
    return [{**result, 'result_rank': output_rank} for output_rank, result in enumerate(selected, start=1)]

def _excluded_record(*, session_id: Any, turn_id: Any, original_turn_position: int | None, source_list_position: int, reasons: list[str], raw_serp_count: int, cleaned_serp_count: int, stage: str) -> dict[str, Any]:
    return {'dataset_id': 'tiangong_qref', 'session_id': None if session_id is None else str(session_id), 'turn_id': turn_id, 'original_turn_position': original_turn_position, 'source_list_position': source_list_position, 'exclusion_reason': reasons[0], 'exclusion_reasons': reasons, 'exclusion_stage': stage, 'raw_serp_count': raw_serp_count, 'cleaned_valid_serp_count': cleaned_serp_count}

def _row(candidate: dict[str, Any], *, turn_position: int, history_gap: bool, previous_turns: list[dict[str, Any]], current_observation: list[dict[str, Any]], results: list[dict[str, Any]], click_labels: list[int], click_eligible: bool, click_reasons: list[str], stop_eligible: bool, variant: str) -> dict[str, Any]:
    return {'schema_version': 'TIANGONG_QREF_SEARCH_TURN_v1', 'dataset_id': 'tiangong_qref', 'sample_id': candidate['sample_id'], 'session_id': candidate['session_id'], 'user_id': candidate['user_id'], 'turn_id': candidate['turn_id'], 'original_turn_position': candidate['original_turn_position'], 'source_list_position': candidate['source_list_position'], 'turn_position': turn_position, 'turn_order_source': candidate['turn_order_source'], 'start_timestamp': candidate['start_timestamp'], 'history_gap': history_gap, 'task': None, 'task_available': False, 'task_provenance': 'not_provided_by_dataset', 'current_query': candidate['current_query'], 'visible_history': {'previous_turns': previous_turns, 'current_observation': {'clicked_results': current_observation}}, 'stored_serp': results, 'original_serp_count': candidate['raw_serp_count'], 'cleaned_valid_serp_count': candidate['cleaned_serp_count'], 'serp_variant': variant, 'click_labels': click_labels, 'click_event_count': candidate['click_event_count'], 'mapped_click_event_count': candidate['mapped_click_event_count'], 'unmapped_click_event_count': candidate['unmapped_click_event_count'], 'query_evaluation_eligible': turn_position >= 2, 'click_evaluation_eligible': click_eligible, 'click_ineligibility_reasons': click_reasons, 'stop_label': int(candidate['is_original_session_end']), 'stop_label_type': 'observed_session_end', 'stop_evaluation_eligible': stop_eligible, 'is_original_session_end': candidate['is_original_session_end']}

def _version_rows(sessions: list[list[dict[str, Any]]], *, experiment: bool, max_experiment_results: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    gap_turns = 0
    gap_sessions: set[str] = set()
    endpoint_missing_sessions: set[str] = set()
    outside_turns: set[str] = set()
    outside_sessions: set[str] = set()
    outside_click_events = 0
    for candidates in sessions:
        session_id = candidates[0]['session_id']
        endpoint_preserved = any((candidate['is_original_session_end'] for candidate in candidates))
        if not endpoint_preserved:
            endpoint_missing_sessions.add(session_id)
        previous_history: list[dict[str, Any]] = []
        previous_original_position: int | None = None
        for turn_position, candidate in enumerate(candidates, start=1):
            original_position = candidate['original_turn_position']
            history_gap = original_position != 1 if previous_original_position is None else original_position != previous_original_position + 1
            if history_gap:
                gap_turns += 1
                gap_sessions.add(session_id)
            visible_limit = max_experiment_results if experiment else None
            results = _output_results(candidate['valid_results'], limit=visible_limit)
            results_by_rank = {result['result_rank']: result for result in candidate['valid_results']}
            observations = [_clicked_observation(click, results_by_rank, visible_limit=visible_limit) for click in candidate['click_audits']]
            mapped_labels = sorted({int(click['mapped_clean_result_rank']) for click in candidate['click_audits'] if isinstance(click.get('mapped_clean_result_rank'), int)})
            outside = [rank for rank in mapped_labels if experiment and rank > max_experiment_results]
            outside_events = sum((1 for click in candidate['click_audits'] if experiment and isinstance(click.get('mapped_clean_result_rank'), int) and (click['mapped_clean_result_rank'] > max_experiment_results)))
            if outside:
                outside_turns.add(candidate['sample_id'])
                outside_sessions.add(session_id)
                outside_click_events += outside_events
            click_labels = [rank for rank in mapped_labels if not experiment or rank <= max_experiment_results]
            click_reasons: list[str] = []
            if candidate['unmapped_click_event_count']:
                click_reasons.append('click_rank_unmappable')
            if outside:
                click_reasons.append('clicked_result_outside_top10')
            click_eligible = not click_reasons
            row = _row(candidate, turn_position=turn_position, history_gap=history_gap, previous_turns=[dict(item) for item in previous_history], current_observation=observations, results=results, click_labels=click_labels, click_eligible=click_eligible, click_reasons=click_reasons, stop_eligible=endpoint_preserved, variant='experiment_top10' if experiment else 'canonical_all_results')
            rows.append(row)
            previous_history.append({'turn_position': turn_position, 'original_turn_position': original_position, 'turn_id': candidate['turn_id'], 'query': candidate['current_query'], 'history_gap': history_gap, 'clicked_results': observations})
            previous_original_position = original_position
    return (rows, {'history_gap_turns': gap_turns, 'history_gap_sessions': len(gap_sessions), 'endpoint_missing_sessions': len(endpoint_missing_sessions), 'endpoint_missing_session_ids': sorted(endpoint_missing_sessions), 'clicked_outside_top10_turns': len(outside_turns), 'clicked_outside_top10_sessions': len(outside_sessions), 'clicked_outside_top10_events': outside_click_events, 'clicked_outside_top10_sample_ids': sorted(outside_turns)})

def prepare_tiangong_records(source: Any, *, min_valid_results: int=4, max_experiment_results: int=10, min_valid_turns: int=2) -> PreparationResult:
    if not isinstance(source, list):
        raise ValueError('TianGong source must be a top-level JSON list')
    if min_valid_results < 1:
        raise ValueError('min_valid_results must be positive')
    if max_experiment_results < min_valid_results:
        raise ValueError('max_experiment_results must be at least min_valid_results')
    if min_valid_turns < 2:
        raise ValueError('min_valid_turns must be at least 2')
    counts: Counter[str] = Counter()
    result_exclusion_counts: Counter[str] = Counter()
    click_mapping_counts: Counter[str] = Counter()
    session_keyset_counts: Counter[str] = Counter()
    turn_keyset_counts: Counter[str] = Counter()
    serp_keyset_counts: Counter[str] = Counter()
    click_keyset_counts: Counter[str] = Counter()
    result_shape_counts: Counter[str] = Counter()
    raw_session_lengths: list[int] = []
    raw_serp_lengths: list[int] = []
    cleaned_serp_lengths: list[int] = []
    excluded: list[dict[str, Any]] = []
    candidates_by_session: list[list[dict[str, Any]]] = []
    seen_session_ids: set[str] = set()
    counts['raw_sessions'] = len(source)
    for session in source:
        if not isinstance(session, dict):
            counts['malformed_sessions'] += 1
            continue
        session_keyset_counts[','.join(sorted(map(str, session)))] += 1
        session_id_text = _text(session.get('session_id'))
        session_id = session_id_text or None
        raw_turns = session.get('queries') if isinstance(session.get('queries'), list) else []
        raw_session_lengths.append(len(raw_turns))
        counts['raw_turns'] += len(raw_turns)
        duplicate_session = bool(session_id is not None and session_id in seen_session_ids)
        if session_id is not None:
            seen_session_ids.add(session_id)
        if session_id is None:
            counts['sessions_missing_session_id'] += 1
        if duplicate_session:
            counts['duplicate_session_id_conflicts'] += 1
        entries: list[dict[str, Any]] = []
        query_ids = [_integer(turn.get('query_id')) for turn in raw_turns if isinstance(turn, dict)]
        duplicate_query_ids = {value for value, count in Counter(query_ids).items() if value is not None and count > 1}
        counts['duplicate_turn_id_values'] += len(duplicate_query_ids)
        for source_position, turn in enumerate(raw_turns, start=1):
            if not isinstance(turn, dict):
                excluded.append(_excluded_record(session_id=session_id, turn_id=None, original_turn_position=None, source_list_position=source_position, reasons=['missing_turn_order'], raw_serp_count=0, cleaned_serp_count=0, stage='turn_normalization'))
                counts['turns_missing_order'] += 1
                continue
            turn_keyset_counts[','.join(sorted(map(str, turn)))] += 1
            turn_id = _integer(turn.get('query_id'))
            timestamp = _integer(turn.get('start_timestamp'))
            reasons: list[str] = []
            if session_id is None:
                reasons.append('missing_session_id')
            if duplicate_session or (turn_id is not None and turn_id in duplicate_query_ids):
                reasons.append('duplicate_turn_conflict')
            if timestamp is None or turn_id is None:
                reasons.append('missing_turn_order')
                counts['turns_missing_order'] += 1
            entries.append({'source_list_position': source_position, 'turn': turn, 'turn_id': turn_id, 'timestamp': timestamp, 'pre_reasons': reasons})
        orderable = [entry for entry in entries if entry['timestamp'] is not None and entry['turn_id'] is not None]
        ordered = sorted(orderable, key=lambda entry: (entry['timestamp'], entry['turn_id'], entry['source_list_position']))
        if [entry['source_list_position'] for entry in ordered] != [entry['source_list_position'] for entry in orderable]:
            counts['sessions_reordered_by_reliable_fields'] += 1
        timestamp_counts = Counter((entry['timestamp'] for entry in orderable))
        if any((value > 1 for value in timestamp_counts.values())):
            counts['sessions_with_timestamp_ties'] += 1
            counts['timestamp_tie_extra_turns'] += sum((value - 1 for value in timestamp_counts.values() if value > 1))
        position_by_source = {entry['source_list_position']: position for position, entry in enumerate(ordered, start=1)}
        original_end_source_position = ordered[-1]['source_list_position'] if len(ordered) == len(raw_turns) and ordered else None
        valid_candidates: list[dict[str, Any]] = []
        for entry in entries:
            turn = entry['turn']
            source_position = entry['source_list_position']
            original_position = position_by_source.get(source_position)
            reasons = list(entry['pre_reasons'])
            query = _text(turn.get('query_string'))
            if not query:
                reasons.append('empty_query')
                counts['turns_missing_query'] += 1
            serps = turn.get('SERPs')
            serp: dict[str, Any] | None = None
            if not isinstance(serps, list) or not serps:
                reasons.append('missing_serp')
                counts['turns_missing_serp'] += 1
            elif len(serps) != 1 or not isinstance(serps[0], dict):
                reasons.append('multiple_serp_conflict')
                counts['turns_with_multiple_or_invalid_serp'] += 1
            else:
                serp = serps[0]
                serp_keyset_counts[','.join(sorted(map(str, serp)))] += 1
            raw_results = serp.get('results') if isinstance(serp, dict) and isinstance(serp.get('results'), list) else []
            raw_serp_count = len(raw_results)
            raw_serp_lengths.append(raw_serp_count)
            counts['raw_displayed_results'] += raw_serp_count
            valid_results: list[dict[str, Any]] = []
            invalid_results = 0
            for original_rank, item in enumerate(raw_results, start=1):
                if isinstance(item, (list, tuple)):
                    result_shape_counts[f'{type(item).__name__}_length_{len(item)}'] += 1
                else:
                    result_shape_counts[type(item).__name__] += 1
                result, invalid_reason = _source_result(item, original_rank)
                if result is None:
                    invalid_results += 1
                    result_exclusion_counts[str(invalid_reason)] += 1
                else:
                    result['result_rank'] = len(valid_results) + 1
                    valid_results.append(result)
            cleaned_count = len(valid_results)
            cleaned_serp_lengths.append(cleaned_count)
            counts['cleaned_valid_displayed_results'] += cleaned_count
            counts['excluded_invalid_results'] += invalid_results
            urls = [result['url'] for result in valid_results]
            titles = [result['title'] for result in valid_results]
            duplicate_url_extra = len(urls) - len(set(urls))
            duplicate_title_extra = len(titles) - len(set(titles))
            if duplicate_url_extra:
                counts['turns_with_duplicate_urls'] += 1
                counts['duplicate_url_extra_results'] += duplicate_url_extra
            if duplicate_title_extra:
                counts['turns_with_duplicate_titles'] += 1
                counts['duplicate_title_extra_results'] += duplicate_title_extra
            if cleaned_count < min_valid_results:
                reasons.append('insufficient_valid_results')
                counts['turns_with_fewer_than_min_valid_results'] += 1
            if invalid_results and cleaned_count < min_valid_results:
                reasons.append('invalid_result_fields')
            click_audits: list[dict[str, Any]] = []
            clicks = serp.get('clicked_results') if isinstance(serp, dict) and isinstance(serp.get('clicked_results'), list) else []
            counts['raw_click_events'] += len(clicks)
            if not clicks:
                counts['raw_no_click_turns'] += 1
            for click in clicks:
                if isinstance(click, dict):
                    click_keyset_counts[','.join(sorted(map(str, click)))] += 1
                else:
                    click_keyset_counts[type(click).__name__] += 1
                rank, method, audit = _map_click(click, valid_results)
                audit['mapped_clean_result_rank'] = rank
                click_audits.append(audit)
                click_mapping_counts[method] += 1
            unmapped = sum((audit['mapped_clean_result_rank'] is None for audit in click_audits))
            mapped = len(click_audits) - unmapped
            if unmapped:
                counts['turns_with_unmappable_clicks'] += 1
                counts['unmappable_click_events'] += unmapped
            mapped_ranks = [audit['mapped_clean_result_rank'] for audit in click_audits if isinstance(audit.get('mapped_clean_result_rank'), int)]
            repeated_extra = len(mapped_ranks) - len(set(mapped_ranks))
            if repeated_extra:
                counts['turns_with_repeated_click_rank'] += 1
                counts['repeated_click_rank_extra_events'] += repeated_extra
            reasons = list(dict.fromkeys(reasons))
            if reasons:
                excluded.append(_excluded_record(session_id=session_id, turn_id=entry['turn_id'], original_turn_position=original_position, source_list_position=source_position, reasons=reasons, raw_serp_count=raw_serp_count, cleaned_serp_count=cleaned_count, stage='turn_filter'))
                continue
            candidate = {'sample_id': f"tiangong_qref::{session_id}::{entry['turn_id']}", 'session_id': str(session_id), 'user_id': None if session.get('user_id') is None else str(session.get('user_id')), 'turn_id': entry['turn_id'], 'source_list_position': source_position, 'original_turn_position': original_position, 'turn_order_source': 'start_timestamp_then_query_id', 'start_timestamp': entry['timestamp'], 'current_query': query, 'raw_serp_count': raw_serp_count, 'cleaned_serp_count': cleaned_count, 'valid_results': valid_results, 'click_audits': click_audits, 'click_event_count': len(click_audits), 'mapped_click_event_count': mapped, 'unmapped_click_event_count': unmapped, 'is_original_session_end': source_position == original_end_source_position}
            valid_candidates.append(candidate)
        valid_candidates.sort(key=lambda candidate: (candidate['original_turn_position'], candidate['source_list_position']))
        counts['valid_turns_before_session_filter'] += len(valid_candidates)
        if len(valid_candidates) < min_valid_turns:
            counts['sessions_excluded_for_too_few_valid_turns'] += 1
            counts['valid_turns_removed_by_session_filter'] += len(valid_candidates)
            for candidate in valid_candidates:
                excluded.append(_excluded_record(session_id=candidate['session_id'], turn_id=candidate['turn_id'], original_turn_position=candidate['original_turn_position'], source_list_position=candidate['source_list_position'], reasons=['insufficient_valid_session_turns'], raw_serp_count=candidate['raw_serp_count'], cleaned_serp_count=candidate['cleaned_serp_count'], stage='session_filter_after_turn_filter'))
            continue
        candidates_by_session.append(valid_candidates)
    canonical_rows, canonical_stats = _version_rows(candidates_by_session, experiment=False, max_experiment_results=max_experiment_results)
    experiment_rows, experiment_stats = _version_rows(candidates_by_session, experiment=True, max_experiment_results=max_experiment_results)
    final_session_lengths = [len(items) for items in candidates_by_session]
    canonical_serp_lengths = [len(row['stored_serp']) for row in canonical_rows]
    experiment_serp_lengths = [len(row['stored_serp']) for row in experiment_rows]
    experiment_click_eligible = [row for row in experiment_rows if row['click_evaluation_eligible']]
    click_label_counts = [len(row['click_labels']) for row in experiment_click_eligible]
    query_ids = [row['sample_id'] for row in experiment_rows if row['query_evaluation_eligible']]
    click_ids = [row['sample_id'] for row in experiment_rows if row['click_evaluation_eligible']]
    stop_ids = [row['sample_id'] for row in experiment_rows if row['stop_evaluation_eligible']]
    session_ids = [items[0]['session_id'] for items in candidates_by_session]
    fixed_ids = {'schema_version': 'TIANGONG_QREF_FIXED_EXTERNAL_IDS_v1', 'dataset_id': 'tiangong_qref', 'split_policy': 'all_sessions_external_heldout_no_dataset_tuning', 'development_session_ids': [], 'heldout_test_session_ids': session_ids, 'session_ids': session_ids, 'sample_ids': [row['sample_id'] for row in experiment_rows], 'turn_ids_by_session': {items[0]['session_id']: [item['turn_id'] for item in items] for items in candidates_by_session}, 'query_evaluation_sample_ids': query_ids, 'click_evaluation_sample_ids': click_ids, 'stop_evaluation_sample_ids': stop_ids}
    exclusion_reason_counts: Counter[str] = Counter()
    for item in excluded:
        exclusion_reason_counts.update(item['exclusion_reasons'])
    click_ineligibility_counts: Counter[str] = Counter()
    for row in experiment_rows:
        click_ineligibility_counts.update(row['click_ineligibility_reasons'])
    statistics_payload = {'schema_version': 'TIANGONG_QREF_STATISTICS_v1', 'dataset_id': 'tiangong_qref', 'operational_definitions': {'valid_turn': 'non-empty session_id; timestamp/query_id order; non-empty query; one real stored SERP; at least 4 valid displayed results', 'valid_result': 'real source results entry with non-empty URL and non-empty title; snippet is not provided and remains null', 'click_mapping': 'exact unambiguous displayed URL/title match only; raw click id is audit metadata and is not trusted by itself', 'turn_order': 'start_timestamp, then query_id', 'stop_label': 'observed_session_end only'}, 'source_structure': {'top_level_type': 'list', 'session_keyset_counts': _counter(session_keyset_counts), 'turn_container_field': 'queries', 'turn_keyset_counts': _counter(turn_keyset_counts), 'serp_container_field': 'SERPs', 'serp_keyset_counts': _counter(serp_keyset_counts), 'displayed_results_field': 'results', 'result_item_shape_counts': _counter(result_shape_counts), 'clicked_results_field': 'clicked_results', 'click_keyset_counts': _counter(click_keyset_counts), 'ordering_fields': ['start_timestamp', 'query_id']}, 'before_processing': {'sessions': counts['raw_sessions'], 'turns': counts['raw_turns'], 'displayed_results': counts['raw_displayed_results'], 'session_length': _distribution(raw_session_lengths), 'raw_serp_length': _distribution(raw_serp_lengths), 'missing_session_id_sessions': counts['sessions_missing_session_id'], 'missing_query_turns': counts['turns_missing_query'], 'missing_serp_turns': counts['turns_missing_serp'], 'missing_turn_order_turns': counts['turns_missing_order']}, 'turn_cleaning': {'cleaned_valid_displayed_results': counts['cleaned_valid_displayed_results'], 'excluded_invalid_results': counts['excluded_invalid_results'], 'invalid_result_reason_counts': _counter(result_exclusion_counts), 'cleaned_serp_length_all_source_turns': _distribution(cleaned_serp_lengths), 'turns_excluded_for_fewer_than_4_valid_results': counts['turns_with_fewer_than_min_valid_results'], 'valid_turns_before_session_filter': counts['valid_turns_before_session_filter']}, 'session_filtering': {'minimum_valid_turns': min_valid_turns, 'sessions_excluded_for_fewer_than_2_valid_turns': counts['sessions_excluded_for_too_few_valid_turns'], 'valid_turns_removed_by_session_filter': counts['valid_turns_removed_by_session_filter']}, 'final_dataset': {'sessions': len(candidates_by_session), 'turns': len(experiment_rows), 'session_length': _distribution(final_session_lengths), 'canonical_all_results': {'results': sum(canonical_serp_lengths), 'serp_length': _distribution(canonical_serp_lengths)}, 'experiment_4to10': {'results': sum(experiment_serp_lengths), 'serp_length': _distribution(experiment_serp_lengths), 'results_removed_by_top10': sum(canonical_serp_lengths) - sum(experiment_serp_lengths)}}, 'eligibility': {'query': len(query_ids), 'click': len(click_ids), 'stop': len(stop_ids)}, 'clicks': {'raw_click_events': counts['raw_click_events'], 'raw_no_click_turns': counts['raw_no_click_turns'], 'mapping_method_counts': _counter(click_mapping_counts), 'unmappable_click_events': counts['unmappable_click_events'], 'turns_with_unmappable_clicks': counts['turns_with_unmappable_clicks'], 'click_ineligibility_reason_counts': _counter(click_ineligibility_counts), 'eligible_positive_turns': sum((bool(row['click_labels']) for row in experiment_click_eligible)), 'eligible_no_click_turns': sum((not row['click_labels'] for row in experiment_click_eligible)), 'eligible_positive_result_labels': sum(click_label_counts), 'eligible_negative_result_labels': sum((len(row['stored_serp']) - len(row['click_labels']) for row in experiment_click_eligible)), 'eligible_click_count_per_turn': _counter(Counter(click_label_counts)), 'repeated_click_rank_extra_events': counts['repeated_click_rank_extra_events'], **{key: experiment_stats[key] for key in ('clicked_outside_top10_turns', 'clicked_outside_top10_sessions', 'clicked_outside_top10_events', 'clicked_outside_top10_sample_ids')}}, 'history_and_stop': {'history_gap_turns': experiment_stats['history_gap_turns'], 'history_gap_sessions': experiment_stats['history_gap_sessions'], 'original_endpoint_not_retained_sessions': experiment_stats['endpoint_missing_sessions'], 'original_endpoint_not_retained_session_ids': experiment_stats['endpoint_missing_session_ids']}, 'duplicates_and_conflicts': {'duplicate_session_id_conflicts': counts['duplicate_session_id_conflicts'], 'duplicate_turn_id_values': counts['duplicate_turn_id_values'], 'sessions_with_timestamp_ties': counts['sessions_with_timestamp_ties'], 'timestamp_tie_extra_turns': counts['timestamp_tie_extra_turns'], 'sessions_reordered_by_reliable_fields': counts['sessions_reordered_by_reliable_fields'], 'turns_with_duplicate_urls_retained': counts['turns_with_duplicate_urls'], 'duplicate_url_extra_results_retained': counts['duplicate_url_extra_results'], 'turns_with_duplicate_titles_retained': counts['turns_with_duplicate_titles'], 'duplicate_title_extra_results_retained': counts['duplicate_title_extra_results']}, 'exclusions': {'records': len(excluded), 'reason_counts': _counter(exclusion_reason_counts)}, 'api_calls': 0, 'live_search_calls': 0}
    if canonical_stats['history_gap_turns'] != experiment_stats['history_gap_turns']:
        raise AssertionError('Canonical and experiment history gaps differ')
    return PreparationResult(canonical_rows=canonical_rows, experiment_rows=experiment_rows, excluded_turns=excluded, statistics=statistics_payload, fixed_ids=fixed_ids)

class TiangongQrefAdapter(DatasetAdapter):
    """Dynamic adapter for the audited TianGong QRef source JSON."""

    def adapt(self, raw_path: Path, *, dataset_id: str, options: dict[str, Any]) -> list[dict[str, Any]]:
        if dataset_id != 'tiangong_qref':
            raise ValueError(f"TiangongQrefAdapter requires dataset_id='tiangong_qref', got {dataset_id!r}")
        with raw_path.open('r', encoding='utf-8') as handle:
            source = json.load(handle)
        result = prepare_tiangong_records(source, min_valid_results=int(options.get('min_valid_results', 4)), max_experiment_results=int(options.get('max_experiment_results', 10)), min_valid_turns=int(options.get('min_valid_turns', 2)))
        return result.experiment_rows
