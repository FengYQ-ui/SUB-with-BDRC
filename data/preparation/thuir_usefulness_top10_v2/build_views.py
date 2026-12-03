from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable
PROJECT = __import__('project_paths').ROOT
V1_DIR = PROJECT / 'data/preparation/source_audit/kdd19_thuir_module_v1'
V1_BUILDER = V1_DIR / 'run_module_audit.py'
DEFAULT_DATA = PROJECT / 'data' / 'processed' / 'thuir_usefulness_top10_v2'
DEFAULT_REPORT = PROJECT / 'outputs' / 'dataset_preparation' / 'thuir_usefulness_top10_v2'
CODE_DIR = PROJECT / 'data/preparation/thuir_usefulness_top10_v2'
DATASET_ID = 'thuir_usefulness_official_v1'
SCHEMA_VERSION = 'THUIR_USEFULNESS_TOP10_V2'
OFFICIAL_COMMIT = '31bb426e28d51ba2208e2077fbc4db2f50c41fa2'
OFFICIAL_ROOT = Path('D:\\State Transition simulation\\state transition test\\data\\UsefulnessUserStudyData-master\\UsefulnessUserStudyData-master')
OFFICIAL_SOURCE_NAMES = ('search_logs.xml', 'topics.xml', 'query_satisfaction_annotation.tsv', 'task_satisfaction_annotation.tsv', 'relevance_annotation.tsv', 'usefulness_annotation.tsv')
_OFFICIAL_HASHES: dict[str, str] | None = None
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from simulation.support.legacy_click.prompt_builder import INPUT_WHITELIST as CLICK_INPUT_WHITELIST
from data.bridge import to_legacy_module_rows
from data.prompt_views import clean_text, click_public_row, stop_history_text
from data.schema import validate_unified_dataset
from simulation.query.prompt_builder import INPUT_WHITELIST as QUERY_INPUT_WHITELIST
from simulation.query.prompt_builder import build_inputs as build_query_inputs
from simulation.support.legacy_stop.prompt_builder import STOP_INPUT_WHITELIST

def load_v1_module() -> Any:
    spec = importlib.util.spec_from_file_location('thuir_v1_audit', V1_BUILDER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot load {V1_BUILDER}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def stable_id(prefix: str, *parts: Any) -> str:
    value = '\x00'.join((str(part) for part in parts)).encode('utf-8')
    return f'{prefix}_{hashlib.sha256(value).hexdigest()[:20]}'

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8', newline='\n')

def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')

def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)

def integer(value: Any, default: int=1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default

def nested_keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(map(str, value)) | set().union(*(nested_keys(item) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(nested_keys(item) for item in value))
    return set()

def source_lineage(session: dict[str, Any], turn: dict[str, Any] | None=None) -> dict[str, Any]:
    global _OFFICIAL_HASHES
    if _OFFICIAL_HASHES is None:
        _OFFICIAL_HASHES = {name: sha256_file(OFFICIAL_ROOT / name) for name in OFFICIAL_SOURCE_NAMES}
    value = {'dataset_id': DATASET_ID, 'official_repository': 'https://github.com/THUIR/UsefulnessUserStudyData', 'official_commit': OFFICIAL_COMMIT, 'source_root': str(OFFICIAL_ROOT), 'source_files': list(OFFICIAL_SOURCE_NAMES), 'source_file_sha256': _OFFICIAL_HASHES, 'source_session_num': session['source_session_num'], 'participant_id': session['participant_id'], 'task_id': session['task_id'], 'observation_provenance': 'absent_in_official_source'}
    if turn is not None:
        value.update({'source_interaction_nums': turn['source_interaction_nums'], 'source_interaction_positions': turn['source_interaction_positions'], 'transform': 'reformulate_starts_turn_pages_remain_nested'})
    return value

def map_page(session_id: str, turn: dict[str, Any], page: dict[str, Any], view_order: int) -> dict[str, Any]:
    page_no = integer(page.get('page_id'), 1)
    result_rows: list[dict[str, Any]] = []
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    expected_start = (page_no - 1) * 10
    for source_order, result in enumerate(page['results'], 1):
        raw_rank = int(result['rank'])
        result_id = stable_id('thuir_result', session_id, turn['turn_id'], page['interaction_num'], source_order)
        row = {'result_id': result_id, 'source_result_order': source_order, 'rank_in_page': source_order, 'raw_rank_zero_based': raw_rank, 'raw_global_rank_one_based': raw_rank + 1, 'expected_global_rank_one_based': expected_start + source_order, 'raw_rank_consistent_with_page': raw_rank == expected_start + source_order - 1, 'docno': result['docno'], 'url': result['url'], 'title': result['title'], 'snippet': result['snippet'], 'evaluation_only': result.get('evaluation_only', {})}
        result_rows.append(row)
        by_key[result['docno'], raw_rank] = row
    click_rows: list[dict[str, Any]] = []
    for click in page['clicks']:
        mapped = by_key.get((click['docno'], int(click['rank'])))
        click_rows.append({'click_position_within_interaction': click['click_position_within_interaction'], 'query_click_index': click.get('query_click_index'), 'raw_rank_zero_based': int(click['rank']), 'docno': click['docno'], 'starttime': click['starttime'], 'endtime': click['endtime'], 'dwell_seconds': click['dwell_seconds'], 'mapping_status': 'exact_docno_and_raw_rank' if mapped else 'unmapped', 'mapped_result_id': mapped['result_id'] if mapped else None, 'mapped_rank_in_page': mapped['rank_in_page'] if mapped else None, 'evaluation_only': {'xml_click_annotation': click['xml_click_annotation'], **click.get('evaluation_only', {})}})
        if mapped:
            mapped['clicked'] = True
            mapped.setdefault('mapped_click_positions', []).append(click['click_position_within_interaction'])
    for row in result_rows:
        row.setdefault('clicked', False)
        row.setdefault('mapped_click_positions', [])
    return {'page_event_id': stable_id('thuir_page_event', session_id, turn['turn_id'], page['interaction_num']), 'page_view_order_within_query': view_order, 'page_no': page_no, 'page_saved_in_source': True, 'page_viewed': True, 'source_interaction_position': page['interaction_position'], 'source_interaction_num': page['interaction_num'], 'source_interaction_type': page['interaction_type'], 'starttime': page['starttime'], 'query_as_logged': page['query'], 'result_count': len(result_rows), 'raw_rank_sequence_consistent_with_page': all((row['raw_rank_consistent_with_page'] for row in result_rows)), 'results': result_rows, 'clicks': click_rows, 'evaluation_only': {'xml_query_satisfaction': page['xml_query_satisfaction']}}

def enrich_sessions(official: dict[str, Any]) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for session in official['sessions']:
        turns: list[dict[str, Any]] = []
        for turn in session['turns']:
            pages = [map_page(session['session_id'], turn, page, index) for index, page in enumerate(turn['pages'], 1)]
            turns.append({'turn_id': turn['turn_id'], 'turn_position': turn['turn_position'], 'query': turn['query'], 'history_end_event': pages[0]['page_event_id'] if pages else None, 'pages': pages, 'page_event_count': len(pages), 'pagination_status': turn['pagination_status'], 'evaluation_only': turn['evaluation_only'], 'source_lineage': source_lineage(session, turn)})
        enriched.append({'schema_version': 'THUIR_SOURCE_COMPLETE_ALL_PAGES_v1', 'dataset_id': DATASET_ID, 'view': 'source_complete_all_pages', 'session_id': session['session_id'], 'participant_id': session['participant_id'], 'task_id': session['task_id'], 'task': session['task'], 'source_session_num': session['source_session_num'], 'pagination_status': session['pagination_status'], 'query_turn_count': len(turns), 'query_turns': turns, 'observation': None, 'evaluation_only': session['evaluation_only'], 'source_lineage': source_lineage(session)})
    return enriched

def page_signature(page: dict[str, Any]) -> list[tuple[Any, ...]]:
    return [(result['docno'], result['raw_rank_zero_based'], result['url'], result['title']) for result in page['results']]

def all_click_results(turn: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
    output: list[dict[str, Any]] = []
    all_exact = True
    by_id = {result['result_id']: result for page in turn['pages'] for result in page['results']}
    for page in turn['pages']:
        for click in page['clicks']:
            result = by_id.get(click['mapped_result_id'])
            if result is None:
                all_exact = False
                continue
            output.append({'title': result['title'], 'snippet': result['snippet'], 'url': result['url'], 'source_page_no': page['page_no'], 'source_raw_rank_zero_based': result['raw_rank_zero_based']})
    return (output, all_exact)

def first_page_projection(turn: dict[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    if not turn['query']:
        reasons.append('current_query_missing')
    if not turn['pages']:
        return {'stored_serp': [], 'click_labels': [], 'clicked_results': [], 'eligible': False, 'reasons': ['first_page_missing'], 'first_page_result_count_original': 0, 'first_page_result_count_kept': 0, 'later_page_count': 0, 'later_page_viewed': False, 'clicked_on_first_page': False, 'clicked_beyond_top10': False, 'top10_truncated': False, 'mapping_status': 'no_page'}
    first = turn['pages'][0]
    results = first['results']
    if first['page_no'] != 1:
        reasons.append('initial_interaction_is_not_page_one')
    if len(results) < 4:
        reasons.append('first_page_result_count_below_4')
    expected = list(range(len(results)))
    if [row['raw_rank_zero_based'] for row in results] != expected:
        reasons.append('first_page_rank_not_zero_based_contiguous')
    if any((not row['title'] or not row['url'] for row in results)):
        reasons.append('first_page_required_field_missing')
    kept = results[:10]
    stored = [{'result_rank': index, 'title': row['title'], 'snippet': row['snippet'], 'url': row['url'], 'docno': row['docno'], 'source_raw_rank_zero_based': row['raw_rank_zero_based']} for index, row in enumerate(kept, 1)]
    initial_signature = page_signature(first)
    labels: set[int] = set()
    clicked_results: list[dict[str, Any]] = []
    mapping_status = 'exact'
    clicked_beyond = False
    for page in turn['pages']:
        if page['page_no'] != 1:
            if page['clicks']:
                clicked_beyond = True
            continue
        if page_signature(page) != initial_signature:
            reasons.append('first_page_revisit_serp_changed')
            mapping_status = 'ambiguous_first_page_revisit'
            continue
        result_by_id = {row['result_id']: row for row in page['results']}
        for click in page['clicks']:
            result = result_by_id.get(click['mapped_result_id'])
            if result is None:
                reasons.append('first_page_click_unmapped')
                mapping_status = 'unmapped'
                continue
            source_position = result['source_result_order']
            if source_position > 10:
                clicked_beyond = True
                reasons.append('first_page_click_beyond_top10')
                continue
            labels.add(source_position)
            clicked_results.append({'title': result['title'], 'snippet': result['snippet'], 'url': result['url'], 'source_page_no': 1, 'source_raw_rank_zero_based': result['raw_rank_zero_based']})
    return {'stored_serp': stored, 'click_labels': sorted(labels), 'clicked_results': clicked_results, 'eligible': not reasons, 'reasons': sorted(set(reasons)), 'first_page_result_count_original': len(results), 'first_page_result_count_kept': len(kept), 'later_page_count': sum((page['page_no'] > 1 for page in turn['pages'])), 'later_page_viewed': any((page['page_no'] > 1 for page in turn['pages'])), 'clicked_on_first_page': bool(labels), 'clicked_beyond_top10': clicked_beyond, 'top10_truncated': len(results) > 10, 'mapping_status': mapping_status}

def make_model_inputs(legacy: dict[str, Any]) -> dict[str, dict[str, Any]]:
    query = build_query_inputs(legacy)
    public = click_public_row(legacy)
    click = {'task_description': public['task_description'], 'current_query': public['current_query'], 'observed_history_before_current_turn': public['observed_history_before_current_turn'], 'stored_serp_results': public['stored_serp_results']}
    stop = {'task_description': clean_text(legacy.get('task_description')), 'current_query': clean_text(legacy.get('current_query')), 'observed_stop_history_through_current_turn': stop_history_text(legacy)}
    if set(query) != QUERY_INPUT_WHITELIST:
        raise AssertionError('Query whitelist drift')
    if set(click) != CLICK_INPUT_WHITELIST:
        raise AssertionError('Click whitelist drift')
    if set(stop) != STOP_INPUT_WHITELIST:
        raise AssertionError('Stop whitelist drift')
    return {'query': query, 'click': click, 'stop': stop}

def pagination_meta(turn: dict[str, Any], prior_turns: list[dict[str, Any]], projection: dict[str, Any]) -> dict[str, Any]:
    history_pages = [page for item in prior_turns for page in item['pages']]
    return {'current_turn_has_pagination': any((page['page_no'] > 1 for page in turn['pages'])), 'history_contains_pagination': any((page['page_no'] > 1 for page in history_pages)), 'session_contains_pagination': any((page['page_no'] > 1 for item in [*prior_turns, turn] for page in item['pages'])), 'first_page_result_count_original': projection['first_page_result_count_original'], 'first_page_result_count_kept': projection['first_page_result_count_kept'], 'later_page_count_current_turn': projection['later_page_count'], 'has_later_page': projection['later_page_count'] > 0, 'later_page_viewed_current_turn': projection['later_page_viewed'], 'clicked_on_first_page': projection['clicked_on_first_page'], 'clicked_beyond_top10_current_turn': projection['clicked_beyond_top10'], 'clicked_beyond_top10_before_target': any((page['page_no'] > 1 and bool(page['clicks']) for item in prior_turns for page in item['pages'])), 'top10_truncated': projection['top10_truncated'], 'click_mapping_status': projection['mapping_status'], 'page2_results_used_to_fill_top10': False, 'page2_clicks_in_first_page_click_label': False}

def eligibility_payload(view: str, module: str, eligible: bool, reasons: list[str]) -> dict[str, Any]:
    return {'view': view, 'module': module, 'eligible': eligible, 'exclusion_reason': None if eligible else sorted(set(reasons)), 'exclusion_scope': 'target_or_turn' if view == 'module_top10_safe_replay' else 'whole_session', 'policy_version': SCHEMA_VERSION}

def module_record(*, view: str, module: str, session: dict[str, Any], turn: dict[str, Any], inputs: dict[str, dict[str, Any]], unified: dict[str, Any], pagination: dict[str, Any], eligible: bool, reasons: list[str]) -> dict[str, Any]:
    model_input = inputs[module]
    label: Any
    if module == 'query':
        label = {'target_query': turn['query']}
    elif module == 'click':
        label = {'clicked_ranks_on_first_page_top10': unified['click_labels'], 'label_scope': 'first_page_only'}
    else:
        label = {'stop_label': unified['stop_label'], 'stop_label_type': 'observed_session_end'}
    record = {'schema_version': SCHEMA_VERSION, 'dataset_id': DATASET_ID, 'view': view, 'module': module, 'session_id': session['session_id'], 'participant_id': session['participant_id'], 'task_id': session['task_id'], 'turn_id': turn['turn_id'], 'turn_position': turn['turn_position'], 'target_query_id': turn['turn_id'] if module == 'query' else None, 'target_turn_id': turn['turn_id'], 'current_query_id': turn['turn_id'] if module in {'click', 'stop'} else None, 'decision_event_id': stable_id('thuir_stop_decision', turn['turn_id']) if module == 'stop' else None, 'history_end_event': turn['history_end_event'], 'source_lineage': turn['source_lineage'], 'model_input': model_input, 'label': label, 'evaluation_only': {**turn['evaluation_only'], **session['evaluation_only'], 'first_page_results': [{'docno': item['docno'], 'relevance': item['evaluation_only'].get('relevance', [])} for item in (turn['pages'][0]['results'][:10] if turn['pages'] else [])], 'click_annotations': [click['evaluation_only'] for page in turn['pages'] for click in page['clicks']]}, 'eligibility': eligibility_payload(view, module, eligible, reasons), 'pagination_metadata': pagination, 'omitted_history_fields': ['page_event_sequence', 'unviewed_serp_pages', 'evaluation_annotations', 'observation'], 'observation': None}
    record['eligible'] = eligible
    record['exclusion_reason'] = None if eligible else sorted(set(reasons))
    if module == 'query':
        record['history_contains_pagination'] = pagination['history_contains_pagination']
        record['clicked_beyond_top10_before_target'] = pagination['clicked_beyond_top10_before_target']
    elif module == 'click':
        record.update({'first_page_result_count_original': pagination['first_page_result_count_original'], 'first_page_result_count_kept': pagination['first_page_result_count_kept'], 'has_later_page': pagination['has_later_page'], 'later_page_viewed': pagination['later_page_viewed_current_turn'], 'clicked_on_first_page': pagination['clicked_on_first_page'], 'clicked_beyond_top10': pagination['clicked_beyond_top10_current_turn'], 'top10_truncated': pagination['top10_truncated'], 'click_mapping_status': pagination['click_mapping_status']})
    else:
        record['history_contains_pagination'] = pagination['history_contains_pagination']
        record['clicked_beyond_top10_before_decision'] = pagination['clicked_beyond_top10_before_target'] or pagination['clicked_beyond_top10_current_turn']
        record['observed_session_end_label'] = unified['stop_label']
    return record

def build_views(source_sessions: list[dict[str, Any]]) -> dict[str, Any]:
    top = {module: [] for module in ('query', 'click', 'stop', 'common')}
    strict = {module: [] for module in ('query', 'click', 'stop', 'common')}
    exclusions: list[dict[str, Any]] = []
    unified_top: list[dict[str, Any]] = []
    unified_strict: list[dict[str, Any]] = []
    turn_cache: dict[tuple[str, str], dict[str, Any]] = {}
    for session in source_sessions:
        prior_visible: list[dict[str, Any]] = []
        prior_turns: list[dict[str, Any]] = []
        session_has_pagination = session['pagination_status'] == 'explicit_pagination'
        session_turn_rows: list[dict[str, Any]] = []
        all_history_clicks_exact = True
        for index, turn in enumerate(session['query_turns']):
            projection = first_page_projection(turn)
            all_current_clicks, current_clicks_exact = all_click_results(turn)
            pagination = pagination_meta(turn, prior_turns, projection)
            query_reasons: list[str] = []
            if index == 0:
                query_reasons.append('first_query_has_no_query_prediction_target')
            if not all_history_clicks_exact:
                query_reasons.append('prior_clicked_result_history_unverifiable')
            if not session['task'].get('description'):
                query_reasons.append('task_missing')
            query_ok = not query_reasons
            click_reasons = list(projection['reasons'])
            if not all_history_clicks_exact:
                click_reasons.append('prior_clicked_result_history_unverifiable')
            click_ok = not click_reasons
            stop_reasons: list[str] = []
            if pagination['history_contains_pagination'] or pagination['current_turn_has_pagination']:
                stop_reasons.append('pagination_experience_not_representable_by_frozen_stop_input')
            if not all_history_clicks_exact or not current_clicks_exact:
                stop_reasons.append('clicked_result_history_unverifiable')
            stop_ok = not stop_reasons
            stored_serp = projection['stored_serp']
            unified = {'schema_version': 'UNIFIED_USERSTUDY_TOP10_REPLAY_v1', 'dataset_id': DATASET_ID, 'session_id': session['session_id'], 'turn_id': turn['turn_id'], 'turn_position': turn['turn_position'], 'task': session['task']['description'], 'current_query': turn['query'], 'visible_history': {'previous_turns': list(prior_visible), 'current_observation': {'clicked_results': all_current_clicks}}, 'stored_serp': stored_serp, 'click_labels': projection['click_labels'], 'stop_label': int(index == len(session['query_turns']) - 1), 'stop_label_type': 'observed_session_end', 'module_eligibility': {'query': query_ok, 'click': click_ok, 'stop': stop_ok}, 'source_lineage': turn['source_lineage'], 'pagination_metadata': pagination, 'evaluation_only': {**turn['evaluation_only'], **session['evaluation_only']}, 'observation': None}
            legacy = to_legacy_module_rows([unified])[0]
            inputs = make_model_inputs(legacy)
            module_rows = {'query': module_record(view='module_top10_safe_replay', module='query', session=session, turn=turn, inputs=inputs, unified=unified, pagination=pagination, eligible=query_ok, reasons=query_reasons), 'click': module_record(view='module_top10_safe_replay', module='click', session=session, turn=turn, inputs=inputs, unified=unified, pagination=pagination, eligible=click_ok, reasons=click_reasons), 'stop': module_record(view='module_top10_safe_replay', module='stop', session=session, turn=turn, inputs=inputs, unified=unified, pagination=pagination, eligible=stop_ok, reasons=stop_reasons)}
            for module, ok in (('query', query_ok), ('click', click_ok), ('stop', stop_ok)):
                if ok:
                    top[module].append(module_rows[module])
                else:
                    exclusions.append({'schema_version': SCHEMA_VERSION, 'dataset_id': DATASET_ID, 'view': 'module_top10_safe_replay', 'module': module, 'record_level': 'target' if module == 'query' else 'turn', 'session_id': session['session_id'], 'turn_id': turn['turn_id'], 'turn_position': turn['turn_position'], 'reason_codes': sorted(set(module_rows[module]['eligibility']['exclusion_reason'] or [])), 'pagination_metadata': pagination})
            unified_top.append(unified)
            session_turn_rows.append({'turn': turn, 'unified': unified, 'inputs': inputs, 'pagination': pagination, 'top_rows': module_rows, 'top_ok': {'query': query_ok, 'click': click_ok, 'stop': stop_ok}})
            prior_visible.append({'turn_position': turn['turn_position'], 'query': turn['query'], 'clicked_results': all_current_clicks})
            prior_turns.append(turn)
            all_history_clicks_exact = all_history_clicks_exact and current_clicks_exact
        common_top_session = len(session_turn_rows) >= 2 and all((row['top_ok']['click'] and row['top_ok']['stop'] for row in session_turn_rows)) and all((row['top_ok']['query'] for row in session_turn_rows[1:]))
        strict_click_session = not session_has_pagination and all((row['top_ok']['click'] for row in session_turn_rows))
        common_strict_session = len(session_turn_rows) >= 2 and strict_click_session
        for index, row in enumerate(session_turn_rows):
            turn = row['turn']
            if common_top_session and index > 0:
                top['common'].append(common_record('module_top10_safe_replay', session, row))
            strict_ok = {'query': not session_has_pagination and index > 0 and row['top_ok']['query'], 'click': not session_has_pagination and row['top_ok']['click'], 'stop': not session_has_pagination and row['top_ok']['stop']}
            strict_reasons = {module: (['session_contains_pagination'] if session_has_pagination else []) + ([] if strict_ok[module] else row['top_rows'][module]['eligibility']['exclusion_reason'] or []) for module in ('query', 'click', 'stop')}
            strict_unified_row = {**row['unified'], 'module_eligibility': strict_ok}
            if not session_has_pagination:
                unified_strict.append(strict_unified_row)
            for module in ('query', 'click', 'stop'):
                record = module_record(view='no_pagination_strict', module=module, session=session, turn=turn, inputs=row['inputs'], unified=row['unified'], pagination=row['pagination'], eligible=strict_ok[module], reasons=strict_reasons[module])
                if strict_ok[module]:
                    strict[module].append(record)
                else:
                    exclusions.append({'schema_version': SCHEMA_VERSION, 'dataset_id': DATASET_ID, 'view': 'no_pagination_strict', 'module': module, 'record_level': 'session' if session_has_pagination else 'target' if module == 'query' else 'turn', 'session_id': session['session_id'], 'turn_id': turn['turn_id'], 'turn_position': turn['turn_position'], 'reason_codes': sorted(set(strict_reasons[module])), 'pagination_metadata': row['pagination']})
            if common_strict_session and index > 0:
                strict['common'].append(common_record('no_pagination_strict', session, row))
        turn_cache.update({(session['session_id'], row['turn']['turn_id']): row for row in session_turn_rows})
    return {'top': top, 'strict': strict, 'excluded': exclusions, 'unified_top': unified_top, 'unified_strict': unified_strict, 'turn_cache': turn_cache}

def common_record(view: str, session: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    turn = row['turn']
    unified = row['unified']
    return {'schema_version': SCHEMA_VERSION, 'dataset_id': DATASET_ID, 'view': view, 'module': 'common_strict', 'session_id': session['session_id'], 'participant_id': session['participant_id'], 'task_id': session['task_id'], 'turn_id': turn['turn_id'], 'turn_position': turn['turn_position'], 'source_lineage': turn['source_lineage'], 'model_input': row['inputs'], 'label': {'target_query': turn['query'], 'clicked_ranks_on_first_page_top10': unified['click_labels'], 'stop_label': unified['stop_label'], 'stop_label_type': 'observed_session_end'}, 'evaluation_only': {**turn['evaluation_only'], **session['evaluation_only']}, 'eligibility': {'view': view, 'module': 'common_strict', 'eligible': True, 'exclusion_reason': None, 'exclusion_scope': 'whole_session', 'policy_version': SCHEMA_VERSION}, 'pagination_metadata': row['pagination'], 'observation': None}

def count_stats(view: str, module: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    sessions = {row['session_id'] for row in rows}
    return {'dataset_id': DATASET_ID, 'view': view, 'module': module, 'sessions': len(sessions), 'records': len(rows), 'turns': len(rows) if module != 'query' else '', 'targets': len(rows) if module in {'query', 'common'} else '', 'metric': 'eligible_scale', 'value': len(rows), 'unit': 'records', 'notes': 'eligible-only manifest; common is whole-session strict paired targets'}

def audit_metric_rows(source_sessions: list[dict[str, Any]], views: dict[str, Any]) -> list[dict[str, Any]]:
    turns = [turn for session in source_sessions for turn in session['query_turns']]
    pages = [page for turn in turns for page in turn['pages']]
    paginated_ids = {session['session_id'] for session in source_sessions if session['pagination_status'] == 'explicit_pagination'}
    later_click_turns = sum((any((page['page_no'] > 1 and page['clicks'] for page in turn['pages'])) for turn in turns))
    first_over_10 = sum((bool(turn['pages']) and len(turn['pages'][0]['results']) > 10 for turn in turns))
    top_exclusions = [row for row in views['excluded'] if row['view'] == 'module_top10_safe_replay']
    reason_counts = Counter(((row['module'], reason) for row in top_exclusions for reason in row['reason_codes']))
    metrics = [('source_complete_all_pages', 'all', 'sessions', len(source_sessions), 'sessions', 'all official sessions'), ('source_complete_all_pages', 'query', 'query_turns', len(turns), 'turns', 'original Query order retained'), ('source_complete_all_pages', 'all', 'page_display_events', len(pages), 'events', 'initial and later page events'), ('source_complete_all_pages', 'all', 'pagination_events', sum((page['source_interaction_type'] == 'page' for page in pages)), 'events', 'explicit type=page interactions'), ('source_complete_all_pages', 'all', 'results', sum((len(page['results']) for page in pages)), 'results', 'all nested-page result records'), ('source_complete_all_pages', 'all', 'paginated_sessions', len(paginated_ids), 'sessions', 'at least one explicit page interaction'), ('source_complete_all_pages', 'click', 'turns_with_click_on_page2_or_later', later_click_turns, 'turns', 'later-page clicks preserved only in source/evaluation metadata'), ('source_complete_all_pages', 'click', 'first_page_over_10_results', first_over_10, 'turns', 'before Top-10 truncation')]
    for module in ('query', 'click', 'stop'):
        rows = views['top'][module]
        contributor_ids = {row['session_id'] for row in rows} & paginated_ids
        metrics.append(('module_top10_safe_replay', module, 'paginated_sessions_contributing_safe_samples', len(contributor_ids), 'sessions', 'module-level retention'))
        metrics.append(('module_top10_safe_replay', module, 'records_from_paginated_sessions', sum((row['session_id'] in paginated_ids for row in rows)), 'records', 'safe records retained from paginated sessions'))
    stop_labels = Counter((row['observed_session_end_label'] for row in views['top']['stop']))
    click_distribution = dict(sorted(Counter((len(row['label']['clicked_ranks_on_first_page_top10']) for row in views['top']['click'])).items()))
    query_position_distribution = dict(sorted(Counter((row['turn_position'] for row in views['top']['query'])).items()))
    metrics.extend([('module_top10_safe_replay', 'stop', 'stop_label_0', stop_labels[0], 'decisions', 'observed session continues'), ('module_top10_safe_replay', 'stop', 'stop_label_1', stop_labels[1], 'decisions', 'observed true session end'), ('module_top10_safe_replay', 'click', 'empty_click_labels', sum((not row['label']['clicked_ranks_on_first_page_top10'] for row in views['top']['click'])), 'turns', 'no first-page Top-10 click'), ('module_top10_safe_replay', 'click', 'nonempty_click_labels', sum((bool(row['label']['clicked_ranks_on_first_page_top10']) for row in views['top']['click'])), 'turns', 'one or more first-page Top-10 clicks'), ('module_top10_safe_replay', 'click', 'click_count_distribution', json.dumps(click_distribution, sort_keys=True), 'distribution', 'JSON: click_count -> turns'), ('module_top10_safe_replay', 'query', 'target_turn_position_distribution', json.dumps(query_position_distribution, sort_keys=True), 'distribution', 'JSON: one-based turn_position -> targets'), ('module_top10_safe_replay', 'stop', 'excluded_pagination_history_unrepresentable', reason_counts['stop', 'pagination_experience_not_representable_by_frozen_stop_input'], 'decisions', 'affected decisions only'), ('module_top10_safe_replay', 'click', 'excluded_serp_below_4', reason_counts['click', 'first_page_result_count_below_4'], 'turns', 'first page has fewer than four results'), ('module_top10_safe_replay', 'click', 'excluded_click_unmapped', reason_counts['click', 'first_page_click_unmapped'], 'turns', 'exact page/result mapping failed')])
    for (module, reason), count in sorted(reason_counts.items()):
        metrics.append(('module_top10_safe_replay', module, f'exclusion_reason:{reason}', count, 'records', 'reason codes are non-exclusive'))
    return [{'dataset_id': DATASET_ID, 'view': view, 'module': module, 'sessions': '', 'records': '', 'turns': '', 'targets': '', 'metric': metric, 'value': value, 'unit': unit, 'notes': notes} for view, module, metric, value, unit, notes in metrics]

def pagination_audit(source_sessions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for session in source_sessions:
        for turn in session['query_turns']:
            for page in turn['pages']:
                rows.append({'session_id': session['session_id'], 'participant_id': session['participant_id'], 'task_id': session['task_id'], 'turn_id': turn['turn_id'], 'turn_position': turn['turn_position'], 'page_event_id': page['page_event_id'], 'source_interaction_position': page['source_interaction_position'], 'source_interaction_type': page['source_interaction_type'], 'page_view_order_within_query': page['page_view_order_within_query'], 'page_no': page['page_no'], 'page_saved_in_source': page['page_saved_in_source'], 'page_viewed': page['page_viewed'], 'result_count': page['result_count'], 'click_count': len(page['clicks']), 'raw_rank_sequence_consistent_with_page': page['raw_rank_sequence_consistent_with_page']})
    return rows

def validation_reports(source_sessions: list[dict[str, Any]], views: dict[str, Any], data_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    schema_errors: list[str] = []
    try:
        validate_unified_dataset(views['unified_top'], min_serp_results=0, max_serp_results=10)
    except Exception as exc:
        schema_errors.append(f'top10_unified:{exc}')
    try:
        validate_unified_dataset(views['unified_strict'], min_serp_results=0, max_serp_results=10)
    except Exception as exc:
        schema_errors.append(f'strict_unified:{exc}')
    expected = {'query': (134, 410), 'click': (156, 565), 'stop': (156, 566), 'common': (133, 399)}
    reproduction = {}
    for module, (sessions_expected, records_expected) in expected.items():
        rows = views['strict'][module]
        actual = (len({row['session_id'] for row in rows}), len(rows))
        reproduction[module] = {'expected_sessions': sessions_expected, 'expected_records': records_expected, 'actual_sessions': actual[0], 'actual_records': actual[1], 'matches': actual == (sessions_expected, records_expected)}
    schema = {'schema_version': SCHEMA_VERSION, 'source_session_records': len(source_sessions), 'unified_top10_rows': len(views['unified_top']), 'unified_no_pagination_rows': len(views['unified_strict']), 'unified_schema_errors': schema_errors, 'no_pagination_reference_reproduction': reproduction, 'passed': not schema_errors and all((item['matches'] for item in reproduction.values()))}
    forbidden = {'future_query', 'future_click', 'future_serp', 'context_text', 'observation', 'query_satisfaction', 'task_satisfaction', 'relevance', 'usefulness', 'stop_label', 'click_labels', 'session_length', 'session_query_count'}
    errors: list[str] = []
    checked = 0
    for view in ('top', 'strict'):
        for module in ('query', 'click', 'stop', 'common'):
            for row in views[view][module]:
                checked += 1
                hits = sorted(forbidden & nested_keys(row['model_input']))
                if hits:
                    errors.append(f"{view}:{module}:{row['session_id']}:{row['turn_id']}:{hits}")
                if row.get('observation') is not None:
                    errors.append(f"{view}:{module}:{row['session_id']}:{row['turn_id']}:observation_not_null")
    leakage = {'schema_version': SCHEMA_VERSION, 'checked_model_usable_records': checked, 'forbidden_recursive_keys': sorted(forbidden), 'errors': errors, 'predictions_written_to_history': False, 'generated_query_retrieval': False, 'live_search': False, 'labels_and_annotations_partitioned_from_model_input': not errors, 'passed': not errors}
    return (schema, leakage)

def dependency_matrix(module: str) -> str:
    if module == 'query':
        used = 'task description; previous real query; prior observed clicked-result titles'
        target = 'next real query'
        paging = 'Prior page events are recorded as metadata; clicked titles may be reconstructed across pages when exactly mapped.'
    elif module == 'click':
        used = 'task description; current real query; prior query/click history; initial page first 10 stored results'
        target = 'observed clicks on the identifiable first-page Top-10 only'
        paging = 'Later pages never fill the first page and their clicks never enter the first-page label.'
    else:
        used = 'task description; current real query; prior query/click history; current initial-page Top-10; current observed clicked titles'
        target = 'observed session-end decision'
        paging = 'A decision at or after pagination is excluded because frozen Stop input cannot encode full page exposure.'
    return f'# {module.title()} input dependency matrix\n\n| Partition | Fields / policy |\n|---|---|\n| `model_input` | {used} |\n| `label` | {target} |\n| `evaluation_only` | relevance, usefulness, query satisfaction, task satisfaction |\n| always excluded | future Query/Click/SERP, current target label, session total length, `context_text`, observation |\n| pagination | {paging} |\n\nThe matrix is derived from the frozen builders under `src/{module}/prompt_builder.py`; no Prompt was edited.\n'

def processing_report(source_sessions: list[dict[str, Any]], stats: list[dict[str, Any]], schema: dict[str, Any], views: dict[str, Any]) -> str:
    by_view_module = {(row['view'], row['module']): row for row in stats}

    def stat(view: str, module: str) -> str:
        row = by_view_module[view, module]
        return f"{row['sessions']} sessions / {row['records']} records"

    def metric(name: str, module: str | None=None) -> Any:
        return next((row['value'] for row in stats if row.get('metric') == name and (module is None or row['module'] == module)))
    paginated = sum((row['pagination_status'] == 'explicit_pagination' for row in source_sessions))
    page_events = sum((len(turn['pages']) for row in source_sessions for turn in row['query_turns']))
    pagination_events = sum((page['source_interaction_type'] == 'page' for row in source_sessions for turn in row['query_turns'] for page in turn['pages']))
    results = sum((len(page['results']) for row in source_sessions for turn in row['query_turns'] for page in turn['pages']))
    paginated_ids = {row['session_id'] for row in source_sessions if row['pagination_status'] == 'explicit_pagination'}
    contributors = {module: len({row['session_id'] for row in views['top'][module]} & paginated_ids) for module in ('query', 'click', 'stop')}
    later_click_turns = sum((any((page['page_no'] > 1 and page['clicks'] for page in turn['pages'])) for row in source_sessions for turn in row['query_turns']))
    return f"# THUIR Usefulness Top-10 v2 processing report\n\n## Outcome\n\n- `source_complete_all_pages`: {len(source_sessions)} sessions, {sum((row['query_turn_count'] for row in source_sessions))} query turns, {page_events} preserved page-display events and {results} result records.\n- Explicitly paginated sessions/events: {paginated} / {pagination_events}. Pages remain nested and ordered; stored/viewed flags are separate.\n- `module_top10_safe_replay`: Query {stat('module_top10_safe_replay', 'query')}; Click {stat('module_top10_safe_replay', 'click')}; Stop {stat('module_top10_safe_replay', 'stop')}; Common {stat('module_top10_safe_replay', 'common')}.\n- `no_pagination_strict`: Query {stat('no_pagination_strict', 'query')}; Click {stat('no_pagination_strict', 'click')}; Stop {stat('no_pagination_strict', 'stop')}; Common {stat('no_pagination_strict', 'common')}.\n- Published no-pagination reference counts reproduced exactly: {all((item['matches'] for item in schema['no_pagination_reference_reproduction'].values()))}.\n- Paginated sessions still contributing safe Query/Click/Stop samples: {contributors['query']} / {contributors['click']} / {contributors['stop']}.\n- First-page turns over 10 results: {metric('first_page_over_10_results')}; turns with page-2+ Click: {later_click_turns}.\n- Top-10 exclusions: Stop pagination-history {metric('excluded_pagination_history_unrepresentable', 'stop')}; Click SERP <4 {metric('excluded_serp_below_4', 'click')}; unmapped Click {metric('excluded_click_unmapped', 'click')}.\n- Eligible Stop labels: continue/end = {metric('stop_label_0', 'stop')} / {metric('stop_label_1', 'stop')}. Eligible Click labels: empty/nonempty = {metric('empty_click_labels', 'click')} / {metric('nonempty_click_labels', 'click')}.\n\n## Conservative replay rules\n\nThe Top-10 is the first ten results of the initial first-page event in source order. Page 2+ never fills a short first page. Page 2+ clicks never enter the first-page Click label. First-page revisits contribute clicks only when the full first-page SERP identity is unchanged. A malformed first-page rank sequence is excluded from Click rather than silently renumbered as source truth.\n\nQuery, Click, and Stop are filtered independently. Common strict is a whole-session paired-analysis subset. Relevance, usefulness, query satisfaction and task satisfaction remain only in `evaluation_only`; observation is `null` and absent from every `model_input`. The same frozen Prompt builders accept both unified replay views without adding pagination fields.\n\n## Reproduction and unresolved source issues\n\nOne non-paginated turn has no stored results and is therefore retained for Stop but excluded for Click. One paginated turn begins with a logged page-3 interaction and raw ranks 20–29; it remains unchanged in source-complete and is excluded from Top-10 Click. Raw rank inconsistencies on later pages are flagged per page and never repaired in the source-complete view. No Click is unmapped by exact page-local docno+rank. {later_click_turns} turns contain clicks on page 2+; those clicks remain in source-complete and are never inserted into a first-page label. No first-page click label is otherwise altered.\n\nNo LLM/API call, inference, live retrieval, split construction, Prompt edit, threshold edit, formal-result overwrite, commit, or push was performed.\n"

def build(data_dir: Path=DEFAULT_DATA, report_dir: Path=DEFAULT_REPORT) -> dict[str, Any]:
    data_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    v1 = load_v1_module()
    official = v1.parse_official()
    source_sessions = enrich_sessions(official)
    views = build_views(source_sessions)
    data_files = {'thuir_source_complete_all_pages_v1.jsonl': source_sessions, 'thuir_query_top10_safe_v1.jsonl': views['top']['query'], 'thuir_click_top10_safe_v1.jsonl': views['top']['click'], 'thuir_stop_top10_safe_v1.jsonl': views['top']['stop'], 'thuir_common_top10_safe_v1.jsonl': views['top']['common'], 'thuir_query_no_pagination_strict_v1.jsonl': views['strict']['query'], 'thuir_click_no_pagination_strict_v1.jsonl': views['strict']['click'], 'thuir_stop_no_pagination_strict_v1.jsonl': views['strict']['stop'], 'thuir_common_no_pagination_strict_v1.jsonl': views['strict']['common'], 'thuir_module_top10_safe_unified_v1.jsonl': views['unified_top'], 'thuir_no_pagination_strict_unified_v1.jsonl': views['unified_strict']}
    for name, rows in data_files.items():
        write_jsonl(data_dir / name, rows)
    stats = [count_stats(view_name, module, views[key][module]) for key, view_name in (('top', 'module_top10_safe_replay'), ('strict', 'no_pagination_strict')) for module in ('query', 'click', 'stop', 'common')]
    stats.extend(audit_metric_rows(source_sessions, views))
    page_rows = pagination_audit(source_sessions)
    write_csv(report_dir / 'pagination_event_audit.csv', page_rows, ['session_id', 'participant_id', 'task_id', 'turn_id', 'turn_position', 'page_event_id', 'source_interaction_position', 'source_interaction_type', 'page_view_order_within_query', 'page_no', 'page_saved_in_source', 'page_viewed', 'result_count', 'click_count', 'raw_rank_sequence_consistent_with_page'])
    write_csv(report_dir / 'module_eligibility_statistics.csv', stats, ['dataset_id', 'view', 'module', 'sessions', 'records', 'turns', 'targets', 'metric', 'value', 'unit', 'notes'])
    comparison = []
    paginated_ids = {session['session_id'] for session in source_sessions if session['pagination_status'] == 'explicit_pagination'}
    for module in ('query', 'click', 'stop', 'common'):
        top_row = next((row for row in stats if row['view'] == 'module_top10_safe_replay' and row['module'] == module))
        strict_row = next((row for row in stats if row['view'] == 'no_pagination_strict' and row['module'] == module))
        comparison.append({'module': module, 'top10_sessions': top_row['sessions'], 'top10_records': top_row['records'], 'no_pagination_sessions': strict_row['sessions'], 'no_pagination_records': strict_row['records'], 'additional_sessions_in_top10': top_row['sessions'] - strict_row['sessions'], 'additional_records_in_top10': top_row['records'] - strict_row['records'], 'paginated_contributor_sessions': len({row['session_id'] for row in views['top'][module]} & paginated_ids), 'records_from_paginated_sessions': sum((row['session_id'] in paginated_ids for row in views['top'][module]))})
    write_csv(report_dir / 'top10_vs_no_pagination_comparison.csv', comparison, ['module', 'top10_sessions', 'top10_records', 'no_pagination_sessions', 'no_pagination_records', 'additional_sessions_in_top10', 'additional_records_in_top10', 'paginated_contributor_sessions', 'records_from_paginated_sessions'])
    write_jsonl(report_dir / 'excluded_records.jsonl', views['excluded'])
    schema, leakage = validation_reports(source_sessions, views, data_dir)
    write_json(report_dir / 'schema_validation_report.json', schema)
    write_json(report_dir / 'leakage_validation_report.json', leakage)
    for module in ('query', 'click', 'stop'):
        (report_dir / f'{module}_input_dependency_matrix.md').write_text(dependency_matrix(module), encoding='utf-8', newline='\n')
    (report_dir / 'dataset_processing_report.md').write_text(processing_report(source_sessions, stats, schema, views), encoding='utf-8', newline='\n')
    if not schema['passed'] or not leakage['passed']:
        raise RuntimeError(json.dumps({'schema': schema, 'leakage': leakage}, ensure_ascii=False, indent=2))
    input_paths = [v1.THUIR / name for name in ('search_logs.xml', 'topics.xml', 'query_satisfaction_annotation.tsv', 'task_satisfaction_annotation.tsv', 'relevance_annotation.tsv', 'usefulness_annotation.tsv', 'release_data.zip')] + [V1_BUILDER, PROJECT / 'data/schema.py', PROJECT / 'data/bridge.py', PROJECT / 'data/prompt_views.py', PROJECT / 'simulation/query/prompt_builder.py', PROJECT / 'simulation/support/legacy_click/prompt_builder.py', PROJECT / 'simulation/support/legacy_stop/prompt_builder.py', CODE_DIR / 'build_views.py', CODE_DIR / 'test_views.py', CODE_DIR / 'artifact_csv_validate.mjs']
    entries = []
    for path in input_paths:
        entries.append({'role': 'input_read_only' if path != CODE_DIR / 'build_views.py' and path != CODE_DIR / 'test_views.py' else 'code', 'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha256_file(path)})
    for root, role in ((data_dir, 'data_output'), (report_dir, 'report_output')):
        for path in sorted(root.iterdir()):
            if path.is_file() and path.name != 'sha256_manifest.json':
                entries.append({'role': role, 'path': f'{role}/{path.name}', 'bytes': path.stat().st_size, 'sha256': sha256_file(path)})
    write_json(report_dir / 'sha256_manifest.json', {'schema_version': 'SHA256_MANIFEST_v1', 'deterministic': True, 'self_hash_policy': 'manifest excludes itself', 'entries': entries})
    return {'data_dir': str(data_dir), 'report_dir': str(report_dir), 'stats': stats, 'schema': schema, 'leakage': leakage, 'page_events': len(page_rows), 'source_sessions': len(source_sessions), 'api_calls': 0, 'model_calls': 0, 'inference_runs': 0}

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--report-dir', type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    print(json.dumps(build(args.data_dir, args.report_dir), ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
