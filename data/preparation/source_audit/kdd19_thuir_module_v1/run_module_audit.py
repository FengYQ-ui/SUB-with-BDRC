from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import csv
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import unquote, urlsplit, urlunsplit
PROJECT = __import__('project_paths').ROOT
HISTORICAL = Path('D:\\State Transition simulation\\state transition test')
OUT = PROJECT / 'data/preparation/source_audit/kdd19_thuir_module_v1'
THUIR = HISTORICAL / 'data' / 'UsefulnessUserStudyData-master' / 'UsefulnessUserStudyData-master'
KDD_RAW = HISTORICAL / 'data' / 'KDD19_UserStudy'
USIM2 = HISTORICAL / 'references' / 'USimAgent2.0-master' / 'USimAgent2.0-master' / 'datasets' / 'KDD19' / 'standard_format.json'
USIM1 = HISTORICAL / 'references' / 'USimAgent-master' / 'data' / 'KDD19_data.json'
KDD_ARTIFACTS = PROJECT / 'data/preparation/kdd19_userstudy/artifacts'
KDD_STRICT = KDD_ARTIFACTS / 'processed' / 'kdd19_userstudy_strict_complete_4to10_v1.jsonl'
KDD_STRICT_MANIFEST = KDD_ARTIFACTS / 'manifests' / 'kdd19_userstudy_strict_complete_4to10_manifest_v1.json'
PRIOR_LINEAGE_AUDIT = PROJECT / 'outputs' / 'dataset_lineage_audit' / 'usefulness_vs_kdd19_v1'
DATASET_KDD = 'kdd19_userstudy_raw_module_audit_v1'
DATASET_THUIR = 'thuir_usefulness_official_v1'
SCHEMA = 'MODULE_LEVEL_DATASET_AUDIT_v1'
GENERATED_AT = datetime.now(timezone.utc).isoformat()

def norm_space(value: Any) -> str:
    return re.sub('\\s+', ' ', str(value or '').strip())

def norm_query(value: Any) -> str:
    return norm_space(value).casefold()

def norm_title(value: Any) -> str:
    return re.sub('\\s+', '', str(value or '')).casefold()

def norm_url(value: Any) -> str:
    text = str(value or '').strip()
    if not text:
        return ''
    try:
        parsed = urlsplit(text)
        host = (parsed.hostname or '').casefold()
        netloc = host
        if parsed.port and (not (parsed.scheme.casefold() == 'http' and parsed.port == 80 or (parsed.scheme.casefold() == 'https' and parsed.port == 443))):
            netloc += f':{parsed.port}'
        path = unquote(parsed.path or '/')
        if path != '/':
            path = path.rstrip('/')
        return urlunsplit((parsed.scheme.casefold(), netloc, path, parsed.query, ''))
    except (ValueError, UnicodeError):
        return text

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def stable_id(prefix: str, *parts: Any) -> str:
    raw = '\x00'.join((str(part) for part in parts)).encode('utf-8')
    return f'{prefix}_{hashlib.sha256(raw).hexdigest()[:20]}'

def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8', newline='\n')

def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')

def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

def read_csv(path: Path, delimiter: str=',') -> list[dict[str, str]]:
    with path.open('r', encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))

def parse_legacy_xml(path: Path) -> ET.Element:
    text = path.read_text(encoding='utf-8')
    text = text.replace("encoding='utf8'", "encoding='utf-8'", 1)
    return ET.fromstring(text)

def _official_result(node: ET.Element) -> dict[str, Any]:
    return {'rank': int(node.attrib.get('rank', '-1')), 'docno': norm_space(node.findtext('id')), 'url': norm_space(node.findtext('url')), 'title': norm_space(node.findtext('title')), 'snippet': norm_space(node.findtext('snippet'))}

def _official_click(node: ET.Element, click_position: int) -> dict[str, Any]:
    start = node.attrib.get('starttime')
    end = node.attrib.get('endtime')
    dwell = None
    try:
        dwell = float(end) - float(start)
    except (TypeError, ValueError):
        pass
    annotation = node.find('annotation')
    return {'click_position_within_interaction': click_position, 'rank': int(node.findtext('rank') or '-1'), 'docno': norm_space(node.findtext('docno')), 'starttime': start, 'endtime': end, 'dwell_seconds': dwell, 'xml_click_annotation': None if annotation is None else annotation.attrib.get('score')}

def parse_official() -> dict[str, Any]:
    topics_root = parse_legacy_xml(THUIR / 'topics.xml')
    topics = {topic.attrib['num']: {'task_id': topic.attrib['num'], 'description': norm_space(topic.findtext('desc')), 'initial_query': norm_space(topic.findtext('init_query'))} for topic in topics_root.findall('topic')}
    raw_tsv = {name: read_csv(THUIR / name, delimiter='\t') for name in ('query_satisfaction_annotation.tsv', 'task_satisfaction_annotation.tsv', 'relevance_annotation.tsv', 'usefulness_annotation.tsv')}
    query_sat = {(norm_space(row.get('userid')), norm_space(row.get('topic_num')), int(row['query_index'])): row.get('query_satisfaction_annotation') for row in raw_tsv['query_satisfaction_annotation.tsv']}
    task_sat = {(norm_space(row.get('userid')), norm_space(row.get('topic_num'))): row.get('task_satisfaction_annotation') for row in raw_tsv['task_satisfaction_annotation.tsv']}
    relevance = defaultdict(list)
    for row in raw_tsv['relevance_annotation.tsv']:
        relevance[norm_query(row.get('query')), norm_space(row.get('docno'))].append(row.get('relevance'))
    usefulness = {}
    for row in raw_tsv['usefulness_annotation.tsv']:
        usefulness[norm_space(row.get('userid')), norm_space(row.get('topic_num')), int(row['query_index']), int(row['click_index'])] = row.get('usefulness_annotation')
    sessions: list[dict[str, Any]] = []
    logs_root = parse_legacy_xml(THUIR / 'search_logs.xml')
    for session_node in logs_root.findall('session'):
        user_id = norm_space(session_node.attrib.get('userid'))
        source_session_num = norm_space(session_node.attrib.get('num'))
        topic_node = session_node.find('topic')
        task_id = norm_space(topic_node.attrib.get('num')) if topic_node is not None else ''
        session_id = stable_id('thuir_session', user_id, task_id, source_session_num)
        interactions: list[dict[str, Any]] = []
        for interaction_position, interaction_node in enumerate(session_node.findall('interaction'), 1):
            result_nodes = interaction_node.findall('./results/result')
            click_nodes = interaction_node.findall('./clicked/click')
            qsat_node = interaction_node.find('query_satisfaction')
            interactions.append({'interaction_position': interaction_position, 'interaction_num': interaction_node.attrib.get('num'), 'interaction_type': interaction_node.attrib.get('type'), 'page_id': interaction_node.attrib.get('page_id'), 'starttime': interaction_node.attrib.get('starttime'), 'query': norm_space(interaction_node.findtext('query')), 'results': [_official_result(node) for node in result_nodes], 'clicks': [_official_click(node, index) for index, node in enumerate(click_nodes)], 'xml_query_satisfaction': None if qsat_node is None else qsat_node.attrib.get('score')})
        query_turns: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None
        for interaction in interactions:
            if interaction['interaction_type'] == 'reformulate' or current is None:
                current = {'turn_position': len(query_turns) + 1, 'turn_id': stable_id('thuir_turn', session_id, interaction.get('interaction_num'), interaction.get('starttime')), 'query': interaction['query'], 'pages': [], 'source_interaction_nums': [], 'source_interaction_positions': []}
                query_turns.append(current)
            current['pages'].append(interaction)
            current['source_interaction_nums'].append(interaction.get('interaction_num'))
            current['source_interaction_positions'].append(interaction.get('interaction_position'))
        for query_index, turn in enumerate(query_turns):
            global_click_index = 0
            for page in turn['pages']:
                for result in page['results']:
                    result['evaluation_only'] = {'relevance': relevance.get((norm_query(turn['query']), result['docno']), [])}
                for click in page['clicks']:
                    click['query_click_index'] = global_click_index
                    click['evaluation_only'] = {'usefulness': usefulness.get((user_id, task_id, query_index, global_click_index))}
                    global_click_index += 1
            turn['evaluation_only'] = {'query_satisfaction': query_sat.get((user_id, task_id, query_index))}
            turn['pagination_status'] = 'explicit_pagination' if len(turn['pages']) > 1 else 'single_page'
        sessions.append({'dataset_id': DATASET_THUIR, 'session_id': session_id, 'source_session_num': source_session_num, 'participant_id': user_id, 'task_id': task_id, 'task': topics.get(task_id, {}), 'evaluation_only': {'task_satisfaction': task_sat.get((user_id, task_id))}, 'interactions': interactions, 'turns': query_turns, 'pagination_status': 'explicit_pagination' if any((turn['pagination_status'] == 'explicit_pagination' for turn in query_turns)) else 'single_page'})
    return {'topics': topics, 'sessions': sessions, 'annotations': raw_tsv}

def official_click_valid(turn: dict[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not turn['query']:
        reasons.append('query_missing')
    if not turn['pages']:
        reasons.append('serp_missing')
    for page in turn['pages']:
        results = page['results']
        if not results:
            reasons.append('serp_missing')
            continue
        by_doc = {result['docno']: result for result in results}
        by_rank = {result['rank']: result for result in results}
        if len(by_doc) != len(results) or len(by_rank) != len(results):
            reasons.append('serp_rank_or_doc_duplicate')
        for result in results:
            if not result['url'] or not result['title']:
                reasons.append('serp_required_field_missing')
        for click in page['clicks']:
            doc_match = by_doc.get(click['docno'])
            rank_match = by_rank.get(click['rank'])
            if doc_match is None or rank_match is None or doc_match is not rank_match:
                reasons.append('click_not_exactly_mapped_to_page_serp')
    return (not reasons, sorted(set(reasons)))

def official_prompt_result(result: dict[str, Any]) -> dict[str, Any]:
    """Return only source SERP fields that may be offered to a prompt."""
    return {'rank': result['rank'], 'docno': result['docno'], 'url': result['url'], 'title': result['title'], 'snippet': result['snippet']}

def lineage_policy(dataset_id: str, module: str) -> dict[str, Any]:
    return {'dataset_id': dataset_id, 'module': module, 'stored_serp_replay': module == 'click', 'generated_query_used_for_retrieval': False, 'prediction_written_to_history': False, 'observation': None, 'context_text_allowed': False, 'future_query_allowed': False, 'future_click_allowed': False, 'future_serp_allowed': False, 'evaluation_labels_allowed_in_model_input': False}

def build_official_outputs(official: dict[str, Any]) -> dict[str, Any]:
    source_adapter: list[dict[str, Any]] = []
    replay_adapter: list[dict[str, Any]] = []
    query_manifest: list[dict[str, Any]] = []
    click_manifest: list[dict[str, Any]] = []
    stop_manifest: list[dict[str, Any]] = []
    common_manifest: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    source_click_ok: dict[tuple[str, str], bool] = {}
    replay_click_ok: dict[tuple[str, str], bool] = {}
    source_common_sessions: set[str] = set()
    replay_common_sessions: set[str] = set()
    for session in official['sessions']:
        turns = session['turns']
        for turn in turns:
            ok, reasons = official_click_valid(turn)
            source_click_ok[session['session_id'], turn['turn_id']] = ok
            first_results = turn['pages'][0]['results'] if turn['pages'] else []
            replay_ok = ok and session['pagination_status'] == 'single_page' and (4 <= len(first_results) <= 10)
            replay_click_ok[session['session_id'], turn['turn_id']] = replay_ok
            if reasons:
                exclusions.append({'schema_version': SCHEMA, 'dataset_id': DATASET_THUIR, 'record_level': 'turn', 'session_id': session['session_id'], 'turn_id': turn['turn_id'], 'turn_position': turn['turn_position'], 'module': 'click', 'view': 'source_complete', 'reason_codes': reasons})
            if session['pagination_status'] != 'single_page':
                exclusions.append({'schema_version': SCHEMA, 'dataset_id': DATASET_THUIR, 'record_level': 'turn', 'session_id': session['session_id'], 'turn_id': turn['turn_id'], 'turn_position': turn['turn_position'], 'module': 'replay_compatible_no_pagination', 'view': 'replay_compatible_no_pagination', 'reason_codes': ['explicit_pagination_excluded_not_flattened']})
        if len(turns) >= 2 and all((source_click_ok[session['session_id'], turn['turn_id']] for turn in turns)):
            source_common_sessions.add(session['session_id'])
        if len(turns) >= 2 and session['pagination_status'] == 'single_page' and all((replay_click_ok[session['session_id'], turn['turn_id']] for turn in turns)):
            replay_common_sessions.add(session['session_id'])
    for session in official['sessions']:
        turns = session['turns']
        prior_queries: list[str] = []
        for index, turn in enumerate(turns):
            source_lineage = {'source_files': ['search_logs.xml', 'topics.xml'], 'source_session_num': session['source_session_num'], 'source_interaction_nums': turn['source_interaction_nums'], 'deterministic_transform': 'reformulate starts query turn; page interactions remain nested pages'}
            source_adapter.append({'schema_version': 'THUIR_USEFULNESS_SOURCE_COMPLETE_v1', 'dataset_id': DATASET_THUIR, 'view': 'source_complete', 'session_id': session['session_id'], 'turn_id': turn['turn_id'], 'turn_position': turn['turn_position'], 'task': session['task'], 'query': turn['query'], 'pages': turn['pages'], 'pagination_status': turn['pagination_status'], 'session_pagination_status': session['pagination_status'], 'evaluation_only': {**turn['evaluation_only'], **session['evaluation_only']}, 'observation': None, 'source_lineage': source_lineage, 'model_input_policy': lineage_policy(DATASET_THUIR, 'adapter')})
            if replay_click_ok[session['session_id'], turn['turn_id']]:
                page = turn['pages'][0]
                replay_adapter.append({'schema_version': 'THUIR_USEFULNESS_REPLAY_NO_PAGINATION_v1', 'dataset_id': DATASET_THUIR, 'view': 'replay_compatible_no_pagination', 'session_id': session['session_id'], 'turn_id': turn['turn_id'], 'turn_position': turn['turn_position'], 'task': session['task'], 'query': turn['query'], 'stored_serp': [official_prompt_result(result) for result in page['results']], 'evaluation_only': {'clicks': page['clicks'], **turn['evaluation_only'], **session['evaluation_only']}, 'pagination_status': 'single_page', 'observation': None, 'source_lineage': source_lineage, 'model_input_policy': lineage_policy(DATASET_THUIR, 'click')})
            if index > 0:
                views = ['source_complete']
                if session['pagination_status'] == 'single_page':
                    views.append('replay_compatible_no_pagination')
                query_manifest.append({'schema_version': SCHEMA, 'dataset_id': DATASET_THUIR, 'module': 'query', 'eligible_views': views, 'session_id': session['session_id'], 'turn_id': turn['turn_id'], 'turn_position': turn['turn_position'], 'pagination_status': session['pagination_status'], 'model_input': {'task': session['task'], 'prior_queries': list(prior_queries)}, 'evaluation_target': {'query': turn['query']}, 'input_available_fields': ['task.description', 'prior_queries'], 'observation': None, 'source_lineage': source_lineage, 'exclusion_policy': 'nonfirst real query; exact source order; pagination only allowed in source_complete', 'model_input_policy': lineage_policy(DATASET_THUIR, 'query')})
            if source_click_ok[session['session_id'], turn['turn_id']]:
                views = ['source_complete']
                if replay_click_ok[session['session_id'], turn['turn_id']]:
                    views.append('replay_compatible_no_pagination')
                source_clicks = [click for page in turn['pages'] for click in page['clicks']]
                click_manifest.append({'schema_version': SCHEMA, 'dataset_id': DATASET_THUIR, 'module': 'click', 'eligible_views': views, 'session_id': session['session_id'], 'turn_id': turn['turn_id'], 'turn_position': turn['turn_position'], 'pagination_status': turn['pagination_status'], 'model_input': {'task': session['task'], 'current_query': turn['query'], 'stored_pages': [{'page_id': page['page_id'], 'results': [official_prompt_result(result) for result in page['results']]} for page in turn['pages']]}, 'evaluation_target': {'clicks': source_clicks, 'labels_are_evaluation_only': True}, 'input_available_fields': ['task.description', 'current_query', 'stored_pages.page_id', 'stored_pages.results.rank', 'stored_pages.results.url', 'stored_pages.results.title', 'stored_pages.results.snippet'], 'observation': None, 'source_lineage': source_lineage, 'exclusion_policy': 'click docno and rank must resolve within its original page; pagination never flattened', 'model_input_policy': lineage_policy(DATASET_THUIR, 'click')})
            views = ['source_complete']
            if session['pagination_status'] == 'single_page':
                views.append('replay_compatible_no_pagination')
            stop_manifest.append({'schema_version': SCHEMA, 'dataset_id': DATASET_THUIR, 'module': 'stop', 'eligible_views': views, 'session_id': session['session_id'], 'turn_id': turn['turn_id'], 'turn_position': turn['turn_position'], 'pagination_status': session['pagination_status'], 'model_input': {'task': session['task'], 'prior_queries': list(prior_queries), 'current_query': turn['query']}, 'evaluation_target': {'observed_session_end': int(index == len(turns) - 1), 'not_task_satisfaction': True}, 'input_available_fields': ['task.description', 'prior_queries', 'current_query'], 'observation': None, 'source_lineage': source_lineage, 'exclusion_policy': 'XML session boundary; pagination only allowed in source_complete', 'model_input_policy': lineage_policy(DATASET_THUIR, 'stop')})
            if index > 0 and session['session_id'] in source_common_sessions:
                views = ['source_complete']
                if session['session_id'] in replay_common_sessions:
                    views.append('replay_compatible_no_pagination')
                common_manifest.append({'schema_version': SCHEMA, 'dataset_id': DATASET_THUIR, 'module': 'common_strict', 'eligible_views': views, 'session_id': session['session_id'], 'turn_id': turn['turn_id'], 'turn_position': turn['turn_position'], 'pagination_status': session['pagination_status'], 'input_available_fields': ['task.description', 'prior_queries', 'current_query', 'stored_pages.results'], 'source_lineage': source_lineage, 'exclusion_policy': 'whole session complete for Query target, Click mapping, Stop endpoint; paired nonfirst turns', 'observation': None})
            prior_queries.append(turn['query'])
    return {'source_adapter': source_adapter, 'replay_adapter': replay_adapter, 'query_manifest': query_manifest, 'click_manifest': click_manifest, 'stop_manifest': stop_manifest, 'common_manifest': common_manifest, 'exclusions': exclusions, 'source_common_sessions': source_common_sessions, 'replay_common_sessions': replay_common_sessions}

def load_kdd_pipeline() -> dict[str, Any]:
    sys.path.insert(0, str(PROJECT))
    from data.preparation.kdd19_userstudy.build_strict_complete import _build_projection_v2, _load_pipeline
    bundle = _load_pipeline(KDD_RAW)
    projection, exclusions = _build_projection_v2(bundle)
    bundle['v2_projection'] = projection
    bundle['v2_exclusions'] = exclusions
    return bundle

def kdd_click_state(bundle: dict[str, Any]) -> tuple[dict[tuple[str, str], list[dict[str, Any]]], set[str]]:
    by_turn: defaultdict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    unresolved_sessions: set[str] = set()
    for mapping in bundle['click_mappings']:
        turn_id = mapping.get('derived_turn_id')
        if turn_id:
            by_turn[mapping['derived_session_id'], turn_id].append(mapping)
        else:
            unresolved_sessions.add(mapping['derived_session_id'])
    return (dict(by_turn), unresolved_sessions)

def kdd_click_turn_eligible(sid: str, turn: dict[str, Any], bundle: dict[str, Any], click_by_turn: dict[tuple[str, str], list[dict[str, Any]]], unresolved_sessions: set[str]) -> tuple[bool, list[str], list[int], list[dict[str, Any]]]:
    reasons: list[str] = []
    if turn.get('query_origin') != 'user_submitted' or turn.get('turn_mapping_ambiguous'):
        reasons.append('current_query_not_uniquely_resolved')
    instance_id = turn.get('serp_instance_id')
    instance = bundle['instance_by_id'].get(instance_id)
    if instance is None or turn.get('serp_assignment_ambiguous'):
        reasons.append('serp_not_uniquely_associated')
    elif not turn.get('serp_rank_valid'):
        reasons.append('serp_rank_invalid')
    else:
        shown = instance['results'][:10]
        if len(shown) < 4:
            reasons.append('serp_under_4_results')
        if any((not norm_space(row.get('url')) or not norm_space(row.get('title')) for row in shown)):
            reasons.append('serp_required_field_missing')
    if sid in unresolved_sessions:
        reasons.append('session_has_click_without_unique_turn_assignment')
    mappings = click_by_turn.get((sid, turn['derived_turn_id']), [])
    for mapping in mappings:
        if not mapping.get('mapped_unique'):
            reasons.append('click_not_uniquely_mapped')
        if mapping.get('outside_top10') or (mapping.get('mapped_rank_one_based') is not None and int(mapping['mapped_rank_one_based']) > 10):
            reasons.append('clicked_result_outside_top10')
    clicked_ranks = sorted({int(mapping['mapped_rank_one_based']) for mapping in mappings if mapping.get('mapped_unique') and mapping.get('mapped_rank_one_based') is not None and (int(mapping['mapped_rank_one_based']) <= 10)})
    stored_serp = []
    if instance is not None:
        stored_serp = [{'rank': int(result['canonical_rank_candidate_one_based']), 'source_result_id': result['source_result_id'], 'url': result['url'], 'title': result['title'], 'snippet': result['snippet']} for result in instance['results'][:10]]
    return (not reasons, sorted(set(reasons)), clicked_ranks, stored_serp)

def build_kdd_outputs(bundle: dict[str, Any]) -> dict[str, Any]:
    comparisons = {row['derived_session_id']: row for row in bundle['comparisons']}
    endpoints = bundle['endpoints']
    pagination = set(bundle['pagination'])
    click_by_turn, unresolved_click_sessions = kdd_click_state(bundle)
    strict_ids: set[str] = set()
    with KDD_STRICT.open('r', encoding='utf-8') as stream:
        for line in stream:
            strict_ids.add(json.loads(line)['session_id'])
    query_manifest: list[dict[str, Any]] = []
    click_manifest: list[dict[str, Any]] = []
    stop_manifest: list[dict[str, Any]] = []
    common_manifest: list[dict[str, Any]] = []
    excluded_records: list[dict[str, Any]] = []
    criteria_by_turn: dict[tuple[str, str], dict[str, Any]] = {}
    session_flags: dict[str, dict[str, Any]] = {}
    for sid, all_turns in bundle['turns_by_session'].items():
        turns = [turn for turn in all_turns if turn.get('query_origin') == 'user_submitted']
        turns.sort(key=lambda row: row['turn_position'])
        comparison = comparisons[sid]
        endpoint = endpoints[sid]
        query_session_safe = len(turns) >= 2 and bool(comparison['sequence_exact_match']) and all((not turn.get('turn_mapping_ambiguous') for turn in turns)) and all((norm_space(turn.get('task_scenario')) for turn in turns))
        stop_session_safe = bool(comparison['sequence_exact_match']) and all((not turn.get('turn_mapping_ambiguous') for turn in turns)) and (endpoint['endpoint_classification'] in {'explicit_confirmed', 'strongly_inferred_completed'}) and bool(turns)
        turn_click_flags: list[bool] = []
        for turn in turns:
            click_ok, click_reasons, clicked_ranks, stored_serp = kdd_click_turn_eligible(sid, turn, bundle, click_by_turn, unresolved_click_sessions)
            criteria_by_turn[sid, turn['derived_turn_id']] = {'click_ok_source': click_ok, 'click_reasons': click_reasons, 'clicked_ranks': clicked_ranks, 'stored_serp': stored_serp}
            turn_click_flags.append(click_ok)
        common_session = query_session_safe and stop_session_safe and (sid not in pagination) and all(turn_click_flags)
        session_flags[sid] = {'query_session_safe': query_session_safe, 'stop_session_safe': stop_session_safe, 'common_session': common_session, 'pagination': sid in pagination, 'in_current_strict': sid in strict_ids}
        prior_queries: list[str] = []
        for index, turn in enumerate(turns):
            turn_id = turn['derived_turn_id']
            lineage = {'source_files': ['anno_log.csv', 'anno_querysatisfaction.csv', 'anno_task.csv'], 'source_record_ids': turn.get('source_record_ids', []), 'query_satisfaction_source_refs': turn.get('query_satisfaction_source_refs', []), 'serp_instance_id': turn.get('serp_instance_id'), 'deterministic_adapter': 'existing kdd19_userstudy resolution pipeline; this audit does not modify it'}
            if query_session_safe and index > 0 and (sid not in pagination):
                query_manifest.append({'schema_version': SCHEMA, 'dataset_id': DATASET_KDD, 'module': 'query', 'session_id': sid, 'turn_id': turn_id, 'turn_position': turn['turn_position'], 'source_lineage': lineage, 'exclusion_policy': 'at least two real queries; exact full order; safe prefix; no pagination', 'pagination_status': 'none', 'input_available_fields': ['task.scenario', 'task.question', 'prior_queries'], 'model_input': {'task': {'scenario': turn['task_scenario'], 'question': turn['task_question']}, 'prior_queries': list(prior_queries)}, 'evaluation_target': {'query': turn['query']}, 'observation': None, 'model_input_policy': lineage_policy(DATASET_KDD, 'query')})
            state = criteria_by_turn[sid, turn_id]
            if state['click_ok_source'] and sid not in pagination:
                click_manifest.append({'schema_version': SCHEMA, 'dataset_id': DATASET_KDD, 'module': 'click', 'session_id': sid, 'turn_id': turn_id, 'turn_position': turn['turn_position'], 'source_lineage': {**lineage, 'source_files': lineage['source_files'] + ['anno_searchresult.csv'], 'click_source_record_ids': [{'table': 'anno_log.csv', 'source_row_number': mapping['click_source_row_number'], 'source_id': mapping['click_source_id']} for mapping in click_by_turn.get((sid, turn_id), [])]}, 'exclusion_policy': 'real current query; unique stored SERP; every observed click exact and within top10; no pagination', 'pagination_status': 'none', 'input_available_fields': ['task.scenario', 'current_query', 'stored_serp.rank', 'stored_serp.url', 'stored_serp.title', 'stored_serp.snippet'], 'model_input': {'task': {'scenario': turn['task_scenario']}, 'current_query': turn['query'], 'stored_serp': state['stored_serp']}, 'evaluation_target': {'clicked_ranks': state['clicked_ranks'], 'labels_are_evaluation_only': True}, 'observation': None, 'model_input_policy': lineage_policy(DATASET_KDD, 'click')})
            if stop_session_safe and sid not in pagination:
                stop_manifest.append({'schema_version': SCHEMA, 'dataset_id': DATASET_KDD, 'module': 'stop', 'session_id': sid, 'turn_id': turn_id, 'turn_position': turn['turn_position'], 'source_lineage': {**lineage, 'source_files': lineage['source_files'] + ['anno_sessionannotation.csv', 'anno_questionnaireanswer.csv'], 'endpoint_evidence_codes': endpoint['evidence_codes']}, 'exclusion_policy': 'complete query time order; reliable observed session endpoint; no pagination', 'pagination_status': 'none', 'input_available_fields': ['task.scenario', 'task.question', 'prior_queries', 'current_query'], 'model_input': {'task': {'scenario': turn['task_scenario'], 'question': turn['task_question']}, 'prior_queries': list(prior_queries), 'current_query': turn['query']}, 'evaluation_target': {'observed_session_end': int(index == len(turns) - 1), 'not_task_satisfaction': True}, 'observation': None, 'model_input_policy': lineage_policy(DATASET_KDD, 'stop')})
            if common_session and index > 0:
                common_manifest.append({'schema_version': SCHEMA, 'dataset_id': DATASET_KDD, 'module': 'common_strict', 'session_id': sid, 'turn_id': turn_id, 'turn_position': turn['turn_position'], 'source_lineage': lineage, 'exclusion_policy': 'whole session satisfies Query, Click, Stop; paired nonfirst query targets', 'pagination_status': 'none', 'input_available_fields': ['task.scenario', 'prior_queries', 'current_query', 'stored_serp'], 'observation': None, 'in_current_47_session_baseline': sid in strict_ids})
            turn_reasons: list[str] = []
            if len(turns) < 2:
                turn_reasons.append('fewer_than_2_candidate_turns')
            if not comparison['sequence_exact_match']:
                turn_reasons.append('query_sequence_incomplete')
            if turn.get('turn_mapping_ambiguous'):
                turn_reasons.append('turn_boundary_unresolved')
            turn_reasons.extend(state['click_reasons'])
            if sid in pagination:
                turn_reasons.append('pagination_detected_excluded_not_flattened')
            if endpoint['endpoint_classification'] not in {'explicit_confirmed', 'strongly_inferred_completed'}:
                turn_reasons.append('endpoint_uncertain_or_conflicting')
            if turn_reasons:
                excluded_records.append({'schema_version': SCHEMA, 'dataset_id': DATASET_KDD, 'record_level': 'turn', 'session_id': sid, 'turn_id': turn_id, 'turn_position': turn['turn_position'], 'module': 'candidate_turn', 'reason_codes': sorted(set(turn_reasons))})
            prior_queries.append(turn['query'])
    for row in bundle['v2_exclusions']:
        excluded_records.append({'schema_version': SCHEMA, 'dataset_id': DATASET_KDD, 'record_level': 'session', 'session_id': row['derived_session_id'], 'turn_id': None, 'turn_position': None, 'module': 'current_strict_whole_session', 'reason_codes': row['exclusion_reason_codes']})
    return {'query_manifest': query_manifest, 'click_manifest': click_manifest, 'stop_manifest': stop_manifest, 'common_manifest': common_manifest, 'excluded_records': excluded_records, 'criteria_by_turn': criteria_by_turn, 'session_flags': session_flags, 'strict_ids': strict_ids}

def attrition_rows(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    reasons = {sid: set(values) for sid, values in bundle['v1_reasons'].items()}
    for sid in bundle['turns_by_session']:
        reasons.setdefault(sid, set())
    for sid in bundle['pagination']:
        reasons[sid].add('pagination_detected')
    stages = [('raw_sessions', set()), ('at_least_two_valid_queries', {'fewer_than_2_candidate_turns'}), ('task_successfully_linked', set()), ('query_order_complete', {'query_sequence_incomplete', 'turn_boundary_unresolved'}), ('serp_uniquely_linked', {'turn_serp_not_unique', 'serp_variant_not_unique'}), ('clicks_mappable', {'click_not_uniquely_mapped', 'click_turn_assignment_not_unique', 'clicked_result_outside_top10'}), ('serp_length_4_to_10_after_top10', {'serp_under_4_results'}), ('no_pagination_and_history_prefix_safe', {'pagination_detected'}), ('complete_session_strict_retained', {'endpoint_uncertain_or_conflicting'})]
    active = set(bundle['turns_by_session'])
    previous_sessions = len(active)
    previous_turns = sum((sum((turn.get('query_origin') == 'user_submitted' for turn in turns)) for turns in bundle['turns_by_session'].values()))
    previous_targets = sum((max(0, sum((turn.get('query_origin') == 'user_submitted' for turn in turns)) - 1) for turns in bundle['turns_by_session'].values()))
    rows: list[dict[str, Any]] = []
    for index, (stage, stage_reasons) in enumerate(stages, 1):
        if stage_reasons:
            active = {sid for sid in active if not reasons.get(sid, set()) & stage_reasons}
        session_count = len(active)
        turn_count = sum((sum((turn.get('query_origin') == 'user_submitted' for turn in bundle['turns_by_session'][sid])) for sid in active))
        target_count = sum((max(0, sum((turn.get('query_origin') == 'user_submitted' for turn in bundle['turns_by_session'][sid])) - 1) for sid in active))
        rows.append({'stage_order': index, 'stage': stage, 'remaining_sessions': session_count, 'sessions_lost_from_previous': previous_sessions - session_count, 'remaining_turns': turn_count, 'turns_lost_from_previous': previous_turns - turn_count, 'remaining_nonfirst_query_targets': target_count, 'targets_lost_from_previous': previous_targets - target_count, 'new_exclusion_reasons': '|'.join(sorted(stage_reasons)), 'turn_basis': 'QUERY_REFORM.NEW_QUERY log-event candidates', 'notes': 'SERP >10 is deterministically truncated only when no pagination; pagination is excluded, never flattened'})
        previous_sessions, previous_turns, previous_targets = (session_count, turn_count, target_count)
    return rows

def parse_usim_sessions() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw2 = json.loads(USIM2.read_text(encoding='utf-8'))
    usim2: list[dict[str, Any]] = []
    for user in raw2:
        for candidate_task_id, task in user.get('task', {}).items():
            turns = task.get('content', [])
            usim2.append({'participant_id': str(user.get('user_id')), 'candidate_task_id': str(candidate_task_id), 'queries': tuple((norm_query(turn.get('query')) for turn in turns)), 'turns': turns, 'source': 'USimAgent2_standard_format'})
    raw1 = json.loads(USIM1.read_text(encoding='utf-8'))
    usim1: list[dict[str, Any]] = []
    for participant_id, tasks in raw1.items():
        for candidate_task_id, turns in tasks.items():
            usim1.append({'participant_id': str(participant_id), 'candidate_task_id': str(candidate_task_id), 'queries': tuple((norm_query(turn.get('query')) for turn in turns)), 'turns': turns, 'source': 'USimAgent_KDD19_data'})
    return (usim1, usim2)

def candidate_recovery(bundle: dict[str, Any], strict_ids: set[str]) -> tuple[list[dict[str, Any]], dict[str, Any], set[str]]:
    usim1, usim2 = parse_usim_sessions()
    key1 = {(row['participant_id'], row['queries']): row for row in usim1}
    key2 = {(row['participant_id'], row['queries']): row for row in usim2}
    union_keys = sorted(set(key1) | set(key2), key=lambda item: (item[0], item[1]))
    raw_sequences: defaultdict[tuple[str, tuple[str, ...]], list[str]] = defaultdict(list)
    raw_queries_by_participant: defaultdict[str, set[str]] = defaultdict(set)
    for sid, turns in bundle['turns_by_session'].items():
        user_turns = [turn for turn in turns if turn.get('query_origin') == 'user_submitted']
        if user_turns:
            participant = user_turns[0]['source_student_id']
            task_id = user_turns[0]['source_task_id']
        else:
            endpoint = bundle['endpoints'][sid]
            participant = endpoint['source_student_id']
            task_id = endpoint['source_task_id']
        sequence = tuple((norm_query(turn['query']) for turn in user_turns))
        raw_sequences[participant, sequence].append(task_id)
        raw_queries_by_participant[participant].update(sequence)
    task_votes: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for row in usim2:
        raw_tasks = raw_sequences.get((row['participant_id'], row['queries']), [])
        if len(raw_tasks) == 1:
            task_votes[row['candidate_task_id']][raw_tasks[0]] += 1
    dominant_task_map = {candidate: votes.most_common(1)[0][0] for candidate, votes in task_votes.items()}
    click_by_turn, unresolved_sessions = kdd_click_state(bundle)
    comparisons = {row['derived_session_id']: row for row in bundle['comparisons']}
    recoverable_ids: set[str] = set()
    rows: list[dict[str, Any]] = []
    for participant_id, sequence in union_keys:
        candidate = key2.get((participant_id, sequence)) or key1[participant_id, sequence]
        in_usim1 = (participant_id, sequence) in key1
        in_usim2 = (participant_id, sequence) in key2
        raw_tasks = raw_sequences.get((participant_id, sequence), [])
        raw_task_id = raw_tasks[0] if len(raw_tasks) == 1 else None
        sid = stable_id('kdd19_session', participant_id, raw_task_id) if raw_task_id is not None else None
        task_consistent = raw_task_id is not None and dominant_task_map.get(candidate['candidate_task_id']) == raw_task_id
        sequence_complete = bool(sid and sid in comparisons and comparisons[sid]['sequence_exact_match'])
        serp_verified_turns = 0
        click_verified_turns = 0
        serp_all = bool(sid and task_consistent and sequence_complete)
        click_all = serp_all
        evidence_notes: list[str] = []
        if serp_all and sid is not None:
            raw_turns = [turn for turn in bundle['turns_by_session'][sid] if turn.get('query_origin') == 'user_submitted']
            for position, candidate_turn in enumerate(candidate['turns']):
                raw_turn = raw_turns[position]
                instance = bundle['instance_by_id'].get(raw_turn.get('serp_instance_id'))
                candidate_results = candidate_turn.get('results', candidate_turn.get('SERP', []))
                turn_serp_ok = bool(instance and (not raw_turn.get('serp_assignment_ambiguous')) and (len(candidate_results) <= len(instance['results'])))
                if turn_serp_ok:
                    for result_position, candidate_result in enumerate(candidate_results):
                        source_result = instance['results'][result_position]
                        if norm_title(candidate_result.get('title')) != norm_title(source_result.get('title')):
                            turn_serp_ok = False
                            break
                        if candidate_result.get('url') and norm_url(candidate_result.get('url')) != norm_url(source_result.get('url')):
                            turn_serp_ok = False
                            break
                serp_verified_turns += int(turn_serp_ok)
                serp_all = serp_all and turn_serp_ok
                mappings = click_by_turn.get((sid, raw_turn['derived_turn_id']), [])
                candidate_clicked = {index + 1 for index, result in enumerate(candidate_results) if bool(result.get('clicked', result.get('click', 0)))}
                raw_clicked = {int(mapping['mapped_rank_one_based']) for mapping in mappings if mapping.get('mapped_unique') and mapping.get('mapped_rank_one_based') is not None}
                turn_click_ok = sid not in unresolved_sessions and all((mapping.get('mapped_unique') and (not mapping.get('outside_top10')) and (mapping.get('mapping_status') == 'exact_unique') for mapping in mappings)) and (candidate_clicked == raw_clicked)
                click_verified_turns += int(turn_click_ok)
                click_all = click_all and turn_click_ok
        else:
            if raw_task_id is None:
                evidence_notes.append('no_unique_participant_plus_full_query_sequence_match')
            if raw_task_id is not None and (not task_consistent):
                evidence_notes.append('candidate_task_mapping_conflicts_with_global_mapping')
            if sid and (not sequence_complete):
                evidence_notes.append('raw_log_and_query_satisfaction_sequence_not_exact')
        strong_verified = bool(serp_all and click_all)
        if sid in strict_ids:
            classification = 'already_in_strict'
        elif strong_verified:
            classification = 'verified_recoverable'
            recoverable_ids.add(sid)
        elif raw_task_id is None or not task_consistent:
            queries_seen = sum((query in raw_queries_by_participant[participant_id] for query in sequence))
            classification = 'weak_query_key_only' if queries_seen else 'source_unverifiable'
        elif not serp_all:
            classification = 'serp_ambiguous'
        elif not click_all:
            classification = 'click_unverifiable'
        else:
            classification = 'source_unverifiable'
        duplicate = in_usim1 and in_usim2
        tags = [classification]
        if duplicate:
            tags.append('duplicate')
        rows.append({'candidate_union_id': stable_id('candidate_session', participant_id, *sequence), 'participant_id': participant_id, 'usimagent_task_id': key1.get((participant_id, sequence), {}).get('candidate_task_id', ''), 'usimagent2_task_id': key2.get((participant_id, sequence), {}).get('candidate_task_id', ''), 'verified_raw_task_id': raw_task_id or '', 'derived_raw_session_id': sid or '', 'query_count': len(sequence), 'in_usimagent': in_usim1, 'in_usimagent2': in_usim2, 'cross_file_duplicate': duplicate, 'in_current_strict_47': bool(sid in strict_ids), 'participant_verified': participant_id in raw_queries_by_participant, 'task_mapping_verified': task_consistent, 'full_query_sequence_verified': sequence_complete, 'serp_verified_turns': serp_verified_turns, 'click_verified_turns': click_verified_turns, 'all_turn_serp_verified': serp_all, 'all_turn_click_verified': click_all, 'strong_session_verified': strong_verified, 'primary_classification': classification, 'classification_tags': '|'.join(tags), 'evidence_notes': '|'.join(evidence_notes), 'observation_policy': 'USimAgent observations=model_generated; USimAgent2 observations=absent; all removed or null'})
    summary = {'usimagent_sessions': len(key1), 'usimagent2_sessions': len(key2), 'union_sessions': len(union_keys), 'intersection_sessions': len(set(key1) & set(key2)), 'usimagent_only_sessions': len(set(key1) - set(key2)), 'usimagent2_only_sessions': len(set(key2) - set(key1)), 'current_strict_overlap_union': sum((row['in_current_strict_47'] for row in rows)), 'primary_classification_counts': dict(sorted(Counter((row['primary_classification'] for row in rows)).items())), 'duplicate_tag_count': sum((row['cross_file_duplicate'] for row in rows)), 'verified_recoverable_sessions': len(recoverable_ids), 'dominant_usimagent2_task_to_raw_task': dominant_task_map}
    return (rows, summary, recoverable_ids)

def counts_for_manifest(rows: list[dict[str, Any]], view: str | None=None) -> dict[str, int]:
    selected = rows
    if view is not None:
        selected = [row for row in rows if view in row.get('eligible_views', [])]
    return {'sessions': len({row['session_id'] for row in selected}), 'turns': len(selected), 'targets': len(selected)}

def reason_count_rows(exclusions: list[dict[str, Any]], level: str) -> list[dict[str, Any]]:
    counter: Counter[tuple[str, str]] = Counter()
    for row in exclusions:
        if row['record_level'] != level:
            continue
        for reason in row['reason_codes']:
            counter[row['dataset_id'], reason] += 1
    return [{'dataset_id': dataset_id, 'record_level': level, 'reason_code': reason, 'excluded_record_count': count} for (dataset_id, reason), count in sorted(counter.items())]

def build_statistics(official: dict[str, Any], official_out: dict[str, Any], bundle: dict[str, Any], kdd_out: dict[str, Any], recovery_summary: dict[str, Any], recoverable_ids: set[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(dataset: str, view: str, module: str, counts: dict[str, int], notes: str) -> None:
        rows.append({'dataset_id': dataset, 'view': view, 'module': module, 'sessions': counts['sessions'], 'turns': counts['turns'], 'targets': counts['targets'], 'notes': notes})
    for module, manifest in (('query', official_out['query_manifest']), ('click', official_out['click_manifest']), ('stop', official_out['stop_manifest']), ('common_strict', official_out['common_manifest'])):
        add(DATASET_THUIR, 'source_complete', module, counts_for_manifest(manifest, 'source_complete'), 'pagination preserved as nested page interactions')
        add(DATASET_THUIR, 'replay_compatible_no_pagination', module, counts_for_manifest(manifest, 'replay_compatible_no_pagination'), 'sessions with any explicit pagination excluded, never flattened')
    for module, manifest in (('query', kdd_out['query_manifest']), ('click', kdd_out['click_manifest']), ('stop', kdd_out['stop_manifest']), ('common_strict', kdd_out['common_manifest'])):
        add(DATASET_KDD, 'replay_compatible_no_pagination', module, counts_for_manifest(manifest), 'module-specific deterministic eligibility; not a replacement for the current formal input')
        selected_sessions = {row['session_id'] for row in manifest}
        rows.append({'dataset_id': DATASET_KDD, 'view': 'verified_recoverable_subset', 'module': module, 'sessions': len(selected_sessions & recoverable_ids), 'turns': sum((row['session_id'] in recoverable_ids for row in manifest)), 'targets': sum((row['session_id'] in recoverable_ids for row in manifest)), 'notes': 'intersection with strongly verified USim candidate sessions outside current strict 47'})
    add(DATASET_KDD, 'current_formal_baseline', 'strict_complete_all_turns', {'sessions': 47, 'turns': 146, 'targets': 99}, '47-session frozen baseline; 99 is the nonfirst Query target count')
    rows.extend([{'dataset_id': 'usimagent_candidates', 'view': 'candidate_index_only', 'module': 'session_union', 'sessions': recovery_summary['union_sessions'], 'turns': '', 'targets': '', 'notes': 'candidate material only; not raw fact'}, {'dataset_id': 'usimagent_candidates', 'view': 'candidate_index_only', 'module': 'verified_recoverable', 'sessions': recovery_summary['verified_recoverable_sessions'], 'turns': '', 'targets': '', 'notes': 'strong participant/task/order/SERP/Click validation; still not auto-merged'}])
    return rows

def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    lines = ['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(('---' for _ in columns)) + ' |']
    for row in rows:
        lines.append('| ' + ' | '.join((str(row.get(column, '')).replace('|', '\\|') for column in columns)) + ' |')
    return '\n'.join(lines)

def write_reports(attrition: list[dict[str, Any]], statistics: list[dict[str, Any]], recovery_summary: dict[str, Any], bundle: dict[str, Any], kdd_out: dict[str, Any], official: dict[str, Any]) -> None:
    attrition_view = [{'stage': row['stage'], 'sessions': row['remaining_sessions'], 'lost': row['sessions_lost_from_previous'], 'turns': row['remaining_turns'], 'targets': row['remaining_nonfirst_query_targets']} for row in attrition]
    stats_view = [row for row in statistics if row['dataset_id'] in {DATASET_KDD, DATASET_THUIR} and row['view'] in {'replay_compatible_no_pagination', 'current_formal_baseline'}]
    strict_ids = kdd_out['strict_ids']
    partial_common_sessions = {row['session_id'] for row in kdd_out['click_manifest']} & {row['session_id'] for row in kdd_out['stop_manifest']}
    whole_session_amplification = len(partial_common_sessions - strict_ids)
    report = f"# Dataset lineage and module-level eligibility audit\n\nGenerated: `{GENERATED_AT}`\n\n## Decision\n\n- The official release is isolated as `{DATASET_THUIR}`. It is not concatenated with KDD19 and is not described as extra KDD19 sessions.\n- `USimAgent` and `USimAgent2` files are candidate indexes only. Their observation/thought fields never enter any model-input schema.\n- The current 47-session strict file remains the verified frozen baseline and is not overwritten.\n- No model, LLM API, live search, generated-query retrieval, Query/Click/Stop inference, split construction, commit, or push was performed.\n\n## Source identity and isolation\n\n- Official repository: `https://github.com/THUIR/UsefulnessUserStudyData`, commit `31bb426e28d51ba2208e2077fbc4db2f50c41fa2` (the previously pinned one-commit release). All seven files in the user-supplied official directory are byte-identical to the canonical Git/release ZIP bytes recorded in the prior repository manifest.\n- Raw KDD19: `{KDD_RAW}`. All eight meaningful raw-table hashes match the protected hashes in the existing strict manifest.\n- Frozen strict baseline: `{KDD_STRICT}`, SHA-256 `27363a9114849b3569aa05c9d1c188ddc663d6b6882c3f948b4421d8f0a7a407`.\n- USimAgent candidate files are separately hashed and never used as authority over a contradictory raw record.\n- Existing KDD evidence read in place includes `build_strict_complete.py` and its turn/SERP/Click/endpoint helpers, the strict and source-inventory manifests, projection v2, pagination audit, selection-bias audit/report, and leakage audit. These files remain read-only and are listed in `sha256_manifest.json`.\n\n## KDD19 450 to 47 attrition\n\n{markdown_table(attrition_view, ['stage', 'sessions', 'lost', 'turns', 'targets'])}\n\nThe stage counts use confirmed `QUERY_REFORM.NEW_QUERY` log-event turns (1,587), while the raw query-satisfaction table contains 1,548 rows. The final 47 sessions contain 146 turns and 99 nonfirst Query targets. The old whole-session rule amplifies local failures: {whole_session_amplification} non-strict sessions still contain at least one independently usable Click turn and also have a reliable Stop session under the conservative no-pagination policy. Therefore the reduction is a combination of genuine source-linkage ambiguity and the previous “one failed turn removes the whole session” strategy, not a single cause.\n\n## Candidate recovery\n\n- USimAgent sessions: {recovery_summary['usimagent_sessions']}\n- USimAgent2 sessions: {recovery_summary['usimagent2_sessions']}\n- union / intersection: {recovery_summary['union_sessions']} / {recovery_summary['intersection_sessions']}\n- union overlap with current strict: {recovery_summary['current_strict_overlap_union']}\n- cross-file duplicate tag: {recovery_summary['duplicate_tag_count']}\n- strongly verified, outside strict (`verified_recoverable`): {recovery_summary['verified_recoverable_sessions']}\n- classification counts: `{json.dumps(recovery_summary['primary_classification_counts'], ensure_ascii=False, sort_keys=True)}`\n\n`verified_recoverable` requires participant identity, globally consistent task mapping, exact full Query order in both log and query-satisfaction sources, ordered SERP title/rank agreement plus available URL agreement, and an exact Click-rank set with no unmapped event. Matching Query text or sequence alone is never sufficient. These sessions are reported but not merged into the formal input.\n\n## Final module scales\n\n{markdown_table(stats_view, ['dataset_id', 'view', 'module', 'sessions', 'turns', 'targets'])}\n\nQuery manifests contain only nonfirst real Query targets. Click and Stop manifests contain eligible current turns. Common strict manifests contain nonfirst paired targets from sessions whose entire sequence satisfies all three modules.\n\n## Observation and label policy\n\n- THUIR official release: no observation field exists; emitted value is `null`.\n- Raw KDD19 tables: no verified turn-level observation field exists; emitted value is `null`.\n- USimAgent `KDD19_data.json`: 965 result observations are classified `model_generated` based on the prior provenance audit and the USimAgent definition `o_t = LLM(Prompt_o(T,C_t))`.\n- USimAgent2 `standard_format.json`: observation is absent; 810 `thought` values are source-unverified relative to the raw tables and are excluded from inputs.\n- relevance, usefulness, query satisfaction, and task satisfaction are retained only under `evaluation_only` in the official adapter.\n\n## Remaining unresolved associations\n\n- Raw KDD19 has 613 turn candidates with SERP-variant ambiguity, 53 without a SERP query match, and only 921/1,587 unique turn-to-SERP joins in the existing audit.\n- Raw KDD19 has 1,432 Click events with ambiguous SERP assignment, 112 with ambiguous turn assignment, 81 unmappable URLs, and 14 clicks outside top 10.\n- 61 KDD19 sessions and {sum((session['pagination_status'] == 'explicit_pagination' for session in official['sessions']))} official sessions contain explicit pagination. KDD19 page-level SERPs are not reconstructed; those sessions are excluded from conservative replay views. Official pagination is preserved in the source-complete nested-page adapter.\n- The public THUIR release has no explicit license file in the audited directory; public availability is not treated as a license grant.\n"
    (OUT / 'dataset_lineage_report.md').write_text(report, encoding='utf-8', newline='\n')
    pagination_report = f"# Pagination policy report\n\n## KDD19\n\n- Explicit pagination sessions: {len(bundle['pagination'])}.\n- Evidence includes `GOTO_PAGE`, Click payload page > 1, and other explicit page > 1 payloads.\n- The existing raw adapter has not reconstructed page-level SERPs. Therefore every such session is excluded from the new conservative replay-compatible manifests.\n- `GOTO_PAGE` is not a Query turn. SERP length > 10 alone is not pagination. Non-paginated SERPs may be deterministically limited to original ranks 1–10.\n\n## THUIR Usefulness\n\n- Explicit pagination sessions: {sum((session['pagination_status'] == 'explicit_pagination' for session in official['sessions']))}.\n- Source-complete records preserve every `interaction`, page ID, page-local SERP, page-local Click sequence, and source interaction number.\n- `replay_compatible_no_pagination` excludes the whole session when any page interaction exists. No page event is silently deleted, flattened, or represented as an ordinary single-page SERP.\n"
    (OUT / 'pagination_policy_report.md').write_text(pagination_report, encoding='utf-8', newline='\n')

def validate_outputs(expected_files: list[str]) -> dict[str, Any]:
    prior_official_manifest = json.loads((PRIOR_LINEAGE_AUDIT / 'official_repository_manifest.json').read_text(encoding='utf-8'))
    official_expected = {row['name']: row['canonical_git_bytes_sha256'] for row in prior_official_manifest['files']}
    strict_manifest = json.loads(KDD_STRICT_MANIFEST.read_text(encoding='utf-8'))
    raw_expected = strict_manifest['protected_hashes_after']['raw_source']
    source_integrity = {'official_files_match_pinned_commit_canonical_bytes': all((sha256_file(THUIR / name) == expected for name, expected in official_expected.items())), 'kdd_raw_tables_match_existing_protected_hashes': all((name == '.DS_Store' or sha256_file(KDD_RAW / name) == expected for name, expected in raw_expected.items())), 'current_strict_matches_existing_manifest': sha256_file(KDD_STRICT) == strict_manifest['outputs']['processed/kdd19_userstudy_strict_complete_4to10_v1.jsonl']['sha256']}
    checks: dict[str, Any] = {'generated_at_utc': GENERATED_AT, 'no_model_or_api_called': True, 'no_inference_run': True, 'expected_files_present': all(((OUT / name).exists() for name in expected_files)), 'jsonl_parse_errors': [], 'csv_parse_errors': [], 'input_policy_errors': [], 'source_integrity': source_integrity}
    for path in OUT.glob('*.jsonl'):
        try:
            with path.open('r', encoding='utf-8') as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if 'manifest' in path.name or 'adapter' in path.name or 'eligible' in path.name:
                        if row.get('observation', None) is not None:
                            checks['input_policy_errors'].append(f'{path.name}:{line_number}:observation_not_null')
                        model_input = row.get('model_input', {})
                        forbidden = {'observation', 'context_text', 'query_satisfaction', 'task_satisfaction', 'relevance', 'usefulness', 'evaluation_only'}

                        def nested_keys(value: Any) -> set[str]:
                            if isinstance(value, dict):
                                return set(value) | set().union(*(nested_keys(item) for item in value.values()))
                            if isinstance(value, list):
                                return set().union(*(nested_keys(item) for item in value))
                            return set()
                        if forbidden & nested_keys(model_input):
                            checks['input_policy_errors'].append(f'{path.name}:{line_number}:forbidden_model_input_key')
        except Exception as exc:
            checks['jsonl_parse_errors'].append(f'{path.name}:{exc}')
    for path in OUT.glob('*.csv'):
        try:
            with path.open('r', encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.reader(stream))
            if not rows or len(rows[0]) == 0:
                raise ValueError('missing header')
            width = len(rows[0])
            if any((len(row) != width for row in rows)):
                raise ValueError('ragged rows')
        except Exception as exc:
            checks['csv_parse_errors'].append(f'{path.name}:{exc}')
    checks['passed'] = checks['expected_files_present'] and (not checks['jsonl_parse_errors']) and (not checks['csv_parse_errors']) and (not checks['input_policy_errors']) and all(source_integrity.values())
    return checks

def write_sha_manifest(input_paths: list[Path]) -> None:
    entries: list[dict[str, Any]] = []
    for path in input_paths:
        entries.append({'role': 'input_read_only', 'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': sha256_file(path)})
    for path in sorted(OUT.iterdir()):
        if path.is_file() and path.name != 'sha256_manifest.json':
            entries.append({'role': 'audit_output', 'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': sha256_file(path)})
    write_json(OUT / 'sha256_manifest.json', {'schema_version': 'SHA256_MANIFEST_v1', 'generated_at_utc': GENERATED_AT, 'self_hash_policy': 'manifest excludes itself to avoid circular hashing', 'entries': entries})

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    official = parse_official()
    official_out = build_official_outputs(official)
    bundle = load_kdd_pipeline()
    kdd_out = build_kdd_outputs(bundle)
    attrition = attrition_rows(bundle)
    recovery_rows, recovery_summary, recoverable_ids = candidate_recovery(bundle, kdd_out['strict_ids'])
    statistics = build_statistics(official, official_out, bundle, kdd_out, recovery_summary, recoverable_ids)
    write_jsonl(OUT / 'kdd19_query_eligible.jsonl', kdd_out['query_manifest'])
    write_jsonl(OUT / 'kdd19_click_eligible.jsonl', kdd_out['click_manifest'])
    write_jsonl(OUT / 'kdd19_stop_eligible.jsonl', kdd_out['stop_manifest'])
    write_jsonl(OUT / 'kdd19_common_strict.jsonl', kdd_out['common_manifest'])
    write_jsonl(OUT / 'thuir_query_eligible.jsonl', official_out['query_manifest'])
    write_jsonl(OUT / 'thuir_click_eligible.jsonl', official_out['click_manifest'])
    write_jsonl(OUT / 'thuir_stop_eligible.jsonl', official_out['stop_manifest'])
    write_jsonl(OUT / 'thuir_common_strict.jsonl', official_out['common_manifest'])
    write_jsonl(OUT / 'thuir_source_complete_adapter.jsonl', official_out['source_adapter'])
    write_jsonl(OUT / 'thuir_replay_compatible_no_pagination_adapter.jsonl', official_out['replay_adapter'])
    all_exclusions = kdd_out['excluded_records'] + official_out['exclusions']
    write_jsonl(OUT / 'excluded_records.jsonl', all_exclusions)
    write_csv(OUT / 'kdd19_attrition_by_stage.csv', attrition, ['stage_order', 'stage', 'remaining_sessions', 'sessions_lost_from_previous', 'remaining_turns', 'turns_lost_from_previous', 'remaining_nonfirst_query_targets', 'targets_lost_from_previous', 'new_exclusion_reasons', 'turn_basis', 'notes'])
    recovery_fields = ['candidate_union_id', 'participant_id', 'usimagent_task_id', 'usimagent2_task_id', 'verified_raw_task_id', 'derived_raw_session_id', 'query_count', 'in_usimagent', 'in_usimagent2', 'cross_file_duplicate', 'in_current_strict_47', 'participant_verified', 'task_mapping_verified', 'full_query_sequence_verified', 'serp_verified_turns', 'click_verified_turns', 'all_turn_serp_verified', 'all_turn_click_verified', 'strong_session_verified', 'primary_classification', 'classification_tags', 'evidence_notes', 'observation_policy']
    write_csv(OUT / 'kdd19_candidate_recovery.csv', recovery_rows, recovery_fields)
    write_csv(OUT / 'dataset_statistics.csv', statistics, ['dataset_id', 'view', 'module', 'sessions', 'turns', 'targets', 'notes'])
    write_csv(OUT / 'kdd19_turn_exclusion_reasons.csv', reason_count_rows(all_exclusions, 'turn'), ['dataset_id', 'record_level', 'reason_code', 'excluded_record_count'])
    write_csv(OUT / 'kdd19_session_exclusion_reasons.csv', reason_count_rows(all_exclusions, 'session'), ['dataset_id', 'record_level', 'reason_code', 'excluded_record_count'])
    write_json(OUT / 'candidate_recovery_summary.json', recovery_summary)
    write_reports(attrition, statistics, recovery_summary, bundle, kdd_out, official)
    expected_files = ['dataset_lineage_report.md', 'kdd19_attrition_by_stage.csv', 'kdd19_candidate_recovery.csv', 'kdd19_query_eligible.jsonl', 'kdd19_click_eligible.jsonl', 'kdd19_stop_eligible.jsonl', 'kdd19_common_strict.jsonl', 'thuir_query_eligible.jsonl', 'thuir_click_eligible.jsonl', 'thuir_stop_eligible.jsonl', 'thuir_common_strict.jsonl', 'pagination_policy_report.md', 'excluded_records.jsonl', 'dataset_statistics.csv']
    validation = validate_outputs(expected_files)
    write_json(OUT / 'validation_report.json', validation)
    if not validation['passed']:
        raise RuntimeError(json.dumps(validation, ensure_ascii=False, indent=2))
    input_paths = [*(THUIR / name for name in ('search_logs.xml', 'topics.xml', 'query_satisfaction_annotation.tsv', 'task_satisfaction_annotation.tsv', 'relevance_annotation.tsv', 'usefulness_annotation.tsv', 'release_data.zip')), *(KDD_RAW / name for name in ('anno_task.csv', 'anno_sessionannotation.csv', 'anno_searchresult.csv', 'anno_questionnaireanswer.csv', 'anno_querysatisfaction.csv', 'anno_log.csv', 'anno_annotation.csv', 'all_relevance_annotation.txt')), USIM1, USIM2, KDD_STRICT, KDD_STRICT_MANIFEST, PRIOR_LINEAGE_AUDIT / 'official_repository_manifest.json', PRIOR_LINEAGE_AUDIT / 'observation_source_audit.md', PROJECT / 'data/preparation/kdd19_userstudy/build_strict_complete.py', PROJECT / 'data/preparation/kdd19_userstudy/resolve_turns.py', PROJECT / 'data/preparation/kdd19_userstudy/reconstruct_serp_instances.py', PROJECT / 'data/preparation/kdd19_userstudy/map_clicks.py', PROJECT / 'data/preparation/kdd19_userstudy/analyze_endpoints.py', KDD_ARTIFACTS / 'manifests' / 'kdd19_source_inventory_manifest_v1.json', KDD_ARTIFACTS / 'resolution' / 'kdd19_strict_complete_projection_v2.json', KDD_ARTIFACTS / 'resolution' / 'kdd19_pagination_session_audit_v1.json', KDD_ARTIFACTS / 'audit' / 'kdd19_strict_selection_bias_audit_v1.json', KDD_ARTIFACTS / 'audit' / 'kdd19_strict_selection_bias_report_v1.md', KDD_ARTIFACTS / 'audits' / 'kdd19_userstudy_strict_complete_leakage_audit_v1.json']
    write_sha_manifest(input_paths)
    print(json.dumps({'status': 'complete', 'output_dir': str(OUT), 'attrition_final': attrition[-1], 'recovery_summary': recovery_summary, 'statistics': statistics, 'validation': validation, 'api_calls': 0, 'model_calls': 0, 'inference_runs': 0}, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
