from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Prefix-safe observable inputs for need update and stop decision."""
from collections.abc import Mapping
from typing import Any
from simulation.click.transfer_replay import TASK_UNAVAILABLE
from utils.leakage import GLOBAL_FORBIDDEN_KEYS, forbidden_key_hits
from data.adapter import sample_id
from data.prompt_views import clean_text, history_turns
from simulation.stop.evidence import EvidenceRegistry, MissingClickObservation, clicked_display_ranks, collect_ids, dataset_id_of, display_serp_items, raw_current_clicks
UNAVAILABLE_CLICKS = 'CURRENT_TURN_CLICKS_UNAVAILABLE'
HIDDEN_CONTENT_NOTE = 'This rank had a retrieved result on the stored SERP. Title, snippet, url, and domain are experimentally hidden. This is not an empty search result page and not a missing retrieval result.'
SERP_CONTRACT = {'uses_actual_k': True, 'original_display_positions': True, 'hidden_content_is_not_missing_result': True, 'note': 'Each results[] item is a retrieved result at its original display rank. content_status=experimentally_hidden means the result existed and was shown; title/snippet/url/domain are withheld for this experiment. It does not mean there was no retrieved result. current_need_state may be a JSON object or null; when it is null, interpret the supplied task and history directly.'}
HISTORY_SCOPE = {'scope': 'queries_and_clicked_results_through_current_turn', 'historical_full_serp_included': False, 'current_unclicked_results_included': False, 'note': 'Prior and current queries plus clicked title/snippet only. Historical full SERPs are not restored. Unclicked current results are not passed through this field.'}
FORBIDDEN_INPUT_KEYS = set(GLOBAL_FORBIDDEN_KEYS) | {'click_labels', 'clicked_ranks', 'clicked_binary_vector', 'true_clicks', 'stop_label', 'session_length', 'session_query_count', 'context_text', 'future_query', 'future_serp', 'future_click', 'predicted_click', 'predicted_stop', 'thought', 'observation', 'question_answer', 'usefulness', 'post_ending_ratio', 'serp_results_summary', 'current_need', 'reading_id', 'pair_id', 'target_id'}
PROMPT_LEAK_MARKERS = ('stop_label', 'true_stop', 'session_length', 'session_query_count', 'clicked_ranks', 'clicked_binary_vector', 'predicted_stop', 'predicted_click', 'future_query', 'serp_results_summary', 'context_text', 'question_answer', 'post_ending_ratio', '倒数第二', '最后一轮', '真实停止')
SERP_VISIBLE_FIELDS = ('title', 'snippet', 'url', 'domain')

def task_description_text(row: Mapping[str, Any]) -> str:
    raw = clean_text(row.get('task_description'), clean_text(row.get('task')))
    return raw if raw else TASK_UNAVAILABLE

def _clicked_items_payload(registry: EvidenceRegistry, turn_position: int, items: list[Mapping[str, Any]] | None, *, availability: str) -> dict[str, Any]:
    if availability != 'observed':
        return {'availability': 'unavailable', 'missing_representation': UNAVAILABLE_CLICKS, 'items': None}
    payload: list[dict[str, Any]] = []
    for item in items or []:
        rank = item.get('rank') if type(item.get('rank')) is int else None
        title = '' if item.get('title') is None else str(item.get('title')).strip()
        snippet = '' if item.get('snippet') is None else str(item.get('snippet')).strip()
        if rank is None:
            raise ValueError('clicked result is missing a display rank')
        payload.append({'rank': rank, 'title': {'evidence_id': registry.register_click_field(turn_position, rank, 'title', title), 'text': title, 'missing': item.get('title') is None}, 'snippet': {'evidence_id': registry.register_click_field(turn_position, rank, 'snippet', snippet), 'text': snippet, 'missing': item.get('snippet') is None}})
    return {'availability': 'observed', 'items': payload}

def query_click_history(row: Mapping[str, Any], registry: EvidenceRegistry) -> dict[str, Any]:
    current_position = int(row['turn_position'])
    turns: list[dict[str, Any]] = []
    for turn in history_turns(row):
        turn_position = turn.get('turn_position')
        if type(turn_position) is not int:
            raise ValueError(f'{sample_id(row)} history turn_position must be an integer')
        if turn_position >= current_position:
            raise ValueError(f'{sample_id(row)} history turn {turn_position} is not strictly before the current turn')
        query = clean_text(turn.get('query'))
        if 'clicked_results' not in turn or not isinstance(turn.get('clicked_results'), list):
            click_availability = 'unavailable'
            clicked = None
        else:
            click_availability = 'observed'
            clicked = [item for item in turn.get('clicked_results') if isinstance(item, Mapping)]
        turns.append({'turn_position': turn_position, 'query': {'evidence_id': registry.register_query(turn_position, query), 'text': query}, 'clicked_results': _clicked_items_payload(registry, turn_position, clicked, availability=click_availability)})
    current_query = clean_text(row.get('current_query'))
    if not current_query:
        raise ValueError(f'{sample_id(row)} current_query must be non-empty')
    observed = raw_current_clicks(row)
    current_clicked = observed['clicked_results'] if observed['availability'] == 'observed' else None
    turns.append({'turn_position': current_position, 'query': {'evidence_id': registry.register_query(current_position, current_query), 'text': current_query}, 'clicked_results': _clicked_items_payload(registry, current_position, current_clicked, availability=observed['availability'])})
    return {**HISTORY_SCOPE, 'turns': turns}

def current_serp_payload(row: Mapping[str, Any], registry: EvidenceRegistry, *, mask_unclicked: bool) -> dict[str, Any]:
    serp = display_serp_items(row)
    observed = raw_current_clicks(row)
    if observed['availability'] != 'observed':
        if mask_unclicked:
            raise MissingClickObservation()
        clicked_ranks: set[int] = set()
        click_status = 'unavailable'
    else:
        clicked_ranks = set(clicked_display_ranks(row, serp))
        click_status = 'observed'
    current_position = int(row['turn_position'])
    results: list[dict[str, Any]] = []
    for item in serp:
        rank = int(item['rank'])
        clicked = rank in clicked_ranks if click_status == 'observed' else None
        hide = bool(mask_unclicked and click_status == 'observed' and (not clicked))
        result: dict[str, Any] = {'rank': rank, 'clicked': clicked, 'content_status': 'experimentally_hidden' if hide else 'visible'}
        for field in SERP_VISIBLE_FIELDS:
            text = str(item.get(field) or '')
            evidence = registry.register_serp_field(current_position, rank, field, text, clicked=bool(clicked))
            if hide:
                result[field] = None
                result[f'{field}_evidence_id'] = None
            else:
                result[field] = text
                result[f'{field}_evidence_id'] = evidence
                result[f'{field}_missing'] = bool(item.get(f'{field}_missing')) if field in {'title', 'snippet', 'url'} else not text
        if hide:
            result['content_hidden_note'] = HIDDEN_CONTENT_NOTE
            result['hidden_fields'] = list(SERP_VISIBLE_FIELDS)
        results.append(result)
    policy = {**SERP_CONTRACT, 'unclicked_content': 'experimentally_hidden' if mask_unclicked else 'visible', 'click_mark_status': click_status, 'n_results': len(results), 'not_padded_to_10': True}
    return {'display_policy': policy, 'results': results}

def current_clicks_payload(row: Mapping[str, Any], registry: EvidenceRegistry) -> dict[str, Any]:
    observed = raw_current_clicks(row)
    return _clicked_items_payload(registry, int(row['turn_position']), observed['clicked_results'], availability=observed['availability'])

def public_need_record(record: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if record is None:
        return None
    return {'session_need': record.get('session_need'), 'current_focus': record.get('current_focus'), 'expected_answer': record.get('expected_answer'), 'uncertain_points': list(record.get('uncertain_points') or []), 'updates': [{'change': item.get('change'), 'evidence_ids': list(item.get('evidence_ids') or [])} for item in record.get('updates') or [] if isinstance(item, Mapping)]}

def build_registry(row: Mapping[str, Any]) -> EvidenceRegistry:
    registry = EvidenceRegistry(dataset_id_of(row), str(row['session_id']))
    registry.register_task(row)
    query_click_history(row, registry)
    try:
        current_serp_payload(row, registry, mask_unclicked=False)
    except MissingClickObservation:
        current_serp_payload(row, registry, mask_unclicked=False)
    return registry

def need_observable(row: Mapping[str, Any], previous_need_state: Mapping[str, Any] | None, registry: EvidenceRegistry | None=None) -> dict[str, Any]:
    active = registry or EvidenceRegistry(dataset_id_of(row), str(row['session_id']))
    if not any((item['source_kind'] == 'task_description' for item in active.records())):
        active.register_task(row)
    value = {'task_description': task_description_text(row), 'query_click_history': query_click_history(row, active), 'previous_need_state': public_need_record(previous_need_state)}
    _validate_observable(value, sample_id(row), allow_need_state=True)
    return value

def stop_observable(row: Mapping[str, Any], current_need_state: Mapping[str, Any] | None, *, mask_unclicked: bool, registry: EvidenceRegistry | None=None) -> dict[str, Any]:
    active = registry or EvidenceRegistry(dataset_id_of(row), str(row['session_id']))
    if not any((item['source_kind'] == 'task_description' for item in active.records())):
        active.register_task(row)
    value = {'task_description': task_description_text(row), 'query_click_history': query_click_history(row, active), 'current_serp': current_serp_payload(row, active, mask_unclicked=mask_unclicked), 'current_clicks': current_clicks_payload(row, active), 'current_need_state': public_need_record(current_need_state)}
    _validate_observable(value, sample_id(row), allow_need_state=True)
    if mask_unclicked:
        _assert_masked(value, row)
    return value

def _nested_keys(value: Any) -> set[str]:
    if isinstance(value, Mapping):
        return {str(key) for key in value} | set().union(*(_nested_keys(child) for child in value.values()))
    if isinstance(value, list):
        return set().union(*(_nested_keys(child) for child in value)) if value else set()
    return set()

def _validate_observable(value: Mapping[str, Any], target_id: str, *, allow_need_state: bool) -> None:
    hits = forbidden_key_hits(value, FORBIDDEN_INPUT_KEYS)
    extra = sorted(_nested_keys(value) & FORBIDDEN_INPUT_KEYS)
    blocked = sorted(set(hits) | set(extra))
    if blocked:
        raise ValueError(f'{target_id} forbidden stop/need input fields: {blocked}')
    history = value.get('query_click_history') or {}
    turns = history.get('turns') if isinstance(history, Mapping) else None
    if not isinstance(turns, list) or not turns:
        raise ValueError(f'{target_id} query_click_history.turns must be a non-empty list')
    current = int(turns[-1]['turn_position'])
    for turn in turns[:-1]:
        if int(turn['turn_position']) >= current:
            raise ValueError(f'{target_id} history is not a strict prefix')
    if 'current_serp' in value:
        results = value['current_serp']['results']
        ranks = [item['rank'] for item in results]
        if ranks != list(range(1, len(ranks) + 1)):
            raise ValueError(f'{target_id} current SERP ranks must be 1..K')
        if len(results) == 10 and value['current_serp']['display_policy'].get('padded'):
            raise ValueError(f'{target_id} SERP must not be padded')
    if not allow_need_state:
        raise ValueError('need state flag mismatch')

def _collect_click_texts(payload: Mapping[str, Any]) -> set[str]:
    texts: set[str] = set()
    if payload.get('availability') != 'observed':
        return texts
    for item in payload.get('items') or []:
        for field in ('title', 'snippet'):
            value = item.get(field) or {}
            text = str(value.get('text') or '').strip()
            if text:
                texts.add(text)
    return texts

def _assert_masked(value: Mapping[str, Any], row: Mapping[str, Any]) -> None:
    serp = display_serp_items(row)
    observed = raw_current_clicks(row)
    clicked_ranks = set(clicked_display_ranks(row, serp)) if observed['availability'] == 'observed' else set()
    clicked_texts: set[str] = set()
    unclicked_texts: set[str] = set()
    for item in serp:
        bucket = clicked_texts if int(item['rank']) in clicked_ranks else unclicked_texts
        for field in SERP_VISIBLE_FIELDS:
            text = str(item.get(field) or '').strip()
            if text:
                bucket.add(text)
    unique_hidden = unclicked_texts - clicked_texts
    visible_strings: set[str] = set()
    for item in value['current_serp']['results']:
        if item.get('content_status') != 'visible':
            continue
        for field in SERP_VISIBLE_FIELDS:
            text = str(item.get(field) or '').strip()
            if text:
                visible_strings.add(text)
    visible_strings.update(_collect_click_texts(value['current_clicks']))
    leaked = sorted((text for text in unique_hidden if text in visible_strings))
    if leaked:
        raise ValueError(f'{sample_id(row)} masked input still contains unclicked content: {leaked[0][:80]}')
    for item in value['current_serp']['results']:
        if item.get('clicked'):
            if item.get('content_status') != 'visible':
                raise ValueError(f'{sample_id(row)} clicked result was hidden')
            continue
        if item.get('content_status') != 'experimentally_hidden':
            raise ValueError(f'{sample_id(row)} unclicked result was not hidden')
        for field in SERP_VISIBLE_FIELDS:
            if item.get(field) is not None:
                raise ValueError(f'{sample_id(row)} hidden field {field} is not null')
            if item.get(f'{field}_evidence_id') is not None:
                raise ValueError(f'{sample_id(row)} hidden {field} evidence id was exposed')
    if not value['current_serp']['results']:
        raise ValueError(f'{sample_id(row)} masked SERP must not be encoded as no results')

def prompt_leak_hits(text: str) -> list[str]:
    return [marker for marker in PROMPT_LEAK_MARKERS if marker in text]

def exposed_evidence_ids(observable: Mapping[str, Any]) -> list[str]:
    return collect_ids(observable)
