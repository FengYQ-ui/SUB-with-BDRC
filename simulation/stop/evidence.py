from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Stable original-evidence identifiers that trace back to concrete prefix fields."""
import re
from collections.abc import Mapping, Sequence
from typing import Any
from simulation.click.prompt_builder import rank_position_map
from data.adapter import sample_id
from data.prompt_views import clean_text, history_turns, source_host
EVIDENCE_ID_RE = re.compile('^obs:(?P<dataset>[^:]+):(?P<session>.+):(?:task|t(?P<turn>\\d{2}):(?P<kind>query|click|serp)(?::r(?P<rank>\\d{2}):(?P<field>[a-z_]+))?)$')

def dataset_id_of(row: Mapping[str, Any]) -> str:
    return str(row.get('dataset_id') or 'userstudy')

def evidence_id(*, dataset_id: str, session_id: str, turn_position: int | None=None, kind: str, rank: int | None=None, field: str | None=None) -> str:
    prefix = f'obs:{dataset_id}:{session_id}'
    if kind == 'task':
        return f'{prefix}:task'
    if turn_position is None:
        raise ValueError('turn_position is required except for task evidence')
    turn = f't{int(turn_position):02d}'
    if kind == 'query':
        return f'{prefix}:{turn}:query'
    if kind not in {'click', 'serp'} or rank is None or field is None:
        raise ValueError(f'invalid evidence coordinates: {kind} {rank} {field}')
    return f'{prefix}:{turn}:{kind}:r{int(rank):02d}:{field}'

def parse_evidence_id(value: str) -> dict[str, Any] | None:
    match = EVIDENCE_ID_RE.fullmatch(str(value))
    if not match:
        return None
    data = match.groupdict()
    turn = data.get('turn')
    rank = data.get('rank')
    return {'dataset_id': data['dataset'], 'session_id': data['session'], 'turn_position': int(turn) if turn else None, 'kind': 'task' if data.get('kind') is None and data.get('turn') is None else data.get('kind') or 'task', 'rank': int(rank) if rank else None, 'field': data.get('field')}

class MissingClickObservation(Exception):
    """Current-turn click list is absent; must not be encoded as []."""

def raw_current_clicks(row: Mapping[str, Any]) -> dict[str, Any]:
    history = row.get('sanitized_stop_history_through_current_turn')
    if not isinstance(history, Mapping) or 'current_turn_observation' not in history:
        return {'availability': 'unavailable', 'clicked_results': None}
    current = history.get('current_turn_observation')
    if not isinstance(current, Mapping) or not isinstance(current.get('clicked_results'), list):
        return {'availability': 'unavailable', 'clicked_results': None}
    items = [item for item in current.get('clicked_results') if isinstance(item, Mapping)]
    if len(items) != len(current.get('clicked_results') or []):
        raise ValueError(f'{sample_id(row)} current clicked_results must contain objects')
    return {'availability': 'observed', 'clicked_results': items}

def display_serp_items(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    mapping = rank_position_map(row)
    results = row.get('serp_results') or []
    items: list[dict[str, Any]] = []
    for item, placed in zip(results, mapping):
        if not isinstance(item, Mapping):
            raise ValueError(f'{sample_id(row)} serp_results must contain objects')
        url = item.get('url')
        url_text = '' if url is None else str(url).strip()
        title = item.get('title')
        snippet = item.get('snippet')
        items.append({'rank': int(placed['rank']), 'source_rank': placed.get('source_rank'), 'title': '' if title is None else str(title).strip(), 'title_missing': title is None, 'snippet': '' if snippet is None else str(snippet).strip(), 'snippet_missing': snippet is None, 'url': url_text, 'url_missing': url is None, 'domain': source_host(url_text)})
    ranks = [item['rank'] for item in items]
    if ranks != list(range(1, len(ranks) + 1)):
        raise ValueError(f'{sample_id(row)} display ranks must be contiguous one-based positions')
    return items

def clicked_display_ranks(row: Mapping[str, Any], serp: Sequence[Mapping[str, Any]]) -> list[int]:
    observed = raw_current_clicks(row)
    if observed['availability'] != 'observed':
        raise MissingClickObservation()
    by_rank = {int(item['rank']): item for item in serp}
    ranks: list[int] = []
    seen: set[int] = set()
    for index, item in enumerate(observed['clicked_results']):
        hint = item.get('rank')
        display_rank: int | None = None
        if type(hint) is int and hint in by_rank:
            display_rank = hint
        else:
            title = clean_text(item.get('title'))
            snippet = clean_text(item.get('snippet'))
            matched = [int(row_item['rank']) for row_item in serp if row_item.get('title') == title and row_item.get('snippet') == snippet]
            if len(matched) != 1 and title:
                matched = [int(row_item['rank']) for row_item in serp if row_item.get('title') == title]
            if len(matched) == 1:
                display_rank = matched[0]
        if display_rank is None:
            raise ValueError(f'{sample_id(row)} clicked[{index}] cannot be mapped to a display rank')
        if display_rank in seen:
            raise ValueError(f'{sample_id(row)} duplicate clicked display rank {display_rank}')
        seen.add(display_rank)
        ranks.append(display_rank)
    return ranks

class EvidenceRegistry:
    """Session-scoped catalog of prefix-visible original fields."""

    def __init__(self, dataset_id: str, session_id: str):
        self.dataset_id = str(dataset_id)
        self.session_id = str(session_id)
        self._items: dict[str, dict[str, Any]] = {}

    def _add(self, evidence_id_value: str, *, turn_position: int | None, source_kind: str, source_field: str, rank: int | None=None, text: str='', allowed_for_need: bool, allowed_for_stop_full: bool, allowed_for_stop_masked: bool) -> str:
        item = {'evidence_id': evidence_id_value, 'dataset_id': self.dataset_id, 'session_id': self.session_id, 'turn_position': turn_position, 'source_kind': source_kind, 'source_field': source_field, 'rank': rank, 'text': text, 'allowed_for_need': allowed_for_need, 'allowed_for_stop_full': allowed_for_stop_full, 'allowed_for_stop_masked': allowed_for_stop_masked}
        previous = self._items.get(evidence_id_value)
        if previous is not None and previous != item:
            raise ValueError(f'evidence_id collision: {evidence_id_value}')
        self._items[evidence_id_value] = item
        return evidence_id_value

    def register_task(self, row: Mapping[str, Any]) -> str:
        return self._add(evidence_id(dataset_id=self.dataset_id, session_id=self.session_id, kind='task'), turn_position=None, source_kind='task_description', source_field='task_description', text=clean_text(row.get('task_description'), clean_text(row.get('task'))), allowed_for_need=True, allowed_for_stop_full=True, allowed_for_stop_masked=True)

    def register_query(self, turn_position: int, query: str) -> str:
        return self._add(evidence_id(dataset_id=self.dataset_id, session_id=self.session_id, turn_position=turn_position, kind='query'), turn_position=turn_position, source_kind='query', source_field='query', text=query, allowed_for_need=True, allowed_for_stop_full=True, allowed_for_stop_masked=True)

    def register_click_field(self, turn_position: int, rank: int, field: str, text: str) -> str:
        return self._add(evidence_id(dataset_id=self.dataset_id, session_id=self.session_id, turn_position=turn_position, kind='click', rank=rank, field=field), turn_position=turn_position, source_kind='clicked_result', source_field=f'clicked_results[rank={rank}].{field}', rank=rank, text=text, allowed_for_need=True, allowed_for_stop_full=True, allowed_for_stop_masked=True)

    def register_serp_field(self, turn_position: int, rank: int, field: str, text: str, *, clicked: bool) -> str:
        content_field = field in {'title', 'snippet', 'url', 'domain'}
        masked_ok = not content_field or clicked
        return self._add(evidence_id(dataset_id=self.dataset_id, session_id=self.session_id, turn_position=turn_position, kind='serp', rank=rank, field=field), turn_position=turn_position, source_kind='current_serp', source_field=f'serp_results[display_rank={rank}].{field}', rank=rank, text=text, allowed_for_need=False, allowed_for_stop_full=True, allowed_for_stop_masked=masked_ok)

    def allowed_ids(self, *, max_turn_position: int, scope: str) -> set[str]:
        allowed: set[str] = set()
        for item in self._items.values():
            turn = item['turn_position']
            if turn is not None and int(turn) > int(max_turn_position):
                continue
            if scope == 'need' and item['allowed_for_need']:
                allowed.add(item['evidence_id'])
            elif scope == 'stop_full' and item['allowed_for_stop_full']:
                allowed.add(item['evidence_id'])
            elif scope == 'stop_masked' and item['allowed_for_stop_masked']:
                allowed.add(item['evidence_id'])
        return allowed

    def get(self, evidence_id_value: str) -> dict[str, Any] | None:
        item = self._items.get(str(evidence_id_value))
        return dict(item) if item is not None else None

    def records(self) -> list[dict[str, Any]]:
        return [dict(self._items[key]) for key in sorted(self._items)]

def collect_ids(value: Any) -> list[str]:
    found: list[str] = []

    def visit(item: Any) -> None:
        if isinstance(item, Mapping):
            evidence = item.get('evidence_id')
            if isinstance(evidence, str) and evidence:
                found.append(evidence)
            for child in item.values():
                visit(child)
        elif isinstance(item, list):
            for child in item:
                visit(child)
    visit(value)
    return found
