from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from collections import defaultdict
from pathlib import Path
from typing import Any
from utils.io import read_jsonl
from data.adapters.base import DatasetAdapter

def _clicked_results(results: list[dict[str, Any]], ranks: list[int]) -> list[dict[str, Any]]:
    by_rank = {int(item['result_rank']): item for item in results}
    return [{'result_rank': rank, 'title': by_rank[rank].get('title'), 'snippet': by_rank[rank].get('snippet'), 'url': by_rank[rank].get('url')} for rank in ranks if rank in by_rank]

def _task_text(task: Any) -> str | None:
    if task is None:
        return None
    if isinstance(task, str):
        return task.strip() or None
    if not isinstance(task, dict):
        raise ValueError(f'Unsupported task value: {type(task).__name__}')
    scenario = str(task.get('scenario') or '').strip()
    question = str(task.get('question') or '').strip()
    parts = []
    if scenario:
        parts.append(f'Scenario: {scenario}')
    if question:
        parts.append(f'Question: {question}')
    return '\n'.join(parts) or None

def _result(item: dict[str, Any]) -> dict[str, Any]:
    return {'result_rank': int(item['result_rank']), 'original_result_rank': int(item.get('original_result_rank') or item['result_rank']), 'title': item.get('title'), 'snippet': item.get('snippet'), 'url': item.get('url'), 'source_result_id': item.get('source_result_id')}

class TiangongStrictCompleteAdapter(DatasetAdapter):
    """Adapt the frozen strict-complete TianGong JSONL without relabeling."""

    def adapt(self, raw_path: Path, *, dataset_id: str, options: dict[str, Any]) -> list[dict[str, Any]]:
        if dataset_id != 'tiangong_qref':
            raise ValueError("TiangongStrictCompleteAdapter requires dataset_id='tiangong_qref'")
        rows = read_jsonl(raw_path)
        converted: list[dict[str, Any]] = []
        for source in rows:
            if source.get('history_gap'):
                raise ValueError('Strict TianGong input contains history_gap')
            if not source.get('click_evaluation_eligible'):
                raise ValueError('Strict TianGong input has an ineligible Click turn')
            if not source.get('stop_evaluation_eligible'):
                raise ValueError('Strict TianGong input has an ineligible Stop turn')
            previous_turns = []
            for turn in source['visible_history']['previous_turns']:
                previous_turns.append({'turn_position': int(turn['turn_position']), 'turn_id': str(turn['turn_id']), 'query': str(turn['query']), 'clicked_results': [{'result_rank': item.get('result_rank'), 'title': item.get('title'), 'snippet': item.get('snippet'), 'url': item.get('url')} for item in turn.get('clicked_results') or [] if item.get('mapping_status') == 'mapped']})
            current_clicked = [{'result_rank': item.get('result_rank'), 'title': item.get('title'), 'snippet': item.get('snippet'), 'url': item.get('url')} for item in source['visible_history']['current_observation']['clicked_results'] if item.get('mapping_status') == 'mapped']
            converted.append({'schema_version': 'UNIFIED_SEARCH_TURN_v1', 'dataset_id': dataset_id, 'session_id': str(source['session_id']), 'turn_id': str(source['turn_id']), 'turn_position': int(source['turn_position']), 'task': None, 'task_available': False, 'task_provenance': 'not_provided_by_dataset', 'current_query': str(source['current_query']), 'visible_history': {'previous_turns': previous_turns, 'current_observation': {'clicked_results': current_clicked}}, 'stored_serp': [_result(item) for item in source['stored_serp']], 'click_labels': [int(rank) for rank in source['click_labels']], 'stop_label': int(source['stop_label']), 'stop_label_type': 'observed_session_end', 'module_eligibility': {'query': bool(source['query_evaluation_eligible']), 'click': True, 'stop': True}, 'evaluation_role': 'cross_dataset_transfer_evaluation', 'external_evaluation_only': True, 'replay_mode': 'stored_serp', 'observation': None})
        return converted

class Kdd19UserStudyStrictCompleteAdapter(DatasetAdapter):
    """Adapt frozen KDD19 strict-complete turns to the unified replay schema."""

    def adapt(self, raw_path: Path, *, dataset_id: str, options: dict[str, Any]) -> list[dict[str, Any]]:
        if dataset_id != 'kdd19_userstudy':
            raise ValueError("Kdd19UserStudyStrictCompleteAdapter requires dataset_id='kdd19_userstudy'")
        rows = read_jsonl(raw_path)
        source_by_session: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            source_by_session[str(row['session_id'])].append(row)
        converted: list[dict[str, Any]] = []
        for session_id in source_by_session:
            session_rows = sorted(source_by_session[session_id], key=lambda item: int(item['turn_position']))
            previous_turns: list[dict[str, Any]] = []
            for source in session_rows:
                eligibility = source['module_eligibility']
                if not eligibility.get('click') or not eligibility.get('stop'):
                    raise ValueError('Strict KDD19 input contains an ineligible turn')
                source_history = source['visible_history']
                if [int(item['turn_position']) for item in source_history] != list(range(1, int(source['turn_position']))):
                    raise ValueError('Strict KDD19 visible_history is not a prefix')
                if [str(item['query']) for item in source_history] != [str(item['query']) for item in previous_turns]:
                    raise ValueError('Strict KDD19 history query mismatch')
                results = [_result(item) for item in source['stored_serp']]
                click_labels = [int(rank) for rank in source['evaluation_targets']['click_labels']]
                converted.append({'schema_version': 'UNIFIED_SEARCH_TURN_v1', 'dataset_id': dataset_id, 'session_id': session_id, 'turn_id': str(source['turn_id']), 'turn_position': int(source['turn_position']), 'task': _task_text(source['task']), 'task_available': True, 'task_provenance': source['task'].get('provenance'), 'current_query': str(source['current_query']), 'visible_history': {'previous_turns': [dict(item) for item in previous_turns], 'current_observation': {'clicked_results': _clicked_results(results, click_labels)}}, 'stored_serp': results, 'click_labels': click_labels, 'stop_label': int(source['evaluation_targets']['stop']['value']), 'stop_label_type': 'observed_session_end', 'module_eligibility': {'query': bool(eligibility['query']), 'click': True, 'stop': True}, 'evaluation_role': 'external_evaluation_only', 'external_evaluation_only': True, 'replay_mode': 'stored_serp', 'observation': None})
                previous_turns.append({'turn_position': int(source['turn_position']), 'turn_id': str(source['turn_id']), 'query': str(source['current_query']), 'clicked_results': _clicked_results(results, click_labels)})
        return converted
