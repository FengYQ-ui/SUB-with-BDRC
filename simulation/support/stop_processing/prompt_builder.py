from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from utils.hashing import sha256_file, sha256_text
from utils.leakage import GLOBAL_FORBIDDEN_KEYS, forbidden_key_hits
from data.adapter import sample_id
from data.prompt_views import clean_text, history_turns, json_pretty
ROOT = __import__('project_paths').ROOT
DEFAULT_PROMPT_PATH = ROOT / 'prompt/stop/internal_dependencies/stop-s31.txt'
PLACEHOLDERS = ('task_description', 'search_history', 'current_query', 'current_observations')
UNAVAILABLE_OBSERVATIONS = 'CURRENT_TURN_OBSERVATIONS_UNAVAILABLE'
MATERIAL_COUNT_SOURCE = 'sanitized_stop_history_through_current_turn.current_turn_observation.clicked_results'
MATERIAL_UNIT = 'clicked_result_item'
MATERIAL_SCOPE = 'current_turn_increment_only'
FORBIDDEN_INPUT_KEYS = set(GLOBAL_FORBIDDEN_KEYS) | {'click_labels', 'clicked_ranks', 'clicked_binary_vector', 'future_query', 'future_serp', 'predicted_click', 'predicted_stop', 'c14', 'c25', 'c30', 'task_evidence', 'task_sufficiency_score', 'stop_predictions', 's4_score', 'processing_effort', 'continuation_benefit'}

def _clicked_text(items: Any) -> list[dict[str, str]]:
    values: list[dict[str, str]] = []
    if not isinstance(items, list):
        return values
    for item in items:
        if not isinstance(item, Mapping):
            continue
        values.append({'title': clean_text(item.get('title')), 'snippet': clean_text(item.get('snippet'))})
    return values

def current_turn_observations(row: Mapping[str, Any]) -> dict[str, Any]:
    """Project the stop-time observation, not evaluation labels.

    Allowed source: sanitized_stop_history_through_current_turn.current_turn_observation
    Allowed content: clicked_results title/snippet only.
    Missing observation is not encoded as an empty click list.
    """
    history = row.get('sanitized_stop_history_through_current_turn')
    if not isinstance(history, Mapping) or 'current_turn_observation' not in history:
        return {'availability': 'unavailable', 'missing_representation': UNAVAILABLE_OBSERVATIONS}
    current = history.get('current_turn_observation')
    if not isinstance(current, Mapping) or not isinstance(current.get('clicked_results'), list):
        return {'availability': 'unavailable', 'missing_representation': UNAVAILABLE_OBSERVATIONS}
    return {'availability': 'observed', 'clicked_results': _clicked_text(current.get('clicked_results'))}

def turn_material(row: Mapping[str, Any]) -> dict[str, Any]:
    """Count this turn's new observation items only.

    m_t is the number of current-turn clicked_results items. Historical clicks
    are never added into m_t. A missing observation is not treated as m_t = 0.
    """
    observations = current_turn_observations(row)
    if observations.get('availability') != 'observed':
        return {'availability': 'unavailable', 'm_t': None, 'material_countable': False, 'material_unit': MATERIAL_UNIT, 'material_source': MATERIAL_COUNT_SOURCE, 'material_scope': MATERIAL_SCOPE, 'missing_is_not_empty': True}
    clicked = observations.get('clicked_results') or []
    return {'availability': 'observed', 'm_t': int(len(clicked)), 'material_countable': True, 'material_unit': MATERIAL_UNIT, 'material_source': MATERIAL_COUNT_SOURCE, 'material_scope': MATERIAL_SCOPE, 'n_clicked_results': int(len(clicked)), 'missing_is_not_empty': True}

def observable_input(row: Mapping[str, Any]) -> dict[str, Any]:
    current_position = int(row['turn_position'])
    history: list[dict[str, Any]] = []
    for turn in history_turns(row):
        turn_position = turn.get('turn_position')
        if type(turn_position) is not int:
            raise ValueError(f'{sample_id(row)} history turn_position must be an integer')
        if turn_position >= current_position:
            raise ValueError(f'{sample_id(row)} history turn {turn_position} is not strictly before the current turn')
        history.append({'turn_position': turn_position, 'query': clean_text(turn.get('query')), 'observed_clicked_results': _clicked_text(turn.get('clicked_results'))})
    value = {'task_description': clean_text(row.get('task_description'), clean_text(row.get('task'))), 'current_query': clean_text(row.get('current_query')), 'search_history': history, 'current_observations': current_turn_observations(row)}
    if not value['task_description'] or not value['current_query']:
        raise ValueError(f'{sample_id(row)} task_description and current_query must be non-empty')
    _validate_observable(value)
    return value

def _nested_keys(value: Any) -> set[str]:
    if isinstance(value, Mapping):
        return {str(key) for key in value} | set().union(*(_nested_keys(child) for child in value.values()))
    if isinstance(value, list):
        return set().union(*(_nested_keys(child) for child in value)) if value else set()
    return set()

def _validate_observable(value: Mapping[str, Any]) -> None:
    if set(value) != set(PLACEHOLDERS):
        raise ValueError('S31 input keys do not match stop-s31.txt placeholders')
    hits = forbidden_key_hits(value, FORBIDDEN_INPUT_KEYS)
    extra = sorted(_nested_keys(value) & FORBIDDEN_INPUT_KEYS)
    blocked = sorted(set(hits) | set(extra))
    if blocked:
        raise ValueError(f'forbidden S31 input fields: {blocked}')
    observations = value['current_observations']
    if observations.get('availability') not in {'observed', 'unavailable'}:
        raise ValueError('current_observations.availability is invalid')
    if observations.get('availability') == 'unavailable':
        if observations.get('missing_representation') != UNAVAILABLE_OBSERVATIONS:
            raise ValueError('unavailable observations must use the unified missing token')
        if 'clicked_results' in observations:
            raise ValueError('unavailable observations must not invent a clicked_results list')

def render_prompt(template: str, input_value: Mapping[str, Any]) -> str:
    observations = input_value['current_observations']
    if observations.get('availability') == 'unavailable':
        observation_text = UNAVAILABLE_OBSERVATIONS
    else:
        observation_text = json_pretty({'clicked_results': observations['clicked_results']})
    replacements = {'task_description': str(input_value['task_description']), 'current_query': str(input_value['current_query']), 'search_history': json_pretty(input_value['search_history']), 'current_observations': observation_text}
    rendered = template
    for key, text in replacements.items():
        rendered = rendered.replace('{{' + key + '}}', text)
    unresolved = sorted(set(re.findall('\\{\\{([a-zA-Z0-9_]+)\\}\\}', rendered)))
    if unresolved:
        raise ValueError(f'unresolved prompt placeholders: {unresolved}')
    return rendered

def build_prompt(row: Mapping[str, Any], prompt_path: Path=DEFAULT_PROMPT_PATH) -> tuple[str, dict[str, Any], dict[str, Any]]:
    if not prompt_path.is_file():
        raise FileNotFoundError(f'S31 prompt does not exist: {prompt_path}')
    observable = observable_input(row)
    template = prompt_path.read_text(encoding='utf-8')
    rendered = render_prompt(template, observable)
    material = turn_material(row)
    return (rendered, observable, {'prompt_path': str(prompt_path.resolve()), 'prompt_file_sha256': sha256_file(prompt_path), 'rendered_prompt_sha256': sha256_text(rendered), 'placeholders': list(PLACEHOLDERS), 'current_observations_source': MATERIAL_COUNT_SOURCE, 'material': material, 'current_turn_observations_time_boundary': 'after current stored SERP is shown and current-turn observed clicks, before stop_label is used', 'does_not_include_current_serp': True, 'does_not_use_task_sufficiency': True})

def input_boundary_audit(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    observed_empty = 0
    unavailable = 0
    observed = 0
    current_in_history: list[str] = []
    leaked: list[str] = []
    for row in rows:
        target_id = sample_id(row)
        observable = observable_input(row)
        payload = json_pretty(observable)
        if any((key in payload for key in ('clicked_ranks', 'stop_label', 'context_text', 'session_query_count'))):
            leaked.append(target_id)
        for turn in observable['search_history']:
            if int(turn['turn_position']) >= int(row['turn_position']):
                current_in_history.append(target_id)
        status = observable['current_observations']['availability']
        if status == 'unavailable':
            unavailable += 1
        else:
            observed += 1
            if not observable['current_observations']['clicked_results']:
                observed_empty += 1
    return {'targets': len(rows), 'observed_current_turn': observed, 'observed_empty_clicked_results': observed_empty, 'unavailable_current_turn_observations': unavailable, 'unavailable_is_not_encoded_as_no_click': True, 'current_turn_in_history': current_in_history, 'label_or_future_leak_targets': leaked, 'uses_clicked_ranks_label': False, 'uses_row_clicked_ranks': False, 'uses_stop_label': False, 'uses_context_text': False, 'uses_session_length': False, 'uses_predicted_clicks': False, 'uses_c14_or_c30_outputs': False, 'uses_task_sufficiency_score': False, 'uses_previous_model_processing_effort': False, 'material_count_source': MATERIAL_COUNT_SOURCE, 'material_unit': MATERIAL_UNIT, 'material_scope': MATERIAL_SCOPE, 'current_observations_allowed_reason': "Existing stop protocol places the decision after the current stored SERP and after current-turn observed clicks. This method counts those clicked title/snippet items as this turn's new material. Historical clicks belong to search_history context and are not added into m_t."}
