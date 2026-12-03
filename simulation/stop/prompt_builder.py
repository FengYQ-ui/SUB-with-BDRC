from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Render the frozen need-tracking and need-conditioned stop prompts."""
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from utils.hashing import sha256_file, sha256_json, sha256_text
from data.prompt_views import json_pretty
from simulation.stop.encoding import prompt_leak_hits
ROOT = __import__('project_paths').ROOT
NEED_PROMPT_PATH = ROOT / 'prompt/stop/need_tracking_v1.-s35.txt'
STOP_PROMPT_PATH = ROOT / 'prompt/stop/need_conditioned_stop_v1-s35.txt'
NEED_PLACEHOLDERS = ('task_description', 'query_click_history', 'previous_need_state')
STOP_PLACEHOLDERS = ('task_description', 'query_click_history', 'current_serp', 'current_clicks', 'current_need_state')
TEXT_KEYS = {'task_description'}

def _placeholder_re(keys: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile('\\{(' + '|'.join(keys) + ')\\}')

def render_prompt(template: str, observable: Mapping[str, Any], placeholders: tuple[str, ...]) -> str:
    missing = [key for key in placeholders if key not in observable]
    if missing:
        raise ValueError(f'missing prompt fields: {missing}')

    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        value = observable[key]
        if key in TEXT_KEYS:
            return str(value)
        return json_pretty(value)
    rendered = _placeholder_re(placeholders).sub(replace, template)
    leftover = _placeholder_re(placeholders).findall(rendered)
    if leftover:
        raise ValueError(f'unresolved prompt placeholders: {leftover}')
    leaks = prompt_leak_hits(rendered)
    if leaks:
        raise ValueError(f'rendered prompt contains leak markers: {leaks}')
    return rendered

def prompt_meta(path: Path, rendered: str, observable: Mapping[str, Any]) -> dict[str, Any]:
    return {'prompt_path': str(path.resolve()), 'prompt_file_sha256': sha256_file(path), 'rendered_prompt_sha256': sha256_text(rendered), 'input_sha256': sha256_json(observable), 'prompt_filename': path.name}

def inspect_stop_prompt_contract(path: Path=STOP_PROMPT_PATH) -> dict[str, Any]:
    text = path.read_text(encoding='utf-8')
    has_current_need_state = '{current_need_state}' in text
    has_old_current_need_placeholder = '{current_need}' in text and '{current_need_state}' not in text
    mentions_new_fields = all((token in text for token in ('inferred need', 'expected answer', 'current focus')))
    has_null_instruction = 'When the record is null' in text
    return {'path': str(path.resolve()), 'sha256': sha256_file(path), 'uses_current_need_state_placeholder': has_current_need_state, 'uses_old_current_need_placeholder_only': has_old_current_need_placeholder, 'mentions_session_need_or_equivalent': 'inferred need' in text, 'mentions_expected_answer': 'expected answer' in text, 'mentions_current_focus': 'current focus' in text, 'null_record_instruction_present': has_null_instruction, 'adapter_version_required': has_old_current_need_placeholder and (not has_current_need_state), 'new_field_language_present': mentions_new_fields, 'prompt_rewritten': False, 'note': 'The stop prompt already consumes current_need_state and refers to inferred need, expected answer, and current focus. It already tells the model to interpret the history directly when the record is null. No old current_need-only schema was found, so no adapted prompt copy was written.'}

def build_need_prompt(observable: Mapping[str, Any], path: Path=NEED_PROMPT_PATH) -> tuple[str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f'need prompt does not exist: {path}')
    rendered = render_prompt(path.read_text(encoding='utf-8'), observable, NEED_PLACEHOLDERS)
    return (rendered, prompt_meta(path, rendered, observable))

def build_stop_prompt(observable: Mapping[str, Any], path: Path=STOP_PROMPT_PATH) -> tuple[str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f'stop prompt does not exist: {path}')
    rendered = render_prompt(path.read_text(encoding='utf-8'), observable, STOP_PLACEHOLDERS)
    return (rendered, prompt_meta(path, rendered, observable))
