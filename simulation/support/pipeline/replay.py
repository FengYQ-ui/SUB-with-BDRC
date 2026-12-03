from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from pathlib import Path
from typing import Any
from simulation.support.legacy_click.parser import effective_raw_response
from utils.io import read_jsonl

class ReplayDataMissingError(RuntimeError):
    pass

def _paths(value: Any) -> list[Path]:
    if isinstance(value, (str, Path)):
        return [Path(value)]
    return [Path(item) for item in value or []]

def _require_paths(paths: list[Path], label: str) -> None:
    if not paths:
        raise ReplayDataMissingError(f'Replay source is not configured for {label}')
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise ReplayDataMissingError(f'Replay source files do not exist for {label}: {missing}')

def require_sample_ids(records: dict[str, Any], sample_ids: list[str], label: str) -> None:
    missing = [sample_id for sample_id in sample_ids if sample_id not in records]
    if missing:
        preview = ', '.join(missing[:5])
        raise ReplayDataMissingError(f'Replay source for {label} is missing {len(missing)} samples (first: {preview}). Replay never fabricates responses.')

def load_query_replay(spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    paths = _paths(spec.get('paths'))
    _require_paths(paths, 'query')
    records: dict[str, dict[str, Any]] = {}
    for path in paths:
        for item in read_jsonl(path):
            if item.get('pipeline') not in {None, 'syntax_only_query'}:
                continue
            raw = str(item.get('raw_response') or '')
            records[str(item['sample_id'])] = {'raw_response': raw, 'source': str(path), 'source_record': item}
    return records

def load_click_replay(spec: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    if spec.get('format') == 'dataset_run':
        paths = _paths(spec.get('paths'))
        _require_paths(paths, 'click')
        stage1: dict[str, dict[str, Any]] = {}
        stage2: dict[str, dict[str, Any]] = {}
        for path in paths:
            for item in read_jsonl(path):
                sid = str(item['sample_id'])
                if item.get('stage1'):
                    stage1[sid] = {'raw_response': item['stage1']['raw_response'], 'source': str(path)}
                if item.get('stage2'):
                    stage2[sid] = {'raw_response': item['stage2']['raw_response'], 'source': str(path)}
        return (stage1, stage2)
    paths1 = _paths(spec.get('stage1_paths'))
    paths2 = _paths(spec.get('stage2_paths'))
    _require_paths(paths1, 'click stage 1')
    _require_paths(paths2, 'click stage 2')
    stage1 = {str(item['sample_id']): {'raw_response': effective_raw_response(item), 'source': str(path), 'source_record': item} for path in paths1 for item in read_jsonl(path)}
    stage2 = {str(item['sample_id']): {'raw_response': effective_raw_response(item), 'source': str(path), 'source_record': item} for path in paths2 for item in read_jsonl(path)}
    return (stage1, stage2)

def load_stop_replay(spec: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    paths = _paths(spec.get('paths'))
    _require_paths(paths, 'stop')
    if spec.get('format') == 'dataset_run':
        return {str(item['sample_id']): {name: value for name, value in item.items() if name in {'original_stop', 'no_progress_stop', 'auxiliary_click'}} for path in paths for item in read_jsonl(path)}
    by_sample: dict[str, dict[str, dict[str, Any]]] = {}
    aliases = {('syntax_only_original_click_stop', 'stop'): 'original_stop', ('syntax_only_c14_original_s2d_no_progress', 'stop'): 'no_progress_stop', ('shared_original_c14_click', 'click'): 'auxiliary_click'}
    for path in paths:
        for item in read_jsonl(path):
            name = aliases.get((str(item.get('pipeline')), str(item.get('module'))))
            if name:
                by_sample.setdefault(str(item['sample_id']), {})[name] = item
    return by_sample
