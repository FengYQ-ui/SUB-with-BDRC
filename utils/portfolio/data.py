
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Frozen query data loader extracted unchanged from the historical runner."""
from typing import Any
from utils.portfolio.common import IMPL
from utils.io import read_jsonl
from simulation.click.transfer_replay import DATASETS, FROZEN_CLICK_MANIFEST, index_unified_rows, unified_sample_id, convert_unified_to_c30
EXPECTED_QUERY = {'thuir': 399, 'tiangong': 294}

def load_query_rows(dataset_key: str) -> list[dict[str, Any]]:
    spec = DATASETS[dataset_key]
    targets = [row for row in read_jsonl(FROZEN_CLICK_MANIFEST) if row.get('dataset_id') == spec['dataset_id'] and row.get('module') == 'query']
    unified_by_id, _audit = index_unified_rows(spec['unified_path'])
    rows = []
    for target in targets:
        unified = unified_by_id.get(unified_sample_id(target))
        if unified is None:
            raise ValueError(f'query target missing from adapter: {unified_sample_id(target)}')
        legacy = convert_unified_to_c30(unified)
        if str(legacy['current_query']) != str(target['reference_query']):
            raise ValueError(f"{unified_sample_id(target)} current_query {legacy['current_query']!r} != reference_query {target['reference_query']!r}")
        rows.append(legacy)
    if len(rows) != EXPECTED_QUERY[dataset_key]:
        raise ValueError(f'{dataset_key} query targets {len(rows)} != {EXPECTED_QUERY[dataset_key]}')
    return rows
