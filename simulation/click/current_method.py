from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Load the current paper click method from configs/current_methods.json.

Historical C25 replay and the UserStudy A20 WP-R transfer entry do not use
this loader. Their modules are labeled as historical.
"""
import json
from pathlib import Path
from typing import Any
POINTER_RELATIVE = Path('configs') / 'current_methods.json'
METHOD_ID = 'click_wp_final_v1'

def load_current_click_method(root: Path) -> dict[str, Any]:
    path = root / POINTER_RELATIVE
    payload = json.loads(path.read_text(encoding='utf-8'))
    click = payload['click']
    if click.get('method') != METHOD_ID:
        raise ValueError(f"click pointer is {click.get('method')}, expected {METHOD_ID}")
    datasets = click['datasets']
    for name in ('thuir', 'tiangong'):
        item = datasets[name]
        if float(item['gamma']) < 0:
            raise ValueError(f'{name} gamma must be >= 0')
    if click.get('need_record_not_used') is not True:
        raise ValueError('current click method must not consume need records')
    return click
