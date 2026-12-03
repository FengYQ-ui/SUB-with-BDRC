
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Dynamic information-need tracking for stop prediction.

This package implements the current paper stop method: original Dynamic
need-update plus raw STOP/CONTINUE. Pointer: configs/current_methods.json.
Does not modify Query or Click method configuration.
"""
from .data import PILOT_SESSION_IDS, load_qge2_rows, load_qge2_split, select_rows, split_audit
from .evaluate import evaluate_run, session_timing_categories
from .parser import parse_need_record, parse_stop_decision
__all__ = ['PILOT_SESSION_IDS', 'evaluate_run', 'load_qge2_rows', 'load_qge2_split', 'parse_need_record', 'parse_stop_decision', 'select_rows', 'session_timing_categories', 'split_audit']
