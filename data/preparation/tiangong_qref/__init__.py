
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Audited TianGong QRef dataset preparation."""
from data.preparation.tiangong_qref.adapter import PreparationResult, TiangongQrefAdapter, prepare_tiangong_records
__all__ = ['PreparationResult', 'TiangongQrefAdapter', 'prepare_tiangong_records']
