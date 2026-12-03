from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

class DatasetAdapter(ABC):

    @abstractmethod
    def adapt(self, raw_path: Path, *, dataset_id: str, options: dict[str, Any]) -> list[dict[str, Any]]:
        """Convert source records to the unified dataset schema."""
