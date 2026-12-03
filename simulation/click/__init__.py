
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""C30 opening-score click simulation with a position term."""
from simulation.click.decision import apply_decision, decision_score
from simulation.click.response_parser import parse_response
from simulation.click.prompt_builder import DEFAULT_PROMPT_PATH, build_prompt, observable_input
__all__ = ['DEFAULT_PROMPT_PATH', 'apply_decision', 'build_prompt', 'decision_score', 'observable_input', 'parse_response']
