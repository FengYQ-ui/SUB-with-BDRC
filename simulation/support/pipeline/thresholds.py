from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from typing import Any
from simulation.support.legacy_click.selector import select_by_threshold, threshold_selection_key
from evaluation.metrics.click_metrics import click_metrics
from evaluation.metrics.stop_metrics import stop_metrics

def tune_click_threshold(bases: list[dict[str, Any]], rows_by_id: dict[str, dict[str, Any]], candidates: list[int]) -> tuple[int, list[dict[str, Any]]]:
    reports: list[dict[str, Any]] = []
    for threshold in candidates:
        metric_rows = []
        for base in bases:
            selected = select_by_threshold(base['stage1_output'], base['stage2_output'], base['visible_ranks'], threshold)
            metric_rows.append({'visible_ranks': base['visible_ranks'], 'predicted_clicks': selected['final_clicks'], 'true_clicks': rows_by_id[base['sample_id']]['clicked_ranks'], 'parse_success': True})
        metrics = click_metrics(metric_rows)
        reports.append({'threshold': threshold, 'metrics': metrics})
    best = max(reports, key=lambda item: threshold_selection_key(item['metrics'], int(item['threshold'])))
    return (int(best['threshold']), reports)

def tune_stop_threshold(bases: list[dict[str, Any]], rows_by_id: dict[str, dict[str, Any]], candidates: list[float]) -> tuple[float, list[dict[str, Any]]]:
    reports: list[dict[str, Any]] = []
    for threshold in candidates:
        metric_rows = [{**base, 'predicted_stop': int(float(base['s4_score']) >= threshold), 'true_stop': rows_by_id[base['sample_id']]['stop_label'], 'parse_success': True} for base in bases]
        metrics = stop_metrics(metric_rows)
        reports.append({'threshold': threshold, 'metrics': metrics})
    best = max(reports, key=lambda item: (float(item['metrics']['f1']), float(item['metrics']['exact_timing_match_rate']), -float(item['metrics']['timing_error']), -float(item['threshold'])))
    return (float(best['threshold']), reports)
