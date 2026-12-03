from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from collections import defaultdict
from typing import Any

def safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0

def stop_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        pred, true = (int(record['predicted_stop']), int(record['true_stop']))
        tp += pred == 1 and true == 1
        fp += pred == 1 and true == 0
        fn += pred == 0 and true == 1
        tn += pred == 0 and true == 0
        by_session[str(record['session_id'])].append(record)
    precision, recall = (safe_div(tp, tp + fp), safe_div(tp, tp + fn))
    timing: list[dict[str, Any]] = []
    for session_id, items in sorted(by_session.items()):
        ordered = sorted(items, key=lambda item: int(item['turn_position']))
        true_positions = [int(item['turn_position']) for item in ordered if int(item['true_stop']) == 1]
        true_pos = true_positions[0] if true_positions else int(ordered[-1]['turn_position'])
        pred_positions = [int(item['turn_position']) for item in ordered if int(item['predicted_stop']) == 1]
        pred_pos = pred_positions[0] if pred_positions else None
        effective = pred_pos if pred_pos is not None else true_pos + 1
        timing.append({'session_id': session_id, 'true_stop_turn': true_pos, 'predicted_stop_turn': pred_pos, 'exact_timing': pred_pos == true_pos, 'timing_error': abs(effective - true_pos), 'early_stop': pred_pos is not None and pred_pos < true_pos, 'late_stop': pred_pos is None or pred_pos > true_pos})
    den, timing_den = (len(records) or 1, len(timing) or 1)
    return {'n': len(records), 'accuracy': safe_div(tp + tn, tp + fp + fn + tn), 'precision': precision, 'recall': recall, 'f1': safe_div(2 * precision * recall, precision + recall), 'predicted_stop_rate': safe_div(tp + fp, den), 'true_stop_rate': safe_div(tp + fn, den), 'exact_timing': sum((item['exact_timing'] for item in timing)), 'exact_timing_match_rate': safe_div(sum((item['exact_timing'] for item in timing)), timing_den), 'timing_error': safe_div(sum((item['timing_error'] for item in timing)), timing_den), 'early_stop': sum((item['early_stop'] for item in timing)), 'late_stop': sum((item['late_stop'] for item in timing)), 'early_stop_rate': safe_div(sum((item['early_stop'] for item in timing)), timing_den), 'late_stop_rate': safe_div(sum((item['late_stop'] for item in timing)), timing_den), 'parse_success_rate': safe_div(sum((bool(item.get('parse_success')) for item in records)), den), 'session_timing_n': len(timing), 'session_timing_examples': timing}
