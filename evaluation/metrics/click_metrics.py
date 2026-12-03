from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from typing import Any

def safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0

def set_f1(predicted: set[int], true: set[int]) -> float:
    precision = safe_div(len(predicted & true), len(predicted))
    recall = safe_div(len(predicted & true), len(true))
    return safe_div(2 * precision * recall, precision + recall)

def rank_bucket(rank: int) -> str:
    return 'rank1_3' if rank <= 3 else 'rank4_5' if rank <= 5 else 'rank6_plus'

def click_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    tp = tn = fp = fn = 0
    set_f1s: list[float] = []
    pred_counts: list[int] = []
    true_counts: list[int] = []
    rank_counts = {name: {'tp': 0, 'tn': 0, 'fp': 0, 'fn': 0} for name in ('rank1_3', 'rank4_5', 'rank6_plus')}
    for record in records:
        visible = set(record['visible_ranks'])
        pred = set(record['predicted_clicks'])
        true = set(record['true_clicks'])
        if not pred.issubset(visible) or not true.issubset(visible):
            raise ValueError('Click prediction/label outside visible ranks')
        pred_counts.append(len(pred))
        true_counts.append(len(true))
        set_f1s.append(set_f1(pred, true))
        for rank in visible:
            p, t = (rank in pred, rank in true)
            key = 'tp' if p and t else 'fp' if p else 'fn' if t else 'tn'
            if key == 'tp':
                tp += 1
            elif key == 'fp':
                fp += 1
            elif key == 'fn':
                fn += 1
            else:
                tn += 1
            rank_counts[rank_bucket(rank)][key] += 1
    precision, recall = (safe_div(tp, tp + fp), safe_div(tp, tp + fn))
    specificity = safe_div(tn, tn + fp)
    den = len(records)
    rank_metrics: dict[str, Any] = {}
    for name, counts in rank_counts.items():
        p = safe_div(counts['tp'], counts['tp'] + counts['fp'])
        r = safe_div(counts['tp'], counts['tp'] + counts['fn'])
        rank_metrics[name] = {**counts, 'accuracy': safe_div(counts['tp'] + counts['tn'], sum(counts.values())), 'precision': p, 'recall': r, 'f1': safe_div(2 * p * r, p + r), 'false_positives': counts['fp']}
    return {'n': den, 'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn, 'confusion': {'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn}, 'accuracy': safe_div(tp + tn, tp + tn + fp + fn), 'balanced_accuracy': (recall + specificity) / 2, 'precision': precision, 'recall': recall, 'specificity': specificity, 'f1': safe_div(2 * precision * recall, precision + recall), 'clicked_set_f1': safe_div(sum(set_f1s), den), 'average_predicted_clicks': safe_div(sum(pred_counts), den), 'average_true_clicks': safe_div(sum(true_counts), den), 'click_count_mae': safe_div(sum((abs(p - t) for p, t in zip(pred_counts, true_counts))), den), 'exact_click_count_accuracy': safe_div(sum((p == t for p, t in zip(pred_counts, true_counts))), den), 'over_click_rate': safe_div(sum((p > t for p, t in zip(pred_counts, true_counts))), den), 'under_click_rate': safe_div(sum((p < t for p, t in zip(pred_counts, true_counts))), den), 'no_click_prediction_rate': safe_div(sum((p == 0 for p in pred_counts)), den), 'rank_diagnostics': rank_metrics, 'rank6_plus_false_positives': rank_metrics['rank6_plus']['fp'], 'parse_success_rate': safe_div(sum((bool(record.get('parse_success')) for record in records)), den), 'invalid_rank_rate': 0.0, 'duplicate_rank_rate': 0.0, 'consistency_success_rate': 1.0}
