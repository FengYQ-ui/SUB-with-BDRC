from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import csv
from pathlib import Path
from typing import Any
from utils.io import read_jsonl
CSV_FIELDS = ['synthetic', 'target_id', 'session_id', 'turn_position', 'rank', 'display_position', 'opening_score', 'need_match', 'opening_reason', 'history_effect', 'alpha_times_s', 'minus_beta_ln_i', 'b', 'decision_score', 'threshold', 'click', 'clicked_ranks']

def export_predictions(predictions: list[dict[str, Any]], output_path: Path) -> None:
    rows: list[dict[str, Any]] = []
    for prediction in predictions:
        selected = '|'.join((str(rank) for rank in prediction.get('clicked_ranks') or []))
        synthetic = int(bool(prediction.get('synthetic') or prediction.get('not_an_experimental_result')))
        for item in prediction.get('per_result') or []:
            rows.append({'synthetic': synthetic, 'target_id': prediction.get('target_id'), 'session_id': prediction.get('session_id'), 'turn_position': prediction.get('turn_position'), 'rank': item.get('rank'), 'display_position': item.get('display_position'), 'opening_score': item.get('opening_score'), 'need_match': item.get('need_match'), 'opening_reason': item.get('opening_reason'), 'history_effect': item.get('history_effect'), 'alpha_times_s': item.get('alpha_times_s'), 'minus_beta_ln_i': item.get('minus_beta_ln_i'), 'b': item.get('b'), 'decision_score': item.get('decision_score'), 'threshold': item.get('threshold'), 'click': int(bool(item.get('click'))), 'clicked_ranks': selected})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

def export_run(predictions_path: Path, output_dir: Path) -> dict[str, Any]:
    predictions = read_jsonl(predictions_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / 'c30_result_scores.csv'
    export_predictions(predictions, result_path)
    return {'results': str(result_path), 'targets': len(predictions), 'synthetic_targets': sum((1 for item in predictions if item.get('synthetic') or item.get('not_an_experimental_result')))}
