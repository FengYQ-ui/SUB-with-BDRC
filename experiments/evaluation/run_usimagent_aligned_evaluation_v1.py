from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any
PROJECT_ROOT = __import__('project_paths').ROOT
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from utils.io import read_jsonl, write_json, write_jsonl
from evaluation.metrics.usimagent_aligned_v1 import EvaluationIntegrityError, coverage_audit, evaluate_by_dataset, require_complete_coverage, target_key

def bertscore_factory(model_path: Path | None):
    if model_path is None:
        return None
    if not model_path.is_dir():
        raise FileNotFoundError(f'BERTScore model directory missing: {model_path}')
    try:
        from bert_score import BERTScorer, model2layers
    except ImportError as exc:
        raise RuntimeError('bert_score/torch/transformers runtime is unavailable') from exc
    scorer = BERTScorer(model_type=str(model_path), lang='zh', batch_size=1, num_layers=model2layers['bert-base-chinese'], idf=False, rescale_with_baseline=False)

    def score(predictions: list[str], references: list[str]) -> list[float]:
        _, _, f1 = scorer.score(predictions, references)
        return [float(value) for value in f1.tolist()]
    return score

def flatten_metrics(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset, modules in metrics.items():
        for module, views in modules.items():
            for view in ('strict_coverage', 'valid_only'):
                for name, value in views[view].items():
                    if isinstance(value, (str, int, float, bool)) or value is None:
                        rows.append({'dataset': dataset, 'module': module, 'view': view, 'metric': name, 'value': value})
    return rows

def main() -> int:
    parser = argparse.ArgumentParser(description='Offline USimAgent-aligned evaluator v1')
    parser.add_argument('--plan-dir', type=Path, required=True)
    parser.add_argument('--prediction-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--bert-model-path', type=Path)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite existing output: {output}')
    targets = read_jsonl(args.plan_dir.resolve() / 'final_target_manifest.jsonl')
    predictions = {module: read_jsonl(args.prediction_dir.resolve() / f'{module}_predictions.jsonl') for module in ('query', 'click', 'stop')}
    audit, actual = coverage_audit(targets, predictions)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'coverage_audit.json', audit)
    failed_rows = [{'kind': kind, 'key': key} for kind, keys in (('missing', audit['missing_keys']), ('extra', audit['extra_keys']), ('duplicate', audit['duplicate_keys']), ('request_hash_mismatch', audit['request_hash_mismatch_keys'])) for key in keys]
    for module, rows in predictions.items():
        for row in rows:
            if not row.get('parse_success'):
                failed_rows.append({'kind': 'parse_failure', 'key': '::'.join([module, str(row['dataset_id']), str(row['session_id']), str(row['turn_position'])])})
    write_jsonl(output / 'failed_or_missing_predictions.jsonl', failed_rows)
    try:
        require_complete_coverage(audit)
    except EvaluationIntegrityError:
        write_json(output / 'evaluation_status.json', {'status': 'failed_closed_before_metrics', 'reason': 'coverage_integrity_failure', 'api_calls': 0, 'llm_calls': 0, 'live_search_calls': 0})
        return 2
    references = {target_key(row): row for row in targets}
    bertscore = bertscore_factory(args.bert_model_path.resolve() if args.bert_model_path else None)
    metrics = evaluate_by_dataset(references, actual, bertscore=bertscore)
    write_json(output / 'metrics_by_dataset.json', metrics)
    for module in ('query', 'click', 'stop'):
        write_json(output / f'{module}_metrics.json', {dataset: values[module] for dataset, values in metrics.items()})
    diagnostic = {dataset: {module: values[module]['coverage'] for module in ('query', 'click', 'stop')} for dataset, values in metrics.items()}
    write_json(output / 'diagnostic_metrics.json', diagnostic)
    rows = flatten_metrics(metrics)
    with (output / 'metrics_by_dataset.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['dataset', 'module', 'view', 'metric', 'value'])
        writer.writeheader()
        writer.writerows(rows)
    summary = '# Offline evaluation summary\n\nMetrics are reported separately for TianGong and THUIR. `strict_coverage` retains parse failures using the frozen conservative imputations; `valid_only` is always accompanied by coverage counts. Combined micro metrics are not a primary result.\n'
    (output / 'evaluation_summary.md').write_text(summary, encoding='utf-8', newline='\n')
    write_json(output / 'evaluation_status.json', {'status': 'complete', 'bertscore': 'computed' if bertscore else 'not_computed_model_runtime_not_supplied', 'api_calls': 0, 'llm_calls': 0, 'live_search_calls': 0})
    print(json.dumps({'status': 'complete', 'output': str(output), 'datasets': sorted(metrics), 'api_calls': 0}, ensure_ascii=False, indent=2))
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
