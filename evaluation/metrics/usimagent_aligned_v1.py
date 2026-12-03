from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from typing import Any
from evaluation.metrics.query_metrics import token_overlap, unicode_tokens
MODULES = ('query', 'click', 'stop')

class EvaluationIntegrityError(RuntimeError):

    def __init__(self, audit: dict[str, Any]):
        super().__init__(f"Prediction/target integrity gate failed: missing={audit['totals']['missing']}, extra={audit['totals']['extra']}, duplicates={audit['totals']['duplicates']}, request_hash_mismatch={audit['totals']['request_hash_mismatch']}")
        self.audit = audit

def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0

def target_key(record: Mapping[str, Any]) -> tuple[str, str, str, int]:
    return (str(record['module']), str(record['dataset_id']), str(record['session_id']), int(record['turn_position']))

def prediction_key(module: str, record: Mapping[str, Any]) -> tuple[str, str, str, int]:
    return (module, str(record['dataset_id']), str(record['session_id']), int(record['turn_position']))

def coverage_audit(targets: Iterable[Mapping[str, Any]], predictions: Mapping[str, Iterable[Mapping[str, Any]]]) -> tuple[dict[str, Any], dict[tuple[str, str, str, int], Mapping[str, Any]]]:
    target_rows = list(targets)
    expected: dict[tuple[str, str, str, int], Mapping[str, Any]] = {}
    for row in target_rows:
        key = target_key(row)
        if key in expected:
            raise ValueError(f'Duplicate target manifest key: {key}')
        expected[key] = row
    actual: dict[tuple[str, str, str, int], Mapping[str, Any]] = {}
    duplicates: list[str] = []
    for module in MODULES:
        for row in predictions.get(module, []):
            key = prediction_key(module, row)
            if key in actual:
                duplicates.append('::'.join(map(str, key)))
            else:
                actual[key] = row
    expected_keys, actual_keys = (set(expected), set(actual))
    missing = sorted(('::'.join(map(str, key)) for key in expected_keys - actual_keys))
    extra = sorted(('::'.join(map(str, key)) for key in actual_keys - expected_keys))
    hash_mismatch: list[str] = []
    for key in expected_keys & actual_keys:
        expected_hash = str(expected[key]['request_hash'])
        actual_hash = str(actual[key].get('request_hash') or '')
        if expected_hash != actual_hash:
            hash_mismatch.append('::'.join(map(str, key)))
    per_dataset: dict[str, dict[str, Any]] = defaultdict(lambda: {module: {'theoretical_targets': 0, 'prediction_records': 0, 'parse_success': 0, 'parse_failure': 0, 'missing': 0, 'extra': 0, 'actual_metric_denominator_strict': 0, 'actual_metric_denominator_valid_only': 0} for module in MODULES})
    for key in expected_keys:
        module, dataset, _, _ = key
        per_dataset[dataset][module]['theoretical_targets'] += 1
        per_dataset[dataset][module]['actual_metric_denominator_strict'] += 1
        row = actual.get(key)
        if row is None:
            per_dataset[dataset][module]['missing'] += 1
        else:
            per_dataset[dataset][module]['prediction_records'] += 1
            if bool(row.get('parse_success')):
                per_dataset[dataset][module]['parse_success'] += 1
                per_dataset[dataset][module]['actual_metric_denominator_valid_only'] += 1
            else:
                per_dataset[dataset][module]['parse_failure'] += 1
    for key in actual_keys - expected_keys:
        module, dataset, _, _ = key
        per_dataset[dataset][module]['extra'] += 1
    audit = {'schema_version': 'USIMAGENT_ALIGNED_COVERAGE_AUDIT_v1', 'status': 'pass' if not (missing or extra or duplicates or hash_mismatch) else 'fail_closed', 'totals': {'theoretical_targets': len(expected), 'prediction_records': len(actual), 'missing': len(missing), 'extra': len(extra), 'duplicates': len(duplicates), 'request_hash_mismatch': len(hash_mismatch), 'parse_failure': sum((not bool(row.get('parse_success')) for row in actual.values()))}, 'by_dataset': dict(per_dataset), 'missing_keys': missing, 'extra_keys': extra, 'duplicate_keys': sorted(duplicates), 'request_hash_mismatch_keys': sorted(hash_mismatch)}
    return (audit, actual)

def require_complete_coverage(audit: dict[str, Any]) -> None:
    if audit['status'] != 'pass':
        raise EvaluationIntegrityError(audit)

def _modified_precision(reference: str, hypothesis: str, order: int) -> tuple[int, int]:
    hypothesis_ngrams = Counter((tuple(hypothesis[index:index + order]) for index in range(max(0, len(hypothesis) - order + 1))))
    reference_ngrams = Counter((tuple(reference[index:index + order]) for index in range(max(0, len(reference) - order + 1))))
    clipped = sum((hypothesis_ngrams & reference_ngrams).values())
    return (clipped, max(1, sum(hypothesis_ngrams.values())))

def usimagent2_bleu(reference: Any, hypothesis: Any) -> float:
    """Reproduce evaluate_tools.bleu: char sequence, BLEU-2, method1 smoothing."""
    ref, hyp = (str(reference or ''), str(hypothesis or ''))
    if not hyp:
        return 0.0
    log_score = 0.0
    for order in (1, 2):
        numerator, denominator = _modified_precision(ref, hyp, order)
        precision = numerator / denominator if numerator else 0.1 / denominator
        log_score += 0.5 * math.log(precision)
    brevity_penalty = 1.0 if len(hyp) > len(ref) else math.exp(1.0 - safe_div(len(ref), len(hyp)))
    return brevity_penalty * math.exp(log_score)

def syntactic_operation(previous: Any, current: Any) -> str:
    prev, now = (set(unicode_tokens(previous)), set(unicode_tokens(current)))
    if prev == now:
        return 'repeat'
    if prev and prev < now:
        return 'add'
    if now and now < prev:
        return 'delete'
    if prev & now:
        return 'change'
    return 'other'

def _binary_metrics(true_values: list[int], pred_values: list[int]) -> dict[str, Any]:
    tp = sum((t == 1 and p == 1 for t, p in zip(true_values, pred_values)))
    tn = sum((t == 0 and p == 0 for t, p in zip(true_values, pred_values)))
    fp = sum((t == 0 and p == 1 for t, p in zip(true_values, pred_values)))
    fn = sum((t == 1 and p == 0 for t, p in zip(true_values, pred_values)))
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    return {'n': len(true_values), 'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn, 'accuracy': safe_div(tp + tn, len(true_values)), 'precision': precision, 'recall': recall, 'f1': safe_div(2 * precision * recall, precision + recall), 'zero_division_policy': 'return_0'}

def query_metrics(records: list[dict[str, Any]], *, bertscore: Callable[[list[str], list[str]], list[float]] | None=None) -> dict[str, Any]:
    details: list[dict[str, Any]] = []
    for record in records:
        reference = str(record['reference_query'] or '')
        prediction = str(record.get('predicted_query') or '')
        overlap = token_overlap(prediction, reference)
        reference_operation = syntactic_operation(record['previous_query'], reference)
        predicted_operation = str(record.get('predicted_operation') or '').lower()
        pred_tokens, ref_tokens = (set(unicode_tokens(prediction)), set(unicode_tokens(reference)))
        union = pred_tokens | ref_tokens
        jaccard = safe_div(len(pred_tokens & ref_tokens), len(union))
        details.append({'bleu': usimagent2_bleu(reference, prediction), **overlap, 'operation_consistent': predicted_operation == reference_operation, 'operation_available': predicted_operation in {'add', 'delete', 'change', 'repeat', 'other'}, 'wrong_aspect_lexical_proxy': jaccard < 0.2, 'low_score_catastrophe': overlap['overlap_f1'] < 0.2, 'reference': reference, 'prediction': prediction})
    bert_values: list[float] | None = None
    if bertscore is not None and details:
        bert_values = bertscore([item['prediction'] for item in details], [item['reference'] for item in details])
        if len(bert_values) != len(details):
            raise ValueError('BERTScore result count mismatch')
    den = len(details)
    operation_den = sum((item['operation_available'] for item in details))
    return {'n': den, 'bleu': safe_div(sum((item['bleu'] for item in details)), den), 'bleu_definition': 'NLTK sentence_bleu equivalent; character sequence; weights=(0.5,0.5,0,0); SmoothingFunction.method1', 'bertscore_f1': safe_div(sum(bert_values or []), len(bert_values or [])) if bert_values is not None else None, 'bertscore_status': 'computed' if bert_values is not None else 'not_computed_model_unavailable', 'overlap_precision': safe_div(sum((item['overlap_precision'] for item in details)), den), 'overlap_recall': safe_div(sum((item['overlap_recall'] for item in details)), den), 'overlap_f1': safe_div(sum((item['overlap_f1'] for item in details)), den), 'operation_consistency': safe_div(sum((item['operation_consistent'] for item in details)), operation_den), 'operation_denominator': operation_den, 'wrong_aspect_rate': safe_div(sum((item['wrong_aspect_lexical_proxy'] for item in details)), den), 'wrong_aspect_definition': 'lexical Jaccard(prediction, reference) < 0.2; not semantic task-aspect annotation', 'low_score_catastrophe_count': sum((item['low_score_catastrophe'] for item in details)), 'low_score_catastrophe_definition': 'token_overlap_f1 < 0.2, frozen before formal evaluation'}

def _turn_set_metrics(pred: set[int], true: set[int]) -> tuple[float, float, float]:
    precision = 1.0 if not pred and (not true) else safe_div(len(pred & true), len(pred))
    recall = 1.0 if not pred and (not true) else safe_div(len(pred & true), len(true))
    return (precision, recall, safe_div(2 * precision * recall, precision + recall))

def click_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    true_binary: list[int] = []
    pred_binary: list[int] = []
    turn_values: list[tuple[float, float, float]] = []
    true_counts: list[int] = []
    pred_counts: list[int] = []
    zero_true = zero_correct = 0
    for record in records:
        visible = set(range(1, int(record['serp_depth']) + 1))
        true = set(map(int, record['reference_clicks']))
        pred = set(map(int, record.get('predicted_clicks') or []))
        if not true.issubset(visible) or not pred.issubset(visible):
            raise ValueError('Click rank outside stored SERP')
        true_binary.extend((int(rank in true) for rank in sorted(visible)))
        pred_binary.extend((int(rank in pred) for rank in sorted(visible)))
        turn_values.append(_turn_set_metrics(pred, true))
        true_counts.append(len(true))
        pred_counts.append(len(pred))
        if not true:
            zero_true += 1
            zero_correct += not pred
    main = _binary_metrics(true_binary, pred_binary)
    den = len(records)
    return {**main, 'input_unit': 'stored_SERP_result_binary', 'aggregation': 'micro_over_all_visible_results', 'candidate_results': len(true_binary), 'turns': den, 'turn_set_precision_macro': safe_div(sum((value[0] for value in turn_values)), den), 'turn_set_recall_macro': safe_div(sum((value[1] for value in turn_values)), den), 'turn_set_f1_macro': safe_div(sum((value[2] for value in turn_values)), den), 'average_true_clicks': safe_div(sum(true_counts), den), 'average_predicted_clicks': safe_div(sum(pred_counts), den), 'true_zero_click_turns': zero_true, 'zero_click_turn_identification_rate': safe_div(zero_correct, zero_true), 'zero_click_turn_policy': 'retained; empty/empty turn precision=recall=F1=1 for turn-level macro'}

def stop_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    main = _binary_metrics([int(record['reference_stop']) for record in records], [int(record.get('predicted_stop') or 0) for record in records])
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record['session_id'])].append(record)
    timing: list[dict[str, Any]] = []
    timing_ineligible_sessions = 0
    for session_id, items in grouped.items():
        ordered = sorted(items, key=lambda item: int(item['turn_position']))
        true_positions = [int(item['turn_position']) for item in ordered if int(item['reference_stop']) == 1]
        if not true_positions:
            timing_ineligible_sessions += 1
            continue
        if len(true_positions) != 1 or true_positions[0] != max((int(item['turn_position']) for item in ordered)):
            raise ValueError(f'Session must have one final reference stop: {session_id}')
        predicted = [int(item['turn_position']) for item in ordered if int(item.get('predicted_stop') or 0) == 1]
        first = predicted[0] if predicted else None
        true_position = true_positions[0]
        timing.append({'first_predicted_stop': first, 'true_stop': true_position, 'depth_error': first - true_position if first is not None else 1, 'early': first is not None and first < true_position, 'late': first is None or first > true_position, 'multiple_predicted_stops': len(predicted) > 1})
    return {**main, 'input_unit': 'turn_binary', 'positive_definition': 'reference_stop=true on the final logged turn', 'predicted_stop_rate': safe_div(sum((int(record.get('predicted_stop') or 0) for record in records)), len(records)), 'sessions': len(timing), 'timing_eligible_sessions': len(timing), 'timing_ineligible_sessions': timing_ineligible_sessions, 'early_stop_sessions': sum((item['early'] for item in timing)), 'late_stop_sessions': sum((item['late'] for item in timing)), 'multiple_predicted_stop_sessions': sum((item['multiple_predicted_stops'] for item in timing)), 'mean_first_stop_depth_error': safe_div(sum((item['depth_error'] for item in timing)), len(timing)), 'timing_policy': 'use first predicted stop; no predicted stop has signed depth error +1; never truncate logged sequence'}

def evaluate_by_dataset(references: Mapping[tuple[str, str, str, int], Mapping[str, Any]], predictions: Mapping[tuple[str, str, str, int], Mapping[str, Any]], *, bertscore: Callable[[list[str], list[str]], list[float]] | None=None) -> dict[str, Any]:
    datasets = sorted({key[1] for key in references})
    output: dict[str, Any] = {}
    for dataset in datasets:
        module_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for key, reference in references.items():
            module, dataset_id, session_id, position = key
            if dataset_id != dataset:
                continue
            prediction = predictions[key]
            valid = bool(prediction.get('parse_success'))
            common = {'session_id': session_id, 'turn_position': position, 'parse_success': valid}
            if module == 'query':
                common.update({'reference_query': reference['reference_query'], 'previous_query': reference['previous_query'], 'predicted_query': prediction.get('predicted_query') if valid else '', 'predicted_operation': prediction.get('predicted_operation') if valid else None})
            elif module == 'click':
                common.update({'serp_depth': reference['serp_depth'], 'reference_clicks': reference['reference_clicks'], 'predicted_clicks': prediction.get('predicted_clicks') if valid else []})
            else:
                common.update({'reference_stop': reference['reference_stop'], 'predicted_stop': prediction.get('predicted_stop') if valid else 0})
            module_records[module].append(common)
        output[dataset] = {}
        for module, metric_fn in (('query', lambda values: query_metrics(values, bertscore=bertscore)), ('click', click_metrics), ('stop', stop_metrics)):
            strict = module_records[module]
            valid = [record for record in strict if record['parse_success']]
            output[dataset][module] = {'strict_coverage': metric_fn(strict), 'valid_only': metric_fn(valid), 'coverage': {'theoretical_targets': len(strict), 'parse_success': len(valid), 'parse_failure': len(strict) - len(valid), 'strict_denominator': len(strict), 'valid_only_denominator': len(valid), 'strict_failure_imputation': {'query': 'empty string', 'click': 'empty click set', 'stop': 'continue (0)'}[module]}}
    return output
