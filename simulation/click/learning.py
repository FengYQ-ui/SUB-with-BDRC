from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
import numpy as np
from scipy.optimize import minimize
from simulation.click.decision import METHOD, SCORING_VERSION, apply_decision, degeneracy_report
from simulation.click.prompt_builder import canonical_visible_ranks, rank_position_map
from utils.hashing import sha256_json
from utils.io import read_json, write_json
from evaluation.metrics.click_metrics import click_metrics
C_CANDIDATES = (0.1, 1.0, 10.0)
OUTER_FOLDS = 5
INNER_FOLDS = 4
ALLOWED_PARAMETER_STATUS = {'fitted_development_nested_oof_v1'}
ZERO_TOL = 1e-12
MAXITER = 400
VARIANTS = {'B0': {'alpha_nonneg': True, 'beta_nonneg': True, 'beta_fixed': 0.0}, 'B1': {'alpha_nonneg': False, 'beta_nonneg': False, 'beta_fixed': None}, 'C30': {'alpha_nonneg': True, 'beta_nonneg': True, 'beta_fixed': None}}

class UnfittedParametersError(RuntimeError):
    """Official C30 scoring requires a fitted development parameter file."""

class IncompleteCoverageError(RuntimeError):
    """Parsed LLM outputs do not cover the required split targets."""

    def __init__(self, message: str, audit: dict[str, Any] | None=None) -> None:
        super().__init__(message)
        self.audit = audit or {}

def chunk_sessions(session_ids: list[str], fold_count: int) -> list[list[str]]:
    if fold_count < 2:
        raise ValueError('fold_count must be >= 2')
    if len(session_ids) % fold_count != 0:
        raise ValueError(f'session count {len(session_ids)} is not divisible by {fold_count}')
    width = len(session_ids) // fold_count
    return [list(session_ids[index * width:(index + 1) * width]) for index in range(fold_count)]

def assert_disjoint_sessions(*groups: Sequence[Mapping[str, Any]]) -> None:
    seen: set[str] = set()
    for group in groups:
        ids = {str(item['session_id']) for item in group}
        overlap = sorted(seen & ids)
        if overlap:
            raise ValueError(f'session leakage across folds: {overlap}')
        seen.update(ids)

def extra_decision_stats(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    empty = 0
    by_position: dict[int, dict[str, int]] = {}
    for row in rows:
        predicted = list(row['predicted_clicks'])
        true = list(row['true_clicks'])
        empty += int(len(predicted) == 0)
        mapping = row.get('rank_position_map') or [{'rank': rank, 'display_position': rank} for rank in row['visible_ranks']]
        pred_set = set(predicted)
        true_set = set(true)
        for item in mapping:
            position = int(item['display_position'])
            rank = int(item['rank'])
            bucket = by_position.setdefault(position, {'n_visible': 0, 'n_pred_click': 0, 'n_true_click': 0})
            bucket['n_visible'] += 1
            bucket['n_pred_click'] += int(rank in pred_set)
            bucket['n_true_click'] += int(rank in true_set)
    return {'empty_click_rate': empty / len(rows) if rows else 0.0, 'click_rate_by_display_position': {str(position): {**counts, 'predicted_click_rate': counts['n_pred_click'] / counts['n_visible'] if counts['n_visible'] else 0.0, 'true_click_rate': counts['n_true_click'] / counts['n_visible'] if counts['n_visible'] else 0.0} for position, counts in sorted(by_position.items())}}

def _softplus(z: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, z)

def _sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=float)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out

def _design(samples: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scores: list[float] = []
    log_pos: list[float] = []
    labels: list[float] = []
    for sample in samples:
        true = {int(rank) for rank in sample['true_clicks']}
        mapping = {int(item['rank']): int(item['display_position']) for item in sample['rank_position_map']}
        for item in sample['judgments']:
            rank = int(item['rank'])
            display_position = mapping[rank]
            scores.append(float(item['opening_score']))
            log_pos.append(math.log(display_position))
            labels.append(1.0 if rank in true else 0.0)
    if not scores:
        raise ValueError('no result-level observations available for fitting')
    return (np.asarray(scores, dtype=float), np.asarray(log_pos, dtype=float), np.asarray(labels, dtype=float))

def _pack(alpha: float, beta: float, intercept: float, *, beta_fixed: float | None) -> np.ndarray:
    if beta_fixed is None:
        return np.asarray([alpha, beta, intercept], dtype=float)
    return np.asarray([alpha, intercept], dtype=float)

def _unpack(theta: np.ndarray, *, beta_fixed: float | None) -> tuple[float, float, float]:
    if beta_fixed is None:
        return (float(theta[0]), float(theta[1]), float(theta[2]))
    return (float(theta[0]), float(beta_fixed), float(theta[1]))

def _bounds(*, alpha_nonneg: bool, beta_nonneg: bool, beta_fixed: float | None) -> list[tuple[float | None, float | None]]:
    alpha_bound = (0.0, None) if alpha_nonneg else (None, None)
    intercept_bound = (None, None)
    if beta_fixed is None:
        beta_bound = (0.0, None) if beta_nonneg else (None, None)
        return [alpha_bound, beta_bound, intercept_bound]
    return [alpha_bound, intercept_bound]

def _loss_and_grad(theta: np.ndarray, scores: np.ndarray, log_pos: np.ndarray, labels: np.ndarray, *, C: float, beta_fixed: float | None) -> tuple[float, np.ndarray]:
    alpha, beta, intercept = _unpack(theta, beta_fixed=beta_fixed)
    z = alpha * scores + intercept - beta * log_pos
    n = float(len(labels))
    loss = float(np.mean(_softplus(z) - labels * z) + (alpha * alpha + beta * beta) / (2.0 * C))
    residual = _sigmoid(z) - labels
    d_alpha = float(np.mean(residual * scores) + alpha / C)
    d_beta = float(np.mean(residual * -log_pos) + beta / C)
    d_intercept = float(np.mean(residual))
    if beta_fixed is None:
        return (loss, np.asarray([d_alpha, d_beta, d_intercept], dtype=float))
    return (loss, np.asarray([d_alpha, d_intercept], dtype=float))

def fit_logistic(samples: Sequence[Mapping[str, Any]], *, C: float, alpha_nonneg: bool, beta_nonneg: bool, beta_fixed: float | None=None) -> dict[str, Any]:
    if C <= 0 or not math.isfinite(C):
        raise ValueError('C must be a finite number > 0')
    scores, log_pos, labels = _design(samples)

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        return _loss_and_grad(theta, scores, log_pos, labels, C=C, beta_fixed=beta_fixed)
    starts = [_pack(0.5, 0.0 if beta_fixed is None else beta_fixed, 0.0, beta_fixed=beta_fixed), _pack(0.0, 0.0 if beta_fixed is None else beta_fixed, 0.0, beta_fixed=beta_fixed), _pack(1.0, 0.2 if beta_fixed is None else beta_fixed, 0.0, beta_fixed=beta_fixed)]
    bounds = _bounds(alpha_nonneg=alpha_nonneg, beta_nonneg=beta_nonneg, beta_fixed=beta_fixed)
    best: dict[str, Any] | None = None
    attempts: list[dict[str, Any]] = []
    for start in starts:
        result = minimize(lambda theta: objective(theta)[0], start, jac=lambda theta: objective(theta)[1], method='L-BFGS-B', bounds=bounds, options={'maxiter': MAXITER, 'ftol': 1e-12})
        alpha, beta, intercept = _unpack(result.x, beta_fixed=beta_fixed)
        finite = bool(np.all(np.isfinite(result.x)) and math.isfinite(float(result.fun)))
        grad = objective(np.asarray(result.x, dtype=float))[1]
        projected_ok = bool(np.all(np.isfinite(grad)) and float(np.linalg.norm(grad)) < 0.001)
        converged = bool(result.success and finite and (abs(intercept) < 1000000.0))
        record = {'success': converged, 'optimizer_success_flag': bool(result.success), 'finite': finite, 'projected_gradient_norm': float(np.linalg.norm(grad)) if np.all(np.isfinite(grad)) else None, 'projected_gradient_small': projected_ok, 'message': str(result.message), 'n_iter': int(result.nit), 'loss': float(result.fun) if finite else None, 'alpha': alpha, 'beta': beta, 'b': intercept}
        attempts.append(record)
        if converged and (best is None or float(result.fun) < float(best['loss'])):
            best = record
    if best is None:
        failed = attempts[-1]
        return {'converged': False, 'parameters_status': 'optimizer_failed', 'alpha': failed['alpha'], 'beta': failed['beta'], 'b': failed['b'], 'C': float(C), 'n_observations': int(len(labels)), 'n_positives': int(labels.sum()), 'attempts': attempts, 'message': failed['message'], 'n_iter': failed['n_iter'], 'loss': failed['loss'], 'sigmoid_is_training_loss_only': True}
    if alpha_nonneg and best['alpha'] < -ZERO_TOL:
        raise ValueError('alpha sign constraint violated')
    if beta_nonneg and beta_fixed is None and (best['beta'] < -ZERO_TOL):
        raise ValueError('beta sign constraint violated')
    if beta_fixed is not None and abs(best['beta'] - float(beta_fixed)) > ZERO_TOL:
        raise ValueError('fixed beta was not held at the requested value')
    return {'converged': True, 'parameters_status': 'fitted', 'alpha': float(best['alpha']), 'beta': float(best['beta']), 'b': float(best['b']), 'C': float(C), 'loss': float(best['loss']), 'n_iter': int(best['n_iter']), 'message': str(best['message']), 'n_observations': int(len(labels)), 'n_positives': int(labels.sum()), 'attempts': attempts, 'sigmoid_is_training_loss_only': True}

def threshold_candidates(scores: Sequence[float]) -> list[float]:
    unique: list[float] = []
    for value in sorted((float(item) for item in scores)):
        if not unique or abs(value - unique[-1]) > 1e-12:
            unique.append(value)
    if not unique:
        return [0.0]
    return [unique[0] - 1.0, *unique]

def predict_sample(sample: Mapping[str, Any], *, alpha: float, beta: float, intercept: float, threshold: float) -> dict[str, Any]:
    decision = apply_decision(sample['judgments'], sample['rank_position_map'], alpha=alpha, beta=beta, intercept=intercept, threshold=threshold)
    return {'target_id': sample.get('target_id'), 'session_id': sample.get('session_id'), 'visible_ranks': list(sample['visible_ranks']), 'rank_position_map': list(sample['rank_position_map']), 'predicted_clicks': decision['clicked_ranks'], 'true_clicks': list(sample['true_clicks']), 'parse_success': True, 'per_result': decision['per_result'], 'parameters': decision['parameters']}

def evaluate_model(samples: Sequence[Mapping[str, Any]], *, alpha: float, beta: float, intercept: float, threshold: float) -> dict[str, Any]:
    rows = [predict_sample(sample, alpha=alpha, beta=beta, intercept=intercept, threshold=threshold) for sample in samples]
    metrics = click_metrics(rows) if rows else {'n': 0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'clicked_set_f1': 0.0, 'average_predicted_clicks': 0.0, 'no_click_prediction_rate': 0.0}
    extra = extra_decision_stats(rows)
    return {**metrics, **extra, 'selection_rows': rows}

def selection_key(metrics: Mapping[str, Any], C: float, threshold: float) -> tuple[float, float, float, float]:
    return (-float(metrics.get('f1') or 0.0), -float(metrics.get('clicked_set_f1') or 0.0), float(C), -float(threshold))

def _inner_oof_scores(samples: Sequence[Mapping[str, Any]], session_ids: list[str], *, C: float, inner_folds: int, alpha_nonneg: bool, beta_nonneg: bool, beta_fixed: float | None) -> dict[str, Any]:
    inner = chunk_sessions(session_ids, inner_folds)
    oof_rows: list[dict[str, Any]] = []
    fold_fits: list[dict[str, Any]] = []
    for held in inner:
        held_set = set(held)
        train = [item for item in samples if str(item['session_id']) not in held_set]
        valid = [item for item in samples if str(item['session_id']) in held_set]
        assert_disjoint_sessions(train, valid)
        fitted = fit_logistic(train, C=C, alpha_nonneg=alpha_nonneg, beta_nonneg=beta_nonneg, beta_fixed=beta_fixed)
        fold_fits.append({'valid_sessions': list(held), 'fit': fitted})
        if not fitted['converged']:
            return {'converged': False, 'fold_fits': fold_fits, 'oof_rows': [], 'inner_folds': inner}
        for sample in valid:
            decision = apply_decision(sample['judgments'], sample['rank_position_map'], alpha=fitted['alpha'], beta=fitted['beta'], intercept=fitted['b'], threshold=0.0)
            oof_rows.append({**sample, 'oof_per_result': decision['per_result'], 'fit': {'alpha': fitted['alpha'], 'beta': fitted['beta'], 'b': fitted['b']}})
    return {'converged': True, 'fold_fits': fold_fits, 'oof_rows': oof_rows, 'inner_folds': inner}

def _metrics_from_oof_rows(oof_rows: Sequence[Mapping[str, Any]], threshold: float) -> dict[str, Any]:
    rows = []
    for sample in oof_rows:
        predicted = [int(item['rank']) for item in sample['oof_per_result'] if float(item['decision_score']) > threshold]
        rows.append({'target_id': sample.get('target_id'), 'session_id': sample.get('session_id'), 'visible_ranks': list(sample['visible_ranks']), 'rank_position_map': list(sample['rank_position_map']), 'predicted_clicks': predicted, 'true_clicks': list(sample['true_clicks']), 'parse_success': True})
    metrics = click_metrics(rows)
    extra = extra_decision_stats(rows)
    return {**metrics, **extra}

def select_c_and_threshold(samples: Sequence[Mapping[str, Any]], session_ids: list[str], *, inner_folds: int=INNER_FOLDS, C_grid: Sequence[float]=C_CANDIDATES, alpha_nonneg: bool, beta_nonneg: bool, beta_fixed: float | None) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    ineligible: list[dict[str, Any]] = []
    for C in C_grid:
        oof = _inner_oof_scores(samples, session_ids, C=float(C), inner_folds=inner_folds, alpha_nonneg=alpha_nonneg, beta_nonneg=beta_nonneg, beta_fixed=beta_fixed)
        if not oof['converged']:
            ineligible.append({'C': float(C), 'reason': 'inner_fold_optimizer_failed', 'fold_fits': oof['fold_fits']})
            continue
        scores = [float(item['decision_score']) for sample in oof['oof_rows'] for item in sample['oof_per_result']]
        for threshold in threshold_candidates(scores):
            metrics = _metrics_from_oof_rows(oof['oof_rows'], threshold)
            candidates.append({'C': float(C), 'theta': float(threshold), 'inner_metrics': {key: metrics[key] for key in ('n', 'precision', 'recall', 'f1', 'clicked_set_f1', 'average_predicted_clicks', 'empty_click_rate', 'no_click_prediction_rate') if key in metrics}})
    if not candidates:
        raise UnfittedParametersError('all inner-fold logistic fits failed to converge')
    candidates.sort(key=lambda item: selection_key(item['inner_metrics'], item['C'], item['theta']))
    chosen = candidates[0]
    refit = fit_logistic(samples, C=chosen['C'], alpha_nonneg=alpha_nonneg, beta_nonneg=beta_nonneg, beta_fixed=beta_fixed)
    if not refit['converged']:
        raise UnfittedParametersError('final inner-procedure logistic fit did not converge')
    return {'selected': {'alpha': refit['alpha'], 'beta': refit['beta'], 'b': refit['b'], 'theta': chosen['theta'], 'C': chosen['C'], 'b_minus_theta': refit['b'] - chosen['theta']}, 'fit': refit, 'inner_metrics': chosen['inner_metrics'], 'candidates_evaluated': len(candidates), 'ineligible_C': ineligible, 'validation_session_folds': chunk_sessions(session_ids, inner_folds), 'threshold_source': 'inner_oof_decision_scores', 'intercept_not_grid_searched': True}

def oof_and_final(samples: Sequence[Mapping[str, Any]], development_session_ids: list[str], *, outer_folds: int=OUTER_FOLDS, inner_folds: int=INNER_FOLDS, C_grid: Sequence[float]=C_CANDIDATES) -> dict[str, Any]:
    if not samples:
        raise ValueError('no parsed development samples available for learning')
    outer = chunk_sessions(development_session_ids, outer_folds)
    reports: dict[str, Any] = {}
    for variant, spec in VARIANTS.items():
        oof_rows: list[dict[str, Any]] = []
        fold_reports: list[dict[str, Any]] = []
        for index, valid_sessions in enumerate(outer):
            valid_set = set(valid_sessions)
            train_sessions = [sid for sid in development_session_ids if sid not in valid_set]
            train = [item for item in samples if str(item['session_id']) in set(train_sessions)]
            valid = [item for item in samples if str(item['session_id']) in valid_set]
            assert_disjoint_sessions(train, valid)
            chosen = select_c_and_threshold(train, train_sessions, inner_folds=inner_folds, C_grid=C_grid, **spec)
            scored = evaluate_model(valid, alpha=chosen['selected']['alpha'], beta=chosen['selected']['beta'], intercept=chosen['selected']['b'], threshold=chosen['selected']['theta'])
            for row in scored['selection_rows']:
                oof_rows.append({**row, 'fold': index, 'variant': variant})
            fold_reports.append({'fold': index, 'valid_sessions': list(valid_sessions), 'train_sessions': list(train_sessions), 'selected': chosen['selected'], 'fit_converged': chosen['fit']['converged'], 'degeneracy': degeneracy_report(alpha=chosen['selected']['alpha'], beta=chosen['selected']['beta'], intercept=chosen['selected']['b'], threshold=chosen['selected']['theta'], display_positions=[int(item['display_position']) for sample in valid for item in sample['rank_position_map']]), 'valid_metrics': {key: scored[key] for key in ('n', 'precision', 'recall', 'f1', 'clicked_set_f1', 'average_predicted_clicks', 'empty_click_rate', 'no_click_prediction_rate', 'click_rate_by_display_position') if key in scored}})
        oof_metrics = click_metrics(oof_rows)
        oof_extra = extra_decision_stats(oof_rows)
        final = select_c_and_threshold(samples, development_session_ids, inner_folds=inner_folds, C_grid=C_grid, **spec)
        in_sample = evaluate_model(samples, alpha=final['selected']['alpha'], beta=final['selected']['beta'], intercept=final['selected']['b'], threshold=final['selected']['theta'])
        reports[variant] = {'constraints': spec, 'oof': {**{key: oof_metrics[key] for key in ('n', 'precision', 'recall', 'f1', 'clicked_set_f1', 'average_predicted_clicks', 'no_click_prediction_rate')}, **oof_extra}, 'fold_reports': fold_reports, 'final_development_parameters': final['selected'], 'final_fit': {key: final['fit'][key] for key in ('converged', 'parameters_status', 'loss', 'n_iter', 'message', 'n_observations', 'n_positives', 'C', 'sigmoid_is_training_loss_only')}, 'final_degeneracy': degeneracy_report(alpha=final['selected']['alpha'], beta=final['selected']['beta'], intercept=final['selected']['b'], threshold=final['selected']['theta'], display_positions=[int(item['display_position']) for sample in samples for item in sample['rank_position_map']]), 'development_insample_metrics': {key: in_sample[key] for key in ('n', 'precision', 'recall', 'f1', 'clicked_set_f1', 'average_predicted_clicks', 'empty_click_rate', 'no_click_prediction_rate', 'click_rate_by_display_position') if key in in_sample}, 'note': 'final_development_parameters use the inner procedure on all development sessions; OOF metrics are outer-fold only'}
    return {'method': METHOD, 'scoring_version': SCORING_VERSION, 'parameters_status': 'fitted_development_nested_oof_v1', 'comparison_type': 'decision_layer_on_fixed_llm_outputs', 'C_grid': list(C_grid), 'selection_rule': ['result_level_f1', 'turn_set_f1', 'stronger_regularization_smaller_C', 'higher_threshold'], 'outer_folds': outer_folds, 'inner_folds': inner_folds, 'heldout_used': False, 'sigmoid_is_training_loss_only': True, 'variants': reports, 'parameters': reports['C30']['final_development_parameters'], 'final_fit': reports['C30']['final_fit'], 'config_hash': sha256_json({'scoring_version': SCORING_VERSION, 'C_grid': list(C_grid), 'selection_rule': ['result_level_f1', 'turn_set_f1', 'stronger_regularization_smaller_C', 'higher_threshold'], 'variants': {name: spec for name, spec in VARIANTS.items()}})}

def jsonl_paths(path_or_paths: Path | list[Path] | tuple[Path, ...]) -> list[Path]:
    paths = list(path_or_paths) if isinstance(path_or_paths, (list, tuple)) else [path_or_paths]
    if not paths:
        raise ValueError('parsed path is required')
    return paths

def audit_parsed_coverage(predictions_or_parsed: Path | list[Path] | tuple[Path, ...], rows_by_id: Mapping[str, Mapping[str, Any]], *, expected_ids: list[str] | None=None, prompt_file_sha256: str | None=None) -> dict[str, Any]:
    samples: list[dict[str, Any]] = []
    seen: set[str] = set()
    issues: list[str] = []
    failed: list[str] = []
    duplicates: list[str] = []
    source_mismatch: list[str] = []
    for path in jsonl_paths(predictions_or_parsed):
        if not path.is_file():
            issues.append(f'parsed file missing: {path}')
            continue
        for line_number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
            if not line.strip():
                continue
            item = json_loads(line)
            target_id = str(item.get('target_id') or item.get('sample_id') or '')
            if not target_id:
                issues.append(f'{path}:{line_number}: missing target_id')
                continue
            if target_id in seen:
                duplicates.append(target_id)
                issues.append(f'duplicate target_id: {target_id}')
                continue
            seen.add(target_id)
            if item.get('method') not in {None, '', METHOD}:
                source_mismatch.append(target_id)
                issues.append(f'method mismatch: {target_id}')
                continue
            if prompt_file_sha256 and item.get('prompt_file_sha256') not in {None, '', prompt_file_sha256}:
                source_mismatch.append(target_id)
                issues.append(f'prompt hash mismatch: {target_id}')
                continue
            if target_id not in rows_by_id:
                issues.append(f'unknown target_id: {target_id}')
                continue
            row = rows_by_id[target_id]
            parsed = item.get('output') or (item.get('parsed') or {}).get('output')
            if not item.get('parse_success', bool(parsed)) or not parsed:
                failed.append(target_id)
                issues.append(f'unusable parsed output: {target_id}')
                continue
            expected_ranks = canonical_visible_ranks(row)
            mapping = rank_position_map(row)
            stored_ranks = [int(rank) for rank in item.get('visible_ranks') or expected_ranks]
            parsed_ranks = [int(result['rank']) for result in parsed.get('result_judgments') or []]
            if stored_ranks != expected_ranks or parsed_ranks != expected_ranks:
                failed.append(target_id)
                issues.append(f'visible_rank mismatch: {target_id}')
                continue
            stored_session = item.get('session_id')
            if stored_session not in {None, '', row['session_id']} and str(stored_session) != str(row['session_id']):
                failed.append(target_id)
                issues.append(f'session_id mismatch: {target_id}')
                continue
            stored_turn = item.get('turn_position')
            if stored_turn not in {None, '', row['turn_position']} and int(stored_turn) != int(row['turn_position']):
                failed.append(target_id)
                issues.append(f'turn_position mismatch: {target_id}')
                continue
            samples.append({'target_id': target_id, 'session_id': str(row['session_id']), 'turn_position': int(row['turn_position']), 'visible_ranks': expected_ranks, 'rank_position_map': mapping, 'judgments': parsed['result_judgments'], 'true_clicks': list(row['clicked_ranks']), 'prompt_file_sha256': item.get('prompt_file_sha256'), 'request_hash': item.get('request_hash')})
    required = list(expected_ids) if expected_ids is not None else list(rows_by_id)
    missing = [target_id for target_id in required if target_id not in seen]
    extra = sorted(seen - set(required))
    if missing:
        issues.append(f'missing {len(missing)} required targets')
    if extra:
        issues.append(f'unexpected extra targets: {extra[:5]}')
    by_id = {item['target_id']: item for item in samples}
    ordered_samples = [by_id[target_id] for target_id in required if target_id in by_id]
    return {'complete': not issues and len(ordered_samples) == len(required), 'samples': ordered_samples, 'issues': issues, 'missing_target_ids': missing, 'failed_target_ids': failed, 'duplicate_target_ids': duplicates, 'source_mismatch_target_ids': source_mismatch, 'extra_target_ids': extra, 'n_expected': len(required), 'n_valid': len(ordered_samples), 'parsed_paths': [str(path.resolve()) for path in jsonl_paths(predictions_or_parsed) if path.is_file()], 'official_metrics_written': False}

def json_loads(line: str) -> dict[str, Any]:
    value = json.loads(line)
    if not isinstance(value, dict):
        raise ValueError('parsed line is not a JSON object')
    return value

def write_learned_parameters(result: Mapping[str, Any], output_path: Path) -> None:
    write_json(output_path, result)

def assert_development_parameter_source(payload: Mapping[str, Any], split: Mapping[str, Any]) -> None:
    if payload.get('method') not in {None, METHOD} and payload.get('method') != METHOD:
        raise UnfittedParametersError('parameter file method is not C30')
    if payload.get('heldout_used'):
        raise UnfittedParametersError('parameter file used held-out data')
    source = payload.get('source') or {}
    if source.get('heldout_used'):
        raise UnfittedParametersError('parameter file source.heldout_used is true')
    stored = source.get('development_session_ids')
    expected = [str(item) for item in split['development_session_ids']]
    if stored is not None and [str(item) for item in stored] != expected:
        raise UnfittedParametersError('parameters were not selected on the frozen development sessions')

def read_fitted_parameters(path: Path) -> dict[str, float]:
    payload = read_json(path)
    if payload.get('scoring_version') != SCORING_VERSION:
        raise UnfittedParametersError(f"parameters scoring_version {payload.get('scoring_version')!r} is not {SCORING_VERSION}")
    if payload.get('method') not in {None, METHOD} and payload.get('method') != METHOD:
        raise UnfittedParametersError('parameter file is not a C30 artifact')
    status = payload.get('parameters_status')
    if status not in ALLOWED_PARAMETER_STATUS:
        raise UnfittedParametersError('parameter file is not a fitted development nested-OOF C30 model')
    if not (payload.get('final_fit') or {}).get('converged', True):
        raise UnfittedParametersError('parameter file reports a non-converged optimizer')
    parameters = payload.get('parameters') or {}
    required = {'alpha', 'beta', 'b', 'theta'}
    if not required.issubset(parameters):
        raise ValueError('parameters must contain alpha, beta, b, and theta')
    values = {key: float(parameters[key]) for key in ('alpha', 'beta', 'b', 'theta')}
    if not all((math.isfinite(value) for value in values.values())):
        raise ValueError('parameters must be finite')
    if values['alpha'] < -ZERO_TOL or values['beta'] < -ZERO_TOL:
        raise UnfittedParametersError('C30 official parameters must satisfy alpha >= 0 and beta >= 0')
    values['C'] = float(parameters.get('C', payload.get('C_grid', [None])[-1] or 1.0))
    values['b_minus_theta'] = values['b'] - values['theta']
    return values
