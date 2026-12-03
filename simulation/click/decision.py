from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import math
from collections.abc import Mapping, Sequence
from typing import Any
METHOD = 'C30_opening_score_position'
SCORING_VERSION = 'c30_opening_position_v1'
ZERO_TOL = 1e-12

def decision_score(opening_score: float, display_position: int, *, alpha: float, beta: float, intercept: float) -> float:
    if display_position < 1:
        raise ValueError('display_position must be a 1-based actual display index')
    return float(alpha) * float(opening_score) + float(intercept) - float(beta) * math.log(display_position)

def z_max(display_position: int, *, alpha: float, beta: float, intercept: float) -> float:
    return decision_score(3.0, display_position, alpha=alpha, beta=beta, intercept=intercept)

def apply_decision(judgments: Sequence[Mapping[str, Any]], rank_position_map: Sequence[Mapping[str, Any]], *, alpha: float, beta: float, intercept: float, threshold: float) -> dict[str, Any]:
    position_by_rank = {int(item['rank']): int(item['display_position']) for item in rank_position_map}
    rows: list[dict[str, Any]] = []
    clicked: list[int] = []
    for item in sorted(judgments, key=lambda value: int(value['rank'])):
        rank = int(item['rank'])
        if rank not in position_by_rank:
            raise KeyError(f'canonical display map has no rank {rank}')
        display_position = position_by_rank[rank]
        opening_score = float(item['opening_score'])
        alpha_term = float(alpha) * opening_score
        position_term = -float(beta) * math.log(display_position)
        score = alpha_term + float(intercept) + position_term
        click = bool(score > float(threshold))
        if click:
            clicked.append(rank)
        rows.append({'rank': rank, 'display_position': display_position, 'opening_score': opening_score, 'need_match': item.get('need_match'), 'opening_reason': item.get('opening_reason'), 'history_effect': item.get('history_effect'), 'alpha_times_s': alpha_term, 'minus_beta_ln_i': position_term, 'b': float(intercept), 'decision_score': score, 'threshold': float(threshold), 'click': click})
    clicked_ranks = sorted(clicked)
    return {'clicked_ranks': clicked_ranks, 'predicted_clicks': clicked_ranks, 'per_result': rows, 'parameters': {'alpha': float(alpha), 'beta': float(beta), 'b': float(intercept), 'theta': float(threshold), 'b_minus_theta': float(intercept) - float(threshold)}, 'comparison': 'strict_greater_than_threshold', 'scoring_version': SCORING_VERSION, 'method': METHOD}

def degeneracy_report(*, alpha: float, beta: float, intercept: float, threshold: float, display_positions: Sequence[int]) -> dict[str, Any]:
    alpha_zero = abs(float(alpha)) <= ZERO_TOL
    beta_zero = abs(float(beta)) <= ZERO_TOL
    if alpha_zero and beta_zero:
        form = 'intercept_only; click iff b > theta'
    elif alpha_zero:
        form = 'position_and_intercept_only; z = b - beta * ln(i)'
    elif beta_zero:
        form = 'opening_score_and_intercept_only; z = alpha * s + b'
    else:
        form = 'opening_score_and_position; z = alpha * s + b - beta * ln(i)'
    ineligible = []
    for position in sorted(set((int(value) for value in display_positions))):
        ceiling = z_max(position, alpha=alpha, beta=beta, intercept=intercept)
        if ceiling <= float(threshold):
            ineligible.append({'display_position': position, 'z_max': ceiling, 'threshold': float(threshold), 'selectable': False})
    return {'alpha_is_zero': alpha_zero, 'beta_is_zero': beta_zero, 'actual_form': form, 'b_minus_theta': float(intercept) - float(threshold), 'b_and_theta_are_not_separate_mechanisms': True, 'ineligible_display_positions': ineligible, 'parameters_not_auto_changed': True}
