from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Frozen P / W / WP / WP-R decision layer on C30 opening_score outputs.

WP and WP-R share the click formula. The eligibility constraint was a
development-time candidate filter, not an extra runtime click gate.
Dataset-specific paper parameters are loaded from configs/current_methods.json
by src.click_c30.current_method. This module does not choose those parameters.
"""
import math
from collections.abc import Mapping, Sequence
from typing import Any
from simulation.click.decision import METHOD as C30_METHOD
from simulation.click.decision import apply_decision
S_MAX = 3.0
S_MIN = -3.0
N_MAX = 10
COMPARISON = 'strict_greater_than'
ZERO = 1e-12
METHOD_NAMES = ('P', 'W', 'WP', 'WP-R')

def decision_score(opening_score: float, display_position: int, *, method: str, gamma: float | None) -> float:
    if display_position < 1:
        raise ValueError('display_position must be a 1-based actual display index')
    if method == 'P':
        return -math.log(display_position)
    if method == 'W':
        return float(opening_score)
    if method in {'WP', 'WP-R'}:
        return float(opening_score) - float(gamma) * math.log(display_position)
    raise ValueError(f'unknown decision-layer method: {method}')

def required_opening(display_position: int, *, method: str, eta: float | None, tau: float | None, gamma: float | None) -> dict[str, Any]:
    if method == 'P':
        score = -math.log(display_position)
        selectable = score > float(eta)
        return {'required_opening_score': None, 'decision_score_at_s_max': score, 'selectable_at_s_max': selectable, 'rule': '-ln(i) > eta; independent of opening_score'}
    if method == 'W':
        required = float(tau)
        return {'required_opening_score': required, 'decision_score_at_s_max': S_MAX, 'selectable_at_s_max': S_MAX > required, 'rule': 'opening_score > tau'}
    required = float(tau) + float(gamma) * math.log(display_position)
    return {'required_opening_score': required, 'decision_score_at_s_max': S_MAX - float(gamma) * math.log(display_position), 'selectable_at_s_max': S_MAX > required, 'rule': 'opening_score > tau + gamma * ln(i)'}

def wpr_constraint_value(tau: float, gamma: float, n_max: int=N_MAX) -> float:
    return float(tau) + float(gamma) * math.log(n_max)

def wpr_feasible(tau: float, gamma: float, n_max: int=N_MAX) -> bool:
    return wpr_constraint_value(tau, gamma, n_max) < S_MAX

def ineligible_positions(*, method: str, eta: float | None, tau: float | None, gamma: float | None, display_positions: Sequence[int] | None=None) -> list[int]:
    positions = list(display_positions) if display_positions is not None else list(range(1, N_MAX + 1))
    blocked = []
    for position in sorted(set((int(value) for value in positions))):
        info = required_opening(position, method=method, eta=eta, tau=tau, gamma=gamma)
        if not info['selectable_at_s_max']:
            blocked.append(position)
    return blocked

def _params_for_method(method: str, params: Mapping[str, Any]) -> dict[str, Any]:
    if method == 'P':
        eta = float(params['eta'])
        return {'eta': eta, 'tau': None, 'gamma': None, 'threshold': eta}
    if method == 'W':
        tau = float(params['tau'])
        gamma = float(params.get('gamma', 0.0))
        return {'eta': None, 'tau': tau, 'gamma': gamma, 'threshold': tau}
    tau = float(params['tau'])
    gamma = float(params['gamma'])
    if gamma < -ZERO:
        raise ValueError(f'{method} requires gamma >= 0')
    return {'eta': None, 'tau': tau, 'gamma': gamma, 'threshold': tau}

def apply_pw_method(sample: Mapping[str, Any], *, method: str, params: Mapping[str, Any]) -> dict[str, Any]:
    if method not in METHOD_NAMES:
        raise ValueError(f'unknown decision-layer method: {method}')
    packed = _params_for_method(method, params)
    threshold = float(packed['threshold'])
    clicked: list[int] = []
    per_result = []
    for item in sample['judgments']:
        rank = int(item['rank'])
        position = next((int(entry['display_position']) for entry in sample['rank_position_map'] if int(entry['rank']) == rank))
        opening = float(item['opening_score'])
        score = decision_score(opening, position, method=method, gamma=packed['gamma'])
        click = score > threshold
        if click:
            clicked.append(rank)
        req = required_opening(position, method=method, eta=packed['eta'], tau=packed['tau'], gamma=packed['gamma'])
        per_result.append({'rank': rank, 'display_position': position, 'opening_score': opening, 'decision_score': score, 'threshold': threshold, 'required_opening_score': req['required_opening_score'], 'selectable_at_s_max': req['selectable_at_s_max'], 'click': click, 'need_match': item.get('need_match'), 'opening_reason': item.get('opening_reason'), 'history_effect': item.get('history_effect')})
    clicked_ranks = sorted(clicked)
    stored_params = {key: packed[key] for key in ('eta', 'tau', 'gamma') if packed[key] is not None}
    return {'target_id': sample['target_id'], 'session_id': sample['session_id'], 'turn_position': sample.get('turn_position'), 'visible_ranks': list(sample['visible_ranks']), 'rank_position_map': list(sample['rank_position_map']), 'predicted_clicks': clicked_ranks, 'clicked_ranks': clicked_ranks, 'true_clicks': list(sample['true_clicks']), 'parse_success': True, 'method': method, 'parameters': stored_params, 'per_result': per_result, 'comparison': COMPARISON, 'synthetic': bool(sample.get('synthetic') or sample.get('not_an_experimental_result')), 'not_an_experimental_result': bool(sample.get('not_an_experimental_result'))}

def apply_c30_method(sample: Mapping[str, Any], *, params: Mapping[str, Any]) -> dict[str, Any]:
    decision = apply_decision(sample['judgments'], sample['rank_position_map'], alpha=float(params['alpha']), beta=float(params['beta']), intercept=float(params['b']), threshold=float(params['theta']))
    return {'target_id': sample['target_id'], 'session_id': sample['session_id'], 'turn_position': sample.get('turn_position'), 'visible_ranks': list(sample['visible_ranks']), 'rank_position_map': list(sample['rank_position_map']), 'predicted_clicks': list(decision['clicked_ranks']), 'clicked_ranks': list(decision['clicked_ranks']), 'true_clicks': list(sample['true_clicks']), 'parse_success': True, 'method': C30_METHOD, 'parameters': {'alpha': float(params['alpha']), 'beta': float(params['beta']), 'b': float(params['b']), 'theta': float(params['theta']), 'C': None if params.get('C') is None else float(params['C'])}, 'per_result': decision['per_result'], 'comparison': COMPARISON, 'synthetic': bool(sample.get('synthetic') or sample.get('not_an_experimental_result')), 'not_an_experimental_result': bool(sample.get('not_an_experimental_result'))}

def apply_named_method(sample: Mapping[str, Any], *, method: str, params: Mapping[str, Any]) -> dict[str, Any]:
    if method == 'C30':
        return apply_c30_method(sample, params=params)
    return apply_pw_method(sample, method=method, params=params)

def predict_rows(samples: Sequence[Mapping[str, Any]], *, method: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [apply_named_method(sample, method=method, params=params) for sample in samples]
