from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from collections.abc import Mapping
from typing import Any
METHOD = 'stop_processing_effort_v1'
METHOD_NAME_ZH = '加工投入与继续收益约束的停止行为模拟'
SCORING_VERSION = 's31_processing_effort_mgv_v1'
ZERO_TOL = 1e-12
MAIN_VARIANT = 'MGV'
VARIANTS = {'M': {'features': 'M', 'w_M_nonneg': True, 'w_G_nonneg': True, 'w_v_nonneg': True, 'w_M_fixed': None, 'w_G_fixed': 0.0, 'w_v_fixed': 0.0, 'formula': 'z = b + w_M*M_t'}, 'MG': {'features': 'MG', 'w_M_nonneg': True, 'w_G_nonneg': True, 'w_v_nonneg': True, 'w_M_fixed': None, 'w_G_fixed': None, 'w_v_fixed': 0.0, 'formula': 'z = b + w_M*M_t + w_G*G_t'}, 'MGV': {'features': 'MGV', 'w_M_nonneg': True, 'w_G_nonneg': True, 'w_v_nonneg': True, 'w_M_fixed': None, 'w_G_fixed': None, 'w_v_fixed': None, 'formula': 'z = b + w_M*M_t + w_G*G_t - w_v*v_t'}, 'DEPTH': {'features': 'depth', 'w_M_nonneg': False, 'w_G_nonneg': False, 'w_v_nonneg': False, 'w_M_fixed': 0.0, 'w_G_fixed': 0.0, 'w_v_fixed': 0.0, 'formula': 'z = b + w_d*turn_position'}}

def decision_score(*, M: float=0.0, G: float=0.0, v: float=0.0, w_M: float=0.0, w_G: float=0.0, w_v: float=0.0, intercept: float, depth: float=0.0, w_d: float=0.0, features: str='MGV') -> float:
    if features == 'depth':
        return float(intercept) + float(w_d) * float(depth)
    if features == 'M':
        return float(intercept) + float(w_M) * float(M)
    if features == 'MG':
        return float(intercept) + float(w_M) * float(M) + float(w_G) * float(G)
    return float(intercept) + float(w_M) * float(M) + float(w_G) * float(G) - float(w_v) * float(v)

def apply_decision(*, M: float, G: float, v: float, w_M: float, w_G: float, w_v: float, intercept: float, threshold: float, depth: float=0.0, w_d: float=0.0, features: str='MGV', turn_position: int | None=None, m_t: float | None=None, g_t: float | None=None) -> dict[str, Any]:
    score = decision_score(M=M, G=G, v=v, w_M=w_M, w_G=w_G, w_v=w_v, intercept=intercept, depth=depth, w_d=w_d, features=features)
    w_M_term = float(w_M) * float(M) if features != 'depth' else 0.0
    w_G_term = float(w_G) * float(G) if features in {'MG', 'MGV'} else 0.0
    minus_w_v_term = -float(w_v) * float(v) if features == 'MGV' else 0.0
    w_d_term = float(w_d) * float(depth) if features == 'depth' else 0.0
    predicted = int(score > float(threshold))
    return {'predicted_stop': predicted, 'decision_score': float(score), 'w_M_times_M': w_M_term, 'w_G_times_G': w_G_term, 'minus_w_v_times_v': minus_w_v_term, 'w_d_times_depth': w_d_term, 'b': float(intercept), 'threshold': float(threshold), 'm_t': None if m_t is None else float(m_t), 'g_t': None if g_t is None else float(g_t), 'M_t': float(M), 'G_t': float(G), 'continuation_benefit': float(v), 'turn_position': turn_position, 'features': features, 'parameters': {'w_M': float(w_M), 'w_G': float(w_G), 'w_v': float(w_v), 'w_d': float(w_d), 'b': float(intercept), 'theta': float(threshold), 'b_minus_theta': float(intercept) - float(threshold), 'features': features}, 'comparison': 'strict_greater_than_threshold', 'equal_threshold_continues': True, 'no_min_turn_guard': True, 'no_forced_stop_turn': True, 'failed_does_not_default_continue': True, 'scoring_version': SCORING_VERSION, 'method': METHOD}

def degeneracy_report(parameters: Mapping[str, Any]) -> dict[str, Any]:
    w_M = float(parameters.get('w_M') or 0.0)
    w_G = float(parameters.get('w_G') or 0.0)
    w_v = float(parameters.get('w_v') or 0.0)
    w_d = float(parameters.get('w_d') or 0.0)
    features = str(parameters.get('features') or 'MGV')
    M_zero = abs(w_M) <= ZERO_TOL
    G_zero = abs(w_G) <= ZERO_TOL
    v_zero = abs(w_v) <= ZERO_TOL
    d_zero = abs(w_d) <= ZERO_TOL
    if features == 'depth':
        form = 'intercept_only; stop iff b > theta' if d_zero else 'depth_and_intercept; z = b + w_d*turn_position'
    elif features == 'M':
        form = 'intercept_only; stop iff b > theta' if M_zero else 'material_and_intercept; z = b + w_M*M_t'
    elif features == 'MG':
        if M_zero and G_zero:
            form = 'intercept_only; stop iff b > theta'
        elif G_zero:
            form = 'material_and_intercept_only; z = b + w_M*M_t'
        elif M_zero:
            form = 'processing_and_intercept_only; z = b + w_G*G_t'
        else:
            form = 'material_and_processing; z = b + w_M*M_t + w_G*G_t'
    elif M_zero and G_zero and v_zero:
        form = 'intercept_only; stop iff b > theta'
    elif M_zero and G_zero:
        form = 'continuation_and_intercept_only; z = b - w_v*v_t'
    elif v_zero and G_zero:
        form = 'material_and_intercept_only; z = b + w_M*M_t'
    elif v_zero and M_zero:
        form = 'processing_and_intercept_only; z = b + w_G*G_t'
    elif v_zero:
        form = 'material_and_processing; z = b + w_M*M_t + w_G*G_t'
    else:
        form = 'material_processing_and_continuation; z = b + w_M*M_t + w_G*G_t - w_v*v_t'
    return {'w_M_is_zero': M_zero, 'w_G_is_zero': G_zero, 'w_v_is_zero': v_zero, 'w_d_is_zero': d_zero, 'actual_form': form, 'zero_weight_allowed': True, 'b_minus_theta': float(parameters.get('b') or 0.0) - float(parameters.get('theta') or 0.0), 'b_and_theta_are_not_separate_mechanisms': True, 'parameters_not_auto_changed': True, 'signs_not_flipped_after_fit': True, 'direction_constraints': {'higher_M_cannot_decrease_z_when_w_M_nonneg': True, 'higher_G_cannot_decrease_z_when_w_G_nonneg': True, 'higher_v_cannot_increase_z_when_w_v_nonneg': True}}
