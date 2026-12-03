from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Turn-level stop metrics and session timing without threshold search or OOF."""
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any
from data.adapter import sample_id
from simulation.stop.data import CONDITIONS, CONDITION_LABELS, length_group
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 20260917
COMPARISONS = (('dynamic', 'fixed'), ('dynamic', 'direct'), ('dynamic', 'dynamic_masked'))
TIMING_CATEGORIES = ('on_time', 'early', 'never_stop')

def safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0

def confusion(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for row in rows:
        pred = int(row['predicted_stop'])
        true = int(row['true_stop'])
        tp += pred == 1 and true == 1
        fp += pred == 1 and true == 0
        fn += pred == 0 and true == 1
        tn += pred == 0 and true == 0
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    return {'n': len(rows), 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'precision': precision, 'recall': recall, 'f1': safe_div(2 * precision * recall, precision + recall), 'accuracy': safe_div(tp + tn, tp + fp + fn + tn), 'predicted_stop_rate': safe_div(tp + fp, len(rows) or 1), 'true_stop_rate': safe_div(tp + fn, len(rows) or 1)}

def session_timing_categories(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError('session timing requires rows')
    ordered = sorted(rows, key=lambda item: int(item['turn_position']))
    positions = [int(item['turn_position']) for item in ordered]
    if positions != list(range(1, len(positions) + 1)):
        raise ValueError('session timing requires a contiguous complete prefix')
    if any((item.get('predicted_stop') not in {0, 1} for item in ordered)):
        raise ValueError('session timing requires a successful prediction on every recorded turn')
    true_positions = [int(item['turn_position']) for item in ordered if int(item['true_stop']) == 1]
    true_stop_turn = true_positions[0] if true_positions else int(ordered[-1]['turn_position'])
    pred_positions = [int(item['turn_position']) for item in ordered if int(item['predicted_stop']) == 1]
    first_pred = pred_positions[0] if pred_positions else None
    if first_pred is None:
        category = 'never_stop'
    elif first_pred == true_stop_turn:
        category = 'on_time'
    elif first_pred < true_stop_turn:
        category = 'early'
    else:
        category = 'unexpected_after_true_end'
    return {'session_id': str(ordered[0]['session_id']), 'n_turns': len(ordered), 'true_stop_turn': true_stop_turn, 'predicted_stop_turn': first_pred, 'predicted_stop_turn_filled_with_true_end': False, 'category': category, 'on_time': category == 'on_time', 'early': category == 'early', 'never_stop': category == 'never_stop', 'late_stop_not_observable_after_true_end': True, 'never_stop_is_not_late_stop': True}

def _group_sessions(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row['session_id'])].append(dict(row))
    return dict(grouped)

def timing_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grouped = _group_sessions(rows)
    examples = [session_timing_categories(items) for _, items in sorted(grouped.items())]
    counts = Counter((item['category'] for item in examples))
    n = len(examples) or 1
    unexpected = [item['session_id'] for item in examples if item['category'] not in TIMING_CATEGORIES]
    return {'n_sessions': len(examples), 'on_time': counts.get('on_time', 0), 'early': counts.get('early', 0), 'never_stop': counts.get('never_stop', 0), 'unexpected_after_true_end': counts.get('unexpected_after_true_end', 0), 'on_time_rate': safe_div(counts.get('on_time', 0), n), 'early_rate': safe_div(counts.get('early', 0), n), 'never_stop_rate': safe_div(counts.get('never_stop', 0), n), 'categories_mutually_exclusive_and_exhaustive': not unexpected and sum((counts[c] for c in TIMING_CATEGORIES)) == len(examples), 'never_stop_not_counted_as_late_stop': True, 'examples': examples, 'unexpected_session_ids': unexpected}

def coverage_report(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(records)
    success = [item for item in records if item.get('parse_success') and item.get('predicted_stop') in {0, 1}]
    failed = [item for item in records if not (item.get('parse_success') and item.get('predicted_stop') in {0, 1})]
    classes = Counter((str(item.get('error_class') or 'unknown') for item in failed))
    return {'n_targets': n, 'n_success': len(success), 'n_failed': len(failed), 'success_coverage': safe_div(len(success), n or 1), 'failure_types': dict(classes), 'failed_target_ids': [item.get('target_id') for item in failed], 'not_defaulted_to_continue': all((item.get('predicted_stop') is None for item in failed)), 'not_called_oof': True, 'no_threshold_search': True, 'no_classifier_training': True}

def condition_metrics(records: Sequence[Mapping[str, Any]], *, expected_turns_by_session: Mapping[str, int]) -> dict[str, Any]:
    coverage = coverage_report(records)
    success = [item for item in records if item.get('parse_success') and item.get('predicted_stop') in {0, 1}]
    turn_metrics = confusion(success) if success else confusion([])
    complete_sessions = []
    incomplete_sessions = []
    grouped = _group_sessions(success)
    for sid, expected in expected_turns_by_session.items():
        items = grouped.get(sid) or []
        if len(items) == expected and {int(item['turn_position']) for item in items} == set(range(1, expected + 1)):
            complete_sessions.extend(items)
        else:
            incomplete_sessions.append(sid)
    timing = timing_summary(complete_sessions) if complete_sessions else {'n_sessions': 0, 'on_time': 0, 'early': 0, 'never_stop': 0, 'on_time_rate': 0.0, 'early_rate': 0.0, 'never_stop_rate': 0.0, 'examples': [], 'categories_mutually_exclusive_and_exhaustive': True, 'never_stop_not_counted_as_late_stop': True}
    return {'coverage': coverage, 'turn_metrics_on_successes': turn_metrics, 'session_timing_on_complete_successes': timing, 'incomplete_session_ids': incomplete_sessions, 'n_complete_sessions': timing.get('n_sessions', 0)}

def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = int(q * (len(ordered) - 1))
    return float(ordered[index])

def common_success_rows(left: Sequence[Mapping[str, Any]], right: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    left_ok = {item['target_id']: dict(item) for item in left if item.get('parse_success') and item.get('predicted_stop') in {0, 1}}
    right_ok = {item['target_id']: dict(item) for item in right if item.get('parse_success') and item.get('predicted_stop') in {0, 1}}
    common = sorted(set(left_ok) & set(right_ok))
    return ([left_ok[key] for key in common], [right_ok[key] for key in common])

def common_complete_session_rows(left: Sequence[Mapping[str, Any]], right: Sequence[Mapping[str, Any]], expected_turns_by_session: Mapping[str, int]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    left_ok, right_ok = common_success_rows(left, right)
    left_g = _group_sessions(left_ok)
    right_g = _group_sessions(right_ok)
    sessions: list[str] = []
    left_rows: list[dict[str, Any]] = []
    right_rows: list[dict[str, Any]] = []
    for sid, expected in expected_turns_by_session.items():
        l_items = left_g.get(sid) or []
        r_items = right_g.get(sid) or []
        l_pos = {int(item['turn_position']) for item in l_items}
        r_pos = {int(item['turn_position']) for item in r_items}
        needed = set(range(1, expected + 1))
        if l_pos == needed and r_pos == needed:
            sessions.append(sid)
            left_rows.extend(sorted(l_items, key=lambda item: int(item['turn_position'])))
            right_rows.extend(sorted(r_items, key=lambda item: int(item['turn_position'])))
    return (left_rows, right_rows, sessions)

def _session_on_time_flags(grouped: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, float]:
    return {sid: float(session_timing_categories(items)['on_time']) for sid, items in grouped.items()}

def paired_bootstrap(left_rows: Sequence[Mapping[str, Any]], right_rows: Sequence[Mapping[str, Any]], *, n_bootstrap: int=BOOTSTRAP_N, seed: int=BOOTSTRAP_SEED, comparison: str, metric: str) -> dict[str, Any]:
    left = _group_sessions(left_rows)
    right = _group_sessions(right_rows)
    sessions = sorted(left)
    if sessions != sorted(right):
        raise ValueError(f'{comparison} bootstrap session sets are not paired')
    left_flags = _session_on_time_flags(left) if metric == 'on_time_rate' else {}
    right_flags = _session_on_time_flags(right) if metric == 'on_time_rate' else {}
    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(n_bootstrap):
        drawn = [rng.choice(sessions) for _ in sessions] if sessions else []
        if metric == 'f1':
            left_draw = [row for sid in drawn for row in left[sid]]
            right_draw = [row for sid in drawn for row in right[sid]]
            deltas.append(float(confusion(left_draw)['f1']) - float(confusion(right_draw)['f1']))
        elif metric == 'on_time_rate':
            n_drawn = len(drawn)
            left_rate = safe_div(sum((left_flags[sid] for sid in drawn)), n_drawn)
            right_rate = safe_div(sum((right_flags[sid] for sid in drawn)), n_drawn)
            deltas.append(left_rate - right_rate)
        else:
            raise ValueError(metric)
    if metric == 'f1':
        observed = float(confusion(left_rows)['f1']) - float(confusion(right_rows)['f1'])
    else:
        observed = float(timing_summary(left_rows)['on_time_rate']) - float(timing_summary(right_rows)['on_time_rate'])
    lo = _percentile(deltas, 0.025) if deltas else 0.0
    hi = _percentile(deltas, 0.975) if deltas else 0.0
    return {'comparison': comparison, 'metric': metric, 'n_bootstrap': n_bootstrap, 'seed': seed, 'n_sessions': len(sessions), 'method': 'resample whole sessions with replacement; paired conditions share the same draw; no refit; no prompt rewrite from the interval', 'observed_delta': observed, 'mean': float(sum(deltas) / len(deltas)) if deltas else 0.0, 'p025': lo, 'p975': hi, 'crosses_zero': lo <= 0.0 <= hi if deltas else True, 'interval_does_not_authorize_prompt_edits': True}

def pairwise_report(by_condition: Mapping[str, Sequence[Mapping[str, Any]]], expected_turns_by_session: Mapping[str, int], *, include_bootstrap: bool=True) -> dict[str, Any]:
    reports = []
    for left_name, right_name in COMPARISONS:
        left_t, right_t = common_success_rows(by_condition[left_name], by_condition[right_name])
        left_s, right_s, complete_ids = common_complete_session_rows(by_condition[left_name], by_condition[right_name], expected_turns_by_session)
        comparison = f'{CONDITION_LABELS[left_name]}-{CONDITION_LABELS[right_name]}'
        if include_bootstrap and left_t:
            bootstrap_f1: dict[str, Any] = paired_bootstrap(left_t, right_t, comparison=comparison + '/F1', metric='f1')
        elif left_t:
            bootstrap_f1 = {'deferred': True, 'reason': 'bootstrap_runs_after_all_sessions'}
        else:
            bootstrap_f1 = {'skipped': True, 'reason': 'no_common_success_targets'}
        if include_bootstrap and left_s:
            bootstrap_on_time: dict[str, Any] = paired_bootstrap(left_s, right_s, comparison=comparison + '/on_time_rate', metric='on_time_rate')
        elif left_s:
            bootstrap_on_time = {'deferred': True, 'reason': 'bootstrap_runs_after_all_sessions'}
        else:
            bootstrap_on_time = {'skipped': True, 'reason': 'no_common_complete_sessions'}
        reports.append({'comparison': comparison, 'coverage_left': coverage_report(by_condition[left_name]), 'coverage_right': coverage_report(by_condition[right_name]), 'n_common_success_targets': len(left_t), 'n_common_complete_sessions': len(complete_ids), 'common_complete_session_ids': complete_ids, 'turn_metrics_left': confusion(left_t) if left_t else confusion([]), 'turn_metrics_right': confusion(right_t) if right_t else confusion([]), 'timing_left': timing_summary(left_s) if left_s else {'n_sessions': 0, 'on_time_rate': 0.0}, 'timing_right': timing_summary(right_s) if right_s else {'n_sessions': 0, 'on_time_rate': 0.0}, 'bootstrap_f1': bootstrap_f1, 'bootstrap_on_time_rate': bootstrap_on_time, 'first_stop_definition_not_changed_by_missing_turns': True})
    return {'comparisons': reports}

def subgroup_report(records: Sequence[Mapping[str, Any]], rows_by_target: Mapping[str, Mapping[str, Any]], expected_turns_by_session: Mapping[str, int]) -> dict[str, Any]:
    success = [item for item in records if item.get('parse_success') and item.get('predicted_stop') in {0, 1}]
    empty: list[dict[str, Any]] = []
    nonempty: list[dict[str, Any]] = []
    for item in success:
        source = rows_by_target[str(item['target_id'])]
        clicks = ((source.get('sanitized_stop_history_through_current_turn') or {}).get('current_turn_observation') or {}).get('clicked_results')
        if clicks == []:
            empty.append(item)
        else:
            nonempty.append(item)
    by_length: dict[str, list[dict[str, Any]]] = defaultdict(list)
    grouped = _group_sessions(success)
    for sid, items in grouped.items():
        by_length[length_group(expected_turns_by_session[sid])].extend(items)
    return {'empty_click_turns': confusion(empty), 'nonempty_click_turns': confusion(nonempty), 'session_length_2': confusion(by_length.get('len2') or []), 'session_length_3': confusion(by_length.get('len3') or []), 'session_length_ge4': confusion(by_length.get('len_ge4') or []), 'subgroups_are_evaluation_only': True, 'not_used_as_model_input_or_stop_threshold': True}

def evaluate_run(by_condition: Mapping[str, Sequence[Mapping[str, Any]]], rows: Sequence[Mapping[str, Any]], *, include_bootstrap: bool=True) -> dict[str, Any]:
    expected = {}
    rows_by_target = {}
    for row in rows:
        sid = str(row['session_id'])
        expected[sid] = int(row['session_query_count'])
        rows_by_target[sample_id(row)] = row
    per_condition = {}
    for name in CONDITIONS:
        per_condition[name] = {'label': CONDITION_LABELS[name], **condition_metrics(by_condition[name], expected_turns_by_session=expected), 'subgroups': subgroup_report(by_condition[name], rows_by_target, expected)}
    return {'method': 'stop_need_tracking_v1', 'not_oof': True, 'no_classifier_training': True, 'no_threshold_search': True, 'conditions': per_condition, 'pairwise': pairwise_report(by_condition, expected, include_bootstrap=include_bootstrap), 'bootstrap_n': BOOTSTRAP_N, 'bootstrap_seed': BOOTSTRAP_SEED}
