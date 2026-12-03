from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from collections.abc import Mapping, Sequence
from typing import Any
FROZEN_THRESHOLD = 7
SUPPORTED_DEVELOPMENT_THRESHOLDS = (4, 5, 6, 7, 8)

def select_by_threshold(stage1_output: Mapping[str, Any], stage2_output: Mapping[str, Any], visible_ranks: Sequence[int], threshold: int) -> dict[str, Any]:
    if type(threshold) is not int or not 0 <= threshold <= 10:
        raise ValueError('threshold must be an integer within 0..10')
    pool = list(stage1_output['candidate_pool'])
    if not set(pool).issubset(set(visible_ranks)):
        raise ValueError('candidate_pool is outside visible_ranks')
    assessments = {int(item['rank']): item for item in stage2_output['candidate_assessments']}
    if list(assessments) != pool:
        raise ValueError('Stage 2 assessment order does not match candidate_pool')
    final_clicks = sorted((rank for rank in pool if int(assessments[rank]['click_propensity_score']) >= threshold))
    trace = [{'rank': rank, 'click_propensity_score': assessments[rank]['click_propensity_score'], 'selected': rank in final_clicks, 'reason': 'score_at_or_above_threshold' if rank in final_clicks else 'score_below_threshold'} for rank in pool]
    return {'final_clicks': final_clicks, 'threshold': threshold, 'selection_trace': trace, 'candidate_pool': pool, 'final_clicks_subset_candidate_pool': set(final_clicks).issubset(set(pool))}

def threshold_selection_key(metrics: Mapping[str, Any], threshold: int):
    return (float(metrics['f1']), float(metrics['clicked_set_f1']), float(metrics['recall']), float(metrics['precision']), -float(metrics['average_predicted_clicks']), threshold)
