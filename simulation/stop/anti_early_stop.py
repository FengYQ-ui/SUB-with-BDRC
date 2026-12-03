from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Rule veto for need-conditioned STOP decisions.

This class does not replace the frozen semantic-depth stop method and is not
applied to stored Direct / Fixed / Dynamic / Masked predictions unless called.
Predicted clicks are not an input. ``current_clicks`` and
``historical_clicks_count`` must be observed log clicks.
"""
from collections.abc import Mapping, Sequence
from typing import Any, Literal
from simulation.stop.evidence import raw_current_clicks
Decision = Literal['STOP', 'CONTINUE']
PROTECTION_TURNS = 2
ZERO_CLICK_REASON = 'Anti-Early Stop: Zero clicks recorded so far.'
MIN_DEPTH_REASON = 'Anti-Early Stop: Too early to stop without explicit clicks.'
CONTINUE_REASON = 'LLM CONTINUE passed through.'
STOP_ACCEPTED_REASON = 'LLM STOP accepted.'

class ClickObservationUnavailable(Exception):
    """Observed click lists are absent and must not be treated as zero clicks."""

class AntiEarlyStopArbiter:
    """Overturn an LLM STOP when the recorded click evidence is too weak."""

    def __init__(self) -> None:
        self.last_trace: dict[str, Any] = {}

    def evaluate(self, llm_decision: str, current_clicks: Sequence[Any], historical_clicks_count: int, turn_count: int) -> tuple[str, str]:
        decision = self._decision(llm_decision)
        if isinstance(current_clicks, (str, bytes)) or not isinstance(current_clicks, Sequence):
            raise TypeError('current_clicks must be a sequence of observed click records')
        if type(historical_clicks_count) is not int or historical_clicks_count < 0:
            raise ValueError('historical_clicks_count must be a non-negative integer')
        if type(turn_count) is not int or turn_count < 1:
            raise ValueError('turn_count must be a positive integer')
        clicks_empty = len(current_clicks) == 0
        if decision == 'CONTINUE':
            final: Decision = 'CONTINUE'
            reason = CONTINUE_REASON
            rule = None
        elif clicks_empty and historical_clicks_count == 0:
            final = 'CONTINUE'
            reason = ZERO_CLICK_REASON
            rule = 'zero_click_veto'
        elif turn_count <= PROTECTION_TURNS and clicks_empty:
            final = 'CONTINUE'
            reason = MIN_DEPTH_REASON
            rule = 'minimum_depth_protection'
        else:
            final = 'STOP'
            reason = STOP_ACCEPTED_REASON
            rule = None
        self.last_trace = {'llm_decision': decision, 'current_clicks_empty': clicks_empty, 'historical_clicks_count': historical_clicks_count, 'turn_count': turn_count, 'protection_turns': PROTECTION_TURNS, 'rule': rule, 'final_decision': final, 'reason': reason, 'overturned': decision == 'STOP' and final == 'CONTINUE', 'predicted_stop_does_not_truncate': True, 'uses_observed_clicks_only': True}
        return (final, reason)

    @staticmethod
    def _decision(llm_decision: str) -> Decision:
        if llm_decision == 'CONTINUE':
            return 'CONTINUE'
        if llm_decision == 'STOP':
            return 'STOP'
        raise ValueError(f'invalid LLM decision: {llm_decision}')

def continuation_after_llm(llm_decision: str | None, current_clicks: Sequence[Any] | None, historical_clicks_count: int, turn_count: int, arbiter: AntiEarlyStopArbiter | None=None) -> dict[str, Any]:
    """Gate one turn. Break only when the arbiter's final decision is STOP."""
    if llm_decision not in {'STOP', 'CONTINUE'} or current_clicks is None:
        return {'applied': False, 'break_session': False, 'overturned': False, 'llm_decision': llm_decision, 'final_decision': None, 'reason': None}
    final_decision, reason = (arbiter or AntiEarlyStopArbiter()).evaluate(llm_decision, current_clicks, historical_clicks_count, turn_count)
    overturned = llm_decision == 'STOP' and final_decision == 'CONTINUE'
    return {'applied': True, 'break_session': final_decision == 'STOP', 'overturned': overturned, 'llm_decision': llm_decision, 'final_decision': final_decision, 'reason': reason}

def observed_click_inputs(row: Mapping[str, Any]) -> tuple[list[dict[str, Any]], int]:
    """Return this turn's observed clicks and the click count from earlier turns."""
    history = row.get('sanitized_observed_history_before_current_turn')
    turns = history.get('turns') if isinstance(history, Mapping) else None
    if not isinstance(turns, list):
        raise ClickObservationUnavailable('history click lists are missing')
    current_position = int(row['turn_position'])
    historical = 0
    for turn in turns:
        if not isinstance(turn, Mapping) or type(turn.get('turn_position')) is not int:
            raise ClickObservationUnavailable('history turn is not an observed object')
        if int(turn['turn_position']) >= current_position:
            raise ValueError('history contains the current or a future turn')
        clicks = turn.get('clicked_results')
        if not isinstance(clicks, list) or any((not isinstance(item, Mapping) for item in clicks)):
            raise ClickObservationUnavailable('history clicked_results is not an observed list')
        historical += len(clicks)
    current = raw_current_clicks(row)
    if current['availability'] != 'observed':
        raise ClickObservationUnavailable('current clicked_results is not an observed list')
    return (list(current['clicked_results']), historical)

def apply_to_prediction(record: Mapping[str, Any], row: Mapping[str, Any], arbiter: AntiEarlyStopArbiter | None=None) -> dict[str, Any]:
    """Copy one stored LLM prediction and, if it parsed, apply the veto."""
    out = dict(record)
    out['llm_decision'] = record.get('decision')
    out['llm_predicted_stop'] = record.get('predicted_stop')
    out['anti_early_stop_applied'] = False
    success = bool(record.get('parse_success')) and record.get('decision') in {'STOP', 'CONTINUE'}
    if not success or record.get('predicted_stop') not in {0, 1}:
        out['arbiter_status'] = 'llm_not_successful'
        out['overturned'] = False
        return out
    clicks, historical = observed_click_inputs(row)
    final, reason = (arbiter or AntiEarlyStopArbiter()).evaluate(str(record['decision']), clicks, historical, int(row['turn_position']))
    out['decision'] = final
    out['predicted_stop'] = 1 if final == 'STOP' else 0
    out['arbiter_reason'] = reason
    out['arbiter_status'] = 'applied'
    out['anti_early_stop_applied'] = True
    out['overturned'] = record.get('decision') == 'STOP' and final == 'CONTINUE'
    out['current_clicks_empty'] = len(clicks) == 0
    out['historical_clicks_count'] = historical
    return out
