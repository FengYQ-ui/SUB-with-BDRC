from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Complete stop-request identity and cross-condition reuse of legal responses.

Condition names, output paths, and other metadata that never enter the model
are not part of the identity. The original request_hash is not rewritten.
"""
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from utils.hashing import sha256_json
from simulation.stop.data import CONDITIONS
from simulation.stop.parser import parse_stop_decision
METHOD = 'stop_need_tracking_v1'
REQUEST_KEYS = ('model', 'messages', 'temperature', 'stream', 'max_tokens', 'reasoning_effort')
BINDING_KEYS_NOT_IN_MODEL = frozenset({'condition'})
TIMESTAMP_FIELDS = ('created_at', 'created', 'saved_at', 'timestamp', 'requested_at', 'completed_at')
SOURCE_PRIORITY = tuple(CONDITIONS)
SELECTION_RULES = {'recorded_before_selection': True, 'reads_stop_label': False, 'reads_evaluation_metrics': False, 'primary': {'name': 'earliest_legal_then_source_priority', 'steps': ['Keep only attempts that already parse as a legal STOP/CONTINUE decision.', 'If at least one candidate has an explicit timestamp field, choose the earliest timestamp.', 'If no candidate has a timestamp, apply SOURCE_PRIORITY as a supplement: ' + ', '.join(SOURCE_PRIORITY) + '. This is the generator loop order, not an evaluation ranking.', 'Within one checkpoint, keep first_legal_attempt (lowest attempt_index).', 'Tie-break by target_id, then source condition, then path. Never read true_stop or metrics.']}, 'sensitivity_fixed': {'name': 'fixed_source_for_fixed_dynamic_shared_requests', 'applies_when': 'A complete request has legal responses from both Fixed and Dynamic.', 'action': 'All Fixed and Dynamic targets for that request use the Fixed legal response.', 'other_shared_requests': 'Use the primary rule.'}, 'sensitivity_dynamic': {'name': 'dynamic_source_for_fixed_dynamic_shared_requests', 'applies_when': 'A complete request has legal responses from both Fixed and Dynamic.', 'action': 'All Fixed and Dynamic targets for that request use the Dynamic legal response.', 'other_shared_requests': 'Use the primary rule.'}, 'source_priority': list(SOURCE_PRIORITY)}

def complete_request_identity(request_payload: Mapping[str, Any] | None, *, stage: str) -> dict[str, Any] | None:
    if not isinstance(request_payload, Mapping):
        return None
    missing = [key for key in REQUEST_KEYS if key not in request_payload]
    if missing:
        return None
    return {'method': METHOD, 'stage': stage, 'request_payload': {key: request_payload[key] for key in REQUEST_KEYS}}

def complete_request_id(identity: Mapping[str, Any] | None) -> str | None:
    if not identity:
        return None
    return sha256_json(identity)

def identity_from_checkpoint(checkpoint: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not checkpoint:
        return None
    payload = checkpoint.get('request_payload')
    stage = str(checkpoint.get('stage') or 'stop_decision')
    return complete_request_identity(payload if isinstance(payload, Mapping) else None, stage=stage)

def id_from_checkpoint(checkpoint: Mapping[str, Any] | None) -> str | None:
    return complete_request_id(identity_from_checkpoint(checkpoint))

def model_facing_binding(binding: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(binding, Mapping):
        return {}
    return {key: value for key, value in binding.items() if key not in BINDING_KEYS_NOT_IN_MODEL}

def extract_timestamp(value: Any) -> str | None:
    if isinstance(value, Mapping):
        for key in TIMESTAMP_FIELDS:
            found = value.get(key)
            if isinstance(found, (str, int, float)) and str(found):
                return str(found)
        for child in value.values():
            found = extract_timestamp(child)
            if found:
                return found
    if isinstance(value, list):
        for child in value:
            found = extract_timestamp(child)
            if found:
                return found
    return None

def candidate_timestamp(checkpoint: Mapping[str, Any], attempt: Mapping[str, Any]) -> str | None:
    return extract_timestamp(attempt) or extract_timestamp(checkpoint)

def revalidate_legal_stop(checkpoint: Mapping[str, Any] | None, *, allowed_evidence_ids: set[str] | None=None) -> dict[str, Any] | None:
    from simulation.stop.runner import first_legal_attempt
    legal = first_legal_attempt(checkpoint)
    if not legal:
        return None
    raw = str(legal.get('raw_response') or '')
    if not raw:
        return None
    allowed = allowed_evidence_ids
    if allowed is None:
        stored = checkpoint.get('allowed_evidence_ids') if checkpoint else None
        if isinstance(stored, list):
            allowed = set((str(item) for item in stored))
    parsed = parse_stop_decision(raw, allowed_evidence_ids=allowed)
    if not parsed.get('parse_success') or parsed.get('predicted_stop') not in {0, 1}:
        return None
    if parsed.get('decision') not in {'STOP', 'CONTINUE'}:
        return None
    return {'raw_response': raw, 'parsed': parsed, 'transport': legal.get('transport') or {}, 'attempt_index': legal.get('attempt_index')}

def _source_rank(condition: str) -> int:
    try:
        return SOURCE_PRIORITY.index(condition)
    except ValueError:
        return len(SOURCE_PRIORITY)

def select_primary_candidate(candidates: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    legal = [dict(item) for item in candidates if item.get('legal')]
    if not legal:
        return None
    stamped = [item for item in legal if item.get('timestamp')]
    if stamped:
        stamped.sort(key=lambda item: (str(item['timestamp']), str(item.get('target_id') or ''), _source_rank(str(item.get('condition') or '')), str(item.get('path') or '')))
        chosen = stamped[0]
        chosen['selection_rule'] = 'earliest_timestamp'
        chosen['source_priority_used'] = False
        return chosen
    legal.sort(key=lambda item: (_source_rank(str(item.get('condition') or '')), str(item.get('target_id') or ''), int(item.get('attempt_index') or 0), str(item.get('path') or '')))
    chosen = legal[0]
    chosen['selection_rule'] = 'source_priority_supplement'
    chosen['source_priority_used'] = True
    return chosen

def select_for_version(candidates: Sequence[Mapping[str, Any]], *, version: str) -> dict[str, Any] | None:
    legal = [item for item in candidates if item.get('legal')]
    if not legal:
        return None
    conditions = {str(item.get('condition')) for item in legal}
    if version in {'sensitivity_fixed', 'sensitivity_dynamic'} and {'fixed', 'dynamic'} <= conditions:
        wanted = 'fixed' if version == 'sensitivity_fixed' else 'dynamic'
        subset = [item for item in legal if item.get('condition') == wanted]
        chosen = select_primary_candidate(subset)
        if chosen:
            chosen['selection_rule'] = f'{version}:{wanted}_source'
            chosen['source_priority_used'] = False
            chosen['sensitivity_source'] = wanted
        return chosen
    return select_primary_candidate(legal)

def make_candidate(checkpoint: Mapping[str, Any], path: Path, *, root: Path | None=None) -> dict[str, Any] | None:
    legal = revalidate_legal_stop(checkpoint)
    if not legal:
        return None
    identity = identity_from_checkpoint(checkpoint)
    request_id = complete_request_id(identity)
    if not request_id:
        return None
    rel = str(path)
    if root is not None:
        try:
            rel = str(path.resolve().relative_to(root.resolve())).replace('\\', '/')
        except ValueError:
            rel = str(path).replace('\\', '/')
    parsed = legal['parsed']
    output = parsed.get('output') or {}
    return {'complete_request_id': request_id, 'original_request_hash': checkpoint.get('request_hash'), 'condition': checkpoint.get('condition'), 'target_id': checkpoint.get('target_id'), 'session_id': checkpoint.get('session_id'), 'turn_position': checkpoint.get('turn_position'), 'path': rel, 'legal': True, 'timestamp': candidate_timestamp(checkpoint, legal), 'attempt_index': legal.get('attempt_index'), 'decision': parsed.get('decision'), 'predicted_stop': parsed.get('predicted_stop'), 'reason': output.get('reason'), 'evidence_ids': list(output.get('evidence_ids') or []), 'raw_response': legal['raw_response'], 'parsed': parsed, 'transport': legal.get('transport') or {}}

class StopShareIndex:
    """In-memory index of legal stop responses keyed by complete_request_id."""

    def __init__(self, output_dir: Path, *, root: Path | None=None):
        self.output_dir = Path(output_dir)
        self.root = root
        self.by_id: dict[str, list[dict[str, Any]]] = {}

    def load(self) -> None:
        self.by_id = {}
        root = self.output_dir / 'checkpoints' / 'stop'
        if not root.is_dir():
            return
        for condition_dir in sorted((path for path in root.iterdir() if path.is_dir())):
            for path in sorted(condition_dir.glob('*.json')):
                try:
                    checkpoint = json.loads(path.read_text(encoding='utf-8'))
                except (OSError, json.JSONDecodeError):
                    continue
                if not isinstance(checkpoint, dict):
                    continue
                self.register(checkpoint, path)

    def register(self, checkpoint: Mapping[str, Any], path: Path) -> None:
        candidate = make_candidate(checkpoint, path, root=self.root)
        if not candidate:
            return
        bucket = self.by_id.setdefault(str(candidate['complete_request_id']), [])
        bucket[:] = [item for item in bucket if not (item.get('condition') == candidate['condition'] and item.get('target_id') == candidate['target_id'])]
        bucket.append(candidate)

    def find(self, request_id: str | None, *, exclude_path: str | None=None) -> list[dict[str, Any]]:
        if not request_id:
            return []
        items = list(self.by_id.get(request_id) or [])
        if exclude_path:
            items = [item for item in items if item.get('path') != exclude_path]
        return items

def apply_shared_output(record: dict[str, Any], chosen: Mapping[str, Any], *, rule: str) -> dict[str, Any]:
    updated = dict(record)
    original_pred = record.get('predicted_stop')
    original_decision = record.get('decision')
    original_raw = record.get('raw_response')
    updated['predicted_stop'] = chosen.get('predicted_stop')
    updated['decision'] = chosen.get('decision')
    updated['reason'] = chosen.get('reason')
    updated['evidence_ids'] = list(chosen.get('evidence_ids') or [])
    updated['parse_success'] = True
    updated['error_class'] = None
    updated['errors'] = []
    updated['shared_response'] = {'complete_request_id': chosen.get('complete_request_id'), 'original_request_hash': chosen.get('original_request_hash') or record.get('request_hash'), 'source_condition': chosen.get('condition'), 'source_target_id': chosen.get('target_id'), 'source_path': chosen.get('path'), 'selection_rule': chosen.get('selection_rule') or rule, 'source_priority_used': bool(chosen.get('source_priority_used')), 'prediction_changed': original_pred != chosen.get('predicted_stop') or original_decision != chosen.get('decision'), 'raw_changed': original_raw is not None and original_raw != chosen.get('raw_response')}
    if 'raw_response' in record or chosen.get('raw_response'):
        updated['raw_response'] = chosen.get('raw_response')
    return updated
