from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Heuristic reading of need-record quality for the pilot. Not labels and not a stop rule."""
import re
from collections.abc import Mapping, Sequence
from typing import Any
from data.adapter import sample_id
from data.prompt_views import clean_text, history_turns
from simulation.stop.encoding import raw_current_clicks
BODY_MARKERS = ('the page says', 'the article', 'after reading', 'full text', '正文', '读完', '网页里写', '文章指出', '页面内容显示')

def _visible_text(row: Mapping[str, Any]) -> str:
    parts = [clean_text(row.get('task_description')), clean_text(row.get('current_query'))]
    for turn in history_turns(row):
        parts.append(clean_text(turn.get('query')))
        for item in turn.get('clicked_results') or []:
            if isinstance(item, Mapping):
                parts.extend([clean_text(item.get('title')), clean_text(item.get('snippet'))])
    observed = raw_current_clicks(row)
    if observed['availability'] == 'observed':
        for item in observed['clicked_results'] or []:
            parts.extend([clean_text(item.get('title')), clean_text(item.get('snippet'))])
    return ' '.join((part for part in parts if part)).lower()

def _tokens(text: str) -> set[str]:
    return {item for item in re.findall('[A-Za-z0-9\\u4e00-\\u9fff]{2,}', text.lower()) if item}

def review_need_quality(need_records: Sequence[Mapping[str, Any]], by_condition: Mapping[str, Sequence[Mapping[str, Any]]], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rows_by_id = {sample_id(row): row for row in rows}
    by_session: dict[str, list[dict[str, Any]]] = {}
    for item in need_records:
        by_session.setdefault(str(item['session_id']), []).append(dict(item))
    cases: list[dict[str, Any]] = []
    for sid, items in sorted(by_session.items()):
        ordered = sorted(items, key=lambda row: int(row['turn_position']))
        previous_text = ''
        for item in ordered:
            row = rows_by_id[str(item['target_id'])]
            output = item.get('output') or {}
            flags: list[str] = []
            visible = _visible_text(row)
            session_need = str(output.get('session_need') or '')
            focus = str(output.get('current_focus') or '')
            expected = str(output.get('expected_answer') or '')
            combined = f'{session_need} {focus} {expected}'
            extra_tokens = _tokens(combined) - _tokens(visible)
            if len(extra_tokens) >= 8 and session_need:
                flags.append('possible_unauthorized_need_expansion')
            if session_need and focus and (session_need.strip() == focus.strip()):
                flags.append('current_focus_replaces_session_need')
            updates = output.get('updates') or []
            if previous_text and combined != previous_text:
                new_evidence = any((update.get('evidence_ids') for update in updates if isinstance(update, Mapping)))
                if not new_evidence and len(combined) > len(previous_text) + 40:
                    flags.append('more_specific_without_new_evidence')
            lowered = combined.lower()
            if any((marker in lowered for marker in BODY_MARKERS)):
                flags.append('possible_click_treated_as_page_body')
            previous_text = combined
            cases.append({'session_id': sid, 'turn_position': item['turn_position'], 'target_id': item['target_id'], 'parse_success': item.get('parse_success'), 'session_need': session_need, 'current_focus': focus, 'expected_answer': expected, 'uncertain_points': output.get('uncertain_points') or [], 'updates': updates, 'heuristic_flags': flags, 'not_a_gold_label': True})
    stop_citations = []
    for condition, records in by_condition.items():
        if condition == 'direct':
            continue
        for item in records:
            reason = str(item.get('reason') or '')
            need = item.get('current_need_state') or {}
            cited = False
            for field in ('session_need', 'current_focus', 'expected_answer'):
                snippet = str(need.get(field) or '').strip()
                if snippet and (snippet[:24] in reason or field in reason):
                    cited = True
            stop_citations.append({'condition': condition, 'target_id': item.get('target_id'), 'reason_mentions_need_record': cited, 'reason': reason, 'decision': item.get('decision')})
    n_flags = sum((1 for item in cases if item['heuristic_flags']))
    n_cited = sum((1 for item in stop_citations if item['reason_mentions_need_record']))
    return {'n_need_records': len(need_records), 'n_flagged_need_records': n_flags, 'n_stop_reasons_inspected': len(stop_citations), 'n_stop_reasons_mention_need_record': n_cited, 'heuristics_are_not_labels': True, 'cases': cases, 'stop_citations': stop_citations}
