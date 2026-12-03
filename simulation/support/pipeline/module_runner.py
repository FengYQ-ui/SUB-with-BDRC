from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from pathlib import Path
from typing import Any
from simulation.support.legacy_click.parser import parse_stage1, parse_stage2, repair_prompt
from simulation.support.legacy_click.prompt_builder import stage1_prompt, stage2_prompt
from simulation.support.legacy_click.selector import select_by_threshold
from utils.dataset_artifacts import DatasetModuleArtifacts
from utils.hashing import sha256_text
from utils.io import read_json
from data.adapter import sample_id
from evaluation.metrics.click_metrics import click_metrics
from evaluation.metrics.query_metrics import query_metrics
from evaluation.metrics.stop_metrics import stop_metrics
from simulation.support.pipeline.replay import require_sample_ids
from simulation.support.pipeline.thresholds import tune_click_threshold, tune_stop_threshold
from simulation.query.response_parser import parse_syntax_only_query
from simulation.query.prompt_builder import render_prompt as render_query_prompt
from simulation.support.legacy_stop.parser import parse_auxiliary_click, parse_stop
from simulation.support.legacy_stop.prompt_builder import auxiliary_click_prompt, stop_prompt
from simulation.support.legacy_stop.runner import AUX_CLICK, CONTROL, NO_PROGRESS, _api_record
from simulation.support.legacy_stop.scorer import rows_by_session, semantic_depth_score

def _call_metadata(result: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in result.items() if key != 'raw_response'}

def run_query_dataset(rows: list[dict[str, Any]], *, mode: str, split: str, prompt_path: Path, output_dir: Path, data_path: Path, provider_metadata: dict[str, Any], client: Any | None, replay: dict[str, dict[str, Any]] | None, resume: bool, max_tokens: int=700) -> dict[str, Any]:
    ids = [sample_id(row) for row in rows]
    if mode == 'replay':
        require_sample_ids(replay or {}, ids, 'query')
    artifacts = DatasetModuleArtifacts(output_dir, module='query', mode=mode, split=split, config={'method': 'syntax_only_query', 'max_tokens': max_tokens, 'api_call_policy': {'temperature': 0, 'timeout_seconds': 120, 'max_retries': 3}}, data_path=data_path, prompt_paths=[prompt_path], provider=provider_metadata, resume=resume)
    cached = artifacts.latest_raw() if resume else {}
    predictions: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    failures = 0
    for row in rows:
        sid = sample_id(row)
        prompt, inputs = render_query_prompt(row, prompt_path)
        record = cached.get(sid)
        reused = bool(record and record.get('success'))
        if reused:
            raw = str(record['raw_response'])
            call = {'resumed_from_saved_success': True, 'api_called': False}
        elif mode == 'replay':
            source = (replay or {})[sid]
            raw = str(source['raw_response'])
            call = {'api_called': False, 'source': source['source'], 'mode': 'saved_raw_response_replay'}
        else:
            result = client.chat(prompt, max_tokens=max_tokens)
            raw = str(result.get('raw_response') or '')
            call = {'api_called': True, **_call_metadata(result)}
        parsed = parse_syntax_only_query(raw)
        success = bool(parsed['parse_success'])
        if not reused:
            artifacts.raw({'sample_id': sid, 'rendered_prompt': prompt, 'rendered_prompt_sha256': sha256_text(prompt), 'raw_response': raw, 'call': call, 'success': success})
        prediction = {'sample_id': sid, 'session_id': row['session_id'], 'turn_id': row['turn_id'], 'turn_position': row['turn_position'], 'input_fields': sorted(inputs), 'parsed': parsed, 'predicted_query': parsed['query'], 'parse_success': success}
        predictions.append(prediction)
        if not success:
            failures += 1
            artifacts.error({'sample_id': sid, 'stage': 'parse', 'error': parsed['error'], 'call': call})
        metric_rows.append({'predicted_query': parsed['query'], 'reference_query': row['current_query'], 'parse_success': success})
    artifacts.predictions(predictions)
    metrics = query_metrics(metric_rows)
    artifacts.finish(metrics=metrics, counts={'turns': len(rows), 'predictions': len(predictions), 'failures': failures, 'resumed_successes': sum((bool(cached.get(sid, {}).get('success')) for sid in ids))})
    return {'metrics': metrics, 'predictions': predictions}

def _click_replay_prompt(row: dict[str, Any], parsed_stage1: dict[str, Any], prompt_path: Path, source1: dict[str, Any], source2: dict[str, Any]) -> str:
    raw_prompt, _ = stage2_prompt(row, parsed_stage1['output'], prompt_path)
    persisted = (source1.get('source_record') or {}).get('final_output')
    expected = str((source2.get('source_record') or {}).get('rendered_prompt_sha256') or '').lower()
    if persisted and expected:
        persisted_prompt, _ = stage2_prompt(row, persisted, prompt_path)
        if sha256_text(raw_prompt).lower() != expected:
            return persisted_prompt
    return raw_prompt

def run_click_dataset(rows: list[dict[str, Any]], *, mode: str, split: str, stage1_prompt_path: Path, stage1_schema_path: Path, stage2_prompt_path: Path, stage2_schema_path: Path, output_dir: Path, data_path: Path, provider_metadata: dict[str, Any], client: Any | None, replay_stage1: dict[str, dict[str, Any]] | None, replay_stage2: dict[str, dict[str, Any]] | None, resume: bool, threshold: int | None, threshold_source: str, threshold_candidates: list[int] | None=None, max_tokens: int=1800) -> dict[str, Any]:
    ids = [sample_id(row) for row in rows]
    if mode == 'replay':
        require_sample_ids(replay_stage1 or {}, ids, 'click stage 1')
        require_sample_ids(replay_stage2 or {}, ids, 'click stage 2')
    schema1 = read_json(stage1_schema_path)
    schema2 = read_json(stage2_schema_path)
    artifacts = DatasetModuleArtifacts(output_dir, module='click', mode=mode, split=split, config={'method': 'C25_candidate_click_propensity_threshold_v1', 'threshold_strategy': threshold_source, 'max_tokens': max_tokens, 'api_call_policy': {'temperature': 0, 'timeout_seconds': 120, 'max_retries': 3}}, data_path=data_path, prompt_paths=[stage1_prompt_path, stage2_prompt_path], provider=provider_metadata, resume=resume)
    cached = artifacts.latest_raw() if resume else {}
    bases: list[dict[str, Any]] = []
    failed_predictions: list[dict[str, Any]] = []
    failures = 0
    for row in rows:
        sid = sample_id(row)
        prompt1, public = stage1_prompt(row, stage1_prompt_path)
        previous = cached.get(sid)
        reused = bool(previous and previous.get('success'))
        repair1: dict[str, Any] | None = None
        repair2: dict[str, Any] | None = None
        if reused:
            raw1 = str(previous['stage1']['raw_response'])
            call1 = {'resumed_from_saved_success': True, 'api_called': False}
        elif mode == 'replay':
            source1 = (replay_stage1 or {})[sid]
            raw1 = str(source1['raw_response'])
            call1 = {'api_called': False, 'source': source1['source'], 'mode': 'saved_raw_response_replay'}
        else:
            result1 = client.chat(prompt1, max_tokens=max_tokens)
            raw1 = str(result1.get('raw_response') or '')
            call1 = {'api_called': True, **_call_metadata(result1)}
        initial_raw1 = raw1
        parsed1 = parse_stage1(raw1, public['visible_ranks'], schema1)
        if mode == 'api' and (not reused) and (not parsed1['parse_success']):
            repair_prompt1 = repair_prompt('Stage 1', raw1, schema1, parsed1['errors'])
            result = client.chat(repair_prompt1, max_tokens=max_tokens)
            repaired = str(result.get('raw_response') or '')
            reparsed = parse_stage1(repaired, public['visible_ranks'], schema1)
            repair1 = {'rendered_prompt': repair_prompt1, 'rendered_prompt_sha256': sha256_text(repair_prompt1), 'raw_response': repaired, 'call': {'api_called': True, **_call_metadata(result)}, 'parse_success': reparsed['parse_success']}
            if reparsed['parse_success']:
                raw1, parsed1 = (repaired, reparsed)
        if not parsed1['parse_success']:
            failures += 1
            if not reused:
                artifacts.raw({'sample_id': sid, 'stage1': {'rendered_prompt': prompt1, 'rendered_prompt_sha256': sha256_text(prompt1), 'initial_raw_response': initial_raw1, 'raw_response': raw1, 'call': call1, 'repair': repair1}, 'stage2': None, 'success': False})
            artifacts.error({'sample_id': sid, 'stage': 'click_stage1', 'errors': parsed1['errors'], 'call': call1, 'repair': repair1})
            failed_predictions.append({'sample_id': sid, 'session_id': row['session_id'], 'turn_id': row['turn_id'], 'turn_position': row['turn_position'], 'visible_ranks': public['visible_ranks'], 'candidate_pool': [], 'click_propensity_scores': {}, 'final_clicks': [], 'parsed_stage1': parsed1, 'parsed_stage2': None, 'parse_success': False})
            continue
        if reused:
            prompt2, _ = stage2_prompt(row, parsed1['output'], stage2_prompt_path)
            raw2 = str(previous['stage2']['raw_response'])
            call2 = {'resumed_from_saved_success': True, 'api_called': False}
        elif mode == 'replay':
            source1 = (replay_stage1 or {})[sid]
            source2 = (replay_stage2 or {})[sid]
            prompt2 = _click_replay_prompt(row, parsed1, stage2_prompt_path, source1, source2)
            raw2 = str(source2['raw_response'])
            call2 = {'api_called': False, 'source': source2['source'], 'mode': 'saved_raw_response_replay'}
        else:
            prompt2, _ = stage2_prompt(row, parsed1['output'], stage2_prompt_path)
            result2 = client.chat(prompt2, max_tokens=max_tokens)
            raw2 = str(result2.get('raw_response') or '')
            call2 = {'api_called': True, **_call_metadata(result2)}
        initial_raw2 = raw2
        parsed2 = parse_stage2(raw2, parsed1['output']['candidate_pool'], schema2)
        if mode == 'api' and (not reused) and (not parsed2['parse_success']):
            repair_prompt2 = repair_prompt('Stage 2', raw2, schema2, parsed2['errors'])
            result = client.chat(repair_prompt2, max_tokens=max_tokens)
            repaired = str(result.get('raw_response') or '')
            reparsed = parse_stage2(repaired, parsed1['output']['candidate_pool'], schema2)
            repair2 = {'rendered_prompt': repair_prompt2, 'rendered_prompt_sha256': sha256_text(repair_prompt2), 'raw_response': repaired, 'call': {'api_called': True, **_call_metadata(result)}, 'parse_success': reparsed['parse_success']}
            if reparsed['parse_success']:
                raw2, parsed2 = (repaired, reparsed)
        success = bool(parsed2['parse_success'])
        if not reused:
            artifacts.raw({'sample_id': sid, 'stage1': {'rendered_prompt': prompt1, 'rendered_prompt_sha256': sha256_text(prompt1), 'initial_raw_response': initial_raw1, 'raw_response': raw1, 'call': call1, 'repair': repair1}, 'stage2': {'rendered_prompt': prompt2, 'rendered_prompt_sha256': sha256_text(prompt2), 'initial_raw_response': initial_raw2, 'raw_response': raw2, 'call': call2, 'repair': repair2}, 'success': success})
        if not success:
            failures += 1
            artifacts.error({'sample_id': sid, 'stage': 'click_stage2', 'errors': parsed2['errors'], 'call': call2, 'repair': repair2})
            failed_predictions.append({'sample_id': sid, 'session_id': row['session_id'], 'turn_id': row['turn_id'], 'turn_position': row['turn_position'], 'visible_ranks': public['visible_ranks'], 'candidate_pool': parsed1['output']['candidate_pool'], 'click_propensity_scores': {}, 'final_clicks': [], 'parsed_stage1': parsed1, 'parsed_stage2': parsed2, 'parse_success': False})
            continue
        bases.append({'sample_id': sid, 'session_id': row['session_id'], 'turn_id': row['turn_id'], 'turn_position': row['turn_position'], 'visible_ranks': public['visible_ranks'], 'stage1_output': parsed1['output'], 'stage2_output': parsed2['output'], 'parsed_stage1': parsed1, 'parsed_stage2': parsed2})
    by_id = {sample_id(row): row for row in rows}
    tuning_report = None
    if threshold_candidates is not None:
        if failures:
            raise RuntimeError('Cannot tune click threshold with failed samples')
        threshold, tuning_report = tune_click_threshold(bases, by_id, threshold_candidates)
    if threshold is None:
        raise ValueError('Click threshold is unresolved')
    predictions = []
    for base in bases:
        selected = select_by_threshold(base['stage1_output'], base['stage2_output'], base['visible_ranks'], threshold)
        predictions.append({'sample_id': base['sample_id'], 'session_id': base['session_id'], 'turn_id': base['turn_id'], 'turn_position': base['turn_position'], 'visible_ranks': base['visible_ranks'], 'candidate_pool': base['stage1_output']['candidate_pool'], 'click_propensity_scores': {str(item['rank']): item['click_propensity_score'] for item in base['stage2_output']['candidate_assessments']}, 'parsed_stage1': base['parsed_stage1'], 'parsed_stage2': base['parsed_stage2'], **selected, 'parse_success': True})
    predictions.extend(failed_predictions)
    predictions.sort(key=lambda item: ids.index(item['sample_id']))
    artifacts.predictions(predictions)
    metric_rows = [{'visible_ranks': item['visible_ranks'], 'predicted_clicks': item['final_clicks'], 'true_clicks': by_id[item['sample_id']]['clicked_ranks'], 'parse_success': item['parse_success']} for item in predictions]
    metrics = click_metrics(metric_rows)
    if tuning_report is not None:
        metrics['development_threshold_selection'] = tuning_report
    threshold_record = {'value': threshold, 'source': threshold_source, 'tuned_on_split': 'development' if threshold_candidates is not None else None}
    artifacts.finish(metrics=metrics, counts={'turns': len(rows), 'predictions': len(predictions), 'failures': failures, 'resumed_successes': sum((bool(cached.get(sid, {}).get('success')) for sid in ids))}, threshold=threshold_record)
    return {'metrics': metrics, 'predictions': predictions, 'threshold': threshold_record}

def _raw_from_stop_source(value: dict[str, Any]) -> str:
    return str(value.get('raw_response') or '')

def run_stop_dataset(rows: list[dict[str, Any]], *, mode: str, split: str, original_prompt_path: Path, no_progress_prompt_path: Path, auxiliary_prompt_path: Path, output_dir: Path, data_path: Path, provider_metadata: dict[str, Any], client: Any | None, replay: dict[str, dict[str, dict[str, Any]]] | None, resume: bool, threshold: float | None, threshold_source: str, threshold_candidates: list[float] | None=None, max_tokens: int=900) -> dict[str, Any]:
    ids = [sample_id(row) for row in rows]
    if mode == 'replay':
        require_sample_ids(replay or {}, ids, 'stop')
        incomplete = [sid for sid in ids if set((replay or {})[sid]) != {'original_stop', 'no_progress_stop', 'auxiliary_click'}]
        if incomplete:
            raise RuntimeError(f'Stop replay dependencies incomplete for {len(incomplete)} samples')
    artifacts = DatasetModuleArtifacts(output_dir, module='stop', mode=mode, split=split, config={'method': 'S4_semantic_or_depth_score', 'threshold_strategy': threshold_source, 'c25_used_inside_s4': False, 'max_tokens': max_tokens, 'api_call_policy': {'temperature': 0, 'timeout_seconds': 120, 'max_retries': 3}}, data_path=data_path, prompt_paths=[original_prompt_path, no_progress_prompt_path, auxiliary_prompt_path], provider=provider_metadata, resume=resume)
    cached = artifacts.latest_raw() if resume else {}
    grouped = rows_by_session(rows)
    bases: list[dict[str, Any]] = []
    failures = 0
    for row in rows:
        sid = sample_id(row)
        original_prompt, original_inputs = stop_prompt(row, original_prompt_path)
        no_progress_prompt, no_progress_inputs = stop_prompt(row, no_progress_prompt_path)
        click_prompt, click_inputs = auxiliary_click_prompt(row, auxiliary_prompt_path)
        previous = cached.get(sid)
        reused = bool(previous and previous.get('success'))
        if reused:
            original_raw = _raw_from_stop_source(previous['original_stop'])
            no_progress_raw = _raw_from_stop_source(previous['no_progress_stop'])
            click_raw = _raw_from_stop_source(previous['auxiliary_click'])
            original_call = no_progress_call = click_call = {'resumed_from_saved_success': True, 'api_called': False}
        elif mode == 'replay':
            source = (replay or {})[sid]
            original_raw = _raw_from_stop_source(source['original_stop'])
            no_progress_raw = _raw_from_stop_source(source['no_progress_stop'])
            click_raw = _raw_from_stop_source(source['auxiliary_click'])
            original_call = no_progress_call = click_call = {'api_called': False, 'mode': 'saved_raw_response_replay'}
        else:
            click_result = client.chat(click_prompt, max_tokens=max_tokens)
            click_raw = str(click_result.get('raw_response') or '')
            click_call = {'api_called': True, **_call_metadata(click_result)}
            original_result = client.chat(original_prompt, max_tokens=max_tokens)
            original_raw = str(original_result.get('raw_response') or '')
            original_call = {'api_called': True, **_call_metadata(original_result)}
            no_progress_result = client.chat(no_progress_prompt, max_tokens=max_tokens)
            no_progress_raw = str(no_progress_result.get('raw_response') or '')
            no_progress_call = {'api_called': True, **_call_metadata(no_progress_result)}
        click_parsed = parse_auxiliary_click(click_raw, int(row['serp_result_count']))
        original_parsed = parse_stop(original_raw, int(row['turn_position']), forbid_progress_keys=False)
        no_progress_parsed = parse_stop(no_progress_raw, int(row['turn_position']), forbid_progress_keys=True)
        success = bool(click_parsed['parse_success'] and original_parsed['parse_success'] and no_progress_parsed['parse_success'])
        if not reused:
            artifacts.raw({'sample_id': sid, 'original_stop': {'rendered_prompt': original_prompt, 'rendered_prompt_sha256': sha256_text(original_prompt), 'raw_response': original_raw, 'call': original_call}, 'no_progress_stop': {'rendered_prompt': no_progress_prompt, 'rendered_prompt_sha256': sha256_text(no_progress_prompt), 'raw_response': no_progress_raw, 'call': no_progress_call}, 'auxiliary_click': {'rendered_prompt': click_prompt, 'rendered_prompt_sha256': sha256_text(click_prompt), 'raw_response': click_raw, 'call': click_call}, 'success': success})
        if not success:
            failures += 1
            artifacts.error({'sample_id': sid, 'stage': 'stop_dependencies', 'parse': {'original_stop': original_parsed, 'no_progress_stop': no_progress_parsed, 'auxiliary_click': click_parsed}, 'calls': {'original_stop': original_call, 'no_progress_stop': no_progress_call, 'auxiliary_click': click_call}})
        original_output = _api_record(pipeline=CONTROL, module='stop', sid=sid, raw=original_raw, parsed=original_parsed)
        no_progress_output = _api_record(pipeline=NO_PROGRESS, module='stop', sid=sid, raw=no_progress_raw, parsed=no_progress_parsed)
        click_output = _api_record(pipeline=AUX_CLICK, module='click', sid=sid, raw=click_raw, parsed=click_parsed)
        score = semantic_depth_score(row, original_output, no_progress_output, click_output, grouped)
        bases.append({'sample_id': sid, 'session_id': row['session_id'], 'turn_id': row['turn_id'], 'turn_position': row['turn_position'], 'input_fields': {'original_stop': sorted(original_inputs), 'no_progress_stop': sorted(no_progress_inputs), 'auxiliary_click': sorted(click_inputs)}, 's4_score': score, 'parsed_dependencies': {'original_stop': original_parsed, 'no_progress_stop': no_progress_parsed, 'auxiliary_click': click_parsed}, 'parse_success': success})
    by_id = {sample_id(row): row for row in rows}
    tuning_report = None
    if threshold_candidates is not None:
        if failures:
            raise RuntimeError('Cannot tune stop threshold with failed samples')
        threshold, tuning_report = tune_stop_threshold(bases, by_id, threshold_candidates)
    if threshold is None:
        raise ValueError('Stop threshold is unresolved')
    predictions = [{**base, 's4_threshold': threshold, 'predicted_stop': int(float(base['s4_score']) >= threshold)} for base in bases]
    artifacts.predictions(predictions)
    metric_rows = [{**item, 'true_stop': by_id[item['sample_id']]['stop_label']} for item in predictions]
    metrics = stop_metrics(metric_rows)
    if tuning_report is not None:
        metrics['development_threshold_selection'] = tuning_report
    threshold_record = {'value': threshold, 'source': threshold_source, 'tuned_on_split': 'development' if threshold_candidates is not None else None}
    artifacts.finish(metrics=metrics, counts={'turns': len(rows), 'predictions': len(predictions), 'failures': failures, 'resumed_successes': sum((bool(cached.get(sid, {}).get('success')) for sid in ids))}, threshold=threshold_record)
    return {'metrics': metrics, 'predictions': predictions, 'threshold': threshold_record}
