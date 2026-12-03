from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from pathlib import Path
from typing import Any
from utils.api_client import OpenAICompatibleClient, ProviderConfig
from utils.hashing import sha256_text
from utils.io import read_jsonl
from utils.run_artifacts import RunArtifacts
from data.adapter import sample_id
from evaluation.metrics.stop_metrics import stop_metrics
from simulation.support.legacy_stop.parser import parse_auxiliary_click, parse_stop
from simulation.support.legacy_stop.prompt_builder import auxiliary_click_prompt, stop_prompt
from simulation.support.legacy_stop.scorer import FROZEN_THRESHOLD, rows_by_session, semantic_depth_score
CONTROL = 'syntax_only_original_click_stop'
NO_PROGRESS = 'syntax_only_c14_original_s2d_no_progress'
AUX_CLICK = 'shared_original_c14_click'

def _dependency_map(path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    return {(str(item['pipeline']), str(item['module']), str(item['sample_id'])): item for item in read_jsonl(path)}

def _api_record(*, pipeline: str, module: str, sid: str, raw: str, parsed: dict[str, Any]) -> dict[str, Any]:
    if module == 'click':
        standard = {'parse_success': parsed['parse_success'], 'predicted_ranks': parsed['predicted_ranks'], 'predicted_raw_ranks_one_based': parsed['predicted_ranks'], 'search_phase': parsed['payload'].get('search_phase')}
        api_call = {'parsed': parsed['payload']}
    else:
        standard = {'parse_success': parsed['parse_success'], 's2d_plus_g2_stop_prediction': parsed['s2d_plus_g2_stop_prediction']}
        api_call = {}
    return {'pipeline': pipeline, 'module': module, 'sample_id': sid, 'raw_response': raw, 'api_call': api_call, 'parsed_output': {'standard': standard}}

def run_stop(rows: list[dict[str, Any]], *, mode: str, split_name: str, original_stop_prompt_path: Path, no_progress_stop_prompt_path: Path, auxiliary_click_prompt_path: Path, output_dir: Path, data_path: Path, dependency_reference_path: Path | None=None, threshold: float=FROZEN_THRESHOLD, max_tokens: int=900) -> dict[str, Any]:
    if threshold != FROZEN_THRESHOLD:
        raise ValueError('Final runs must use development-frozen S4 threshold 1.75')
    provider = ProviderConfig.from_environment() if mode == 'api' else None
    client = OpenAICompatibleClient(provider) if provider else None
    artifacts = RunArtifacts(output_dir, module='stop', mode=mode, config={'method': 'S4_semantic_or_depth_score', 'threshold': threshold, 'threshold_source': 'development first20 (89 turns)', 'c25_used_inside_s4': False, 'internal_dependencies': ['original S2d+G2', 'no-progress S2d+G2', 'C14 auxiliary click evidence']}, data_path=data_path, split=split_name, prompts=[original_stop_prompt_path, no_progress_stop_prompt_path, auxiliary_click_prompt_path], provider=provider.public_metadata() if provider else None)
    dependencies = _dependency_map(dependency_reference_path) if mode == 'replay' and dependency_reference_path else {}
    grouped = rows_by_session(rows)
    predictions: list[dict[str, Any]] = []
    for row in rows:
        sid = sample_id(row)
        original_prompt, original_inputs = stop_prompt(row, original_stop_prompt_path)
        no_progress_prompt, no_progress_inputs = stop_prompt(row, no_progress_stop_prompt_path)
        click_prompt, click_inputs = auxiliary_click_prompt(row, auxiliary_click_prompt_path)
        if mode == 'replay':
            click_output = dependencies[AUX_CLICK, 'click', sid]
            original_output = dependencies[CONTROL, 'stop', sid]
            no_progress_output = dependencies[NO_PROGRESS, 'stop', sid]
        elif mode == 'api':
            click_call = client.chat(click_prompt, max_tokens=max_tokens)
            click_raw = str(click_call.get('raw_response') or '')
            click_parsed = parse_auxiliary_click(click_raw, int(row['serp_result_count']))
            click_output = _api_record(pipeline=AUX_CLICK, module='click', sid=sid, raw=click_raw, parsed=click_parsed)
            original_call = client.chat(original_prompt, max_tokens=max_tokens)
            original_raw = str(original_call.get('raw_response') or '')
            original_parsed = parse_stop(original_raw, int(row['turn_position']), forbid_progress_keys=False)
            original_output = _api_record(pipeline=CONTROL, module='stop', sid=sid, raw=original_raw, parsed=original_parsed)
            no_progress_call = client.chat(no_progress_prompt, max_tokens=max_tokens)
            no_progress_raw = str(no_progress_call.get('raw_response') or '')
            no_progress_parsed = parse_stop(no_progress_raw, int(row['turn_position']), forbid_progress_keys=True)
            no_progress_output = _api_record(pipeline=NO_PROGRESS, module='stop', sid=sid, raw=no_progress_raw, parsed=no_progress_parsed)
        else:
            raise ValueError('mode must be replay or api')
        score = semantic_depth_score(row, original_output, no_progress_output, click_output, grouped)
        prediction = int(score >= threshold)
        artifacts.raw({'sample_id': sid, 'original_stop_raw_response': original_output.get('raw_response'), 'no_progress_stop_raw_response': no_progress_output.get('raw_response'), 'auxiliary_click_raw_response': click_output.get('raw_response'), 'prompt_sha256': {'original_stop': sha256_text(original_prompt), 'no_progress_stop': sha256_text(no_progress_prompt), 'auxiliary_click': sha256_text(click_prompt)}})
        result = {'sample_id': sid, 'session_id': row['session_id'], 'turn_id': row['turn_id'], 'turn_position': row['turn_position'], 'input_fields': {'original_stop': sorted(original_inputs), 'no_progress_stop': sorted(no_progress_inputs), 'auxiliary_click': sorted(click_inputs)}, 's4_score': score, 's4_threshold': threshold, 'predicted_stop': prediction, 'parse_success': True}
        artifacts.prediction(result)
        predictions.append(result)
    labels = {sample_id(row): row for row in rows}
    metric_records = [{**item, 'true_stop': labels[item['sample_id']]['stop_label']} for item in predictions]
    metrics = stop_metrics(metric_records)
    artifacts.finish(metrics=metrics, counts={'turns': len(rows), 'predictions': len(predictions), 'failures': 0})
    return metrics
