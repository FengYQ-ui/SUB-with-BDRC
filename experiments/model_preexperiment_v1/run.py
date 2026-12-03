from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Carve a shared development slice for a two-model pre-experiment.

The slice is the intersection of the query/click development split and the
frozen stop reading sample. Held-out sessions are not used. Each module writes
to its own directory and can be executed separately.

Temperature stays 0, matching the existing query, click, and stop clients.
"""
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any
ROOT = __import__('project_paths').ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from simulation.click.current_method import load_current_click_method
from simulation.click.position_rule import apply_pw_method
from simulation.click.runner import DEFAULT_ENV_FILE, generate_targets
from utils.api_client import OpenAICompatibleClient
from utils.env_provider import load_model_alias
from utils.io import read_json, read_jsonl, write_json, write_jsonl
from utils.paths import project_path
from data.adapter import load_canonical, sample_id
from data.splits import load_split, select_split
from evaluation.metrics.click_metrics import click_metrics
from simulation.query.runner import run_query
from simulation.stop.data import group_sessions, load_qge2_rows, load_qge2_split
from simulation.stop.evaluate import condition_metrics
from simulation.stop.runner import collect_stop_records, load_method_config, process_session
SAMPLE_SESSION_IDS = ('user_0_task_5', 'user_2_task_1')
OUTPUT_ROOT = ROOT / 'outputs' / 'model_preexperiment_v1'
TEMPERATURE = 0
STOP_CONDITION = 'dynamic'

class FlashCompatibleClient(OpenAICompatibleClient):
    """These two flash endpoints do not use the OpenAI reasoning-effort field."""

    def chat(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        kwargs['reasoning_effort'] = None
        return super().chat(prompt, **kwargs)

def _ordered(rows: list[dict[str, Any]], session_ids: tuple[str, ...]) -> list[dict[str, Any]]:
    rank = {session_id: index for index, session_id in enumerate(session_ids)}
    selected = [row for row in rows if str(row['session_id']) in rank]
    return sorted(selected, key=lambda row: (rank[str(row['session_id'])], int(row['turn_position'])))

def _assert_development_only(session_ids: tuple[str, ...], split: dict[str, Any], *, name: str) -> None:
    development = {str(item) for item in split['development_session_ids']}
    heldout = {str(item) for item in split['heldout_test_session_ids']}
    missing = [session_id for session_id in session_ids if session_id not in development]
    leaked = [session_id for session_id in session_ids if session_id in heldout]
    if missing or leaked:
        raise ValueError(f'{name} sample is not development-only: missing={missing} heldout={leaked}')

def load_slice() -> dict[str, Any]:
    config = read_json(project_path('configs/final.json'))
    qgt3_rows = load_canonical(project_path(config['data_path']))
    qgt3_split = load_split(project_path(config['split_path']))
    _assert_development_only(SAMPLE_SESSION_IDS, qgt3_split, name='query/click')
    query_click_rows = _ordered(select_split(qgt3_rows, qgt3_split, 'development'), SAMPLE_SESSION_IDS)
    qge2_rows = load_qge2_rows()
    qge2_split = load_qge2_split()
    _assert_development_only(SAMPLE_SESSION_IDS, qge2_split, name='stop')
    stop_rows = _ordered([row for row in qge2_rows if str(row['session_id']) in set(qge2_split['development_session_ids'])], SAMPLE_SESSION_IDS)
    if [str(row['session_id']) for row in query_click_rows] != [str(row['session_id']) for row in stop_rows]:
        raise ValueError('query/click and stop slices do not contain the same session order')
    if [int(row['turn_position']) for row in query_click_rows] != [int(row['turn_position']) for row in stop_rows]:
        raise ValueError('query/click and stop slices do not contain the same turns')
    present = {str(row['session_id']) for row in query_click_rows}
    missing = [session_id for session_id in SAMPLE_SESSION_IDS if session_id not in present]
    if missing:
        raise ValueError(f'sample sessions missing from development data: {missing}')
    return {'config': config, 'query_click_rows': query_click_rows, 'stop_rows': stop_rows}

def _turns_by_session(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, int] = {}
    for row in rows:
        grouped[str(row['session_id'])] = grouped.get(str(row['session_id']), 0) + 1
    return [{'session_id': session_id, 'n_turns': grouped[session_id]} for session_id in SAMPLE_SESSION_IDS if session_id in grouped]

def model_output_dir(alias: str, model_name: str) -> Path:
    safe_name = model_name.replace('/', '_').replace('\\', '_')
    return OUTPUT_ROOT / f'{alias}__{safe_name}'

def activate_alias(alias: str) -> tuple[Any, dict[str, Any]]:
    provider, public = load_model_alias(DEFAULT_ENV_FILE, alias)
    os.environ['OPENAI_API_KEY'] = provider.api_key
    os.environ['OPENAI_BASE_URL'] = provider.base_url
    os.environ['OPENAI_MODEL'] = provider.model
    return (provider, public)

def build_plan() -> dict[str, Any]:
    loaded = load_slice()
    rows = loaded['query_click_rows']
    n_turns = len(rows)
    n_sessions = len(SAMPLE_SESSION_IDS)
    aliases = {}
    for alias in ('model1', 'model2'):
        _provider, public = load_model_alias(DEFAULT_ENV_FILE, alias)
        aliases[alias] = public['model']
    per_model_calls = {'query': n_turns, 'click': n_turns, 'stop_need_update': n_turns, 'stop_dynamic_decision_upper_bound': n_turns, 'upper_bound_total': n_turns * 4}
    plan = {'experiment': 'model_preexperiment_v1', 'purpose': 'compare two flash models on a shared development slice before a full run', 'temperature': TEMPERATURE, 'heldout_used': False, 'parameters_refit': False, 'sample_session_ids': list(SAMPLE_SESSION_IDS), 'sessions': _turns_by_session(rows), 'n_sessions': n_sessions, 'n_turns': n_turns, 'selection_rule': "intersection of qgt3 development (query/click) and the frozen stop reading8 sample; not chosen by either candidate model's output", 'models': aliases, 'modules': {'query': {'method': 'syntax_only_query', 'prompt': loaded['config']['query']['prompt'], 'calls_per_model': n_turns}, 'click': {'method': 'click_wp_final_v1', 'score_prompt': 'prompts/click/click-C30.txt', 'decision': 'opening_score - gamma * ln(display_position) > tau', 'dataset_parameters': 'thuir', 'calls_per_model': n_turns}, 'stop': {'method': 'stop_need_tracking_v1', 'condition': STOP_CONDITION, 'other_conditions_not_run': ['direct', 'fixed', 'dynamic_masked'], 'need_update_calls_per_model': n_turns, 'stop_decision_calls_per_model_upper_bound': n_turns, 'reasoning_effort_sent': False}}, 'calls_per_model': per_model_calls, 'calls_if_both_models_and_all_modules_upper_bound': per_model_calls['upper_bound_total'] * 2, 'official_outputs_not_overwritten': True, 'output_root': str(OUTPUT_ROOT)}
    return plan

def _prepare_output(path: Path, *, force: bool) -> None:
    if path.exists() and force:
        if OUTPUT_ROOT.resolve() not in path.resolve().parents and path.resolve() != OUTPUT_ROOT.resolve():
            raise ValueError(f'refusing to delete a path outside the pre-experiment output: {path}')
        import shutil
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)

def run_query_module(alias: str, *, force: bool) -> dict[str, Any]:
    provider, public = activate_alias(alias)
    loaded = load_slice()
    output_dir = model_output_dir(alias, provider.model) / 'query'
    if (output_dir / 'predictions.jsonl').exists() and (not force):
        if (output_dir / 'metrics.json').is_file():
            metrics = read_json(output_dir / 'metrics.json')
            return {'module': 'query', 'model': provider.model, 'skipped_existing': True, 'metrics': _query_view(metrics)}
        raise RuntimeError(f'{output_dir} has a partial query run. Re-run with --force to replace it.')
    _prepare_output(output_dir, force=force)
    config = loaded['config']
    metrics = run_query(loaded['query_click_rows'], mode='api', split_name='development_preexperiment', prompt_path=project_path(config['query']['prompt']), output_dir=output_dir, data_path=project_path(config['data_path']), reference_path=None)
    write_json(output_dir / 'preexperiment.json', {'provider': public, 'temperature': TEMPERATURE, 'api_called': True})
    return {'module': 'query', 'model': provider.model, 'skipped_existing': False, 'metrics': _query_view(metrics)}

def _query_view(metrics: dict[str, Any]) -> dict[str, Any]:
    keys = ('n', 'overlap_f1', 'overlap_precision', 'overlap_recall', 'bleu_1', 'exact_match_rate', 'parse_success_rate')
    return {key: metrics.get(key) for key in keys}

def _thuir_wp_params() -> dict[str, float]:
    click = load_current_click_method(ROOT)
    thuir = click['datasets']['thuir']
    if thuir.get('parameter_name') != 'WP':
        raise ValueError(f"THUIR click parameter is {thuir.get('parameter_name')}, expected WP")
    return {'gamma': float(thuir['gamma']), 'tau': float(thuir['tau'])}

def score_click_wp(parsed_rows: list[dict[str, Any]], source_rows: list[dict[str, Any]]) -> dict[str, Any]:
    params = _thuir_wp_params()
    by_id = {sample_id(row): row for row in source_rows}
    metric_rows = []
    predictions = []
    failures = []
    for item in parsed_rows:
        target_id = str(item['target_id'])
        if not item.get('parse_success') or not item.get('output'):
            failures.append({'target_id': target_id, 'errors': item.get('errors') or ['parse_failure']})
            continue
        source = by_id[target_id]
        decision = apply_pw_method({'target_id': target_id, 'session_id': item['session_id'], 'turn_position': item['turn_position'], 'visible_ranks': item['visible_ranks'], 'rank_position_map': item['rank_position_map'], 'judgments': item['output']['result_judgments'], 'true_clicks': list(source['clicked_ranks'])}, method='WP', params=params)
        predictions.append(decision)
        metric_rows.append({'visible_ranks': decision['visible_ranks'], 'predicted_clicks': decision['predicted_clicks'], 'true_clicks': decision['true_clicks']})
    metrics = click_metrics(metric_rows) if metric_rows else {'n': 0}
    return {'method': 'WP', 'parameters': params, 'parameters_source': 'configs/current_methods.json#click.datasets.thuir', 'parameters_refit': False, 'n_parsed': len(metric_rows), 'n_failed': len(failures), 'failures': failures, 'metrics': {'n': metrics.get('n', 0), 'f1': metrics.get('f1'), 'precision': metrics.get('precision'), 'recall': metrics.get('recall'), 'clicked_set_f1': metrics.get('clicked_set_f1'), 'accuracy': metrics.get('accuracy')}, 'predictions': predictions}

def run_click_module(alias: str, *, force: bool) -> dict[str, Any]:
    provider, public = activate_alias(alias)
    loaded = load_slice()
    output_dir = model_output_dir(alias, provider.model) / 'click'
    if (output_dir / 'click_wp_metrics.json').is_file() and (not force):
        saved = read_json(output_dir / 'click_wp_metrics.json')
        return {'module': 'click', 'model': provider.model, 'skipped_existing': True, 'metrics': saved['metrics']}
    if force:
        _prepare_output(output_dir, force=True)
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
    client = FlashCompatibleClient(provider)
    generate_targets(split_name='development', output_dir=output_dir, resume=not force, limit=None, env_file=DEFAULT_ENV_FILE, session_ids=list(SAMPLE_SESSION_IDS), client=client, rows=loaded['query_click_rows'])
    scored = score_click_wp(read_jsonl(output_dir / 'parsed.jsonl'), loaded['query_click_rows'])
    write_json(output_dir / 'click_wp_predictions.json', scored['predictions'])
    saved = {key: value for key, value in scored.items() if key != 'predictions'}
    saved['provider'] = public
    saved['temperature'] = TEMPERATURE
    write_json(output_dir / 'click_wp_metrics.json', saved)
    return {'module': 'click', 'model': provider.model, 'skipped_existing': False, 'metrics': saved['metrics']}

def _stop_timing(records: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_turn = {(str(item['session_id']), int(item['turn_position'])): item for item in records}
    sessions = []
    for session_id, session_rows in group_sessions(rows).items():
        predicted_stop_turn = None
        incomplete_reason = None
        for row in session_rows:
            item = by_turn.get((session_id, int(row['turn_position'])))
            success = bool(item and item.get('parse_success') and (item.get('predicted_stop') in {0, 1}))
            if not success:
                if predicted_stop_turn is None:
                    incomplete_reason = 'missing_or_failed_before_stop'
                break
            if int(item['predicted_stop']) == 1:
                predicted_stop_turn = int(row['turn_position'])
                break
        true_stop_turn = next((int(row['turn_position']) for row in session_rows if int(row['stop_label']) == 1))
        if incomplete_reason:
            category = 'incomplete'
        elif predicted_stop_turn is None:
            category = 'never_stop'
        elif predicted_stop_turn == true_stop_turn:
            category = 'on_time'
        elif predicted_stop_turn < true_stop_turn:
            category = 'early'
        else:
            category = 'late'
        sessions.append({'session_id': session_id, 'true_stop_turn': true_stop_turn, 'predicted_stop_turn': predicted_stop_turn, 'category': category})
    counts: dict[str, int] = {}
    for item in sessions:
        counts[item['category']] = counts.get(item['category'], 0) + 1
    return {'n_sessions': len(sessions), 'counts': counts, 'sessions': sessions}

def score_stop(output_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    dynamic_records = collect_stop_records(output_dir, rows)[STOP_CONDITION]
    expected = {str(row['session_id']): sum((1 for item in rows if item['session_id'] == row['session_id'])) for row in rows}
    official = condition_metrics(dynamic_records, expected_turns_by_session=expected)
    timing = _stop_timing(dynamic_records, rows)
    turn = official['turn_metrics_on_successes']
    return {'method': 'stop_need_tracking_v1', 'condition': STOP_CONDITION, 'temperature': TEMPERATURE, 'coverage': official['coverage'], 'turn_metrics_on_successes': {'n': turn.get('n'), 'f1': turn.get('f1'), 'precision': turn.get('precision'), 'recall': turn.get('recall'), 'accuracy': turn.get('accuracy')}, 'session_timing': timing, 'predictions': dynamic_records}

def run_stop_module(alias: str, *, force: bool) -> dict[str, Any]:
    provider, public = activate_alias(alias)
    loaded = load_slice()
    output_dir = model_output_dir(alias, provider.model) / 'stop'
    if (output_dir / 'stop_metrics.json').is_file() and (not force):
        saved = read_json(output_dir / 'stop_metrics.json')
        return {'module': 'stop', 'model': provider.model, 'skipped_existing': True, 'metrics': saved['turn_metrics_on_successes'], 'session_timing': saved['session_timing']}
    if force and output_dir.exists():
        _prepare_output(output_dir, force=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = load_method_config(env_file=DEFAULT_ENV_FILE)
    client = FlashCompatibleClient(provider)
    grouped = group_sessions(loaded['stop_rows'])
    session_reports = []
    for session_id in SAMPLE_SESSION_IDS:
        session_reports.append(process_session(grouped[session_id], output_dir=output_dir, config=config, model=provider.model, client=client, retry_failed=force, conditions=(STOP_CONDITION,)))
    scored = score_stop(output_dir, loaded['stop_rows'])
    write_jsonl(output_dir / 'predictions_dynamic.jsonl', scored['predictions'])
    saved = {key: value for key, value in scored.items() if key != 'predictions'}
    saved['provider'] = public
    saved['session_reports'] = session_reports
    saved['reasoning_effort_sent'] = False
    write_json(output_dir / 'stop_metrics.json', saved)
    return {'module': 'stop', 'model': provider.model, 'skipped_existing': False, 'metrics': saved['turn_metrics_on_successes'], 'session_timing': saved['session_timing']}

def _read_optional(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return read_json(path)

def compare_existing() -> dict[str, Any]:
    plan = build_plan()
    models = []
    for alias, model_name in plan['models'].items():
        root = model_output_dir(alias, model_name)
        query_metrics = _read_optional(root / 'query' / 'metrics.json')
        click_metrics_payload = _read_optional(root / 'click' / 'click_wp_metrics.json')
        stop_metrics = _read_optional(root / 'stop' / 'stop_metrics.json')
        models.append({'alias': alias, 'model': model_name, 'query': None if query_metrics is None else _query_view(query_metrics), 'click_wp': None if click_metrics_payload is None else click_metrics_payload.get('metrics'), 'stop_dynamic': None if stop_metrics is None else {'turn_metrics_on_successes': stop_metrics.get('turn_metrics_on_successes'), 'session_timing': stop_metrics.get('session_timing'), 'coverage': stop_metrics.get('coverage')}})
    report = {'experiment': 'model_preexperiment_v1', 'temperature': TEMPERATURE, 'n_turns': plan['n_turns'], 'sample_session_ids': plan['sample_session_ids'], 'models': models, 'missing_runs_are_null': True}
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT_ROOT / 'comparison.json', report)
    return report

def main() -> None:
    parser = argparse.ArgumentParser(description='Development-slice pre-experiment for two flash models')
    parser.add_argument('--module', choices=('query', 'click', 'stop', 'all'), default='all')
    parser.add_argument('--model', choices=('model1', 'model2', 'both'), default='both')
    parser.add_argument('--execute', action='store_true', help='Call the API. Omit this to only write the plan.')
    parser.add_argument('--force', action='store_true', help='Replace an existing module output and call again.')
    parser.add_argument('--compare', action='store_true', help='Read finished module metrics and write comparison.json.')
    args = parser.parse_args()
    plan = build_plan()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT_ROOT / 'SAMPLE.json', plan)
    if not args.execute:
        if args.compare:
            print(json.dumps(compare_existing(), ensure_ascii=False, indent=2))
        else:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    if args.module == 'all' or args.model == 'both':
        raise SystemExit('执行时请分别指定 --module query|click|stop 和 --model model1|model2。这样可以一组一组看结果，而不会一次调用两个模型的三个模块。')
    runners = {'query': run_query_module, 'click': run_click_module, 'stop': run_stop_module}
    result = runners[args.module](args.model, force=args.force)
    if args.compare:
        result['comparison'] = compare_existing()
    print(json.dumps(result, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
