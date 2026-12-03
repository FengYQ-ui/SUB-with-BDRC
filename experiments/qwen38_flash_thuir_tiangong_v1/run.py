from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Current methods on the frozen THUIR 155 and TianGong 155 sets.

Query uses the frozen reformulation targets. Click uses C30 scores and the
dataset-specific frozen WP parameters. Stop uses Dynamic on every recorded
turn. Official gpt-5.5 outputs are not overwritten.
"""
import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any
ROOT = __import__('project_paths').ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.model_preexperiment_v1.run import FlashCompatibleClient, activate_alias
from simulation.click.current_method import load_current_click_method
from simulation.click.position_rule import apply_pw_method
from simulation.click.runner import DEFAULT_ENV_FILE, generate_targets
from simulation.click.transfer_replay import DATASETS, FROZEN_CLICK_MANIFEST, convert_unified_to_c30, index_unified_rows, load_dataset_bundle, unified_sample_id
from utils.hashing import sha256_text
from utils.io import append_jsonl, read_jsonl, write_json
from utils.paths import project_path
from data.adapter import sample_id
from evaluation.metrics.click_metrics import click_metrics
from evaluation.metrics.query_metrics import query_metrics
from simulation.query.response_parser import parse_syntax_only_query
from simulation.query.prompt_builder import render_prompt
from simulation.stop.dynamic_external import TIANGONG_MAIN_ADAPTER, _group, evaluate_dynamic, external_config, load_thuir_main_rows, offline_protocol_audit, process_dynamic_session, project_rows
OUTPUT_ROOT = ROOT / 'outputs' / 'qwen38_flash_thuir_tiangong_v1'
QUERY_PROMPT = project_path('prompts/query/query_syntax_only_en_v1.txt')
DATA_KEYS = ('thuir', 'tiangong')
EXPECTED_QUERY = {'thuir': 399, 'tiangong': 294}
EXPECTED_CLICK = {'thuir': 554, 'tiangong': 449}
EXPECTED_STOP = {'thuir': 554, 'tiangong': 449}

def _status(payload: dict[str, Any]) -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT_ROOT / 'progress.json', payload)
    print(json.dumps(payload, ensure_ascii=False), flush=True)

def _provider():
    provider, public = activate_alias('model1')
    if provider.model != 'qwen3.8-flash':
        raise RuntimeError(f'model1 resolved to {provider.model}, expected qwen3.8-flash')
    return (provider, public)

def _wp_params(dataset_key: str) -> dict[str, Any]:
    item = load_current_click_method(ROOT)['datasets'][dataset_key]
    return {'parameter_name': item['parameter_name'], 'gamma': float(item['gamma']), 'tau': float(item['tau'])}

def load_query_rows(dataset_key: str) -> list[dict[str, Any]]:
    spec = DATASETS[dataset_key]
    targets = [row for row in read_jsonl(FROZEN_CLICK_MANIFEST) if row.get('dataset_id') == spec['dataset_id'] and row.get('module') == 'query']
    unified_by_id, _audit = index_unified_rows(spec['unified_path'])
    rows = []
    for target in targets:
        unified = unified_by_id.get(unified_sample_id(target))
        if unified is None:
            raise ValueError(f'query target missing from adapter: {unified_sample_id(target)}')
        legacy = convert_unified_to_c30(unified)
        if str(legacy['current_query']) != str(target['reference_query']):
            raise ValueError(f"{unified_sample_id(target)} current_query {legacy['current_query']!r} != reference_query {target['reference_query']!r}")
        rows.append(legacy)
    if len(rows) != EXPECTED_QUERY[dataset_key]:
        raise ValueError(f'{dataset_key} query targets {len(rows)} != {EXPECTED_QUERY[dataset_key]}')
    return rows

def load_stop_rows(dataset_key: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if dataset_key == 'thuir':
        raw, audit = load_thuir_main_rows()
    elif dataset_key == 'tiangong':
        manifest_keys = {(str(row['session_id']), int(row['turn_position'])) for row in read_jsonl(FROZEN_CLICK_MANIFEST) if row.get('dataset_id') == 'tiangong_qref' and row.get('module') == 'stop'}
        grouped = _group(read_jsonl(TIANGONG_MAIN_ADAPTER))
        raw = []
        session_ids = []
        for session_id, session_rows in grouped.items():
            keys = {(session_id, int(row['turn_position'])) for row in session_rows}
            if keys <= manifest_keys and keys:
                session_ids.append(session_id)
                raw.extend(session_rows)
        selected_keys = {(str(row['session_id']), int(row['turn_position'])) for row in raw}
        audit = {'formal_name': 'TianGong', 'dataset_id': 'tiangong_qref', 'adapter_path': str(TIANGONG_MAIN_ADAPTER.relative_to(ROOT)).replace('\\', '/'), 'frozen_stop_manifest': str(FROZEN_CLICK_MANIFEST.relative_to(ROOT)).replace('\\', '/'), 'manifest_stop_targets_match': selected_keys == manifest_keys, 'n_sessions': len(session_ids), 'n_turns': len(raw), 'session_ids_file_order': session_ids}
        if not audit['manifest_stop_targets_match']:
            raise ValueError('TianGong main 155 rows do not match the frozen stop manifest')
    else:
        raise ValueError(dataset_key)
    if audit['n_sessions'] != 155 or audit['n_turns'] != EXPECTED_STOP[dataset_key]:
        raise ValueError(f"{dataset_key} stop size drifted: {audit['n_sessions']} sessions, {audit['n_turns']} turns")
    projected, projection = project_rows(raw)
    protocol = offline_protocol_audit(projected)
    if not protocol['safe_to_generate']:
        raise ValueError(f"{dataset_key} stop input is not safe: {protocol['leak_problems'][:8]}")
    audit = {**audit, 'projection': projection}
    return (projected, audit)

def _query_finished_ids(output_dir: Path) -> set[str]:
    """Keep a target only when its latest call succeeded and its latest parse succeeded.

    Transport failures and responses that omit the required query fields are called
    again. The last record for each sample_id wins, so an earlier parse miss does
    not hide a later success.
    """
    raw_path = output_dir / 'raw_responses.jsonl'
    if not raw_path.is_file():
        return set()
    transport_ok: dict[str, bool] = {}
    for item in read_jsonl(raw_path):
        transport_ok[str(item['sample_id'])] = (item.get('call') or {}).get('success') is True
    parsed_ok: dict[str, bool] = {}
    pred_path = output_dir / 'predictions.jsonl'
    if pred_path.is_file():
        for item in read_jsonl(pred_path):
            parsed_ok[str(item['sample_id'])] = bool((item.get('parsed') or {}).get('parse_success'))
    return {sample_id for sample_id, ok in transport_ok.items() if ok and parsed_ok.get(sample_id) is True}

def run_query(dataset_key: str, client: FlashCompatibleClient, public: dict[str, Any]) -> dict[str, Any]:
    rows = load_query_rows(dataset_key)
    output_dir = OUTPUT_ROOT / dataset_key / 'query'
    output_dir.mkdir(parents=True, exist_ok=True)
    done = _query_finished_ids(output_dir)
    pending = [row for row in rows if sample_id(row) not in done]
    _status({'dataset': dataset_key, 'module': 'query', 'done': len(done), 'pending': len(pending), 'n': len(rows)})
    for index, row in enumerate(pending, start=1):
        sid = sample_id(row)
        prompt, inputs = render_prompt(row, QUERY_PROMPT)
        result = client.chat(prompt, max_tokens=700)
        raw = str(result.get('raw_response') or '')
        parsed = parse_syntax_only_query(raw)
        append_jsonl(output_dir / 'raw_responses.jsonl', {'sample_id': sid, 'raw_response': raw, 'rendered_prompt_sha256': sha256_text(prompt), 'call': {key: value for key, value in result.items() if key != 'raw_response'}})
        append_jsonl(output_dir / 'predictions.jsonl', {'sample_id': sid, 'session_id': row['session_id'], 'turn_position': row['turn_position'], 'input_fields': sorted(inputs), 'parsed': parsed, 'predicted_query': parsed['query']})
        if not parsed['parse_success']:
            append_jsonl(output_dir / 'errors.jsonl', {'sample_id': sid, 'error': parsed['error']})
        if index == 1 or index % 20 == 0 or index == len(pending):
            _status({'dataset': dataset_key, 'module': 'query', 'completed_this_run': index, 'pending_at_start': len(pending)})
    by_id = {str(item['sample_id']): item for item in read_jsonl(output_dir / 'predictions.jsonl')}
    metrics = query_metrics([{'predicted_query': ((by_id.get(sample_id(row)) or {}).get('parsed') or {}).get('query') or '', 'reference_query': row['current_query'], 'parse_success': bool(((by_id.get(sample_id(row)) or {}).get('parsed') or {}).get('parse_success'))} for row in rows])
    write_json(output_dir / 'metrics.json', {'dataset': dataset_key, 'method': 'syntax_only_query', 'provider': public, 'temperature': 0, 'n': len(rows), 'metrics': metrics})
    return {'dataset': dataset_key, 'module': 'query', 'n': len(rows), 'metrics': metrics}

def _score_click(dataset_key: str, parsed_rows: list[dict[str, Any]], source_rows: list[dict[str, Any]]) -> dict[str, Any]:
    params = _wp_params(dataset_key)
    by_id = {sample_id(row): row for row in source_rows}
    metric_rows = []
    failures = []
    for item in parsed_rows:
        target_id = str(item['target_id'])
        if not item.get('parse_success') or not item.get('output'):
            failures.append({'target_id': target_id, 'errors': item.get('errors') or ['parse_failure']})
            continue
        decision = apply_pw_method({'target_id': target_id, 'session_id': item['session_id'], 'turn_position': item['turn_position'], 'visible_ranks': item['visible_ranks'], 'rank_position_map': item['rank_position_map'], 'judgments': item['output']['result_judgments'], 'true_clicks': list(by_id[target_id]['clicked_ranks'])}, method='WP', params={'gamma': params['gamma'], 'tau': params['tau']})
        metric_rows.append({'visible_ranks': decision['visible_ranks'], 'predicted_clicks': decision['predicted_clicks'], 'true_clicks': decision['true_clicks']})
    metrics = click_metrics(metric_rows) if metric_rows else {'n': 0}
    return {'parameters': params, 'parameters_refit': False, 'n_parsed': len(metric_rows), 'n_failed': len(failures), 'failures': failures, 'metrics': metrics}

def run_click(dataset_key: str, client: FlashCompatibleClient, public: dict[str, Any]) -> dict[str, Any]:
    bundle = load_dataset_bundle(dataset_key)
    if bundle['missing_source_ids'] or len(bundle['rows']) != EXPECTED_CLICK[dataset_key]:
        raise ValueError(f"{dataset_key} click bundle is incomplete: {len(bundle['rows'])} missing={len(bundle['missing_source_ids'])}")
    output_dir = OUTPUT_ROOT / dataset_key / 'click'
    _status({'dataset': dataset_key, 'module': 'click', 'n': len(bundle['rows'])})
    summary = generate_targets(split_name=f'{dataset_key}_transfer', output_dir=output_dir, resume=True, retry_failed=True, env_file=DEFAULT_ENV_FILE, client=client, rows=bundle['rows'])
    scored = _score_click(dataset_key, read_jsonl(output_dir / 'parsed.jsonl'), bundle['rows'])
    scored['provider'] = public
    scored['temperature'] = 0
    write_json(output_dir / 'click_wp_metrics.json', scored)
    return {'dataset': dataset_key, 'module': 'click', 'generate_complete': summary.get('complete'), 'metrics': scored['metrics'], 'parameters': scored['parameters']}

def run_stop(dataset_key: str, client: FlashCompatibleClient, public: dict[str, Any]) -> dict[str, Any]:
    rows, audit = load_stop_rows(dataset_key)
    output_dir = OUTPUT_ROOT / dataset_key / 'stop'
    analysis_dir = output_dir / 'analysis'
    output_dir.mkdir(parents=True, exist_ok=True)
    config = external_config(audit, env_file=DEFAULT_ENV_FILE)
    grouped = _group(rows)
    _status({'dataset': dataset_key, 'module': 'stop', 'n_sessions': len(grouped), 'n_turns': len(rows)})
    for index, session_rows in enumerate(grouped.values(), start=1):
        process_dynamic_session(session_rows, output_dir=output_dir, config=config, model=client.config.model, client=client, retry_failed=True)
        if index == 1 or index % 5 == 0 or index == len(grouped):
            _status({'dataset': dataset_key, 'module': 'stop', 'sessions_walked': index, 'n_sessions': len(grouped)})
    summary = evaluate_dynamic(output_dir, analysis_dir, rows)
    summary['provider'] = public
    summary['temperature'] = 0
    summary['reasoning_effort_sent'] = False
    write_json(output_dir / 'metrics.json', summary)
    return {'dataset': dataset_key, 'module': 'stop', 'n_turns': summary['n_turns'], 'coverage': summary['coverage'], 'turn_metrics': summary['turn_metrics_on_successes']}

def plan() -> dict[str, Any]:
    payload = {'model': _provider()[0].model, 'temperature': 0, 'datasets': {}}
    for dataset_key in DATA_KEYS:
        query_rows = load_query_rows(dataset_key)
        render_prompt(query_rows[0], QUERY_PROMPT)
        click_bundle = load_dataset_bundle(dataset_key)
        stop_rows, _audit = load_stop_rows(dataset_key)
        payload['datasets'][dataset_key] = {'formal_name': DATASETS[dataset_key]['display_name'] if dataset_key == 'tiangong' else 'THUIR Usefulness User Study Data', 'n_sessions': 155, 'query_targets': len(query_rows), 'click_targets': len(click_bundle['rows']), 'stop_targets': len(stop_rows), 'click_parameters': _wp_params(dataset_key)}
    payload['output_root'] = str(OUTPUT_ROOT)
    payload['official_outputs_not_overwritten'] = True
    return payload

def _store_results(update: dict[str, Any]) -> None:
    """Merge this run into the shared summary so a parallel dataset is preserved."""
    path = OUTPUT_ROOT / 'run_result.json'
    current: dict[str, Any] = {}
    if path.is_file():
        loaded = json.loads(path.read_text(encoding='utf-8'))
        if isinstance(loaded, dict):
            current = loaded
    current.update(update)
    write_json(path, current)

def main() -> None:
    parser = argparse.ArgumentParser(description='qwen3.8-flash on frozen THUIR and TianGong sets')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--dataset', choices=('thuir', 'tiangong', 'both'), default='both')
    parser.add_argument('--module', choices=('query', 'click', 'stop', 'all'), default='all')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(plan(), ensure_ascii=False, indent=2))
        return
    provider, public = _provider()
    client = FlashCompatibleClient(provider)
    datasets = DATA_KEYS if args.dataset == 'both' else (args.dataset,)
    modules = ('query', 'click', 'stop') if args.module == 'all' else (args.module,)
    results: dict[str, Any] = {}
    for dataset_key in datasets:
        results[dataset_key] = {}
        for module in modules:
            try:
                if module == 'query':
                    results[dataset_key][module] = run_query(dataset_key, client, public)
                elif module == 'click':
                    results[dataset_key][module] = run_click(dataset_key, client, public)
                else:
                    results[dataset_key][module] = run_stop(dataset_key, client, public)
            except Exception:
                results[dataset_key][module] = {'status': 'failed', 'traceback': traceback.format_exc()}
                _store_results(results)
                raise
    _store_results(results)
    _status({'status': 'complete', 'datasets': list(datasets)})
if __name__ == '__main__':
    main()
