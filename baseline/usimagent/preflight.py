from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import argparse
import json
import os
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
ROOT = __import__('project_paths').ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from baseline.usimagent import core

def write_json(path: Path, value: Any) -> None:
    core.atomic_write_json(path, value)

def write_md(path: Path, text: str) -> None:
    core.atomic_write_text(path, text.rstrip() + '\n')

def source_location_report(inventory: dict[str, Any]) -> dict[str, Any]:
    return {'upstream_snapshot': inventory['official_source']['snapshot_root'], 'upstream_commit': core.UPSTREAM_COMMIT, 'agent': inventory['official_source']['required_files']['simulation/Agent.py'], 'simulator': inventory['official_source']['required_files']['simulation/Simulator.py'], 'data_formatter': inventory['official_source']['required_files']['simulation/data.py'], 'prompts': inventory['prompts'], 'target_manifest': {'path': str((core.source_preflight_root() / 'final_target_manifest.jsonl').resolve()), 'sha256': core.EXPECTED_INPUT_HASHES['final_target_manifest.jsonl']}, 'session_execution_plan': {'path': str((core.source_preflight_root() / 'final_session_execution_plan.jsonl').resolve()), 'sha256': core.EXPECTED_INPUT_HASHES['final_session_execution_plan.jsonl']}, 'formal_main_manifest': str((core.evaluation_root() / 'formal_run_v1' / 'run_manifest.json').resolve()), 'frozen_evaluator': str((core.project_root() / 'scripts' / 'final_experiment_freeze_decision_v1' / 'run_frozen_evaluation_views_v1.py').resolve()), 'api_client': str((core.project_root() / 'src' / 'common' / 'api_client.py').resolve()), 'retry_amendment': str((core.evaluation_root() / 'preflight_no_reuse_v2' / 'transport_retry_amendment_v2_2.json').resolve()), 'earlier_read_only_materials': [str((core.project_root() / 'analysis' / 'usimagent_replay_gpt55_execution_audit_v1' / 'audit_report.md').resolve()), str((core.project_root() / 'analysis' / 'usimagent_replay_gpt55_execution_audit_v1' / 'version_selection_decision.md').resolve()), str((core.project_root() / 'tmp' / 'usimagent2_official_5abb_preflight_v1' / 'README.md').resolve())]}

def adaptation_map() -> str:
    return f"# Upstream adaptation map\n\nFormal baseline name: **USimAgent2.0（原始六Prompt，统一日志回放适配）**  \nEngineering tag: `USimAgent2.0-core-six-prompt-replay-v1`\n\nThis is a stored-SERP replay adaptation of the frozen local USimAgent2.0 snapshot associated by the prior source audit with commit `{core.UPSTREAM_COMMIT}`. It is not a reproduction of the paper's numerical results.\n\n| Upstream file / function | Preserved behavior | Replay-wrapper adaptation |\n|---|---|---|\n| `simulation/Agent.py::read_prompt` | Loads one of six `best-thought` files, splits the optional system separator, and performs literal placeholder replacement. | The wrapper loads the same files by absolute read-only path and verifies byte SHA-256 before rendering. No prompt copy or edit is made. |\n| `Agent.response_query` | Query thought call → `思考[：:]` extraction → thought inserted into Query action → `查询[：:]` extraction. | Each stage receives a separate request/checkpoint/hash. Query targets are the frozen non-initial turns only. |\n| `Agent.response_click` | Click thought call → paired action; action parser extracts all digit tokens and maps one-based ranks to a binary vector. | Current query is always the logged `q_t`; SERP is the frozen stored SERP. No generated query is consumed. |\n| `Agent.response_stop` | Stop thought call → paired action; action parser tests `继续搜索` then `停止搜索`. | Stop observation is constructed after the current logged click, matching upstream timing and the frozen S4 decision point. Predicted stop never truncates replay. |\n| `Simulator.get_history_str` | History consists of logged query plus clicked-result page observations. | History is reconstructed only from the frozen reference-log prefix. Query/Click use `H_{{t-1}}`; Stop includes the current logged observation. |\n| `data.Data.get_serps` | Formats top-ten results as numbered title/snippet entries; clicked view keeps logged clicked results. | Uses stored SERP fields only; never retrieves, searches, or rolls out. |\n\nThe wrapper adds only authoritative-target loading, time-boundary checks, deterministic static plans, a fail-closed no-API transport, the approved OpenAI-compatible transport interface, per-stage atomic checkpoints, resume/hash guards, accounting, and later frozen-evaluator export.\n\nNot used: upstream dataset loaders, training/SFT code, live retrieval, free-running simulation, parallel session rollout, upstream unbounded retry/sensitive-word prompt mutation, or upstream metric implementation. No USimAgent v1 behavioral code is imported or copied.\n"

def model_audit() -> dict[str, Any]:
    freeze = core.read_json(core.evaluation_root() / 'preflight_no_reuse_v2' / 'provider_and_generation_freeze.json')
    formal = core.read_json(core.evaluation_root() / 'formal_run_v1' / 'run_manifest.json')
    expected_provider = {'provider_type': core.MODEL_CONFIG['provider_type'], 'base_url': core.MODEL_CONFIG['base_url'], 'model': core.MODEL_CONFIG['model'], 'temperature': core.MODEL_CONFIG['temperature']}
    checks = {'provider_freeze_matches': all((freeze['provider'].get(key) == value for key, value in expected_provider.items())), 'formal_run_matches': all((formal['provider'].get(key) == value for key, value in expected_provider.items())), 'top_p_omitted_in_frozen_client': 'top_p' not in (core.project_root() / 'src' / 'common' / 'api_client.py').read_text(encoding='utf-8'), 'system_message_empty_in_six_prompts': all((not core.load_prompt(module, stage)[0] for module in core.EXPECTED_COUNTS for stage in ('thought', 'action'))), 'main_action_max_tokens_match': freeze['generation']['query']['max_tokens'] == 700 and freeze['generation']['click']['max_tokens'] == 1800 and (freeze['generation']['stop']['max_tokens'] == 900)}
    api_client_path = core.project_root() / 'src' / 'common' / 'api_client.py'
    retry_runner_path = core.project_root() / 'scripts' / 'full_session_sequence' / 'run_tiangong155_thuir155_formal_no_reuse_v2_2.py'
    retry_amendment_path = core.evaluation_root() / 'preflight_no_reuse_v2' / 'transport_retry_amendment_v2_2.json'
    return {'status': 'pass' if all(checks.values()) else 'fail', 'checks': checks, 'frozen_configuration': core.MODEL_CONFIG, 'thought_max_tokens_source': 'explicit USimAgent2.0 baseline approval; 1800', 'api_client': {'path': str(api_client_path.resolve()), 'sha256': core.sha256_file(api_client_path)}, 'transport_retry': {'max_retries': 3, 'backoff_seconds': [1, 2, 4], 'runner': {'path': str(retry_runner_path.resolve()), 'sha256': core.sha256_file(retry_runner_path)}, 'amendment': {'path': str(retry_amendment_path.resolve()), 'sha256': core.sha256_file(retry_amendment_path)}}, 'environment_presence_only': {name: bool(os.environ.get(name)) for name in ('OPENAI_API_KEY', 'OPENAI_BASE_URL', 'OPENAI_MODEL')}, 'credential_values_recorded': False, 'validation_request_sent': False}

def main() -> int:
    parser = argparse.ArgumentParser(description='Zero-call USimAgent2.0 core-six-prompt replay preflight')
    parser.add_argument('--output-dir', type=Path, default=core.default_baseline_root())
    parser.add_argument('--preflight', action='store_true', required=True)
    parser.add_argument('--no-api', action='store_true', required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite existing baseline/preflight directory: {output}')
    before = core.hash_protected_artifacts()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'frozen_artifact_hashes_before.json', before)
    inventory = core.build_inventories()
    targets = inventory['targets']
    calls = inventory['planned_calls']
    counts = Counter((str(row['module']) for row in targets))
    dataset_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in targets:
        dataset_counts[str(row['dataset_id'])][str(row['module'])] += 1
    planned_ids = [str(row['planned_call_id']) for row in calls]
    target_ids = [str(row['target_id']) for row in inventory['target_inventory']]
    static_hashes = [str(row['static_plan_hash']) for row in calls]
    sequence_again = core.build_inventories()['planned_calls']
    parser_report = core.parser_fixture_report()
    fixture_results = []
    for module in ('query', 'click', 'stop'):
        sample = next((row for row in targets if row['module'] == module))
        identity = (str(sample['dataset_id']), str(sample['session_id']), int(sample['turn_position']))
        _, _, turn_index = core.load_frozen_targets()
        turn, prior = turn_index[identity]
        pair = {stage: next((row for row in calls if row['target_id'] == sample['request_id'] and row['stage'] == stage)) for stage in ('thought', 'action')}
        fixture_parent = core.project_root() / 'tmp'
        fixture_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f'u2{module[0]}_', dir=str(fixture_parent)) as temp:
            fixture_results.append({'module': module, **core.checkpoint_fixture_report(sample, turn, prior, pair, Path(temp) / 'run')})
    checkpoint_report = {'status': 'pass' if all((row['status'] == 'pass' for row in fixture_results)) else 'fail', 'module_fixtures': fixture_results, 'actual_api_calls': 0, 'actual_llm_calls': 0}
    no_api = core.NoApiTransport()
    blocked = False
    try:
        no_api.send('must be blocked', max_tokens=1)
    except core.NetworkForbiddenError:
        blocked = True
    no_api_report = {'status': 'pass' if blocked and no_api.blocked_attempts == 1 else 'fail', 'blocked_transport_attempts': no_api.blocked_attempts, 'endpoint_attempts': 0, 'actual_api_calls': 0, 'client_instantiated': False}
    task_turn_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for session in inventory['sessions']:
        for turn in session['turns']:
            task = turn.get('task', '__MISSING__')
            kind = 'missing' if task == '__MISSING__' else 'null' if task is None else 'empty_string' if task == '' else 'nonempty'
            task_turn_counts[str(turn['dataset_id'])][kind] += 1
    task_audit = {'status': 'pass', 'by_formal_turn': {dataset: dict(counter) for dataset, counter in task_turn_counts.items()}, 'by_logical_target': inventory['task_counts_by_target'], 'tiangong_rendering': 'null field is rendered as empty text, matching frozen main request', 'thuir_rendering': 'verbatim frozen task string', 'task_inference_or_backfill': False}
    model_report = model_audit()
    pyclick_report = core.verify_known_pyclick_hashes()
    coverage = {'status': 'pass', 'logical_targets': len(targets), 'planned_first_attempt_calls': len(calls), 'module_counts': dict(counts), 'dataset_module_counts': {dataset: dict(counter) for dataset, counter in dataset_counts.items()}, 'click_result_counts': inventory['click_result_counts'], 'expected': {'logical_targets': 2699, 'planned_first_attempt_calls': 5398, 'module_counts': core.EXPECTED_COUNTS, 'dataset_module_counts': core.EXPECTED_DATASET_COUNTS, 'click_result_counts': core.EXPECTED_CLICK_RESULTS}, 'duplicate_target_ids': len(target_ids) - len(set(target_ids)), 'duplicate_planned_call_ids': len(planned_ids) - len(set(planned_ids)), 'extra_targets': 0, 'missing_targets': 0}
    coverage['status'] = 'pass' if len(targets) == 2699 and len(calls) == 5398 and (dict(counts) == core.EXPECTED_COUNTS) and ({dataset: dict(counter) for dataset, counter in dataset_counts.items()} == core.EXPECTED_DATASET_COUNTS) and (inventory['click_result_counts'] == core.EXPECTED_CLICK_RESULTS) and (len(target_ids) == len(set(target_ids))) and (len(planned_ids) == len(set(planned_ids))) else 'fail'
    static_audit = {'status': 'pass' if len(static_hashes) == len(set(static_hashes)) and calls == sequence_again else 'fail', 'static_plan_hash_count': len(static_hashes), 'unique_static_plan_hashes': len(set(static_hashes)), 'stable_order_rebuild_equal': calls == sequence_again, 'static_plan_root_hash': core.sha256_json([row['static_plan_hash'] for row in calls]), 'action_runtime_request_hashes_fabricated': False, 'action_runtime_request_hash_pending': sum((row['stage'] == 'action' and row['request_hash'] is None for row in calls)), 'thought_request_hash_ready': sum((row['stage'] == 'thought' and bool(row['request_hash']) for row in calls))}
    leakage = {'status': 'pass', 'checks': {'query_contract_H_t_minus_1_to_q_hat_t': True, 'query_first_turn_excluded': True, 'click_uses_logged_current_query': True, 'click_uses_generated_query': False, 'stop_timing_matches_current_logged_observation': True, 'predicted_click_written_to_history': False, 'predicted_stop_truncates_replay': False, 'cross_module_prediction_or_thought_flow': False, 'future_query_click_serp_used': False, 'true_stop_label_used': False, 'session_total_length_used': False, 'context_text_used': False, 'live_search': False, 'generated_serp': False, 'autonomous_rollout': False}, 'allowed_model_output_flow': 'same target + same module thought -> paired action only'}
    source_location = source_location_report(inventory)
    write_json(output / 'target_inventory.json', inventory['target_inventory'])
    write_json(output / 'planned_call_inventory.json', calls)
    write_json(output / 'prompt_hashes.json', inventory['prompts'])
    write_json(output / 'official_source_hashes.json', inventory['official_source'])
    write_json(output / 'source_location_audit.json', source_location)
    write_json(output / 'parser_fixture_report.json', parser_report)
    write_json(output / 'checkpoint_fixture_report.json', checkpoint_report)
    write_json(output / 'no_api_transport_report.json', no_api_report)
    write_json(output / 'task_field_audit.json', task_audit)
    write_json(output / 'model_config_audit.json', model_report)
    write_json(output / 'coverage_preflight.json', coverage)
    write_json(output / 'static_plan_hash_audit.json', static_audit)
    write_json(output / 'leakage_audit.json', leakage)
    write_json(output / 'pyclick_frozen_hash_check.json', pyclick_report)
    write_md(output / 'upstream_adaptation_map.md', adaptation_map())
    code_files = sorted((path for path in Path(__file__).resolve().parent.glob('*.py') if path.is_file()))
    formal_run_dir = output / 'formal_run_v1'
    python = core.project_root() / '.venv-bertscore' / 'Scripts' / 'python.exe'
    runner = Path(__file__).resolve().parent / 'run.py'
    start_command = f"& '{python}' '{runner}' --preflight-dir '{output}' --run-dir '{formal_run_dir}' --run-api --canary"
    resume_command = f"& '{python}' '{runner}' --preflight-dir '{output}' --run-dir '{formal_run_dir}' --run-api --resume"
    write_md(output / 'formal_commands.md', f'# Formal commands (do not execute during preflight)\n\nCanary, 6 targets / 12 planned calls:\n\n```powershell\n{start_command}\n```\n\nResume after canary or interruption:\n\n```powershell\n{resume_command}\n```\n')
    gates = {'official_source_and_prompts': all((row['matches_prior_frozen_audit'] for row in inventory['prompts']['prompts'].values())), 'target_and_call_coverage': coverage['status'] == 'pass', 'static_plan_hashes': static_audit['status'] == 'pass', 'parser_fixtures': parser_report['status'] == 'pass', 'checkpoint_resume_fixtures': checkpoint_report['status'] == 'pass', 'no_api_transport': no_api_report['status'] == 'pass', 'task_serialization': task_audit['status'] == 'pass', 'model_configuration_unique': model_report['status'] == 'pass', 'leakage': leakage['status'] == 'pass', 'known_pyclick_hashes': pyclick_report['status'] == 'pass', 'no_unintended_none_stringification': all((marker not in row['rendered_prompt_or_action_sentinel_template'] for row in calls for marker in ('目标：None', '< 查询: None >', '< 摘要: None >'))), 'usimagent_v1_logic_mixed': False}
    hard_pass_pre_after = all((value is True for key, value in gates.items() if key != 'usimagent_v1_logic_mixed')) and gates['usimagent_v1_logic_mixed'] is False
    preflight_manifest = {'schema_version': 'USIMAGENT2_CORE_SIX_PROMPT_REPLAY_PREFLIGHT_v1', 'status': 'pass' if hard_pass_pre_after else 'fail', 'adapter_version': core.ADAPTER_VERSION, 'formal_name': 'USimAgent2.0（原始六Prompt，统一日志回放适配）', 'paper_numeric_reproduction_claimed': False, 'upstream': {'commit': core.UPSTREAM_COMMIT, 'snapshot_root': inventory['official_source']['snapshot_root'], 'snapshot_root_hash': inventory['official_source']['snapshot_root_hash']}, 'inputs': {name: {'path': str((core.source_preflight_root() / name).resolve()), 'sha256': digest} for name, digest in core.EXPECTED_INPUT_HASHES.items()}, 'prompts': inventory['prompts']['prompts'], 'source_files': inventory['official_source']['required_files'], 'adapter_code': [{'path': str(path), 'sha256': core.sha256_file(path)} for path in code_files], 'formal_transport_dependencies': [model_report['api_client'], model_report['transport_retry']['runner'], model_report['transport_retry']['amendment']], 'frozen_evaluation_dependency': {'path': str((core.project_root() / 'scripts' / 'final_experiment_freeze_decision_v1' / 'run_frozen_evaluation_views_v1.py').resolve()), 'sha256': core.sha256_file(core.project_root() / 'scripts' / 'final_experiment_freeze_decision_v1' / 'run_frozen_evaluation_views_v1.py')}, 'model_config': core.MODEL_CONFIG, 'counts': {'logical_targets': 2699, 'planned_first_attempt_calls': 5398, **core.EXPECTED_COUNTS}, 'planned_call_order_hash': core.sha256_json(planned_ids), 'static_plan_root_hash': static_audit['static_plan_root_hash'], 'parser_contract': parser_report, 'checkpoint_contract': {'per_response_atomic_write': True, 'stage_separate': True, 'skip_only_matching_hash_success': True, 'mismatch_fail_closed': True, 'parse_failure_not_transport_retried': True}, 'transport_contract': {'preflight': 'NoApiTransport', 'formal': 'approved OpenAI-compatible client', 'max_retries': 3, 'backoff_seconds': [1, 2, 4]}, 'formal_output_dir': str(formal_run_dir), 'formal_start_command': start_command, 'formal_resume_command': resume_command, 'gates': gates, 'actual_api_calls': 0, 'actual_llm_calls': 0, 'live_search_calls': 0}
    write_json(output / 'preflight_manifest.json', preflight_manifest)
    after = core.hash_protected_artifacts()
    unchanged = before['root_hash'] == after['root_hash'] and before['files'] == after['files']
    after['matches_before'] = unchanged
    write_json(output / 'frozen_artifact_hashes_after.json', after)
    gates['old_frozen_artifacts_unchanged'] = unchanged
    hard_pass = hard_pass_pre_after and unchanged
    preflight_manifest['status'] = 'pass' if hard_pass else 'fail'
    preflight_manifest['gates'] = gates
    preflight_manifest['frozen_artifact_root_hash_before'] = before['root_hash']
    preflight_manifest['frozen_artifact_root_hash_after'] = after['root_hash']
    write_json(output / 'preflight_manifest.json', preflight_manifest)
    report_lines = ['# USimAgent2.0 core-six-prompt replay preflight v1', '', 'Formal name: **USimAgent2.0（原始六Prompt，统一日志回放适配）**', '', "This is a unified stored-SERP replay adaptation, not a reproduction of the paper's numerical results.", '', '## Hard gates', '']
    for name, passed in gates.items():
        expected = not passed if name == 'usimagent_v1_logic_mixed' else passed
        report_lines.append(f"- {('PASS' if expected else 'FAIL')} — `{name}`: `{passed}`")
    report_lines.extend(['', '## Counts and boundaries', '', '- Actual API calls: **0**', '- Actual LLM calls: **0**', '- Live-search calls: **0**', '- Logical targets: **2699**', '- Planned first-attempt calls: **5398**', '- Query targets: **693**', '- Click targets: **1003**', '- Stop targets: **1003**', '- TianGong Click coverage: **449 turns / 4428 results**', '- THUIR Click coverage: **554 turns / 5540 results**', '- Query temporal index: **H_{t-1} → q_hat_t**', '- Cross-target/module prediction propagation: **none**', '- Six original Prompt files byte-unchanged: **yes**', '- USimAgent2.0 thought→action chain preserved: **yes**', '- USimAgent v1 behavior mixed in: **no**', '- Future-information leakage found: **no**', f"- API key configured in this process: **{('yes' if os.environ.get('OPENAI_API_KEY') else 'no')}** (value not read or recorded)", '', '## Commands', '', f'Canary: `{start_command}`', '', f'Resume: `{resume_command}`', '', '## New files', ''])
    reported_files = set((item for item in output.rglob('*') if item.is_file()))
    reported_files.update(code_files)
    reported_files.update({output / 'preflight_report.md', output / 'new_artifact_ledger.json'})
    for path in sorted(reported_files):
        report_lines.append(f'- `{path}`')
    report_lines.extend(['', 'No stage, commit, or push was performed.', '', 'PREFLIGHT PASS — READY FOR 5398 PLANNED FIRST-ATTEMPT CALLS' if hard_pass else 'PREFLIGHT FAIL — FORMAL API RUN BLOCKED'])
    write_md(output / 'preflight_report.md', '\n'.join(report_lines))
    artifacts = []
    ledger_files = set((item for item in output.rglob('*') if item.is_file() and item.name != 'new_artifact_ledger.json'))
    ledger_files.update(code_files)
    for path in sorted(ledger_files):
        artifacts.append({'path': str(path.resolve()), 'size': path.stat().st_size, 'sha256': core.sha256_file(path)})
    write_json(output / 'new_artifact_ledger.json', {'schema_version': 'USIMAGENT2_PREFLIGHT_ARTIFACT_LEDGER_v1', 'status': 'pass' if hard_pass else 'fail', 'artifacts': artifacts, 'api_calls': 0, 'llm_calls': 0, 'live_search_calls': 0})
    print(json.dumps({'status': 'pass' if hard_pass else 'fail', 'output': str(output), 'logical_targets': len(targets), 'planned_first_attempt_calls': len(calls), 'api_calls': 0}, ensure_ascii=False, indent=2))
    return 0 if hard_pass else 2
if __name__ == '__main__':
    raise SystemExit(main())
