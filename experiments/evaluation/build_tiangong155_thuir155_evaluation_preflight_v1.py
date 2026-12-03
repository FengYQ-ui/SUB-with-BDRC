from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import argparse
import copy
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
PROJECT_ROOT = __import__('project_paths').ROOT
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from experiments.full_session_sequence.run_full_session_sequence_preflight_v1 import FINAL_CONFIG, leakage_checks, load_rows, method_bindings
from simulation.support.legacy_click.parser import parse_stage1, parse_stage2
from simulation.support.legacy_click.prompt_builder import stage1_prompt, stage2_prompt
from utils.hashing import sha256_file, sha256_json, sha256_text
from utils.io import read_json, read_jsonl, write_json, write_jsonl
from data.bridge import to_legacy_module_rows
from evaluation.metrics.usimagent_aligned_v1 import EvaluationIntegrityError, click_metrics, coverage_audit, evaluate_by_dataset, require_complete_coverage, stop_metrics, syntactic_operation, usimagent2_bleu
from simulation.support.pipeline.full_session_sequence import build_session_sequences
from simulation.query.response_parser import parse_syntax_only_query
from simulation.query.prompt_builder import render_prompt as render_query_prompt
from simulation.support.legacy_stop.parser import parse_auxiliary_click, parse_stop
from simulation.support.legacy_stop.prompt_builder import auxiliary_click_prompt, stop_prompt
SAMPLE_ROOT = PROJECT_ROOT / 'outputs' / 'sampling' / 'tiangong_155_stratified_random_v1'
DEFAULT_OUTPUT = PROJECT_ROOT / 'outputs' / 'evaluation' / 'tiangong155_thuir155_usimagent_aligned_v1' / 'preflight_v2'
TG_OLD = PROJECT_ROOT / 'outputs' / 'cross_dataset_transfer' / 'tiangong_gpt-5.5_final_only_manifest_v2' / 'batch_001_20_sessions' / 'checkpoints' / 'modules'
TH_OLD = PROJECT_ROOT / 'outputs' / 'external_transfer' / 'thuir_usefulness_top10_v2' / 'formal_query_run_v1' / 'checkpoints' / 'modules' / 'query'
USIM_AUDIT = PROJECT_ROOT / 'analysis' / 'evaluation' / 'usimagent_evaluation_mapping_v1.md'

def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)

def load_final_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tg = read_jsonl(SAMPLE_ROOT / 'selected_turns_unified.jsonl')
    _, th = load_rows()
    if len({str(row['session_id']) for row in tg}) != 155 or len(tg) != 449:
        raise RuntimeError('TianGong sample drift')
    if len({str(row['session_id']) for row in th}) != 155 or len(th) != 554:
        raise RuntimeError('THUIR strict set drift')
    return (tg, th)

def build_targets(sequences: list[dict[str, Any]]) -> list[dict[str, Any]]:
    targets: list[dict[str, Any]] = []
    for session in sequences:
        previous_query = None
        for turn in session['turns']:
            common = {'dataset_id': turn['dataset_id'], 'session_id': turn['session_id'], 'turn_id': turn['turn_id'], 'turn_position': turn['turn_position'], 'task': turn['task']}
            if turn['query_prediction_role'] == 'predicted_reformulation':
                targets.append({**common, 'module': 'query', 'request_id': turn['query_request_id'], 'request_hash': turn['request_hash']['query'], 'reference_query': turn['reference_query'], 'previous_query': previous_query, 'query_prediction_role': 'predicted_reformulation'})
            targets.append({**common, 'module': 'click', 'request_id': turn['click_request_id'], 'request_hash': turn['request_hash']['click'], 'reference_query': turn['reference_query'], 'stored_serp_source_query': turn['stored_serp_source_query'], 'serp_depth': len(turn['stored_serp']), 'reference_clicks': turn['reference_clicks']})
            targets.append({**common, 'module': 'stop', 'request_id': turn['stop_request_id'], 'request_hash': turn['request_hash']['stop'], 'reference_query': turn['reference_query'], 'stored_serp_source_query': turn['stored_serp_source_query'], 'reference_stop': turn['reference_stop']})
            previous_query = turn['reference_query']
    return targets

def _call_hash(prompt: str, *, model: str, max_tokens: int) -> str:
    return sha256_json({'model': model, 'temperature': 0, 'max_tokens': max_tokens, 'rendered_prompt_sha256': sha256_text(prompt)})

def _candidate_dir(target: dict[str, Any]) -> Path | None:
    module = target['module']
    session = str(target['session_id'])
    position = int(target['turn_position'])
    if target['dataset_id'] == 'tiangong_qref':
        return TG_OLD / module / f'session_{session}__turn_{position}'
    if module == 'query':
        return TH_OLD / f'session_{session}__turn_{position}'
    return None

def assess_reuse(target: dict[str, Any], legacy: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    directory = _candidate_dir(target)
    base = {'dataset_id': target['dataset_id'], 'session_id': target['session_id'], 'turn_id': target['turn_id'], 'turn_position': target['turn_position'], 'module': target['module'], 'new_request_id': target['request_id'], 'new_request_hash': target['request_hash'], 'old_candidate_directory': str(directory) if directory else None}
    if directory is None or not directory.is_dir():
        return {**base, 'old_candidate_found': False, 'exactly_reusable': False, 'reason_codes': ['no_old_prediction_candidate']}
    required = [directory / name for name in ('run_manifest.json', 'raw_responses.jsonl', 'predictions.jsonl')]
    if any((not path.is_file() for path in required)):
        return {**base, 'old_candidate_found': True, 'exactly_reusable': False, 'reason_codes': ['candidate_artifact_incomplete']}
    manifest = read_json(required[0])
    raw_rows = read_jsonl(required[1])
    prediction_rows = read_jsonl(required[2])
    reasons: list[str] = []
    if len(raw_rows) != 1 or len(prediction_rows) != 1:
        reasons.append('candidate_record_count_not_one')
        return {**base, 'old_candidate_found': True, 'exactly_reusable': False, 'reason_codes': reasons}
    raw, prediction = (raw_rows[0], prediction_rows[0])
    sample_id = f"{target['dataset_id']}::{target['session_id']}::{target['turn_position']}"
    if raw.get('sample_id') != sample_id or prediction.get('sample_id') != sample_id:
        reasons.append('composite_identity_mismatch')
    if manifest.get('status') != 'complete' or not raw.get('success') or (not prediction.get('parse_success')):
        reasons.append('old_result_not_successful_complete')
    if (manifest.get('provider') or {}).get('model') != 'gpt-5.5':
        reasons.append('provider_model_mismatch')
    api_policy = (manifest.get('config') or {}).get('api_call_policy') or {}
    if api_policy.get('temperature') != 0 or api_policy.get('max_retries') != 3:
        reasons.append('generation_parameters_mismatch')
    module = target['module']
    current_prompt_hashes: list[str] = []
    old_prompt_hashes: list[str] = []
    request_hashes: list[str] = []
    try:
        if module == 'query':
            prompt, _ = render_query_prompt(legacy, PROJECT_ROOT / config['query']['prompt'])
            current_prompt_hashes.append(sha256_text(prompt))
            old_prompt_hashes.append(str(raw.get('rendered_prompt_sha256') or ''))
            request_hashes.append(_call_hash(prompt, model='gpt-5.5', max_tokens=700))
            parsed = parse_syntax_only_query(raw.get('raw_response'))
            if parsed != prediction.get('parsed'):
                reasons.append('parser_output_mismatch')
        elif module == 'click':
            prompt1, public = stage1_prompt(legacy, PROJECT_ROOT / config['click']['stage1_prompt'])
            schema1 = read_json(PROJECT_ROOT / config['click']['stage1_schema'])
            parsed1 = parse_stage1((raw.get('stage1') or {}).get('raw_response'), public['visible_ranks'], schema1)
            if not parsed1['parse_success']:
                reasons.append('current_stage1_parser_failure')
            prompt2, _ = stage2_prompt(legacy, parsed1['output'], PROJECT_ROOT / config['click']['stage2_prompt'])
            schema2 = read_json(PROJECT_ROOT / config['click']['stage2_schema'])
            parsed2 = parse_stage2((raw.get('stage2') or {}).get('raw_response'), parsed1['output']['candidate_pool'], schema2)
            if not parsed2['parse_success']:
                reasons.append('current_stage2_parser_failure')
            current_prompt_hashes.extend([sha256_text(prompt1), sha256_text(prompt2)])
            old_prompt_hashes.extend([str((raw.get('stage1') or {}).get('rendered_prompt_sha256') or ''), str((raw.get('stage2') or {}).get('rendered_prompt_sha256') or '')])
            request_hashes.extend([_call_hash(prompt1, model='gpt-5.5', max_tokens=1800), _call_hash(prompt2, model='gpt-5.5', max_tokens=1800)])
            if (manifest.get('threshold') or {}).get('value') != 7:
                reasons.append('click_threshold_mismatch')
        else:
            original, _ = stop_prompt(legacy, PROJECT_ROOT / config['stop']['original_stop_prompt'])
            no_progress, _ = stop_prompt(legacy, PROJECT_ROOT / config['stop']['no_progress_stop_prompt'])
            auxiliary, _ = auxiliary_click_prompt(legacy, PROJECT_ROOT / config['stop']['auxiliary_click_prompt'])
            current_prompt_hashes.extend(map(sha256_text, [original, no_progress, auxiliary]))
            old_prompt_hashes.extend([str((raw.get('original_stop') or {}).get('rendered_prompt_sha256') or ''), str((raw.get('no_progress_stop') or {}).get('rendered_prompt_sha256') or ''), str((raw.get('auxiliary_click') or {}).get('rendered_prompt_sha256') or '')])
            request_hashes.extend((_call_hash(prompt, model='gpt-5.5', max_tokens=900) for prompt in [original, no_progress, auxiliary]))
            parsed_values = [parse_stop((raw.get('original_stop') or {}).get('raw_response'), int(legacy['turn_position']), forbid_progress_keys=False), parse_stop((raw.get('no_progress_stop') or {}).get('raw_response'), int(legacy['turn_position']), forbid_progress_keys=True), parse_auxiliary_click((raw.get('auxiliary_click') or {}).get('raw_response'), int(legacy['serp_result_count']))]
            if not all((value['parse_success'] for value in parsed_values)):
                reasons.append('current_stop_parser_failure')
            if (manifest.get('threshold') or {}).get('value') != 1.75:
                reasons.append('stop_threshold_mismatch')
    except Exception as exc:
        reasons.append(f'reconstruction_error:{type(exc).__name__}')
    if current_prompt_hashes != old_prompt_hashes:
        reasons.append('rendered_prompt_mismatch')
    if not request_hashes:
        reasons.append('request_hash_reconstruction_missing')
    return {**base, 'old_candidate_found': True, 'exactly_reusable': not reasons, 'reason_codes': reasons, 'old_provider_model': (manifest.get('provider') or {}).get('model'), 'old_temperature': api_policy.get('temperature'), 'current_rendered_prompt_sha256': current_prompt_hashes, 'old_rendered_prompt_sha256': old_prompt_hashes, 'reconstructed_subcall_request_hashes': request_hashes, 'parser_and_output_reparsed': True}

def synthetic_dry_run(targets: list[dict[str, Any]]) -> dict[str, Any]:
    references = {(str(target['module']), str(target['dataset_id']), str(target['session_id']), int(target['turn_position'])): target for target in targets}
    perfect: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for target in targets:
        record = {'dataset_id': target['dataset_id'], 'session_id': target['session_id'], 'turn_position': target['turn_position'], 'request_hash': target['request_hash'], 'parse_success': True}
        if target['module'] == 'query':
            record.update({'predicted_query': target['reference_query'], 'predicted_operation': syntactic_operation(target['previous_query'], target['reference_query'])})
        elif target['module'] == 'click':
            record['predicted_clicks'] = target['reference_clicks']
        else:
            record['predicted_stop'] = target['reference_stop']
        perfect[target['module']].append(record)
    audit, actual = coverage_audit(targets, perfect)
    require_complete_coverage(audit)
    metrics1 = evaluate_by_dataset(references, actual)
    metrics2 = evaluate_by_dataset(references, actual)
    if metrics1 != metrics2:
        raise RuntimeError('Repeated evaluation is not deterministic')
    for dataset_metrics in metrics1.values():
        for module in ('query', 'click', 'stop'):
            strict = dataset_metrics[module]['strict_coverage']
            if module == 'query' and strict['overlap_f1'] != 1.0:
                raise RuntimeError('Perfect Query overlap score is not one')
            if module != 'query' and any((strict[name] != 1.0 for name in ('accuracy', 'precision', 'recall', 'f1'))):
                raise RuntimeError(f'Perfect {module} synthetic score is not one')
    click_negative = click_metrics([{'serp_depth': 4, 'reference_clicks': [], 'predicted_clicks': []}])
    stop_negative = stop_metrics([{'session_id': 's', 'turn_position': 1, 'reference_stop': 1, 'predicted_stop': 0}])
    if usimagent2_bleu('测试', '测试') != 1.0:
        raise RuntimeError('Two-character perfect BLEU fixture is not one')
    failures = {}
    for name, mutation in (('missing', lambda values: values['query'].pop()), ('extra', lambda values: values['query'].append({'dataset_id': 'x', 'session_id': 'x', 'turn_position': 2, 'request_hash': 'x', 'parse_success': True})), ('duplicate', lambda values: values['query'].append(copy.deepcopy(values['query'][0])))):
        changed = copy.deepcopy(perfect)
        mutation(changed)
        changed_audit, _ = coverage_audit(targets, changed)
        try:
            require_complete_coverage(changed_audit)
            failures[name] = False
        except EvaluationIntegrityError:
            failures[name] = True
    return {'schema_version': 'USIMAGENT_ALIGNED_EVALUATION_DRY_RUN_v1', 'status': 'pass', 'synthetic_only_not_formal_results': True, 'perfect_metrics_by_dataset': metrics1, 'all_negative_click_example': click_negative, 'all_negative_stop_example': stop_negative, 'perfect_two_character_bleu': usimagent2_bleu('测试', '测试'), 'short_query_bleu_note': 'USimAgent2.0/NLTK method1 BLEU is below 1 for an exact one-character query because no bigram exists.', 'fail_closed': failures, 'first_turn_query_excluded': all((target['turn_position'] > 1 for target in targets if target['module'] == 'query')), 'deterministic_repeat': True, 'api_calls': 0, 'llm_calls': 0, 'live_search_calls': 0}

def main() -> int:
    parser = argparse.ArgumentParser(description='Build final 310-session evaluation preflight')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite existing output: {output}')
    tg, th = load_final_rows()
    rows = tg + th
    config = read_json(FINAL_CONFIG)
    bindings = method_bindings(config)
    sequences = build_session_sequences(rows, method_bindings=bindings)
    targets = build_targets(sequences)
    counts = Counter((target['module'] for target in targets))
    if (len(sequences), sum((item['turn_count'] for item in sequences)), dict(counts)) != (310, 1003, {'click': 1003, 'stop': 1003, 'query': 693}):
        raise RuntimeError('Final 310-session target counts drifted')
    leakage = leakage_checks(rows, config=config, bindings=bindings)
    if not leakage['checks']['all_passed']:
        raise RuntimeError('Leakage check failed')
    legacy_index = {(str(row['dataset_id']), str(row['session_id']), int(row['turn_position'])): row for row in to_legacy_module_rows(rows)}
    reuse = [assess_reuse(target, legacy_index[str(target['dataset_id']), str(target['session_id']), int(target['turn_position'])], config) for target in targets]
    reuse_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for target, audit in zip(targets, reuse):
        key = f"{target['dataset_id']}::{target['module']}"
        reuse_counts[key]['new_final_targets'] += 1
        reuse_counts[key]['old_candidates'] += int(audit['old_candidate_found'])
        reuse_counts[key]['exact_reusable'] += int(audit['exactly_reusable'])
        reuse_counts[key]['not_reusable'] += int(audit['old_candidate_found'] and (not audit['exactly_reusable']))
    for values in reuse_counts.values():
        values['remaining_formal_targets'] = values['new_final_targets'] - values['exact_reusable']
    dry_run = synthetic_dry_run(targets)
    target_summary = [{'dataset': 'TianGong_selected_155', 'sessions': 155, 'turns': 449, 'query_targets': 294, 'click_targets': 449, 'stop_targets': 449}, {'dataset': 'THUIR_strict_155', 'sessions': 155, 'turns': 554, 'query_targets': 399, 'click_targets': 554, 'stop_targets': 554}, {'dataset': 'combined_index_descriptive_only', 'sessions': 310, 'turns': 1003, 'query_targets': 693, 'click_targets': 1003, 'stop_targets': 1003}]
    evaluation_config = {'schema_version': 'TIANGONG155_THUIR155_USIMAGENT_ALIGNED_EVALUATION_v1', 'status': 'frozen_preflight', 'datasets_reported_separately': True, 'query': {'targets': 'non-first turns only', 'bleu': {'character_sequence': True, 'weights': [0.5, 0.5, 0, 0], 'smoothing': 'NLTK method1 equivalent'}, 'bertscore': {'model_type': 'model/bert-base-chinese', 'lang': 'zh', 'batch_size': 1, 'idf': False, 'reported_component': 'F1', 'aggregation': 'pair macro mean', 'preflight_availability': 'unavailable: model directory and bert_score/torch/transformers packages absent'}, 'low_score_catastrophe': 'token_overlap_f1 < 0.2', 'wrong_aspect': 'lexical Jaccard(prediction, reference) < 0.2; lexical proxy only', 'mauve_fid': 'not computed: no source-defined minimum task-group size; required model/dependencies unavailable; TianGong task is null'}, 'click': {'unit': 'stored SERP result binary', 'main_aggregation': 'micro', 'turn_set_aggregation': 'macro', 'zero_division': 0, 'zero_click_turns_retained': True}, 'stop': {'unit': 'turn binary', 'positive': 'final logged turn', 'zero_division': 0, 'timing': 'first predicted stop; no-stop error +1', 'prediction_never_truncates': True}, 'coverage': {'default_gate': 'fail closed on missing/extra/duplicate/hash mismatch', 'strict_failure_imputation': {'query': 'empty', 'click': 'empty set', 'stop': 0}, 'valid_only_also_reported': True}, 'external_results': 'USimAgent2.0 paper values are external references, not strict same-manifest baselines'}
    metric_mapping = [{'usimagent_file_function': 'v2 Simulator.evaluate_queries + evaluate_tools.bleu', 'original_metric': 'BLEU-2', 'original_unit': 'query pair', 'original_aggregation': 'valid-pair macro', 'current_implementation': 'usimagent2_bleu', 'fully_reused': True, 'difference': 'reformulation targets only; strict coverage added'}, {'usimagent_file_function': 'v2 BERTScorer + evaluate_tools.bert', 'original_metric': 'BERTScore F1', 'original_unit': 'query pair', 'original_aggregation': 'valid-pair macro', 'current_implementation': 'optional exact local scorer', 'fully_reused': 'conditional', 'difference': 'not computed in preflight because local model/dependencies absent'}, {'usimagent_file_function': 'v2 evaluate_queries MAUVE/FID branch', 'original_metric': 'MAUVE/FID', 'original_unit': 'task-group embedding matrices', 'original_aggregation': 'task macro', 'current_implementation': 'disabled', 'fully_reused': False, 'difference': 'no minimum-size policy and no legal model runtime'}, {'usimagent_file_function': 'v2 evaluate_clicks', 'original_metric': 'Accuracy/P/R/F1', 'original_unit': 'SERP result binary', 'original_aggregation': 'flattened global', 'current_implementation': 'result micro + turn macro', 'fully_reused': 'main metrics', 'difference': 'coverage and zero-click retained'}, {'usimagent_file_function': 'v2 evaluate_stops', 'original_metric': 'Accuracy/P/R/F1', 'original_unit': 'turn binary', 'original_aggregation': 'flattened global', 'current_implementation': 'turn binary + first-stop timing', 'fully_reused': 'main metrics', 'difference': 'coverage/timing added'}]
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / 'final_session_execution_plan.jsonl', sequences)
    write_jsonl(output / 'final_target_manifest.jsonl', targets)
    write_json(output / 'evaluation_config.json', evaluation_config)
    write_json(output / 'evaluation_dry_run.json', dry_run)
    write_json(output / 'coverage_audit.json', {'status': 'not_run_no_formal_predictions', 'theoretical_targets': dict(counts), 'gate_definition': evaluation_config['coverage'], 'api_calls': 0})
    write_json(output / 'leakage_check.json', leakage)
    write_jsonl(output / 'reuse_audit.jsonl', reuse)
    write_json(output / 'reuse_summary.json', dict(reuse_counts))
    write_csv(output / 'sampling_and_target_summary.csv', target_summary, ['dataset', 'sessions', 'turns', 'query_targets', 'click_targets', 'stop_targets'])
    write_csv(output / 'metric_mapping_to_usimagent.csv', metric_mapping, ['usimagent_file_function', 'original_metric', 'original_unit', 'original_aggregation', 'current_implementation', 'fully_reused', 'difference'])
    protocol_text = "# Evaluation protocol\n\nQuery evaluates only positions 2..n. BLEU reproduces USimAgent2.0's character-level BLEU-2/method1 implementation. BERTScore is configured to the verified local-source parameters but is not fabricated when the local model/runtime is absent. MAUVE/FID are disabled because the source defines no minimum task-group size and the required local model/runtime is unavailable.\n\nClick treats each visible stored-SERP result as a binary item and reports global micro metrics plus turn-set macro diagnostics. Zero-click turns remain in every denominator. Stop treats every logged turn as binary, uses the final logged turn as the only positive, and uses the first predicted stop for timing; predictions never truncate replay.\n\nTianGong and THUIR are reported separately. Combined values are descriptive or equal-dataset macro only. Missing, extra, duplicate, or request-hash-mismatched predictions fail closed. Parse failures remain visible through strict-coverage metrics and a valid-only companion view.\n"
    (output / 'evaluation_protocol.md').write_text(protocol_text, encoding='utf-8', newline='\n')
    implementation = {'status': 'pass', 'created_at_utc': datetime.now(timezone.utc).isoformat(), 'counts': target_summary, 'reuse': dict(reuse_counts), 'nominal_model_subcalls_full': 693 + 2 * 1003 + 3 * 1003, 'api_llm_live_search_calls': 0, 'formal_predictions_run': False, 'frozen_assets_modified': False}
    write_json(output / 'implementation_report.json', implementation)
    (output / 'implementation_report.md').write_text('# Implementation report\n\nFinal scope: TianGong 155 sessions / 449 turns and THUIR 155 sessions / 554 turns. Query/Click/Stop targets are 693/1003/1003 in the combined index, while all metrics remain dataset-separated. Synthetic evaluation, integrity gates, leakage checks and deterministic evaluation passed. No formal prediction was run.\n', encoding='utf-8', newline='\n')
    write_json(output / 'artifact_ledger.json', {'schema_version': 'TIANGONG155_THUIR155_EVALUATION_PREFLIGHT_LEDGER_v1', 'inputs_read_only': {'sampling_summary': {'path': str(SAMPLE_ROOT / 'sample_summary.json'), 'sha256': sha256_file(SAMPLE_ROOT / 'sample_summary.json')}, 'selected_tiangong': {'path': str(SAMPLE_ROOT / 'selected_turns_unified.jsonl'), 'sha256': sha256_file(SAMPLE_ROOT / 'selected_turns_unified.jsonl')}, 'usimagent_audit': {'path': str(USIM_AUDIT), 'sha256': sha256_file(USIM_AUDIT)}, 'frozen_methods': {'path': str(FINAL_CONFIG), 'sha256': sha256_file(FINAL_CONFIG)}}, 'implementation': {'preflight_script': {'path': str(Path(__file__).resolve()), 'sha256': sha256_file(Path(__file__).resolve())}, 'evaluator': {'path': str(PROJECT_ROOT / 'evaluation/metrics/usimagent_aligned_v1.py'), 'sha256': sha256_file(PROJECT_ROOT / 'evaluation/metrics/usimagent_aligned_v1.py')}}, 'outputs': {path.name: sha256_file(path) for path in output.iterdir() if path.is_file() and path.name != 'artifact_ledger.json'}, 'api_calls': 0, 'llm_calls': 0, 'live_search_calls': 0, 'overwrite_policy': 'output directory must not exist'})
    print(json.dumps({'status': 'pass', 'output': str(output), 'counts': target_summary, 'reuse': dict(reuse_counts), 'api_calls': 0}, ensure_ascii=False, indent=2))
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
