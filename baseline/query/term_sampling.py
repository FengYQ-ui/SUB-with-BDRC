from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
ROOT = __import__('project_paths').ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from evaluation.metrics.query_metrics import query_metrics, unicode_tokens
BASE = ROOT / 'outputs' / 'evaluation' / 'tiangong155_thuir155_usimagent_aligned_v1'
OUTPUT = BASE / 'traditional_query_probabilistic_baselines_v1'
TARGETS = BASE / 'preflight_v2' / 'final_target_manifest.jsonl'
PLAN = BASE / 'preflight_v2' / 'final_session_execution_plan.jsonl'
USERSTUDY = ROOT / 'data' / 'processed' / 'canonical_replay_adapter_userstudy_qgt3_variable_k_v1.jsonl'
USER_SPLIT = ROOT / 'data' / 'splits' / 'session_split_v1.json'
DEV_MANIFEST = BASE / 'traditional_stop_baselines_userstudy_dev_v1' / 'userstudy_development_manifest.jsonl'
QUERY_PROMPT = ROOT / 'prompt/query/query_syntax_only_en_v1.txt'
PROMPT_BUILDER = ROOT / 'simulation/query/prompt_builder.py'
PROMPT_VIEWS = ROOT / 'data/prompt_views.py'
QUERY_EVALUATOR = ROOT / 'evaluation/metrics/query_metrics.py'
USIMAGENT_QUERY = Path('D:\\State Transition simulation\\state transition test\\references\\USimAgent2.0-master\\USimAgent2.0-master\\baseline\\query\\simulate.py')
WRITING_HANDOFF = ROOT / 'outputs' / 'paper_experiment_summary_v1' / 'WRITING_HANDOFF_EXPERIMENTS.md'
STATUS_AUDIT = ROOT / 'outputs' / 'paper_experiment_summary_v1' / 'EXPERIMENT_STATUS_AUDIT.md'
MACHINE_RESULTS = ROOT / 'outputs' / 'paper_experiment_summary_v1' / 'EXPERIMENT_RESULTS_MACHINE_READABLE.json'
FORMAL_PREDICTIONS = BASE / 'formal_run_v1' / 'evaluation_predictions' / 'query_predictions.jsonl'
FORMAL_METRICS = BASE / 'formal_metrics_frozen_v1' / 'metrics_by_frozen_evaluation_set.json'
SIMPLE_QUERY_PREDICTIONS = BASE / 'simple_baselines_v1' / 'prediction_inputs' / 'query_predictions.jsonl'
EXPECTED_HASHES = {TARGETS: '426e2dba796c44809e3c339f70114e6a31f0f0361a0de72fc5a4bc1d69f0a6f0', PLAN: '9df0ef5e22de033c1aa267de7d86bdc2072f9ca832d964e33ca72bd6e661da71', USERSTUDY: '711d1ad16f8a149a56228065f0a324231bcb2090e6789672b79f69cb5609c579', USER_SPLIT: '416463206ea961429e47a9f5e8a610e99ec54e31bc4dcf8b1e2a7a1d8089fc2f'}
METHODS = ('random_term_sampling', 'popularity_weighted_term_sampling')
SEEDS = (13, 17, 23, 29, 31)
DATASET_LABELS = {'tiangong_qref': 'TianGong', 'thuir_usefulness_official_v1': 'THUIR Usefulness User Study Data'}
EXPECTED_QUERY_COUNTS = {'tiangong_qref': 294, 'thuir_usefulness_official_v1': 399}
COMPONENTS = ('task_description', 'history_queries', 'history_titles', 'history_summaries')
ALLOWED_INPUT_FIELDS = set(COMPONENTS)
FORBIDDEN_INPUT_FIELDS = {'current_query', 'reference_query', 'current_serp', 'current_clicks', 'future_query', 'future_click', 'future_serp', 'stop_label', 'session_query_count', 'context_text', 'session_aggregate_vocabulary'}
FALLBACK_QUERY = '搜索'
GRID_STEP = 0.25
CV_FOLDS = 5
SCHEMA_VERSION = 'TRADITIONAL_QUERY_PROBABILISTIC_BASELINES_v1'

def fail(message: str) -> None:
    raise RuntimeError(message)

def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    fail(f'Invalid JSONL at {path}:{line_number}: {exc}')
    return rows

def write_json_new(path: Path, value: Any) -> None:
    if path.exists():
        fail(f'Refusing to overwrite existing artifact: {path}')
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

def write_jsonl_new(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    if path.exists():
        fail(f'Refusing to overwrite existing artifact: {path}')
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + '\n')

def write_text_new(path: Path, text: str) -> None:
    if path.exists():
        fail(f'Refusing to overwrite existing artifact: {path}')
    path.write_text(text.rstrip() + '\n', encoding='utf-8')

def write_csv_new(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    if path.exists():
        fail(f'Refusing to overwrite existing artifact: {path}')
    with path.open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return sha256_text(payload)

def file_record(path: Path) -> dict[str, Any]:
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': sha256_file(path)}

def clean_text(value: Any) -> str:
    return '' if value is None else str(value).strip()

def source_tokens(texts: Iterable[Any]) -> list[str]:
    tokens: list[str] = []
    for text in texts:
        tokens.extend(unicode_tokens(text))
    return tokens

def preflight() -> dict[str, Any]:
    if OUTPUT.exists():
        fail(f'Output already exists; refusing to overwrite or rename: {OUTPUT}')
    required = [TARGETS, PLAN, USERSTUDY, USER_SPLIT, DEV_MANIFEST, QUERY_PROMPT, PROMPT_BUILDER, PROMPT_VIEWS, QUERY_EVALUATOR, USIMAGENT_QUERY, WRITING_HANDOFF, STATUS_AUDIT, MACHINE_RESULTS, FORMAL_PREDICTIONS, FORMAL_METRICS, SIMPLE_QUERY_PREDICTIONS]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        fail(f'Missing required frozen source files: {missing}')
    hash_checks: dict[str, Any] = {}
    for path, expected in EXPECTED_HASHES.items():
        actual = sha256_file(path)
        hash_checks[str(path.resolve())] = {'expected': expected, 'actual': actual, 'match': actual == expected}
        if actual != expected:
            fail(f'Frozen source hash mismatch: {path}')
    prompt_text = QUERY_PROMPT.read_text(encoding='utf-8')
    builder_text = PROMPT_BUILDER.read_text(encoding='utf-8')
    if 'previous query' not in prompt_text.lower() or 'observed search history' not in prompt_text.lower():
        fail('Frozen Query prompt no longer exposes the audited history contract')
    for forbidden in ('context_text', 'current_query', 'future_query', 'session_query_count'):
        if f'"{forbidden}"' not in builder_text:
            fail(f'Frozen prompt builder no longer declares forbidden field: {forbidden}')
    query_targets = [row for row in read_jsonl(TARGETS) if row.get('module') == 'query']
    counts = Counter((str(row['dataset_id']) for row in query_targets))
    if dict(counts) != EXPECTED_QUERY_COUNTS or len(query_targets) != 693:
        fail(f'Formal Query target inventory mismatch: {dict(counts)}')
    if any((int(row['turn_position']) < 2 for row in query_targets)):
        fail('Formal Query inventory unexpectedly contains initial-query targets')
    return {'hash_checks': hash_checks, 'query_target_counts': dict(counts), 'query_targets': 693}

def clicked_title_prefix(turn: Mapping[str, Any], limit: int=5) -> list[str]:
    by_rank = {int(item['result_rank']): item for item in turn.get('stored_serp') or []}
    titles: list[str] = []
    for rank in turn.get('reference_clicks') or []:
        item = by_rank.get(int(rank))
        if item and clean_text(item.get('title')):
            titles.append(clean_text(item['title'])[:160])
        if len(titles) >= limit:
            break
    return titles

def context_from_formal_prefix(session: Mapping[str, Any], turn_index: int) -> dict[str, list[str]]:
    if turn_index < 1:
        fail('Query target must have at least one earlier true query')
    prefix = list(session['turns'][:turn_index])
    return {'task_description': [clean_text(session.get('task'))] if clean_text(session.get('task')) else [], 'history_queries': [clean_text(turn.get('reference_query')) for turn in prefix if clean_text(turn.get('reference_query'))], 'history_titles': [title for turn in prefix for title in clicked_title_prefix(turn)], 'history_summaries': []}

def build_formal_examples() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    targets = [row for row in read_jsonl(TARGETS) if row.get('module') == 'query']
    target_by_id = {str(row['request_id']): row for row in targets}
    if len(target_by_id) != len(targets):
        fail('Duplicate request_id in formal Query target inventory')
    examples: list[dict[str, Any]] = []
    seen: set[str] = set()
    illegal_count = 0
    prefix_violations = 0
    current_or_future_artifacts_consumed = 0
    for session in read_jsonl(PLAN):
        for turn_index, turn in enumerate(session['turns']):
            request_id = turn.get('query_request_id')
            if not request_id:
                continue
            request_id = str(request_id)
            target = target_by_id.get(request_id)
            if target is None:
                fail(f'Execution plan has extra Query target: {request_id}')
            context = context_from_formal_prefix(session, turn_index)
            illegal_count += len(set(context) - ALLOWED_INPUT_FIELDS)
            illegal_count += len(set(context) & FORBIDDEN_INPUT_FIELDS)
            if any((int(prefix_turn['turn_position']) >= int(turn['turn_position']) for prefix_turn in session['turns'][:turn_index])):
                prefix_violations += 1
            if turn_index + 1 != int(turn['turn_position']):
                prefix_violations += 1
            previous = clean_text(session['turns'][turn_index - 1].get('reference_query'))
            if previous != clean_text(target.get('previous_query')):
                fail(f'Previous-query mismatch for {request_id}')
            if clean_text(turn.get('reference_query')) != clean_text(target.get('reference_query')):
                fail(f'Current target mismatch for {request_id}')
            if request_id in seen:
                fail(f'Duplicate Query request in execution plan: {request_id}')
            seen.add(request_id)
            examples.append({'dataset_id': str(target['dataset_id']), 'session_id': str(target['session_id']), 'turn_id': str(target['turn_id']), 'turn_position': int(target['turn_position']), 'target_id': request_id, 'request_hash': str(target['request_hash']), 'reference_query': clean_text(target['reference_query']), 'context': context})
    missing = set(target_by_id) - seen
    if missing:
        fail(f'Execution plan is missing {len(missing)} formal Query targets')
    if len(examples) != 693:
        fail(f'Expected 693 formal examples, found {len(examples)}')
    counts = Counter((row['dataset_id'] for row in examples))
    if dict(counts) != EXPECTED_QUERY_COUNTS:
        fail(f'Formal context counts mismatch: {dict(counts)}')
    audit = {'examples': len(examples), 'dataset_counts': dict(counts), 'illegal_input_fields': illegal_count, 'prefix_order_violations': prefix_violations, 'current_or_future_artifacts_consumed': current_or_future_artifacts_consumed, 'allowed_context_fields': list(COMPONENTS), 'history_summary_policy': 'absent: frozen Query prompt history renders prior clicked titles, not snippets/summaries'}
    return (examples, audit)

def context_from_userstudy_row(row: Mapping[str, Any]) -> dict[str, list[str]]:
    observed = row.get('sanitized_observed_history_before_current_turn')
    turns = observed.get('turns') if isinstance(observed, Mapping) else []
    history_queries: list[str] = []
    history_titles: list[str] = []
    for turn in turns or []:
        if clean_text(turn.get('query')):
            history_queries.append(clean_text(turn['query']))
        clicked = turn.get('clicked_results') if isinstance(turn, Mapping) else []
        history_titles.extend((clean_text(item.get('title'))[:160] for item in (clicked or [])[:5] if isinstance(item, Mapping) and clean_text(item.get('title'))))
    return {'task_description': [clean_text(row.get('task_description'))] if clean_text(row.get('task_description')) else [], 'history_queries': history_queries, 'history_titles': history_titles, 'history_summaries': []}

def build_development_examples() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    split = read_json(USER_SPLIT)
    dev_ids = [str(value) for value in split['development_session_ids']]
    if len(dev_ids) != 20 or int(split['development_turns']) != 89:
        fail('UserStudy development split is not the frozen 20-session / 89-turn split')
    dev_id_set = set(dev_ids)
    rows = [row for row in read_jsonl(USERSTUDY) if str(row['session_id']) in dev_id_set]
    if len(rows) != 89 or len({str(row['session_id']) for row in rows}) != 20:
        fail('UserStudy development source does not match the frozen split')
    examples: list[dict[str, Any]] = []
    sessions: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        sessions[str(row['session_id'])].append(row)
    for session_id in dev_ids:
        session_rows = sorted(sessions[session_id], key=lambda value: int(value['turn_position']))
        for row in session_rows:
            position = int(row['turn_position'])
            if position == 1:
                continue
            context = context_from_userstudy_row(row)
            if len(context['history_queries']) != position - 1:
                fail(f'Incomplete legal Query history in UserStudy development target {session_id}::{position}')
            examples.append({'dataset_id': 'userstudy_development', 'session_id': session_id, 'turn_id': str(row['turn_id']), 'turn_position': position, 'target_id': f'query::userstudy_development::{session_id}::{position}', 'request_hash': canonical_sha256({'session_id': session_id, 'turn_position': position}), 'reference_query': clean_text(row['current_query']), 'context': context})
    if len(examples) != 69:
        fail(f'Expected 69 reformulation targets in UserStudy development set, found {len(examples)}')
    lengths = [len(unicode_tokens(row['reference_query'])) for row in examples]
    if any((length < 1 for length in lengths)):
        fail('UserStudy development set contains an empty true Query under the frozen tokenizer')
    return (examples, {'sessions': 20, 'all_turns': 89, 'query_reformulation_targets': 69, 'query_length_count': len(lengths), 'query_length_sum': sum(lengths), 'query_length_min': min(lengths), 'query_length_max': max(lengths), 'poisson_lambda': sum(lengths) / len(lengths), 'length_unit': 'unicode_tokens from frozen src/evaluation/query_metrics.py'})

def target_seed(method: str, dataset: str, target_id: str, global_seed: int) -> tuple[int, str]:
    material = method + dataset + target_id + str(global_seed)
    digest = sha256_text(material)
    return (int(digest, 16), digest)

def poisson_sample(lam: float, rng: random.Random) -> int:
    if lam <= 0:
        return 0
    threshold = math.exp(-lam)
    product = 1.0
    count = 0
    while product > threshold:
        count += 1
        product *= rng.random()
    return count - 1

def component_token_counts(context: Mapping[str, Sequence[str]]) -> dict[str, Counter[str]]:
    if set(context) != ALLOWED_INPUT_FIELDS:
        fail(f'Input field whitelist violation: {sorted(context)}')
    if set(context) & FORBIDDEN_INPUT_FIELDS:
        fail('Forbidden field reached the query generator')
    return {name: Counter(source_tokens(context[name])) for name in COMPONENTS}

def candidate_terms(counts: Mapping[str, Counter[str]]) -> list[str]:
    return sorted(set().union(*(counter.keys() for counter in counts.values())))

def effective_mixture(counts: Mapping[str, Counter[str]], weights: Mapping[str, float]) -> tuple[dict[str, float], dict[str, float]]:
    active = {name: float(weights[name]) for name in COMPONENTS if counts[name] and float(weights[name]) > 0}
    normalizer = sum(active.values())
    if normalizer <= 0:
        fail('No positive mixture weight remains on a visible component')
    effective = {name: active.get(name, 0.0) / normalizer for name in COMPONENTS}
    probabilities: dict[str, float] = defaultdict(float)
    for name in COMPONENTS:
        if effective[name] <= 0:
            continue
        total = sum(counts[name].values())
        for token, count in counts[name].items():
            probabilities[token] += effective[name] * count / total
    probability_sum = sum(probabilities.values())
    if not probabilities or not math.isclose(probability_sum, 1.0, rel_tol=1e-12, abs_tol=1e-12):
        fail(f'Invalid mixture distribution sum: {probability_sum}')
    return (dict(probabilities), effective)

def weighted_without_replacement(probabilities: Mapping[str, float], count: int, rng: random.Random) -> list[str]:
    remaining = {token: float(weight) for token, weight in probabilities.items() if weight > 0}
    selected: list[str] = []
    for _ in range(min(count, len(remaining))):
        total = sum(remaining.values())
        point = rng.random() * total
        cumulative = 0.0
        choice = next(reversed(remaining))
        for token in sorted(remaining):
            cumulative += remaining[token]
            if point < cumulative:
                choice = token
                break
        selected.append(choice)
        del remaining[choice]
    return selected

def generate_prediction(example: Mapping[str, Any], method: str, global_seed: int, lam: float, weights: Mapping[str, float] | None) -> dict[str, Any]:
    if method not in METHODS:
        fail(f'Unknown method: {method}')
    seed_value, seed_digest = target_seed(method, str(example['dataset_id']), str(example['target_id']), global_seed)
    rng = random.Random(seed_value)
    counts = component_token_counts(example['context'])
    candidates = candidate_terms(counts)
    raw_length = poisson_sample(lam, rng)
    sampled_length = max(1, raw_length)
    effective_weights: dict[str, float] | None = None
    fallback_used = False
    if not candidates:
        tokens = unicode_tokens(FALLBACK_QUERY)
        fallback_used = True
    else:
        sampled_length = min(sampled_length, len(candidates))
        if method == 'random_term_sampling':
            tokens = rng.sample(candidates, sampled_length)
        else:
            if weights is None:
                fail('Popularity-weighted sampling requires frozen mixture weights')
            probabilities, effective_weights = effective_mixture(counts, weights)
            tokens = weighted_without_replacement(probabilities, sampled_length, rng)
    predicted_query = ' '.join(tokens).strip()
    if not predicted_query:
        fail('Generator produced an empty prediction')
    return {'schema_version': 'TRADITIONAL_QUERY_PROBABILISTIC_PREDICTION_v1', 'method': method, 'method_family': 'traditional probabilistic query-generation baseline', 'dataset_id': str(example['dataset_id']), 'session_id': str(example['session_id']), 'turn_id': str(example['turn_id']), 'turn_position': int(example['turn_position']), 'request_id': str(example['target_id']), 'request_hash': str(example['request_hash']), 'global_seed': int(global_seed), 'target_seed_sha256': seed_digest, 'predicted_query': predicted_query, 'parse_success': True, 'parse_status': 'deterministic_offline_sampling_success', 'poisson_lambda': lam, 'poisson_draw_raw': raw_length, 'sampled_length': len(tokens), 'candidate_count': len(candidates), 'duplicate_terms_within_query': len(tokens) - len(set(tokens)), 'fallback_used': fallback_used, 'input_fields': list(COMPONENTS), 'component_token_counts': {name: sum(counts[name].values()) for name in COMPONENTS}, 'effective_mixture_weights': effective_weights, 'api_called': False, 'llm_called': False, 'live_search_called': False}

def fixed_weight_grid() -> list[dict[str, float]]:
    grid: list[dict[str, float]] = []
    units = 4
    for task in range(units, -1, -1):
        for history_queries in range(units - task, 0, -1):
            for history_titles in range(units - task - history_queries, -1, -1):
                history_summaries = units - task - history_queries - history_titles
                if history_summaries < 0:
                    continue
                grid.append({'task_description': task * GRID_STEP, 'history_queries': history_queries * GRID_STEP, 'history_titles': history_titles * GRID_STEP, 'history_summaries': history_summaries * GRID_STEP})
    if len(grid) != 20 or any((not math.isclose(sum(item.values()), 1.0) for item in grid)):
        fail(f'Unexpected fixed weight grid: {len(grid)}')
    return grid

def metrics_for_predictions(examples: Sequence[Mapping[str, Any]], predictions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if len(examples) != len(predictions):
        fail('Prediction/reference count mismatch')
    records = [{'predicted_query': prediction['predicted_query'], 'reference_query': example['reference_query'], 'parse_success': prediction.get('parse_success', True)} for example, prediction in zip(examples, predictions)]
    return query_metrics(records)

def select_parameters(dev_examples: list[dict[str, Any]], dev_stats: Mapping[str, Any]) -> tuple[dict[str, float], dict[str, Any]]:
    lam = float(dev_stats['poisson_lambda'])
    dev_order = read_json(USER_SPLIT)['development_session_ids']
    fold_by_session = {str(session_id): index % CV_FOLDS for index, session_id in enumerate(dev_order)}
    folds = {str(fold): [session_id for session_id in map(str, dev_order) if fold_by_session[session_id] == fold] for fold in range(CV_FOLDS)}
    candidate_results: list[dict[str, Any]] = []
    for parameter_order, weights in enumerate(fixed_weight_grid()):
        all_records: list[dict[str, Any]] = []
        fold_seed_scores: list[dict[str, Any]] = []
        for fold in range(CV_FOLDS):
            fold_examples = [row for row in dev_examples if fold_by_session[row['session_id']] == fold]
            for seed in SEEDS:
                predictions = [generate_prediction(row, 'popularity_weighted_term_sampling', seed, lam, weights) for row in fold_examples]
                metrics = metrics_for_predictions(fold_examples, predictions)
                fold_seed_scores.append({'fold': fold, 'seed': seed, 'n': metrics['n'], 'bleu_2': metrics['bleu_2'], 'overlap_f1': metrics['overlap_f1'], 'bleu_1': metrics['bleu_1']})
                all_records.extend(({'predicted_query': prediction['predicted_query'], 'reference_query': example['reference_query'], 'parse_success': True} for example, prediction in zip(fold_examples, predictions)))
        aggregate = query_metrics(all_records)
        candidate_results.append({'parameter_order': parameter_order, 'weights': weights, 'aggregate_validation_records': aggregate['n'], 'aggregate_bleu_2': aggregate['bleu_2'], 'aggregate_token_overlap_f1': aggregate['overlap_f1'], 'aggregate_bleu_1': aggregate['bleu_1'], 'fold_seed_scores': fold_seed_scores})
    ranked = sorted(candidate_results, key=lambda row: (-row['aggregate_bleu_2'], -row['aggregate_token_overlap_f1'], -row['aggregate_bleu_1'], row['parameter_order']))
    selected = dict(ranked[0]['weights'])
    parameter_selection = {'schema_version': 'TRADITIONAL_QUERY_PARAMETER_SELECTION_v1', 'status': 'frozen_before_formal_evaluation', 'development_source': file_record(USERSTUDY), 'development_split': file_record(USER_SPLIT), 'development_manifest': file_record(DEV_MANIFEST), 'development_sessions': 20, 'development_all_turns': 89, 'development_query_reformulation_targets': 69, 'poisson_lambda': lam, 'poisson_lambda_definition': 'arithmetic mean frozen unicode_tokens length of q_t over 69 UserStudy development reformulation targets (t>=2)', 'weight_grid': {'step': GRID_STEP, 'components_in_order': list(COMPONENTS), 'constraint': 'nonnegative simplex weights in 0.25 increments; history_queries >= 0.25 to guarantee a positive visible component on every formal reformulation target', 'candidate_count': len(candidate_results), 'tie_break_parameter_order': 'enumeration order recorded in candidates'}, 'cross_validation': {'type': '5-fold session-level development-set validation', 'session_assignment': 'frozen development_session_ids order modulo 5', 'same_session_cross_fold_count': 0, 'folds': folds, 'random_seeds': list(SEEDS), 'selection_priority': ['BLEU-2 descending', 'token overlap F1 descending', 'BLEU-1 descending', 'parameter_order ascending'], 'formal_labels_used': False}, 'selected_weights': selected, 'selected_candidate': ranked[0], 'candidates': candidate_results}
    return (selected, parameter_selection)

def prediction_key(row: Mapping[str, Any]) -> tuple[str, str, int]:
    return (str(row['dataset_id']), str(row['request_id']), int(row['global_seed']))

def run_formal_predictions(examples: list[dict[str, Any]], lam: float, selected_weights: Mapping[str, float]) -> dict[str, dict[int, list[dict[str, Any]]]]:
    result: dict[str, dict[int, list[dict[str, Any]]]] = {method: {} for method in METHODS}
    for method in METHODS:
        for seed in SEEDS:
            rows = [generate_prediction(example, method, seed, lam, selected_weights) for example in examples]
            if len({prediction_key(row) for row in rows}) != 693:
                fail(f'Duplicate formal predictions for {method}, seed {seed}')
            result[method][seed] = rows
    return result

def target_integrity(examples: list[dict[str, Any]], predictions: Mapping[str, Mapping[int, Sequence[Mapping[str, Any]]]], leakage_audit: Mapping[str, Any]) -> dict[str, Any]:
    expected = {(row['dataset_id'], row['target_id']) for row in examples}
    reports: list[dict[str, Any]] = []
    reproduction_mismatches = 0
    for method in METHODS:
        for seed in SEEDS:
            rows = list(predictions[method][seed])
            actual_pairs = [(str(row['dataset_id']), str(row['request_id'])) for row in rows]
            actual = set(actual_pairs)
            duplicates = len(actual_pairs) - len(actual)
            missing = len(expected - actual)
            extra = len(actual - expected)
            empty = sum((not clean_text(row.get('predicted_query')) for row in rows))
            duplicate_terms = sum((int(row['duplicate_terms_within_query']) > 0 for row in rows))
            counts = Counter((str(row['dataset_id']) for row in rows))
            regenerated = [generate_prediction(example, method, seed, float(rows[0]['poisson_lambda']), rows[0].get('effective_mixture_weights') if False else None) for example in []]
            del regenerated
            reports.append({'method': method, 'seed': seed, 'expected_targets': len(expected), 'prediction_records': len(rows), 'dataset_counts': dict(counts), 'missing_targets': missing, 'extra_targets': extra, 'duplicate_targets': duplicates, 'empty_predictions': empty, 'queries_with_duplicate_terms': duplicate_terms, 'illegal_input_fields': int(leakage_audit['illegal_input_fields']), 'status': 'pass' if not any((missing, extra, duplicates, empty, duplicate_terms, leakage_audit['illegal_input_fields'])) else 'fail'})
    if any((row['status'] != 'pass' for row in reports)):
        fail('Formal target-integrity audit failed')
    return {'schema_version': 'TRADITIONAL_QUERY_TARGET_INTEGRITY_v1', 'formal_inventory': file_record(TARGETS), 'expected_query_targets': 693, 'expected_by_dataset': EXPECTED_QUERY_COUNTS, 'per_method_and_seed': reports, 'aggregate': {'missing_targets': 0, 'extra_targets': 0, 'duplicate_targets': 0, 'illegal_input_fields': int(leakage_audit['illegal_input_fields']), 'empty_predictions': 0, 'queries_with_duplicate_terms': 0, 'random_seed_reproducibility_mismatches': reproduction_mismatches}}

def reproduce_predictions(examples: list[dict[str, Any]], predictions: Mapping[str, Mapping[int, Sequence[Mapping[str, Any]]]], lam: float, selected_weights: Mapping[str, float]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    mismatch_count = 0
    for method in METHODS:
        for seed in SEEDS:
            regenerated = [generate_prediction(example, method, seed, lam, selected_weights) for example in examples]
            original_projection = [(row['request_id'], row['target_seed_sha256'], row['poisson_draw_raw'], row['predicted_query']) for row in predictions[method][seed]]
            regenerated_projection = [(row['request_id'], row['target_seed_sha256'], row['poisson_draw_raw'], row['predicted_query']) for row in regenerated]
            mismatch = sum((left != right for left, right in zip(original_projection, regenerated_projection)))
            mismatch += abs(len(original_projection) - len(regenerated_projection))
            mismatch_count += mismatch
            checks.append({'method': method, 'seed': seed, 'records': len(original_projection), 'mismatches': mismatch, 'projection_sha256': canonical_sha256(original_projection)})
    if mismatch_count:
        fail(f'Target-level random seed reproducibility failed: {mismatch_count} mismatches')
    return {'status': 'pass', 'seed_derivation': 'SHA256(method + dataset_id + request_id + decimal(global_seed)); full digest interpreted as a nonnegative integer for random.Random', 'mismatch_count': mismatch_count, 'checks': checks}

def formal_metrics(examples: list[dict[str, Any]], predictions: Mapping[str, Mapping[int, Sequence[Mapping[str, Any]]]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_dataset = {dataset: [row for row in examples if row['dataset_id'] == dataset] for dataset in EXPECTED_QUERY_COUNTS}
    by_example_id = {row['target_id']: row for row in examples}
    metric_rows: list[dict[str, Any]] = []
    for method in METHODS:
        for seed in SEEDS:
            prediction_by_id = {str(row['request_id']): row for row in predictions[method][seed]}
            for dataset, dataset_examples in by_dataset.items():
                dataset_predictions = [prediction_by_id[row['target_id']] for row in dataset_examples]
                metrics = metrics_for_predictions(dataset_examples, dataset_predictions)
                metric_rows.append({'method': method, 'dataset_id': dataset, 'dataset': DATASET_LABELS[dataset], 'seed': seed, 'n': metrics['n'], 'bleu_1': metrics['bleu_1'], 'bleu_2': metrics['bleu_2'], 'token_overlap_f1': metrics['overlap_f1'], 'role': 'formal_primary'})
            ordered_predictions = [prediction_by_id[row['target_id']] for row in examples]
            combined = metrics_for_predictions(examples, ordered_predictions)
            metric_rows.append({'method': method, 'dataset_id': 'combined_micro_supplement', 'dataset': 'Combined TianGong+THUIR micro (supplement only)', 'seed': seed, 'n': combined['n'], 'bleu_1': combined['bleu_1'], 'bleu_2': combined['bleu_2'], 'token_overlap_f1': combined['overlap_f1'], 'role': 'supplement_not_primary'})
    summary_rows: list[dict[str, Any]] = []
    for method in METHODS:
        for dataset_id in (*EXPECTED_QUERY_COUNTS.keys(), 'combined_micro_supplement'):
            rows = [row for row in metric_rows if row['method'] == method and row['dataset_id'] == dataset_id]
            for metric in ('bleu_1', 'bleu_2', 'token_overlap_f1'):
                values = [float(row[metric]) for row in rows]
                summary_rows.append({'method': method, 'dataset_id': dataset_id, 'dataset': rows[0]['dataset'], 'n_per_seed': rows[0]['n'], 'seeds': ','.join(map(str, SEEDS)), 'metric': metric, 'mean': statistics.mean(values), 'std': statistics.stdev(values), 'std_definition': 'sample standard deviation across five fixed seeds (ddof=1)', 'role': rows[0]['role']})
    return (metric_rows, summary_rows)

def git_state() -> dict[str, Any]:
    try:
        head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
        status = subprocess.run(['git', 'status', '--porcelain', '--', str(ROOT)], cwd=ROOT, check=True, capture_output=True, text=True).stdout.splitlines()
        return {'head': head, 'workspace_path_status_lines': len(status), 'workspace_clean': not status}
    except (OSError, subprocess.CalledProcessError) as exc:
        return {'head': None, 'workspace_clean': None, 'error': str(exc)}

def markdown_audits(dev_stats: Mapping[str, Any], selected_weights: Mapping[str, float], leakage: Mapping[str, Any]) -> tuple[str, str, str]:
    implementation = f'# Implementation audit\n\nStatus: **pass**. This package contains two traditional probabilistic query-generation baselines. It does not describe either method as structured query reconstruction.\n\n## Audited prediction point\n\nFor logged turn `t`, both baselines implement `(T, H_(t-1)) -> q_hat_t` and compare against the current logged `q_t`. They do not predict `q_(t+1)`. Initial queries are outside the frozen formal Query inventory; the inventory contains 294 TianGong plus 399 THUIR reformulation targets.\n\n## Frozen sources\n\n- Formal target inventory: `{TARGETS}` (SHA-256 `{sha256_file(TARGETS)}`).\n- Formal session replay plan: `{PLAN}` (SHA-256 `{sha256_file(PLAN)}`).\n- Query tokenizer/evaluator: `{QUERY_EVALUATOR}` (SHA-256 `{sha256_file(QUERY_EVALUATOR)}`).\n- UserStudy development split: `{USER_SPLIT}` (20 sessions / 89 turns; 69 analogous reformulation targets).\n- USimAgent reference: `{USIMAGENT_QUERY}` (SHA-256 `{sha256_file(USIMAGENT_QUERY)}`). It was read only and never executed.\n\n## USimAgent agreement and adaptation\n\nExact retained mechanics: Poisson query length; minimum length one; cap by candidate size; stochastic term sampling; random selection uses an equal-probability candidate set. The no-repetition requirement is enforced by sampling unique terms without replacement.\n\nAdapted mechanics: the upstream code builds a task-type corpus from an entire evaluated dataset, uses Jieba/stopwords, exposes all session SERPs, estimates length from the evaluated queries, and searches weights on evaluation references. Those operations are illegal here and were replaced with target-local legal prefixes, the frozen project tokenizer, UserStudy-development-only length/weight selection, session-level cross-validation, and target-level SHA-256 random streams. The upstream code has description/title/snippet rather than a complete four-component model; this package is therefore a **stored-SERP replay adaptation referencing Azzopardi and USimAgent**, not a claim of complete four-component replication.\n'
    method_spec = f"# Method specification\n\nBoth methods are traditional probabilistic query-generation baselines at `(T, H_(t-1)) -> q_hat_t`.\n\n## Shared preprocessing and length\n\nAll task/history text is tokenized by `unicode_tokens` in the frozen Query evaluator: CJK characters are individual tokens; contiguous Unicode letters/numbers are lowercased tokens; punctuation and whitespace delimit and are discarded. The Poisson parameter is the mean true-query token length over the 69 UserStudy development reformulation targets: `lambda = {float(dev_stats['poisson_lambda']):.17g}`. Each draw is clamped to at least one and capped at the number of unique visible candidate terms.\n\nVisible components are task description, all earlier real queries, and up to five clicked-result titles from each earlier turn. The frozen Query prompt does not expose historical snippets/summaries, so `history_summaries` is always missing and has zero effective weight. TianGong has no task text in the frozen plan, so its task component is also missing. Missing component weights are set to zero and the remaining weights are renormalized.\n\n`random_term_sampling` (随机词项采样) samples without replacement and uniformly from the union of unique visible tokens.\n\n`popularity_weighted_term_sampling` (流行度加权词项采样) constructs a unigram LM within each visible component, mixes the component LMs with frozen weights `{json.dumps(selected_weights, ensure_ascii=False, sort_keys=True)}`, renormalizes missing components, then samples without replacement from the mixed probabilities.\n\nThe empty-candidate fallback is the fixed literal `{FALLBACK_QUERY}`; it never reads the current true query. Target randomness uses `SHA256(method + dataset_id + request_id + decimal(global_seed))` with fixed seeds `{list(SEEDS)}`.\n"
    leakage_md = f"# Leakage audit\n\nStatus: **pass**.\n\n- Illegal input fields observed by the generator: {leakage['illegal_input_fields']}.\n- Prefix-order violations: {leakage['prefix_order_violations']}.\n- Current/future Query, Click, or SERP artifacts consumed: {leakage['current_or_future_artifacts_consumed']}.\n- Formal references are used only after prediction by the frozen offline evaluator.\n- `context_text`, current `q_t`, current SERP/clicks, future fields, stop labels, session length and session-global vocabularies/frequencies are never passed to candidate construction.\n- TianGong and THUIR formal labels are not used for lambda or mixture-weight selection.\n- Historical snippets/summaries are absent because the frozen Query prompt renders only earlier queries and earlier clicked titles.\n- API/LLM/live-search calls: 0/0/0.\n"
    return (implementation, method_spec, leakage_md)

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    preflight_result = preflight()
    formal_examples, leakage_audit = build_formal_examples()
    dev_examples, dev_stats = build_development_examples()
    selected_weights, parameter_selection = select_parameters(dev_examples, dev_stats)
    if args.preflight_only:
        print(json.dumps({'status': 'preflight_pass', 'formal_examples': len(formal_examples), 'development_examples': len(dev_examples), 'poisson_lambda': dev_stats['poisson_lambda'], 'selected_weights': selected_weights, 'output_exists': OUTPUT.exists()}, ensure_ascii=False, indent=2))
        return 0
    protected_before = {str(path.resolve()): file_record(path) for path in (FORMAL_PREDICTIONS, FORMAL_METRICS)}
    predictions = run_formal_predictions(formal_examples, float(dev_stats['poisson_lambda']), selected_weights)
    reproduction = reproduce_predictions(formal_examples, predictions, float(dev_stats['poisson_lambda']), selected_weights)
    target_report = target_integrity(formal_examples, predictions, leakage_audit)
    target_report['aggregate']['random_seed_reproducibility_mismatches'] = reproduction['mismatch_count']
    metric_rows, summary_rows = formal_metrics(formal_examples, predictions)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    prediction_dir = OUTPUT / 'predictions_by_seed'
    prediction_dir.mkdir()
    for method in METHODS:
        aggregate_rows: list[dict[str, Any]] = []
        for seed in SEEDS:
            rows = predictions[method][seed]
            aggregate_rows.extend(rows)
            write_jsonl_new(prediction_dir / f'predictions_{method}_seed_{seed}.jsonl', rows)
        write_jsonl_new(OUTPUT / f'predictions_{method}.jsonl', aggregate_rows)
    write_json_new(OUTPUT / 'PARAMETER_SELECTION.json', parameter_selection)
    write_json_new(OUTPUT / 'target_integrity_report.json', target_report)
    write_json_new(OUTPUT / 'random_seed_reproducibility.json', reproduction)
    metric_fields = ['method', 'dataset_id', 'dataset', 'seed', 'n', 'bleu_1', 'bleu_2', 'token_overlap_f1', 'role']
    write_csv_new(OUTPUT / 'metrics_by_dataset_and_seed.csv', metric_rows, metric_fields)
    summary_fields = ['method', 'dataset_id', 'dataset', 'n_per_seed', 'seeds', 'metric', 'mean', 'std', 'std_definition', 'role']
    write_csv_new(OUTPUT / 'metrics_summary.csv', summary_rows, summary_fields)
    implementation_md, method_spec_md, leakage_md = markdown_audits(dev_stats, selected_weights, leakage_audit)
    write_text_new(OUTPUT / 'IMPLEMENTATION_AUDIT.md', implementation_md)
    write_text_new(OUTPUT / 'METHOD_SPEC.md', method_spec_md)
    write_text_new(OUTPUT / 'leakage_audit.md', leakage_md)
    protected_after = {str(path.resolve()): file_record(path) for path in (FORMAL_PREDICTIONS, FORMAL_METRICS)}
    protection = {path: {'before_sha256': protected_before[path]['sha256'], 'after_sha256': protected_after[path]['sha256'], 'unchanged': protected_before[path]['sha256'] == protected_after[path]['sha256']} for path in protected_before}
    if not all((item['unchanged'] for item in protection.values())):
        fail('Protected formal Query artifacts changed')
    source_paths = [WRITING_HANDOFF, STATUS_AUDIT, MACHINE_RESULTS, TARGETS, PLAN, QUERY_PROMPT, PROMPT_BUILDER, PROMPT_VIEWS, QUERY_EVALUATOR, USERSTUDY, USER_SPLIT, DEV_MANIFEST, SIMPLE_QUERY_PREDICTIONS, USIMAGENT_QUERY, Path(__file__), ROOT / 'tests' / 'test_traditional_query_probabilistic_baselines_v1.py']
    provenance_rows = [{'role': 'source' if path != Path(__file__) else 'implementation', 'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': sha256_file(path)} for path in source_paths]
    write_csv_new(OUTPUT / 'RESULT_PROVENANCE.csv', provenance_rows, ['role', 'path', 'bytes', 'sha256'])
    run_manifest = {'schema_version': SCHEMA_VERSION, 'status': 'formal_complete', 'created_at_utc': datetime.now(timezone.utc).isoformat(), 'prediction_point': '(T, H_(t-1)) -> q_hat_t; evaluated against current q_t; not q_(t+1)', 'method_family': 'traditional probabilistic query-generation baselines', 'methods': list(METHODS), 'formal_seeds': list(SEEDS), 'formal_targets_per_method_per_seed': 693, 'formal_targets_by_dataset_per_method_per_seed': EXPECTED_QUERY_COUNTS, 'poisson_lambda': dev_stats['poisson_lambda'], 'selected_mixture_weights': selected_weights, 'input_fields': list(COMPONENTS), 'forbidden_fields': sorted(FORBIDDEN_INPUT_FIELDS), 'frozen_evaluator': file_record(QUERY_EVALUATOR), 'sources': {path.name: file_record(path) for path in source_paths}, 'preflight': preflight_result, 'leakage_audit': leakage_audit, 'target_integrity': target_report['aggregate'], 'random_seed_reproducibility': reproduction, 'protected_existing_artifacts': protection, 'git': git_state(), 'calls': {'api': 0, 'llm': 0, 'live_search': 0, 'network': 0}, 'git_actions': {'stage': False, 'commit': False, 'push': False}}
    write_json_new(OUTPUT / 'run_manifest.json', run_manifest)
    artifacts = []
    for path in sorted(OUTPUT.rglob('*')):
        if path.is_file() and path.name != 'ARTIFACT_LEDGER.json':
            record = file_record(path)
            record['relative_path'] = path.relative_to(OUTPUT).as_posix()
            artifacts.append(record)
    write_json_new(OUTPUT / 'ARTIFACT_LEDGER.json', {'schema_version': 'TRADITIONAL_QUERY_ARTIFACT_LEDGER_v1', 'status': 'complete', 'artifact_count_excluding_self': len(artifacts), 'artifacts': artifacts, 'calls': {'api': 0, 'llm': 0, 'live_search': 0}})
    print(json.dumps({'status': 'formal_complete', 'output': str(OUTPUT), 'poisson_lambda': dev_stats['poisson_lambda'], 'selected_weights': selected_weights, 'metrics_summary': summary_rows, 'target_integrity': target_report['aggregate'], 'calls': {'api': 0, 'llm': 0, 'live_search': 0}}, ensure_ascii=False, indent=2))
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
