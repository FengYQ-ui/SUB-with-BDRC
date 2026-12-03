from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import copy
import csv
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import numpy as np
ROOT = __import__('project_paths').ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from utils.hashing import sha256_file, sha256_json
from utils.io import read_json, read_jsonl, write_json, write_jsonl
from evaluation.metrics.usimagent_aligned_v1 import click_metrics, coverage_audit, require_complete_coverage
BASE = ROOT / 'outputs' / 'evaluation' / 'tiangong155_thuir155_usimagent_aligned_v1'
OUTPUT = BASE / 'traditional_click_external_training_native_prior_v1'
OFFICIAL_OUT = ROOT / 'analysis' / 'traditional_click_official_runner_filtered_10fold_v1'
PLAN = BASE / 'preflight_v2' / 'final_session_execution_plan.jsonl'
TARGETS = BASE / 'preflight_v2' / 'final_target_manifest.jsonl'
PRIOR_AUDIT = ROOT / 'analysis' / 'traditional_click_userstudy_dev_feasibility_v2'
USERSTUDY = ROOT / 'data' / 'processed' / 'canonical_replay_adapter_userstudy_qgt3_variable_k_v1.jsonl'
TIANGONG_POOL = ROOT / 'data/preparation/tiangong_qref/artifacts/processed/tiangong_qref_strict_complete_4to10_v1.jsonl'
THUIR_POOL = ROOT / 'data' / 'processed' / 'thuir_usefulness_top10_v2' / 'thuir_module_top10_safe_unified_v1.jsonl'
FORMAL_PREDICTION_FREEZE = BASE / 'formal_run_v1' / 'evaluation_predictions' / 'prediction_freeze_manifest.json'
FORMAL_METRICS_FREEZE = BASE / 'formal_metrics_frozen_v1' / 'formal_metrics_freeze_manifest.json'
SIMPLE_LEDGER = BASE / 'simple_baselines_v1' / 'artifact_ledger.json'
STOP_LEDGER = BASE / 'traditional_stop_baselines_userstudy_dev_v1' / 'artifact_ledger.json'
USIM_ROOT = ROOT / 'third_party/USimAgent2'
CLICK_ROOT = USIM_ROOT / 'baseline' / 'click'
PYCLICK_ROOT = CLICK_ROOT / 'pyclick'
if str(CLICK_ROOT) not in sys.path:
    sys.path.insert(0, str(CLICK_ROOT))
from pyclick.click_models.DBN import DBN, DBNAttrEM, DBNSatEM
from pyclick.click_models.DCM import DCM, DCMAttrMLE
from pyclick.click_models.PBM import PBM, PBMAttrEM
from pyclick.click_models.UBM import UBM, UBMAttrEM
from pyclick.click_models.task_centric.TaskCentricSearchSession import TaskCentricSearchSession
from pyclick.search_session.SearchResult import SearchResult
from pyclick.utils.Utils import Utils
EXPECTED_TARGET_SHA = '426e2dba796c44809e3c339f70114e6a31f0f0361a0de72fc5a4bc1d69f0a6f0'
MODELS = {'PBM': PBM, 'UBM': UBM, 'DCM': DCM, 'DBN': DBN}
DATASETS = {'tiangong_qref': {'candidate': 'B', 'formal_turns': 449, 'formal_results': 4428, 'training_sessions': 1091, 'training_turns': 3242}, 'thuir_usefulness_official_v1': {'candidate': 'C', 'formal_turns': 554, 'formal_results': 5540, 'training_sessions': 88, 'training_turns': 452}}

def fail(message: str) -> None:
    raise RuntimeError(message)

def file_record(path: Path) -> dict[str, Any]:
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': sha256_file(path)}

def write_text_new(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f'Refusing to overwrite: {path}')
    path.write_text(text, encoding='utf-8', newline='\n')

def verify_ledger(path: Path) -> dict[str, Any]:
    ledger = read_json(path)
    mismatches = []
    for record in ledger['artifacts']:
        artifact = Path(record['path'])
        actual = sha256_file(artifact)
        if actual != record['sha256']:
            mismatches.append({'path': str(artifact), 'expected': record['sha256'], 'actual': actual})
    if mismatches:
        fail(f'Protected artifact ledger mismatch: {path}: {mismatches[:2]}')
    return {'ledger': file_record(path), 'verified_artifacts': len(ledger['artifacts']), 'mismatches': mismatches}

def protection_check() -> dict[str, Any]:
    pred = read_json(FORMAL_PREDICTION_FREEZE)
    metrics = read_json(FORMAL_METRICS_FREEZE)
    checks = {'formal_predictions': {}, 'formal_metrics': {}}
    for name, record in pred['published_files'].items():
        actual = sha256_file(Path(record['path']))
        checks['formal_predictions'][name] = {'expected': record['sha256'], 'actual': actual, 'unchanged': actual == record['sha256']}
    for name, record in metrics['frozen_core_files'].items():
        actual = sha256_file(Path(record['path']))
        checks['formal_metrics'][name] = {'expected': record['sha256'], 'actual': actual, 'unchanged': actual == record['sha256']}
    if not all((item['unchanged'] for group in checks.values() for item in group.values())):
        fail('Formal main artifact protection failed')
    checks['simple_baselines_v1'] = verify_ledger(SIMPLE_LEDGER)
    checks['traditional_stop_baselines_userstudy_dev_v1'] = verify_ledger(STOP_LEDGER)
    return {'status': 'pass', 'checks': checks}

def source_records() -> dict[str, Any]:
    names = ['simulate-pyclick.py', 'pyclick/click_models/PBM.py', 'pyclick/click_models/UBM.py', 'pyclick/click_models/DCM.py', 'pyclick/click_models/DBN.py', 'pyclick/click_models/Param.py', 'pyclick/click_models/ParamContainer.py', 'pyclick/click_models/Inference.py', 'pyclick/utils/Utils.py', 'pyclick/click_models/task_centric/TaskCentricSearchSession.py', 'pyclick/search_session/SearchSession.py', 'pyclick/search_session/SearchResult.py']
    return {name: file_record(CLICK_ROOT / name) for name in names}

def verify_native_prior() -> dict[str, Any]:
    concrete = {'PBMAttrEM': PBMAttrEM(), 'UBMAttrEM': UBMAttrEM(), 'DCMAttrMLE': DCMAttrMLE(), 'DBNAttrEM': DBNAttrEM(), 'DBNSatEM': DBNSatEM()}
    rows = {}
    for name, param in concrete.items():
        rows[name] = {'numerator': param._numerator, 'denominator': param._denominator, 'value': param.value()}
        if (param._numerator, param._denominator, param.value()) != (1, 2, 0.5):
            fail(f'Native prior is not 1/2=0.5 for {name}')
    probe = PBM()
    container = probe.params[probe.param_names.attr]
    before = len(container._container)
    param = container.get(999999, 888888)
    after = len(container._container)
    if before != 0 or after != 1 or param.value() != 0.5:
        fail('QueryDocumentParamContainer defaultdict cold-start behavior changed')
    return {'status': 'pass', 'concrete_parameters': rows, 'query_document_defaultdict_probe': {'outer_queries_before': before, 'outer_queries_after': after, 'created_value': param.value()}, 'classification_rule': 'click_prob > 0.5', 'no_equal_half_positive': True}

class IdMap:

    def __init__(self) -> None:
        self.values: dict[str, int] = {}

    def add(self, text: str) -> int:
        if text not in self.values:
            self.values[text] = len(self.values)
        return self.values[text]

    def clone(self) -> 'IdMap':
        other = IdMap()
        other.values = dict(self.values)
        return other

def document_text(item: dict[str, Any]) -> str:
    return str(item.get('title') or '') + str(item.get('snippet') or '')

def make_representation(task: str, query: str, documents: list[str], clicks: list[int], metadata: dict[str, Any]) -> dict[str, Any]:
    if len(documents) != len(clicks) or len(documents) > 10:
        fail(f'Invalid PyClick turn representation: docs={len(documents)} clicks={len(clicks)}')
    return {'task': task, 'query': query, 'documents': documents, 'clicks': clicks, **metadata}

def load_training_representations(dataset: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    a_ids = {str(row['session_id']) for row in read_jsonl(PRIOR_AUDIT / 'training_candidate_A_effective.jsonl')}
    candidate_name = DATASETS[dataset]['candidate']
    specific_ids = {str(row['session_id']) for row in read_jsonl(PRIOR_AUDIT / f'training_candidate_{candidate_name}_effective.jsonl')}
    reps = []
    a_rows = [row for row in read_jsonl(USERSTUDY) if str(row['session_id']) in a_ids]
    for row in a_rows:
        documents = [document_text(item) for item in row['serp_results'][:10]]
        clicks = list(map(int, row['clicked_binary_vector'][:10]))
        reps.append(make_representation(f"A::{row['session_id']}", str(row['current_query']), documents, clicks, {'source': 'A', 'session_id': str(row['session_id']), 'turn_position': int(row['turn_position'])}))
    pool = TIANGONG_POOL if dataset == 'tiangong_qref' else THUIR_POOL
    for row in read_jsonl(pool):
        if str(row['session_id']) not in specific_ids:
            continue
        serp = list(row['stored_serp'][:10])
        clicked = set(map(int, row.get('click_labels') or []))
        documents = [document_text(item) for item in serp]
        clicks = [int(rank in clicked) for rank in range(1, len(serp) + 1)]
        reps.append(make_representation(f"{candidate_name}::{row['session_id']}", str(row['current_query']), documents, clicks, {'source': candidate_name, 'session_id': str(row['session_id']), 'turn_position': int(row['turn_position'])}))
    counts = {'A_sessions': len(a_ids), 'A_turns': len(a_rows), f'{candidate_name}_sessions': len(specific_ids), f'{candidate_name}_turns': sum((rep['source'] == candidate_name for rep in reps)), 'total_sessions': len(a_ids) + len(specific_ids), 'total_turns': len(reps)}
    expected = DATASETS[dataset]
    if counts['total_sessions'] != expected['training_sessions'] or counts['total_turns'] != expected['training_turns']:
        fail(f'External training count mismatch for {dataset}: {counts}')
    return (reps, counts)

def load_formal_representations() -> dict[str, list[dict[str, Any]]]:
    click_targets = {(str(row['dataset_id']), str(row['session_id']), int(row['turn_position'])): row for row in read_jsonl(TARGETS) if row['module'] == 'click'}
    output: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for session in read_jsonl(PLAN):
        dataset = str(session['dataset_id'])
        for turn in session['turns']:
            key = (dataset, str(turn['session_id']), int(turn['turn_position']))
            target = click_targets[key]
            if str(turn['request_hash']['click']) != str(target['request_hash']):
                fail(f'Formal click plan/target hash mismatch: {key}')
            serp = list(turn['stored_serp'])
            clicked = set(map(int, turn.get('reference_clicks') or []))
            output[dataset].append(make_representation(f"formal::{dataset}::{turn['session_id']}", str(turn['reference_query']), [document_text(item) for item in serp], [int(rank in clicked) for rank in range(1, len(serp) + 1)], {'dataset_id': dataset, 'session_id': str(turn['session_id']), 'turn_id': str(turn['turn_id']), 'turn_position': int(turn['turn_position']), 'request_id': str(target['request_id']), 'request_hash': str(target['request_hash'])}))
    for dataset, reps in output.items():
        if len(reps) != DATASETS[dataset]['formal_turns'] or sum((len(rep['documents']) for rep in reps)) != DATASETS[dataset]['formal_results']:
            fail(f'Formal representation count mismatch for {dataset}')
    return dict(output)

def build_train_sessions(reps: list[dict[str, Any]]) -> tuple[list[TaskCentricSearchSession], IdMap, IdMap, set[tuple[int, int]]]:
    query_ids, doc_ids = (IdMap(), IdMap())
    sessions = []
    pairs: set[tuple[int, int]] = set()
    for rep in reps:
        qid = query_ids.add(rep['query'])
        session = TaskCentricSearchSession(rep['task'], qid)
        for doc, click in zip(rep['documents'], rep['clicks']):
            did = doc_ids.add(doc)
            pairs.add((qid, did))
            session.web_results.append(SearchResult(did, int(click)))
        sessions.append(session)
    return (sessions, query_ids, doc_ids, pairs)

def build_inference_session(rep: dict[str, Any], query_ids: IdMap, doc_ids: IdMap) -> tuple[TaskCentricSearchSession, int, list[int]]:
    qid = query_ids.add(rep['query'])
    session = TaskCentricSearchSession(rep['task'], qid)
    dids = []
    for doc in rep['documents']:
        did = doc_ids.add(doc)
        dids.append(did)
        session.web_results.append(SearchResult(did, 0))
    return (session, qid, dids)

def qd_containers(model: Any) -> list[Any]:
    containers = [model.params[model.param_names.attr]]
    if isinstance(model, DBN):
        containers.append(model.params[model.param_names.sat])
    return containers

def evaluate_external_model(model_name: str, model: Any, formal_reps: list[dict[str, Any]], train_query_ids: IdMap, train_doc_ids: IdMap, train_pairs: set[tuple[int, int]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    query_ids, doc_ids = (train_query_ids.clone(), train_doc_ids.clone())
    train_query_count, train_doc_count = (len(query_ids.values), len(doc_ids.values))
    predictions = []
    seen_query_turns = unseen_query_turns = 0
    seen_pairs = unseen_pairs = default_instances = 0
    all_zero_turns = 0
    for rep in formal_reps:
        query_was_seen = rep['query'] in query_ids.values
        session, qid, dids = build_inference_session(rep, query_ids, doc_ids)
        seen_query_turns += int(query_was_seen)
        unseen_query_turns += int(not query_was_seen)
        pair_seen_flags = []
        created_values = []
        for did in dids:
            pair_seen = (qid, did) in train_pairs
            pair_seen_flags.append(pair_seen)
            seen_pairs += int(pair_seen)
            unseen_pairs += int(not pair_seen)
            if not pair_seen:
                for container in qd_containers(model):
                    param = container.get(qid, did)
                    if (param._numerator, param._denominator, param.value()) != (1, 2, 0.5):
                        fail(f'Native cold-start prior not 0.5: model={model_name} pair={(qid, did)}')
                    created_values.append(param.value())
                    default_instances += 1
        probabilities = [float(value) for value in model.get_full_click_probs(session)]
        if len(probabilities) != len(rep['documents']):
            fail(f'Probability length mismatch: {model_name}')
        predicted = [rank for rank, value in enumerate(probabilities, 1) if value > 0.5]
        all_zero_turns += int(not predicted)
        identity = {'model': model_name, 'dataset_id': rep['dataset_id'], 'session_id': rep['session_id'], 'turn_position': rep['turn_position'], 'training': 'A+B' if rep['dataset_id'] == 'tiangong_qref' else 'A+C', 'classification': 'click_prob > 0.5'}
        predictions.append({'schema_version': 'PYCLICK_EXTERNAL_TRAINING_NATIVE_PRIOR_PREDICTION_v1', 'method': f'{model_name} (external-training, native-prior cold-start)', 'dataset_id': rep['dataset_id'], 'session_id': rep['session_id'], 'turn_id': rep['turn_id'], 'turn_position': rep['turn_position'], 'request_id': rep['request_id'], 'request_hash': rep['request_hash'], 'baseline_request_hash': sha256_json(identity), 'predicted_clicks': predicted, 'click_probabilities': probabilities, 'query_seen_in_training': query_was_seen, 'query_document_seen_in_training': pair_seen_flags, 'native_default_parameter_values_created': created_values, 'parse_success': True, 'parse_status': 'native_pyclick_success', 'retry_count': 0, 'api_called': False, 'llm_called': False})
    return (predictions, {'train_query_ids': train_query_count, 'train_document_ids': train_doc_count, 'formal_query_ids_appended': len(query_ids.values) - train_query_count, 'formal_document_ids_appended': len(doc_ids.values) - train_doc_count, 'seen_query_turns': seen_query_turns, 'unseen_query_turns': unseen_query_turns, 'seen_query_document_result_items': seen_pairs, 'unseen_query_document_result_items': unseen_pairs, 'native_default_query_document_parameter_instances_created': default_instances, 'native_default_instance_ratio_over_model_qd_parameter_lookups': default_instances / ((seen_pairs + unseen_pairs) * len(qd_containers(model))), 'all_zero_click_prediction_turns': all_zero_turns})

def binary_metrics(true: list[int], pred: list[int]) -> dict[str, Any]:
    tp = sum((t == 1 and p == 1 for t, p in zip(true, pred)))
    tn = sum((t == 0 and p == 0 for t, p in zip(true, pred)))
    fp = sum((t == 0 and p == 1 for t, p in zip(true, pred)))
    fn = sum((t == 1 and p == 0 for t, p in zip(true, pred)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {'n': len(true), 'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn, 'accuracy': (tp + tn) / len(true) if true else None, 'precision': precision, 'recall': recall, 'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0}

def sklearn_kfold_indices(n: int, n_splits: int=10, seed: int=42) -> list[tuple[list[int], list[int]]]:
    indices = np.arange(n)
    np.random.RandomState(seed).shuffle(indices)
    fold_sizes = np.full(n_splits, n // n_splits, dtype=int)
    fold_sizes[:n % n_splits] += 1
    result = []
    current = 0
    for fold_size in fold_sizes:
        start, stop = (current, current + int(fold_size))
        test = indices[start:stop].tolist()
        train = np.concatenate((indices[:start], indices[stop:])).tolist()
        result.append((train, test))
        current = stop
    return result

def official_sessions(reps: list[dict[str, Any]]) -> list[TaskCentricSearchSession]:
    query_ids, doc_ids = (IdMap(), IdMap())
    for rep in reps:
        query_ids.add(rep['query'])
        for doc in rep['documents']:
            doc_ids.add(doc)
    sessions = []
    for rep in reps:
        session = TaskCentricSearchSession(rep['task'], query_ids.values[rep['query']])
        for doc, click in zip(rep['documents'], rep['clicks']):
            session.web_results.append(SearchResult(doc_ids.values[doc], int(click)))
        sessions.append(session)
    return sessions

def run_official_view(dataset: str, reps: list[dict[str, Any]]) -> dict[str, Any]:
    sessions = official_sessions(reps)
    folds = sklearn_kfold_indices(len(sessions))
    fold_records = []
    model_fold_metrics: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fold_number, (train_idx, test_idx) in enumerate(folds, 1):
        train = [sessions[i] for i in train_idx]
        raw_test = [sessions[i] for i in test_idx]
        train_queries = Utils.get_unique_queries(train)
        filtered = Utils.filter_sessions(raw_test, train_queries)
        train_tasks = {session.task for session in train}
        raw_test_tasks = {session.task for session in raw_test}
        fold_record = {'fold': fold_number, 'train_turns': len(train), 'raw_test_turns': len(raw_test), 'filtered_test_turns': len(filtered), 'deleted_test_turns': len(raw_test) - len(filtered), 'retained_result_items': sum((len(session.web_results) for session in filtered)), 'same_original_session_in_train_and_raw_test': len(train_tasks & raw_test_tasks), 'empty_filtered_test': len(filtered) == 0, 'models': {}}
        for model_name, model_type in MODELS.items():
            model = model_type()
            model.train(train)
            true, pred = ([], [])
            for session in filtered:
                probabilities = model.get_full_click_probs(session)
                pred.extend((int(value > 0.5) for value in probabilities))
                true.extend((int(result.click) for result in session.web_results))
            metric = binary_metrics(true, pred) if true else {'n': 0, 'accuracy': None, 'precision': None, 'recall': None, 'f1': None, 'tp': 0, 'tn': 0, 'fp': 0, 'fn': 0}
            fold_record['models'][model_name] = metric
            model_fold_metrics[model_name].append(metric)
        fold_records.append(fold_record)
    macro = {}
    for model_name, values in model_fold_metrics.items():
        nonempty = [value for value in values if value['n']]
        macro[model_name] = {'folds_total': 10, 'folds_nonempty': len(nonempty), **{name: sum((value[name] for value in nonempty)) / len(nonempty) if nonempty else None for name in ('accuracy', 'precision', 'recall', 'f1')}}
    retained = sum((fold['filtered_test_turns'] for fold in fold_records))
    return {'name': 'USimAgent2.0 official-runner filtered 10-fold view', 'dataset_id': dataset, 'kfold_unit': 'query turn (each TaskCentricSearchSession is one query turn), not original complete session', 'n_splits': 10, 'shuffle': True, 'random_state': 42, 'filter': 'official Utils.filter_sessions(test_sessions, train_queries)', 'total_turns': len(sessions), 'retained_turns': retained, 'deleted_turns': len(sessions) - retained, 'coverage': retained / len(sessions), 'empty_filtered_folds': sum((fold['empty_filtered_test'] for fold in fold_records)), 'folds_with_original_session_crossing_train_test': sum((fold['same_original_session_in_train_and_raw_test'] > 0 for fold in fold_records)), 'fold_records': fold_records, 'official_fold_macro_metrics': macro, 'comparison_scope': 'auxiliary partial-coverage view; not directly comparable to complete formal C25 metrics', 'orchestration_note': 'Exact sklearn KFold shuffle algorithm reproduced with numpy RandomState because the frozen BERTScore runtime lacks sklearn; official PyClick model classes and Utils.filter_sessions are imported unchanged.'}

def external_metrics(dataset: str, click_targets: list[dict[str, Any]], predictions: list[dict[str, Any]], cold_start: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    audit, actual = coverage_audit(click_targets, {'click': predictions})
    require_complete_coverage(audit)
    records = []
    for target in click_targets:
        key = ('click', str(target['dataset_id']), str(target['session_id']), int(target['turn_position']))
        pred = actual[key]
        records.append({'session_id': key[2], 'turn_position': key[3], 'serp_depth': int(target['serp_depth']), 'reference_clicks': target['reference_clicks'], 'predicted_clicks': pred['predicted_clicks']})
    metric = click_metrics(records)
    metric['predicted_click_rate'] = sum((len(row['predicted_clicks']) for row in predictions)) / sum((int(row['serp_depth']) for row in click_targets))
    metric['all_zero_click_prediction_turns'] = sum((not row['predicted_clicks'] for row in predictions))
    return ({'strict_coverage': metric, 'valid_only': metric, 'coverage': audit['by_dataset'][dataset]['click'], 'cold_start': cold_start}, audit)

def main() -> int:
    if OUTPUT.exists() or OFFICIAL_OUT.exists():
        fail(f'Refusing to overwrite versioned outputs: main={OUTPUT.exists()} official={OFFICIAL_OUT.exists()}')
    if sha256_file(TARGETS) != EXPECTED_TARGET_SHA:
        fail('Frozen target manifest hash changed')
    protection_before = protection_check()
    sources = source_records()
    native_prior = verify_native_prior()
    formal_reps = load_formal_representations()
    click_targets_all = [row for row in read_jsonl(TARGETS) if row['module'] == 'click']
    all_predictions: dict[str, list[dict[str, Any]]] = {name: [] for name in MODELS}
    all_metrics: dict[str, dict[str, Any]] = {name: {} for name in MODELS}
    all_coverage: dict[str, dict[str, Any]] = {name: {} for name in MODELS}
    training_manifest = {}
    timings = {}
    for dataset in DATASETS:
        reps, counts = load_training_representations(dataset)
        train_sessions, train_qids, train_dids, train_pairs = build_train_sessions(reps)
        training_manifest[dataset] = {**counts, 'training_query_ids': len(train_qids.values), 'training_document_ids': len(train_dids.values), 'training_query_document_pairs': len(train_pairs), 'labels_from_formal_set': False, 'userstudy_heldout_used': False}
        dataset_targets = [row for row in click_targets_all if row['dataset_id'] == dataset]
        for model_name, model_type in MODELS.items():
            started = time.perf_counter()
            model = model_type()
            model.train(train_sessions)
            predictions, cold = evaluate_external_model(model_name, model, formal_reps[dataset], train_qids, train_dids, train_pairs)
            metric, audit = external_metrics(dataset, dataset_targets, predictions, cold)
            all_predictions[model_name].extend(predictions)
            all_metrics[model_name][dataset] = metric
            all_coverage[model_name][dataset] = audit
            timings[f'{dataset}::{model_name}'] = time.perf_counter() - started
            print(json.dumps({'stage': 'external_complete', 'dataset': dataset, 'model': model_name, 'turns': len(predictions), 'elapsed_seconds': timings[f'{dataset}::{model_name}']}, ensure_ascii=False), flush=True)
    official_views = {}
    for dataset, reps in formal_reps.items():
        started = time.perf_counter()
        official_views[dataset] = run_official_view(dataset, reps)
        timings[f'official::{dataset}'] = time.perf_counter() - started
        print(json.dumps({'stage': 'official_view_complete', 'dataset': dataset, 'retained': official_views[dataset]['retained_turns'], 'total': official_views[dataset]['total_turns'], 'elapsed_seconds': timings[f'official::{dataset}']}, ensure_ascii=False), flush=True)
    protection_after_compute = protection_check()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    (OUTPUT / 'predictions').mkdir()
    (OUTPUT / 'metrics').mkdir()
    OFFICIAL_OUT.mkdir(parents=True, exist_ok=False)
    write_json(OUTPUT / 'native_prior_verification.json', native_prior)
    write_json(OUTPUT / 'source_code_hashes.json', sources)
    write_json(OUTPUT / 'training_manifest.json', training_manifest)
    write_json(OUTPUT / 'formal_protection_before.json', protection_before)
    write_json(OUTPUT / 'formal_protection_after_compute.json', protection_after_compute)
    prediction_records = {}
    metric_records = {}
    for model_name in MODELS:
        pred_path = OUTPUT / 'predictions' / f'{model_name.lower()}_click_predictions.jsonl'
        metric_path = OUTPUT / 'metrics' / f'{model_name.lower()}_metrics_by_dataset.json'
        write_jsonl(pred_path, all_predictions[model_name])
        write_json(metric_path, all_metrics[model_name])
        write_json(OUTPUT / 'metrics' / f'{model_name.lower()}_coverage_audit_by_dataset.json', all_coverage[model_name])
        prediction_records[model_name] = file_record(pred_path)
        metric_records[model_name] = file_record(metric_path)
    write_json(OFFICIAL_OUT / 'official_filtered_10fold_views.json', official_views)
    write_json(OFFICIAL_OUT / 'source_code_hashes.json', sources)
    write_json(OFFICIAL_OUT / 'formal_protection_after_compute.json', protection_after_compute)
    fold_rows = []
    for dataset, view in official_views.items():
        for fold in view['fold_records']:
            for model_name, metric in fold['models'].items():
                fold_rows.append({'dataset_id': dataset, 'fold': fold['fold'], 'model': model_name, 'train_turns': fold['train_turns'], 'raw_test_turns': fold['raw_test_turns'], 'filtered_test_turns': fold['filtered_test_turns'], 'deleted_test_turns': fold['deleted_test_turns'], 'same_original_session_in_train_and_raw_test': fold['same_original_session_in_train_and_raw_test'], 'empty_filtered_test': fold['empty_filtered_test'], **metric})
    with (OFFICIAL_OUT / 'fold_details.csv').open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fold_rows[0]))
        writer.writeheader()
        writer.writerows(fold_rows)
    run_manifest = {'schema_version': 'PYCLICK_EXTERNAL_TRAINING_NATIVE_PRIOR_v1', 'status': 'complete_and_frozen', 'created_at_utc': datetime.now(timezone.utc).isoformat(), 'method_names': [f'{name} (external-training, native-prior cold-start)' for name in MODELS], 'training': {'TianGong': 'A+B', 'THUIR': 'A+C'}, 'classification_rule': 'click_prob > 0.5', 'filter_sessions_before_formal_inference': False, 'id_policy': 'build IDs from training only; append unseen text IDs at inference without labels', 'native_prior': native_prior, 'target_manifest': file_record(TARGETS), 'predictions': prediction_records, 'metrics': metric_records, 'timings_seconds': timings, 'formal_protection': protection_after_compute, 'api_calls': 0, 'llm_calls': 0, 'live_search_calls': 0}
    write_json(OUTPUT / 'run_manifest.json', run_manifest)
    official_manifest = {'schema_version': 'USIMAGENT2_OFFICIAL_RUNNER_FILTERED_10FOLD_VIEW_v1', 'status': 'auxiliary_complete_not_main_table', 'views': {dataset: {key: view[key] for key in ('total_turns', 'retained_turns', 'deleted_turns', 'coverage', 'empty_filtered_folds', 'folds_with_original_session_crossing_train_test', 'official_fold_macro_metrics')} for dataset, view in official_views.items()}, 'source': file_record(CLICK_ROOT / 'simulate-pyclick.py'), 'api_calls': 0, 'llm_calls': 0, 'live_search_calls': 0}
    write_json(OFFICIAL_OUT / 'run_manifest.json', official_manifest)
    protection_final = protection_check()
    write_json(OUTPUT / 'formal_protection_final.json', protection_final)
    write_json(OFFICIAL_OUT / 'formal_protection_final.json', protection_final)
    for directory in (OUTPUT, OFFICIAL_OUT):
        artifacts = [file_record(path) for path in sorted(directory.rglob('*')) if path.is_file() and path.name != 'artifact_ledger.json']
        write_json(directory / 'artifact_ledger.json', {'schema_version': 'TRADITIONAL_CLICK_ARTIFACT_LEDGER_v1', 'status': 'complete', 'artifacts': artifacts, 'api_calls': 0, 'llm_calls': 0, 'live_search_calls': 0})
    print(json.dumps({'status': 'complete', 'prediction_sha256': {k: v['sha256'] for k, v in prediction_records.items()}, 'metric_sha256': {k: v['sha256'] for k, v in metric_records.items()}, 'official_coverage': {k: v['coverage'] for k, v in official_views.items()}, 'api_calls': 0, 'llm_calls': 0}, ensure_ascii=False, indent=2))
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
