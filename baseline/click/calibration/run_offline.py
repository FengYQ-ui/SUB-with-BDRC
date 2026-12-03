from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Refit PyClick on frozen A20 and calibrate one threshold per model on A20 OOF.

Does not call an LLM API, does not overwrite historical predictions, and does
not read formal test labels while choosing thresholds.
"""
import importlib.util
import json
import platform
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
ROOT = __import__('project_paths').ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from utils.hashing import sha256_file, sha256_json
from utils.io import read_json, read_jsonl, write_json, write_jsonl
from evaluation.metrics.click_metrics import set_f1
from evaluation.metrics.usimagent_aligned_v1 import _turn_set_metrics
OUT = Path(__file__).resolve().parent
RUNNER = ROOT / 'baseline/click/probabilistic_models.py'
SPLIT = ROOT / 'data' / 'splits' / 'session_split_v1.json'
A166_PRED = ROOT / 'analysis' / 'traditional_click_a166_external_training_v1' / 'predictions'
SEED = 20260917
MODELS = ('PBM', 'UBM', 'DCM', 'DBN')

def fail(message: str) -> None:
    raise RuntimeError(message)

def load_runner():
    spec = importlib.util.spec_from_file_location('traditional_click_native_prior_v1', RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def session_ids(path: Path) -> list[str]:
    return [str(row['session_id']) for row in read_jsonl(path)]

def summarize_userstudy(rows: list[dict[str, Any]]) -> dict[str, int]:
    clicks = sum((sum((int(value) for value in row['clicked_binary_vector'])) for row in rows))
    results = sum((len(row['serp_results']) for row in rows))
    return {'sessions': len({row['session_id'] for row in rows}), 'turns': len(rows), 'result_items': results, 'true_clicks': clicks}

def summarize_pool(rows: list[dict[str, Any]]) -> dict[str, int]:
    clicks = 0
    results = 0
    for row in rows:
        serp = list(row['stored_serp'][:10])
        clicked = {int(rank) for rank in row.get('click_labels') or []}
        results += len(serp)
        clicks += sum((rank in clicked for rank in range(1, len(serp) + 1)))
    return {'sessions': len({row['session_id'] for row in rows}), 'turns': len(rows), 'result_items': results, 'true_clicks': clicks}

def query_document_keys(query: str, documents: list[str]) -> set[str]:
    return {f'{query}\n{document}' for document in documents}

def userstudy_reps(click, rows: list[dict[str, Any]], source: str) -> list[dict[str, Any]]:
    reps = []
    for row in rows:
        serp = list(row['serp_results'])
        vector = [int(value) for value in row['clicked_binary_vector']]
        if len(vector) != len(serp) or len(serp) > 10:
            fail(f"A20 row is not countable: {row['session_id']} t{row['turn_position']}")
        reps.append(click.make_representation(f"{source}::{row['session_id']}", str(row['current_query']), [click.document_text(item) for item in serp], vector, {'source': source, 'session_id': str(row['session_id']), 'turn_position': int(row['turn_position']), 'dataset_id': 'userstudy_qgt3_variable_k'}))
    return reps

def pool_reps(click, rows: list[dict[str, Any]], source: str) -> list[dict[str, Any]]:
    reps = []
    for row in rows:
        serp = list(row['stored_serp'][:10])
        clicked = {int(rank) for rank in row.get('click_labels') or []}
        clicks = [int(rank in clicked) for rank in range(1, len(serp) + 1)]
        reps.append(click.make_representation(f"{source}::{row['session_id']}", str(row['current_query']), [click.document_text(item) for item in serp], clicks, {'source': source, 'session_id': str(row['session_id']), 'turn_position': int(row['turn_position']), 'dataset_id': str(row.get('dataset_id') or source)}))
    return reps

def make_folds(ids: list[str]) -> list[dict[str, Any]]:
    ordered = list(ids)
    random.Random(SEED).shuffle(ordered)
    folds = []
    for index in range(5):
        validation = ordered[index * 4:(index + 1) * 4]
        training = [item for item in ordered if item not in set(validation)]
        folds.append({'fold': index + 1, 'validation_session_ids': validation, 'training_session_ids': training})
    return folds

def probs_for(model: Any, reps: list[dict[str, Any]], train_qids, train_dids) -> list[dict[str, Any]]:
    query_ids, doc_ids = (train_qids.clone(), train_dids.clone())
    output = []
    for rep in reps:
        session, _qid, _dids = model_session(model, rep, query_ids, doc_ids)
        probabilities = [float(value) for value in model.get_full_click_probs(session)]
        if len(probabilities) != len(rep['documents']):
            fail('probability length mismatch')
        if any((int(result.click) != 0 for result in session.web_results)):
            fail('inference session received a true click')
        output.append({**rep, 'click_probabilities': probabilities})
    return output

def model_session(model: Any, rep: dict[str, Any], query_ids, doc_ids):
    from pyclick.click_models.task_centric.TaskCentricSearchSession import TaskCentricSearchSession
    from pyclick.search_session.SearchResult import SearchResult
    qid = query_ids.add(rep['query'])
    session = TaskCentricSearchSession(rep['task'], qid)
    dids = []
    for document in rep['documents']:
        did = doc_ids.add(document)
        dids.append(did)
        session.web_results.append(SearchResult(did, 0))
    return (session, qid, dids)

def fit(click, reps: list[dict[str, Any]], model_name: str):
    sessions, qids, dids, pairs = click.build_train_sessions(reps)
    model = click.MODELS[model_name]()
    model.train(sessions)
    return (model, qids, dids, pairs)

def result_rows(scored: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    records = []
    for rep in scored:
        predicted = [rank for rank, value in enumerate(rep['click_probabilities'], 1) if value > threshold]
        records.append({'visible_ranks': list(range(1, len(rep['documents']) + 1)), 'predicted_clicks': predicted, 'true_clicks': [rank for rank, value in enumerate(rep['clicks'], 1) if int(value) == 1], 'probabilities': rep['click_probabilities']})
    return records

def micro_and_set(records: list[dict[str, Any]]) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    set_values = []
    predicted_clicks = positive_turns = 0
    for record in records:
        pred = set(record['predicted_clicks'])
        true = set(record['true_clicks'])
        visible = set(record['visible_ranks'])
        for rank in visible:
            clicked, predicted = (rank in true, rank in pred)
            tp += clicked and predicted
            fp += not clicked and predicted
            fn += clicked and (not predicted)
            tn += not clicked and (not predicted)
        precision, recall, f1 = _turn_set_metrics(pred, true)
        set_values.append(f1)
        predicted_clicks += len(pred)
        positive_turns += bool(pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    n = tp + fp + fn + tn
    return {'result_items': n, 'turns': len(records), 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'precision': precision, 'recall': recall, 'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0, 'accuracy': (tp + tn) / n if n else None, 'set_f1': sum(set_values) / len(set_values) if set_values else 0.0, 'set_f1_definition': 'usimagent_aligned_v1._turn_set_metrics macro; empty prediction and empty truth score 1', 'project_click_metrics_set_f1_empty_empty_is_zero': set_f1(set(), set()) == 0.0, 'predicted_click_count': predicted_clicks, 'turns_with_any_predicted_click': positive_turns, 'all_zero_click_turns': len(records) - positive_turns}

def choose_threshold(scored: list[dict[str, Any]]) -> dict[str, Any]:
    probabilities = [value for rep in scored for value in rep['click_probabilities']]
    candidates = sorted(set(probabilities) | {0.5, max(probabilities) if probabilities else 1.0})
    best = None
    for threshold in candidates:
        metrics = micro_and_set(result_rows(scored, threshold))
        rank = (metrics['f1'], metrics['set_f1'], threshold)
        if best is None or rank > best[0]:
            best = (rank, threshold, metrics)
    return {'threshold': best[1], 'development_selection_metrics': best[2], 'candidate_count': len(candidates)}

def seen_summary(scored: list[dict[str, Any]], pairs: set[tuple[int, int]], qids, dids, threshold: float) -> dict[str, Any]:
    buckets = {'seen_query_document': defaultdict(int), 'unseen_query_document': defaultdict(int)}
    for rep in scored:
        qid = qids.values[rep['query']] if rep['query'] in qids.values else None
        true = {rank for rank, value in enumerate(rep['clicks'], 1) if int(value) == 1}
        for index, document in enumerate(rep['documents'], 1):
            did = dids.values[document] if document in dids.values else None
            seen = qid is not None and did is not None and ((qid, did) in pairs)
            name = 'seen_query_document' if seen else 'unseen_query_document'
            probability = rep['click_probabilities'][index - 1]
            buckets[name]['n'] += 1
            buckets[name]['true_clicks'] += index in true
            buckets[name]['predicted_clicks'] += probability > threshold
    return {name: dict(values) for name, values in buckets.items()}

def restore_query_document_keys(model: Any) -> None:
    """JSON object keys are strings; PyClick looks up integer query and document ids."""
    for container in model.params.values():
        raw = getattr(container, '_container', None)
        if not isinstance(raw, dict) or not raw:
            continue
        sample = next(iter(raw.values()))
        if not isinstance(sample, dict):
            continue
        factory = lambda: container._param_class(*container._param_args)
        rebuilt: dict[int, Any] = defaultdict(lambda: defaultdict(factory))
        for query, documents in raw.items():
            for document, param in documents.items():
                rebuilt[int(query)][int(document)] = param
        container._container = rebuilt

def prediction_record(rep: dict[str, Any], probabilities: list[float], threshold: float, model_name: str, training: str) -> dict[str, Any]:
    return {'schema_version': 'PYCLICK_A20_THRESHOLD_CALIBRATION_PREDICTION_v1', 'model': model_name, 'training': training, 'threshold': threshold, 'comparison': 'click_prob > threshold', 'rounded_before_threshold': False, 'dataset_id': rep.get('dataset_id'), 'session_id': rep['session_id'], 'turn_position': rep['turn_position'], 'true_clicks': [rank for rank, value in enumerate(rep['clicks'], 1) if int(value) == 1], 'click_probabilities': probabilities, 'predicted_clicks': [rank for rank, value in enumerate(probabilities, 1) if value > threshold], 'inference_clicks_set_to_zero': True}

def main() -> int:
    if (OUT / 'metrics.json').exists():
        fail(f'refusing to overwrite {OUT}')
    click = load_runner()
    if sha256_file(click.TARGETS) != click.EXPECTED_TARGET_SHA:
        fail('frozen click target manifest hash changed')
    split = read_json(SPLIT)
    split_ids = [str(item) for item in split['development_session_ids']]
    a_path = click.PRIOR_AUDIT / 'training_candidate_A_effective.jsonl'
    b_path = click.PRIOR_AUDIT / 'training_candidate_B_effective.jsonl'
    c_path = click.PRIOR_AUDIT / 'training_candidate_C_effective.jsonl'
    a_ids = session_ids(a_path)
    b_ids = set(session_ids(b_path))
    c_ids = set(session_ids(c_path))
    conflicts = []
    if a_ids != split_ids:
        conflicts.append({'name': 'A20_list_disagrees_with_session_split_v1', 'effective': a_ids, 'split': split_ids})
    if len(set(a_ids)) != 20:
        conflicts.append({'name': 'A20_count', 'count': len(set(a_ids))})
    if conflicts:
        write_json(OUT / 'list_conflicts.json', {'conflicts': conflicts, 'training_not_started': True})
        fail('frozen A20 lists conflict; no alternate list was substituted')
    userstudy = [row for row in read_jsonl(click.USERSTUDY) if str(row['session_id']) in set(a_ids)]
    userstudy.sort(key=lambda row: (a_ids.index(str(row['session_id'])), int(row['turn_position'])))
    b_rows = [row for row in read_jsonl(click.TIANGONG_POOL) if str(row['session_id']) in b_ids]
    c_rows = [row for row in read_jsonl(click.THUIR_POOL) if str(row['session_id']) in c_ids]
    formal = click.load_formal_representations()
    formal_ids = {dataset: {rep['session_id'] for rep in reps} for dataset, reps in formal.items()}
    overlaps = {'A_vs_B_session_ids': sorted(set(a_ids) & b_ids), 'A_vs_C_session_ids': sorted(set(a_ids) & c_ids), 'A_vs_formal_session_ids': sorted(set(a_ids) & set().union(*formal_ids.values())), 'B_vs_formal_tiangong_session_ids': sorted(b_ids & formal_ids['tiangong_qref']), 'C_vs_formal_thuir_session_ids': sorted(c_ids & formal_ids['thuir_usefulness_official_v1']), 'B_vs_formal_thuir_session_ids': sorted(b_ids & formal_ids['thuir_usefulness_official_v1']), 'C_vs_formal_tiangong_session_ids': sorted(c_ids & formal_ids['tiangong_qref'])}
    if any(overlaps.values()):
        write_json(OUT / 'list_conflicts.json', {'overlaps': overlaps, 'training_not_started': True})
        fail('training or calibration sessions overlap a formal test list')
    a_reps = userstudy_reps(click, userstudy, 'A20')
    b_reps = pool_reps(click, b_rows, 'B')
    c_reps = pool_reps(click, c_rows, 'C')
    inventory = {'A20': {'path': str(a_path), 'sha256': sha256_file(a_path), 'split_path': str(SPLIT), 'split_sha256': sha256_file(SPLIT), 'adapter_sha256': sha256_file(click.USERSTUDY), **summarize_userstudy(userstudy)}, 'B': {'path': str(b_path), 'sha256': sha256_file(b_path), 'pool_path': str(click.TIANGONG_POOL), 'pool_sha256': sha256_file(click.TIANGONG_POOL), **summarize_pool(b_rows)}, 'C': {'path': str(c_path), 'sha256': sha256_file(c_path), 'pool_path': str(click.THUIR_POOL), 'pool_sha256': sha256_file(click.THUIR_POOL), **summarize_pool(c_rows)}, 'formal_tiangong': {'path': str(click.TARGETS), 'sha256': sha256_file(click.TARGETS), 'sessions': len(formal_ids['tiangong_qref']), 'turns': len(formal['tiangong_qref']), 'result_items': sum((len(rep['documents']) for rep in formal['tiangong_qref'])), 'true_clicks': sum((sum(rep['clicks']) for rep in formal['tiangong_qref']))}, 'formal_thuir': {'path': str(click.TARGETS), 'sha256': sha256_file(click.TARGETS), 'sessions': len(formal_ids['thuir_usefulness_official_v1']), 'turns': len(formal['thuir_usefulness_official_v1']), 'result_items': sum((len(rep['documents']) for rep in formal['thuir_usefulness_official_v1'])), 'true_clicks': sum((sum(rep['clicks']) for rep in formal['thuir_usefulness_official_v1']))}, 'session_id_overlaps': overlaps, 'existing_query_modulo_5fold_not_reused': 'It groups the same 20 sessions but pools every fold for selection, so it is not a legal held-out fold.', 'fold_seed': SEED}
    expected = {'A20': (20, 89), 'B': (1071, 3153), 'C': (68, 363), 'formal_tiangong': (155, 449, 4428), 'formal_thuir': (155, 554, 5540)}
    if (inventory['A20']['sessions'], inventory['A20']['turns']) != expected['A20']:
        fail(f"A20 size changed: {inventory['A20']}")
    if (inventory['B']['sessions'], inventory['B']['turns']) != expected['B']:
        fail(f"B size changed: {inventory['B']}")
    if (inventory['C']['sessions'], inventory['C']['turns']) != expected['C']:
        fail(f"C size changed: {inventory['C']}")
    for name in ('formal_tiangong', 'formal_thuir'):
        got = (inventory[name]['sessions'], inventory[name]['turns'], inventory[name]['result_items'])
        if got != expected[name]:
            fail(f'{name} size changed: {got}')
    folds = make_folds(a_ids)
    write_json(OUT / 'inventory.json', inventory)
    write_json(OUT / 'a20_session_folds.json', {'seed': SEED, 'unit': 'session', 'folds': folds})
    saved_selection = OUT / 'threshold_selection.json'
    by_session = defaultdict(list)
    for rep in a_reps:
        by_session[rep['session_id']].append(rep)
    external = {'tiangong_qref': b_reps, 'thuir_usefulness_official_v1': c_reps}
    oof = {dataset: {model: [] for model in MODELS} for dataset in external}
    (OUT / 'models').mkdir(parents=True, exist_ok=True)
    (OUT / 'predictions').mkdir(exist_ok=True)
    if saved_selection.exists():
        selections = read_json(saved_selection)['selections']
        print(json.dumps({'stage': 'resume_saved_oof_thresholds'}, ensure_ascii=False), flush=True)
    else:
        for dataset, extra in external.items():
            for fold in folds:
                val_ids = set(fold['validation_session_ids'])
                train_reps = [rep for rep in a_reps if rep['session_id'] not in val_ids]
                train_reps.extend((rep for rep in extra if rep['session_id'] not in val_ids))
                val_reps = [rep for sid in fold['validation_session_ids'] for rep in by_session[sid]]
                if {rep['session_id'] for rep in train_reps} & val_ids:
                    fail('validation session entered fold training')
                for model_name in MODELS:
                    started = time.perf_counter()
                    model, qids, dids, _pairs = fit(click, train_reps, model_name)
                    scored = probs_for(model, val_reps, qids, dids)
                    for row in scored:
                        row['fold'] = fold['fold']
                    oof[dataset][model_name].extend(scored)
                    print(json.dumps({'stage': 'oof', 'dataset': dataset, 'fold': fold['fold'], 'model': model_name, 'elapsed_seconds': time.perf_counter() - started}, ensure_ascii=False), flush=True)
        selections = {}
        for dataset in external:
            selections[dataset] = {}
            for model_name in MODELS:
                if len({row['session_id'] for row in oof[dataset][model_name]}) != 20:
                    fail(f'OOF coverage is not all A20 sessions: {dataset} {model_name}')
                selections[dataset][model_name] = choose_threshold(oof[dataset][model_name])
                write_jsonl(OUT / 'predictions' / f'oof_{model_name.lower()}_{dataset}.jsonl', [prediction_record(row, row['click_probabilities'], selections[dataset][model_name]['threshold'], model_name, 'A20_oof') for row in oof[dataset][model_name]])
        write_json(OUT / 'threshold_selection.json', {'role': 'development_selection_not_independent_validation', 'rule': 'p > threshold', 'primary': 'result_level_f1', 'tie_break': ['set_f1', 'higher_threshold'], 'set_f1_definition': 'macro of usimagent_aligned_v1._turn_set_metrics; empty/empty = 1', 'selections': selections})
    metrics = {}
    versions = {'python': platform.python_version(), 'numpy': __import__('numpy').__version__}
    for dataset, extra in external.items():
        train_reps = a_reps + extra
        metrics[dataset] = {}
        formal_reps = formal[dataset]
        for model_name in MODELS:
            started = time.perf_counter()
            model, qids, dids, pairs = fit(click, train_reps, model_name)
            payload = model.to_json()
            model_path = OUT / 'models' / f'{model_name.lower()}_{dataset}.json'
            model_path.write_text(payload, encoding='utf-8')
            reloaded = click.MODELS[model_name]()
            reloaded.from_json(model_path.read_text(encoding='utf-8'))
            restore_query_document_keys(reloaded)
            before = probs_for(model, formal_reps, qids, dids)
            after = probs_for(reloaded, formal_reps, qids, dids)
            max_diff = max((abs(a - b) for left, right in zip(before, after) for a, b in zip(left['click_probabilities'], right['click_probabilities'])))
            if max_diff > 1e-12:
                fail(f'reloaded probabilities differ: {model_name} {dataset} {max_diff}')
            threshold = selections[dataset][model_name]['threshold']
            fixed = micro_and_set(result_rows(before, 0.5))
            calibrated = micro_and_set(result_rows(before, threshold))
            metrics[dataset][model_name] = {'threshold_0_5': fixed, 'calibrated_threshold': threshold, 'calibrated': calibrated, 'seen_unseen_0_5': seen_summary(before, pairs, qids, dids, 0.5), 'seen_unseen_calibrated': seen_summary(before, pairs, qids, dids, threshold), 'reload_max_absolute_probability_difference': max_diff, 'elapsed_seconds': time.perf_counter() - started}
            for label, value in (('fixed_0_5', 0.5), ('calibrated', threshold)):
                write_jsonl(OUT / 'predictions' / f'{model_name.lower()}_{dataset}_{label}.jsonl', [prediction_record(row, row['click_probabilities'], value, model_name, 'A20+B' if dataset == 'tiangong_qref' else 'A20+C') for row in before])
            print(json.dumps({'stage': 'final', 'dataset': dataset, 'model': model_name, 'threshold': threshold, 'f1_0_5': fixed['f1'], 'f1_calibrated': calibrated['f1']}, ensure_ascii=False), flush=True)
    write_json(OUT / 'metrics.json', metrics)
    write_json(OUT / 'run_manifest.json', {'training': {'tiangong_qref': 'A20+B', 'thuir_usefulness_official_v1': 'A20+C'}, 'models': list(MODELS), 'inference': 'get_full_click_probs with click labels set to 0', 'fixed_threshold': 0.5, 'comparison': 'click_prob > threshold', 'em_iterations': 50, 'dcm_inference': 'MLE', 'versions': versions, 'pyclick_root': str(click.PYCLICK_ROOT), 'a166_predictions_not_overwritten': str(A166_PRED), 'historical_native_prior_not_overwritten': str(click.OUTPUT), 'api_calls': 0, 'command': 'python analysis/traditional_click_a20_threshold_calibration_v1/run_offline.py'})
    print(json.dumps({'status': 'complete', 'selections': selections}, ensure_ascii=False, indent=2))
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
