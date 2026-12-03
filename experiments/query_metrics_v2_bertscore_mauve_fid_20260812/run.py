from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
import numpy as np
ROOT = __import__('project_paths').ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from evaluation.metrics.query_metrics import query_metrics
from experiments.evaluation.run_usimagent_aligned_evaluation_v1 import bertscore_factory
BASE = ROOT / 'outputs/evaluation/tiangong155_thuir155_usimagent_aligned_v1'
OUTPUT = ROOT / 'outputs/evaluation/query_metrics_v2_bertscore_mauve_fid_20260812'
TARGETS = BASE / 'preflight_v2/final_target_manifest.jsonl'
SESSIONS = BASE / 'preflight_v2/final_session_execution_plan.jsonl'
MODEL = ROOT / 'model/bert-base-chinese'
MODEL_MANIFEST = ROOT / 'analysis/bertscore_runtime_activation_v1/model_download_manifest.json'
RUNTIME = ROOT / 'analysis/bertscore_runtime_activation_v1/runtime_versions.json'
ALIGNED_EVALUATOR = ROOT / 'evaluation/metrics/usimagent_aligned_v1.py'
PROJECT_EVALUATOR = ROOT / 'evaluation/metrics/query_metrics.py'
OFFICIAL_EVALUATOR = Path('D:\\State Transition simulation\\state transition test\\references\\USimAgent2.0-master\\USimAgent2.0-master\\simulation\\evaluate_tools.py')
OFFICIAL_QUERY = Path('D:\\State Transition simulation\\state transition test\\references\\USimAgent2.0-master\\USimAgent2.0-master\\baseline\\query\\simulate.py')
OFFICIAL_ENCODER_EXPECTED = Path('D:\\State Transition simulation\\state transition test\\references\\USimAgent2.0-master\\USimAgent2.0-master\\model\\360Zhinao-search')
SEEDS = (13, 17, 23, 29, 31)
RANDOM_METHODS = {'Random-Term-Sampling', 'Popularity-Weighted-Term-Sampling'}
DATASETS = {'tiangong_qref': 'TianGong', 'thuir_usefulness_official_v1': 'THUIR Usefulness User Study Data'}

def fail(message: str) -> None:
    raise RuntimeError(message)

def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8-sig'))

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def file_record(path: Path) -> dict[str, Any]:
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': sha256(path)}

def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    if path.exists():
        fail(f'Refusing overwrite: {path}')
    with path.open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def write_json(path: Path, value: Any) -> None:
    if path.exists():
        fail(f'Refusing overwrite: {path}')
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')

def write_text(path: Path, value: str) -> None:
    if path.exists():
        fail(f'Refusing overwrite: {path}')
    path.write_text(value.rstrip() + '\n', encoding='utf-8', newline='\n')

def method_sources() -> list[dict[str, Any]]:
    trad = BASE / 'traditional_query_probabilistic_baselines_v1/predictions_by_seed'
    rows = [{'method': 'Q9R-en', 'seed': '', 'path': BASE / 'formal_run_v1/evaluation_predictions/query_predictions.jsonl', 'role': 'formal_main'}, {'method': 'Previous-Query-Copy', 'seed': '', 'path': BASE / 'simple_baselines_v1/prediction_inputs/query_predictions.jsonl', 'role': 'deterministic_baseline'}, {'method': 'USimAgent2.0-six-prompt-replay', 'seed': '', 'path': BASE / 'usimagent2_core_six_prompt_replay_v1/formal_prediction_freeze_v1/evaluation_predictions/query_predictions.jsonl', 'role': 'strong_llm_baseline'}]
    rows += [{'method': 'Random-Term-Sampling', 'seed': seed, 'path': trad / f'predictions_random_term_sampling_seed_{seed}.jsonl', 'role': 'random_baseline'} for seed in SEEDS]
    rows += [{'method': 'Popularity-Weighted-Term-Sampling', 'seed': seed, 'path': trad / f'predictions_popularity_weighted_term_sampling_seed_{seed}.jsonl', 'role': 'random_baseline'} for seed in SEEDS]
    return rows

def key(row: Mapping[str, Any]) -> tuple[str, str, str]:
    return (str(row['dataset_id']), str(row['session_id']), str(row['turn_id']))

def build_unified_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    targets = [r for r in read_jsonl(TARGETS) if r['module'] == 'query']
    target_map = {key(row): row for row in targets}
    if len(target_map) != 693:
        fail('Authoritative Query target count mismatch')
    task_by_session = {(str(r['dataset_id']), str(r['session_id'])): r.get('task') for r in read_jsonl(SESSIONS)}
    unified: list[dict[str, Any]] = []
    coverage: list[dict[str, Any]] = []
    hashes: dict[str, str] = {}
    expected_by_dataset = Counter((r['dataset_id'] for r in targets))
    for source in method_sources():
        path = Path(source['path'])
        hashes[str(path.resolve())] = sha256(path)
        predictions = read_jsonl(path)
        aligned: dict[tuple[str, str, str], dict[str, Any]] = {}
        duplicate = hash_mismatch = 0
        for pred in predictions:
            target = target_map.get(key(pred))
            if target is None:
                fail(f'Extra/cross-target Query prediction: {path}: {key(pred)}')
            if key(pred) in aligned:
                duplicate += 1
            aligned[key(pred)] = pred
            pred_hash = str(pred.get('request_hash') or pred.get('target_contract_request_hash') or '')
            if pred_hash and pred_hash != str(target['request_hash']):
                hash_mismatch += 1
        missing = set(target_map) - set(aligned)
        if missing or duplicate or hash_mismatch or (len(predictions) != 693):
            fail(f'Coverage failure: {path}: missing={len(missing)} duplicate={duplicate} hash={hash_mismatch}')
        for dataset, expected in expected_by_dataset.items():
            actual = sum((k[0] == dataset for k in aligned))
            coverage.append({'dataset': DATASETS[dataset], 'dataset_id': dataset, 'method': source['method'], 'seed': source['seed'], 'expected_targets': expected, 'actual_targets': actual, 'missing': 0, 'extra': 0, 'duplicates': 0, 'request_hash_mismatch': 0, 'parse_failure': sum((not bool(aligned[k].get('parse_success')) for k in aligned if k[0] == dataset)), 'status': 'pass' if actual == expected else 'fail'})
        for k in sorted(target_map):
            target, pred = (target_map[k], aligned[k])
            if not bool(pred.get('parse_success')):
                fail(f"Parse failure in formal Query prediction: {source['method']} {source['seed']} {k}")
            prediction = pred.get('predicted_query')
            if prediction is None or str(prediction) == '':
                fail(f"Empty prediction: {source['method']} {source['seed']} {k}")
            unified.append({'dataset': DATASETS[k[0]], 'dataset_id': k[0], 'method': source['method'], 'seed': source['seed'], 'role': source['role'], 'session_id': k[1], 'target_id': k[2], 'turn_position': int(target['turn_position']), 'task_id': hashlib.sha256(str(task_by_session[k[0], k[1]] or '').encode('utf-8')).hexdigest()[:16] if k[0] == 'thuir_usefulness_official_v1' else '', 'task': task_by_session[k[0], k[1]] if k[0] == 'thuir_usefulness_official_v1' else '', 'reference_query': str(target['reference_query'] or ''), 'predicted_query': str(prediction)})
    return (unified, coverage, hashes)

def bertscore_run(unified: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from bert_score import BERTScorer, model2layers
    scorer = BERTScorer(model_type=str(MODEL.resolve()), lang='zh', batch_size=1, num_layers=model2layers['bert-base-chinese'], idf=False, rescale_with_baseline=False, device='cpu')
    per_target: list[dict[str, Any]] = []
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in unified:
        groups[row['dataset_id'], row['method'], str(row['seed'])].append(row)
    for group_key in sorted(groups):
        rows = sorted(groups[group_key], key=lambda r: (r['session_id'], r['turn_position'], r['target_id']))
        predictions = [r['predicted_query'] for r in rows]
        references = [r['reference_query'] for r in rows]
        precision, recall, f1 = scorer.score(predictions, references)
        for row, p, r, f in zip(rows, precision.tolist(), recall.tolist(), f1.tolist()):
            per_target.append({**{k: row[k] for k in ('dataset', 'dataset_id', 'method', 'seed', 'session_id', 'target_id', 'turn_position')}, 'bertscore_precision': float(p), 'bertscore_recall': float(r), 'bertscore_f1': float(f)})
    summaries: list[dict[str, Any]] = []
    per_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in per_target:
        per_groups[row['dataset_id'], row['method'], str(row['seed'])].append(row)
    for (dataset, method, seed), rows in sorted(per_groups.items()):
        summaries.append({'dataset': DATASETS[dataset], 'dataset_id': dataset, 'method': method, 'seed': seed, 'n': len(rows), 'bertscore_precision': float(np.mean([r['bertscore_precision'] for r in rows])), 'bertscore_recall': float(np.mean([r['bertscore_recall'] for r in rows])), 'bertscore_f1': float(np.mean([r['bertscore_f1'] for r in rows]))})
    return (per_target, summaries)

def exact_float_compare(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> dict[str, Any]:
    if len(left) != len(right):
        fail('Repeated BERTScore target count differs')
    max_error = 0.0
    mismatches = 0
    fields = ('bertscore_precision', 'bertscore_recall', 'bertscore_f1')
    identity = ('dataset_id', 'method', 'seed', 'session_id', 'target_id')
    for a, b in zip(left, right):
        if any((str(a[k]) != str(b[k]) for k in identity)):
            fail('Repeated BERTScore identity differs')
        for field in fields:
            error = abs(float(a[field]) - float(b[field]))
            max_error = max(max_error, error)
            mismatches += error != 0.0
    return {'exactly_identical': mismatches == 0, 'nonzero_fields': mismatches, 'max_absolute_difference': max_error, 'tolerance': 0.0}

def project_metrics(unified: list[dict[str, Any]], bert_summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    bert_map = {(r['dataset_id'], r['method'], str(r['seed'])): r for r in bert_summary}
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in unified:
        groups[row['dataset_id'], row['method'], str(row['seed'])].append(row)
    per_seed: list[dict[str, Any]] = []
    for group, rows in sorted(groups.items()):
        metrics = query_metrics(rows)
        bert = bert_map[group]
        per_seed.append({'dataset': DATASETS[group[0]], 'dataset_id': group[0], 'method': group[1], 'seed': group[2], 'n': len(rows), 'bleu_1': metrics['bleu_1'], 'bleu_2': metrics['bleu_2'], 'token_overlap_f1': metrics['overlap_f1'], 'bertscore_f1': bert['bertscore_f1']})
    return per_seed

def aggregate_rows(per_seed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in per_seed:
        grouped[row['dataset_id'], row['method']].append(row)
    output: list[dict[str, Any]] = []
    for (dataset, method), rows in sorted(grouped.items()):
        random = method in RANDOM_METHODS
        out: dict[str, Any] = {'dataset': DATASETS[dataset], 'dataset_id': dataset, 'method': method, 'seed_reporting': 'mean±sample_sd_across_5_frozen_seeds' if random else 'deterministic_single_run', 'n_targets_per_seed': rows[0]['n'], 'seeds': ','.join((r['seed'] for r in rows)) if random else ''}
        for metric in ('bleu_1', 'bleu_2', 'token_overlap_f1', 'bertscore_f1'):
            values = [float(r[metric]) for r in rows]
            out[metric] = float(np.mean(values))
            out[f'{metric}_std'] = float(np.std(values, ddof=1)) if random else ''
        out.update({'mauve': '', 'mauve_std': '', 'fid': '', 'fid_std': '', 'distribution_metric_status': 'not_computed_blocked_missing_official_encoder_and_runtime' if dataset == 'thuir_usefulness_official_v1' else 'not_applicable_tiangong_task_absent'})
        output.append(out)
    return output

def task_eligibility(unified: list[dict[str, Any]]) -> list[dict[str, Any]]:
    reference_rows = [r for r in unified if r['method'] == 'Q9R-en' and r['dataset_id'] == 'thuir_usefulness_official_v1']
    all_sessions = [r for r in read_jsonl(SESSIONS) if r['dataset_id'] == 'thuir_usefulness_official_v1']
    methods = {(r['method'], str(r['seed'])) for r in unified if r['dataset_id'] == 'thuir_usefulness_official_v1'}
    output: list[dict[str, Any]] = []
    for task in sorted({r['task'] for r in reference_rows}):
        ref = [r for r in reference_rows if r['task'] == task]
        sessions = {str(r['session_id']) for r in all_sessions if r.get('task') == task}
        counts = {f'{m}|{s}': sum((r['task'] == task and r['method'] == m and (str(r['seed']) == s) for r in unified)) for m, s in sorted(methods)}
        count_ok = all((n == len(ref) for n in counts.values()))
        output.append({'dataset': DATASETS['thuir_usefulness_official_v1'], 'task_id': ref[0]['task_id'], 'task': task, 'sessions': len(sessions), 'query_targets': len(ref), 'method_seed_configurations': len(methods), 'all_method_group_counts_equal': count_ok, 'minimum_sample_requirement': 'not_defined_by_official_USimAgent2.0_source', 'encoder_available': OFFICIAL_ENCODER_EXPECTED.is_dir(), 'mauve_dependency_available': package_available('mauve-text') or package_available('mauve'), 'scipy_available': package_available('scipy'), 'eligible_for_distribution_metrics': False, 'status_reason': 'blocked_missing_exact_official_360Zhinao-search_encoder_and_mauve_scipy_runtime', 'method_counts_json': json.dumps(counts, ensure_ascii=False, sort_keys=True)})
    return output

def package_available(name: str) -> bool:
    try:
        importlib.metadata.version(name)
        return True
    except importlib.metadata.PackageNotFoundError:
        return False

def metric_definition_audit(model_manifest: dict[str, Any], runtime: dict[str, Any]) -> str:
    return f"# Query指标定义与分布指标资格审计\n\n## 项目BLEU与Token Overlap\n\n- 实现：`src/evaluation/query_metrics.py`。\n- 分词：文本转小写；CJK字符逐字成token；连续Unicode字母/数字组成一个token；其他字符为边界。\n- BLEU-1：逐目标unigram clipped precision乘brevity penalty；没有额外平滑；预测token少于1或reference为空时为0；对全部目标算术平均。\n- BLEU-2：逐目标bigram clipped precision乘相同brevity penalty；没有混合BLEU-1权重、没有额外平滑；预测token少于2或reference为空时为0；对全部目标算术平均。\n- Token Overlap F1：基于token Counter多重集交集计算逐目标Precision、Recall与F1，再对目标作算术平均。\n\n## USimAgent2.0 aligned BLEU\n\n- 实现：`src/evaluation/usimagent_aligned_v1.py::usimagent2_bleu`，对应官方`simulation/evaluate_tools.py::bleu`。\n- 原始字符串直接作为字符序列，sentence BLEU权重`(0.5,0.5,0,0)`，使用method1 smoothing与brevity penalty，逐目标算术平均。\n- 它是aligned字符级BLEU-2，但与项目只使用bigram precision的`bleu_2`不同，不能合并或替换。论文查询主指标继续为项目`bleu_2`。\n\n## BERTScore\n\n- 模型：`google-bert/bert-base-chinese`，本地路径`model/bert-base-chinese`，resolved revision `{model_manifest['resolved_revision']}`。\n- 版本：bert-score `{runtime['packages']['bert-score']}`、PyTorch `{runtime['packages']['torch']}`、Transformers `{runtime['packages']['transformers']}`、huggingface-hub `{runtime['packages']['huggingface-hub']}`。\n- `model_type`为固定本地路径；`lang='zh'`；`num_layers=8`；`idf=False`；`rescale_with_baseline=False`；`batch_size=1`；`device='cpu'`。\n- 文本预处理：直接把冻结`predicted_query`和权威`reference_query`原字符串传入BERTScorer，不使用项目BLEU tokenizer，不做额外归一化。本批输入无空查询；若存在空查询则由BERTScorer原生处理，但覆盖门禁在本次正式补算中要求非空。\n- 每个方法/种子独立调用；保存逐目标P/R/F1；汇总为全部目标逐目标F1的算术平均。\n\n## THUIR任务分组\n\n- 共享任务标识来自冻结session execution plan中的原始`task`字段，不根据Query聚类、不使用session ID造类。\n- 155个会话映射到9个共享任务；399个Query目标全部唯一映射。\n- 各方法/种子在每个任务中均与reference具有相同目标数。\n\n## 官方MAUVE/FID实现及当前阻断\n\n- 官方来源：`simulation/evaluate_tools.py`与`baseline/query/simulate.py`。\n- 编码器只写为本地`model/360Zhinao-search`，源码未记录上游仓库ID、revision或文件哈希。\n- 编码：AutoTokenizer padding/truncation，`max_length=512`；AutoModel `last_hidden_state[:,0]`（CLS）；`torch.nn.functional.normalize(..., dim=-1)`进行L2归一化；官方未设置显式batch size，整任务列表一次编码；模型未显式`.eval()`，只使用`torch.no_grad()`；设备未显式移动，默认CPU；默认PyTorch模型精度。\n- MAUVE：每个task_type用reference embedding为`p_features`、prediction embedding为`q_features`，调用`compute_mauve(device_id=0,max_text_length=256)`，然后任务等权平均。由于传入features，`max_text_length`不参与文本编码。官方源码未固定MAUVE随机种子，也未定义最小任务样本数或异常策略。\n- FID：每任务分别用`np.mean`、`np.cov(rowvar=False)`估计均值/样本协方差，`scipy.linalg.sqrtm(sigma_real.dot(sigma_generated), disp=False)`求矩阵平方根；若为复数直接取实部；未定义奇异协方差、极小虚部阈值、NaN/Inf、负值或最小样本处理；最终任务等权平均。\n- 当前阻断：三个已核对位置均不存在`model/360Zhinao-search`；环境缺少MAUVE和SciPy。因模型正式来源/revision不可恢复，且官方异常/最小样本规则不完整，本轮没有替换编码器、没有计算或填造MAUVE/FID。任务级资格表保留真实分组、样本数及阻断原因。\n"

def writing_handoff(complete: list[dict[str, Any]], tasks: list[dict[str, Any]], reproducibility: dict[str, Any]) -> str:
    metric_labels = [('bleu_1', 'BLEU-1↑'), ('bleu_2', 'BLEU-2↑（主指标）'), ('token_overlap_f1', 'Token Overlap F1↑'), ('bertscore_f1', 'BERTScore-F1↑')]
    lines = ['# Query补充指标论文写作交接V2', '', '## 评价口径', '', 'BLEU-1衡量逐目标unigram精确匹配并含长度惩罚；BLEU-2衡量逐目标bigram精确匹配并含长度惩罚，是论文Query主指标；Token Overlap F1衡量分词后多重集词项重叠；BERTScore-F1使用上下文化表示衡量预测与真实查询的语义相似度。后三项中的BERTScore以及BLEU-1、Overlap F1均为补充指标。', '', '项目BLEU-2只使用项目tokenizer后的bigram precision；USimAgent2.0 aligned BLEU-2直接将字符串视为字符序列并以0.5/0.5混合1-gram和2-gram且带method1 smoothing。两者实现不同，不能混用；主表使用项目BLEU-2。', '', 'BERTScore统一使用google-bert/bert-base-chinese固定本地revision、num_layers=8、lang=zh、idf=False、rescale_with_baseline=False、batch_size=1、CPU；原始查询字符串无额外规范化，逐目标F1取算术平均。', '', '## 完整结果', '']
    for dataset in ('TianGong', 'THUIR Usefulness User Study Data'):
        lines += [f'### {dataset}', '', '| 方法 | BLEU-1↑ | BLEU-2↑（主） | Token Overlap F1↑ | BERTScore-F1↑ | MAUVE↑ | FID↓ |', '|---|---:|---:|---:|---:|---:|---:|']
        for row in [r for r in complete if r['dataset'] == dataset]:

            def val(name: str) -> str:
                if row[name] == '':
                    return '—'
                mean = f'{float(row[name]):.6f}'
                std = row.get(f'{name}_std', '')
                return mean if std == '' else f'{mean} ± {float(std):.6f}'
            lines.append(f"| {row['method']} | {val('bleu_1')} | {val('bleu_2')} | {val('token_overlap_f1')} | {val('bertscore_f1')} | {val('mauve')} | {val('fid')} |")
        lines.append('')
    lines += ['## THUIR共享任务与分布指标', '', f'THUIR的155个正式会话对应{len(tasks)}个真实共享任务，399个Query目标全部唯一映射。各任务Query目标数为：' + '、'.join((str(r['query_targets']) for r in sorted(tasks, key=lambda r: r['task_id']))) + '。完整任务描述、会话数和方法覆盖见资格表。', '', 'MAUVE与FID本应使用官方360Zhinao-search CLS向量并L2归一化，在每个共享任务内比较真实与预测查询分布，再对任务等权宏平均。但本地未保存该编码器，官方快照也没有记录可唯一恢复的模型revision；MAUVE和SciPy依赖也缺失。因此两项指标当前不满足正式计算条件，未以其他模型替代，也未填0。TianGong task为null，不具备共享任务分组，所以不计算MAUVE/FID。', '', '## 数值最优', '']
    for dataset in ('TianGong', 'THUIR Usefulness User Study Data'):
        rows = [r for r in complete if r['dataset'] == dataset]
        for field, label in metric_labels:
            best = max(rows, key=lambda r: float(r[field]))
            lines.append(f"- {dataset} {label}：{best['method']}，{float(best[field]):.6f}。")
    lines += ['', '## 写作边界', '', '新增BERTScore-F1属于补充指标；MAUVE/FID因官方编码器和规则不可恢复而未产生正式数值。不得根据补充指标的数值差异写“显著优于”；既有BLEU-2会话级Bootstrap与Holm结果不变。随机词项与流行度词项基线均保留五个冻结种子，表中报告五种子均值±样本标准差，该标准差不是Bootstrap置信区间。', '', f"BERTScore完整计算运行两遍，逐目标P/R/F1精确一致：{reproducibility['bertscore']['exactly_identical']}，最大绝对差异{reproducibility['bertscore']['max_absolute_difference']}。本任务没有调用生成式模型、推理API或live search，没有重新生成、筛选、修改或覆盖任何冻结Query预测。"]
    return '\n'.join(lines)

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    if OUTPUT.exists():
        fail(f'Output exists: {OUTPUT}')
    required = [TARGETS, SESSIONS, MODEL_MANIFEST, RUNTIME, ALIGNED_EVALUATOR, PROJECT_EVALUATOR, OFFICIAL_EVALUATOR, OFFICIAL_QUERY, *[Path(r['path']) for r in method_sources()]]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        fail(f'Missing inputs: {missing}')
    unified, coverage, before_hashes = build_unified_rows()
    tasks = task_eligibility(unified)
    if len(unified) != 13 * 693 or len(tasks) != 9 or sum((r['query_targets'] for r in tasks)) != 399:
        fail('Unified target/task inventory mismatch')
    if args.preflight_only:
        print(json.dumps({'status': 'preflight_pass', 'method_seed_configurations': 13, 'unified_rows': len(unified), 'thuir_tasks': len(tasks), 'distribution_metrics_blocked': True, 'calls': {'api': 0, 'llm': 0, 'live_search': 0, 'network': 0}}, ensure_ascii=False, indent=2))
        return 0
    run1, summary1 = bertscore_run(unified)
    run2, summary2 = bertscore_run(unified)
    reproducibility = {'bertscore': exact_float_compare(run1, run2), 'fid': {'status': 'not_computed'}, 'mauve': {'status': 'not_computed'}}
    per_seed = project_metrics(unified, summary1)
    complete = aggregate_rows(per_seed)
    after_hashes = {str(Path(p).resolve()): sha256(Path(p)) for p in before_hashes}
    if before_hashes != after_hashes:
        fail('Frozen Query prediction changed')
    usim = {(r['dataset'], r['method']): r for r in complete}
    checks = {'tiangong_recomputed': usim['TianGong', 'USimAgent2.0-six-prompt-replay']['bertscore_f1'], 'tiangong_reference': 0.6266259437515622, 'thuir_recomputed': usim['THUIR Usefulness User Study Data', 'USimAgent2.0-six-prompt-replay']['bertscore_f1'], 'thuir_reference': 0.7000017693467009}
    checks['tiangong_absolute_difference'] = abs(checks['tiangong_recomputed'] - checks['tiangong_reference'])
    checks['thuir_absolute_difference'] = abs(checks['thuir_recomputed'] - checks['thuir_reference'])
    checks['consistent_with_frozen_tolerance_1e-8'] = max(checks['tiangong_absolute_difference'], checks['thuir_absolute_difference']) <= 1e-08
    OUTPUT.mkdir(parents=True, exist_ok=False)
    write_csv(OUTPUT / 'query_target_alignment.csv', unified, list(unified[0]))
    write_csv(OUTPUT / 'coverage_audit.csv', coverage, list(coverage[0]))
    write_csv(OUTPUT / 'bertscore_per_target.csv', run1, list(run1[0]))
    write_csv(OUTPUT / 'bertscore_summary.csv', summary1, list(summary1[0]))
    write_csv(OUTPUT / 'query_metrics_per_seed.csv', per_seed, list(per_seed[0]))
    write_csv(OUTPUT / 'query_metrics_complete.csv', complete, list(complete[0]))
    write_csv(OUTPUT / 'thuir_task_group_eligibility.csv', tasks, list(tasks[0]))
    distribution_fields = ['dataset', 'method', 'seed', 'task_id', 'task', 'reference_count', 'prediction_count', 'mauve', 'fid', 'status', 'reason']
    distribution_rows = []
    for task in tasks:
        for method, seed in sorted({(r['method'], str(r['seed'])) for r in unified if r['dataset_id'] == 'thuir_usefulness_official_v1'}):
            distribution_rows.append({'dataset': task['dataset'], 'method': method, 'seed': seed, 'task_id': task['task_id'], 'task': task['task'], 'reference_count': task['query_targets'], 'prediction_count': task['query_targets'], 'mauve': '', 'fid': '', 'status': 'not_computed', 'reason': task['status_reason']})
    write_csv(OUTPUT / 'distribution_metrics_per_task.csv', distribution_rows, distribution_fields)
    dist_summary = []
    for dataset in DATASETS.values():
        for method in sorted({r['method'] for r in unified}):
            seeds = [str(r['seed']) for r in unified if r['method'] == method and r['dataset'] == dataset]
            if not seeds:
                continue
            dist_summary.append({'dataset': dataset, 'method': method, 'seeds': ','.join(sorted(set(seeds))), 'mauve_mean': '', 'mauve_std': '', 'fid_mean': '', 'fid_std': '', 'status': 'not_applicable_tiangong_task_absent' if dataset == 'TianGong' else 'not_computed_blocked_missing_official_encoder_and_runtime'})
    write_csv(OUTPUT / 'distribution_metrics_summary.csv', dist_summary, list(dist_summary[0]))
    model_manifest, runtime = (read_json(MODEL_MANIFEST), read_json(RUNTIME))
    write_text(OUTPUT / 'METRIC_DEFINITION_AUDIT.md', metric_definition_audit(model_manifest, runtime))
    write_text(OUTPUT / 'WRITING_HANDOFF_QUERY_METRICS_V2.md', writing_handoff(complete, tasks, reproducibility))
    manifest = {'schema_version': 'QUERY_METRICS_V2_BERTSCORE_MAUVE_FID_20260812', 'status': 'complete_with_distribution_metrics_blocked', 'created_at_utc': datetime.now(timezone.utc).isoformat(), 'method_seed_configurations': 13, 'query_targets': {'tiangong': 294, 'thuir': 399}, 'bertscore': {'model': model_manifest, 'parameters': {'lang': 'zh', 'num_layers': 8, 'idf': False, 'rescale_with_baseline': False, 'batch_size': 1, 'device': 'cpu', 'dtype': 'torch_float32_model_default', 'text_preprocessing': 'none_raw_frozen_strings', 'aggregation': 'arithmetic_mean_per_target_f1'}, 'versions': runtime['packages'], 'run1_records': len(run1), 'run2_records': len(run2), 'reproducibility': reproducibility['bertscore'], 'usimagent2_consistency': checks}, 'distribution_metrics': {'scope': 'THUIR_only', 'task_groups': 9, 'aggregation': 'equal_task_macro_per_official_source', 'status': 'blocked', 'reasons': ['exact local model/360Zhinao-search absent', 'model source and revision not recorded by official snapshot', 'mauve package absent', 'scipy package absent', 'official minimum-size and numerical exception policies not defined'], 'substitute_encoder_used': False}, 'prediction_hashes_before': before_hashes, 'prediction_hashes_after': after_hashes, 'prediction_hashes_unchanged': True, 'source_files': [file_record(p) for p in required], 'software': {'python': sys.version, 'numpy': np.__version__, 'platform': platform.platform()}, 'calls': {'api': 0, 'llm': 0, 'live_search': 0, 'network': 0}, 'formal_predictions_generated': 0, 'old_bleu2_significance_modified': False, 'stage': False, 'commit': False, 'push': False}
    write_json(OUTPUT / 'REPRODUCIBILITY_MANIFEST.json', manifest)
    artifacts = [p for p in OUTPUT.rglob('*') if p.is_file() and p.name != 'ARTIFACT_LEDGER.json']
    write_json(OUTPUT / 'ARTIFACT_LEDGER.json', {'status': 'complete_with_distribution_metrics_blocked', 'artifacts': [file_record(p) for p in sorted(artifacts)], 'calls': {'api': 0, 'llm': 0, 'live_search': 0, 'network': 0}})
    print(json.dumps({'status': manifest['status'], 'output': str(OUTPUT), 'unified_rows': len(unified), 'bertscore_target_scores': len(run1), 'bertscore_exact_repeat': reproducibility['bertscore']['exactly_identical'], 'usimagent2_consistency': checks, 'thuir_tasks': len(tasks), 'mauve_fid_status': 'blocked', 'calls': manifest['calls']}, ensure_ascii=False, indent=2))
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
