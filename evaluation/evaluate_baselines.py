
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from utils.portfolio.common import write_report
from utils.portfolio.common import ROOT, IMPL, read, metrics
'Re-evaluate frozen formal baselines and Qwen outputs without generation.'
import importlib.util, json, sys
from pathlib import Path
from collections import defaultdict
from utils.portfolio.common import metrics, read, ROOT, IMPL
sys.path.insert(0, str(IMPL))
from evaluation.metrics.query_metrics import query_metrics
from utils.portfolio.data import load_query_rows

def main():
    (ROOT / 'audit').mkdir(parents=True, exist_ok=True)
    result = {}
    folder = IMPL / 'baseline/click/calibration/predictions'
    for path in sorted(folder.glob('*_calibrated.jsonl')):
        rows = read(path)
        pairs = []
        for r in rows:
            pred = [i + 1 for i, p in enumerate(r['click_probabilities']) if p > r['threshold']]
            assert pred == r['predicted_clicks']
            pairs.extend(((i + 1 in r['true_clicks'], i + 1 in pred) for i in range(len(r['click_probabilities']))))
        result[path.stem] = metrics(pairs)
    folder = IMPL / 'baseline/stop'
    for path in sorted((folder / 'predictions').glob('*')):
        if not ('qge2_166' in path.name or 'fixed_query' in path.name):
            continue
        grouped = defaultdict(list)
        for r in read(path):
            grouped[r['dataset_id']].append(r)
        for ds, rows in grouped.items():
            pairs = []
            for r in rows:
                if 'fixed_query' in path.name:
                    pred = int(r['turn_position'] >= 4)
                else:
                    sat = r['cumulative_clicked_result_items'] >= 870 / 166
                    frus = r['cumulative_unclicked_result_items'] >= 3465 / 166
                    pred = sat if path.name.startswith('satisfaction') else frus if path.name.startswith('frustration') else sat or frus
                assert int(pred) == r['predicted_stop']
                pairs.append((r['true_stop'], pred))
            result[ds + '_' + path.stem] = metrics(pairs)
    for ds in ('tiangong', 'thuir'):
        path = IMPL / f'outputs/qwen38_flash_thuir_tiangong_v1/{ds}/query/predictions.jsonl'
        rows = list({r['sample_id']: r for r in read(path)}.values())
        refs = {str(r['session_id']) + '::' + str(r['turn_position']): r['current_query'] for r in load_query_rows(ds)}
        for r in rows:
            r['reference_query'] = refs[str(r['session_id']) + '::' + str(r['turn_position'])]
            r['parse_success'] = r['parsed']['parse_success']
            r['predicted_query'] = r['parsed'].get('query') or ''
        qm = query_metrics(rows)
        old = json.loads(path.with_name('metrics.json').read_text())['metrics']
        for k in ('bleu_1', 'bleu_2'):
            assert abs(qm[k] - old[k]) < 1e-12
        result[ds + '_qwen_query'] = qm
        exp = 'dual_path_or_noneed_zh_qwen_split_full_v1' if ds == 'tiangong' else 'dual_path_or_noneed_zh_qwen_tcs155_v1'
        rows = read(IMPL / f'outputs/stop_need_tracking/{exp}/{ds}/predictions_dual_noneed.jsonl')
        assert len(rows) == (449 if ds == 'tiangong' else 554)
        assert all((r['parse_success'] for r in rows))
        result[ds + '_qwen_stop'] = metrics([(r['true_stop'], r['predicted_stop']) for r in rows])
    write_report('additional_metrics.json', result)
    print(json.dumps({k: {x: v[x] for x in ('n', 'f1', 'bleu_1', 'bleu_2') if x in v} for k, v in result.items()}, indent=2))
if __name__ == '__main__':
    main()
