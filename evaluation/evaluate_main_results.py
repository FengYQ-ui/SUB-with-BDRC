
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from utils.portfolio.common import write_report
from utils.portfolio.common import ROOT, IMPL, read, metrics
'Join frozen predictions to frozen labels by request_id; never by row order.'
import json, sys
from collections import defaultdict
from utils.portfolio.common import ROOT, IMPL, read, metrics
sys.path.insert(0, str(IMPL))
from evaluation.metrics.query_metrics import query_metrics
BASE = IMPL / 'outputs/evaluation/tiangong155_thuir155_usimagent_aligned_v1'

def main():
    (ROOT / 'audit').mkdir(parents=True, exist_ok=True)
    targets = {r['request_id']: r for r in read(BASE / 'preflight_v2/final_target_manifest.jsonl')}
    result = {}
    jobs = [('main_query', 'query', BASE / 'formal_run_no_reuse_v2/prediction_staging/query_predictions.jsonl')]
    jobs += [('usimagent_' + m, m, BASE / f'usimagent2_core_six_prompt_replay_v1/formal_prediction_freeze_v1/evaluation_predictions/{m}_predictions.jsonl') for m in ('query', 'click', 'stop')]
    for name, module, path in jobs:
        groups = defaultdict(list)
        records = read(path)
        assert len({r['request_id'] for r in records}) == len(records)
        for r in records:
            assert r['parse_success']
            t = targets[r['request_id']]
            groups[r['dataset_id']].append((r, t))
        for ds, rows in groups.items():
            if module == 'query':
                value = query_metrics([dict(r, reference_query=t['reference_query']) for r, t in rows])
            elif module == 'click':
                value = metrics([(i + 1 in t['reference_clicks'], bool(p)) for r, t in rows for i, p in enumerate(r['predicted_click_binary_vector'])])
            else:
                value = metrics([(t['reference_stop'], r['predicted_stop']) for r, t in rows])
            result[ds + '_' + name] = value
    write_report('frozen_comparison_metrics.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
