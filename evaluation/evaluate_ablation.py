
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from utils.portfolio.common import write_report
from utils.portfolio.common import ROOT, IMPL, read, metrics
'Offline verification only. Never imports API runners or accesses original project.'
import ast, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(IMPL))
from simulation.click.position_rule import decision_score

def main():
    (ROOT / 'audit').mkdir(parents=True, exist_ok=True)
    report = {'api_called': False, 'validation_level': 'existing predictions and deterministic decision recomputation', 'results': {}}
    for item in json.loads((ROOT / 'SOURCE_MANIFEST.json').read_text(encoding='utf-8')):
        assert hashlib.sha256((ROOT / item['path']).read_bytes()).hexdigest() == item['sha256'], item['path']
    report['source_hashes'] = 'PASS'
    for p in IMPL.rglob('*.py'):
        ast.parse(p.read_text(encoding='utf-8-sig'), filename=str(p))
    report['syntax'] = 'PASS'
    for ds, gamma, tau, expected_click, expected_stop in [('tiangong', 2.0, 0.6027754226637803, 0.3296, 0.5594), ('thuir', 1.25, 0.4671320486001369, 0.4615, 0.4798)]:
        rows = read(IMPL / f'analysis/wpr_{ds}_frozen_evaluation_v1/predictions/WP.jsonl')
        for variant in ['WP', 'W', 'P']:
            pairs = []
            for row in rows:
                assert row['parse_success']
                for r in row['per_result']:
                    rank = r['display_position']
                    if variant == 'WP':
                        pred = decision_score(r['opening_score'], rank, method='WP', gamma=gamma) > tau
                    elif variant == 'W':
                        pred = r['opening_score'] > {'tiangong': 2.5, 'thuir': 2.1}[ds]
                    else:
                        pred = rank <= 2
                    pairs.append((r['rank'] in row['true_clicks'], pred))
            m = metrics(pairs)
            report['results'][ds + '_click_' + variant] = m
            if variant == 'WP':
                assert round(m['f1'], 4) == expected_click
        rows = read(IMPL / f'outputs/stop_need_tracking/dual_path_or_{ds}155_v1/predictions_dual_noneed.jsonl')
        assert len(rows) == (449 if ds == 'tiangong' else 554)
        assert len({r['target_id'] for r in rows}) == len(rows)
        for variant in ['OR', 'info', 'low']:
            pairs = []
            for r in rows:
                assert r['parse_success']
                info = r['information_based_stop'] == 'likely'
                low = r['low_return_based_stop'] == 'likely'
                pred = info or low if variant == 'OR' else info if variant == 'info' else low
                if variant == 'OR':
                    assert pred == bool(r['predicted_stop'])
                pairs.append((r['true_stop'], pred))
            m = metrics(pairs)
            m['actual_models'] = sorted({r.get('generation_model', 'unknown') for r in rows})
            report['results'][ds + '_stop_' + variant] = m
            if variant == 'OR':
                assert round(m['f1'], 4) == expected_stop
    write_report('verification.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
