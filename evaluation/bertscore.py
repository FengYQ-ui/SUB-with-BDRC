
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Offline paper BERTScore from an explicitly supplied aligned CSV and local model."""
import argparse, csv, json, os
from collections import defaultdict
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--aligned-csv', type=Path, required=True)
    p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not args.model_dir.is_dir():
        raise FileNotFoundError(args.model_dir)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    torch.set_num_threads(4)
    from bert_score import BERTScorer
    scorer = BERTScorer(model_type=str(args.model_dir.resolve()), lang='zh', num_layers=8, idf=False, rescale_with_baseline=False, batch_size=1, device='cpu')
    groups = defaultdict(list)
    with args.aligned_csv.open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            groups[r['dataset_id'], r['method'], r.get('seed', '')].append(r)
    out = {}
    for key, rows in groups.items():
        _, _, scores = scorer.score([r['predicted_query'] for r in rows], [r['reference_query'] for r in rows], batch_size=1)
        out['|'.join(key)] = {'n': len(rows), 'bertscore_f1': sum((float(x) for x in scores)) / len(rows)}
        print('|'.join(key), out['|'.join(key)], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'network': False, 'model': str(args.model_dir), 'layers': 8, 'idf': False, 'rescale': False, 'results': out}, ensure_ascii=False, indent=2), encoding='utf-8')
if __name__ == '__main__':
    main()
