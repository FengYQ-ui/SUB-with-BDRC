
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Shared paths, JSONL loading, binary evaluation and report output."""
import json
import sys
from pathlib import Path
ROOT = __import__('project_paths').ROOT
IMPL = __import__('project_paths').ROOT
if str(IMPL) not in sys.path:
    sys.path.insert(0, str(IMPL))

def read(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]

def metrics(pairs):
    tp = fp = fn = tn = 0
    for y, p in pairs:
        tp += bool(y and p)
        fp += bool(not y and p)
        fn += bool(y and (not p))
        tn += bool(not y and (not p))
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, n=tp + fp + fn + tn, accuracy=(tp + tn) / (tp + fp + fn + tn), precision=tp / (tp + fp) if tp + fp else 0, recall=tp / (tp + fn) if tp + fn else 0, f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)

def write_report(name, report):
    path = ROOT / 'audit' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
