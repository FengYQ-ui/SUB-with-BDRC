from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import unicodedata
from collections import Counter
from typing import Any

def is_cjk(char: str) -> bool:
    code = ord(char)
    return 13312 <= code <= 19903 or 19968 <= code <= 40959 or 63744 <= code <= 64255 or (131072 <= code <= 173791) or (173824 <= code <= 177983) or (177984 <= code <= 178207) or (178208 <= code <= 183983)

def unicode_tokens(text: Any) -> list[str]:
    if text is None:
        return []
    tokens: list[str] = []
    buffer: list[str] = []
    for char in str(text).lower():
        if is_cjk(char):
            if buffer:
                tokens.append(''.join(buffer))
                buffer = []
            tokens.append(char)
        elif unicodedata.category(char).startswith(('L', 'N')):
            buffer.append(char)
        elif buffer:
            tokens.append(''.join(buffer))
            buffer = []
    if buffer:
        tokens.append(''.join(buffer))
    return tokens

def safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0

def token_overlap(prediction: Any, reference: Any) -> dict[str, float]:
    pred, ref = (Counter(unicode_tokens(prediction)), Counter(unicode_tokens(reference)))
    overlap = sum((pred & ref).values())
    precision = safe_div(overlap, sum(pred.values()))
    recall = safe_div(overlap, sum(ref.values()))
    return {'overlap_precision': precision, 'overlap_recall': recall, 'overlap_f1': safe_div(2 * precision * recall, precision + recall)}

def bleu_n(prediction: Any, reference: Any, n: int) -> float:
    pred, ref = (unicode_tokens(prediction), unicode_tokens(reference))
    if len(pred) < n or not ref:
        return 0.0
    pred_counts = Counter((tuple(pred[i:i + n]) for i in range(len(pred) - n + 1)))
    ref_counts = Counter((tuple(ref[i:i + n]) for i in range(len(ref) - n + 1)))
    precision = safe_div(sum((pred_counts & ref_counts).values()), sum(pred_counts.values()))
    brevity = 1.0 if len(pred) > len(ref) else pow(2.718281828, 1 - safe_div(len(ref), len(pred)))
    return precision * brevity

def query_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for record in records:
        pred, ref = (record.get('predicted_query'), record.get('reference_query'))
        pred_tokens, ref_tokens = (set(unicode_tokens(pred)), set(unicode_tokens(ref)))
        union = pred_tokens | ref_tokens
        items.append({**token_overlap(pred, ref), 'bleu_1': bleu_n(pred, ref, 1), 'bleu_2': bleu_n(pred, ref, 2), 'wrong': safe_div(len(pred_tokens & ref_tokens), len(union)) < 0.2 if pred_tokens and ref_tokens else pred_tokens != ref_tokens, 'length': len(unicode_tokens(pred)), 'parse': bool(record.get('parse_success')), 'exact': str(pred or '').strip().lower() == str(ref or '').strip().lower(), 'normalized': ' '.join(unicode_tokens(pred)) == ' '.join(unicode_tokens(ref))})
    den = len(items) or 1
    return {'n': len(items), 'overlap_precision': sum((x['overlap_precision'] for x in items)) / den, 'overlap_recall': sum((x['overlap_recall'] for x in items)) / den, 'overlap_f1': sum((x['overlap_f1'] for x in items)) / den, 'bleu_1': sum((x['bleu_1'] for x in items)) / den, 'bleu_2': sum((x['bleu_2'] for x in items)) / den, 'wrong_aspect_rate': sum((x['wrong'] for x in items)) / den, 'average_query_length': sum((x['length'] for x in items)) / den, 'parse_success_rate': sum((x['parse'] for x in items)) / den, 'exact_match_rate': sum((x['exact'] for x in items)) / den, 'normalized_exact_match_rate': sum((x['normalized'] for x in items)) / den}
