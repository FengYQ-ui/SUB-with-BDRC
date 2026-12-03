from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import argparse
import json
from collections import Counter
from pathlib import Path
from utils.hashing import sha256_file
from utils.io import read_json, read_jsonl, write_json, write_jsonl
from data.adapter import validate_row
from data.preparation.userstudy_qge2.rebuild import MIN_TURNS, build_from_raw, overlap_audit, stop_label_by_turn
ROOT = __import__('project_paths').ROOT
DEFAULT_SOURCE = Path('D:\\State Transition simulation\\state transition test\\data\\raw\\standard_format.json')
ALT_SOURCE = Path('D:\\State Transition simulation\\state transition test\\references\\USimAgent2.0-master\\USimAgent2.0-master\\datasets\\UserStudy\\standard_format.json')
FROZEN_CANONICAL = ROOT / 'data' / 'processed' / 'canonical_replay_adapter_userstudy_qgt3_variable_k_v1.jsonl'
FROZEN_SPLIT = ROOT / 'data' / 'splits' / 'session_split_v1.json'
ADAPTER_NAME = 'canonical_replay_adapter_userstudy_qge2_variable_k_v1'
OUT_JSONL = ROOT / 'data' / 'processed' / f'{ADAPTER_NAME}.jsonl'
OUT_SPLIT = ROOT / 'data' / 'splits' / 'session_split_userstudy_qge2_v1.json'
OUT_ANALYSIS = ROOT / 'analysis' / 'userstudy_qge2_rescreen_v1'
EXPECTED_FROZEN_SHA256 = '711d1ad16f8a149a56228065f0a324231bcb2090e6789672b79f69cb5609c579'
EXPECTED_SOURCE_SHA256 = '18007fb95802a7b92dc7e5e5bb182acde0fdace5248587615dfb234bd8242a60'

def _load_raw(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, list):
        raise ValueError(f'standard_format.json is not a list: {path}')
    return payload

def build_split(session_ids: list[str], frozen_split: dict) -> dict:
    heldout = list(frozen_split['heldout_test_session_ids'])
    heldout_set = set(heldout)
    missing_heldout = [sid for sid in heldout if sid not in set(session_ids)]
    if missing_heldout:
        raise ValueError(f'new dataset dropped frozen held-out sessions: {missing_heldout}')
    development = [sid for sid in session_ids if sid not in heldout_set]
    old_dev = list(frozen_split['development_session_ids'])
    return {'schema_version': 'SESSION_SPLIT_userstudy_qge2_v1', 'policy': 'Keep the frozen qgt3 held-out 38 sessions unchanged. All remaining kept sessions (length >= 2) go to development in original source order. This split does not replace session_split_v1.json.', 'development_role': 'stop-method development on the inclusive >=2-turn UserStudy set', 'heldout_test_role': 'unchanged frozen qgt3 held-out 38 sessions; no retuning', 'does_not_replace_session_split_v1': True, 'does_not_replace_qgt3_canonical': True, 'min_turns': MIN_TURNS, 'development_session_ids': development, 'heldout_test_session_ids': heldout, 'legacy_qgt3_development_session_ids': old_dev, 'n_development_sessions': len(development), 'n_heldout_sessions': len(heldout), 'n_new_development_sessions_beyond_qgt3_dev20': len(set(development) - set(old_dev))}

def render_report(payload: dict) -> str:
    hist = payload['raw_length_hist']
    return '\n'.join(['# UserStudy ≥2 轮重筛（不覆盖冻结 qgt3）', '', '当前冻结 UserStudy 是 `session_query_count > 3`（至少 4 轮），只有 58 会话 / 275 目标。停止学习因此看不到第 1–3 轮的真实停止。本轮追溯原始 `standard_format.json`，按用户要求改为 **轮次 ≥ 2 即可入选**，并尽量少删。', '', '## 源文件', '', f"- `{payload['source_path']}`，SHA256 `{payload['source_sha256']}`", f"- 备用副本 `{payload['alt_source_path']}`，SHA256 `{payload['alt_source_sha256']}`", f"- 两文件内容相同：{payload['sources_identical']}", '', '原始规模：31 名用户，296 会话，732 轮。轮次分布：', '', f"- 1 轮：{hist.get('1', 0)} 会话（排除）", f"- 2 轮：{hist.get('2', 0)} 会话", f"- 3 轮：{hist.get('3', 0)} 会话", f"- ≥4 轮 / 旧 qgt3：{payload['n_qgt3_sessions']} 会话", '', '## 筛选', '', '- 保留：`len(content) >= 2`', '- 仍排除：1 轮会话（无法形成继续后再停止的会话内对照）', '- SERP 仍用 variable-k：展示 4–10 条；本源数据没有 <4 或 >10 的轮次，因此 **没有因 SERP 再删会话**', '- `stop_label` 仍是日志末轮', '- 点击 0-based → 1-based，与冻结 adapter 相同', '- 查询 / 任务描述 / 标题 / 摘要内部空白压缩为单空格，与冻结 qgt3 adapter 相同；不改 URL', '', f"- 新集：{payload['n_kept_sessions']} 会话 / {payload['n_kept_turns']} 目标", f"- 相对 qgt3 增加：{payload['n_kept_sessions'] - payload['n_qgt3_sessions']} 会话 / {payload['n_kept_turns'] - 275} 目标", f"- 排除：{payload['n_excluded_sessions']} 会话，原因计数 {payload['exclusion_reason_counts']}", '', '停止标签按轮次（末轮为 1）：', '', *(f"- t={turn}：{stats['n_targets']} 目标，其中 true stop {stats['n_true_stop']}" for turn, stats in sorted(payload['stop_label_by_turn'].items(), key=lambda item: int(item[0]))), '', '## 与冻结 qgt3 的一致性', '', f"- 冻结文件未改写，SHA256 仍为 `{payload['frozen_canonical_sha256']}`", f'- `load_canonical` / `session_split_v1.json` 未改', f"- 重建的 ≥4 轮会话集合与冻结 58 会话相同：{payload['qgt3_session_set_match']}", f"- 冻结 275 行评价关键字段全部对齐（query / 1-based clicks / stop / SERP / task）：{payload['frozen_overlap_exact']}", f"- 关键字段不一致条数：{payload['n_critical_mismatches']}", f"- 冻结 `clicked_results` 标题与源点击错位的行数（新集已按实际点击纠正，不复制该错位）：{payload['clicked_result_title_mismatches']}", '', '## 新划分', '', '- 不替换 `data/splits/session_split_v1.json`', f"- 留出仍是冻结 38 会话 / {payload['n_heldout_turns']} 目标", f"- 开发改为其余全部保留会话：{payload['n_development_sessions']} 会话 / {payload['n_development_turns']} 目标", f"- 其中新增（不在旧开发 20 中）：{payload['n_new_development_sessions']} 会话", '', '默认 Query/Click/Stop 实验入口仍指向旧 qgt3 275。本文件只提供新 processed 与新 split，供后续停止学习显式切换。', '', '## 文件', '', f"- `{payload['out_jsonl']}`", f"- `{payload['out_split']}`", '']) + '\n'

def main() -> None:
    parser = argparse.ArgumentParser(description='Rescreen UserStudy from original standard_format.json, min_turns=2')
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--alt-source', type=Path, default=ALT_SOURCE)
    parser.add_argument('--frozen-canonical', type=Path, default=FROZEN_CANONICAL)
    parser.add_argument('--frozen-split', type=Path, default=FROZEN_SPLIT)
    parser.add_argument('--output-jsonl', type=Path, default=OUT_JSONL)
    parser.add_argument('--output-split', type=Path, default=OUT_SPLIT)
    parser.add_argument('--analysis-dir', type=Path, default=OUT_ANALYSIS)
    args = parser.parse_args()
    if args.output_jsonl.resolve() == args.frozen_canonical.resolve():
        raise ValueError('refusing to overwrite frozen qgt3 canonical')
    if args.output_split.resolve() == args.frozen_split.resolve():
        raise ValueError('refusing to overwrite frozen session_split_v1.json')
    source_sha = sha256_file(args.source)
    alt_sha = sha256_file(args.alt_source) if args.alt_source.is_file() else None
    frozen_sha = sha256_file(args.frozen_canonical)
    frozen_split_sha = sha256_file(args.frozen_split)
    if source_sha != EXPECTED_SOURCE_SHA256:
        raise ValueError(f'unexpected source sha256: {source_sha}')
    if frozen_sha != EXPECTED_FROZEN_SHA256:
        raise ValueError('frozen qgt3 canonical hash changed; refusing to continue')
    if alt_sha and alt_sha != source_sha:
        raise ValueError('the two standard_format.json copies are not identical')
    raw = _load_raw(args.source)
    built = build_from_raw(raw, adapter_name=ADAPTER_NAME, source_path=str(args.source), source_sha256=source_sha, min_turns=MIN_TURNS)
    frozen_rows = read_jsonl(args.frozen_canonical)
    for row in built['rows']:
        validate_row(row)
    audit = overlap_audit(built['rows'], frozen_rows)
    frozen_split = read_json(args.frozen_split)
    split = build_split(built['session_ids'], frozen_split)
    development_turns = sum((1 for row in built['rows'] if row['session_id'] in set(split['development_session_ids'])))
    heldout_turns = sum((1 for row in built['rows'] if row['session_id'] in set(split['heldout_test_session_ids'])))
    split['development_turns'] = development_turns
    split['heldout_test_turns'] = heldout_turns
    reason_counts = Counter()
    for item in built['exclusions']:
        for reason in item['reasons']:
            reason_counts[reason] += 1
    stop_by_turn = stop_label_by_turn(built['rows'])
    write_jsonl(args.output_jsonl, built['rows'])
    write_json(args.output_split, split)
    after_frozen_sha = sha256_file(args.frozen_canonical)
    after_split_sha = sha256_file(args.frozen_split)
    if after_frozen_sha != frozen_sha or after_split_sha != frozen_split_sha:
        raise ValueError('frozen qgt3 artifacts were modified')
    payload = {'status': 'complete', 'source_path': str(args.source), 'source_sha256': source_sha, 'alt_source_path': str(args.alt_source), 'alt_source_sha256': alt_sha, 'sources_identical': alt_sha == source_sha, 'raw_length_hist': built['raw_length_hist'], 'n_users': built['n_users'], 'n_raw_sessions': built['n_raw_sessions'], 'n_raw_turns': built['n_raw_turns'], 'n_kept_sessions': built['n_kept_sessions'], 'n_kept_turns': built['n_kept_turns'], 'n_excluded_sessions': len(built['exclusions']), 'exclusion_reason_counts': dict(reason_counts), 'stop_label_by_turn': stop_by_turn, 'n_qgt3_sessions': len(audit['frozen_session_ids']), 'qgt3_session_set_match': audit['qgt3_session_set_match'], 'frozen_overlap_exact': audit['n_critical_mismatches'] == 0, 'n_critical_mismatches': audit['n_critical_mismatches'], 'critical_mismatches_head': audit['critical_mismatches'][:12], 'clicked_result_title_mismatches': audit['clicked_result_title_mismatches'], 'frozen_canonical_sha256': frozen_sha, 'frozen_canonical_unchanged': after_frozen_sha == EXPECTED_FROZEN_SHA256, 'frozen_split_unchanged': after_split_sha == frozen_split_sha, 'n_development_sessions': split['n_development_sessions'], 'n_development_turns': development_turns, 'n_heldout_sessions': split['n_heldout_sessions'], 'n_heldout_turns': heldout_turns, 'n_new_development_sessions': split['n_new_development_sessions_beyond_qgt3_dev20'], 'out_jsonl': str(args.output_jsonl), 'out_split': str(args.output_split), 'does_not_replace_default_stop_method': True, 'does_not_replace_qgt3_canonical': True, 'does_not_replace_load_canonical': True}
    if audit['n_critical_mismatches'] or not audit['qgt3_session_set_match']:
        raise ValueError(f"rebuild does not reproduce frozen qgt3 overlap: {payload['critical_mismatches_head']}")
    args.analysis_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.analysis_dir / 'run_summary.json', payload)
    write_json(args.analysis_dir / 'exclusions.json', {'exclusions': built['exclusions'], 'reason_counts': dict(reason_counts)})
    write_json(args.analysis_dir / 'session_length_hist.json', built['raw_length_hist'])
    (args.analysis_dir / 'REPORT_ZH.md').write_text(render_report(payload), encoding='utf-8', newline='\n')
    (args.analysis_dir / 'COMMANDS.md').write_text('python -m unittest tests.test_userstudy_qge2_rescreen\npython -m dataset_preparation.userstudy_qge2.build\n', encoding='utf-8', newline='\n')
    print(json.dumps({k: payload[k] for k in payload if k != 'critical_mismatches_head'}, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
