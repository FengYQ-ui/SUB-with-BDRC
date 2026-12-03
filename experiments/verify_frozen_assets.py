from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from utils.hashing import sha256_file
from utils.paths import project_path
EXPECTED = {'data/processed/canonical_replay_adapter_userstudy_qgt3_variable_k_v1.jsonl': '711d1ad16f8a149a56228065f0a324231bcb2090e6789672b79f69cb5609c579', 'prompts/query/query_syntax_only_en_v1.txt': '699d9aec3e453ba38a31c1f38f28e68b29f8a467689da3fdacb1e2dbf5b605bf', 'prompts/click/click_stage1_semantic_candidate_generator_en_v2.txt': '5d821d4947f6e91dae878996bb88cf45189ca3ab3891ee40f35531b062ab077d', 'prompts/click/click_stage1_schema_v2.json': '295d5d5a025c61d34221d84eef250f4f6a0ca4e0d69b4f88d065dd1aab6c3403', 'prompts/click/click_C25_candidate_click_propensity_threshold_v1_stage2_en_v2.txt': '70048462efd4f1648f405598a51caf8c948f1ce6e0f6eff8fb1852688b09fa15', 'prompts/click/click_C25_stage2_schema_v1.json': '644446c6426ce3cf0b4ee5db4b63dfb0d6300f69e013e418383c5981fe70d73f', 'prompt/stop/internal_dependencies/stop_s2d_late_guard_with_early_guard_v2.txt': 'b1130b6588ed8c709496788bd4b5caf7b4420819619a50cf0c3ecc75c6aa0ccf', 'prompt/stop/internal_dependencies/stop_s2d_no_progress_g2_ablation_en_v1.txt': 'df2cd42fe17d0ee1a0be7cb846957a3f395e74fecf2f3ebd288c3ea250abeadc', 'prompt/stop/internal_dependencies/click_c14_auxiliary_en_v1.txt': '7d7585f7571a97a9e36b3a7c285649fcde97babf766f66befa5eae419fec07d7', 'outputs/frozen_reference/query/syntax_only_and_progress_outputs_v1.jsonl': '72aaf692a286b602707d1dbfb6a4ad112a1426dffad23a5497da1eaa810b543d', 'outputs/frozen_reference/click/full275_outputs_v1.jsonl': 'dd9cfff87e49a433f7aeadec0730decfc4c1029e84046299521b3612549aceb0', 'outputs/frozen_reference/click/full275_metrics_v1.json': 'f8b2e4594fe8e6444005a722d3ca8160a6ed62984681b86952d711b8c8ed3771', 'outputs/frozen_reference/stop/s4_predictions_v1.jsonl': '2eb03e2efa6c2b8add9466ff801fbb89850da262f230ae202ec451fdb0add15d', 'outputs/frozen_reference/stop/s4_summary_v1.json': '0a03c34e8f9b81f3bf32317dd35a35ff97ff28b69f37b128ac3213f5fdf4e5f0', 'outputs/frozen_reference/stop/s4_internal_dependency_outputs_v1.jsonl': '50a2005ec55bc30ce953ce9a07a09ecd5b1b1f8710a25fd1e7aabc2b2b73fd88'}

def main() -> None:
    failures = []
    for relative, expected in EXPECTED.items():
        actual = sha256_file(project_path(relative))
        ok = actual == expected
        print(f"{('OK' if ok else 'FAIL')} {relative} {actual}")
        if not ok:
            failures.append({'path': relative, 'expected': expected, 'actual': actual})
    if failures:
        raise SystemExit(f'Frozen asset verification failed: {failures}')
    print(f'verified assets: {len(EXPECTED)}')
if __name__ == '__main__':
    main()
