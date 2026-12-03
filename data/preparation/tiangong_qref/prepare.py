from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from data.preparation.tiangong_qref.adapter import PreparationResult, prepare_tiangong_records
from data.preparation.tiangong_qref.validators import validate_excluded_turns, validate_fixed_ids, validate_paired_versions
OUTPUT_NAMES = {'canonical': 'processed/tiangong_qref_canonical_all_results_v1.jsonl', 'experiment': 'processed/tiangong_qref_experiment_4to10_v1.jsonl', 'excluded': 'audit/excluded_turns_v1.jsonl', 'statistics': 'audit/statistics_v1.json', 'report': 'audit/processing_report_v1.md', 'fixed_ids': 'splits/fixed_external_evaluation_ids_v1.json', 'manifest': 'manifests/processing_manifest_v1.json'}

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2) + '\n'

def _jsonl_text(rows: list[dict[str, Any]]) -> str:
    return ''.join((json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n' for row in rows))

def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp')
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8', newline='\n') as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

def _load_config(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        config = json.load(handle)
    if config.get('schema_version') != 'TIANGONG_QREF_PREPARATION_CONFIG_v1':
        raise ValueError(f'Unsupported TianGong preparation config: {path}')
    return config

def _paths(output_root: Path) -> dict[str, Path]:
    return {name: output_root / relative for name, relative in OUTPUT_NAMES.items()}

def _ensure_new_version_targets(paths: dict[str, Path]) -> None:
    existing = [path for path in paths.values() if path.exists()]
    if existing:
        formatted = '\n'.join((f'- {path}' for path in existing))
        raise FileExistsError(f'Versioned TianGong outputs already exist and will not be overwritten:\n{formatted}')

def _file_entry(path: Path, output_root: Path, *, records: int | None) -> dict[str, Any]:
    entry: dict[str, Any] = {'path': path.relative_to(output_root).as_posix(), 'sha256': sha256_file(path), 'bytes': path.stat().st_size}
    if records is not None:
        entry['records'] = records
    return entry

def _single_keyset(structure: dict[str, Any], field: str) -> str:
    values = structure.get(field) or {}
    if not values:
        return 'none observed'
    return '; '.join((f'{key} ({count})' for key, count in values.items()))

def _report(*, result: PreparationResult, source_name: str, source_bytes: int, source_sha256: str, output_entries: dict[str, dict[str, Any]]) -> str:
    stats = result.statistics
    before = stats['before_processing']
    clean = stats['turn_cleaning']
    filtering = stats['session_filtering']
    final = stats['final_dataset']
    eligibility = stats['eligibility']
    clicks = stats['clicks']
    history = stats['history_and_stop']
    duplicate = stats['duplicates_and_conflicts']
    exclusions = stats['exclusions']
    structure = stats['source_structure']
    canonical_length = final['canonical_all_results']['serp_length']
    experiment_length = final['experiment_4to10']['serp_length']
    reason_lines = '\n'.join((f'| `{reason}` | {count} |' for reason, count in exclusions['reason_counts'].items()))
    if not reason_lines:
        reason_lines = '| none | 0 |'
    output_lines = '\n'.join((f"| `{entry['path']}` | `{entry['sha256']}` | {entry['bytes']} |" for entry in output_entries.values()))
    return f"# TianGong QRef Processing Report v1\n\n## Scope and safety\n\n- Source file name: `{source_name}`\n- Source size: {source_bytes} bytes\n- Source SHA-256 before and after processing: `{source_sha256}`\n- Source access: read-only; it was not moved, renamed, deleted, or overwritten.\n- Evaluation protocol: stored-SERP replay.\n- Real API calls: **No**.\n- Live search, generated-query retrieval, autonomous rollout: **disabled**.\n- Existing UserStudy frozen assets and core Query/Click/Stop code: **not modified**.\n\n## Observed source structure\n\n- Top level: `{structure['top_level_type']}`, one object per session.\n- Session key sets: {_single_keyset(structure, 'session_keyset_counts')}\n- Turn container: `{structure['turn_container_field']}`.\n- Turn key sets: {_single_keyset(structure, 'turn_keyset_counts')}\n- SERP container: `{structure['serp_container_field']}`; the observed source\n  uses one SERP object for a normal turn.\n- SERP key sets: {_single_keyset(structure, 'serp_keyset_counts')}\n- Displayed result field: `{structure['displayed_results_field']}`.\n- Result shapes: {_single_keyset(structure, 'result_item_shape_counts')}\n- Click field: `{structure['clicked_results_field']}`.\n- Click key sets: {_single_keyset(structure, 'click_keyset_counts')}\n- Reliable order: `start_timestamp`, with `query_id` as deterministic\n  tie-breaker. File position is retained only as audit metadata.\n\nThe source result records contain URL and title but no snippet field. The\nsource does not provide a session task. Raw click `id` values are not treated\nas ranks because record-level inspection shows they are not consistently\none-based or zero-based positions; clicks are mapped only by exact,\nunambiguous URL/title evidence.\n\n## Operational definitions\n\nA valid displayed result is a real item from the current stored `results`\nlist with a non-empty URL and non-empty title. Missing snippets remain\n`null` with `snippet_provenance=not_provided_by_dataset`. Duplicate displayed\nURLs or titles are retained and counted; no result is invented or deduplicated.\n\nA valid search turn has a non-empty `session_id`, both reliable ordering\nfields, a non-empty real `query_string`, exactly one usable stored SERP, and\nat least four valid displayed results after result cleaning. Turn validity is\ndecided before session validity. A session is retained only after it has at\nleast two such turns.\n\nThe canonical version retains every valid displayed result. The experiment\nversion keeps deterministic original-rank top 10. `original_result_rank` is\npreserved and output `result_rank` is continuous one-based. Any mapped click\noutside top 10 makes Click evaluation ineligible; it is never converted into\nan unclicked label.\n\n`task` is always `null`, `task_available=false`, and task provenance is\n`not_provided_by_dataset`. Query evaluation begins at filtered\n`turn_position >= 2`. `stop_label=1` means only `observed_session_end` and is\nassigned only to the original reliable endpoint. If that endpoint is removed,\nthe prior retained turn is not relabeled and the session is Stop-ineligible.\n\n## Counts before and after processing\n\n| Measure | Count |\n|---|---:|\n| Raw sessions | {before['sessions']} |\n| Raw turns | {before['turns']} |\n| Raw displayed results | {before['displayed_results']} |\n| Results removed for invalid fields | {clean['excluded_invalid_results']} |\n| Clean valid displayed results over all source turns | {clean['cleaned_valid_displayed_results']} |\n| Turns with fewer than 4 valid results | {clean['turns_excluded_for_fewer_than_4_valid_results']} |\n| Valid turns before session filtering | {clean['valid_turns_before_session_filter']} |\n| Sessions excluded after turn filtering for fewer than 2 valid turns | {filtering['sessions_excluded_for_fewer_than_2_valid_turns']} |\n| Valid turns removed by the session filter | {filtering['valid_turns_removed_by_session_filter']} |\n| Final sessions | {final['sessions']} |\n| Final turns | {final['turns']} |\n| Canonical displayed results | {final['canonical_all_results']['results']} |\n| Experiment displayed results | {final['experiment_4to10']['results']} |\n| Results removed only by deterministic top-10 | {final['experiment_4to10']['results_removed_by_top10']} |\n\nRaw session length: min={before['session_length']['minimum']},\nmax={before['session_length']['maximum']},\nmean={before['session_length']['mean']},\nmedian={before['session_length']['median']}.\n\nFinal session length: min={final['session_length']['minimum']},\nmax={final['session_length']['maximum']},\nmean={final['session_length']['mean']},\nmedian={final['session_length']['median']}.\n\nCleaned canonical SERP length: min={canonical_length['minimum']},\nmax={canonical_length['maximum']}, mean={canonical_length['mean']},\nmedian={canonical_length['median']}; 4-10 turns={canonical_length['turns_4_to_10']},\nover-10 turns={canonical_length['turns_over_10']}.\n\nExperiment SERP length: min={experiment_length['minimum']},\nmax={experiment_length['maximum']}, mean={experiment_length['mean']},\nmedian={experiment_length['median']}.\n\n## Evaluation eligibility and clicks\n\n| Module | Eligible turns |\n|---|---:|\n| Query | {eligibility['query']} |\n| Click | {eligibility['click']} |\n| Stop | {eligibility['stop']} |\n\n- Eligible clicked turns: {clicks['eligible_positive_turns']}\n- Eligible no-click turns: {clicks['eligible_no_click_turns']}\n- Eligible positive result labels: {clicks['eligible_positive_result_labels']}\n- Eligible negative displayed-result labels: {clicks['eligible_negative_result_labels']}\n- Turns with unmappable raw clicks: {clicks['turns_with_unmappable_clicks']}\n- Unmappable click events: {clicks['unmappable_click_events']}\n- Turns with valid mapped clicks outside top 10:\n  {clicks['clicked_outside_top10_turns']}\n- Affected sessions: {clicks['clicked_outside_top10_sessions']}\n- Affected click events: {clicks['clicked_outside_top10_events']}\n\n## History, endpoints, duplicates, and conflicts\n\n- History-gap turns: {history['history_gap_turns']}\n- Sessions containing a history gap: {history['history_gap_sessions']}\n- Final sessions whose original endpoint was filtered:\n  {history['original_endpoint_not_retained_sessions']}\n- Duplicate session-ID conflicts: {duplicate['duplicate_session_id_conflicts']}\n- Duplicate turn-ID values within sessions: {duplicate['duplicate_turn_id_values']}\n- Sessions with timestamp ties: {duplicate['sessions_with_timestamp_ties']}\n- Retained duplicate-URL turns: {duplicate['turns_with_duplicate_urls_retained']}\n- Retained extra duplicate-URL result occurrences:\n  {duplicate['duplicate_url_extra_results_retained']}\n- Retained duplicate-title turns:\n  {duplicate['turns_with_duplicate_titles_retained']}\n- Retained extra duplicate-title result occurrences:\n  {duplicate['duplicate_title_extra_results_retained']}\n\n## Excluded turn records\n\n| Reason | Count |\n|---|---:|\n{reason_lines}\n\nReason counts are multi-label counts. Each excluded record also contains its\nprimary reason, full fixed-enumeration reason list, original turn identity and\nposition, raw SERP count, and cleaned valid SERP count.\n\n## Integrity\n\n| Output | SHA-256 | Bytes |\n|---|---|---:|\n{output_lines}\n\nThe processing manifest hashes this report and the other outputs. A manifest\ncannot embed its own final digest without a circular self-reference; its\nSHA-256 is reported by the command and can be recomputed independently.\n\n## Validation performed by the processor\n\n- Paired canonical/experiment dataset validation: passed.\n- Every final session has at least two valid turns: passed.\n- Every experiment SERP has 4-10 results: passed.\n- Result ranks are continuous and one-based: passed.\n- Click mapping and outside-top-10 safeguards: passed.\n- Visible history contains only prior retained turns and no label/future keys:\n  passed.\n- Stop endpoint, task-null, fixed-ID, and exclusion-enumeration checks: passed.\n\nFull unit and UserStudy frozen replay regression tests are executed separately\nfrom this no-network preparation command.\n"

def run_preparation(*, input_path: Path, output_root: Path, config_path: Path) -> dict[str, Any]:
    input_path = input_path.resolve()
    output_root = output_root.resolve()
    config_path = config_path.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f'Input JSON does not exist: {input_path}')
    paths = _paths(output_root)
    if any((input_path == path.resolve() for path in paths.values())):
        raise ValueError('Input path must not be an output path')
    _ensure_new_version_targets(paths)
    config = _load_config(config_path)
    cleaning = config['cleaning']
    source_sha256_before = sha256_file(input_path)
    source_bytes = input_path.stat().st_size
    with input_path.open('r', encoding='utf-8') as handle:
        source = json.load(handle)
    result = prepare_tiangong_records(source, min_valid_results=int(cleaning['min_valid_results_per_turn']), max_experiment_results=int(cleaning['max_experiment_results_per_turn']), min_valid_turns=int(cleaning['min_valid_turns_per_session']))
    validate_paired_versions(result.canonical_rows, result.experiment_rows)
    validate_excluded_turns(result.excluded_turns)
    validate_fixed_ids(result.fixed_ids, result.experiment_rows)
    source_sha256_after = sha256_file(input_path)
    if source_sha256_after != source_sha256_before:
        raise RuntimeError('Source file changed during read-only processing')
    _atomic_write_text(paths['canonical'], _jsonl_text(result.canonical_rows))
    _atomic_write_text(paths['experiment'], _jsonl_text(result.experiment_rows))
    _atomic_write_text(paths['excluded'], _jsonl_text(result.excluded_turns))
    result.fixed_ids['source_sha256'] = source_sha256_before
    _atomic_write_text(paths['fixed_ids'], _json_text(result.fixed_ids))
    preliminary_entries = {'canonical': _file_entry(paths['canonical'], output_root, records=len(result.canonical_rows)), 'experiment': _file_entry(paths['experiment'], output_root, records=len(result.experiment_rows)), 'excluded': _file_entry(paths['excluded'], output_root, records=len(result.excluded_turns)), 'fixed_ids': _file_entry(paths['fixed_ids'], output_root, records=None)}
    result.statistics['integrity'] = {'input': {'file_name': input_path.name, 'bytes': source_bytes, 'sha256_before': source_sha256_before, 'sha256_after': source_sha256_after, 'unchanged': True, 'path_policy': 'runtime_cli_argument_not_persisted'}, 'outputs_available_before_statistics': preliminary_entries}
    _atomic_write_text(paths['statistics'], _json_text(result.statistics))
    report_entries = {**preliminary_entries, 'statistics': _file_entry(paths['statistics'], output_root, records=None)}
    report_text = _report(result=result, source_name=input_path.name, source_bytes=source_bytes, source_sha256=source_sha256_before, output_entries=report_entries)
    _atomic_write_text(paths['report'], report_text)
    manifest_entries = {**report_entries, 'report': _file_entry(paths['report'], output_root, records=None)}
    package_root = Path(__file__).resolve().parent
    code_files = [package_root / '__init__.py', package_root / 'adapter.py', package_root / 'validators.py', package_root / 'prepare.py', package_root / 'config.yaml', package_root / 'README.md']
    manifest = {'schema_version': 'TIANGONG_QREF_PROCESSING_MANIFEST_v1', 'status': 'complete', 'created_at_utc': datetime.now(timezone.utc).isoformat(), 'dataset_id': 'tiangong_qref', 'source': {'file_name': input_path.name, 'bytes': source_bytes, 'sha256_before': source_sha256_before, 'sha256_after': source_sha256_after, 'unchanged': True, 'absolute_path_persisted': False}, 'configuration': {'snapshot': config, 'sha256': sha256_file(config_path)}, 'implementation': {path.name: {'sha256': sha256_file(path), 'bytes': path.stat().st_size} for path in code_files}, 'outputs': manifest_entries, 'validation': {'paired_versions': 'passed', 'excluded_turn_records': 'passed', 'fixed_external_ids': 'passed', 'source_unchanged': 'passed'}, 'runtime': {'python': sys.version.split()[0], 'platform': platform.platform()}, 'evaluation_protocol': 'stored_serp_replay', 'network': {'api_calls': 0, 'live_search_calls': 0, 'credentials_read': False, 'credentials_stored': False}, 'boundaries': {'generated_query_retrieval': False, 'predicted_click_written_to_future_history': False, 'predicted_stop_truncates_session': False, 'autonomous_rollout': False}, 'self_hash_policy': 'manifest SHA-256 is emitted after writing and is not embedded to avoid circular self-reference'}
    _atomic_write_text(paths['manifest'], _json_text(manifest))
    manifest_entry = _file_entry(paths['manifest'], output_root, records=None)
    return {'source_sha256': source_sha256_before, 'source_unchanged': True, 'statistics': result.statistics, 'outputs': {**manifest_entries, 'manifest': manifest_entry}, 'api_called': False}

def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Audit, clean, adapt, validate, and freeze TianGong QRef data without any API calls')
    parser.add_argument('--input', type=Path, required=True, help='Source tiangong-qref-new.json path (read-only)')
    parser.add_argument('--output-root', type=Path, required=True, help='Dedicated TianGong artifact root')
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('config.yaml'), help='JSON-compatible YAML preparation configuration')
    return parser

def main() -> None:
    args = _parser().parse_args()
    summary = run_preparation(input_path=args.input, output_root=args.output_root, config_path=args.config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
