from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from utils.hashing import sha256_file
from utils.io import append_jsonl, read_json, read_jsonl, write_json, write_jsonl

class DatasetModuleArtifacts:
    """Auditable, resumable artifact store used only by run_dataset."""

    def __init__(self, output_dir: Path, *, module: str, mode: str, split: str, config: dict[str, Any], data_path: Path, prompt_paths: list[Path], provider: dict[str, Any], resume: bool):
        self.output_dir = output_dir
        self.raw_path = output_dir / 'raw_responses.jsonl'
        self.prediction_path = output_dir / 'predictions.jsonl'
        self.error_path = output_dir / 'errors.jsonl'
        self.manifest_path = output_dir / 'run_manifest.json'
        artifact_files = [self.raw_path, self.prediction_path, self.error_path, self.manifest_path]
        if any((path.exists() for path in artifact_files)) and (not resume):
            raise FileExistsError(f'Run artifacts already exist in {output_dir}; pass --resume or choose a new --output-dir')
        output_dir.mkdir(parents=True, exist_ok=True)
        if not self.raw_path.exists():
            write_jsonl(self.raw_path, [])
        if not self.error_path.exists():
            write_jsonl(self.error_path, [])
        now = datetime.now(timezone.utc)
        if resume and self.manifest_path.exists():
            manifest = read_json(self.manifest_path)
            if manifest.get('module') != module or manifest.get('mode') != mode:
                raise ValueError(f'Resume manifest mismatch in {output_dir}')
            if manifest.get('split') != split:
                raise ValueError(f'Resume split mismatch in {output_dir}')
            if manifest.get('data', {}).get('sha256') != sha256_file(data_path):
                raise ValueError(f'Resume data hash mismatch in {output_dir}')
            expected_prompts = [{'path': str(path), 'sha256': sha256_file(path)} for path in prompt_paths]
            if manifest.get('prompts') != expected_prompts:
                raise ValueError(f'Resume prompt hash mismatch in {output_dir}')
            if manifest.get('config') != config:
                raise ValueError(f'Resume module config mismatch in {output_dir}')
            if manifest.get('provider') != provider:
                raise ValueError(f'Resume provider/model mismatch in {output_dir}')
            manifest['status'] = 'running'
            manifest['resumed_at'] = now.isoformat()
            manifest['resume_count'] = int(manifest.get('resume_count') or 0) + 1
            self.manifest = manifest
        else:
            self.manifest = {'schema_version': 'DATASET_MODULE_RUN_v1', 'module': module, 'mode': mode, 'split': split, 'started_at': now.isoformat(), 'status': 'running', 'resume_count': 0, 'config': config, 'data': {'path': str(data_path), 'sha256': sha256_file(data_path)}, 'prompts': [{'path': str(path), 'sha256': sha256_file(path)} for path in prompt_paths], 'provider': provider, 'runtime': {'python': sys.version.split()[0], 'platform': platform.platform()}, 'credentials_stored': False}
        write_json(output_dir / 'config_snapshot.json', config)
        write_json(self.manifest_path, self.manifest)

    def latest_raw(self) -> dict[str, dict[str, Any]]:
        latest: dict[str, dict[str, Any]] = {}
        if self.raw_path.exists():
            for record in read_jsonl(self.raw_path):
                latest[str(record['sample_id'])] = record
        return latest

    def raw(self, value: dict[str, Any]) -> None:
        append_jsonl(self.raw_path, value)

    def error(self, value: dict[str, Any]) -> None:
        append_jsonl(self.error_path, value)

    def predictions(self, values: list[dict[str, Any]]) -> None:
        write_jsonl(self.prediction_path, values)

    def finish(self, *, metrics: dict[str, Any], counts: dict[str, Any], threshold: dict[str, Any] | None=None) -> None:
        finished = datetime.now(timezone.utc)
        started = datetime.fromisoformat(self.manifest['started_at'])
        write_json(self.output_dir / 'metrics.json', metrics)
        self.manifest.update({'finished_at': finished.isoformat(), 'duration_seconds': (finished - started).total_seconds(), 'counts': counts, 'status': 'complete'})
        if threshold is not None:
            self.manifest['threshold'] = threshold
        write_json(self.manifest_path, self.manifest)

    def fail(self, exc: BaseException) -> None:
        finished = datetime.now(timezone.utc)
        started = datetime.fromisoformat(self.manifest['started_at'])
        self.manifest.update({'finished_at': finished.isoformat(), 'duration_seconds': (finished - started).total_seconds(), 'status': 'failed', 'error': {'type': type(exc).__name__, 'message': str(exc)[:1000]}})
        write_json(self.manifest_path, self.manifest)
