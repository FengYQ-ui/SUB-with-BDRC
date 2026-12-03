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
from utils.io import append_jsonl, write_json

class RunArtifacts:

    def __init__(self, output_dir: Path, *, module: str, mode: str, config: dict[str, Any], data_path: Path, split: str, prompts: list[Path], provider: dict[str, Any] | None=None):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.started_at = datetime.now(timezone.utc)
        self.manifest = {'schema_version': 'RUN_MANIFEST_v1', 'module': module, 'mode': mode, 'split': split, 'started_at': self.started_at.isoformat(), 'config': config, 'data': {'path': str(data_path), 'sha256': sha256_file(data_path)}, 'prompts': [{'path': str(path), 'sha256': sha256_file(path)} for path in prompts], 'provider': provider or {'provider': 'offline_replay'}, 'runtime': {'python': sys.version.split()[0], 'platform': platform.platform()}, 'credentials_stored': False}
        write_json(self.output_dir / 'config_snapshot.json', config)
        write_json(self.output_dir / 'run_manifest.json', self.manifest)

    def raw(self, value: dict[str, Any]) -> None:
        append_jsonl(self.output_dir / 'raw_responses.jsonl', value)

    def prediction(self, value: dict[str, Any]) -> None:
        append_jsonl(self.output_dir / 'predictions.jsonl', value)

    def error(self, value: dict[str, Any]) -> None:
        append_jsonl(self.output_dir / 'errors.jsonl', value)

    def finish(self, *, metrics: dict[str, Any], counts: dict[str, Any]) -> None:
        finished = datetime.now(timezone.utc)
        write_json(self.output_dir / 'metrics.json', metrics)
        self.manifest.update({'finished_at': finished.isoformat(), 'duration_seconds': (finished - self.started_at).total_seconds(), 'counts': counts, 'status': 'complete'})
        write_json(self.output_dir / 'run_manifest.json', self.manifest)
