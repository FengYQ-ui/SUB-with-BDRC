from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
from pathlib import Path
from typing import Any
from utils.api_client import OpenAICompatibleClient, ProviderConfig
from utils.hashing import sha256_text
from utils.io import read_jsonl
from utils.run_artifacts import RunArtifacts
from data.adapter import sample_id
from evaluation.metrics.query_metrics import query_metrics
from simulation.query.response_parser import parse_syntax_only_query
from simulation.query.prompt_builder import render_prompt

def run_query(rows: list[dict[str, Any]], *, mode: str, split_name: str, prompt_path: Path, output_dir: Path, data_path: Path, reference_path: Path | None=None, max_tokens: int=700) -> dict[str, Any]:
    provider = ProviderConfig.from_environment() if mode == 'api' else None
    client = OpenAICompatibleClient(provider) if provider else None
    artifacts = RunArtifacts(output_dir, module='query', mode=mode, config={'method': 'syntax_only_query', 'max_tokens': max_tokens}, data_path=data_path, split=split_name, prompts=[prompt_path], provider=provider.public_metadata() if provider else None)
    references = {}
    if mode == 'replay':
        if reference_path is None:
            raise ValueError('reference_path is required for replay')
        references = {str(item['sample_id']): item for item in read_jsonl(reference_path) if item.get('pipeline') == 'syntax_only_query'}
    metric_records: list[dict[str, Any]] = []
    failures = 0
    for row in rows:
        sid = sample_id(row)
        prompt, inputs = render_prompt(row, prompt_path)
        if mode == 'replay':
            source = references[sid]
            raw = str(source.get('raw_response') or '')
            call_meta = {'source': str(reference_path), 'api_called': False}
        elif mode == 'api':
            result = client.chat(prompt, max_tokens=max_tokens)
            raw = str(result.get('raw_response') or '')
            call_meta = {key: value for key, value in result.items() if key != 'raw_response'}
        else:
            raise ValueError('mode must be replay or api')
        parsed = parse_syntax_only_query(raw)
        artifacts.raw({'sample_id': sid, 'raw_response': raw, 'rendered_prompt_sha256': sha256_text(prompt), 'call': call_meta})
        prediction = {'sample_id': sid, 'session_id': row['session_id'], 'turn_id': row['turn_id'], 'turn_position': row['turn_position'], 'input_fields': sorted(inputs), 'parsed': parsed, 'predicted_query': parsed['query']}
        artifacts.prediction(prediction)
        if not parsed['parse_success']:
            failures += 1
            artifacts.error({'sample_id': sid, 'error': parsed['error']})
        metric_records.append({'predicted_query': parsed['query'], 'reference_query': row['current_query'], 'parse_success': parsed['parse_success']})
    metrics = query_metrics(metric_records)
    artifacts.finish(metrics=metrics, counts={'turns': len(rows), 'failures': failures})
    return metrics
