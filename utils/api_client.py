from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import json
import http.client
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

@dataclass(frozen=True)
class ProviderConfig:
    api_key: str
    base_url: str
    model: str

    @classmethod
    def from_environment(cls) -> 'ProviderConfig':
        missing = [name for name in ('OPENAI_API_KEY', 'OPENAI_BASE_URL', 'OPENAI_MODEL') if not os.environ.get(name)]
        if missing:
            raise RuntimeError('Missing required environment variables: ' + ', '.join(missing))
        return cls(api_key=os.environ['OPENAI_API_KEY'], base_url=os.environ['OPENAI_BASE_URL'].rstrip('/'), model=os.environ['OPENAI_MODEL'])

    def public_metadata(self) -> dict[str, Any]:
        return {'provider': 'openai_compatible', 'model': self.model, 'base_url_configured': bool(self.base_url), 'api_key_configured': bool(self.api_key), 'credential_values_stored': False}

class OpenAICompatibleClient:

    def __init__(self, config: ProviderConfig):
        self.config = config

    def chat(self, prompt: str, *, max_tokens: int, timeout: int=120, max_retries: int=3, stream: bool=False, reasoning_effort: str | None=None) -> dict[str, Any]:
        url = self.config.base_url
        if not url.endswith('/chat/completions'):
            url += '/chat/completions'
        payload = {'model': self.config.model, 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0, 'stream': stream, 'max_tokens': max_tokens}
        if reasoning_effort:
            payload['reasoning_effort'] = reasoning_effort
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        attempts: list[dict[str, Any]] = []
        for attempt in range(1, max_retries + 2):
            started = time.perf_counter()
            request = urllib.request.Request(url, data=body, method='POST', headers={'Authorization': f'Bearer {self.config.api_key}', 'Content-Type': 'application/json', 'User-Agent': 'Mozilla/5.0'})
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    if stream:
                        chunks: list[str] = []
                        usage: dict[str, Any] = {}
                        stream_done = False
                        finish_reason: str | None = None
                        for raw_line in response:
                            line = raw_line.decode('utf-8', 'replace').strip()
                            if not line.startswith('data:'):
                                continue
                            data = line[5:].strip()
                            if data == '[DONE]':
                                stream_done = True
                                break
                            event = json.loads(data)
                            usage = event.get('usage') or usage
                            choices = event.get('choices') or []
                            if choices:
                                choice = choices[0]
                                chunks.append(str((choice.get('delta') or {}).get('content') or ''))
                                if choice.get('finish_reason') is not None:
                                    finish_reason = str(choice.get('finish_reason'))
                        text = ''.join(chunks)
                        if not stream_done and finish_reason is None:
                            raise ValueError('incomplete streamed response: missing [DONE] and finish_reason')
                        response_body = {'stream': True, 'stream_done': stream_done, 'finish_reason': finish_reason, 'usage': usage}
                    else:
                        response_text = response.read().decode('utf-8', 'replace')
                        response_body = json.loads(response_text)
                        text = response_body['choices'][0]['message']['content']
                        finish_reason = None
                        choices = response_body.get('choices') or []
                        if choices:
                            finish_reason = choices[0].get('finish_reason')
                    if not str(text).strip():
                        raise ValueError('empty assistant content')
                    attempts.append({'attempt': attempt, 'success': True, 'http_status': response.status, 'latency_seconds': round(time.perf_counter() - started, 4), 'finish_reason': finish_reason})
                    return {'success': True, 'raw_response': text, 'response_payload': response_body, 'attempts': attempts, 'usage': response_body.get('usage') or {}, 'finish_reason': finish_reason}
            except (http.client.HTTPException, urllib.error.URLError, urllib.error.HTTPError, ConnectionResetError, TimeoutError, ValueError, KeyError) as exc:
                error_body = ''
                if isinstance(exc, urllib.error.HTTPError):
                    try:
                        error_body = exc.read().decode('utf-8', 'replace')[:2000]
                    except Exception:
                        error_body = ''
                attempts.append({'attempt': attempt, 'success': False, 'error_type': type(exc).__name__, 'error_message': str(exc)[:500], 'error_body_excerpt': error_body, 'latency_seconds': round(time.perf_counter() - started, 4)})
                if attempt > max_retries:
                    return {'success': False, 'raw_response': '', 'attempts': attempts, 'error_type': type(exc).__name__, 'error_message': str(exc)[:500], 'error_body_excerpt': error_body}
                time.sleep(min(2 ** (attempt - 1), 30))
        raise AssertionError('unreachable')
