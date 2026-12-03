from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next((p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file()))))
import json
import os
import re
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol
ADAPTER_VERSION = 'USIMAGENT2_CORE_SIX_PROMPT_REPLAY_v1'
RUNTIME_THOUGHT_SENTINEL = '__RUNTIME_PAIRED_THOUGHT__'
SEPARATOR = '----------<SEPARATOR>----------'
EXPECTED_COUNTS = {'query': 693, 'click': 1003, 'stop': 1003}
EXPECTED_DATASET_COUNTS = {'tiangong_qref': {'query': 294, 'click': 449, 'stop': 449}, 'thuir_usefulness_official_v1': {'query': 399, 'click': 554, 'stop': 554}}
EXPECTED_CLICK_RESULTS = {'tiangong_qref': 4428, 'thuir_usefulness_official_v1': 5540}
EXPECTED_INPUT_HASHES = {'final_session_execution_plan.jsonl': '9df0ef5e22de033c1aa267de7d86bdc2072f9ca832d964e33ca72bd6e661da71', 'final_target_manifest.jsonl': '426e2dba796c44809e3c339f70114e6a31f0f0361a0de72fc5a4bc1d69f0a6f0', 'evaluation_config.json': '48a22fc954cb74dae638a405fbc560d1fd3f285764fa62ef71cadc0655b958c6'}
UPSTREAM_COMMIT = '5abb629a296c9bc143059812fbcda65c6f476853'
EXPECTED_UPSTREAM_HASHES = {'main.py': 'b2970076e0ce880ca31ca81f77d1c2285b665c747d33b948f54ff292746f0dc1', 'simulation/Agent.py': '687d26e3c86d1caecc08823496ddd18987eb0e841d5d204e18a4e31831d978df', 'simulation/Simulator.py': '339646598e46e7ea1d4966b215b319a48bcc0474799ee0040423bd449adbf0b3', 'simulation/data.py': '0b8b042f75593f3c5188ef9b904f3271450cfdf0f1e2537ee7c344fc1911ee7c'}
EXPECTED_PROMPT_HASHES = {'click-thought.txt': '42eda823a92ed17de09f274d6b9e736423b818cea92d6da3fb3ede1bd090df10', 'click.txt': 'e868a04aebee493838448edbae564d66d60a8f5a40682e801252d58fc9f359c4', 'query-thought.txt': '45681fb292fbadb167b6635a75aebf6e9b7149831455a21ab6a94ae2d766f2df', 'query.txt': 'df4e33ae26b22b2fa8db01797782e37278c9d43581710f2cd44305dbac91584a', 'stop-thought.txt': '69d24d3b5a38eee9e5245240a1928ff024ad182a4f21acaba99e3f4b804636f1', 'stop.txt': '314f2419ae97756f58f37485b8c253a0f376b84fc270cff193e8370e08273b76'}
MODEL_CONFIG = {'provider_type': 'openai_compatible', 'base_url': 'https://aiapi.world/v1', 'model': 'gpt-5.5', 'temperature': 0, 'top_p': 'omitted', 'system_message': '', 'max_tokens': {'thought': 1800, 'query_action': 700, 'click_action': 1800, 'stop_action': 900}}
PROMPT_FILES = {('query', 'thought'): 'query-thought.txt', ('query', 'action'): 'query.txt', ('click', 'thought'): 'click-thought.txt', ('click', 'action'): 'click.txt', ('stop', 'thought'): 'stop-thought.txt', ('stop', 'action'): 'stop.txt'}
INPUT_PLACEHOLDERS = {('query', 'thought'): ('<任务描述>', '<观察>'), ('query', 'action'): ('<任务描述>', '<观察>', '<思考>'), ('click', 'thought'): ('<任务描述>', '<观察>', '<查询>', '<搜索引擎结果页面>'), ('click', 'action'): ('<任务描述>', '<观察>', '<查询>', '<搜索引擎结果页面>', '<思考>'), ('stop', 'thought'): ('<任务描述>', '<观察>'), ('stop', 'action'): ('<任务描述>', '<观察>', '<思考>')}

def project_root() -> Path:
    return __import__('project_paths').ROOT

def workspace_root() -> Path:
    return project_root().parent

def upstream_root() -> Path:
    return project_root() / 'third_party' / 'USimAgent2'

def evaluation_root() -> Path:
    return project_root() / 'outputs' / 'evaluation' / 'tiangong155_thuir155_usimagent_aligned_v1'

def source_preflight_root() -> Path:
    return evaluation_root() / 'preflight_v2'

def default_baseline_root() -> Path:
    return evaluation_root() / 'usimagent2_core_six_prompt_replay_v1'

def sha256_bytes(value: bytes) -> str:
    import hashlib
    return hashlib.sha256(value).hexdigest()

def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode('utf-8'))

def sha256_file(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def sha256_json(value: Any) -> str:
    return sha256_text(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')))

def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f'{path}:{number}: expected object')
            rows.append(value)
    return rows

def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise

def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n')

def atomic_write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    atomic_write_text(path, ''.join((json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows)))

def split_prompt(raw: str) -> tuple[str, str]:
    if SEPARATOR in raw:
        system, prompt = raw.split(SEPARATOR, 1)
        return (system.strip(), prompt.strip())
    return ('', raw.strip())

def source_and_prompt_inventory() -> tuple[dict[str, Any], dict[str, Any]]:
    root = upstream_root()
    required_source = [root / 'main.py', root / 'simulation' / 'Agent.py', root / 'simulation' / 'Simulator.py', root / 'simulation' / 'data.py', root / 'simulation' / 'evaluate_tools.py']
    missing = [str(path) for path in required_source if not path.is_file()]
    prompt_rows: dict[str, Any] = {}
    for key, name in PROMPT_FILES.items():
        path = root / 'prompt' / 'best-thought' / name
        if not path.is_file():
            missing.append(str(path))
            continue
        raw = path.read_bytes()
        system, prompt = split_prompt(raw.decode('utf-8'))
        prompt_rows[name] = {'path': str(path.resolve()), 'size': len(raw), 'sha256': sha256_bytes(raw), 'module': key[0], 'stage': key[1], 'system_message': system, 'system_message_sha256': sha256_text(system), 'prompt_body_sha256': sha256_text(prompt), 'expected_sha256': EXPECTED_PROMPT_HASHES[name], 'matches_prior_frozen_audit': sha256_bytes(raw) == EXPECTED_PROMPT_HASHES[name]}
    if missing:
        raise FileNotFoundError('Missing upstream inputs: ' + '; '.join(missing))
    source_rows = {str(path.relative_to(root)).replace('\\', '/'): {'path': str(path.resolve()), 'size': path.stat().st_size, 'sha256': sha256_file(path)} for path in required_source}
    all_files = sorted((path for path in root.rglob('*') if path.is_file()))
    snapshot_entries = [{'relative_path': str(path.relative_to(root)).replace('\\', '/'), 'size': path.stat().st_size, 'sha256': sha256_file(path)} for path in all_files]
    source = {'upstream_name': 'USimAgent2.0', 'upstream_commit_frozen_by_prior_audit': UPSTREAM_COMMIT, 'snapshot_root': str(root.resolve()), 'snapshot_file_count': len(snapshot_entries), 'snapshot_root_hash': sha256_json(snapshot_entries), 'required_files': source_rows, 'snapshot_entries': snapshot_entries, 'official_logic_used': {'Agent.py': ['read_prompt', 'response_query', 'response_click', 'response_stop'], 'Simulator.py': ['get_history_str', 'validate_one_session_s timing and isolation'], 'data.py': ['get_serps formatting']}}
    for relative, expected in EXPECTED_UPSTREAM_HASHES.items():
        if source_rows[relative]['sha256'] != expected:
            raise RuntimeError(f'Upstream source hash changed: {relative}')
    if not all((row['matches_prior_frozen_audit'] for row in prompt_rows.values())):
        raise RuntimeError('One or more best-thought Prompt hashes changed')
    return (source, {'prompt_family': 'best-thought', 'prompts': prompt_rows})

def load_prompt(module: str, stage: str) -> tuple[str, str, Path]:
    path = upstream_root() / 'prompt' / 'best-thought' / PROMPT_FILES[module, stage]
    system, prompt = split_prompt(path.read_text(encoding='utf-8'))
    return (system, prompt, path)

def format_serp(turn: dict[str, Any], *, clicked_only: bool=False) -> str:
    clicked = {int(value) for value in turn.get('reference_clicks') or []}
    lines = []
    for result in turn['stored_serp'][:10]:
        rank = int(result['result_rank'])
        if clicked_only and rank not in clicked:
            continue
        title = '' if result.get('title') is None else str(result.get('title'))
        snippet = '' if result.get('snippet') is None else str(result.get('snippet'))
        lines.append(f'<{rank}> < {title} > < 摘要: {snippet} >')
    return '\n'.join(lines)

def format_history(turns: list[dict[str, Any]]) -> str:
    if not turns:
        return '无'
    observations = []
    for turn in turns:
        observations.append(f"< 查询: {turn['reference_query']} >\n< 结果页面: {format_serp(turn, clicked_only=True)} >")
    return '\n' + '\n'.join(observations)

def render_for_target(target: dict[str, Any], turn: dict[str, Any], prior: list[dict[str, Any]], stage: str, thought: str | None=None) -> dict[str, Any]:
    module = str(target['module'])
    system, template, path = load_prompt(module, stage)
    task = turn.get('task')
    task_text = '' if task is None else str(task)
    history_turns = prior + ([turn] if module == 'stop' else [])
    placeholders = {'<任务描述>': task_text, '<观察>': format_history(history_turns)}
    if module == 'click':
        placeholders['<查询>'] = str(turn['reference_query'])
        placeholders['<搜索引擎结果页面>'] = format_serp(turn)
    if stage == 'action':
        placeholders['<思考>'] = RUNTIME_THOUGHT_SENTINEL if thought is None else thought
    expected = INPUT_PLACEHOLDERS[module, stage]
    missing_in_template = [key for key in expected if key not in template]
    if missing_in_template:
        raise ValueError(f'Prompt missing required placeholders {missing_in_template}: {path}')
    prompt = template
    for key in expected:
        prompt = prompt.replace(key, placeholders[key])
    residual = [key for key in expected if key in prompt]
    if residual:
        raise ValueError(f"Unfilled input placeholders {residual}: {target['request_id']}::{stage}")
    if stage == 'action' and prompt.count(placeholders['<思考>']) != 1:
        raise ValueError(f"Action thought pairing slot count is not one: {target['request_id']}")
    forbidden_none_serializations = ('目标：None', '< 查询: None >', '< 摘要: None >')
    if any((marker in prompt for marker in forbidden_none_serializations)):
        raise ValueError(f"Unexpected None stringification: {target['request_id']}::{stage}")
    return {'system_message': system, 'prompt': prompt, 'prompt_file': str(path.resolve()), 'prompt_file_sha256': sha256_file(path), 'task_serialization': 'empty_text_from_null' if task is None else 'verbatim_nonempty', 'history_turn_count': len(history_turns), 'current_reference_query_injected': module == 'click', 'current_logged_clicks_injected': module == 'stop'}

def load_frozen_targets() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[tuple[str, str, int], tuple[dict[str, Any], list[dict[str, Any]]]]]:
    root = source_preflight_root()
    for name, expected in EXPECTED_INPUT_HASHES.items():
        path = root / name
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f'Frozen input hash mismatch: {path}')
    targets = read_jsonl(root / 'final_target_manifest.jsonl')
    sessions = read_jsonl(root / 'final_session_execution_plan.jsonl')
    index: dict[tuple[str, str, int], tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    for session in sessions:
        prior: list[dict[str, Any]] = []
        for turn in session['turns']:
            identity = (str(turn['dataset_id']), str(turn['session_id']), int(turn['turn_position']))
            if identity in index:
                raise ValueError(f'Duplicate turn identity: {identity}')
            index[identity] = (turn, list(prior))
            prior.append(turn)
    if len(targets) != 2699:
        raise ValueError(f'Expected 2699 targets, found {len(targets)}')
    for target in targets:
        identity = (str(target['dataset_id']), str(target['session_id']), int(target['turn_position']))
        if identity not in index:
            raise KeyError(f"Target missing execution-plan turn: {target['request_id']}")
        turn = index[identity][0]
        request_key = f"{target['module']}_request_id"
        if turn[request_key] != target['request_id'] or turn['request_hash'][target['module']] != target['request_hash']:
            raise RuntimeError(f"Target/plan binding mismatch: {target['request_id']}")
    return (targets, sessions, index)

def model_max_tokens(module: str, stage: str) -> int:
    return int(MODEL_CONFIG['max_tokens']['thought' if stage == 'thought' else f'{module}_action'])

def static_plan_payload(target: dict[str, Any], stage: str, rendered: dict[str, Any], source_root_hash: str) -> dict[str, Any]:
    return {'schema_version': 'USIMAGENT2_STATIC_CALL_PLAN_v1', 'adapter_version': ADAPTER_VERSION, 'upstream_commit': UPSTREAM_COMMIT, 'upstream_snapshot_root_hash': source_root_hash, 'dataset': target['dataset_id'], 'target_id': target['request_id'], 'source_target_request_hash': target['request_hash'], 'session_id': target['session_id'], 'turn_id': target['turn_id'], 'turn_position': target['turn_position'], 'module': target['module'], 'stage': stage, 'model_config': MODEL_CONFIG, 'max_tokens': model_max_tokens(str(target['module']), stage), 'system_message': rendered['system_message'], 'rendered_prompt_or_action_sentinel_template': rendered['prompt'], 'official_prompt_file_sha256': rendered['prompt_file_sha256']}

def runtime_request_payload(plan: dict[str, Any], prompt: str) -> dict[str, Any]:
    return {'schema_version': 'USIMAGENT2_RUNTIME_REQUEST_HASH_v1', 'static_plan_hash': plan['static_plan_hash'], 'dataset': plan['dataset_id'], 'target_id': plan['target_id'], 'module': plan['module'], 'stage': plan['stage'], 'model_config': MODEL_CONFIG, 'max_tokens': plan['max_tokens'], 'system_message': plan['system_message'], 'rendered_prompt': prompt, 'official_prompt_file_sha256': plan['prompt_file_sha256'], 'adapter_version': ADAPTER_VERSION, 'upstream_commit': UPSTREAM_COMMIT}

def build_inventories() -> dict[str, Any]:
    source, prompts = source_and_prompt_inventory()
    targets, sessions, turn_index = load_frozen_targets()
    target_rows: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    task_counter: dict[str, Counter[str]] = defaultdict(Counter)
    result_counter: Counter[str] = Counter()
    for order, target in enumerate(targets):
        identity = (str(target['dataset_id']), str(target['session_id']), int(target['turn_position']))
        turn, prior = turn_index[identity]
        task = turn.get('task', '__MISSING__')
        task_kind = 'missing' if task == '__MISSING__' else 'null' if task is None else 'empty_string' if task == '' else 'nonempty'
        task_counter[str(target['dataset_id'])][task_kind] += 1
        if target['module'] == 'click':
            result_counter[str(target['dataset_id'])] += len(turn['stored_serp'])
        target_rows.append({'order': order, 'target_id': target['request_id'], 'source_target_request_hash': target['request_hash'], 'dataset_id': target['dataset_id'], 'session_id': target['session_id'], 'turn_id': target['turn_id'], 'turn_position': target['turn_position'], 'module': target['module'], 'source_execution_plan': str((source_preflight_root() / 'final_session_execution_plan.jsonl').resolve()), 'history_source': 'reference_log_prefix_only', 'query_temporal_contract': 'H_{t-1} -> q_hat_t' if target['module'] == 'query' else None})
        for stage in ('thought', 'action'):
            rendered = render_for_target(target, turn, prior, stage)
            static_payload = static_plan_payload(target, stage, rendered, source['snapshot_root_hash'])
            static_hash = sha256_json(static_payload)
            calls.append({'order': len(calls), 'planned_call_id': f"{target['request_id']}::{stage}", 'target_id': target['request_id'], 'source_target_request_hash': target['request_hash'], 'dataset_id': target['dataset_id'], 'session_id': target['session_id'], 'turn_id': target['turn_id'], 'turn_position': target['turn_position'], 'module': target['module'], 'stage': stage, 'system_message': rendered['system_message'], 'rendered_prompt_or_action_sentinel_template': rendered['prompt'], 'prompt_file': rendered['prompt_file'], 'prompt_file_sha256': rendered['prompt_file_sha256'], 'max_tokens': model_max_tokens(str(target['module']), stage), 'static_plan_hash': static_hash, 'request_hash_status': 'ready_exact_prompt' if stage == 'thought' else 'pending_runtime_paired_thought', 'request_hash': sha256_json(runtime_request_payload({'static_plan_hash': static_hash, 'dataset_id': target['dataset_id'], 'target_id': target['request_id'], 'module': target['module'], 'stage': stage, 'max_tokens': model_max_tokens(str(target['module']), stage), 'system_message': rendered['system_message'], 'prompt_file_sha256': rendered['prompt_file_sha256']}, rendered['prompt'])) if stage == 'thought' else None})
    return {'targets': targets, 'sessions': sessions, 'target_inventory': target_rows, 'planned_calls': calls, 'official_source': source, 'prompts': prompts, 'task_counts_by_target': {dataset: dict(counter) for dataset, counter in task_counter.items()}, 'click_result_counts': dict(result_counter)}

@dataclass(frozen=True)
class ParseResult:
    success: bool
    value: Any
    status: str

def parse_thought_official(text: str) -> ParseResult:
    matches = re.findall(re.compile('思考[：:]\\s*(.+)'), text)
    if matches:
        thought = matches[0]
        if '<' in thought and '>' in thought:
            thought = thought.replace('<', '').replace('>', '')
        return ParseResult(True, thought, 'success')
    return ParseResult(True, '无', 'official_no_match_uses_wu')

def parse_query_official(text: str) -> ParseResult:
    matches = re.findall(re.compile('查询[：:]\\s*(.+)'), text)
    if not matches:
        return ParseResult(False, None, 'failed_no_query_marker')
    value = matches[0]
    if '<' in value and '>' in value:
        value = value.replace('<', '').replace('>', '')
    return ParseResult(True, value, 'success')

def parse_click_official(text: str, n_results: int) -> ParseResult:
    matches = re.findall(re.compile('\\d+'), text)
    if matches:
        zero_based = [int(value) - 1 for value in matches]
        vector = [1 if rank in zero_based else 0 for rank in range(n_results)]
        ranks = [index + 1 for index, value in enumerate(vector) if value]
        return ParseResult(True, {'binary_vector': vector, 'clicked_ranks': ranks}, 'success')
    vector = [0 for _ in range(n_results)]
    return ParseResult(True, {'binary_vector': vector, 'clicked_ranks': []}, 'official_no_digits_yields_empty_click')

def parse_stop_official(text: str) -> ParseResult:
    if '继续搜索' in text:
        return ParseResult(True, 0, 'success')
    if '停止搜索' in text:
        return ParseResult(True, 1, 'success')
    return ParseResult(False, None, 'failed_no_stop_decision')

def parse_action(module: str, text: str, n_results: int) -> ParseResult:
    if module == 'query':
        return parse_query_official(text)
    if module == 'click':
        return parse_click_official(text, n_results)
    if module == 'stop':
        return parse_stop_official(text)
    raise ValueError(module)

class Transport(Protocol):

    def send(self, prompt: str, *, max_tokens: int) -> dict[str, Any]:
        ...

class NetworkForbiddenError(RuntimeError):
    pass

class NoApiTransport:

    def __init__(self) -> None:
        self.blocked_attempts = 0

    def send(self, prompt: str, *, max_tokens: int) -> dict[str, Any]:
        self.blocked_attempts += 1
        raise NetworkForbiddenError('No-API preflight transport blocked an attempted network send')

class MockTransport:

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def send(self, prompt: str, *, max_tokens: int) -> dict[str, Any]:
        if not self.responses:
            raise RuntimeError('Mock response queue exhausted')
        self.calls.append({'prompt': prompt, 'max_tokens': max_tokens})
        response = self.responses.pop(0)
        return {'success': True, 'raw_response': response, 'response_payload': {'mock': True}, 'attempts': [{'attempt': 1, 'success': True, 'latency_seconds': 0.0}], 'usage': {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}}

def checkpoint_path(run_dir: Path, plan: dict[str, Any]) -> Path:
    safe = sha256_text(str(plan['target_id']))[:24]
    return run_dir / 'checkpoints' / str(plan['dataset_id']) / str(plan['module']) / safe / f"{plan['stage']}.json"

def load_checkpoint(path: Path, *, static_plan_hash: str, request_hash: str | None=None) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    value = read_json(path)
    if value.get('static_plan_hash') != static_plan_hash:
        raise RuntimeError(f'Checkpoint static-plan hash mismatch: {path}')
    if request_hash is not None and value.get('request_hash') != request_hash:
        raise RuntimeError(f'Checkpoint request hash mismatch: {path}')
    if not value.get('transport_success'):
        return None
    return value

def execute_target(target: dict[str, Any], turn: dict[str, Any], prior: list[dict[str, Any]], plans: dict[str, dict[str, Any]], transport: Transport, run_dir: Path, *, stop_after_stage: str | None=None) -> dict[str, Any]:
    thought_plan = plans['thought']
    thought_prompt = thought_plan['rendered_prompt_or_action_sentinel_template']
    thought_request_hash = sha256_json(runtime_request_payload(thought_plan, thought_prompt))
    thought_path = checkpoint_path(run_dir, thought_plan)
    thought_checkpoint = load_checkpoint(thought_path, static_plan_hash=thought_plan['static_plan_hash'], request_hash=thought_request_hash)
    if thought_checkpoint is None:
        started = time.perf_counter()
        result = transport.send(thought_prompt, max_tokens=int(thought_plan['max_tokens']))
        raw = str(result.get('raw_response') or '')
        parsed = parse_thought_official(raw) if result.get('success') else ParseResult(False, None, 'transport_failure')
        thought_checkpoint = {'schema_version': 'USIMAGENT2_CALL_CHECKPOINT_v1', 'target_id': target['request_id'], 'dataset_id': target['dataset_id'], 'session_id': target['session_id'], 'turn_id': target['turn_id'], 'turn_position': target['turn_position'], 'module': target['module'], 'stage': 'thought', 'static_plan_hash': thought_plan['static_plan_hash'], 'request_hash': thought_request_hash, 'rendered_prompt': thought_prompt, 'system_message': thought_plan['system_message'], 'transport_success': bool(result.get('success')), 'raw_response': raw, 'response_payload': result.get('response_payload'), 'attempts': result.get('attempts') or [], 'usage': result.get('usage') or {}, 'latency_seconds_total': round(time.perf_counter() - started, 6), 'parse_success': parsed.success, 'parse_status': parsed.status, 'parsed': parsed.value, 'credentials_stored': False}
        atomic_write_json(thought_path, thought_checkpoint)
        if not result.get('success'):
            raise RuntimeError(f"Thought transport failed: {target['request_id']}")
    if stop_after_stage == 'thought':
        raise InterruptedError('fixture interruption after atomic thought checkpoint')
    thought_value = str(thought_checkpoint['parsed'])
    action_plan = plans['action']
    action_prompt = action_plan['rendered_prompt_or_action_sentinel_template'].replace(RUNTIME_THOUGHT_SENTINEL, thought_value)
    if RUNTIME_THOUGHT_SENTINEL in action_prompt:
        raise RuntimeError('Runtime thought sentinel remained in formal action prompt')
    action_request_hash = sha256_json(runtime_request_payload(action_plan, action_prompt))
    action_path = checkpoint_path(run_dir, action_plan)
    action_checkpoint = load_checkpoint(action_path, static_plan_hash=action_plan['static_plan_hash'], request_hash=action_request_hash)
    if action_checkpoint is None:
        started = time.perf_counter()
        result = transport.send(action_prompt, max_tokens=int(action_plan['max_tokens']))
        raw = str(result.get('raw_response') or '')
        parsed = parse_action(str(target['module']), raw, len(turn['stored_serp'])) if result.get('success') else ParseResult(False, None, 'transport_failure')
        action_checkpoint = {'schema_version': 'USIMAGENT2_CALL_CHECKPOINT_v1', 'target_id': target['request_id'], 'dataset_id': target['dataset_id'], 'session_id': target['session_id'], 'turn_id': target['turn_id'], 'turn_position': target['turn_position'], 'module': target['module'], 'stage': 'action', 'static_plan_hash': action_plan['static_plan_hash'], 'request_hash': action_request_hash, 'paired_thought_request_hash': thought_checkpoint['request_hash'], 'rendered_prompt': action_prompt, 'system_message': action_plan['system_message'], 'transport_success': bool(result.get('success')), 'raw_response': raw, 'response_payload': result.get('response_payload'), 'attempts': result.get('attempts') or [], 'usage': result.get('usage') or {}, 'latency_seconds_total': round(time.perf_counter() - started, 6), 'parse_success': parsed.success, 'parse_status': parsed.status, 'parsed': parsed.value, 'credentials_stored': False}
        atomic_write_json(action_path, action_checkpoint)
        if not result.get('success'):
            raise RuntimeError(f"Action transport failed: {target['request_id']}")
    return {'thought': thought_checkpoint, 'action': action_checkpoint}

def parser_fixture_report() -> dict[str, Any]:
    fixtures = [('thought_colon', parse_thought_official('思考：需要继续查找'), True, '需要继续查找'), ('thought_official_default', parse_thought_official('无标签文本'), True, '无'), ('query', parse_query_official('查询：辽宁号 排水量'), True, '辽宁号 排水量'), ('query_failure', parse_query_official('辽宁号 排水量'), False, None), ('click', parse_click_official('点击：[1, 3]', 4), True, {'binary_vector': [1, 0, 1, 0], 'clicked_ranks': [1, 3]}), ('click_official_empty', parse_click_official('点击：无', 3), True, {'binary_vector': [0, 0, 0], 'clicked_ranks': []}), ('stop_continue', parse_stop_official('判断：继续搜索'), True, 0), ('stop_stop', parse_stop_official('判断：停止搜索'), True, 1), ('stop_failure', parse_stop_official('无法判断'), False, None)]
    rows = [{'name': name, 'success': result.success, 'status': result.status, 'value': result.value, 'expected_success': success, 'expected_value': value, 'pass': result.success == success and result.value == value} for name, result, success, value in fixtures]
    return {'status': 'pass' if all((row['pass'] for row in rows)) else 'fail', 'official_parser_source': str((upstream_root() / 'simulation' / 'Agent.py').resolve()), 'official_parser_source_sha256': sha256_file(upstream_root() / 'simulation' / 'Agent.py'), 'semantic_fallback_added': False, 'explicit_upstream_behaviors': ['thought no-match becomes 无', 'click action with no digits becomes an empty click vector'], 'query_or_stop_parse_failure_default_prediction': False, 'fixtures': rows}

def checkpoint_fixture_report(sample: dict[str, Any], turn: dict[str, Any], prior: list[dict[str, Any]], plan_pair: dict[str, dict[str, Any]], fixture_root: Path) -> dict[str, Any]:
    if fixture_root.exists():
        raise FileExistsError(f'Fixture root already exists: {fixture_root}')
    fixture_root.mkdir(parents=True)
    module = str(sample['module'])
    action_response = {'query': '查询：fixture query', 'click': '点击：[1]', 'stop': '判断：继续搜索'}[module]
    transport1 = MockTransport(['思考：fixture thought'])
    interrupted = False
    try:
        execute_target(sample, turn, prior, plan_pair, transport1, fixture_root, stop_after_stage='thought')
    except InterruptedError:
        interrupted = True
    transport2 = MockTransport([action_response])
    completed = execute_target(sample, turn, prior, plan_pair, transport2, fixture_root)
    transport3 = MockTransport([])
    repeated = execute_target(sample, turn, prior, plan_pair, transport3, fixture_root)
    thought_path = checkpoint_path(fixture_root, plan_pair['thought'])
    valid_atomic_json = bool(read_json(thought_path).get('transport_success'))
    mismatch_blocked = False
    original = read_json(thought_path)
    tampered = dict(original)
    tampered['static_plan_hash'] = '0' * 64
    atomic_write_json(thought_path, tampered)
    try:
        execute_target(sample, turn, prior, plan_pair, MockTransport([]), fixture_root)
    except RuntimeError as exc:
        mismatch_blocked = 'hash mismatch' in str(exc).lower()
    atomic_write_json(thought_path, original)
    checks = {'interruption_after_thought_observed': interrupted, 'thought_checkpoint_atomic_and_parseable': valid_atomic_json, 'resume_called_only_action': len(transport1.calls) == 1 and len(transport2.calls) == 1, 'completed_calls_not_repeated': len(transport3.calls) == 0 and repeated['action']['request_hash'] == completed['action']['request_hash'], 'hash_mismatch_fail_closed': mismatch_blocked, 'thought_action_pair_bound_by_request_hash': completed['action']['paired_thought_request_hash'] == completed['thought']['request_hash']}
    return {'status': 'pass' if all(checks.values()) else 'fail', 'checks': checks, 'api_calls': 0, 'llm_calls': 0}

def protected_roots() -> list[Path]:
    base = evaluation_root()
    return [base / 'formal_run_v1', base / 'formal_metrics_frozen_v1', base / 'simple_baselines_v1', base / 'traditional_stop_baselines_userstudy_dev_v1', base / 'traditional_click_external_training_native_prior_v1', project_root() / 'analysis' / 'traditional_click_official_runner_filtered_10fold_v1', project_root() / 'analysis' / 'formal_method_and_baseline_comparison_v1']

def hash_protected_artifacts() -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    missing_roots = []
    for root in protected_roots():
        if not root.is_dir():
            missing_roots.append(str(root.resolve()))
            continue
        for path in sorted((item for item in root.rglob('*') if item.is_file())):
            files.append({'path': str(path.resolve()), 'size': path.stat().st_size, 'sha256': sha256_file(path)})
    return {'schema_version': 'FROZEN_ARTIFACT_PROTECTION_SNAPSHOT_v1', 'protected_roots': [str(path.resolve()) for path in protected_roots()], 'missing_roots': missing_roots, 'file_count': len(files), 'files': files, 'root_hash': sha256_json(files)}

def verify_known_pyclick_hashes() -> dict[str, Any]:
    expected_predictions = {'PBM': '2a0b9b1315473c74c387448be1e9b9e80f56fcae0c2f88db1be24e0ac7592270', 'UBM': 'd3e21dc7026328097873a19a90b55990687a5ec1db44e3e06c7b111dadaa0758', 'DCM': 'a697fca817a169aec9e6b5910300d098579b86f22832ce3a11f5a36aa58497af', 'DBN': 'd7a7664c1168a4004492956a9053d8b83a2a7f0785d002859efc7a2e98bdf92f'}
    expected_metrics = {'PBM': 'fe5492f2613624ebc8cd747ce02b2e06c11665b7a13a9536a6367fb1cfe2f3f0', 'UBM': 'fe5492f2613624ebc8cd747ce02b2e06c11665b7a13a9536a6367fb1cfe2f3f0', 'DCM': 'd687cfbb3bf01b7e30fa29114d5ccdffc2fdbbe38e3b32723c8aad652c090c25', 'DBN': '2fc100322f39de7ad0fb5652274c1375666833e1215bbf4507870f90cad69f27'}
    root = evaluation_root() / 'traditional_click_external_training_native_prior_v1'
    ledger = read_json(root / 'artifact_ledger.json')
    observed = {Path(row['path']).name: row['sha256'] for row in ledger.get('artifacts', [])}
    rows = []
    for model in expected_predictions:
        prediction_name = f'{model.lower()}_click_predictions.jsonl'
        metrics_name = f'{model.lower()}_metrics_by_dataset.json'
        rows.append({'model': model, 'prediction_expected': expected_predictions[model], 'prediction_observed': observed.get(prediction_name), 'prediction_pass': observed.get(prediction_name) == expected_predictions[model], 'metrics_expected': expected_metrics[model], 'metrics_observed': observed.get(metrics_name), 'metrics_pass': observed.get(metrics_name) == expected_metrics[model]})
    return {'status': 'pass' if all((row['prediction_pass'] and row['metrics_pass'] for row in rows)) else 'fail', 'rows': rows}
