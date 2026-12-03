from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
import csv
import hashlib
import html
import json
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit
TIMESTAMP_RE = re.compile('(?:^|\\t)(?:TIME|TIMESTAMP)=([0-9]{10,13})(?:\\t|$)')
PAIR_RE = re.compile('(?:^|\\t)([A-Za-z_]+)=([^\\t\\r\\n]*)')
TAG_RE = re.compile('<[^>]+>')

def normalize_space(value: Any) -> str:
    return ' '.join(str(value or '').strip().split())

def normalize_query(value: Any) -> str:
    return normalize_space(value).casefold()

def parse_timestamp(value: Any) -> int | None:
    match = TIMESTAMP_RE.search(str(value or ''))
    return int(match.group(1)) if match else None

def parse_payload_pairs(value: Any) -> list[tuple[str, str]]:
    return [(key, raw.strip()) for key, raw in PAIR_RE.findall(str(value or ''))]

def parse_payload(value: Any) -> dict[str, str]:
    result: dict[str, str] = {}
    for key, raw in parse_payload_pairs(value):
        if key not in result:
            result[key] = raw
    return result

def _internal_headers(header: list[str]) -> list[str]:
    seen: defaultdict[str, int] = defaultdict(int)
    result: list[str] = []
    for name in header:
        seen[name] += 1
        if not name:
            result.append('__export_index__')
        elif seen[name] == 1:
            result.append(name)
        else:
            result.append(f'{name}__duplicate_{seen[name]}')
    return result

def load_table(path: Path, delimiter: str=',') -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8-sig', newline='') as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        raw_header = next(reader)
        header = _internal_headers(raw_header)
        for source_row_number, values in enumerate(reader, start=2):
            values = values[:len(header)] + [''] * max(0, len(header) - len(values))
            row = dict(zip(header, values))
            row['__source_row_number__'] = source_row_number
            row['__source_table__'] = path.name
            row['__timestamp__'] = parse_timestamp(row.get('content'))
            row['__payload__'] = parse_payload(row.get('content'))
            rows.append(row)
    return rows

def load_source_tables(source_root: Path) -> dict[str, list[dict[str, Any]]]:
    names = ['anno_task.csv', 'anno_sessionannotation.csv', 'anno_questionnaireanswer.csv', 'anno_querysatisfaction.csv', 'anno_log.csv', 'anno_searchresult.csv', 'anno_annotation.csv']
    tables = {name: load_table(source_root / name) for name in names}
    tables['all_relevance_annotation.txt'] = load_table(source_root / 'all_relevance_annotation.txt', delimiter='\t')
    return tables

def session_key(student_id: Any, task_id: Any) -> tuple[str, str]:
    return (normalize_space(student_id), normalize_space(task_id))

def derived_session_id(student_id: Any, task_id: Any) -> str:
    student, task = session_key(student_id, task_id)
    digest = hashlib.sha256(f'{student}\x00{task}'.encode('utf-8')).hexdigest()[:20]
    return f'kdd19_session_{digest}'

def derived_turn_id(session_id: str, source_kind: str, source_id: Any, timestamp: Any) -> str:
    digest = hashlib.sha256(f'{session_id}\x00{source_kind}\x00{source_id}\x00{timestamp}'.encode('utf-8')).hexdigest()[:20]
    return f'kdd19_turn_{digest}'

def strip_html(value: Any) -> str:
    text = TAG_RE.sub(' ', html.unescape(str(value or '')))
    return normalize_space(text)

def parse_result_html(content: Any) -> dict[str, str]:
    text = str(content or '')
    anchor_match = re.search('<a\\b[^>]*name=["\\\']dttl["\\\'][^>]*>.*?</a>', text, flags=re.I | re.S)
    anchor = anchor_match.group(0) if anchor_match else ''
    href_match = re.search('href=["\\\']([^"\\\']*)["\\\']', anchor, flags=re.I)
    if not href_match:
        href_match = re.search('zanurl=["\\\']([^"\\\']*)["\\\']', text, flags=re.I)
    title_match = re.search('>(.+?)</a>', anchor, flags=re.I | re.S)
    summary_match = re.search('<!--summary_beg-->(.*?)<!--summary_end-->', text, flags=re.I | re.S)
    return {'url': html.unescape(href_match.group(1)).strip() if href_match else '', 'title': strip_html(title_match.group(1)) if title_match else '', 'snippet': strip_html(summary_match.group(1)) if summary_match else ''}

def safe_normalize_url(value: Any) -> str:
    raw = html.unescape(normalize_space(value))
    if not raw:
        return ''
    try:
        parsed = urlsplit(raw)
    except ValueError:
        return ''
    if not parsed.scheme or not parsed.netloc:
        return ''
    scheme = parsed.scheme.casefold()
    host = (parsed.hostname or '').casefold()
    if not host:
        return ''
    port = parsed.port
    if port and (not (scheme == 'http' and port == 80 or (scheme == 'https' and port == 443))):
        netloc = f'{host}:{port}'
    else:
        netloc = host
    path = unquote(parsed.path or '/')
    if path != '/':
        path = path.rstrip('/')
    query_pairs = parse_qsl(parsed.query, keep_blank_values=True)
    query = urlencode(query_pairs, doseq=True)
    return urlunsplit((scheme, netloc, path or '/', query, ''))

def explicit_redirect_targets(value: Any) -> list[str]:
    raw = html.unescape(normalize_space(value))
    try:
        parsed = urlsplit(raw)
    except ValueError:
        return []
    targets: list[str] = []
    for key, candidate in parse_qsl(parsed.query, keep_blank_values=True):
        if key.casefold() not in {'url', 'target', 'dest', 'destination', 'redirect'}:
            continue
        candidate = unquote(candidate)
        normalized = safe_normalize_url(candidate)
        if normalized:
            targets.append(candidate)
    return targets

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def snapshot_files(root: Path) -> dict[str, str]:
    return {path.relative_to(root).as_posix(): sha256_file(path) for path in sorted((item for item in root.rglob('*') if item.is_file()), key=lambda item: item.relative_to(root).as_posix().casefold())}

def stable_json_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()

def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n'

def jsonl_text(rows: Iterable[dict[str, Any]]) -> str:
    return ''.join((json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n' for row in rows))

def csv_text(rows: list[dict[str, Any]], fieldnames: list[str] | None=None) -> str:
    import io
    if not rows and (not fieldnames):
        return ''
    names = fieldnames or list(rows[0])
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=names, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()

def atomic_write(path: Path, text: str) -> None:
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

def write_new_or_replace(path: Path, text: str, replace_existing: bool) -> None:
    if path.exists() and (not replace_existing):
        raise FileExistsError(f'Candidate/pilot output already exists: {path}. Use --replace-existing to atomically regenerate only stage-two outputs.')
    atomic_write(path, text)
