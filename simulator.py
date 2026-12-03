"""Portable request construction using unchanged original encoders; offline by default."""
import argparse, hashlib, json, os, sys
from pathlib import Path
ROOT = __import__('project_paths').ROOT
IMPL = __import__('project_paths').ROOT
sys.path.insert(0, str(IMPL))
from utils.portfolio.data import load_query_rows
from simulation.click.transfer_replay import load_dataset_bundle, DATASETS
from simulation.query.prompt_builder import render_prompt
from simulation.click.prompt_builder import build_prompt
from simulation.stop.dynamic_external import project_rows
from simulation.stop.encoding import build_registry, stop_observable
from simulation.stop.prompt_builder import build_stop_prompt
from utils.api_client import ProviderConfig, OpenAICompatibleClient

def read(p):
    return [json.loads(x) for x in p.read_text(encoding='utf-8-sig').splitlines() if x.strip()]

def requests(dataset, module, model, profile='english'):
    if module == 'query':
        for row in load_query_rows(dataset):
            prompt, _ = render_prompt(row, IMPL / 'prompt/query/query_syntax_only_en_v1.txt')
            yield (row, prompt, {'max_tokens': 700, 'stream': False})
    elif module == 'click':
        from simulation.click.runner import INFERENCE
        for row in load_dataset_bundle(dataset)['rows']:
            prompt, _, _ = build_prompt(row)
            yield (row, prompt, {'max_tokens': INFERENCE['max_tokens'], 'stream': INFERENCE['stream']})
    else:
        bundle = load_dataset_bundle(dataset)
        ids = {str(r['session_id']) for r in bundle['rows']}
        raw = [r for r in read(DATASETS[dataset]['unified_path']) if str(r['session_id']) in ids]
        rows, stats = project_rows(raw)
        if stats['unresolved_clicks'] or stats['click_label_set_mismatches']:
            raise ValueError(stats)
        for row in rows:
            reg = build_registry(row)
            obs = stop_observable(row, None, mask_unclicked=False, registry=reg)
            if profile == 'qwen':
                from simulation.stop.experiments import run_chinese_stop as ch
                ch.PROMPT = IMPL / ('prompt/stop/dual_path_stop_ch_tiangong.txt' if dataset == 'tiangong' else 'prompt/stop/dual_path_stop_ch_thuir_coresat.txt')
                prompt = ch.render_chinese(obs)
                options = {'max_tokens': 2200, 'stream': True}
            else:
                prompt, _ = build_stop_prompt(obs, IMPL / 'prompt/stop/dual_path_stop_v1.txt')
                options = {'max_tokens': 2200, 'stream': True, 'reasoning_effort': 'low'}
            yield (row, prompt, options)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['tiangong', 'thuir', 'both'], default='both')
    p.add_argument('--module', choices=['query', 'click', 'stop', 'all'], default='all')
    p.add_argument('--limit', type=int, default=2)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--profile', choices=['english', 'qwen'], default='english', help='Explicit paper prompt family; independent of provider model aliases')
    p.add_argument('--output', type=Path, default=ROOT / 'runs/request_check')
    args = p.parse_args()
    if args.limit < 0:
        raise ValueError('limit must be nonnegative; 0 means all targets')
    if args.output.exists():
        raise FileExistsError('Use a new output directory; existing results are never overwritten')
    model = os.environ.get('OPENAI_MODEL', 'MODEL_NOT_CONFIGURED')
    client = OpenAICompatibleClient(ProviderConfig.from_environment()) if args.execute else None
    profile = args.profile
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {'api_called': bool(args.execute), 'model': model, 'counts': {}, 'temperature': 0, 'stop_variant': profile + ' dual_noneed', 'response_stage': 'raw responses; not automatically claimed to reproduce published metrics'}
    for ds in ['tiangong', 'thuir'] if args.dataset == 'both' else [args.dataset]:
        for module in ['query', 'click', 'stop'] if args.module == 'all' else [args.module]:
            count = 0
            with (args.output / f'{ds}_{module}.jsonl').open('w', encoding='utf-8') as out:
                for row, prompt, options in requests(ds, module, model, profile):
                    if args.limit and count >= args.limit:
                        break
                    item = {'dataset': ds, 'module': module, 'session_id': row['session_id'], 'turn_position': row['turn_position'], 'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(), 'request_options': options, 'model': model, 'temperature': 0}
                    if client:
                        item['response'] = client.chat(prompt, **options)
                    out.write(json.dumps(item, ensure_ascii=False) + '\n')
                    count += 1
            summary['counts'][ds + '_' + module] = count
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False))
if __name__ == '__main__':
    main()
