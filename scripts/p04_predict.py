"""Batch generation for frozen P04 inputs; stream predictions after each batch."""
import argparse
import json
import time
from pathlib import Path

from jalab.data import load_jsonl, write_json
from jalab.simplify import build_prompt


POLITE_ENDINGS = [('している', 'しています'), ('されている', 'されています'),
                  ('である', 'です'), ('された', 'されました'), ('した', 'しました')]


def polite_copy(source):
    pieces = source.split('。')
    for i, sentence in enumerate(pieces):
        for old, new in POLITE_ENDINGS:
            if sentence.endswith(old):
                pieces[i] = sentence[:-len(old)] + new
                break
    return '。'.join(pieces)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--model', default='weights/Qwen2.5-1.5B-Instruct')
    parser.add_argument('--adapter')
    parser.add_argument('--variant', choices=['plain','identity','polite','access','length','fewshot'], default='plain')
    parser.add_argument('--length-ratio', type=float)
    parser.add_argument('--edit-similarity', type=float)
    parser.add_argument('--fewshot-examples')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.variant == 'access' and (args.length_ratio is None or args.edit_similarity is None):
        parser.error('access requires explicit --length-ratio and --edit-similarity')
    if args.variant == 'length' and (args.length_ratio is None or args.edit_similarity is not None):
        parser.error('length requires --length-ratio and does not take --edit-similarity')
    if args.variant not in ('access', 'length') and (args.length_ratio is not None or args.edit_similarity is not None):
        parser.error('Control values require --variant access or length')
    if (args.variant == 'fewshot') != bool(args.fewshot_examples):
        parser.error('fewshot requires --fewshot-examples, used only by that variant')
    output = Path(args.output)
    rows = load_jsonl(args.input)
    config = {k:v for k,v in vars(args).items() if k != 'resume'}
    examples = load_jsonl(args.fewshot_examples) if args.fewshot_examples else None
    if examples is not None:
        config['demonstrations'] = examples
    else:
        config.pop('fewshot_examples')
    if args.variant not in ('access', 'length'):
        # Preserve the existing plain/rule metadata and resume contract.
        config.pop('length_ratio')
        config.pop('edit_similarity')
    elif args.variant == 'length':
        config.pop('edit_similarity')
    offset = 0
    if output.exists():
        if not args.resume:
            raise FileExistsError(output)
        saved_config = json.loads(Path(str(output)+'.config.json').read_text(encoding='utf-8'))
        if config != saved_config:
            raise ValueError('Resume requires the same run configuration')
        saved = load_jsonl(output)
        offset = len(saved)
        if [r['id'] for r in saved] != [r['id'] for r in rows[:offset]]:
            raise ValueError('Saved prediction IDs do not match input prefix')
    if offset == len(rows):
        print('All predictions already present')
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(str(output)+'.config.json', config)
    backend = None
    if args.variant in ('plain', 'access', 'length', 'fewshot'):
        from jalab.hf_backend import HFGenerator
        backend = HFGenerator(args.model, adapter_path=args.adapter, device='cuda',
                              dtype='bfloat16', max_new_tokens=args.max_new_tokens)
    start = time.perf_counter()
    truncated = 0
    with output.open('a' if offset else 'w', encoding='utf-8') as stream:
        for begin in range(offset, len(rows), args.batch_size):
            batch = rows[begin:begin+args.batch_size]
            if backend:
                if args.variant == 'access':
                    from jalab.controls import build_controlled_prompt
                    prompts = [build_controlled_prompt(r['source'], length_ratio=args.length_ratio,
                               edit_similarity=args.edit_similarity) for r in batch]
                elif args.variant == 'length':
                    from jalab.controls import build_length_controlled_prompt
                    prompts = [build_length_controlled_prompt(r['source'], length_ratio=args.length_ratio)
                               for r in batch]
                elif args.variant == 'fewshot':
                    from jalab.prompts import build_fewshot_prompt
                    prompts = [build_fewshot_prompt(r['source'], examples) for r in batch]
                else:
                    prompts = [build_prompt(r,'plain') for r in batch]
                generated = backend.generate_batch(prompts,seed=args.seed)
            else:
                generated = [{'text': r['source'] if args.variant == 'identity' else polite_copy(r['source']),
                              'new_tokens': None, 'prompt_tokens': None, 'finish_reason': 'rule'} for r in batch]
            for row, prediction in zip(batch, generated):
                truncated += prediction['finish_reason'] == 'length'
                record = {'id':row['id'],'group_id':row['group_id'],'source':row['source'],
                          'prediction':prediction.pop('text').strip(),'variant':args.variant,
                          'seed':args.seed,'fallback':False,**prediction}
                stream.write(json.dumps(record,ensure_ascii=False)+'\n')
            stream.flush()
            print(f'{min(begin+len(batch),len(rows))}/{len(rows)} elapsed={time.perf_counter()-start:.1f}s',flush=True)
    result = {'config':config,'n':len(rows),'resumed_offset':offset,'this_process_seconds':time.perf_counter()-start,
              'this_process_length_limited':truncated,'backend':backend.metadata() if backend else None}
    if examples is not None:
        result['fewshot_examples'] = examples
    write_json(str(output)+'.metadata.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
