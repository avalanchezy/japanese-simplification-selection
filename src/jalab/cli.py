"""Small research CLI; execution records are separate from study plans."""
import argparse
import json
from pathlib import Path

from .data import load_jsonl, write_json, write_jsonl


def main():
    parser = argparse.ArgumentParser(prog='jalab')
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare-jados')
    prep.add_argument('--raw-dir', default='data/raw/jados')
    prep.add_argument('--output-dir', default='data/processed/p04')
    prep.add_argument('--matcha-dir', default='data/discovery/text')
    train = commands.add_parser('train')
    train.add_argument('config')
    predict = commands.add_parser('predict')
    predict.add_argument('--input', required=True)
    predict.add_argument('--output', required=True)
    predict.add_argument('--model', default='weights/Qwen2.5-1.5B-Instruct')
    predict.add_argument('--adapter')
    predict.add_argument('--device', default='cuda')
    predict.add_argument('--dtype', default='bfloat16')
    predict.add_argument('--variant', choices=['identity', 'plain'], default='plain')
    predict.add_argument('--max-new-tokens', type=int, default=256)
    predict.add_argument('--seed', type=int, default=42)
    evaluate = commands.add_parser('evaluate')
    evaluate.add_argument('--input', required=True)
    evaluate.add_argument('--predictions', required=True)
    evaluate.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.command == 'prepare-jados':
        from .jados import prepare_jados
        result = prepare_jados(args.raw_dir, args.output_dir, args.matcha_dir)
    elif args.command == 'train':
        from .train import train_from_config
        result = train_from_config(args.config)
    elif args.command == 'predict':
        from .simplify import simplify_rows
        if Path(args.output).exists():
            raise FileExistsError(args.output)
        rows = load_jsonl(args.input)
        backend = None
        if args.variant != 'identity':
            from .hf_backend import HFGenerator
            backend = HFGenerator(args.model, adapter_path=args.adapter, device=args.device,
                                  dtype=args.dtype, max_new_tokens=args.max_new_tokens, temperature=0)
        # Generation consumes only input source and conditions, never references.
        outputs = []
        for i, row in enumerate(rows):
            outputs.extend(simplify_rows([row], backend, variant=args.variant, seed=args.seed + i))
            print(f'generated {i + 1}/{len(rows)}', flush=True)
        write_jsonl(args.output, outputs)
        result = {'samples': len(outputs), 'input': args.input, 'output': args.output,
                  'variant': args.variant, 'seed': args.seed,
                  'model': backend.metadata() if backend else None,
                  'stage': 'development_pilot'}
        write_json(str(args.output) + '.metadata.json', result)
    else:
        from .evaluation import evaluate_references
        rows, outputs = load_jsonl(args.input), load_jsonl(args.predictions)
        scores, result = evaluate_references(rows, outputs)
        write_json(args.output, result)
        write_jsonl(str(args.output) + '.rows.jsonl', scores)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
