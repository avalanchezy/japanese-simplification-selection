"""Restore the three frozen seed-42 half-data subsets by their published IDs."""
import json
from pathlib import Path
from jalab.data import load_jsonl, write_jsonl

root = Path('data/processed/p04/selection')
train = load_jsonl('data/processed/p04/segments/train.jsonl')
selection = json.loads((root / 'selection-manifest.json').read_text('utf-8'))
matched = json.loads(Path('runs/p04/lengthmatch-selection/manifest.json').read_text('utf-8'))
ids = {name: set(selection['subsets'][name]['selected_ids']) for name in ('joint', 'random-s42')}
ids['lengthmatch-s42'] = set(matched['selected_ids'])
for name, selected in ids.items():
    rows = [row for row in train if row['id'] in selected]
    if len(rows) != 1679 or len(selected) != 1679:
        raise ValueError(f'Expected 1679 source groups for {name}')
    write_jsonl(root / f'train-{name}.jsonl', rows)
    print(name, len(rows), sum(len(row['references']) for row in rows))
