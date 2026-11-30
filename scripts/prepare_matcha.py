"""Prepare every official MATCHA Align pair for frozen external evaluation."""
from pathlib import Path
from collections import Counter
from jalab.data import write_json, write_jsonl, normalize


def main():
    root = Path('data/discovery/text')
    source = (root/'matcha__matcha.comp').read_text(encoding='utf-8').splitlines()
    target = (root/'matcha__matcha.simp').read_text(encoding='utf-8').splitlines()
    tags = (root/'matcha__matcha.tag').read_text(encoding='utf-8').splitlines()
    if len({len(source),len(target),len(tags)}) != 1:
        raise ValueError('MATCHA file line counts differ')
    rows = []
    groups = {}
    for line, (src,ref,tag) in enumerate(zip(source,target,tags),1):
        if tag.split()[0] != 'Align':
            continue
        group = groups.setdefault(normalize(src),f'matcha-source:{line}')
        rows.append({'id':f'matcha:{line}','group_id':group,'source':src,'references':[ref],
                     'domain':'travel','task':'aligned_segment_simplification',
                     'critical_spans':[],'critical_annotation':'unavailable',
                     'allows_content_deletion':True,'tag':tag,
                     'provenance':{'dataset':'MATCHA','version':'aa39ff6ae98f58c4af6cf2ff3cf73dc8307e7581',
                                   'line':line,'license':'CC-BY-NC-SA-4.0'},
                     'grouping_note':'Exact normalized source group, not article identity'})
    write_jsonl('data/processed/p04/matcha/test.jsonl',rows)
    write_json('data/processed/p04/matcha/preparation.json',
               {'n':len(rows),'source_groups':len(groups),'raw_lines':len(source),
                'tags':dict(Counter(r['tag'] for r in rows)),
                'use':'External test only, no fitting or threshold selection',
                'limitation':'Original article IDs unavailable; exact-source grouping does not ensure independent articles'})
    print('MATCHA Align',len(rows),'source groups',len(groups))


if __name__ == '__main__':
    main()
