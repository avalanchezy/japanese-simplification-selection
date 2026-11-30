"""JADOS-Wikipedia official documents and an explicitly filtered segment task.

Segment references can still delete information within a sentence. They are
simplification references, NOT labels of complete factual preservation.
"""
import json
from collections import Counter
from pathlib import Path

from .data import audit_splits, normalize, write_json, write_jsonl


def alignment_indices(value):
    return [] if value == '' else [int(part) - 1 for part in str(value).split(',')]


def convert_jados(articles, split_info):
    by_title = {a['title']: a for a in articles}
    if len(by_title) != len(articles):
        raise ValueError('Duplicate article titles')
    titles = [t for group in split_info.values() for t in group]
    if len(titles) != len(set(titles)) or set(titles) != set(by_title):
        raise ValueError('Official split must cover every article exactly once')
    documents = {split: [] for split in split_info}
    segments = {split: [] for split in split_info}
    excluded = Counter()
    for split, selected in split_info.items():
        for title in selected:
            article = by_title[title]
            source = article['source_text']
            group = f'jados:{title}'
            base = {'group_id': group, 'domain': 'wikipedia', 'title': title,
                    'category': article.get('category'), 'critical_spans': [],
                    'critical_annotation': 'unavailable', 'difficulty': 'easy',
                    'provenance': {'dataset': 'JADOS-Wikipedia', 'version': '0.1.3',
                                   'official_split': split, 'license': 'CC-BY-SA-4.0'}}
            documents[split].append({**base, 'id': group, 'source': '\n'.join(source),
                'references': ['\n'.join(a['target_text']) for a in article['annotations']],
                'task': 'document_simplification', 'allows_content_deletion': True})
            refs = {}
            for annotator, annotation in enumerate(article['annotations']):
                if annotation['summarization_ids']:
                    excluded['summary_annotation'] += 1
                    continue
                alignment = [alignment_indices(v) for v in annotation['alignment_ids']]
                labels = annotation['simplification_labels']
                if len(alignment) != len(source) or len(labels) != len(source):
                    raise ValueError(f'Alignment length mismatch: {title}')
                owners = Counter(t for targets in alignment for t in targets)
                for index, (targets, label) in enumerate(zip(alignment, labels)):
                    if index == 0:
                        excluded['title'] += 1
                    elif source[index].strip().startswith('=='):
                        excluded['section_heading'] += 1
                    elif label == 'D':
                        excluded['deleted'] += 1
                    elif any(owners[t] > 1 for t in targets):
                        excluded['shared_target'] += 1
                    elif label == 'M':
                        excluded['merge_label'] += 1
                    elif not targets:
                        excluded['unmapped'] += 1
                    elif label not in ('E', 'S'):
                        excluded['other_operation'] += 1
                    else:
                        if any(t < 0 or t >= len(annotation['target_text']) for t in targets):
                            raise ValueError(f'Invalid target index: {title}/{index}')
                        target = '\n'.join(annotation['target_text'][t] for t in targets).strip()
                        if target and source[index].strip():
                            refs.setdefault(index, []).append((target, annotator, label, targets))
                        else:
                            excluded['empty'] += 1
            for index, entries in sorted(refs.items()):
                segments[split].append({**base, 'id': f'{group}:s{index}',
                    'source': source[index].strip(),
                    'references': list(dict.fromkeys(e[0] for e in entries)),
                    'reference_metadata': [{'annotator': e[1], 'operation': e[2],
                                            'target_indices': e[3]} for e in entries],
                    'source_index': index, 'task': 'aligned_segment_simplification',
                    'allows_content_deletion': True})
    report = {'documents': {k: len(v) for k, v in documents.items()},
              'segments_before_overlap_filter': {k: len(v) for k, v in segments.items()},
              'excluded': dict(excluded),
              'protocol': 'E/S only; no title, section heading, shared target, or annotation with extractive summarization; allow 1:N split; no gold-derived preservation conditions.'}
    return documents, segments, report


def row_texts(row):
    return {normalize(t) for t in [row['source'], *row['references']] if normalize(t)}


def exclude_overlaps(splits, external_texts=()):
    """Preserve tests; remove overlaps from dev and training, never reassign docs."""
    heldout = {normalize(t) for t in external_texts if normalize(t)}
    cleaned = {'test': list(splits['test'])}
    removed = []
    for row in splits['test']:
        heldout.update(row_texts(row))
    for split in ('valid', 'train'):
        cleaned[split] = []
        for row in splits[split]:
            if row_texts(row) & heldout:
                removed.append({'id': row['id'], 'split': split, 'reason': 'exact_normalized_source_or_reference_overlap'})
            else:
                cleaned[split].append(row)
        # All original dev texts are excluded from train, including removed dev.
        for row in splits[split]:
            heldout.update(row_texts(row))
    return cleaned, removed


def prepare_jados(raw_dir, output_dir, matcha_dir='data/discovery/text'):
    raw_dir, output_dir = Path(raw_dir), Path(output_dir)
    articles = json.loads((raw_dir/'wikipedia_v0.1.3.json').read_text(encoding='utf-8'))
    split_info = json.loads((raw_dir/'wikipedia_split_info.json').read_text(encoding='utf-8'))
    documents, segments, report = convert_jados(articles, split_info)
    external = []
    for suffix in ('comp', 'simp'):
        external.extend((Path(matcha_dir)/f'matcha__matcha.{suffix}').read_text(encoding='utf-8').splitlines())
    segments, removed = exclude_overlaps(segments, external)
    issues = audit_splits(segments)
    if issues:
        raise ValueError(f'Segment split overlaps remain: {issues[:5]}')
    for split in split_info:
        write_jsonl(output_dir/'documents'/f'{split}.jsonl', documents[split])
        write_jsonl(output_dir/'segments'/f'{split}.jsonl', segments[split])
    write_jsonl(output_dir/'removed-overlaps.jsonl', removed)
    report.update({'segments': {k: len(v) for k, v in segments.items()},
                   'segment_reference_counts': {k: sum(len(r['references']) for r in v) for k, v in segments.items()},
                   'segment_article_counts': {k: len({r['group_id'] for r in v}) for k, v in segments.items()},
                   'removed_overlap_counts': dict(Counter(r['split'] for r in removed)),
                   'segment_split_audit': issues,
                   'external_exclusion': 'All MATCHA source/reference rows, including Partial',
                   'document_protocol_note': 'Official documents preserved without segment exclusion; full-document training needs its own leakage audit before use.'})
    write_json(output_dir/'preparation.json', report)
    return report
