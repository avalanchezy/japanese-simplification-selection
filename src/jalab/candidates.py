"""Assemble a shared, unfiltered candidate pool for controlled reranking."""


def assemble_candidate_pool(sources, runs):
    expected = {row['id'] for row in sources}
    indexed = []
    for run in runs:
        by_id = {row['id']: row for row in run}
        if len(by_id) != len(run) or set(by_id) != expected:
            raise ValueError('Every candidate run must have the same unique source IDs')
        indexed.append(by_id)
    return [{name: row[name] for name in ('id', 'group_id', 'source')} | {
        'candidates': [
            {'candidate_id': i, **{key: value for key, value in run[row['id']].items()
                                  if key not in ('id', 'group_id', 'source', 'references')}}
            for i, run in enumerate(indexed)
        ]
    } for row in sources]
