"""Reference similarity and lexical diagnostics, not human simplification scores."""
from statistics import mean
import numpy as np
from sacrebleu.metrics import CHRF

from .data import normalize
from .metrics import evaluate


def evaluate_references(rows, outputs):
    scores, summary = evaluate(rows, outputs)
    if any(not row.get('references') for row in rows):
        raise ValueError('Reference evaluation requires nonempty references for every row')
    predictions = {r['id']: r['prediction'] for r in outputs}
    metric = CHRF(char_order=6, word_order=0, beta=2)
    width = max(len(row['references']) for row in rows)
    streams = [[row['references'][i] if i < len(row['references']) else None for row in rows]
               for i in range(width)]
    corpus = metric.corpus_score([predictions[r['id']] for r in rows], streams)
    signature = str(metric.get_signature())
    for row, score in zip(rows, scores):
        prediction = predictions[row['id']]
        score['chrf_sentence'] = metric.sentence_score(prediction, row['references']).score
        score['reference_exact_match'] = float(any(normalize(prediction) == normalize(r) for r in row['references']))
    summary.update({'chrf': corpus.score, 'chrf_signature': signature,
                    'mean_sentence_chrf': mean(s['chrf_sentence'] for s in scores),
                    'reference_exact_match': mean(s['reference_exact_match'] for s in scores),
                    'interpretation': 'chrF is reference character overlap, not simplicity or semantic factuality. Number/negation loss is a lexical diagnostic, not factual error; valid simplifications may delete details. No human evaluation performed.'})
    return scores, summary


def evaluate_formal(rows, outputs, reference_width):
    from .sari import sari_sentence_statistics, score_sari_statistics, EASSE_REVISION
    from importlib.metadata import version
    scores, summary = evaluate_references(rows, outputs)
    predictions = {r['id']:r for r in outputs}
    width = max(len(r['references']) for r in rows)
    streams = [[r['references'][i] if i < len(r['references']) else None for r in rows] for i in range(width)]
    chrf = CHRF(char_order=6, word_order=0, beta=2)
    chrf_stats = chrf._extract_corpus_statistics([predictions[r['id']]['prediction'] for r in rows], streams)
    for row, score, raw_chrf in zip(rows, scores, chrf_stats):
        score['sari_statistics'] = sari_sentence_statistics(row['source'], predictions[row['id']]['prediction'],
                                                          row['references'], reference_width=reference_width)
        score['chrf_statistics'] = list(raw_chrf)
        score['finish_reason'] = predictions[row['id']].get('finish_reason')
    statistics = [s['sari_statistics'] for s in scores]
    result = score_sari_statistics(statistics)
    summary.update({'sari':result['sari'], 'sari_add':result['add'], 'sari_keep':result['keep'],
                    'sari_delete':result['delete'],
                    'sari_del_precision_variant':score_sari_statistics(statistics,deletion_f1=False)['sari'],
                    'sari_signature':{'implementation':'EASSE-corpus','revision':EASSE_REVISION,
                                      'deletion':'F1','reference_width':reference_width,
                                      'tokenizer':'fugashi-surface','fugashi':version('fugashi'),
                                      'dictionary':'unidic-lite','dictionary_version':version('unidic-lite'),
                                      'normalization':'NFKC, collapsed whitespace; keep punctuation and case'},
                    'copy_rate':summary['unchanged']})
    known_stops = [s for s in scores if s['finish_reason'] is not None]
    summary['limit_metadata_coverage'] = len(known_stops)/len(scores)
    summary['limit_rate'] = mean(s['finish_reason']=='length' for s in known_stops) if known_stops else None
    summary['interpretation'] += ' SARI measures reference-supported edits under the recorded Japanese tokenization; it is not a human readability or factuality score.'
    return scores, summary


_OPS = ('add','keep','delete')
_COUNTS = ('correct','predicted','reference')


def _statistics_array(row):
    return np.asarray([[row['sari_statistics'][op][count] for count in _COUNTS] for op in _OPS],dtype=np.float64)


def paired_corpus_bootstrap(a, b, seed=42, n_resamples=2000):
    """Sample article groups, aggregate sufficient counts, recompute corpus scores."""
    from .sari import score_sari_statistics
    aa, bb = {r['id']:r for r in a}, {r['id']:r for r in b}
    if len(aa)!=len(a) or len(bb)!=len(b) or aa.keys()!=bb.keys():
        raise ValueError('Paired corpus bootstrap requires unique matching IDs')
    groups = {}
    for key in sorted(aa):
        group = aa[key].get('group_id',key)
        if group != bb[key].get('group_id',key):
            raise ValueError('Paired group IDs differ')
        groups.setdefault(group,[]).append(key)
    if not groups or n_resamples < 1:
        raise ValueError('Nonempty groups and positive n_resamples required')
    sari, chrf = [], []
    for records in (aa,bb):
        sari.append(np.stack([sum((_statistics_array(records[k]) for k in keys)) for keys in groups.values()]))
        chrf.append(np.stack([sum((np.asarray(records[k]['chrf_statistics'],dtype=np.float64) for k in keys)) for keys in groups.values()]))
    metric = CHRF(char_order=6,word_order=0,beta=2)

    def compute(s, c):
        raw = {op:{count:s[i,j].tolist() for j,count in enumerate(_COUNTS)} for i,op in enumerate(_OPS)}
        return np.array([score_sari_statistics([raw])['sari'],metric._compute_score_from_stats(c.tolist()).score])

    point = compute(sari[1].sum(0),chrf[1].sum(0))-compute(sari[0].sum(0),chrf[0].sum(0))
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_resamples):
        indices = rng.integers(0,len(groups),len(groups))
        deltas.append(compute(sari[1][indices].sum(0),chrf[1][indices].sum(0))-
                      compute(sari[0][indices].sum(0),chrf[0][indices].sum(0)))
    intervals = np.quantile(deltas,[.025,.975],axis=0)
    result = {'n_pairs':len(a),'n_groups':len(groups),'seed':seed,'n_resamples':n_resamples,
              'method':'paired percentile group bootstrap; corpus scores recomputed from additive counts'}
    for i, name in enumerate(('sari','chrf')):
        result[name] = {'delta_b_minus_a':float(point[i]),'ci95':intervals[:,i].tolist()}
    return result
