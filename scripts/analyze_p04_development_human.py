"""Read this 72-item development rating pack; preserve originals and missingness."""

import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import posixpath
import re
from statistics import mean
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from jalab.data import write_json, write_jsonl


DIMENSIONS = 'ABCDE'
LEVELS = {d: list(range(3)) if d in 'ABD' else list(range(1, 6)) for d in DIMENSIONS}
RATERS = ('R01', 'R02')
PLAIN = 'plain-sft-s42'
HEADERS = ['記録ID', 'ラウンド', '原文', '出力', 'A 支持\n0–2/U', 'B 十分さ\n0–2/U',
           'C 読みやすさ\n1–5/U', 'D 平易化\n0–2/U', 'E 自然さ\n1–5/U',
           '問題タグ', '理由・原文と出力の該当箇所', 'Uの理由・補足', '所要分数']
NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
      'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}


def _text(element):
    # Shared/inline rich text, excluding Japanese phonetic annotations (rPh).
    if element is None:
        return ''
    return ''.join((child.text or '') if child.tag == '{' + NS['m'] + '}t'
                   else ''.join(t.text or '' for t in child.findall('m:t', NS))
                   if child.tag == '{' + NS['m'] + '}r' else '' for child in element)


def read_cells(path):
    """Read only the two issued sheets, without calculating formulas or editing."""
    with ZipFile(path) as archive:
        strings = []
        if 'xl/sharedStrings.xml' in archive.namelist():
            strings = [_text(si) for si in ET.fromstring(archive.read('xl/sharedStrings.xml'))]
        relationships = {rel.attrib['Id']: rel.attrib['Target'] for rel in
                         ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))}
        sheets = {}
        for sheet in ET.fromstring(archive.read('xl/workbook.xml')).findall('m:sheets/m:sheet', NS):
            if sheet.attrib['name'] not in ('採点', '説明'):
                continue
            target = relationships[sheet.attrib['{' + NS['r'] + '}id']]
            target = target.lstrip('/') if target.startswith('/') else posixpath.normpath(posixpath.join('xl', target))
            cells = {}
            for cell in ET.fromstring(archive.read(target)).findall('.//m:sheetData/m:row/m:c', NS):
                if cell.find('m:f', NS) is not None:
                    raise ValueError(f'Formula cell is not an original entered rating: {cell.attrib["r"]}')
                kind = cell.attrib.get('t', 'n')
                value_node = cell.find('m:v', NS)
                value = value_node.text if value_node is not None else None
                if kind == 's':
                    value = strings[int(value)]
                elif kind == 'inlineStr':
                    value = _text(cell.find('m:is', NS))
                elif kind == 'b':
                    value = value == '1'
                cells[cell.attrib['r']] = value
            sheets[sheet.attrib['name']] = cells
    if set(sheets) != {'採点', '説明'}:
        raise ValueError('Expected the issued 採点 and 説明 worksheets')
    return sheets


def rating(value, dimension):
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, bool):
        raise ValueError(f'Boolean is not a {dimension} rating')
    value = str(value).strip()
    if value == 'U':
        return 'U'
    try:
        numeric = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f'Invalid {dimension} rating: {value!r}') from exc
    if not numeric.is_finite() or numeric != numeric.to_integral_value() or int(numeric) not in LEVELS[dimension]:
        raise ValueError(f'Out-of-range {dimension} rating: {value!r}')
    return int(numeric)


def issued_design(payload, organizer):
    packs = {pack['rater']: {r['record_id']: r for r in pack['records']} for pack in payload['packs']}
    key = {row['record_id']: row for row in organizer['records']}
    if (set(packs) != set(RATERS) or len(payload['packs']) != 2
            or len(key) != len(organizer['records'])):
        raise ValueError('Expected two issued raters and unique organizer IDs')
    for pack in payload['packs']:
        if len(packs[pack['rater']]) != len(pack['records']) or set(packs[pack['rater']]) != set(key):
            raise ValueError('Issued IDs and organizer key differ or contain duplicates')
    combinations = [(r['source_id'], r['method']) for r in key.values()]
    if len(set(combinations)) != len(combinations):
        raise ValueError('Duplicate source-method mapping')
    for record_id, mapping in key.items():
        first, second = (packs[r][record_id] for r in RATERS)
        if first['source'] != second['source'] or first['output'] != second['output'] or first['source'] != mapping['source']:
            raise ValueError('Issued source/output text and organizer key disagree')
    return packs, key


def import_workbook(path, rater, payload, organizer):
    packs, key = issued_design(payload, organizer)
    sheets = read_cells(path)
    if sheets['説明'].get('B1') != f'評価の基準 — {rater}':
        raise ValueError(f'Workbook rater title does not match {rater}')
    cells = sheets['採点']
    if [cells.get(f'{column}1') for column in 'ABCDEFGHIJKLM'] != HEADERS:
        raise ValueError('Rating sheet headers differ from the issued template')
    row_numbers = sorted({int(re.fullmatch(r'[A-Z]+(\d+)', address).group(1)) for address in cells} - {1})
    records, seen = [], set()
    for row_number in row_numbers:
        raw = {column: cells.get(f'{column}{row_number}') for column in 'ABCDEFGHIJKLM'}
        if all(value is None or value == '' for value in raw.values()):
            continue
        record_id = raw['A']
        if record_id not in packs[rater] or record_id in seen:
            raise ValueError(f'Unknown or duplicate ID for {rater}: {record_id}')
        seen.add(record_id)
        issued = packs[rater][record_id]
        if raw['C'] != issued['source'] or raw['D'] != issued['output']:
            raise ValueError(f'Source/output text was changed: {rater}/{record_id}')
        try:
            round_matches = Decimal(str(raw['B'])) == issued['round']
        except InvalidOperation:
            round_matches = False
        if not round_matches:
            raise ValueError(f'Issued round differs: {rater}/{record_id}')
        raw_scores = {dimension: raw[column] for dimension, column in zip(DIMENSIONS, 'EFGHI')}
        scores = {dimension: rating(value, dimension) for dimension, value in raw_scores.items()}
        mapping = key[record_id]
        records.append(dict(rater_id=rater, record_id=record_id, round=issued['round'],
            source=raw['C'], output=raw['D'], source_id=mapping['source_id'], group_id=mapping['group_id'],
            method=mapping['method'], scores=scores, raw_scores=raw_scores,
            tags=raw['J'], reason=raw['K'], notes=raw['L'], minutes=raw['M'],
            worksheet_row=row_number, workbook=str(path)))
    if seen != set(packs[rater]):
        raise ValueError(f'Missing issued rows for {rater}; keep all rows and leave unanswered scores blank')
    return records


def linear_kappa(pairs, levels):
    if not pairs:
        return None
    width, n = max(levels) - min(levels), len(pairs)
    left, right = Counter(a for a, b in pairs), Counter(b for a, b in pairs)
    observed = sum(abs(a-b) / width for a, b in pairs) / n
    expected = sum(left[a] * right[b] * abs(a-b) / width for a in levels for b in levels) / n**2
    return 1 - observed / expected if expected else None


def distribution(values, dimension):
    numeric = [v for v in values if isinstance(v, int)]
    unknown, blank = values.count('U'), values.count(None)
    counts = {str(level): numeric.count(level) for level in LEVELS[dimension]}
    answered = len(numeric) + unknown
    return dict(expected=len(values), numeric=len(numeric), U=unknown, blank=blank,
        numeric_levels=counts,
        numeric_level_rates={k: n / len(numeric) if numeric else None for k, n in counts.items()},
        numeric_mean=mean(numeric) if numeric else None,
        U_rate_among_answered=unknown / answered if answered else None)


def agreement(pairs, dimension):
    answered = [(a,b) for a,b in pairs if a is not None and b is not None]
    numeric = [(a,b) for a,b in pairs if isinstance(a,int) and isinstance(b,int)]
    same = sum(a == b for a,b in answered)
    numeric_same = sum(a == b for a,b in numeric)
    return dict(expected_pairs=len(pairs), answered_pairs=len(answered), numeric_pairs=len(numeric),
        pairs_with_U=sum('U' in pair for pair in answered), pairs_with_blank=len(pairs)-len(answered),
        exact_matches_answered=same, exact_rate_answered=same / len(answered) if answered else None,
        exact_matches_numeric=numeric_same, exact_rate_numeric=numeric_same / len(numeric) if numeric else None,
        linear_weighted_kappa=linear_kappa(numeric, LEVELS[dimension]))


def summarize(records):
    paired = {r: {row['record_id']: row for row in records if row['rater_id'] == r} for r in RATERS}
    if paired['R01'].keys() != paired['R02'].keys() or sum(map(len, paired.values())) != len(records):
        raise ValueError('Expected unique paired issued rows from both raters')
    ids = list(paired['R01'])
    methods = sorted({row['method'] for row in records})
    method_stats, method_agreement = {}, {}
    for method in methods:
        selected = [row for row in records if row['method'] == method]
        method_stats[method] = dict(
            dimensions={d: distribution([row['scores'][d] for row in selected], d) for d in DIMENSIONS},
            raters={r: {d: distribution([row['scores'][d] for row in selected if row['rater_id']==r],d)
                        for d in DIMENSIONS} for r in RATERS})
        selected_ids = [rid for rid in ids if paired['R01'][rid]['method'] == method]
        method_agreement[method] = {d: agreement([(paired['R01'][rid]['scores'][d], paired['R02'][rid]['scores'][d])
                                                  for rid in selected_ids],d) for d in DIMENSIONS}
    overall = {d: agreement([(paired['R01'][rid]['scores'][d],paired['R02'][rid]['scores'][d])
                             for rid in ids], d) for d in DIMENSIONS}
    complete_rows = [rid for rid in ids if all(paired[r][rid]['scores'][d] is not None for r in RATERS for d in DIMENSIONS)]
    exact_rows = sum(paired['R01'][rid]['scores'] == paired['R02'][rid]['scores'] for rid in complete_rows)
    by_source = {(row['source_id'], row['method'], row['rater_id']): row for row in records}
    sources = sorted({row['source_id'] for row in records})
    against_plain = {}
    for method in methods:
        if method == PLAIN:
            continue
        against_plain[method] = {}
        for dimension in DIMENSIONS:
            outcomes = Counter()
            eligible_sources = []
            for source_id in sources:
                values = [by_source.get((source_id,m,r),{}).get('scores',{}).get(dimension)
                          for m in (PLAIN,method) for r in RATERS]
                if not all(isinstance(v,int) for v in values):
                    continue
                delta = (values[2]+values[3]-values[0]-values[1])/2
                outcomes['win' if delta > 0 else 'loss' if delta < 0 else 'tie'] += 1
                eligible_sources.append(source_id)
            n = len(eligible_sources)
            against_plain[method][dimension] = dict(source_population=len(sources), source_denominator=n,
                excluded_sources=len(sources)-n, eligible_source_ids=eligible_sources,
                **{name: outcomes[name] for name in ('win','tie','loss')},
                **{name+'_rate': outcomes[name]/n if n else None for name in ('win','tie','loss')})
    queue = []
    for rid in ids:
        responses = {r: paired[r][rid] for r in RATERS}
        all_values = [row['scores'][d] for row in responses.values() for d in DIMENSIONS]
        reasons = []
        differences = [d for d in DIMENSIONS if responses['R01']['scores'][d] != responses['R02']['scores'][d]]
        if differences:
            reasons.append('rating_difference_for_discussion')
        if 'U' in all_values:
            reasons.append('unknown_rating')
        if any(v is not None for v in all_values) and None in all_values:
            reasons.append('incomplete_ratings')
        if any(row['scores'][d] in (0, 1) for row in responses.values() for d in ('A', 'B')):
            reasons.append('reported_support_or_sufficiency_issue')
        if any(row.get('tags') is not None and str(row['tags']).strip() not in ('', 'なし')
               for row in responses.values()):
            reasons.append('reported_problem_tag')
        if any(str(row.get(field) or '').strip() for row in responses.values() for field in ('reason','notes')):
            reasons.append('free_text_for_human_review')
        if responses['R01']['tags'] != responses['R02']['tags']:
            reasons.append('tags_differ_for_manual_review')
        if reasons:
            queue.append(dict(record_id=rid, reasons=reasons, differing_dimensions=differences,
                              responses=responses, adjudicated=False))
    values = [row['scores'][d] for row in records for d in DIMENSIONS]
    answered = sum(v is not None for v in values)
    summary = dict(stage='development_human_pilot_descriptive_import',
        status='pending' if not answered else 'partial' if None in values else 'complete_responses',
        source_groups=len(sources), anonymous_items=len(ids), expected_rater_records=len(records),
        imported_workbook_rows=len(records), records_with_any_rating=sum(any(v is not None for v in row['scores'].values()) for row in records),
        expected_score_cells=len(values), answered_score_cells=answered,
        numeric_score_cells=sum(isinstance(v,int) for v in values), U_score_cells=values.count('U'), blank_score_cells=values.count(None),
        methods=method_stats, agreement=dict(overall=overall, methods=method_agreement,
            full_row=dict(fully_answered_pairs=len(complete_rows), exact_matches=exact_rows,
                          exact_rate=exact_rows/len(complete_rows) if complete_rows else None)),
        against_plain=against_plain, discussion_items=len(queue), adjudicated=False,
        overall_score_computed=False, significance_tests_performed=False,
        interpretation='Descriptive DEV pilot, at most 24 independent source articles; 144 rating records are not independent samples. Import does not verify human identity or independence.')
    return summary, queue


def write_report(path, summary):
    def value(number):
        return 'null' if number is None else f'{number:.4f}'
    provenance = summary['provenance']
    lines = ['# P04 开发评分导入（组织者使用）', '',
        f"状态：{summary['status']}。来源声明：{provenance['category']}；程序仅转录操作者说明，不自动验证评审身份或独立性。",
        f"操作者补充：{provenance['operator_note'] or '未提供'}", '',
        f"{summary['source_groups']} 个源、{summary['anonymous_items']} 个匿名输出、{summary['imported_workbook_rows']} 行工作簿；有评分记录 {summary['records_with_any_rating']} 行。",
        f"数字格 {summary['numeric_score_cells']}，U {summary['U_score_cells']}，空白 {summary['blank_score_cells']}。空白不视为0或U。"]
    if summary['status'] == 'pending':
        lines += ['', '尚无本批评分。此次只验证材料与导入合同，不构成真实回收或方法效果结论。']
    lines += ['', '| 方法 | 维度 | numeric / U / blank | 数字等级计数 | 该维数字均值 |', '|---|---|---|---|---:|']
    for method, data in summary['methods'].items():
        for d, stat in data['dimensions'].items():
            lines.append(f"| {method} | {d} | {stat['numeric']} / {stat['U']} / {stat['blank']} | {json.dumps(stat['numeric_levels'])} | {value(stat['numeric_mean'])} |")
    lines += ['', '每位评审的分布与各方法一致率均保存在 summary.json。以下一致率按同一匿名ID配对；双方空白从分母排除，U只进入非空一致率，κ只用双方numeric。', '',
        '| 维度 | 双方非空配对 | 完全一致率（含U） | 双方numeric配对 | 线性加权κ |', '|---|---:|---:|---:|---:|']
    for d, stat in summary['agreement']['overall'].items():
        lines.append(f"| {d} | {stat['answered_pairs']} | {value(stat['exact_rate_answered'])} | {stat['numeric_pairs']} | {value(stat['linear_weighted_kappa'])} |")
    full = summary['agreement']['full_row']
    lines += ['', f"双方五维均非空的整行配对 {full['fully_answered_pairs']}；整行完全一致率 {value(full['exact_rate'])}。期望分歧为0时κ为null，不强行写1。", '',
        '| 相对plain的方法 | 维度 | 合格源分母 | win / tie / loss |', '|---|---|---:|---|']
    for method, dims in summary['against_plain'].items():
        for d, stat in dims.items():
            lines.append(f"| {method} | {d} | {stat['source_denominator']} / {stat['source_population']} | {stat['win']} / {stat['tie']} / {stat['loss']} |")
    lines += ['', '每源两方法×两评审该维全numeric才进入win/tie/loss，以各方法两评分的均值比较；最大24源，不能把144份评分当独立样本。未合成总分、填补评分、裁决或做显著性检验。',
        f"人工讨论队列 {summary['discussion_items']} 项，保留两份原始说明。文字差异不自动判错。所有原工作簿与旧校准数据只读保留。", '']
    Path(path).write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--r01', required=True)
    parser.add_argument('--r02', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--provenance', required=True, choices=['template-check','unconfirmed-return','user-confirmed-independent'])
    parser.add_argument('--provenance-note', default='')
    parser.add_argument('--payload', default='runs/p04/development-human-pilot/blinded-payload.json')
    parser.add_argument('--key', default='runs/p04/development-human-pilot/ORGANIZER-KEY.json')
    args = parser.parse_args()
    root = Path(args.output)
    if (root/'summary.json').exists():
        raise FileExistsError('Use a new output directory to preserve previous imports')
    payload = json.loads(Path(args.payload).read_text(encoding='utf-8'))
    key = json.loads(Path(args.key).read_text(encoding='utf-8'))
    records = import_workbook(args.r01,'R01',payload,key) + import_workbook(args.r02,'R02',payload,key)
    if len(records) != 144 or len({r['source_id'] for r in records}) != 24 or len({r['method'] for r in records}) != 3:
        raise ValueError('Expected this 24-source, three-method, two-rater pack')
    summary, queue = summarize(records)
    if args.provenance == 'template-check' and summary['answered_score_cells']:
        raise ValueError('template-check requires blank score cells; entered scores need explicit return provenance')
    summary.update(provenance=dict(category=args.provenance, operator_note=args.provenance_note,
                                  identity_or_independence_verified_by_importer=False),
                   inputs=dict(r01=args.r01,r02=args.r02,payload=args.payload,key=args.key))
    root.mkdir(parents=True, exist_ok=True)
    write_jsonl(root/'normalized-records.jsonl',records)
    write_jsonl(root/'discussion-queue.jsonl',queue)
    write_report(root/'report.md',summary)
    write_json(root/'summary.json',summary)
    print(json.dumps({k:summary[k] for k in ('status','imported_workbook_rows','records_with_any_rating','numeric_score_cells','U_score_cells','blank_score_cells','discussion_items')},ensure_ascii=False))
    return 0 if summary['status'] == 'complete_responses' else 2


if __name__ == '__main__':
    raise SystemExit(main())
