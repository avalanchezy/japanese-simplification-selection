"""Refined P04 distribution figures from the frozen seed-42 release."""
from pathlib import Path
import json, zipfile, unicodedata
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pymupdf

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'source-data'
DATA.mkdir(exist_ok=True)
class ExtractedRelease:
    def read(self, name):
        return (ROOT.parent / name).read_bytes()

z = ExtractedRelease()


def jl(name):
    return [json.loads(x) for x in z.read(name).splitlines() if x.strip()]


def norm(t):
    return ''.join(unicodedata.normalize('NFKC', t).split())


COLORS = {
    'Full': '#6585B4',
    'Random': '#8D99AE',
    'Matched': '#139A93',
    'Joint': '#EE6352',
}
STYLES = {
    'Full': dict(lw=1.7, ls='-', zorder=2),
    'Random': dict(lw=1.6, ls=(0, (4, 2.2)), zorder=3),
    'Matched': dict(lw=1.8, ls='-', zorder=4),
    'Joint': dict(lw=2.15, ls='-', zorder=5),
}
METHODS = {'plain': 'Full', 'random': 'Random', 'lengthmatch': 'Matched', 'joint': 'Joint'}

plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 9.2,
    'axes.labelsize': 9.2,
    'axes.titlesize': 10.2,
    'xtick.labelsize': 8.8,
    'ytick.labelsize': 8.8,
    'axes.titleweight': 'bold',
    'axes.edgecolor': '#A7B1BE',
    'axes.linewidth': 0.75,
    'text.color': '#24344A',
    'axes.labelcolor': '#24344A',
    'xtick.color': '#526174',
    'ytick.color': '#526174',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'none',
    'legend.frameon': False,
    'figure.facecolor': 'white',
    'savefig.facecolor': 'white',
})


def save(fig, stem):
    for ext in ['pdf', 'svg', 'png']:
        fig.savefig(ROOT / f'{stem}.{ext}', dpi=260, bbox_inches='tight', pad_inches=0.07)
    plt.close(fig)


def clean(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#E6EBF1', linewidth=0.65)
    ax.set_axisbelow(True)


def ecdf(ax, values, label):
    v = np.sort(values)
    st = STYLES[label]
    ax.step(
        v,
        np.arange(1, len(v) + 1) / len(v),
        where='post',
        color=COLORS[label],
        label=label,
        lw=st['lw'],
        ls=st['ls'],
        zorder=st['zorder'],
    )


# ------------------------------------------------------------------
# Fig 2: selection-distributions
# ------------------------------------------------------------------
selection = jl('runs/p04/selection/group-features.jsonl')
resource = pd.DataFrame(jl('runs/p04/lengthmatch-selection/group-features.jsonl'))
resource = resource.merge(
    pd.DataFrame(selection)[['id', 'cosine', 'bleu', 'joint']],
    on='id',
    validate='one_to_one',
)
manifest = json.loads(z.read('data/processed/p04/selection/selection-manifest.json'))
random_ids = set(manifest['subsets']['random-s42']['selected_ids'])
resource['random_selected'] = resource.id.isin(random_ids)
resource[
    [
        'id', 'source_length', 'mean_ratio', 'n_references',
        'cosine', 'bleu', 'joint',
        'joint_selected', 'lengthmatch_selected', 'random_selected',
    ]
].to_csv(DATA / 'training-selection.csv', index=False)

fig, axs = plt.subplots(2, 2, figsize=(7.1, 4.35), layout='constrained')
specs = [
    ('source_length', '(a) Source length', 'Normalized source characters', (0, 260)),
    ('mean_ratio', '(b) Reference compression', 'Mean reference/source ratio', (0, 1.6)),
    ('cosine', '(c) Semantic proximity', 'LaBSE cosine similarity', (0.3, 1.0)),
    ('bleu', '(d) Surface overlap', 'Sentence BLEU / 100', (0, 1.0)),
]
masks = [
    ('Full', np.ones(len(resource), dtype=bool)),
    ('Random', resource.random_selected),
    ('Matched', resource.lengthmatch_selected),
    ('Joint', resource.joint_selected),
]
for ax, (field, title, xlabel, xlim) in zip(axs.flat, specs):
    for label, mask in masks:
        ecdf(ax, resource.loc[mask, field].to_numpy(), label)
    ax.set(title=title, xlabel=xlabel, ylabel='Cumulative fraction', xlim=xlim, ylim=(0, 1.03))
    clean(ax)
    if field == 'bleu':
        joint_max = float(resource.loc[resource.joint_selected, 'bleu'].max())
        ax.axvline(joint_max, color='#EE6352', lw=0.95, ls=':', alpha=0.85, zorder=1)
        ax.text(
            joint_max + 0.02, 0.14, f'Joint max\n({joint_max:.2f})',
            fontsize=8.0, color='#C94334', ha='left', va='bottom',
        )

handles, labels = axs[0, 0].get_legend_handles_labels()
fig.legend(
    handles, labels,
    loc='outside upper center',
    ncol=4,
    fontsize=9.2,
    columnspacing=1.8,
    handlelength=2.2,
)
save(fig, 'selection-distributions')

# ------------------------------------------------------------------
# Fig 4: output-distributions
# ------------------------------------------------------------------
records = []
category_names = ['Copy', 'Shorter\nrewrite', 'Other\nrewrite']
for domain in ['jados', 'matcha']:
    for method, label in METHODS.items():
        for row in jl(f'runs/p04/final/{domain}/{method}.jsonl'):
            s, p = norm(row['source']), norm(row['prediction'])
            ratio = len(p) / max(1, len(s))
            category = 0 if p == s else 1 if len(p) < len(s) else 2
            records.append(dict(domain=domain, method=method, label=label, id=row['id'], length_ratio=ratio, category=category))

outputs = pd.DataFrame(records)
outputs.to_csv(DATA / 'output-behavior.csv', index=False)

fig, axs = plt.subplots(
    2, 2, figsize=(7.1, 4.95),
    layout='constrained',
    gridspec_kw={'height_ratios': [0.95, 1.15]},
)
transition_data = []
cmap = LinearSegmentedColormap.from_list('coral', ['#FFF9F6', '#FBD3BF', '#EE6352'])

for col, domain in enumerate(['jados', 'matcha']):
    ax = axs[0, col]
    for method, label in METHODS.items():
        vals = outputs[(outputs.domain == domain) & (outputs.method == method)].length_ratio.to_numpy()
        ecdf(ax, vals, label)
    ax.axvline(1.0, color='#8795A8', lw=0.85, ls=(0, (3, 3)), zorder=0)
    ax.set(
        title=f'({"ab"[col]}) {domain.upper()} output length',
        xlabel='Normalized output/source ratio',
        ylabel='Cumulative fraction',
        xlim=(0, 1.8),
        ylim=(0, 1.03),
    )
    clean(ax)
    if col == 0:
        ax.legend(loc='upper left', fontsize=8.6, handlelength=2.0, labelspacing=0.35)

    a = outputs[(outputs.domain == domain) & (outputs.method == 'lengthmatch')].set_index('id')
    b = outputs[(outputs.domain == domain) & (outputs.method == 'joint')].set_index('id')
    assert set(a.index) == set(b.index)
    matrix = np.zeros((3, 3), dtype=int)
    for ident in a.index:
        matrix[int(a.loc[ident, 'category']), int(b.loc[ident, 'category'])] += 1

    ax = axs[1, col]
    percent = matrix / matrix.sum() * 100
    ax.pcolormesh(
        np.arange(4) - 0.5,
        np.arange(4) - 0.5,
        percent,
        cmap=cmap,
        vmin=0,
        vmax=65,
        shading='flat',
        edgecolors='white',
        linewidth=1.8,
    )
    ax.set_ylim(2.5, -0.5)
    for i in range(3):
        for j in range(3):
            ax.text(
                j, i, f'{percent[i, j]:.1f}%\n(n={matrix[i, j]:,})',
                ha='center', va='center', fontsize=9.1,
                fontweight='bold' if percent[i, j] >= 20 else 'normal',
                color='#5A2C25' if percent[i, j] < 45 else 'white',
            )
            transition_data.append(dict(
                domain=domain,
                matched_category=category_names[i].replace('\n', ' '),
                joint_category=category_names[j].replace('\n', ' '),
                n=int(matrix[i, j]),
                percent=float(percent[i, j]),
            ))
    ax.set(
        title=f'({"cd"[col]}) {domain.upper()} paired transitions',
        xticks=range(3), yticks=range(3),
        xticklabels=category_names, yticklabels=category_names,
        xlabel='Joint', ylabel='Matched',
    )
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)

pd.DataFrame(transition_data).to_csv(DATA / 'paired-transitions.csv', index=False)
save(fig, 'output-distributions')

# ------------------------------------------------------------------
# Fig 5: expert-distributions
# ------------------------------------------------------------------
ratings = (
    jl('runs/p04/final-human/expert-confirmed-20260926/normalized-records.jsonl')
    + jl('runs/p04/final-human/additional-v2-20260926/normalized-additional-records.jsonl')
)
counts = []
fig, axs = plt.subplots(2, 2, figsize=(7.6, 4.55), layout='constrained')
for r, axis in enumerate(['D', 'B']):
    for c, domain in enumerate(['jados', 'matcha']):
        ax = axs[r, c]
        palette = ['#E6EBF2', '#8FCACD', '#139A93'] if axis == 'B' else ['#E6EBF2', '#F8B6A2', '#EE6352']
        left = np.zeros(3)
        for score in [0, 1, 2]:
            ns = [sum(x['domain'] == domain and x['method'] == m and x['scores'][axis] == score for x in ratings) for m in ['plain', 'lengthmatch', 'joint']]
            totals = [sum(x['domain'] == domain and x['method'] == m for x in ratings) for m in ['plain', 'lengthmatch', 'joint']]
            assert totals == [120, 120, 120]
            pct = np.array(ns) / np.array(totals) * 100
            ax.barh([2, 1, 0], pct, left=left, height=0.50, color=palette[score], label=str(score), edgecolor='white', linewidth=0.9)
            for i, (n, p) in enumerate(zip(ns, pct)):
                y = 2 - i
                cx = left[i] + p / 2
                if p >= 9.0:
                    ax.text(cx, y, f'{p:.1f}%', va='center', ha='center', fontsize=8.4, color='#24344A' if score < 2 else 'white')
                elif p > 0:
                    # Clean callout neatly above narrow bar segment
                    if left[i] == 0:
                        ha, tx = 'left', 0.3
                    elif left[i] + p >= 99.5:
                        ha, tx = 'right', 99.7
                    else:
                        ha, tx = 'left', left[i] + 3.2
                    ax.text(
                        tx, y + 0.29, f'{p:.1f}%',
                        va='bottom', ha=ha, fontsize=7.6,
                        color='#C94334' if (axis == 'D' and score == 2) else ('#0E7C76' if (axis == 'B' and score == 1) else '#526174'),
                        fontweight='bold' if score == 2 else 'normal',
                    )
                counts.append(dict(domain=domain, axis=axis, method=['plain', 'lengthmatch', 'joint'][i], score=score, n=n, denominator=120, percent=p))
            left += pct
        ax.set(
            yticks=[2, 1, 0], yticklabels=['Full', 'Matched', 'Joint'],
            xlim=(0, 100), ylim=(-0.55, 2.74),
            xticks=[0, 25, 50, 75, 100],
            xlabel='Share of expert ratings (%)',
        )
        ax.set_title(
            f'({"abcd"[r * 2 + c]}) {domain.upper()} · ' + ('Simplification D' if axis == 'D' else 'Content B'),
            loc='left', pad=18,
        )
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
        if c == 1:
            ax.legend(
                ncol=3, loc='lower right', bbox_to_anchor=(1.01, 1.06),
                fontsize=8.5, handlelength=1.0, columnspacing=0.65, borderaxespad=0,
            )

pd.DataFrame(counts).to_csv(DATA / 'expert-rating-distributions.csv', index=False)
save(fig, 'expert-distributions')

summary = {
    'source_groups': len(resource),
    'joint_groups': int(resource.joint_selected.sum()),
    'matched_groups': int(resource.lengthmatch_selected.sum()),
    'random_groups': int(resource.random_selected.sum()),
    'output_rows': len(outputs),
    'expert_ratings': len(ratings),
    'transitions': transition_data,
}
(ROOT / 'visualization-summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
print(json.dumps({k: v for k, v in summary.items() if k != 'transitions'}, indent=2))
