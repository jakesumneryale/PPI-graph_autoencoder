"""Figures for the preliminary cohort-size slides (defense-deck style).
    python3 make_figures.py -> figures/*.png"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'text.usetex': True, 'font.family': 'serif',
                     'font.serif': ['Computer Modern Roman'], 'font.size': 22})
import pandas as pd

A = Path(__file__).resolve().parent.parent / 'cohort_size_comparison_analysis'
FIG = Path(__file__).resolve().parent / 'figures'; FIG.mkdir(exist_ok=True)
CB = ['#0072B2', '#56B4E9', '#009E73', '#D55E00', '#CC79A7']

def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / name, dpi=300); plt.close(fig); print('wrote', name)

# best-so-far validation MSE per epoch, 3 seeds per arm
m = pd.read_csv(A / 'matched_epoch_validation.csv')
fig, ax = plt.subplots(figsize=(6.6, 4.8))
for arm, c, lab in [('batch1_cohort', 'gray', 'batch-1 cohort (285)'), ('full_cohort', 'black', 'full cohort (436)')]:
    for k, (seed, g) in enumerate(m[m.arm == arm].groupby('seed')):
        ax.plot(g.epoch, g.best_so_far, color=c, marker='o', markerfacecolor='none', markersize=7,
                label=lab if k == 0 else None)
ax.set_xlabel('epoch'); ax.set_ylabel('val. MSE (best so far)')
ax.set_xticks(range(1, 11)); ax.set_xlim(0.5, 10.5)
ax.legend(fontsize=17, frameon=False)
save(fig, 'val_mse.png')

# batch-1 cohort test <rho> by source (seed mean)
r = pd.read_csv(A / 'metrics_per_run.csv')
r = r[(r.arm == 'batch1_cohort') & (r.split == 'test')]
groups = [('original_146', 'original'), ('batch1', 'batch 1'), ('batch2', 'batch 2'), ('batch3', 'batch 3')]
vals = [r[r.group == g].macro_rho.mean() for g, _ in groups]
ns = [int(r[r.group == g].n.iloc[0]) for g, _ in groups]
fig, ax = plt.subplots(figsize=(6.6, 4.5))
ax.bar(range(4), vals, color=CB[:4], edgecolor='black', linewidth=0.8, width=0.75)
for i, v in enumerate(vals):
    ax.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=18)
ax.set_xticks(range(4)); ax.set_xticklabels([f'{l}\n($n={n}$)' for (_, l), n in zip(groups, ns)], fontsize=16)
ax.set_ylabel(r'$\langle\rho\rangle_t$'); ax.set_ylim(0, 0.9)
save(fig, 'test_by_source.png')

# GATE vs scoring functions on test (marker = mean, line = +-1 SD over targets)
sf = pd.read_csv(A / 'scoring_functions_per_target_test.csv')
methods = [('batch1_cohort', 'GATE', 'black', 'X'), ('ZRank2', 'ZRank2', 'midnightblue', '^'),
           ('PyDock', 'PyDock', 'darkorange', 'h'), ('Rosetta', 'Rosetta', 'forestgreen', 's')]
fig, ax = plt.subplots(figsize=(6.6, 4.8))
for i, (mm, lab, c, mk) in enumerate(methods):
    v = sf.rho[sf.method == mm]
    ax.errorbar(i, v.mean(), yerr=v.std(), color=c, marker=mk, markersize=12, linewidth=1.5)
ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
ax.set_xticks(range(len(methods))); ax.set_xticklabels([x[1] for x in methods], rotation=25, ha='right', fontsize=17)
ax.set_ylabel(r'$\langle\rho\rangle_t$'); ax.set_ylim(-1.0, 0.1)
save(fig, 'test_vs_scoring.png')

# top-1 DockQ on test: GATE ensemble, ZRank2, Rosetta, fusion
fu = pd.read_csv(A / 'fusion_test.csv').set_index('weights')
top = [('GATE', fu.top1['GATE only']), ('ZRank2', sf.top1[sf.method == 'ZRank2'].mean()),
       ('Rosetta', sf.top1[sf.method == 'Rosetta'].mean()), ('fusion 4:1:1', fu.top1['4:1:1'])]
fig, ax = plt.subplots(figsize=(6.6, 4.5))
ax.bar(range(4), [v for _, v in top], color=CB[:4], edgecolor='black', linewidth=0.8, width=0.75)
for i, (_, v) in enumerate(top):
    ax.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=18)
ax.set_xticks(range(4)); ax.set_xticklabels([l for l, _ in top], fontsize=16)
ax.set_ylabel(r'top-1 DockQ'); ax.set_ylim(0, 0.95)
save(fig, 'test_top1_fusion.png')

# Fig. 4 style (PRE paper): per-target raw-score rho on test, targets ordered by the classical average
import numpy as np
CL = ['ZRank2', 'Rosetta', 'PyDock']
w = sf.pivot_table(index='target', columns='method', values='rho')
w['avg'] = w[CL].mean(axis=1); w['sd'] = w[CL].std(axis=1, ddof=0)
w = w.sort_values('avg'); x = np.arange(1, len(w) + 1)
fig, ax = plt.subplots(figsize=(16, 6.4))
for mm, mk, c in [('ZRank2', '^', '#191970'), ('Rosetta', 's', '#228B22'), ('PyDock', 'h', '#FF8C00')]:
    ax.scatter(x, w[mm], marker=mk, s=70, facecolors='none', edgecolors=c, lw=1.1, label=mm, zorder=3)
ax.vlines(x, w.avg - w.sd, w.avg + w.sd, color='0.3', lw=1.3, zorder=2)
ax.plot(x, w.avg, color='black', marker='.', ms=6, lw=1.6, label='Average (ZRank2, PyDock, Rosetta)', zorder=5)
ax.scatter(x, w.batch1_cohort, s=60, color='0.72', edgecolors='black', lw=.5, label='GATE (batch-1 cohort)', zorder=6)
ax.scatter(x, w.full_cohort, s=70, color='#D55E00', edgecolors='black', lw=.5, label='GATE (full cohort)', zorder=7)
for t in w.full_cohort.sort_values(ascending=False).index[:3]:
    i = w.index.get_loc(t)
    ax.annotate(t.upper(), (x[i], w.loc[t, 'full_cohort']), xytext=(0, 12), textcoords='offset points', ha='center',
                fontsize=16, color='#D55E00', zorder=8, bbox=dict(facecolor='white', edgecolor='none', alpha=.85, pad=1))
ax.yaxis.grid(True, ls='--', lw=.6, color='black'); ax.set_axisbelow(True)
ax.set_xlim(.3, len(w) + .7); ax.set_xticks(x, [t.upper() for t in w.index], rotation=90, fontsize=10)
ax.set_xlabel('Test target'); ax.set_ylabel(r'$\rho$', fontsize=28)
ax.legend(loc='upper left', fontsize=15, markerscale=1.2, frameon=True, framealpha=.9)
save(fig, 'test_per_target_fig4.png')
print('targets', len(w), 'worst full', w.full_cohort.sort_values(ascending=False).head(3).round(2).to_dict())
print('full beats classical avg on', int((w.full_cohort < w.avg).sum()), '; full better than batch1 on', int((w.full_cohort < w.batch1_cohort).sum()))
print('GATE beats classical avg on', int((w.batch1_cohort < w.avg).sum()))
print('hardest quartile', w.iloc[-19:][['batch1_cohort','full_cohort','avg']].mean().round(3).to_dict(), 'rest', w.iloc[:-19][['batch1_cohort','full_cohort','avg']].mean().round(3).to_dict())

# Per-target delta rho, full cohort vs batch-1 cohort on test (positive = full cohort ranks better), coloured by source
src = sf.drop_duplicates('target').set_index('target').source
d = (w.batch1_cohort - w.full_cohort).sort_values(ascending=False)
SRC = {'original_146': ('original', CB[0]), 'batch1': ('batch 1', CB[1]), 'batch2': ('batch 2', CB[2]), 'batch3': ('batch 3', CB[3])}
fig, ax = plt.subplots(figsize=(16, 6.4))
xd = np.arange(1, len(d) + 1)
ax.bar(xd, d, color=[SRC[src[t]][1] for t in d.index], edgecolor='black', linewidth=0.5, width=0.8)
ax.axhspan(-0.02, 0.02, color='0.9', zorder=0)
ax.axhline(0, color='black', lw=0.8)
for k, (lab, c) in SRC.items():
    ax.bar([np.nan], [np.nan], color=c, edgecolor='black', linewidth=0.5, label=f'{lab} ($n={int((src[d.index] == k).sum())}$)')
ax.set_xlim(.3, len(d) + .7); ax.set_xticks(xd, [t.upper() for t in d.index], rotation=90, fontsize=10)
ax.set_xlabel('Test target'); ax.set_ylabel(r'$\Delta\rho$ (full cohort better $>0$)', fontsize=22)
ax.yaxis.grid(True, ls='--', lw=.6, color='black'); ax.set_axisbelow(True)
ax.legend(loc='upper right', fontsize=15, frameon=True, framealpha=.9)
save(fig, 'test_delta_full_vs_batch1.png')
print('delta: mean', round(d.mean(), 3), 'better >.02', int((d > .02).sum()), 'worse <-.02', int((d < -.02).sum()),
      'top', d.head(3).round(2).to_dict(), 'bottom', d.tail(3).round(2).to_dict())
