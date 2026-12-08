"""Build the analysis of the cohort-size comparison (batch-1 cohort vs full 563-target cohort; COHORT_SIZE_COMPARISON.md).

Reads gate_run/cohort_size_comparison/ (pull_cohort_size_results.sh); writes analyze_cohort_size_comparison.ipynb next to
this file, executes it, and exports figures/CSVs to cohort_size_comparison_analysis/. Works on partial results: finished
arms are analysed at their selected checkpoint (validation and test; there is no arm to choose, so both splits are read),
running arms through their validation history.
"""
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip()))

md(r'''
# Cohort size: batch-1 cohort vs the full 563-target cohort

The rank recipe (rank-loss weight 0.3, 2 targets $\times$ 8 decoys, 10 epochs, no ESM2) on full-cohort stratified fold 2
(strict homolog policy: no validation or test target has a 30\% chain-cluster homolog anywhere in the 563), seeds 7, 17, 27.
Design: `COHORT_SIZE_COMPARISON.md`.

| arm | train | val | test |
|---|---|---|---|
| batch-1 cohort | 285 (117 original + 168 batch 1) | 51 | 76 |
| full cohort | 436 (+ 98 batch 2 + 53 batch 3) | same 51 | same 76 |

There is no arm to choose, so finished arms are read on validation and test together. Running arms are compared through
their validation history only. 12 test targets were in a test set read before (expanded fold 1, homolog-free fold 4); test
results are also given without them.

Figures use LaTeX Computer Modern, large labels, full borders and no titles. Spreads are SD over seeds; paired intervals
are 95\% bootstraps over targets.
''')

code(r'''
from pathlib import Path
import json
import re
import shutil
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon, binomtest, rankdata
from sklearn.metrics import roc_auc_score
import matplotlib as mpl
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

if shutil.which('latex') is None:
    raise RuntimeError('LaTeX is required to render the figures in Computer Modern.')
GATE = Path.cwd() if (Path.cwd() / 'cohort_size_comparison').is_dir() else Path.cwd() / 'gate_run'
ROOT = GATE / 'cohort_size_comparison'
EXPORT = GATE / 'cohort_size_comparison_analysis'; EXPORT.mkdir(exist_ok=True)
EXPANSION = Path('/scratch/ppi_target_expansion')
EPOCHS, SEEDS = 10, [7, 17, 27]
ARMS = ['batch1_cohort', 'full_cohort']
LABEL = {'batch1_cohort': 'Batch-1 cohort (285)', 'full_cohort': 'Full cohort (436)'}
COLOR = {'batch1_cohort': '#000000', 'full_cohort': '#0072B2'}
SOURCES = ['original_146', 'batch1', 'batch2', 'batch3']
SRC_LABEL = {'all': 'All', 'original_146': 'Original', 'batch1': 'Batch 1', 'batch2': 'Batch 2', 'batch3': 'Batch 3', 'unread': 'Not read before'}

mpl.rcParams.update({'text.usetex': True, 'font.family': 'serif', 'font.serif': ['Computer Modern Roman'],
    'mathtext.fontset': 'cm', 'axes.labelsize': 23, 'xtick.labelsize': 17, 'ytick.labelsize': 17,
    'legend.fontsize': 17, 'axes.spines.top': True, 'axes.spines.right': True, 'axes.linewidth': 1.1})

def save(fig, name, dpi=180):
    fig.savefig(EXPORT / (name + '.pdf'), bbox_inches='tight')
    fig.savefig(EXPORT / (name + '.png'), dpi=dpi, bbox_inches='tight')
    plt.show()

manifest = {a: json.loads((ROOT / f'target_splits_{a}.json').read_text())['splits'] for a in ARMS}
source = pd.read_csv(GATE / 'full_cohort_splits' / 'target_assignments.csv', index_col=0).source
def S(p): return {k: set(v['targets']) for k, v in json.loads(Path(p).read_text())['splits'].items()}
READ_BEFORE = S(GATE / 'expanded_target_splits' / 'stratified_fold1.json')['test'] | S(GATE / 'homolog_free_fold4' / 'target_splits.json')['test']
TEST_T = set(manifest['full_cohort']['test']['targets'])
print('Test targets read before:', sorted(TEST_T & READ_BEFORE))
''')

md(r'''## Status and checks

Epochs finished per run. For finished runs: the history never touched the test split, the evaluated checkpoint is the
lowest validation DockQ MSE, validation predictions reproduce it, test predictions reproduce the reported test MSE, and the
validation and test cohorts and labels agree across runs.''')

code(r'''
steps, history, preds, reports, status = [], [], {}, {}, []
for arm in ARMS:
    for seed in SEEDS:
        d = ROOT / arm / f'gate_rank_seed{seed}'
        if not (d / 'validation_steps.csv').exists():
            status.append(dict(arm=arm, seed=seed, epochs_done=0, final=False)); continue
        s = pd.read_csv(d / 'validation_steps.csv').assign(arm=arm, seed=seed)
        h = pd.read_csv(d / 'loss_history.csv').assign(arm=arm, seed=seed) if (d / 'loss_history.csv').exists() else pd.DataFrame()
        final = (d / 'prediction_metrics.json').exists()
        status.append(dict(arm=arm, seed=seed, epochs_done=len(h), final=final))
        if len(h) and not h.filter(regex='^test_').isna().all().all():
            raise ValueError(f'{arm}/{seed}: test split evaluated during training')
        spe = s[(s.end_of_epoch == 1) & (s.epoch == 1)].global_step.iloc[0]
        s['epoch_float'] = s.global_step / spe
        steps.append(s); history.append(h)
        if not final: continue
        rep = json.loads((d / 'prediction_metrics.json').read_text())
        v = pd.read_csv(d / 'validation_predictions.csv'); t = pd.read_csv(d / 'test_predictions.csv')
        best = s.val_target_mse.min()
        if h.epoch.max() != EPOCHS: raise ValueError(f'{arm}/{seed}: final after {h.epoch.max()} epochs')
        if not np.isclose(rep['selected_checkpoint']['validation_target_mse'], best, rtol=1e-5):
            raise ValueError(f'{arm}/{seed}: evaluated checkpoint is not the best validation checkpoint')
        if not np.isclose(np.mean((v.predicted_target - v.true_target) ** 2), best, rtol=1e-5, atol=1e-7):
            raise ValueError(f'{arm}/{seed}: validation predictions do not reproduce the best validation MSE')
        if not np.isclose(np.mean((t.predicted_target - t.true_target) ** 2), rep['test']['pooled_mse'], rtol=1e-6):
            raise ValueError(f'{arm}/{seed}: test predictions and metrics disagree')
        preds[arm, seed] = dict(validation=v, test=t); reports[arm, seed] = rep
steps = pd.concat(steps, ignore_index=True); history = pd.concat(history, ignore_index=True)
status = pd.DataFrame(status); status.to_csv(EXPORT / 'status.csv', index=False)
display(status.pivot(index='arm', columns='seed', values='epochs_done').rename_axis(columns='epochs done, seed'))
DONE = [a for a in ARMS if all((a, s) in preds for s in SEEDS)]
RUNNING = [a for a in ARMS if a not in DONE and (steps.arm == a).any()]
SPLITS = ['validation', 'test']
first = {sp: preds[DONE[0], SEEDS[0]][sp][['target_id', 'graph_name', 'true_target']] for sp in SPLITS}
for key, p in preds.items():
    for sp in SPLITS:
        q = p[sp]
        if not (q.graph_name.equals(first[sp].graph_name) and q.target_id.equals(first[sp].target_id) and np.allclose(q.true_target, first[sp].true_target)):
            raise ValueError(f'{key}: {sp} cohort or labels differ')
if set(first['test'].target_id) != TEST_T: raise ValueError('test predictions do not cover the manifest test targets')
print(f'Finished: {DONE}; running: {RUNNING}.')
for sp in SPLITS:
    print(f"{sp}: {len(first[sp]):,} decoys / {first[sp].target_id.nunique()} targets", first[sp].drop_duplicates('target_id').target_id.map(source).value_counts().to_dict())
''')

md(r'''## Training time

Minutes per epoch from the logs (array task 1/2/3 = seed 7/17/27), and the projected finish of running seeds.''')

code(r'''
rows = []
for arm in ARMS:
    for log in sorted((ROOT / arm / 'logs').glob('train_*.out')):
        seed = SEEDS[int(re.search(r'_(\d+)\.out$', log.name).group(1)) - 1]
        mins = [float(m) for m in re.findall(r'^Epoch \d+ .*\(([\d.]+) min\)$', log.read_text(), flags=re.M)]
        if mins: rows.append(dict(arm=arm, seed=seed, epochs=len(mins), min_per_epoch=np.mean(mins), hours=sum(mins) / 60,
                                  hours_left=(EPOCHS - len(mins)) * np.mean(mins) / 60))
timing = pd.DataFrame(rows); timing.to_csv(EXPORT / 'timing.csv', index=False)
display(timing.round(1))
''')

md(r'''## Learning curves

Left: validation DockQ MSE at every validation against epoch (thin: seeds; thick: mean over the seeds at that point).
Right: training DockQ MSE per epoch. The full-cohort arm validates every 10,000 steps, the batch-1 arm every 6,000, so both
validate about five times per epoch; the x axis is in epochs of each arm's own training set.''')

code(r'''
fig, (a1, a2) = plt.subplots(1, 2, figsize=(22, 7.5), constrained_layout=True)
for arm in DONE + RUNNING:
    s = steps[steps.arm == arm]
    for seed in SEEDS:
        q = s[s.seed == seed]; a1.plot(q.epoch_float, q.val_target_mse, color=COLOR[arm], lw=.8, alpha=.35)
    m = s.groupby('global_step').agg(x=('epoch_float', 'mean'), v=('val_target_mse', 'mean'))
    a1.plot(m.x, m.v, color=COLOR[arm], lw=2.8, label=LABEL[arm] + ('' if arm in DONE else ' (running)'))
    g = history[history.arm == arm].groupby('epoch').train_target_mse.mean()
    a2.plot(g.index, g, color=COLOR[arm], lw=2.8, marker='o', ms=6, label=LABEL[arm])
for ax, ylab in ((a1, 'Validation DockQ MSE'), (a2, 'Training DockQ MSE')):
    ax.set_xlabel('Epoch'); ax.set_ylabel(ylab); ax.set_xlim(0, EPOCHS + .2)
a1.legend(frameon=False, loc='upper right')
save(fig, 'learning_curves')
''')

md(r'''## Matched-epoch comparison (validation)

What checkpoint selection would see if every run stopped after epoch $e$: the lowest validation DockQ MSE reached by then,
per seed, for both arms. This is the only comparison available while an arm is running; validation MSE is the selection
metric, not the ranking metric, so $\langle\rho\rangle$ and top-1 wait for the final evaluation.''')

code(r'''
rows = []
for (arm, seed), s in steps.groupby(['arm', 'seed']):
    for e in range(1, int(s.epoch_float.max() + 1e-9) + 1):
        q = s[s.epoch_float <= e + 1e-9]
        rows.append(dict(arm=arm, seed=seed, epoch=e, best_so_far=q.val_target_mse.min(), at_epoch_end=q.val_target_mse.iloc[-1]))
mt = pd.DataFrame(rows); mt.to_csv(EXPORT / 'matched_epoch_validation.csv', index=False)
common = int(mt.groupby('arm').epoch.max().min())
tab = mt.pivot_table(index='epoch', columns=['arm', 'seed'], values='best_so_far').loc[:common]
display(Markdown(f'**Best-so-far validation DockQ MSE**, epochs 1--{common}:')); display(tab.round(4))
cmp = mt[mt.epoch == common].pivot(index='seed', columns='arm', values='best_so_far')
cmp['difference'] = cmp['full_cohort'] - cmp['batch1_cohort']
display(Markdown(f'**At epoch {common}** (negative = full cohort lower):')); display(cmp.round(4))
fig, ax = plt.subplots(figsize=(11, 7.5), constrained_layout=True)
for arm in ARMS:
    q = mt[mt.arm == arm]
    for seed in SEEDS:
        r = q[q.seed == seed]; ax.plot(r.epoch, r.best_so_far, color=COLOR[arm], lw=.9, alpha=.4, marker='o', ms=4, mfc='white')
    g = q.groupby('epoch').best_so_far.mean(); ax.plot(g.index, g, color=COLOR[arm], lw=2.8, marker='o', ms=8, label=LABEL[arm])
ax.set_xlabel('Epoch'); ax.set_ylabel('Best validation DockQ MSE so far'); ax.set_xlim(.7, EPOCHS + .3); ax.legend(frameon=False, loc='upper right')
save(fig, 'matched_epoch_validation')
''')

md(r'''## Metrics at the selected checkpoint (finished arms)

Pooled MSE over decoys, macro (per-target mean) MSE, $\langle\rho\rangle$ = mean within-target Spearman, top-1 = mean true
DockQ of each target's top-ranked decoy, high AUC = ROC AUC for true DockQ $\geq 0.80$; by source of the validation/test
target, and on the test targets not read before. Then the 3-seed ensembles.''')

code(r'''
def top1(y, s, names):
    return y[np.lexsort((names, -s))[0]]
def metrics_of(p):
    y = p.true_target.to_numpy(); f = p.predicted_target.to_numpy(); hi = y >= .8
    per_t = p.groupby('target_id')[['graph_name', 'true_target', 'predicted_target']].apply(lambda g: pd.Series(dict(
        rho=spearmanr(g.true_target, g.predicted_target).statistic,
        top1=top1(g.true_target.to_numpy(), g.predicted_target.to_numpy(), g.graph_name.to_numpy()),
        mse=np.mean((g.predicted_target - g.true_target) ** 2),
        offset=g.predicted_target.mean() - g.true_target.mean(), spread=g.predicted_target.std() / g.true_target.std())))
    return dict(mse=np.mean((f - y) ** 2), macro_mse=per_t.mse.mean(), macro_rho=per_t.rho.mean(), top1=per_t.top1.mean(),
                high_auc=roc_auc_score(hi, f) if 0 < hi.sum() < len(hi) else np.nan), per_t
def ensemble(arm, sp):
    base = preds[arm, SEEDS[0]][sp].copy()
    base['predicted_target'] = np.mean([preds[arm, s][sp].predicted_target.to_numpy() for s in SEEDS], axis=0)
    return base
def groups_of(sp):
    return ['all'] + SOURCES + (['unread'] if sp == 'test' else [])
def subset(q, grp):
    if grp == 'all': return q
    if grp == 'unread': return q[~q.target_id.isin(READ_BEFORE)]
    return q[q.target_id.map(source) == grp]
rows, per_target = [], []
for (arm, seed), p in preds.items():
    for sp in SPLITS:
        for grp in groups_of(sp):
            m, per_t = metrics_of(subset(p[sp], grp))
            rows.append(dict(arm=arm, seed=seed, split=sp, group=grp, n=per_t.shape[0], best_epoch=reports[arm, seed]['selected_checkpoint']['best_epoch'], **m))
            if grp == 'all': per_target.append(per_t.reset_index().assign(arm=arm, seed=seed, split=sp))
metrics = pd.DataFrame(rows); per_target = pd.concat(per_target, ignore_index=True); per_target['source'] = per_target.target_id.map(source)
metrics.to_csv(EXPORT / 'metrics_per_run.csv', index=False); per_target.to_csv(EXPORT / 'metrics_per_target.csv', index=False)
COLS = ['mse', 'macro_mse', 'macro_rho', 'top1', 'high_auc', 'best_epoch']
agg = metrics.groupby(['split', 'group', 'arm'])[COLS + ['n']].agg(['mean', 'std']); agg.to_csv(EXPORT / 'metrics_by_arm.csv')
for sp in SPLITS:
    display(Markdown(f'**{sp}**, seed mean (SD in metrics_by_arm.csv):'))
    display(metrics[metrics.split == sp].groupby(['group', 'arm'])[COLS + ['n']].mean().reindex(groups_of(sp), level=0).round(4))
ens = pd.DataFrame([dict(arm=a, split=sp, **metrics_of(ensemble(a, sp))[0]) for a in DONE for sp in SPLITS]).set_index(['split', 'arm'])
ens.to_csv(EXPORT / 'ensemble.csv'); display(Markdown('**3-seed ensembles:**')); display(ens.round(4))
''')

md(r'''## Full vs batch-1 cohort, paired per target

Only when both arms have finished. Seed-mean per-target values; $\Delta\rho$ and $\Delta$top-1 positive favour the full
cohort, $-\Delta$MSE positive means it has lower MSE; helped/harmed count targets beyond 0.02 in $\rho$.''')

code(r'''
rng = np.random.default_rng(0)
def boot(v, n=10_000):
    v = np.asarray(v); idx = rng.integers(0, len(v), (n, len(v)))
    return v.mean(), *np.percentile(v[idx].mean(1), [2.5, 97.5])
if len(DONE) < 2:
    display(Markdown(f'**Not yet:** {", ".join(LABEL[a] for a in RUNNING)} still running.'))
else:
    rows = []
    for sp in SPLITS:
        w = per_target[per_target.split == sp].groupby(['arm', 'target_id'])[['rho', 'mse', 'top1']].mean().unstack(0)
        d = pd.DataFrame({'drho': w[('rho', 'full_cohort')] - w[('rho', 'batch1_cohort')], 'dmse': -(w[('mse', 'full_cohort')] - w[('mse', 'batch1_cohort')]),
                          'dtop1': w[('top1', 'full_cohort')] - w[('top1', 'batch1_cohort')]})
        for grp in groups_of(sp):
            dd = d if grp == 'all' else (d[~d.index.isin(READ_BEFORE)] if grp == 'unread' else d[d.index.map(source) == grp])
            for metric in dd:
                mean, lo, hi = boot(dd[metric])
                rows.append(dict(split=sp, group=grp, metric=metric, n=len(dd), mean=mean, lo=lo, hi=hi, wilcoxon_p=wilcoxon(dd[metric]).pvalue,
                                 helped=int((dd[metric] > .02).sum()) if metric == 'drho' else np.nan, harmed=int((dd[metric] < -.02).sum()) if metric == 'drho' else np.nan))
    eff = pd.DataFrame(rows); eff.to_csv(EXPORT / 'paired_full_vs_batch1.csv', index=False)
    display(eff.set_index(['split', 'group', 'metric']).round(4))
''')

md(r'''## Against Rosetta, ZRank2 and PyDock

Raw-score $\rho$ as in the PRE paper (more negative is better; GATE's predicted DockQ negated, seed mean per target), every
method on the same decoys, $\pm 1$ SD over targets. `2oul`, `2wmp`, `3qc8`, `3k9p` (relaxed decoys that are not GATE's) and targets
lacking classical scores are left out.''')

code(r'''
sys.path.insert(0, str(GATE / 'ch3_comparison'))
from raw_score_parsers import PARSERS, parse_dockq, base_key
BALANCED = Path('/scratch/uniformly_sampled_ppi_data/all_supersampled_balanced_datasets 3/all_supersampled_balanced_datasets')
BM55 = Path('/scratch/ppi_scoring_data/bm_55_scoring')
SCORE_DIRS = {'batch1': EXPANSION / 'results' / 'scores', 'batch2': EXPANSION / 'results' / 'batch23_pull_20261104' / 'batch2' / 'scores',
              'batch3': EXPANSION / 'results' / 'batch23_pull_20261104' / 'batch3' / 'scores'}
CLASSICAL = ['Rosetta', 'ZRank2', 'PyDock']
EXCLUDE = {'2oul', '2wmp', '3qc8', '3k9p'}
def score_table(t):
    if source[t] in SCORE_DIRS:
        tab = pd.concat([pd.read_csv(SCORE_DIRS[source[t]] / f'{t}_{k}_scores.csv', index_col=0) for k in ('sampled', 'random')])
    elif (BALANCED / f'{t}_supersampled_balanced_scores.csv').exists():
        tab = pd.read_csv(BALANCED / f'{t}_supersampled_balanced_scores.csv')
    else:
        d = BM55 / f'scores_sampled_{t}'; frames = []
        files = {'ZRank': ('ZRank2', 'zrank_files_{k}_{t}.txt.zr.out'), 'Rosetta': ('Rosetta', 'rosetta_scores_{k}_{t}.txt'), 'PyDock': ('PyDock', 'pydock_scores_{t}_{k}.txt')}
        for kind in ('sampled', 'random'):
            dq = {base_key(n): v for n, v in parse_dockq(d / f'dockq_scores_{t}_{kind}.txt').items()}
            cols = {c: {base_key(n): v for n, v in PARSERS[p](d / f.format(k=kind, t=t)).items()} for c, (p, f) in files.items()}
            frames.append(pd.DataFrame({'Decoy': list(dq), 'DockQ': list(dq.values()), **{c: [cols[c].get(n, np.nan) for n in dq] for c in files}}))
        tab = pd.concat(frames, ignore_index=True)
    tab = tab.rename(columns={'Decoy': 'decoy', 'ZRank': 'ZRank2'})[['decoy', 'DockQ'] + CLASSICAL]
    conflicting = tab.groupby('decoy').nunique(dropna=False).max(axis=1) > 1
    return tab[~tab.decoy.isin(conflicting[conflicting].index)].drop_duplicates('decoy')
def classical_vs_gate(sp):
    rows, dropped = [], []
    for t in sorted(first[sp].target_id.unique()):
        if t in EXCLUDE: dropped.append(t); continue
        ours = first[sp][first[sp].target_id == t][['graph_name', 'true_target']]
        try: j = ours.merge(score_table(t), left_on='graph_name', right_on='decoy', how='left')
        except (FileNotFoundError, OSError): dropped.append(t); continue
        if j[CLASSICAL].isna().any(axis=1).mean() > .1: dropped.append(t); continue
        j = j[j[CLASSICAL].notna().all(axis=1)]
        if (j.DockQ - j.true_target).abs().max() > 1e-3: raise ValueError(f'{t}: DockQ mismatch')
        y, names = j.true_target.to_numpy(), j.graph_name.to_numpy()
        for m in CLASSICAL:
            rows.append(dict(target=t, method=m, rho=spearmanr(j[m], y).statistic, top1=top1(y, -j[m].to_numpy(), names)))
        for a in DONE:
            r_, t_ = [], []
            for seed in SEEDS:
                p = preds[a, seed][sp]; p = p[p.target_id == t].set_index('graph_name').loc[names, 'predicted_target'].to_numpy()
                r_.append(-spearmanr(p, y).statistic); t_.append(top1(y, p, names))
            rows.append(dict(target=t, method=a, rho=np.mean(r_), top1=np.mean(t_)))
    return pd.DataFrame(rows).assign(source=lambda x: x.target.map(source)), dropped
SF = {}
F7 = {'ZRank2': ('^', '#191970', 'ZRank2'), 'PyDock': ('h', '#FF8C00', 'PyDock'), 'Rosetta': ('s', '#228B22', 'Rosetta'),
      'batch1_cohort': ('o', COLOR['batch1_cohort'], 'GATE (batch-1 cohort)'), 'full_cohort': ('D', COLOR['full_cohort'], 'GATE (full cohort)')}
fig, axes = plt.subplots(1, 2, figsize=(18, 8), constrained_layout=True)
for ax, sp in zip(axes, SPLITS):
    SF[sp], dropped = classical_vs_gate(sp); SF[sp].to_csv(EXPORT / f'scoring_functions_per_target_{sp}.csv', index=False)
    print(f'{sp}: {SF[sp].target.nunique()} targets compared; left out {dropped}')
    st = SF[sp].groupby('method')[['rho', 'top1']].agg(['mean', 'std']); order = st[('rho', 'mean')].sort_values().index.tolist()
    display(Markdown(f'**{sp}**')); display(st.loc[order].round(3))
    for i, m in enumerate(order):
        mk, c, _ = F7[m]; mu, sd = st.loc[m, ('rho', 'mean')], st.loc[m, ('rho', 'std')]
        ax.vlines(i, mu - sd, mu + sd, color=c, lw=2); ax.plot(i, mu, marker=mk, ms=20, mfc='white', mec=c, mew=1.8, ls='none', zorder=5)
    ax.set_xticks(range(len(order)), [F7[m][2] for m in order], rotation=50, ha='right', rotation_mode='anchor', fontsize=18)
    ax.set_xlim(-.6, len(order) - .4); ax.set_ylabel(rf'{sp.capitalize()} $\langle \rho \rangle_t$', fontsize=24)
save(fig, 'fig7a_style_average_rho')
REF = 'full_cohort' if 'full_cohort' in DONE else DONE[0]
rows = []
for sp in SPLITS:
    Z = SF[sp].pivot_table(index='target', columns='method', values='rho')
    for grp in ['all'] + SOURCES:
        z = Z if grp == 'all' else Z[Z.index.map(source) == grp]
        if len(z) < 2: continue
        d = z.ZRank2 - z[REF]; mean, lo, hi = boot(d); w, l = int((d > .02).sum()), int((d < -.02).sum())
        rows.append(dict(split=sp, group=grp, n=len(z), gate=z[REF].mean(), zrank2=z.ZRank2.mean(), delta=mean, lo=lo, hi=hi, gate_wins=w, zrank2_wins=l,
                         sign_p=binomtest(w, w + l).pvalue if w + l else np.nan))
H2H = pd.DataFrame(rows); H2H.to_csv(EXPORT / 'head_to_head_zrank2.csv', index=False)
display(Markdown(f'**{LABEL[REF]} vs ZRank2** ($\\Delta$ positive favours GATE):')); display(H2H.round(3))
''')

md(r'''## Worst-target scorecard

Which target is worst, and does the change help it without hurting the others? Worst, 10th-percentile and bottom-5
mean $\rho$ per method (sign flipped so higher is better; GATE = seed mean per target), targets helped/harmed beyond 0.02
relative to the batch-1 cohort, and the eight worst targets of the reference arm with each seed, the other arm, the classical
functions, and its offset (mean predicted $-$ mean true DockQ) and spread ratio (predicted SD / true SD; below 0.25 = flat).''')

code(r'''
WORST = {}
for sp in SPLITS:
    B = -SF[sp].pivot_table(index='target', columns='method', values='rho'); rows = []
    for m in DONE + CLASSICAL:
        v = B[m].sort_values(); d = B[m] - B['batch1_cohort']
        rows.append(dict(method=m, worst_target=v.index[0], worst_rho=v.iloc[0], second_worst=v.index[1], bottom5_mean=v.iloc[:5].mean(), p10=v.quantile(.1),
                         mean=v.mean(), helped_vs_batch1=int((d > .02).sum()), harmed_vs_batch1=int((d < -.02).sum()), largest_loss=d.min()))
    card = pd.DataFrame(rows).set_index('method'); card.to_csv(EXPORT / f'worst_target_scorecard_{sp}.csv')
    pt = per_target[per_target.split == sp]
    worst = pt[pt.arm == REF].groupby('target_id').rho.mean().sort_values().index[:8]; WORST[sp] = worst
    wt = pd.DataFrame(index=worst); wt['source'] = [source[t] for t in worst]
    for a in DONE: wt[LABEL[a].split(' (')[0]] = pt[pt.arm == a].groupby('target_id').rho.mean().loc[worst]
    wt = wt.join(B[CLASSICAL]).join(pt[pt.arm == REF].pivot_table(index='target_id', columns='seed', values='rho').add_prefix('seed '))
    shape = pt[pt.arm == REF].groupby('target_id')[['offset', 'spread']].mean(); wt = wt.join(shape)
    wt.to_csv(EXPORT / f'worst_targets_{sp}.csv')
    display(Markdown(f'**{sp}** (reference arm: {LABEL[REF]})')); display(card.round(3)); display(wt.round(3))
''')

md(r'''## Per-target predictions, worst test targets

The reference arm (and the other finished arm, if any) at its lowest-validation-MSE seed, for the eight worst test targets.''')

code(r'''
lim = (-.05, 1.08)
val_seed = {a: int(metrics[(metrics.split == 'validation') & (metrics.group == 'all') & (metrics.arm == a)].set_index('seed').mse.idxmin()) for a in DONE}
fig, axes = plt.subplots(2, 4, figsize=(19, 10), sharex=True, sharey=True, constrained_layout=True)
for ax, t in zip(axes.flat, WORST['test']):
    ax.text(.04, .96, rf'\textbf{{{t.upper()}}}', transform=ax.transAxes, va='top', fontsize=17, bbox=dict(facecolor='white', edgecolor='none', alpha=.8, pad=1.5))
    for k, a in enumerate(DONE):
        g = preds[a, val_seed[a]]['test']; g = g[g.target_id == t]
        ax.scatter(g.true_target, g.predicted_target.clip(*lim), color=COLOR[a], alpha=.25, s=14, edgecolors='none', rasterized=True)
        ax.text(.04, .96 - .09 * (k + 1), rf"{'B1' if a == 'batch1_cohort' else 'Full'} $\rho = {spearmanr(g.true_target, g.predicted_target).statistic:.2f}$",
                transform=ax.transAxes, va='top', fontsize=16, color=COLOR[a], bbox=dict(facecolor='white', edgecolor='none', alpha=.8, pad=1.5))
    ax.plot(lim, lim, color='0.45', ls='--', lw=1.2); ax.set(xlim=lim, ylim=lim, xticks=[0, .5, 1], yticks=[0, .5, 1]); ax.set_aspect('equal', adjustable='box')
for ax in axes[-1]: ax.set_xlabel('Observed DockQ')
for ax in axes[:, 0]: ax.set_ylabel('Predicted DockQ')
save(fig, 'test_worst_targets_predictions', dpi=150)
''')

md(r'''## Improving the worst targets: rank fusion

Per target, a weighted average of each decoy's within-target rank under the reference arm's 3-seed ensemble, ZRank2 and
Rosetta. Nothing is trained; the weights are chosen on validation only (largest validation $\langle\rho\rangle$ among weightings
harming at most 15\% of validation targets by more than 0.02 relative to the GATE ensemble), then applied to test.''')

code(r'''
WEIGHTS = {'GATE only': (1, 0, 0), '1:1:1': (1, 1, 1), '2:1:1': (2, 1, 1), '3:1:1': (3, 1, 1), '4:1:1': (4, 1, 1), '2:1:0': (2, 1, 0), '4:1:0': (4, 1, 0), '3:0:1': (3, 0, 1)}
def fusion(sp):
    base = ensemble(REF, sp); rows = []
    for t, g in base.groupby('target_id'):
        if t in EXCLUDE: continue
        try: j = g.merge(score_table(t), left_on='graph_name', right_on='decoy', how='left')
        except (FileNotFoundError, OSError): continue
        if j[CLASSICAL].isna().any(axis=1).mean() > .1: continue
        j = j[j[CLASSICAL].notna().all(axis=1)]
        y, names = j.true_target.to_numpy(), j.graph_name.to_numpy()
        rg, rz, rr = rankdata(j.predicted_target), rankdata(-j.ZRank2), rankdata(-j.Rosetta)
        for name, (a, b, c) in WEIGHTS.items():
            s = (a * rg + b * rz + c * rr) / (a + b + c)
            rows.append(dict(target=t, weights=name, rho=spearmanr(s, y).statistic, top1=top1(y, s, names)))
    return pd.DataFrame(rows)
def fusion_table(r):
    p = r.pivot(index='target', columns='weights', values='rho'); b = p['GATE only']; names = list(WEIGHTS)
    t = r.groupby('weights')[['rho', 'top1']].mean().loc[names]
    t['worst'] = p.min().loc[names]; t['p10'] = p.quantile(.1).loc[names]
    t['helped'] = [int((p[c] > b + .02).sum()) for c in names]; t['harmed'] = [int((p[c] < b - .02).sum()) for c in names]
    t['largest_loss'] = [(p[c] - b).min() for c in names]
    return t
FUS = {sp: fusion(sp) for sp in SPLITS}; FT = {sp: fusion_table(r) for sp, r in FUS.items()}
v = FT['validation']; ok = v[(v.harmed <= .15 * FUS['validation'].target.nunique()) & (v.index != 'GATE only')]
FUSION = ok.rho.idxmax()
for sp, t in FT.items():
    display(Markdown(f'**{sp}** ({FUS[sp].target.nunique()} targets)')); display(t.round(3)); t.to_csv(EXPORT / f'fusion_{sp}.csv')
display(Markdown(f'**Chosen on validation: {FUSION}** (GATE : ZRank2 : Rosetta).'))
pf = FUS['test'].pivot(index='target', columns='weights', values=['rho', 'top1'])
for m in ('rho', 'top1'):
    e = boot(pf[(m, FUSION)] - pf[(m, 'GATE only')]); print(f'Test, {FUSION} vs GATE ensemble: delta {m} {e[0]:+.3f} [{e[1]:+.3f}, {e[2]:+.3f}]')
''')

md(r'''## Readout''')

code(r'''
def ms(sp, grp, arm, col, f='.4f'):
    return f"{agg.loc[(sp, grp, arm), (col, 'mean')]:{f}} ± {agg.loc[(sp, grp, arm), (col, 'std')]:{f}}"
lines = [f'Finished: {", ".join(LABEL[a] for a in DONE)}; running: {", ".join(LABEL[a] for a in RUNNING) or "none"}. Seed mean ± SD.', '',
         '| arm | split | MSE | ⟨ρ⟩ | top-1 | ⟨ρ⟩ orig | ⟨ρ⟩ B1 | ⟨ρ⟩ B2 | ⟨ρ⟩ B3 | ensemble ⟨ρ⟩ |', '|---|---|---|---|---|---|---|---|---|---|']
for a in DONE:
    for sp in SPLITS:
        lines.append(f"| {LABEL[a]} | {sp} | {ms(sp, 'all', a, 'mse')} | {ms(sp, 'all', a, 'macro_rho', '.3f')} | {ms(sp, 'all', a, 'top1', '.3f')} | "
                     + ' | '.join(ms(sp, g, a, 'macro_rho', '.3f') for g in SOURCES) + f" | {ens.loc[(sp, a), 'macro_rho']:.3f} |")
lines += ['', f'Best-so-far validation MSE at epoch {common} (seed mean): ' + ', '.join(f"{LABEL[a]} {mt[(mt.arm == a) & (mt.epoch == common)].best_so_far.mean():.4f}" for a in ARMS)]
text = '\n'.join(lines); display(Markdown(text)); _ = (EXPORT / 'readout.md').write_text(text)
''')

md(r'''## Interpretation

**Final, pulled 16 November 2026.** All six runs finished (10 epochs, final test evaluated).

**The full cohort helps, mostly on ranking and mostly on batch 2.** Test, seed mean: $\langle\rho\rangle$ 0.712 $\to$ 0.734
(paired $\Delta = +0.022$ [$+0.005$, $+0.044$], Wilcoxon $p = 0.008$, 21 targets helped and 11 harmed at 0.02), MSE 0.0383 $\to$ 0.0369
(interval just crosses zero), top-1 unchanged (0.592 vs 0.593). The full arm is also tighter across seeds (test MSE SD 0.0002 vs
0.0009). 3-seed ensembles: 0.729 $\to$ 0.749. On the 64 test targets not read before: $+0.024$ [$+0.003$, $+0.050$]. Validation points the
same way but is not significant on its own ($\langle\rho\rangle$ $+0.014$ [$-0.005$, $+0.037$]; best validation MSE 0.0390 $\to$ 0.0374, lower in all
three seeds).

**By source.** Batch 2, the hardest group and the one the full arm adds 98 training targets from, gains most: $+0.055$ [$+0.012$, $+0.119$]
(0.610 $\to$ 0.665, 9 helped / 3 harmed). Batch 1 $+0.020$ [$+0.005$, $+0.038$], originals $+0.011$ (interval spans zero). Batch 3 is
the one group that does not gain: $-0.010$ [$-0.028$, $+0.008$], 1 helped / 5 harmed, though it stays the easiest group (0.775).

**Against ZRank2** (full arm, 75 test targets): $-0.733$ vs $-0.689$ ($\Delta = +0.044$ [$+0.014$, $+0.075$]), wins 46 to 16 (sign
test $p < 0.001$), up from $+0.022$ and 42 to 20 for the batch-1 arm. The lead is now on batch 2 ($+0.065$, 17 to 6) as well as batch 3
($+0.079$); only the originals are level ($-0.009$). Validation agrees ($+0.028$, 27 to 15). Rosetta still picks the best single decoy
(top-1 0.78 vs 0.60).

**Worst targets.** Last time's worst, **3OXU**, is fixed: $-0.41 \to +0.19$ (two of three seeds positive), above ZRank2 (0.05). The
worst test target is now **1KTZ**, and it got worse: $-0.04 \to -0.24$, all three seeds negative ($-0.16$, $-0.22$, $-0.35$), flat
(spread 0.24), while Rosetta reaches 0.43 and ZRank2 0.29. 1KTZ was also the worst validation target of homolog-free fold 4, so it is
bad on two different splits and in both arms here: a model failure, not seed noise. Next: **1PVH** (batch 2, 0.17 vs ZRank2 0.38). Validation: 1ZHI (0.21 $\to$ 0.14,
flat) and 6FOL (0.29). Largest per-target loss from the full cohort on test: 0.20 (1KTZ).

**Rank fusion still helps.** Chosen on validation: 3:1:1 (GATE : ZRank2 : Rosetta). On test against the full-arm ensemble:
$\langle\rho\rangle$ $+0.015$ [$+0.007$, $+0.025$] (0.748 $\to$ 0.763), top-1 0.60 $\to$ 0.80 ($+0.202$), worst target $-0.23 \to 0.00$, 21 helped and
7 harmed (largest loss 0.047).

**Decision.** Train on the full 563-target cohort from here on. Caveat: this changes amount and kind of data at once (all 151 extra
targets are from batches 2/3), so it does not show whether a size-matched set would do the same. To improve the worst target without
hurting others, 1KTZ is the case to study; fusion with Rosetta lifts it only partly.''')

notebook = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
path = Path(__file__).with_name('analyze_cohort_size_comparison.ipynb')
nbf.write(notebook, path)
subprocess.run([sys.executable, '-m', 'jupyter', 'nbconvert', '--to', 'notebook', '--execute', '--inplace',
                '--ExecutePreprocessor.timeout=1800', str(path)], check=True, cwd=path.parent)
print(path)
