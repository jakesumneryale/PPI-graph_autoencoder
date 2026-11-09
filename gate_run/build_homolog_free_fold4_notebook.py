"""Build the analysis of the homolog-free fold 4 runs (4 arms x 3 seeds, 10 epochs; HOMOLOG_FREE_FOLD4.md).

Reads gate_run/homolog_free_fold4/ (pull_homolog_free_fold4_results.sh); writes analyze_homolog_free_fold4.ipynb next to
this file, executes it, and exports figures/CSVs to homolog_free_fold4_analysis/. Works on partial results: finished arms
are analysed at their selected checkpoint, running arms through their validation history. The test split was read once
(8 Nov 2026) after the arm was chosen on validation; READ_TEST=0 rebuilds the validation-only view.
"""
import os
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip()))

md(r'''
# Homolog-free fold 4: ESM2 and the `aa_type` one-hot

Rank model (rank-loss weight 0.3, 2 targets $\times$ 8 decoys, 10 epochs) on homolog-free stratified fold 4: 263 training,
35 validation and 52 test targets, no validation or test target sharing a 30\% chain cluster with training (design:
`HOMOLOG_FREE_FOLD4.md`). Four arms $\times$ seeds 7, 17, 27:

| arm | ESM2 (layer 33, projection 16) | `aa_type` one-hot |
|---|---|---|
| A | no | yes |
| B | yes | yes |
| C | no | no |
| D | yes | no |

**Partial results** are supported: finished arms are analysed at their selected checkpoint, running arms only through
their validation history.

**Decision rule (fixed in advance).** Compare arms on validation (DockQ MSE, $\langle\rho\rangle$, top-1); read the test set
once, after that comparison. Done on 8 November 2026 (arm A chosen); `READ_TEST=0` hides the test sections.

Figures use LaTeX Computer Modern, large labels, full borders and no titles. Spreads are SD over seeds; paired intervals
are 95\% bootstraps over targets.
''')

code(r'''
from pathlib import Path
import json
import os
import re
import shutil
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score
import matplotlib as mpl
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

if shutil.which('latex') is None:
    raise RuntimeError('LaTeX is required to render the figures in Computer Modern.')
GATE = Path.cwd() if (Path.cwd() / 'homolog_free_fold4').is_dir() else Path.cwd() / 'gate_run'
ROOT = GATE / 'homolog_free_fold4'
EXPORT = GATE / 'homolog_free_fold4_analysis'; EXPORT.mkdir(exist_ok=True)
EXPANSION = Path('/scratch/ppi_target_expansion')
READ_TEST = os.environ.get('READ_TEST', '1') == '1'  # read once on 8 Nov 2026, after choosing arm A on validation
EPOCHS, SEEDS = 10, [7, 17, 27]
ARMS = ['arm_a_no_esm', 'arm_b_esm16', 'arm_c_no_aa', 'arm_d_esm16_no_aa']
LABEL = {'arm_a_no_esm': 'A: recipe', 'arm_b_esm16': 'B: + ESM2', 'arm_c_no_aa': r'C: $-$aa\_type', 'arm_d_esm16_no_aa': r'D: + ESM2, $-$aa\_type'}
COLOR = {'arm_a_no_esm': '#000000', 'arm_b_esm16': '#0072B2', 'arm_c_no_aa': '#D55E00', 'arm_d_esm16_no_aa': '#CC79A7'}

mpl.rcParams.update({'text.usetex': True, 'font.family': 'serif', 'font.serif': ['Computer Modern Roman'],
    'mathtext.fontset': 'cm', 'axes.labelsize': 23, 'xtick.labelsize': 17, 'ytick.labelsize': 17,
    'legend.fontsize': 17, 'axes.spines.top': True, 'axes.spines.right': True, 'axes.linewidth': 1.1})

def save(fig, name, dpi=180):
    fig.savefig(EXPORT / (name + '.pdf'), bbox_inches='tight')
    fig.savefig(EXPORT / (name + '.png'), dpi=dpi, bbox_inches='tight')
    plt.show()

def run_dir(arm, seed):
    return ROOT / arm / f'gate_rank_seed{seed}'

split = json.loads((ROOT / 'target_splits.json').read_text())['splits']
VAL_T, TEST_T = set(split['val']['targets']), set(split['test']['targets'])
new_targets = set(pd.read_csv(EXPANSION / 'targets_batch1.csv').pdb)
def group_of(t):
    return 'new' if t in new_targets else 'original'
''')

md(r'''## Status and checks

Per run: epochs finished and whether the final evaluation exists. For finished runs: the history never touched the test
split, the evaluated checkpoint is the lowest validation DockQ MSE, and validation predictions reproduce it. All finished
runs must share identical validation decoys and labels.''')

code(r'''
steps, history, preds, reports, status = [], [], {}, {}, []
for arm in ARMS:
    for seed in SEEDS:
        d = run_dir(arm, seed)
        if not (d / 'validation_steps.csv').exists():
            status.append(dict(arm=arm, seed=seed, epochs_done=0, last_step=0, final=False)); continue
        s = pd.read_csv(d / 'validation_steps.csv').assign(arm=arm, seed=seed)
        h = pd.read_csv(d / 'loss_history.csv').assign(arm=arm, seed=seed) if (d / 'loss_history.csv').exists() else pd.DataFrame()
        final = (d / 'prediction_metrics.json').exists()
        status.append(dict(arm=arm, seed=seed, epochs_done=len(h), last_step=int(s.global_step.max()), final=final))
        if not h.empty and not h.filter(regex='^test_').isna().all().all():
            raise ValueError(f'{arm}/{seed}: test split evaluated during training')
        steps.append(s); history.append(h)
        if not final: continue
        if h.epoch.max() != EPOCHS:
            raise ValueError(f'{arm}/{seed}: final metrics after {h.epoch.max()} of {EPOCHS} epochs')
        rep = json.loads((d / 'prediction_metrics.json').read_text())
        v = pd.read_csv(d / 'validation_predictions.csv')
        best = s.val_target_mse.min()
        if not np.isclose(rep['selected_checkpoint']['validation_target_mse'], best, rtol=1e-5):
            raise ValueError(f'{arm}/{seed}: evaluated checkpoint is not the best validation checkpoint')
        if not np.isclose(np.mean((v.predicted_target - v.true_target) ** 2), best, rtol=1e-5, atol=1e-7):
            raise ValueError(f'{arm}/{seed}: validation predictions do not reproduce the best validation MSE')
        preds[arm, seed] = dict(validation=v); reports[arm, seed] = rep
        if READ_TEST:
            t = pd.read_csv(d / 'test_predictions.csv')
            if not np.isclose(np.mean((t.predicted_target - t.true_target) ** 2), rep['test']['pooled_mse'], rtol=1e-6):
                raise ValueError(f'{arm}/{seed}: test predictions and metrics disagree')
            preds[arm, seed]['test'] = t
steps = pd.concat(steps, ignore_index=True); history = pd.concat(history, ignore_index=True)
status = pd.DataFrame(status); status.to_csv(EXPORT / 'status.csv', index=False)
display(status.pivot(index='arm', columns='seed', values='epochs_done').loc[ARMS].rename_axis(columns='epochs done, seed'))
DONE = [a for a in ARMS if all((a, s) in preds for s in SEEDS)]
RUNNING = [a for a in ARMS if a not in DONE and (steps.arm == a).any()]

first = preds[DONE[0], SEEDS[0]]['validation'][['target_id', 'graph_name', 'true_target']]
for key, p in preds.items():
    q = p['validation']
    if not (q.graph_name.equals(first.graph_name) and q.target_id.equals(first.target_id) and np.allclose(q.true_target, first.true_target)):
        raise ValueError(f'{key}: validation cohort or labels differ')
if set(first.target_id) != VAL_T:
    raise ValueError('validation predictions do not cover the manifest validation targets')
print(f'Finished arms: {DONE}; running: {RUNNING}; not started: {[a for a in ARMS if a not in DONE + RUNNING]}.')
print(f"Validation: {len(first):,} decoys / {first.target_id.nunique()} targets "
      f"({sum(group_of(t) == 'new' for t in VAL_T)} new, {sum(group_of(t) == 'original' for t in VAL_T)} original). "
      f"Test read: {READ_TEST}.")
''')

md(r'''## Training time

Minutes per epoch from the logs (array task 1/2/3 = seed 7/17/27).''')

code(r'''
rows = []
for arm in ARMS:
    for log in sorted((ROOT / arm / 'logs').glob('train_*.out')):
        seed = SEEDS[int(re.search(r'_(\d+)\.out$', log.name).group(1)) - 1]
        mins = [float(m) for m in re.findall(r'^Epoch \d+ .*\(([\d.]+) min\)$', log.read_text(), flags=re.M)]
        if mins: rows.append(dict(arm=arm, seed=seed, epochs=len(mins), min_per_epoch=np.mean(mins), hours=sum(mins) / 60))
timing = pd.DataFrame(rows); timing.to_csv(EXPORT / 'timing.csv', index=False)
display(timing.groupby('arm')[['epochs', 'min_per_epoch', 'hours']].mean().round(1))
''')

md(r'''## Learning curves

Validation DockQ MSE at every validation (every 6000 steps and at each epoch end) against epoch, all arms including those
still running (thin: seeds; thick: mean over the seeds that have reached that step). Right: training DockQ MSE per epoch.
The gap between the two is memorization.''')

code(r'''
spe = steps[(steps.end_of_epoch == 1) & (steps.epoch == 1)].global_step.iloc[0]
steps['epoch_float'] = steps.global_step / spe
fig, (a1, a2) = plt.subplots(1, 2, figsize=(22, 7.5), constrained_layout=True)
for arm in DONE + RUNNING:
    s = steps[steps.arm == arm]
    for seed in SEEDS:
        q = s[s.seed == seed]; a1.plot(q.epoch_float, q.val_target_mse, color=COLOR[arm], lw=.8, alpha=.35)
    m = s.groupby('global_step').agg(x=('epoch_float', 'mean'), v=('val_target_mse', 'mean'))
    a1.plot(m.x, m.v, color=COLOR[arm], lw=2.8, label=LABEL[arm] + ('' if arm in DONE else ' (running)'))
    h = history[history.arm == arm]
    if len(h):
        g = h.groupby('epoch').train_target_mse.mean(); a2.plot(g.index, g, color=COLOR[arm], lw=2.8, marker='o', ms=6, label=LABEL[arm])
for ax, ylab in ((a1, 'Validation DockQ MSE'), (a2, 'Training DockQ MSE')):
    ax.set_xlabel('Epoch'); ax.set_ylabel(ylab); ax.set_xlim(0, EPOCHS + .2)
a1.legend(frameon=False, loc='upper right')
save(fig, 'learning_curves')
''')

md(r'''### Running arms against the finished ones at the same step

Each running seed against the same seed of arm A at matched validation steps (same data order up to the arm difference).
Best-so-far is the value checkpoint selection would use if the run ended there.''')

code(r'''
rows = []
for arm in RUNNING:
    for seed in SEEDS:
        r = steps[(steps.arm == arm) & (steps.seed == seed)]
        if r.empty: continue
        a = steps[(steps.arm == 'arm_a_no_esm') & (steps.seed == seed)].set_index('global_step').val_target_mse
        c = steps[(steps.arm == 'arm_c_no_aa') & (steps.seed == seed)].set_index('global_step').val_target_mse
        last = r.global_step.max()
        rows.append(dict(arm=arm, seed=seed, epoch=round(last / spe, 2), val_mse_now=r.val_target_mse.iloc[-1], best_so_far=r.val_target_mse.min(),
                         armA_best_by_same_step=a.loc[:last].min(), armC_best_by_same_step=c.loc[:last].min(), armA_final_best=a.min()))
running_tab = pd.DataFrame(rows)
if len(running_tab): display(running_tab.round(4)); running_tab.to_csv(EXPORT / 'running_vs_arm_a.csv', index=False)
''')

md(r'''## Validation metrics at the selected checkpoint (finished arms)

Pooled MSE over decoys, macro (per-target mean) MSE, $\langle\rho\rangle$ = mean within-target Spearman, top-1 = mean true
DockQ of each target's top-ranked decoy, high recall/precision for true and predicted DockQ $\geq 0.80$, high AUC = ROC AUC
for true DockQ $\geq 0.80$. Bars: seed means; points: seeds; hatched bars: 3-seed ensemble.''')

code(r'''
def top1(y, s, names):
    return y[np.lexsort((names, -s))[0]]
def metrics_of(p):
    y = p.true_target.to_numpy(); f = p.predicted_target.to_numpy(); hi = y >= .8; ph = f >= .8
    per_t = p.groupby('target_id')[['graph_name', 'true_target', 'predicted_target']].apply(lambda g: pd.Series(dict(
        rho=spearmanr(g.true_target, g.predicted_target).statistic,
        top1=top1(g.true_target.to_numpy(), g.predicted_target.to_numpy(), g.graph_name.to_numpy()),
        mse=np.mean((g.predicted_target - g.true_target) ** 2),
        offset=g.predicted_target.mean() - g.true_target.mean(), spread=g.predicted_target.std() / g.true_target.std())))
    return dict(mse=np.mean((f - y) ** 2), macro_mse=per_t.mse.mean(), macro_rho=per_t.rho.mean(), top1=per_t.top1.mean(),
                high_recall=ph[hi].mean() if hi.any() else np.nan, high_precision=hi[ph].mean() if ph.any() else np.nan,
                high_auc=roc_auc_score(hi, f) if 0 < hi.sum() < len(hi) else np.nan), per_t
def ensemble(arm, sp):
    base = preds[arm, SEEDS[0]][sp].copy()
    base['predicted_target'] = np.mean([preds[arm, s][sp].predicted_target.to_numpy() for s in SEEDS], axis=0)
    return base
SPLITS = ['validation'] + (['test'] if READ_TEST else [])
rows, per_target = [], []
for (arm, seed), p in preds.items():
    for sp in SPLITS:
        for grp in ('all', 'original', 'new'):
            q = p[sp] if grp == 'all' else p[sp][p[sp].target_id.map(group_of) == grp]
            m, per_t = metrics_of(q)
            rows.append(dict(arm=arm, seed=seed, split=sp, group=grp, best_epoch=reports[arm, seed]['selected_checkpoint']['best_epoch'], **m))
            if grp == 'all': per_target.append(per_t.reset_index().assign(arm=arm, seed=seed, split=sp))
metrics = pd.DataFrame(rows); per_target = pd.concat(per_target, ignore_index=True); per_target['group'] = per_target.target_id.map(group_of)
metrics.to_csv(EXPORT / 'metrics_per_run.csv', index=False); per_target.to_csv(EXPORT / 'metrics_per_target.csv', index=False)
COLS = ['mse', 'macro_mse', 'macro_rho', 'top1', 'high_recall', 'high_precision', 'high_auc', 'best_epoch']
agg = metrics.groupby(['split', 'group', 'arm'])[COLS].agg(['mean', 'std']); agg.to_csv(EXPORT / 'metrics_by_arm.csv')
ens = pd.DataFrame([dict(arm=a, split=sp, **metrics_of(ensemble(a, sp))[0]) for a in DONE for sp in SPLITS]).set_index(['split', 'arm'])
ens.to_csv(EXPORT / 'ensemble.csv')
display(Markdown('**Validation, all 35 targets** (seed mean and SD):')); display(agg.loc[('validation', 'all')].round(4))
display(Markdown('**Validation by group** (seed mean $\\langle\\rho\\rangle$ / MSE):'))
display(metrics[metrics.split == 'validation'].pivot_table(index='arm', columns='group', values=['macro_rho', 'mse', 'top1']).round(4))
display(Markdown('**3-seed ensemble:**')); display(ens.round(4))

fig, axes = plt.subplots(1, 3, figsize=(24, 7), constrained_layout=True)
for ax, col, ylab in zip(axes, ('mse', 'macro_rho', 'top1'), ('Validation DockQ MSE', r'Validation $\langle\rho\rangle$', 'Validation top-1 DockQ')):
    for i, arm in enumerate(DONE):
        v = metrics[(metrics.split == 'validation') & (metrics.group == 'all') & (metrics.arm == arm)][col]
        ax.bar(2 * i, v.mean(), color=COLOR[arm], alpha=.85, edgecolor='black', lw=1)
        ax.scatter(np.full(len(v), 2 * i), v, color='white', edgecolor='black', s=55, lw=1, zorder=5)
        ax.bar(2 * i + .85, ens.loc[('validation', arm), col], color=COLOR[arm], alpha=.45, edgecolor='black', lw=1, hatch='//')
    ax.set_xticks([2 * i + .42 for i in range(len(DONE))], [LABEL[a] for a in DONE])
    ax.set_ylabel(ylab)
    lo = pd.concat([metrics[(metrics.split == 'validation') & (metrics.group == 'all') & metrics.arm.isin(DONE)][col], ens.loc['validation', col]])
    ax.set_ylim(lo.min() - (lo.max() - lo.min()) * .6, lo.max() + (lo.max() - lo.min()) * .3)
save(fig, 'validation_metrics')
''')

md(r'''## Choosing the arm on validation

Mean rank over the three selection metrics (validation MSE, $\langle\rho\rangle$, top-1; seed means; lower is better).''')

code(r'''
sel = metrics[(metrics.split == 'validation') & (metrics.group == 'all')].groupby('arm')[['mse', 'macro_rho', 'top1']].mean().loc[DONE]
ranks = pd.DataFrame({'mse': sel.mse.rank(), 'macro_rho': (-sel.macro_rho).rank(), 'top1': (-sel.top1).rank()})
ranks['mean_rank'] = ranks.mean(axis=1)
CHOSEN = ranks.mean_rank.idxmin()
display(sel.join(ranks.add_suffix(' rank')).round(4))
display(Markdown(f'**Chosen on validation: {LABEL[CHOSEN]}** (mean rank {ranks.mean_rank.min():.2f}).'))
''')

md(r'''## The 2$\times$2: paired per target

Each comparison changes one thing: B vs A and D vs C = adding ESM2 (with and without `aa_type`); C vs A and D vs B = removing
`aa_type` (without and with ESM2); D vs A both. Seed-mean per-target values; $\Delta\rho$ and $\Delta$top-1 positive favour the
first arm, $-\Delta$MSE positive means it has lower MSE. Helped/harmed count targets beyond 0.02 in $\rho$. In the figure: open =
validation, filled = test (test only after the choice above).''')

code(r'''
rng = np.random.default_rng(0)
def boot(v, n=10_000):
    v = np.asarray(v); idx = rng.integers(0, len(v), (n, len(v)))
    return v.mean(), *np.percentile(v[idx].mean(1), [2.5, 97.5])
def paired(sp, arm, base='arm_a_no_esm'):
    w = per_target[(per_target.split == sp) & per_target.arm.isin([arm, base])].groupby(['arm', 'target_id'])[['rho', 'mse', 'top1']].mean().unstack(0)
    return pd.DataFrame({'drho': w[('rho', arm)] - w[('rho', base)], 'dmse': -(w[('mse', arm)] - w[('mse', base)]),
                         'dtop1': w[('top1', arm)] - w[('top1', base)]})
PAIRS = [(a, b) for a, b in [('arm_b_esm16', 'arm_a_no_esm'), ('arm_d_esm16_no_aa', 'arm_c_no_aa'), ('arm_c_no_aa', 'arm_a_no_esm'),
                             ('arm_d_esm16_no_aa', 'arm_b_esm16'), ('arm_d_esm16_no_aa', 'arm_a_no_esm')] if a in DONE and b in DONE]
PAIR_LABEL = {p: f'{p[0][4].upper()} vs {p[1][4].upper()}' for p in PAIRS}
rows = []
for arm, base in PAIRS:
    for sp in SPLITS:
        d = paired(sp, arm, base)
        for grp in ('all', 'original', 'new'):
            dd = d if grp == 'all' else d[d.index.map(group_of) == grp]
            for metric in dd:
                mean, lo, hi = boot(dd[metric])
                rows.append(dict(comparison=PAIR_LABEL[arm, base], arm=arm, base=base, split=sp, group=grp, metric=metric, n=len(dd), mean=mean, lo=lo, hi=hi,
                                 wilcoxon_p=wilcoxon(dd[metric]).pvalue, helped=int((dd[metric] > .02).sum()) if metric == 'drho' else np.nan,
                                 harmed=int((dd[metric] < -.02).sum()) if metric == 'drho' else np.nan))
eff = pd.DataFrame(rows); eff.to_csv(EXPORT / 'paired_2x2.csv', index=False)
display(eff[eff.group == 'all'].set_index(['comparison', 'split', 'metric'])[['n', 'mean', 'lo', 'hi', 'wilcoxon_p', 'helped', 'harmed']].round(4))
display(Markdown('**$\\Delta\\rho$ by target group:**'))
display(eff[(eff.group != 'all') & (eff.metric == 'drho')].set_index(['comparison', 'split', 'group'])[['n', 'mean', 'lo', 'hi', 'helped', 'harmed']].round(4))

fig, axes = plt.subplots(1, 3, figsize=(27, 7.5), constrained_layout=True)
PC = ['#0072B2', '#56B4E9', '#D55E00', '#E69F00', '#CC79A7']
for ax, metric, ylab in zip(axes, ('drho', 'dmse', 'dtop1'), (r'$\Delta\rho$', r'$-\Delta$MSE', r'$\Delta$top-1')):
    for i, p in enumerate(PAIRS):
        for dx, sp, filled in ((-.14, 'validation', False), (.14, 'test', True)):
            e = eff[(eff.comparison == PAIR_LABEL[p]) & (eff.split == sp) & (eff.group == 'all') & (eff.metric == metric)]
            if e.empty: continue
            e = e.iloc[0]
            ax.errorbar(i + dx, e['mean'], yerr=[[e['mean'] - e.lo], [e.hi - e['mean']]], fmt='o', ms=12, color=PC[i],
                        mfc=PC[i] if filled else 'white', mec=PC[i], mew=2, capsize=5, lw=2)
    ax.axhline(0, color='0.3', lw=1.2); ax.set_xticks(range(len(PAIRS)), [PAIR_LABEL[p] for p in PAIRS]); ax.set_xlim(-.5, len(PAIRS) - .5)
    ax.set_ylabel(ylab)
save(fig, 'paired_2x2')
GC = {'original': '#0072B2', 'new': '#009E73'}
''')

md(r'''## Against Rosetta, ZRank2 and PyDock (validation)

Raw-score $\rho$ as in the PRE paper (more negative is better; GATE's predicted DockQ negated, seed mean per target),
every method on the same decoys, ordered best to worst, $\pm 1$ SD over targets. `2wmp` and `3qc8` are scored on relaxed decoys
that are not GATE's and are left out, as are targets lacking classical scores.''')

code(r'''
sys.path.insert(0, str(GATE / 'ch3_comparison'))
from raw_score_parsers import PARSERS, parse_dockq, base_key
BALANCED = Path('/scratch/uniformly_sampled_ppi_data/all_supersampled_balanced_datasets 3/all_supersampled_balanced_datasets')
BM55 = Path('/scratch/ppi_scoring_data/bm_55_scoring')
NEW_SCORES = EXPANSION / 'results' / 'scores'
CLASSICAL = ['Rosetta', 'ZRank2', 'PyDock']
EXCLUDE = {'2oul', '2wmp', '3qc8', '3k9p'}

def score_table(t):
    if t in new_targets:
        tab = pd.concat([pd.read_csv(NEW_SCORES / f'{t}_{k}_scores.csv', index_col=0) for k in ('sampled', 'random')])
    elif (BALANCED / f'{t}_supersampled_balanced_scores.csv').exists():
        tab = pd.read_csv(BALANCED / f'{t}_supersampled_balanced_scores.csv')
    else:
        d = BM55 / f'scores_sampled_{t}'; frames = []
        files = {'ZRank': ('ZRank2', 'zrank_files_{k}_{t}.txt.zr.out'), 'Rosetta': ('Rosetta', 'rosetta_scores_{k}_{t}.txt'),
                 'PyDock': ('PyDock', 'pydock_scores_{t}_{k}.txt')}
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
    ref = preds[DONE[0], SEEDS[0]][sp]
    for t in sorted(ref.target_id.unique()):
        if t in EXCLUDE: dropped.append(t); continue
        ours = ref[ref.target_id == t][['graph_name', 'true_target']]
        try: j = ours.merge(score_table(t), left_on='graph_name', right_on='decoy', how='left')
        except FileNotFoundError: dropped.append(t); continue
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
    return pd.DataFrame(rows).assign(group=lambda x: x.target.map(group_of)), dropped
SF = {}
for sp in SPLITS:
    SF[sp], dropped = classical_vs_gate(sp); SF[sp].to_csv(EXPORT / f'scoring_functions_per_target_{sp}.csv', index=False)
    print(f'{sp}: {SF[sp].target.nunique()} targets compared; left out {dropped}')
sf = SF['validation']
summary = sf.groupby('method')[['rho', 'top1']].agg(['mean', 'std']); order = summary[('rho', 'mean')].sort_values().index.tolist()
display(summary.loc[order].round(3))
F7 = {'ZRank2': ('^', '#191970', 'ZRank2'), 'PyDock': ('h', '#FF8C00', 'PyDock'), 'Rosetta': ('s', '#228B22', 'Rosetta')}
MK = {'arm_a_no_esm': 'o', 'arm_b_esm16': 'D', 'arm_c_no_aa': 'v', 'arm_d_esm16_no_aa': 'p'}
for a in ARMS: F7[a] = (MK[a], COLOR[a], f'GATE ({LABEL[a]})')
fig, ax = plt.subplots(figsize=(10, 8))
for i, m in enumerate(order):
    mk, c, _ = F7[m]; mu, sd = summary.loc[m, ('rho', 'mean')], summary.loc[m, ('rho', 'std')]
    ax.vlines(i, mu - sd, mu + sd, color=c, lw=2); ax.plot(i, mu, marker=mk, ms=20, mfc='white', mec=c, mew=1.8, ls='none', zorder=5)
ax.set_xticks(range(len(order)), [F7[m][2] for m in order], rotation=55, ha='right', rotation_mode='anchor', fontsize=18)
ax.set_xlim(-.6, len(order) - .4); ax.set_ylabel(r'Validation $\langle \rho \rangle_t$', fontsize=24)
save(fig, 'fig7a_style_average_rho_validation')
''')

md(r'''## Worst-target scorecard

The standing question: **which target is worst, and does a change help it without hurting the others?** Per split: worst,
10th-percentile and bottom-5 mean $\rho$ per method (sign flipped so higher is better; GATE = seed mean per target), targets
helped/harmed by more than 0.02 relative to arm A, and the largest loss. Then the worst targets of the chosen arm, with each seed,
the other arms, the classical functions, and the target's offset (mean predicted $-$ mean true DockQ) and spread ratio (predicted SD /
true SD; below 0.25 = flat).''')

code(r'''
props = pd.read_csv(EXPANSION / 'dataset_comparison_analysis' / 'structure_properties.csv').set_index('target')
props['interface_fraction'] = props.interface_residues / props.n_residues
def scorecard(sp):
    B = -SF[sp].pivot_table(index='target', columns='method', values='rho')
    rows = []
    for m in DONE + ['ZRank2', 'PyDock', 'Rosetta']:
        v = B[m].sort_values(); d = B[m] - B['arm_a_no_esm']
        rows.append(dict(method=m, worst_target=v.index[0], worst_rho=v.iloc[0], second_worst=v.index[1], bottom5_mean=v.iloc[:5].mean(), p10=v.quantile(.1),
                         mean=v.mean(), helped_vs_A=int((d > .02).sum()), harmed_vs_A=int((d < -.02).sum()), largest_loss_vs_A=d.min()))
    return pd.DataFrame(rows).set_index('method')
def worst_table(sp, n=8):
    pt = per_target[per_target.split == sp]
    seedw = pt[pt.arm == CHOSEN].pivot_table(index='target_id', columns='seed', values='rho').add_prefix('seed ')
    shape = pt.groupby(['arm', 'target_id'])[['offset', 'spread']].mean()
    worst = pt[pt.arm == CHOSEN].groupby('target_id').rho.mean().sort_values().index[:n]
    wt = pd.DataFrame(index=worst); wt['group'] = [group_of(t) for t in worst]
    for a in DONE: wt[a[4].upper()] = pt[pt.arm == a].groupby('target_id').rho.mean().loc[worst]
    wt = wt.join(-SF[sp].pivot_table(index='target', columns='method', values='rho')[CLASSICAL]).join(seedw)
    wt['offset'] = shape.loc[CHOSEN].offset.loc[worst]; wt['spread'] = shape.loc[CHOSEN].spread.loc[worst]
    return wt.join(props[['n_residues', 'interface_fraction']]), worst
WORST = {}
for sp in SPLITS:
    card = scorecard(sp); card.to_csv(EXPORT / f'worst_target_scorecard_{sp}.csv')
    wt, WORST[sp] = worst_table(sp); wt.to_csv(EXPORT / f'worst_targets_{sp}.csv')
    display(Markdown(f'**{sp}** (chosen arm: {LABEL[CHOSEN]})')); display(card.round(3)); display(wt.round(3))
''')

md(r'''### What makes a target hard?

Across targets: does the chosen arm's $\rho$ (seed mean) track its offset, its spread, its interface share or its size, and do the
classical functions find the same targets hard? Spearman correlations; the scatter puts GATE against ZRank2 per target (below the
diagonal favours GATE), with the five worst GATE targets named. Left: validation; right: test (if read).''')

code(r'''
rows = {}
fig, axes = plt.subplots(1, len(SPLITS), figsize=(9.5 * len(SPLITS), 9.5), constrained_layout=True, squeeze=False)
for ax, sp in zip(axes[0], SPLITS):
    pt = per_target[per_target.split == sp]
    G = pt[pt.arm == CHOSEN].groupby('target_id')[['rho', 'offset', 'spread']].mean().join(props[['n_residues', 'interface_fraction']])
    G = G.join(-SF[sp].pivot_table(index='target', columns='method', values='rho')[['ZRank2']])
    rows[sp] = {c: spearmanr(G.rho, G[c], nan_policy='omit').statistic for c in ['offset', 'spread', 'n_residues', 'interface_fraction', 'ZRank2']}
    z = SF[sp].pivot_table(index='target', columns='method', values='rho')
    lim = (-1.02, .32); ax.plot(lim, lim, color='0.4', ls='--', lw=1.3)
    for g, c in GC.items():
        q = z[z.index.map(group_of) == g]; ax.scatter(q.ZRank2, q[CHOSEN], s=95, color=c, edgecolors='black', lw=.5, alpha=.9, label=g.capitalize())
    for t in z[CHOSEN].sort_values(ascending=False).index[:5]:
        ax.annotate(t.upper(), (z.loc[t, 'ZRank2'], z.loc[t, CHOSEN]), xytext=(7, 5), textcoords='offset points', fontsize=15)
    ax.set(xlim=lim, ylim=lim); ax.set_aspect('equal', adjustable='box'); ax.set_xlabel(rf'ZRank2 $\rho$ ({sp})'); ax.set_ylabel(rf'GATE ({LABEL[CHOSEN]}) $\rho$')
    ax.legend(frameon=False, loc='upper left')
display(pd.DataFrame(rows).round(2).rename_axis('Spearman r with chosen-arm rho'))
save(fig, 'gate_vs_zrank2_per_target')
''')

md(r'''## Per-target predictions, worst targets

Arm A and the chosen arm (arm B if A is chosen) at their lowest-validation-MSE seed, for the eight worst targets of the chosen arm on each split read.''')

code(r'''
lim = (-.05, 1.08)
val_seed = {a: int(metrics[(metrics.split == 'validation') & (metrics.group == 'all') & (metrics.arm == a)].set_index('seed').mse.idxmin()) for a in DONE}
SHOW = ['arm_a_no_esm', CHOSEN if CHOSEN != 'arm_a_no_esm' else 'arm_b_esm16']
for sp in SPLITS:
    fig, axes = plt.subplots(2, 4, figsize=(19, 10), sharex=True, sharey=True, constrained_layout=True)
    for ax, t in zip(axes.flat, WORST[sp]):
        ax.text(.04, .96, rf'\textbf{{{t.upper()}}}', transform=ax.transAxes, va='top', fontsize=17, bbox=dict(facecolor='white', edgecolor='none', alpha=.8, pad=1.5))
        for k, a in enumerate(SHOW):
            g = preds[a, val_seed[a]][sp]; g = g[g.target_id == t]
            ax.scatter(g.true_target, g.predicted_target.clip(*lim), color=COLOR[a], alpha=.25, s=14, edgecolors='none', rasterized=True)
            ax.text(.04, .96 - .09 * (k + 1), rf'{a[4].upper()} $\rho = {spearmanr(g.true_target, g.predicted_target).statistic:.2f}$', transform=ax.transAxes, va='top',
                    fontsize=16, color=COLOR[a], bbox=dict(facecolor='white', edgecolor='none', alpha=.8, pad=1.5))
        ax.plot(lim, lim, color='0.45', ls='--', lw=1.2); ax.set(xlim=lim, ylim=lim, xticks=[0, .5, 1], yticks=[0, .5, 1]); ax.set_aspect('equal', adjustable='box')
    for ax in axes[-1]: ax.set_xlabel('Observed DockQ')
    for ax in axes[:, 0]: ax.set_ylabel('Predicted DockQ')
    save(fig, f'{sp}_worst_targets_predictions', dpi=150)
''')

md(r'''## Test set

Read once, after the validation choice (`READ_TEST=1`); the 2$\times$2 and scorecard above then include it. Here: all four arms
on test by group, the 3-seed ensembles, every method against the classical functions, and the chosen arm head-to-head with
ZRank2. $\Delta\rho = \rho_{\mathrm{ZRank2}} - \rho_{\mathrm{GATE}}$ (raw-score sign, so positive favours GATE); a win needs a margin
above 0.02; $p$ from the sign test on wins and losses.''')

code(r'''
from scipy.stats import binomtest
if not READ_TEST:
    display(Markdown(f'**Test not read.** Rebuild with `READ_TEST=1` once the arm is chosen on validation.'))
else:
    display(metrics[metrics.split == 'test'].pivot_table(index='arm', columns='group', values=['mse', 'macro_rho', 'top1']).loc[DONE].round(4))
    display(Markdown('**3-seed ensembles, test:**')); display(ens.loc['test'].round(4))
    st = SF['test'].groupby('method')[['rho', 'top1']].agg(['mean', 'std']); order_t = st[('rho', 'mean')].sort_values().index.tolist()
    display(st.loc[order_t].round(3))
    fig, ax = plt.subplots(figsize=(10, 8))
    for i, m in enumerate(order_t):
        mk, c, _ = F7[m]; mu, sd = st.loc[m, ('rho', 'mean')], st.loc[m, ('rho', 'std')]
        ax.vlines(i, mu - sd, mu + sd, color=c, lw=2); ax.plot(i, mu, marker=mk, ms=20, mfc='white', mec=c, mew=1.8, ls='none', zorder=5)
    ax.set_xticks(range(len(order_t)), [F7[m][2] for m in order_t], rotation=55, ha='right', rotation_mode='anchor', fontsize=18)
    ax.set_xlim(-.6, len(order_t) - .4); ax.set_ylabel(r'Test $\langle \rho \rangle_t$', fontsize=24)
    save(fig, 'fig7a_style_average_rho_test')
    rows = []
    for sp in SPLITS:
        Z = SF[sp].pivot_table(index='target', columns='method', values='rho')
        for grp in ('all', 'original', 'new'):
            z = Z if grp == 'all' else Z[Z.index.map(group_of) == grp]
            d = z.ZRank2 - z[CHOSEN]; mean, lo, hi = boot(d); w, l = int((d > .02).sum()), int((d < -.02).sum())
            rows.append(dict(split=sp, group=grp, n=len(z), gate=z[CHOSEN].mean(), zrank2=z.ZRank2.mean(), delta=mean, lo=lo, hi=hi,
                             gate_wins=w, zrank2_wins=l, sign_p=binomtest(w, w + l).pvalue if w + l else np.nan))
    H2H = pd.DataFrame(rows); H2H.to_csv(EXPORT / 'head_to_head_zrank2.csv', index=False); display(H2H.round(3))
''')

md(r'''## Improving the worst targets: rank fusion

As in the rank-sweep notebook: per target, a weighted average of each decoy's within-target rank under the chosen arm's 3-seed
ensemble, ZRank2 and Rosetta. Nothing is trained; the weights are chosen on validation only (largest validation $\langle\rho\rangle$
among weightings harming at most 15\% of validation targets by more than 0.02 relative to the GATE ensemble), then applied to test.''')

code(r'''
from scipy.stats import rankdata
WEIGHTS = {'GATE only': (1, 0, 0), '1:1:1': (1, 1, 1), '2:1:1': (2, 1, 1), '3:1:1': (3, 1, 1), '4:1:1': (4, 1, 1), '2:1:0': (2, 1, 0), '4:1:0': (4, 1, 0), '3:0:1': (3, 0, 1)}
def fusion(sp):
    base = ensemble(CHOSEN, sp); rows = []
    for t, g in base.groupby('target_id'):
        if t in EXCLUDE: continue
        try: j = g.merge(score_table(t), left_on='graph_name', right_on='decoy', how='left')
        except FileNotFoundError: continue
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
if READ_TEST:
    pf = FUS['test'].pivot(index='target', columns='weights', values=['rho', 'top1'])
    for m in ('rho', 'top1'):
        e = boot(pf[(m, FUSION)] - pf[(m, 'GATE only')]); print(f'Test, {FUSION} vs GATE ensemble: delta {m} {e[0]:+.3f} [{e[1]:+.3f}, {e[2]:+.3f}]')
    display(pf['rho'].loc[pf[('rho', 'GATE only')].sort_values().index[:8], ['GATE only', FUSION]].round(3))
''')

md(r'''## Readout''')

code(r'''
def ms(sp, grp, arm, col, f='.4f'):
    return f"{agg.loc[(sp, grp, arm), (col, 'mean')]:{f}} ± {agg.loc[(sp, grp, arm), (col, 'std')]:{f}}"
lines = [f'Finished: {", ".join(LABEL[a] for a in DONE)}. Seed mean ± SD; validation, 35 targets.', '',
         '| arm | val MSE | val ⟨ρ⟩ | ⟨ρ⟩ original | ⟨ρ⟩ new | val top-1 | ensemble ⟨ρ⟩ | epoch |', '|---|---|---|---|---|---|---|---|']
for a in DONE:
    lines.append(f"| {LABEL[a]} | {ms('validation', 'all', a, 'mse')} | {ms('validation', 'all', a, 'macro_rho', '.3f')} | {ms('validation', 'original', a, 'macro_rho', '.3f')} | "
                 f"{ms('validation', 'new', a, 'macro_rho', '.3f')} | {ms('validation', 'all', a, 'top1', '.3f')} | {ens.loc[('validation', a), 'macro_rho']:.3f} | "
                 f"{ms('validation', 'all', a, 'best_epoch', '.1f')} |")
for p in PAIRS:
  for sp in SPLITS:
    r = eff[(eff.comparison == PAIR_LABEL[p]) & (eff.split == sp) & (eff.group == 'all')].set_index('metric')
    lines.append(f"\n{PAIR_LABEL[p]}, {sp}: Δρ {r.loc['drho', 'mean']:+.3f} [{r.loc['drho', 'lo']:+.3f}, {r.loc['drho', 'hi']:+.3f}] "
                 f"({int(r.loc['drho', 'helped'])} helped / {int(r.loc['drho', 'harmed'])} harmed); −ΔMSE {r.loc['dmse', 'mean']:+.4f} [{r.loc['dmse', 'lo']:+.4f}, {r.loc['dmse', 'hi']:+.4f}]; "
                 f"Δtop-1 {r.loc['dtop1', 'mean']:+.3f} [{r.loc['dtop1', 'lo']:+.3f}, {r.loc['dtop1', 'hi']:+.3f}]")
text = '\n'.join(lines); display(Markdown(text)); _ = (EXPORT / 'readout.md').write_text(text)
''')

md(r'''## Interpretation

Final results, all 12 runs (pulled 8 November 2026). The arm was chosen on validation (A, mean rank 1.67; D 2.0, B 3.0, C 3.3), then
the test set (52 targets, never read before, no homolog in training) was read once.

**Keep the recipe (arm A).** Test, seed mean: MSE 0.0421, $\langle\rho\rangle$ 0.754, top-1 0.633; 3-seed ensemble 0.0398 / 0.773 / 0.634.
B and D match its $\langle\rho\rangle$ (0.754 both) but lose top-1 by 0.11--0.15 (intervals exclude zero on test) and have higher MSE.

**`aa_type` matters when there is no ESM2.** C vs A: $\Delta\rho = -0.066$ on validation and $-0.057$ [$-0.089$, $-0.029$] on test (30 targets
harmed, 7 helped), top-1 $-0.086$. Same direction and size on both splits. C also fits training worse, so the one-hot carries real signal.

**ESM2 at projection 16 memorizes the training targets.** Training DockQ MSE is 0.028 after one epoch (A 0.058) and 0.010 at the end
(A 0.025), while validation MSE climbs from about 0.043 at step 6,000 to about 0.08 by epoch 10. Every B and D seed selected a checkpoint
from steps 6,000--12,000, i.e. the first 2--5\% of training. The plausible reason is the same as with projection 64: per-residue
embeddings identify each target, so the model can learn each training target's DockQ distribution instead of the structure--quality
relation. The B/D results are therefore results of almost untrained models, and the 2$\times$2 reads as:
- ESM2 replaces the one-hot: D vs C $\Delta\rho = +0.073$ (val) / $+0.057$ (test), D vs B $\approx 0$. With ESM2 present, `aa_type` adds nothing.
- ESM2 does not add to the one-hot: B vs A $\Delta\rho = +0.001$ / $0.000$, top-1 worse.
- To use ESM2 at all it needs regularization against target identity (smaller projection, dropout on the ESM channel, or
  freezing the projection), not more epochs.

**The early-stopped ESM2 models fail on different targets.** On test B is far better than A on 2HSM (0.88 vs 0.45), 2HRK (0.87 vs 0.60),
6OVM (0.81 vs 0.59) and 2V8S (0.53 vs 0.16), and worse on 8BZR (0.23 vs 0.62) and 1Y64. The mean is level, but the errors are not shared,
so an A+B prediction average is a cheap thing to try (not done here).

**GATE vs ZRank2 on a clean, unread test set.** On 49 comparable test targets arm A's $\langle\rho\rangle_t$ is $-0.755$ against ZRank2
$-0.723$ ($\Delta = +0.032$ [$-0.001$, $+0.066$]); GATE wins 24 targets and loses 11 at a margin above 0.02 (sign test $p = 0.04$). On the 28 new
targets 18 to 3 ($p = 0.001$); on the 21 original targets 6 to 8 (level). On validation it was level ($-0.697$ vs $-0.719$, 8 to 13). Rosetta again
picks the best single decoy far better (top-1 0.78 vs 0.64). Defensible statement: GATE is at least level with ZRank2 on targets with no
homolog in training and ahead on more targets than not, mostly new ones; the mean advantage is borderline.

**Worst targets.** Validation: 1KTZ (A $\rho = -0.33$, all three seeds negative), with wrong poses predicted above near-native ones,
as for 1KAC in the earlier fold; the TGF-$\beta$3 homodimer-face explanation is still unchecked. Test: **2V8S** ($\rho = 0.16$, seeds 0.16/0.13/0.19,
not flat: spread ratio 0.46), then **2IWT** (0.22; over-predicted by +0.12 and not compressed, spread ratio 1.0). 2IWT is hard for everything
(ZRank2 $-0.02$, PyDock $-0.31$, Rosetta 0.09), so no classical function rescues it; on 2V8S ZRank2 (0.50) and PyDock (0.58) do far better than GATE.
Across targets, hardness is shared with ZRank2 (Spearman $r = 0.82$ val, 0.69 test) and tracks GATE's prediction spread ($r = 0.78$ / 0.57).

**Improving the worst targets without hurting the others: rank fusion holds up.** Weights chosen on validation alone (3:1:1, GATE ensemble
: ZRank2 : Rosetta) on test: $\langle\rho\rangle$ $+0.012$ [$+0.003$, $+0.022$], top-1 0.636 to 0.801 ($+0.165$ [$+0.099$, $+0.237$]), worst target 0.157 to
0.220, 10th percentile 0.648 to 0.674, 15 targets helped and only 2 harmed (largest loss 0.042). 2V8S rises from 0.16 to 0.29; 2IWT does not
move. This is the second fold where 3:1:1 is the validation choice and helps on test, so it is the most reliable fix for hard targets so far.

**Limitations.** One fold, three seeds. 2HSM and three other test targets lack classical scores and are absent from those comparisons. The B/D
conclusions are about ESM2 as wired here (layer 33, projection 16, no extra regularization), not ESM2 in general.
''')

notebook = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
path = Path(__file__).with_name('analyze_homolog_free_fold4.ipynb')
nbf.write(notebook, path)
subprocess.run([sys.executable, '-m', 'jupyter', 'nbconvert', '--to', 'notebook', '--execute', '--inplace',
                '--ExecutePreprocessor.timeout=1800', str(path)], check=True, cwd=path.parent)
print(path)
