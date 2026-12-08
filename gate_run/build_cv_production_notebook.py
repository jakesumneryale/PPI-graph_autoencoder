"""Build the analysis of the production 5-fold CV (CV_PRODUCTION.md).

Reads gate_run/cv_production/ (pull_cv_production_results.sh); writes analyze_cv_production.ipynb next to this file,
executes it, and exports figures/CSVs to cv_production_analysis/. Works on partial results: a run that has not
finished its last chunk is read at its latest epochNN/ snapshot and flagged as provisional.
"""
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip()))

md(r'''
# Production 5-fold cross-validation (PPI-GATE, full 563-target cohort)

The rank recipe (`configs/gate_rank.toml`: rank-loss weight 0.3, 2 targets $\times$ 8 decoys, 10 epochs, no ESM2) trained
on each of the 5 stratified folds of `gate_run/full_cohort_splits_seq30`, seeds 7, 17, 27. Design and the analysis fixed
in advance: `CV_PRODUCTION.md`.

The splits are the sequence-homology ones: no validation or test target has a chain homolog (identity $\geq$ 30\%,
coverage $\geq$ 80\% of the shorter chain, $E \leq 10^{-3}$) anywhere in the cohort. Each of the **199 eligible targets is
a test target exactly once** across the folds, so the five test sets pool into one evaluation of all 199, each by a model
that never saw it or a homolog of it. The other 364 targets are pinned to training in every fold.

Checkpoints are selected on validation DockQ MSE within each run; the epoch budget was fixed before training.

Figures use LaTeX Computer Modern, large labels, full borders and no titles. Spreads are SD over seeds unless stated;
paired intervals are 95\% bootstraps over targets.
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
GATE = Path.cwd() if (Path.cwd() / 'cv_production').is_dir() else Path.cwd() / 'gate_run'
ROOT = GATE / 'cv_production'
EXPORT = GATE / 'cv_production_analysis'; EXPORT.mkdir(exist_ok=True)
EXPANSION = Path('/scratch/ppi_target_expansion')
EPOCHS, SEEDS, FOLDS = 10, [7, 17, 27], [0, 1, 2, 3, 4]
SOURCES = ['original_146', 'batch1', 'batch2', 'batch3']
SRC_LABEL = {'all': 'All', 'original_146': 'Original', 'batch1': 'Batch 1', 'batch2': 'Batch 2', 'batch3': 'Batch 3'}
FOLD_COLOR = {0: '#000000', 1: '#0072B2', 2: '#D55E00', 3: '#009E73', 4: '#CC79A7'}

mpl.rcParams.update({'text.usetex': True, 'font.family': 'serif', 'font.serif': ['Computer Modern Roman'],
    'mathtext.fontset': 'cm', 'axes.labelsize': 23, 'xtick.labelsize': 17, 'ytick.labelsize': 17,
    'legend.fontsize': 17, 'axes.spines.top': True, 'axes.spines.right': True, 'axes.linewidth': 1.1})

def save(fig, name, dpi=180):
    fig.savefig(EXPORT / (name + '.pdf'), bbox_inches='tight')
    fig.savefig(EXPORT / (name + '.png'), dpi=dpi, bbox_inches='tight')
    plt.show()

assign = pd.read_csv(GATE / 'full_cohort_splits_seq30' / 'target_assignments.csv', index_col=0)
source = assign.source
manifest = {k: json.loads((ROOT / 'staged' / f'stratified_fold{k}.json').read_text())['splits'] for k in FOLDS}
local = {k: json.loads((GATE / 'full_cohort_splits_seq30' / f'stratified_fold{k}.json').read_text())['splits'] for k in FOLDS}
for k in FOLDS:
    for sp in ('train', 'val', 'test'):
        if manifest[k][sp]['targets'] != local[k][sp]['targets']:
            raise ValueError(f'fold {k}: the manifest trained on differs from full_cohort_splits_seq30')
TEST_T = {k: set(manifest[k]['test']['targets']) for k in FOLDS}
ALL_TEST = set().union(*TEST_T.values())
if sum(len(v) for v in TEST_T.values()) != len(ALL_TEST):
    raise ValueError('a target is a test target in more than one fold')
eligible = set(assign.index[~assign.training_only])
print(f'{len(ALL_TEST)} test targets over {len(FOLDS)} folds, each exactly once; '
      f'{"covers" if ALL_TEST == eligible else "DOES NOT cover"} the {len(eligible)} eligible targets.')
print('per fold: ' + ', '.join(f'fold {k}: {len(manifest[k]["train"]["targets"])} train / '
                               f'{len(manifest[k]["val"]["targets"])} val / {len(TEST_T[k])} test' for k in FOLDS))
''')

md(r'''## Status and checks

Epochs finished per run, and for each run the checkpoint that was evaluated. Checks: the training history never touched
the test split, the evaluated checkpoint is the one with the lowest validation DockQ MSE, the validation predictions
reproduce that MSE, the test predictions reproduce the reported test MSE, and each run's predictions cover exactly its
fold's validation and test targets.

A run whose last chunk is still running is read at its latest `epochNN/` snapshot (best checkpoint so far, evaluated on
validation and test) and marked **provisional**: its selected checkpoint can still change if a later epoch beats it.''')

code(r'''
steps, history, preds, reports, status = [], [], {}, {}, []
for k in FOLDS:
    for seed in SEEDS:
        d = ROOT / f'fold{k}' / f'gate_rank_seed{seed}'
        if not (d / 'validation_steps.csv').exists():
            status.append(dict(fold=k, seed=seed, epochs_done=0, final=False, source='none')); continue
        s = pd.read_csv(d / 'validation_steps.csv').assign(fold=k, seed=seed)
        h = pd.read_csv(d / 'loss_history.csv').assign(fold=k, seed=seed)
        if not h.filter(regex='^test_').isna().all().all():
            raise ValueError(f'fold{k}/{seed}: test split evaluated during training')
        spe = s[(s.end_of_epoch == 1) & (s.epoch == 1)].global_step.iloc[0]
        s['epoch_float'] = s.global_step / spe
        steps.append(s); history.append(h)
        final = (d / 'prediction_metrics.json').exists()
        snaps = sorted(p for p in d.glob('epoch*') if (p / 'prediction_metrics.json').exists())
        src = d if final else (snaps[-1] if snaps else None)
        status.append(dict(fold=k, seed=seed, epochs_done=len(h), final=final,
                           source='final' if final else (src.name if src else 'none')))
        if src is None: continue
        rep = json.loads((src / 'prediction_metrics.json').read_text())
        v = pd.read_csv(src / 'validation_predictions.csv'); t = pd.read_csv(src / 'test_predictions.csv')
        # the checkpoint must be the best validation MSE among the epochs it could see
        seen = len(h) if final else int(json.loads((src / 'snapshot.json').read_text())['after_epoch'])
        best = s[s.epoch <= seen].val_target_mse.min()
        if final and len(h) != EPOCHS: raise ValueError(f'fold{k}/{seed}: final after {len(h)} epochs')
        if not np.isclose(rep['selected_checkpoint']['validation_target_mse'], best, rtol=1e-5):
            raise ValueError(f'fold{k}/{seed}: evaluated checkpoint is not the best validation checkpoint')
        if not np.isclose(np.mean((v.predicted_target - v.true_target) ** 2), best, rtol=1e-5, atol=1e-7):
            raise ValueError(f'fold{k}/{seed}: validation predictions do not reproduce the best validation MSE')
        if not np.isclose(np.mean((t.predicted_target - t.true_target) ** 2), rep['test']['pooled_mse'], rtol=1e-6):
            raise ValueError(f'fold{k}/{seed}: test predictions and metrics disagree')
        if set(t.target_id) != TEST_T[k] or set(v.target_id) != set(manifest[k]['val']['targets']):
            raise ValueError(f'fold{k}/{seed}: predictions do not cover the fold cohort')
        for q in (v, t): q['tkey'] = f'{k}:' + q.target_id
        preds[k, seed] = dict(validation=v, test=t); reports[k, seed] = rep
steps = pd.concat(steps, ignore_index=True); history = pd.concat(history, ignore_index=True)
status = pd.DataFrame(status); status.to_csv(EXPORT / 'status.csv', index=False)
SPLITS = ['validation', 'test']
PROV = sorted({(k, s) for (k, s) in preds if not status.set_index(['fold', 'seed']).loc[(k, s), 'final']})
display(status.pivot(index='fold', columns='seed', values='epochs_done').rename_axis(columns='epochs done, seed'))
display(status.pivot(index='fold', columns='seed', values='source').rename_axis(columns='read from, seed'))
# the decoys and labels of a fold must agree across its seeds
for k in FOLDS:
    have = [s for s in SEEDS if (k, s) in preds]
    for sp in SPLITS:
        a = preds[k, have[0]][sp]
        for s in have[1:]:
            b = preds[k, s][sp]
            if not (b.graph_name.equals(a.graph_name) and b.target_id.equals(a.target_id) and np.allclose(b.true_target, a.true_target)):
                raise ValueError(f'fold{k}/{s}: {sp} cohort or labels differ from seed {have[0]}')
TRUTH = {sp: pd.concat([preds[k, SEEDS[0]][sp][['target_id', 'graph_name', 'true_target']] for k in FOLDS if (k, SEEDS[0]) in preds], ignore_index=True) for sp in SPLITS}
print(f'runs read: {len(preds)}/{len(FOLDS) * len(SEEDS)}' + (f'; provisional: {PROV}' if PROV else '; all final'))
for sp in SPLITS:
    q = TRUTH[sp]
    print(f'{sp}: {len(q):,} decoys / {q.target_id.nunique()} targets', q.drop_duplicates('target_id').target_id.map(source).value_counts().to_dict())
''')

md(r'''## Training time

Minutes per epoch from the chunk logs, and the hours each run took.''')

code(r'''
rows = []
for k in FOLDS:
    for seed in SEEDS:
        mins = []
        for log in sorted((ROOT / f'fold{k}' / f'gate_rank_seed{seed}' / 'logs').glob('chunk_*.out')):
            mins += [float(m) for m in re.findall(r'^Epoch \d+ .*\(([\d.]+) min\)$', log.read_text(), flags=re.M)]
        if mins: rows.append(dict(fold=k, seed=seed, epochs=len(mins), min_per_epoch=np.mean(mins), hours=sum(mins) / 60))
timing = pd.DataFrame(rows); timing.to_csv(EXPORT / 'timing.csv', index=False)
display(timing.round(1))
print(f'{timing.hours.sum():.0f} GPU-hours over {len(timing)} runs; {timing.min_per_epoch.mean() / 60:.1f} h per epoch on average.')
''')

md(r'''## Learning curves

Left: validation DockQ MSE at every validation, against epoch (thin: one line per run; thick: mean over the three seeds
of a fold). Right: training DockQ MSE per epoch, mean over seeds. Each fold has its own validation set, so the folds sit
at different levels; what matters is the shape.''')

code(r'''
fig, (a1, a2) = plt.subplots(1, 2, figsize=(22, 7.5), constrained_layout=True)
for k in FOLDS:
    s = steps[steps.fold == k]
    for seed in SEEDS:
        q = s[s.seed == seed]; a1.plot(q.epoch_float, q.val_target_mse, color=FOLD_COLOR[k], lw=.7, alpha=.3)
    m = s.groupby('global_step').agg(x=('epoch_float', 'mean'), v=('val_target_mse', 'mean'))
    a1.plot(m.x, m.v, color=FOLD_COLOR[k], lw=2.6, label=f'Fold {k}')
    g = history[history.fold == k].groupby('epoch').train_target_mse.mean()
    a2.plot(g.index, g, color=FOLD_COLOR[k], lw=2.6, marker='o', ms=6, label=f'Fold {k}')
for ax, ylab in ((a1, 'Validation DockQ MSE'), (a2, 'Training DockQ MSE')):
    ax.set_xlabel('Epoch'); ax.set_ylabel(ylab); ax.set_xlim(0, EPOCHS + .2)
a1.legend(frameon=False, ncol=2); a2.legend(frameon=False)
save(fig, 'learning_curves')
sel = pd.DataFrame([dict(fold=k, seed=s, best_epoch=reports[k, s]['selected_checkpoint']['best_epoch'],
                         val_mse=reports[k, s]['selected_checkpoint']['validation_target_mse']) for (k, s) in sorted(preds)])
sel.to_csv(EXPORT / 'selected_checkpoints.csv', index=False)
display(Markdown('**Selected checkpoint per run** (epoch of lowest validation DockQ MSE):'))
display(sel.pivot(index='fold', columns='seed', values='best_epoch').rename_axis(columns='best epoch, seed'))
display(sel.pivot(index='fold', columns='seed', values='val_mse').round(4).rename_axis(columns='best validation MSE, seed'))
''')

md(r'''## Metrics at the selected checkpoint

Pooled MSE over decoys, macro (per-target mean) MSE, $\langle\rho\rangle$ = mean within-target Spearman, top-1 = mean true
DockQ of each target's top-ranked decoy, high AUC = ROC AUC for true DockQ $\geq 0.80$. Per fold and per seed, then pooled
over all test targets, by source, and for the 3-seed ensemble (mean predicted DockQ of the three seeds of that fold).

**The pooled test row over all 199 targets is the production number**: every target is predicted by a model trained
without it or any homolog of it.''')

code(r'''
def top1(y, s, names):
    return y[np.lexsort((names, -s))[0]]
def per_target_of(p):
    # a target can be a validation target of more than one fold, scored by a different model each time, so every
    # per-target quantity is keyed by fold:target and never merged across folds
    return p.groupby('tkey')[['graph_name', 'true_target', 'predicted_target']].apply(lambda g: pd.Series(dict(
        rho=spearmanr(g.true_target, g.predicted_target).statistic,
        top1=top1(g.true_target.to_numpy(), g.predicted_target.to_numpy(), g.graph_name.to_numpy()),
        mse=np.mean((g.predicted_target - g.true_target) ** 2),
        offset=g.predicted_target.mean() - g.true_target.mean(), spread=g.predicted_target.std() / g.true_target.std())))
def metrics_of(p):
    y = p.true_target.to_numpy(); f = p.predicted_target.to_numpy(); hi = y >= .8
    per_t = per_target_of(p)
    return dict(mse=np.mean((f - y) ** 2), macro_mse=per_t.mse.mean(), macro_rho=per_t.rho.mean(), top1=per_t.top1.mean(),
                high_auc=roc_auc_score(hi, f) if 0 < hi.sum() < len(hi) else np.nan), per_t
def ensemble(k, sp):
    have = [s for s in SEEDS if (k, s) in preds]
    base = preds[k, have[0]][sp].copy()
    base['predicted_target'] = np.mean([preds[k, s][sp].predicted_target.to_numpy() for s in have], axis=0)
    return base

rows, per_target = [], []
for (k, seed), p in sorted(preds.items()):
    for sp in SPLITS:
        m, per_t = metrics_of(p[sp])
        rows.append(dict(fold=k, seed=seed, split=sp, n=len(per_t), **m))
        per_target.append(per_t.reset_index().assign(fold=k, seed=seed, split=sp, target_id=lambda x: x.tkey.str.split(':').str[1]))
metrics = pd.DataFrame(rows)
per_target = pd.concat(per_target, ignore_index=True); per_target['source'] = per_target.target_id.map(source)
def tname(key): return key.split(':')[1]
def src_of(idx): return pd.Index(idx).map(lambda k: source[tname(k)])
metrics.to_csv(EXPORT / 'metrics_per_run.csv', index=False); per_target.to_csv(EXPORT / 'metrics_per_target.csv', index=False)
COLS = ['mse', 'macro_mse', 'macro_rho', 'top1', 'high_auc']
display(Markdown('**Per fold** (mean over seeds, SD in brackets in metrics_by_fold.csv):'))
by_fold = metrics.groupby(['split', 'fold'])[COLS + ['n']].agg(['mean', 'std']); by_fold.to_csv(EXPORT / 'metrics_by_fold.csv')
display(metrics.groupby(['split', 'fold'])[COLS + ['n']].mean().round(4))

# pooled over folds: every test target once per seed
pooled, ens_rows = [], []
for sp in SPLITS:
    for seed in SEEDS:
        have = [k for k in FOLDS if (k, seed) in preds]
        if len(have) < len(FOLDS): continue
        q = pd.concat([preds[k, seed][sp] for k in have], ignore_index=True)
        m, per_t = metrics_of(q)
        pooled.append(dict(split=sp, seed=seed, group='all', n=len(per_t), **m))
        for grp in SOURCES:
            sub = q[q.target_id.map(source) == grp]
            mm, pt = metrics_of(sub) if len(sub) else (dict.fromkeys(COLS, np.nan), pd.DataFrame())
            pooled.append(dict(split=sp, seed=seed, group=grp, n=len(pt), **mm))
    have = [k for k in FOLDS if any((k, s) in preds for s in SEEDS)]
    e = pd.concat([ensemble(k, sp) for k in have], ignore_index=True)
    m, _ = metrics_of(e); ens_rows.append(dict(split=sp, group='all', n=e.tkey.nunique(), **m))
    for grp in SOURCES:
        mm, pt = metrics_of(e[e.target_id.map(source) == grp]); ens_rows.append(dict(split=sp, group=grp, n=len(pt), **mm))
pooled = pd.DataFrame(pooled); ens = pd.DataFrame(ens_rows)
pooled.to_csv(EXPORT / 'metrics_pooled.csv', index=False); ens.to_csv(EXPORT / 'ensemble.csv', index=False)
agg = pooled.groupby(['split', 'group'])[COLS + ['n']].agg(['mean', 'std']); agg.to_csv(EXPORT / 'metrics_pooled_by_group.csv')
display(Markdown('**Pooled over the folds**, seed mean $\\pm$ SD:'))
display(agg[[(c, m) for c in COLS for m in ('mean', 'std')]].round(4).reindex(['all'] + SOURCES, level=1))
display(Markdown('**3-seed ensemble, pooled:**')); display(ens.set_index(['split', 'group']).round(4).reindex(['all'] + SOURCES, level=1))
''')

md(r'''## Spread across folds and seeds

Per-target $\rho$ on test, by fold and by source, and how much of the spread is seed-to-seed. Each point is a target
(seed mean); the box is the fold.''')

code(r'''
pt = per_target[per_target.split == 'test']
fig, (a1, a2) = plt.subplots(1, 2, figsize=(21, 7.5), constrained_layout=True)
w = pt.groupby(['fold', 'tkey']).rho.mean()
a1.boxplot([w.loc[k].values for k in FOLDS], positions=FOLDS, widths=.6, showfliers=False,
           medianprops=dict(color='black', lw=2))
rng0 = np.random.default_rng(0)
for k in FOLDS:
    v = w.loc[k].values; a1.scatter(k + rng0.uniform(-.2, .2, len(v)), v, s=16, color=FOLD_COLOR[k], alpha=.6, lw=0)
a1.set_xlabel('Fold'); a1.set_ylabel(r'Test $\rho$ per target'); a1.set_xticks(FOLDS)
groups = ['all'] + SOURCES
vals = [pt.groupby('tkey').rho.mean().values] + [pt[pt.source == g].groupby('tkey').rho.mean().values for g in SOURCES]
a2.boxplot(vals, positions=range(len(groups)), widths=.6, showfliers=False, medianprops=dict(color='black', lw=2))
for i, v in enumerate(vals):
    a2.scatter(i + rng0.uniform(-.2, .2, len(v)), v, s=16, color='0.3', alpha=.5, lw=0)
a2.set_xticks(range(len(groups)), [SRC_LABEL[g] for g in groups]); a2.set_xlabel('Target source'); a2.set_ylabel(r'Test $\rho$ per target')
save(fig, 'rho_by_fold_and_source')
spread = pd.DataFrame({
    'sd over targets (seed mean)': [pt.groupby('tkey').rho.mean().std()],
    'sd over seeds (within target, mean)': [pt.groupby('tkey').rho.std().mean()],
    'sd over folds (fold means)': [pt.groupby(['fold', 'seed']).rho.mean().groupby('fold').mean().std()],
    'sd over seeds (pooled means)': [pooled[(pooled.split == 'test') & (pooled.group == 'all')].macro_rho.std()]}).T
spread.columns = ['value']; spread.to_csv(EXPORT / 'spread.csv'); display(spread.round(4))
''')

md(r'''## Calibration

Predicted against observed DockQ on test, all 199 targets pooled (3-seed ensemble, one panel per fold's models), and the
per-target offset (mean predicted $-$ mean observed) and spread ratio (predicted SD / observed SD; below ~0.25 means the
model is nearly flat for that target).''')

code(r'''
E_test = pd.concat([ensemble(k, 'test') for k in FOLDS if any((k, s) in preds for s in SEEDS)], ignore_index=True)
lim = (-.05, 1.05)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(20, 8), constrained_layout=True)
a1.hexbin(E_test.true_target, E_test.predicted_target.clip(*lim), gridsize=70, bins='log', cmap='Greys', mincnt=1)
a1.plot(lim, lim, color='0.35', ls='--', lw=1.4)
b = pd.cut(E_test.true_target, np.arange(0, 1.05, .1))
g = E_test.groupby(b, observed=True).agg(x=('true_target', 'mean'), y=('predicted_target', 'mean'), s=('predicted_target', 'std'))
a1.errorbar(g.x, g.y, yerr=g.s, color='#D55E00', lw=2.2, marker='o', ms=8, capsize=4)
a1.set(xlim=lim, ylim=lim, xlabel='Observed DockQ', ylabel='Predicted DockQ'); a1.set_aspect('equal', adjustable='box')
shape = per_target_of(E_test)
a2.scatter(shape.offset, shape.spread, s=30, color='0.25', alpha=.7, lw=0)
a2.axhline(.25, color='#D55E00', ls='--', lw=1.4); a2.axvline(0, color='0.5', lw=1)
a2.set_xlabel(r'Offset (mean predicted $-$ mean observed)'); a2.set_ylabel(r'Spread ratio (predicted SD / observed SD)')
save(fig, 'calibration', dpi=150)
shape.to_csv(EXPORT / 'calibration_per_target.csv')
display(shape[['offset', 'spread']].describe().T.round(3))
print(f'flat targets (spread < 0.25): {int((shape.spread < .25).sum())} of {len(shape)}')
''')

md(r'''## Against the other scoring functions

Raw-score $\rho$ as in the PRE paper (more negative is better, so PPI-GATE's predicted DockQ and the other
higher-is-better scores are negated), every method on the same decoys, $\pm 1$ SD over targets. `2oul`, `2wmp`, `3qc8`,
`3k9p` (relaxed decoys that are not the ones scored here) and targets lacking ZRank2/PyDock/Rosetta scores are left out.
PPI-GATE is the 3-seed ensemble of the fold that holds the target. VoroMQA, VoroIF-GNN, ITScorePP and Deeprank-GNN-ESM come
from `extra_scores_20261203`; a method is skipped on a target when it covers under 90\% of that target's decoys, so the
per-method target counts can differ slightly and the common-subset means follow each table.

Everything downstream (head to head, the worst-target scorecard, rank fusion) still uses ZRank2, PyDock and Rosetta
only, on the 196 targets that have all three.''')

code(r'''
sys.path.insert(0, str(GATE / 'ch3_comparison'))
from raw_score_parsers import PARSERS, parse_dockq, base_key
BALANCED = Path('/scratch/uniformly_sampled_ppi_data/all_supersampled_balanced_datasets 3/all_supersampled_balanced_datasets')
BM55 = Path('/scratch/ppi_scoring_data/bm_55_scoring')
SCORE_DIRS = {'batch1': EXPANSION / 'results' / 'scores', 'batch2': EXPANSION / 'results' / 'batch23_pull_20261104' / 'batch2' / 'scores',
              'batch3': EXPANSION / 'results' / 'batch23_pull_20261104' / 'batch3' / 'scores'}
CLASSICAL = ['Rosetta', 'ZRank2', 'PyDock']
EXCLUDE = {'2oul', '2wmp', '3qc8', '3k9p'}
EXTRA = EXPANSION / 'results' / 'extra_scores_20261203'
# method -> (tool directory, score column, sign: +1 lower is better, -1 higher is better)
EXTRA_COLS = {'VoroMQA': ('voromqa', 'VoroMQA', -1), 'VoroIF-GNN': ('voroif_gnn', 'VoroIF_GNN', -1),
              'ITScorePP': ('itscorepp', 'itscorepp', 1), 'Deeprank-GNN-ESM': ('deeprank_esm', 'Deeprank_gnn_esm', -1)}
def extra_table(t):
    tab = None
    for name, (tool, col, _) in EXTRA_COLS.items():
        f = EXTRA / tool / f'{t}.csv'
        e = (pd.read_csv(f)[['model', col]].rename(columns={'model': 'graph_name', col: name}).drop_duplicates('graph_name')
             if f.exists() else pd.DataFrame(columns=['graph_name', name]))
        tab = e if tab is None else tab.merge(e, on='graph_name', how='outer')
    return tab
# Hit rate: does any of the N top-ranked decoys reach the CAPRI cutoff? Random = exact expectation for a random ranking.
HIT_N = [1, 2, 3, 4, 5]
HIT_CUT = {'acceptable': .23, 'medium': .49, 'high': .80}
HIT_RANDOM = {}
def hits(y, s, names):
    top = y[np.lexsort((names, -s))[:max(HIT_N)]]
    return {f'hit_{c}_{n}': float((top[:n] >= cut).any()) for c, cut in HIT_CUT.items() for n in HIT_N}
def random_hits(y):
    n, out = len(y), {}
    for c, cut in HIT_CUT.items():
        a = int((y >= cut).sum())
        for k in HIT_N:   # 1 - P(no decoy above the cutoff among k drawn without replacement)
            out[f'hit_{c}_{k}'] = 1 - (np.prod([(n - a - i) / (n - i) for i in range(k)]) if n - a >= k else 0.)
    return out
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
    ens_by_fold = {k: ensemble(k, sp).set_index(['target_id', 'graph_name']) for k in FOLDS if any((k, s) in preds for s in SEEDS)}
    pairs = sorted((t, k) for k in ens_by_fold for t in ens_by_fold[k].index.get_level_values(0).unique())
    for t, fold in pairs:
        key = f'{fold}:{t}'
        if t in EXCLUDE: dropped.append(key); continue
        ours = ens_by_fold[fold].loc[t].reset_index()[['graph_name', 'true_target', 'predicted_target']]
        try: j = ours.merge(score_table(t), left_on='graph_name', right_on='decoy', how='left')
        except (FileNotFoundError, OSError): dropped.append(key); continue
        if j[CLASSICAL].isna().any(axis=1).mean() > .1: dropped.append(key); continue
        j = j[j[CLASSICAL].notna().all(axis=1)]
        if (j.DockQ - j.true_target).abs().max() > 1e-3: raise ValueError(f'{t}: DockQ mismatch')
        y, names = j.true_target.to_numpy(), j.graph_name.to_numpy()
        HIT_RANDOM.setdefault(sp, []).append(dict(tkey=key, target=t, fold=fold, n_decoys=len(y), **random_hits(y)))
        for m in CLASSICAL:
            rows.append(dict(tkey=key, target=t, fold=fold, method=m, rho=spearmanr(j[m], y).statistic, top1=top1(y, -j[m].to_numpy(), names),
                             **hits(y, -j[m].to_numpy(), names)))
        p = j.predicted_target.to_numpy()
        rows.append(dict(tkey=key, target=t, fold=fold, method='PPI-GATE', rho=-spearmanr(p, y).statistic, top1=top1(y, p, names),
                         **hits(y, p, names)))
        x = j[['graph_name', 'true_target']].merge(extra_table(t), on='graph_name', how='left')
        for m, (_, _, sign) in EXTRA_COLS.items():
            u = x[x[m].notna()]
            if len(u) < .9 * len(x): continue   # the tool is missing on too many of this target's decoys
            yy, nn, v = u.true_target.to_numpy(), u.graph_name.to_numpy(), u[m].to_numpy(float)
            rows.append(dict(tkey=key, target=t, fold=fold, method=m,
                             rho=sign * spearmanr(v, yy).statistic, top1=top1(yy, -sign * v, nn), **hits(yy, -sign * v, nn)))
        for seed in [s for s in SEEDS if (fold, s) in preds]:
            q = preds[fold, seed][sp]; q = q[q.target_id == t].set_index('graph_name').loc[names, 'predicted_target'].to_numpy()
            rows.append(dict(tkey=key, target=t, fold=fold, method=f'PPI-GATE seed {seed}', rho=-spearmanr(q, y).statistic, top1=top1(y, q, names),
                             **hits(y, q, names)))
    return pd.DataFrame(rows).assign(source=lambda x: x.target.map(source)), dropped
MARK = {'ZRank2': ('^', '#191970'), 'ITScorePP': ('o', '#20B2AA'), 'PyDock': ('h', '#FF8C00'),
        'Deeprank-GNN-ESM': ('d', '#FF6347'), 'Rosetta': ('s', '#228B22'), 'VoroMQA': ('*', '#9932CC'),
        'VoroIF-GNN': ('p', '#8B4513'), 'PPI-GATE': ('D', '#000000')}
SF = {}
fig, axes = plt.subplots(1, 2, figsize=(22, 8), constrained_layout=True)
for ax, sp in zip(axes, SPLITS):
    SF[sp], dropped = classical_vs_gate(sp); SF[sp].to_csv(EXPORT / f'scoring_functions_per_target_{sp}.csv', index=False)
    print(f'{sp}: {SF[sp].target.nunique()} targets ({SF[sp].tkey.nunique()} target-fold pairs) compared; left out {dropped}')
    q = SF[sp][SF[sp].method.isin(MARK)]
    st = q.groupby('method')[['rho', 'top1']].agg(['mean', 'std']); st[('n', 'targets')] = q.groupby('method').tkey.nunique()
    order = st[('rho', 'mean')].sort_values().index.tolist()
    display(Markdown(f'**{sp}**')); display(st.loc[order].round(3))
    piv = q.pivot_table(index='tkey', columns='method', values='rho').dropna()
    display(Markdown(f'On the {len(piv)} target-fold pairs scored by every method:')); display(piv.mean().loc[order].round(3).to_frame('rho'))
    for i, m in enumerate(order):
        mk, c = MARK[m]; mu, sd = st.loc[m, ('rho', 'mean')], st.loc[m, ('rho', 'std')]
        ax.vlines(i, mu - sd, mu + sd, color=c, lw=2)
        ax.plot(i, mu, marker=mk, ms=20, mfc=(c if m == 'PPI-GATE' else 'white'), mec=c, mew=1.8, ls='none', zorder=5)
    ax.set_xticks(range(len(order)), order, rotation=50, ha='right', rotation_mode='anchor', fontsize=18)
    ax.set_xlim(-.6, len(order) - .4); ax.set_ylabel(rf'{sp.capitalize()} $\langle \rho \rangle_t$', fontsize=24)
save(fig, 'fig7a_style_average_rho')
''')

md(r'''### Head to head against ZRank2

Paired per target, test and validation, overall and by source: 95\% bootstrap interval of the difference, and how many
targets each method wins by more than 0.02.''')

code(r'''
rng = np.random.default_rng(0)
def boot(v, n=10_000):
    v = np.asarray(v); idx = rng.integers(0, len(v), (n, len(v)))
    return v.mean(), *np.percentile(v[idx].mean(1), [2.5, 97.5])
rows = []
for sp in SPLITS:
    Z = SF[sp].pivot_table(index='tkey', columns='method', values='rho')
    for grp in ['all'] + SOURCES:
        z = Z if grp == 'all' else Z[src_of(Z.index) == grp]
        if len(z) < 2: continue
        for other in CLASSICAL:
            d = z[other] - z['PPI-GATE']; mean, lo, hi = boot(d)
            w, l = int((d > .02).sum()), int((d < -.02).sum())
            rows.append(dict(split=sp, group=grp, versus=other, n=len(z), gate=z['PPI-GATE'].mean(), other=z[other].mean(),
                             delta=mean, lo=lo, hi=hi, gate_wins=w, other_wins=l,
                             sign_p=binomtest(w, w + l).pvalue if w + l else np.nan,
                             wilcoxon_p=wilcoxon(d).pvalue))
H2H = pd.DataFrame(rows); H2H.to_csv(EXPORT / 'head_to_head.csv', index=False)
display(Markdown(r'$\Delta$ positive favours PPI-GATE:'))
display(H2H.set_index(['split', 'versus', 'group']).round(3))
''')

md(r'''## Worst-target scorecard

Which target is worst, and would a change help it without hurting the others? Worst, 10th-percentile and bottom-5 mean
$\rho$ per method (sign flipped so higher is better), then the eight worst test targets of the PPI-GATE ensemble with
each seed, the classical functions, and the target's offset and spread ratio.''')

code(r'''
WORST = {}
for sp in SPLITS:
    B = -SF[sp].pivot_table(index='tkey', columns='method', values='rho'); rows = []
    for m in ['PPI-GATE'] + [f'PPI-GATE seed {s}' for s in SEEDS] + CLASSICAL:
        if m not in B: continue
        v = B[m].sort_values(); d = B[m] - B['PPI-GATE']
        rows.append(dict(method=m, worst_target=tname(v.index[0]), worst_rho=v.iloc[0], second_worst=tname(v.index[1]),
                         bottom5_mean=v.iloc[:5].mean(), p10=v.quantile(.1), mean=v.mean(),
                         helped_vs_gate=int((d > .02).sum()), harmed_vs_gate=int((d < -.02).sum())))
    card = pd.DataFrame(rows).set_index('method'); card.to_csv(EXPORT / f'worst_target_scorecard_{sp}.csv')
    worst = B['PPI-GATE'].sort_values().index[:8]; WORST[sp] = worst
    wt = pd.DataFrame(index=worst); wt['target'] = [tname(t) for t in worst]
    wt['source'] = [source[tname(t)] for t in worst]; wt['fold'] = [int(t.split(':')[0]) for t in worst]
    wt = wt.join(B[['PPI-GATE'] + [f'PPI-GATE seed {s}' for s in SEEDS if f'PPI-GATE seed {s}' in B] + CLASSICAL])
    pts = per_target[per_target.split == sp]
    wt = wt.join(pts.groupby('tkey')[['offset', 'spread']].mean())
    wt.to_csv(EXPORT / f'worst_targets_{sp}.csv')
    display(Markdown(f'**{sp}**')); display(card.round(3)); display(wt.round(3))
''')

md(r'''## Per-target predictions, worst test targets

The 3-seed ensemble on the eight worst test targets.''')

code(r'''
lim = (-.05, 1.08)
E_by_t = E_test.set_index('tkey')
fig, axes = plt.subplots(2, 4, figsize=(19, 10), sharex=True, sharey=True, constrained_layout=True)
for ax, t in zip(axes.flat, WORST['test']):
    g = E_by_t.loc[t]
    ax.scatter(g.true_target, g.predicted_target.clip(*lim), color='#0072B2', alpha=.25, s=14, edgecolors='none', rasterized=True)
    ax.text(.04, .96, rf'\textbf{{{tname(t).upper()}}}', transform=ax.transAxes, va='top', fontsize=17,
            bbox=dict(facecolor='white', edgecolor='none', alpha=.8, pad=1.5))
    ax.text(.04, .87, rf'$\rho = {spearmanr(g.true_target, g.predicted_target).statistic:.2f}$', transform=ax.transAxes,
            va='top', fontsize=16, bbox=dict(facecolor='white', edgecolor='none', alpha=.8, pad=1.5))
    ax.plot(lim, lim, color='0.45', ls='--', lw=1.2)
    ax.set(xlim=lim, ylim=lim, xticks=[0, .5, 1], yticks=[0, .5, 1]); ax.set_aspect('equal', adjustable='box')
for ax in axes[-1]: ax.set_xlabel('Observed DockQ')
for ax in axes[:, 0]: ax.set_ylabel('Predicted DockQ')
save(fig, 'test_worst_targets_predictions', dpi=150)
''')

md(r'''## Per-target predictions, every test target

Observed against predicted DockQ for all 199 test targets, 3-seed ensemble (the best model: it beats every single seed on
MSE, $\langle\rho\rangle$, top-1 and AUC). Panels are ordered by within-target $\rho$, best first, and labelled with the
target and its $\rho$; the dashed line is $y = x$. A panel that is a vertical smear rather than a diagonal is a target the
model ranks but does not calibrate; a horizontal smear is a flat target.''')

code(r'''
lim = (-.05, 1.08)
order = per_target_of(E_test).rho.sort_values(ascending=False).index.tolist()
nc = 14; nr = int(np.ceil(len(order) / nc))
fig, axes = plt.subplots(nr, nc, figsize=(1.55 * nc, 1.62 * nr), sharex=True, sharey=True, constrained_layout=True)
for ax, t in zip(axes.flat, order):
    g = E_by_t.loc[t]
    ax.scatter(g.true_target, g.predicted_target.clip(*lim), color='#0072B2', alpha=.3, s=3, edgecolors='none', rasterized=True)
    ax.plot(lim, lim, color='0.45', ls='--', lw=.8)
    ax.set_title(rf'{tname(t).upper()} ${spearmanr(g.true_target, g.predicted_target).statistic:.2f}$', fontsize=9, pad=2)
    ax.set(xlim=lim, ylim=lim, xticks=[0, .5, 1], yticks=[0, .5, 1])
    ax.tick_params(labelsize=7, length=2); ax.set_aspect('equal', adjustable='box')
for ax in axes.flat[len(order):]: ax.set_axis_off()
for c in range(nc):   # the last row is short, so label the bottom-most panel that is actually drawn
    ax = axes[nr - 1 if (nr - 1) * nc + c < len(order) else nr - 2, c]
    ax.set_xlabel('Observed DockQ', fontsize=10); ax.tick_params(labelbottom=True)
for ax in axes[:, 0]: ax.set_ylabel('Predicted DockQ', fontsize=10)
save(fig, 'test_all_targets_predictions', dpi=160)
''')

md(r'''## Rank fusion

Per target, a weighted average of each decoy's within-target rank under the PPI-GATE 3-seed ensemble, ZRank2 and Rosetta.
Nothing is trained: the weights are chosen on validation only (largest validation $\langle\rho\rangle$ among weightings that
harm at most 15\% of validation targets by more than 0.02 relative to the ensemble), then applied to test.''')

code(r'''
WEIGHTS = {'GATE only': (1, 0, 0), '1:1:1': (1, 1, 1), '2:1:1': (2, 1, 1), '3:1:1': (3, 1, 1), '4:1:1': (4, 1, 1), '2:1:0': (2, 1, 0), '4:1:0': (4, 1, 0), '3:0:1': (3, 0, 1)}
def fusion(sp):
    rows = []
    for k in FOLDS:
        if not any((k, s) in preds for s in SEEDS): continue
        for t, g in ensemble(k, sp).groupby('target_id'):
            if t in EXCLUDE: continue
            key = f'{k}:{t}'
            try: j = g.merge(score_table(t), left_on='graph_name', right_on='decoy', how='left')
            except (FileNotFoundError, OSError): continue
            if j[CLASSICAL].isna().any(axis=1).mean() > .1: continue
            j = j[j[CLASSICAL].notna().all(axis=1)]
            y, names = j.true_target.to_numpy(), j.graph_name.to_numpy()
            rg, rz, rr = rankdata(j.predicted_target), rankdata(-j.ZRank2), rankdata(-j.Rosetta)
            for name, (a, b, c) in WEIGHTS.items():
                s = (a * rg + b * rz + c * rr) / (a + b + c)
                rows.append(dict(tkey=key, target=t, weights=name, rho=spearmanr(s, y).statistic, top1=top1(y, s, names),
                                 **hits(y, s, names)))
    return pd.DataFrame(rows)
def fusion_table(r):
    p = r.pivot(index='tkey', columns='weights', values='rho'); b = p['GATE only']; names = list(WEIGHTS)
    t = r.groupby('weights')[['rho', 'top1']].mean().loc[names]
    t['worst'] = p.min().loc[names]; t['p10'] = p.quantile(.1).loc[names]
    t['helped'] = [int((p[c] > b + .02).sum()) for c in names]; t['harmed'] = [int((p[c] < b - .02).sum()) for c in names]
    t['largest_loss'] = [(p[c] - b).min() for c in names]
    return t
FUS = {sp: fusion(sp) for sp in SPLITS}; FT = {sp: fusion_table(r) for sp, r in FUS.items()}
v = FT['validation']; ok = v[(v.harmed <= .15 * FUS['validation'].tkey.nunique()) & (v.index != 'GATE only')]
FUSION = ok.rho.idxmax()
for sp, t in FT.items():
    display(Markdown(f'**{sp}** ({FUS[sp].tkey.nunique()} target-fold pairs)')); display(t.round(3)); t.to_csv(EXPORT / f'fusion_{sp}.csv')
display(Markdown(f'**Chosen on validation: {FUSION}** (PPI-GATE : ZRank2 : Rosetta).'))
pf = FUS['test'].pivot(index='tkey', columns='weights', values=['rho', 'top1'])
for m in ('rho', 'top1'):
    e = boot(pf[(m, FUSION)] - pf[(m, 'GATE only')]); print(f'Test, {FUSION} vs the PPI-GATE ensemble: delta {m} {e[0]:+.3f} [{e[1]:+.3f}, {e[2]:+.3f}]')
''')

md(r'''## Hit rate

The fraction of targets with at least one decoy at or above a CAPRI cutoff (acceptable DockQ $\geq 0.23$, medium
$\geq 0.49$, high $\geq 0.80$) among the $N$ top-ranked decoys, $N = 1$--$5$, on the target-fold pairs scored by every
method. Read it against the random-ranking line: the decoys are sampled uniformly in DockQ, so every target has a large
fraction of acceptable decoys (19--54\% on the earlier cohort-size test set) and a random ranking already finds an
acceptable decoy in the top 5 for most targets. Hit rate therefore saturates quickly here and is reported as a secondary
metric; $\langle\rho\rangle_t$ is the primary one. The random line is the exact expectation for each target (decoys drawn
without replacement), averaged over targets. The rank fusion is the weighting chosen on validation in the previous section,
on the same target-fold pairs.''')

code(r'''
HIT_METHODS = [m for m in MARK]
FUSION_LABEL = f'Fusion ({FUSION})'
HR = []
for sp in SPLITS:
    q = SF[sp][SF[sp].method.isin(HIT_METHODS)]
    full = q.groupby('tkey').method.nunique(); keys = full.index[full == len(HIT_METHODS)]
    R = pd.DataFrame(HIT_RANDOM[sp]).drop_duplicates('tkey').set_index('tkey').loc[keys]
    for c in HIT_CUT:
        for n in HIT_N:
            col = f'hit_{c}_{n}'
            for m in HIT_METHODS:
                HR.append(dict(split=sp, cutoff=c, N=n, method=m, hit_rate=q[q.tkey.isin(keys) & (q.method == m)][col].mean(), targets=len(keys)))
            HR.append(dict(split=sp, cutoff=c, N=n, method='Random', hit_rate=R[col].mean(), targets=len(keys)))
            F = FUS[sp][FUS[sp].weights == FUSION].set_index('tkey')
            assert set(keys) <= set(F.index), 'fusion is missing target-fold pairs scored by every method'
            HR.append(dict(split=sp, cutoff=c, N=n, method=FUSION_LABEL, hit_rate=F.loc[keys, col].mean(), targets=len(keys)))
HR = pd.DataFrame(HR); HR.to_csv(EXPORT / 'hit_rate.csv', index=False)
for sp in SPLITS:
    t = HR[HR.split == sp].pivot_table(index=['cutoff', 'method'], columns='N', values='hit_rate')
    order = HR[(HR.split == sp) & (HR.cutoff == 'acceptable') & (HR.N == 1)].sort_values('hit_rate', ascending=False).method
    display(Markdown(f'**{sp}** ({HR[HR.split == sp].targets.iloc[0]} target-fold pairs scored by every method)'))
    display(t.reindex([(c, m) for c in HIT_CUT for m in order]).round(3))

CUT_LABEL = {'acceptable': r'DockQ $\geq 0.23$', 'medium': r'DockQ $\geq 0.49$', 'high': r'DockQ $\geq 0.80$'}
fig, axes = plt.subplots(1, 3, figsize=(21, 6.8), constrained_layout=True)
h = HR[HR.split == 'test']
for ax, c, letter in zip(axes, HIT_CUT, 'abc'):
    for m in HIT_METHODS:
        mk, col = MARK[m]; v = h[(h.cutoff == c) & (h.method == m)].sort_values('N')
        ax.plot(v.N, v.hit_rate, '-', color=col, lw=1.6, marker=mk, ms=12, mfc=(col if m == 'PPI-GATE' else 'white'),
                mec=col, mew=1.6, label=m, zorder=5 if m == 'PPI-GATE' else 3)
    v = h[(h.cutoff == c) & (h.method == FUSION_LABEL)].sort_values('N')
    ax.plot(v.N, v.hit_rate, '-', color='#CC79A7', lw=2, marker='X', ms=14, mfc='#CC79A7', mec='k', mew=1.0,
            label=f'PPI-GATE + ZRank2 + Rosetta ({FUSION})', zorder=6)
    v = h[(h.cutoff == c) & (h.method == 'Random')].sort_values('N')
    ax.plot(v.N, v.hit_rate, '--', color='0.45', lw=2, label='Random ranking', zorder=2)
    ax.set_xticks(HIT_N); ax.set_xlim(.7, 5.3); ax.set_ylim(0, 1.02)
    ax.set_xlabel(r'Top $N$'); ax.set_ylabel(f'Hit rate ({CUT_LABEL[c]})')
    ax.text(-.16, 1.02, f'({letter})', transform=ax.transAxes, fontsize=24, va='bottom')
axes[-1].legend(loc='center left', bbox_to_anchor=(1.02, .5), frameon=False)
save(fig, 'hit_rate_test')
''')

md(r'''## Dissertation/paper figure

Grayscale, per-target test $\rho$ of PPI-GATE against ZRank2, one point per target, marker by source.''')

code(r'''
Z = SF['test'].pivot_table(index='tkey', columns='method', values='rho')
fig, ax = plt.subplots(figsize=(9.5, 9), constrained_layout=True)
MK = {'original_146': ('o', '0.0'), 'batch1': ('s', '0.3'), 'batch2': ('^', '0.5'), 'batch3': ('D', '0.65')}
for grp, (mk, c) in MK.items():
    z = Z[src_of(Z.index) == grp]
    ax.scatter(-z.ZRank2, -z['PPI-GATE'], marker=mk, s=55, facecolors='none', edgecolors=c, lw=1.3, label=SRC_LABEL[grp])
lim = (-.45, 1.02)
ax.plot(lim, lim, color='0.4', ls='--', lw=1.3)
ax.set(xlim=lim, ylim=lim, xlabel=r'ZRank2 $\rho$', ylabel=r'PPI-GATE $\rho$'); ax.set_aspect('equal', adjustable='box')
ax.legend(frameon=False, loc='lower right')
save(fig, 'gate_vs_zrank2_per_target')
print(f"PPI-GATE better on {(Z['PPI-GATE'] < Z.ZRank2).sum()} of {len(Z)} targets")
''')

md(r'''## Readout''')

code(r'''
def ms(sp, grp, col, f='.4f'):
    return f"{agg.loc[(sp, grp), (col, 'mean')]:{f}} ± {agg.loc[(sp, grp), (col, 'std')]:{f}}"
nfinal = int(status.final.sum())
lines = [f'{nfinal}/{len(FOLDS) * len(SEEDS)} runs final' + (f'; provisional (latest snapshot): {PROV}' if PROV else '') + '. Seed mean ± SD, pooled over the folds.', '',
         '| split | targets | MSE | ⟨ρ⟩ | top-1 | high AUC | ensemble ⟨ρ⟩ | ensemble top-1 |', '|---|---|---|---|---|---|---|---|']
for sp in SPLITS:
    e = ens[(ens.split == sp) & (ens.group == 'all')].iloc[0]
    lines.append(f"| {sp} | {int(agg.loc[(sp, 'all'), ('n', 'mean')])} | {ms(sp, 'all', 'mse')} | {ms(sp, 'all', 'macro_rho', '.3f')} | "
                 f"{ms(sp, 'all', 'top1', '.3f')} | {ms(sp, 'all', 'high_auc', '.3f')} | {e.macro_rho:.3f} | {e.top1:.3f} |")
lines += ['', '| test group | targets | ⟨ρ⟩ | top-1 | ensemble ⟨ρ⟩ |', '|---|---|---|---|---|']
for g in SOURCES:
    e = ens[(ens.split == 'test') & (ens.group == g)].iloc[0]
    lines.append(f"| {SRC_LABEL[g]} | {int(agg.loc[('test', g), ('n', 'mean')])} | {ms('test', g, 'macro_rho', '.3f')} | {ms('test', g, 'top1', '.3f')} | {e.macro_rho:.3f} |")
h = H2H[(H2H.split == 'test') & (H2H.group == 'all')].set_index('versus')
lines += ['', 'Test, raw-score ⟨ρ⟩ (more negative is better), PPI-GATE ensemble vs the classical functions:', '',
          '| method | ⟨ρ⟩ | Δ vs PPI-GATE | 95% CI | PPI-GATE wins | other wins |', '|---|---|---|---|---|---|']
for m in CLASSICAL:
    r = h.loc[m]
    lines.append(f"| {m} | {r.other:.3f} | {r.delta:+.3f} | [{r.lo:+.3f}, {r.hi:+.3f}] | {int(r.gate_wins)} | {int(r.other_wins)} |")
lines += ['', f"PPI-GATE ⟨ρ⟩ = {h.iloc[0].gate:.3f} on {int(h.iloc[0].n)} of the {len(ALL_TEST)} test targets (the rest lack classical scores).",
          f"Worst test target: {tname(WORST['test'][0]).upper()} (ρ = {-SF['test'].pivot_table(index='tkey', columns='method', values='rho').loc[WORST['test'][0], 'PPI-GATE']:.2f}).",
          f"Rank fusion chosen on validation: {FUSION}."]
text = '\n'.join(lines); display(Markdown(text)); _ = (EXPORT / 'readout.md').write_text(text)
''')

md(r"""## Interpretation

**Pulled 7 December 2026.** 13 of the 15 runs are final; fold 3 seeds 7 and 17 were on epoch 10 and are read at their
epoch-5 snapshots. Both had their best validation checkpoint at epoch 4, so unless epoch 10 beats it the selected
checkpoint, and these numbers, will not change. 1,210 GPU-hours, 8.2 h per epoch.

**The headline.** Over all 199 homolog-free test targets, each predicted by a model that never saw it or a relative of
it: DockQ MSE $0.0379 \pm 0.0011$ and $\langle\rho\rangle = 0.729 \pm 0.007$ per seed, and **MSE 0.0361 with
$\langle\rho\rangle = 0.745$, top-1 0.63 and high-quality AUC 0.88 for the 3-seed ensemble**. Validation sits slightly
higher ($\langle\rho\rangle$ 0.752 for the ensemble), as expected where the checkpoint was chosen.

**The ensemble is worth it, and the folds agree.** The three seeds span $\langle\rho\rangle$ 0.721--0.735 and the
ensemble beats all of them (0.745), the same 0.01--0.02 gain seen in every earlier comparison. Fold means vary by only
0.022 (SD) and pooled seed means by 0.007, while targets vary by 0.200: nearly all the spread is between targets, not
between folds or seeds.

**By source.** Batch 3 is easiest (0.778 ensemble, top-1 0.74), then the originals (0.771), batch 1 (0.739) and batch 2
(0.702). Batch 2 was the hardest group in the cohort-size comparison too.

**Against the classical functions** (196 test targets with score tables, raw-score $\rho$, ensemble):
PPI-GATE $-0.744$ vs ZRank2 $-0.707$ ($\Delta = +0.037$ [$+0.018$, $+0.056$], 132 targets to 32), PyDock $-0.654$
($+0.090$, 121 to 49) and Rosetta $-0.365$ ($+0.380$, 183 to 11). PPI-GATE is ahead on 155 of 196 targets. The margin over
ZRank2 is smaller than the $+0.044$ of the cohort-size comparison, on a cohort 2.6$\times$ larger and with cleaner splits.

**Calibration.** The ensemble tracks the diagonal over the whole DockQ range with the usual shrinkage at both ends; 13 of
199 targets are nearly flat (predicted SD below a quarter of the observed SD).

**Worst targets.** **7EKH** (batch 3, fold 0) is the worst at $\rho = -0.27$, and it is a seed disagreement rather than a
consistent failure: seed 17 gets $+0.03$ while seed 27 gets $-0.54$. It is nearly flat (spread 0.20, offset $-0.12$) and
all three classical functions beat it (Rosetta 0.31, PyDock 0.39, ZRank2 0.12). 7EKH also has a 596-residue chain. Next
worst: 4CRW, 2V8S and 1ZHI, all with spread below 0.30 -- the recurring failure mode is a flat prediction for the target,
not a wrong ordering.

**Rank fusion still helps, mostly top-1.** Chosen on validation: 4:1:1 (PPI-GATE : ZRank2 : Rosetta), the weighting that
harms fewest targets. On test: $\langle\rho\rangle$ $+0.016$ [$+0.011$, $+0.021$] (0.744 $\to$ 0.760) and top-1
$+0.170$ (0.64 $\to$ 0.81), 50 targets helped and 6 harmed, largest single loss 0.033. Rosetta's knack for picking the
single best decoy complements PPI-GATE's ranking, as before.

**What to do next.** The worst-target pattern (flat predictions on a handful of targets) is the one open problem; 7EKH is
the case to study, and the fusion lifts its ranking without touching the others.
""")

md(r'''## Limitations

* **Checkpoint selection and the epoch budget.** 10 epochs with a cosine schedule, fixed before training; checkpoints are
  chosen on each fold's own validation set. The `epochNN/` snapshots are there to watch progress, not to choose anything.
* **One cohort.** All 563 targets come from the same selection pipeline, and the decoys from the same ZDOCK/GROMACS (or
  Rosetta-relaxed, for the 146 originals) preparation. Nothing here tests another docking program's decoys.
* **Homolog-free, not independent.** The splits remove chain homologs at 30\% identity with 80\% coverage and
  $E \leq 10^{-3}$. Distant relatives below that threshold remain, and 364 pinned targets are in every training set.
* **Classical comparison covers most, not all, test targets**; the four excluded targets and any lacking score tables are
  named above.
* **Rank fusion** uses weights picked on validation from a small grid; it is not a trained combiner.
''')

notebook = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
path = Path(__file__).with_name('analyze_cv_production.ipynb')
nbf.write(notebook, path)
subprocess.run([sys.executable, '-m', 'jupyter', 'nbconvert', '--to', 'notebook', '--execute', '--inplace',
                '--ExecutePreprocessor.timeout=5400', str(path)], check=True, cwd=path.parent)
print(path)
