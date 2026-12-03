"""Write 5 difficulty-stratified and 5 random train/val/test target splits for the full
563-target cohort (146 original + 204 batch 1 + 131 batch 2 + 82 batch 3).

Differs from make_expanded_target_splits.py (350 targets) in one substantive way: EVERY target
with a chain homolog anywhere else in the cohort is pinned to train in every fold, not just the
batch-1 targets flagged training_only. Validation and test therefore contain only targets with no
monomeric homolog anywhere in the cohort, which removes the homolog-leakage objection a reviewer
would otherwise raise against the expanded training set.

Homology (--homology):
* sequence (default, -> gate_run/full_cohort_splits_seq30): two chains of different targets are
  homologous if their Smith-Waterman alignment (gate_run/sequence_homology/chain_pairs.csv, made by
  sequence_homology_groups.py) has >= 30% identity over the aligned columns, covers >= 80% of the
  shorter chain, and E <= 1e-3 (shorter chain searched against all 1,126 chains). One consistent
  comparison of every chain against every other.
* rcsb (-> gate_run/full_cohort_splits, the previous splits): shared RCSB 30% cluster ids. Kept only
  to reproduce the old manifests. The ids were fetched on different dates per batch and the RCSB
  renumbers them between updates, so this misses homologs across batches (48 target pairs in the
  cohort are the same complex).

* Difficulty = Fig. 4-style average Spearman rho of the raw ZRank2, PyDock and Rosetta scores
  with DockQ on each target's sampled set (lower = easier). Quintile bins over all 563.
* sequence: 363 targets have a homolog in the cohort and are pinned to train; 200 are eligible.
  (rcsb: 179 pinned, 384 eligible.)
* Each scheme is a 5-fold partition: every eligible target is in test exactly once.
  Validation (~10% of the cohort) is drawn from the non-test eligible targets.

Graphs live in two directories on Bouchet (the original 146 and the 417 expansion targets),
so each target's path is resolved per source.

    python3 make_full_cohort_splits.py --val-fraction 0.07      # sequence homology, val ~ test size
    python3 make_full_cohort_splits.py --homology rcsb           # reproduces the old full_cohort_splits

Manifests use the train_gate.py --split-manifest format.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EXPANSION = Path('/scratch/ppi_target_expansion')
sys.path.insert(0, str(EXPANSION))
sys.path.insert(0, str(Path(__file__).resolve().parent / 'gate_run' / 'ch3_comparison'))
from raw_score_parsers import PARSERS, parse_dockq  # noqa: E402
from select_targets import existing_clusters  # noqa: E402

N_FOLDS = 5
N_BINS = 5
TOOLS = (('ZRank2', 'ZRank'), ('PyDock', 'PyDock'), ('Rosetta', 'Rosetta'))
BATCH23 = EXPANSION / 'results' / 'batch23_pull_20261104'
HERE = Path(__file__).resolve().parent
CHAIN_PAIRS = HERE / 'gate_run' / 'sequence_homology' / 'chain_pairs.csv'
SEQ_ID_MIN, SEQ_COV_MIN, SEQ_E_MAX = 0.30, 0.80, 1e-3


def rho_from_dir(folder: Path) -> list[dict]:
    """Per-target rho from all_score_csvs-format tables (batch 1, 2 and 3 share this format)."""
    rows = []
    for f in sorted(folder.glob('*_sampled_scores.csv')):
        d = pd.read_csv(f, index_col=0)
        d = d[d.set == 'sampled']
        row = {'target': f.name[:4]}
        for label, col in TOOLS:
            sub = d[['DockQ', col]].dropna()
            row[label] = spearmanr(sub.DockQ, sub[col]).statistic if len(sub) > 2 else np.nan
        rows.append(row)
    return rows


def original_rho(cohort: set[str]) -> list[dict]:
    """Same procedure as build_scoring_progress_notebook.py (Fig. 7a cell)."""
    rows = []
    for f in sorted(Path('/scratch/ppi_scoring_data/all_score_csvs').glob('*_sampled_scores.csv')):
        p = f.name[:4]
        if p not in cohort:
            continue
        d = pd.read_csv(f)
        rows.append({'target': p, **{m: spearmanr(d.DockQ, d[col]).statistic for m, col in TOOLS}})
    bm55 = Path('/scratch/ppi_scoring_data/bm_55_scoring')
    files = {'ZRank2': 'zrank_files_sampled_{p}.txt.zr.out', 'PyDock': 'pydock_scores_{p}_sampled.txt',
             'Rosetta': 'rosetta_scores_sampled_{p}.txt'}
    for d in sorted(bm55.glob('scores_sampled_*')):
        p = d.name.split('_')[-1]
        dq = parse_dockq(d / f'dockq_scores_{p}_sampled.txt')
        r = {'target': p}
        for m, f in files.items():
            s = PARSERS[m](d / f.format(p=p))
            keys = [k for k in dq if k in s]
            r[m] = spearmanr([dq[k] for k in keys], [s[k] for k in keys]).statistic
        rows.append(r)
    return rows


def cohort_clusters(original: list[str], batches: dict[str, pd.DataFrame]) -> dict[str, set]:
    """30% chain-cluster ids for every target in the cohort."""
    clusters = existing_clusters(original, EXPANSION / 'rcsb_existing_cache.json')
    for d in batches.values():
        for r in d.itertuples():
            clusters[r.pdb.lower()] = {c for c in (r.cluster_1, r.cluster_2) if isinstance(c, str)}
    return clusters


def homology_groups(clusters: dict[str, set]) -> dict[str, int]:
    """Connected components over shared 30% chain clusters, across the WHOLE cohort."""
    graph = nx.Graph()
    graph.add_nodes_from(clusters)
    members: dict[str, list[str]] = {}
    for pdb, cs in clusters.items():
        for c in cs:
            members.setdefault(c, []).append(pdb)
    for pdbs in members.values():
        nx.add_path(graph, pdbs)
    comps = sorted((sorted(c) for c in nx.connected_components(graph)), key=lambda c: c[0])
    return {pdb: i for i, comp in enumerate(comps) for pdb in comp}


def sequence_homology_groups(targets: list[str]) -> dict[str, int]:
    """Connected components over chain homology from one all-vs-all alignment (see module docstring)."""
    p = pd.read_csv(CHAIN_PAIRS)
    cov_short = np.where(p.len_1 <= p.len_2, p.cov_1, p.cov_2)
    hit = (p.identity >= SEQ_ID_MIN) & (cov_short >= SEQ_COV_MIN) & (p.evalue <= SEQ_E_MAX)
    assert set(p.target_1) | set(p.target_2) <= set(targets)
    graph = nx.Graph()
    graph.add_nodes_from(targets)
    graph.add_edges_from(zip(p.target_1[hit], p.target_2[hit]))
    comps = sorted((sorted(c) for c in nx.connected_components(graph)), key=lambda c: c[0])
    return {pdb: i for i, comp in enumerate(comps) for pdb in comp}


def random_partition(groups: pd.Series, n: int, rng: random.Random) -> list[list[str]]:
    by_group = {g: list(ts) for g, ts in groups.groupby(groups).groups.items()}
    order = list(by_group)
    rng.shuffle(order)
    order.sort(key=lambda g: -len(by_group[g]))
    parts: list[list[str]] = [[] for _ in range(n)]
    for g in order:
        min(parts, key=len).extend(by_group[g])
    return parts


def stratified_partition(targets: pd.DataFrame, n: int, rng: random.Random) -> list[list[str]]:
    """Groups in random order (largest first), each into the part that keeps per-bin and total
    counts most even (sum of squares of the counts after adding it)."""
    by_group = {g: list(ts) for g, ts in targets.groupby('group').groups.items()}
    order = list(by_group)
    rng.shuffle(order)
    order.sort(key=lambda g: -len(by_group[g]))
    parts: list[list[str]] = [[] for _ in range(n)]
    counts = np.zeros((n, N_BINS + 1))
    for g in order:
        add = np.zeros(N_BINS + 1)
        np.add.at(add, targets.bin[by_group[g]].to_numpy(), 1)
        add[-1] = len(by_group[g])
        cost = (((counts + add) ** 2) - counts ** 2).sum(1)
        best = rng.choice(np.flatnonzero(cost == cost.min()))
        parts[best].extend(by_group[g])
        counts[best] += add
    return parts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--original-dir', default='/nfs/roberts/project/pi_co54/jas485/ppi_processed_graphs',
                        help='graphs of the original 146 targets')
    parser.add_argument('--expansion-dir', default='/gpfs/boyd/pi/pi_co54/jas485/ppi_expansion_graphs',
                        help='graphs of the 417 batch 1/2/3 targets')
    parser.add_argument('--homology', choices=('sequence', 'rcsb'), default='sequence',
                        help='sequence: one all-vs-all chain alignment (default). rcsb: stored RCSB 30%% '
                             'cluster ids (previous splits; misses cross-batch homologs).')
    parser.add_argument('--out', type=Path, default=None,
                        help='default gate_run/full_cohort_splits_seq30 (sequence) or '
                             'gate_run/full_cohort_splits (rcsb)')
    parser.add_argument('--homolog-policy', choices=('strict', 'priority'), default='strict',
                        help="strict: every target with a homolog in the cohort is pinned to train. "
                             "priority: within each homology group the earliest-tier members stay "
                             "eligible and the later-tier ones are pinned (the old 350-target rule).")
    parser.add_argument('--val-fraction', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=5)
    args = parser.parse_args()
    if args.out is None:
        args.out = HERE / 'gate_run' / ('full_cohort_splits_seq30' if args.homology == 'sequence'
                                        else 'full_cohort_splits')

    original = sorted({p.lower() for p in (EXPANSION / 'existing_146.txt').read_text().split()})
    prepared2 = {l.strip().lower() for l in (EXPANSION / 'prepared_batch2' / 'prepared_targets.txt').read_text().split()}
    batches = {
        'batch1': pd.read_csv(EXPANSION / 'targets_batch1.csv'),
        'batch2': pd.read_csv(EXPANSION / 'targets_batch2.csv').pipe(lambda d: d[d.pdb.str.lower().isin(prepared2)]),
        'batch3': pd.read_csv(EXPANSION / 'targets_batch3.csv'),
    }
    for name, d in batches.items():
        d['pdb'] = d.pdb.str.lower()
    source = {p: 'original_146' for p in original}
    for name, d in batches.items():
        source.update({p: name for p in d.pdb})

    rows = original_rho(set(original))
    rows += rho_from_dir(EXPANSION / 'results' / 'scores')
    for b in ('batch2', 'batch3'):
        rows += rho_from_dir(BATCH23 / b / 'scores')
    rho = pd.DataFrame(rows).drop_duplicates('target').set_index('target')
    expected = set(source)
    assert set(rho.index) == expected, (f'rho covers {len(rho)} targets, cohort is {len(expected)}; '
                                        f'missing {sorted(expected - set(rho.index))[:8]}, '
                                        f'extra {sorted(set(rho.index) - expected)[:8]}')

    rho['difficulty'] = rho[[m for m, _ in TOOLS]].mean(1)
    rho['source'] = pd.Series(source)
    if args.homology == 'sequence':
        rho['group'] = pd.Series(sequence_homology_groups(sorted(rho.index)))
    else:
        rho['group'] = pd.Series(homology_groups(cohort_clusters(original, batches)))
    sizes = rho.group.value_counts()
    rho['group_size'] = rho.group.map(sizes)
    if args.homolog_policy == 'strict':
        rho['training_only'] = rho.group_size > 1     # has a monomeric homolog anywhere in the cohort
    else:
        # Keep each group's earliest-tier members testable and pin the rest, so an original keeps
        # its place in val/test and the batch target that duplicates its chain family goes to train.
        order = {'original_146': 0, 'batch1': 1, 'batch2': 2, 'batch3': 3}
        rank = rho.source.map(order)
        rho['training_only'] = rank > rank.groupby(rho.group).transform('min')
    rho['bin'] = pd.qcut(rho.difficulty, N_BINS, labels=False)
    assert rho.difficulty.notna().all() and rho.group.notna().all()

    eligible = rho[~rho.training_only]
    fixed_train = sorted(rho.index[rho.training_only])
    n_val = int(round(len(rho) * args.val_fraction))
    print(f'cohort {len(rho)}, homology {args.homology}, policy {args.homolog_policy}: {len(fixed_train)} pinned to train, '
          f'{len(eligible)} eligible for val/test')

    def path(t: str) -> str:
        base = args.original_dir if source[t] == 'original_146' else args.expansion_dir
        return f'{base.rstrip("/")}/{t}.hdf5'

    args.out.mkdir(parents=True, exist_ok=True)
    assignment = rho[['source', 'training_only', 'group', 'group_size', 'difficulty', 'bin',
                      'ZRank2', 'PyDock', 'Rosetta']].copy()
    summary = []
    for scheme in ('stratified', 'random'):
        rng = random.Random(f'{scheme}-{args.seed}')
        if scheme == 'stratified':
            test_folds = stratified_partition(eligible, N_FOLDS, rng)
        else:
            test_folds = random_partition(eligible.group, N_FOLDS, rng)
        for k, test in enumerate(test_folds):
            rest = eligible.drop(test)
            n_parts = max(2, int(round(len(rest) / n_val)))
            if scheme == 'stratified':
                val = stratified_partition(rest, n_parts, rng)[0]
            else:
                val = random_partition(rest.group, n_parts, rng)[0]
            train = sorted(set(rest.index) - set(val)) + fixed_train
            splits = {'train': sorted(train), 'val': sorted(val), 'test': sorted(test)}

            assert not (set(splits['train']) & set(splits['val'])) and not (set(splits['train']) & set(splits['test']))
            assert not (set(splits['val']) & set(splits['test']))
            assert set().union(*splits.values()) == set(rho.index)
            # a homology group may never span val and test; under 'strict' it may not reach train either
            g = {s: set(rho.group[ts]) for s, ts in splits.items()}
            assert not (g['val'] & g['test'])
            if args.homolog_policy == 'strict':
                assert not (g['train'] & g['val']) and not (g['train'] & g['test'])
                assert rho.group_size[splits['val'] + splits['test']].eq(1).all()
            else:
                eg = {s: set(eligible.group.reindex(ts).dropna()) for s, ts in splits.items()}
                assert not (eg['train'] & eg['val']) and not (eg['train'] & eg['test'])

            name = f'{scheme}_fold{k}'
            payload = {
                'data_path': args.expansion_dir,
                'original_data_path': args.original_dir,
                'scheme': scheme,
                'fold': k,
                'seed': args.seed,
                'cohort': len(rho),
                'difficulty': 'mean Spearman rho(raw ZRank2/PyDock/Rosetta score, DockQ), sampled set',
                'homolog_policy': args.homolog_policy,
                **({'homology': f'chain alignment: identity >= {SEQ_ID_MIN}, coverage of shorter chain >= '
                                f'{SEQ_COV_MIN}, E <= {SEQ_E_MAX} (gate_run/sequence_homology/chain_pairs.csv)'}
                   if args.homology == 'sequence' else {}),
                'training_only_targets': fixed_train,
                'splits': {s: {'target_count': len(ts), 'targets': ts, 'paths': [path(t) for t in ts]}
                           for s, ts in splits.items()},
            }
            (args.out / f'{name}.json').write_text(json.dumps(payload, indent=2) + '\n', encoding='ascii')
            assignment[name] = pd.Series({t: s for s, ts in splits.items() for t in ts})
            for s, ts in splits.items():
                d = rho.loc[ts]
                summary.append({'manifest': name, 'split': s, 'targets': len(ts),
                                **{b: int((d.source == b).sum()) for b in
                                   ('original_146', 'batch1', 'batch2', 'batch3')},
                                'difficulty_mean': d.difficulty.mean(), 'difficulty_std': d.difficulty.std(),
                                **{f'bin{b}': int((d.bin == b).sum()) for b in range(N_BINS)}})

    assignment.sort_index().to_csv(args.out / 'target_assignments.csv')
    summary = pd.DataFrame(summary)
    summary.to_csv(args.out / 'split_summary.csv', index=False)
    print(summary.round(3).to_string(index=False))
    print(f'\nwrote {2 * N_FOLDS} manifests to {args.out}')


if __name__ == '__main__':
    main()
