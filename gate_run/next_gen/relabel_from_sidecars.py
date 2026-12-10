"""Recompose every decoy's DockQ from its geometry sidecar and report where the stored label disagrees.

The graphs' ``target_scores/DockQ`` is the label the model is trained and scored on, but for a handful of
original-cohort targets it disagrees with the structures it is supposed to describe: the label is
monotonically compressed, capping near 0.42-0.54 where the geometry says the best poses are 0.88-0.95.  The
sidecars written by ``build_geometry_sidecars.py`` carry Fnat, iRMSD and LRMSD per decoy, measured against
``natives_H`` (verified to be the deposited structure), so DockQ can be recomposed from them exactly as
Basu & Wallner define it.

    python relabel_from_sidecars.py --sidecar-dir <sidecars> --graph-dir <graphs> [--graph-dir <more>] \
        --out <dir>/corrected_labels.csv

Writes one row per decoy (target, model, stored, corrected, delta) plus a per-target summary beside it, and
prints the targets whose labels move most.  It changes nothing in place: the graphs are opened read-only and
the corrected labels live in the CSV.  To train or evaluate on them, pass ``relabel_from_sidecar=True`` to
``ProteinGraphHDF5Dataset`` (which recomposes the same value from the sidecar attrs, no CSV needed).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry_features import BROKEN_DOCKQ_LABEL_TARGETS, dockq_from_parts  # noqa: E402


def graph_path(target, graph_dirs):
    """The target's graph file, whichever cohort directory holds it."""
    for directory in graph_dirs:
        for suffix in ('.hdf5', '.h5'):
            candidate = Path(directory) / f'{target}{suffix}'
            if candidate.exists():
                return candidate
    return None


def target_rows(sidecar_path, graph, quiet=False):
    """(model, stored, corrected) for every decoy the sidecar holds, stored as NaN when the graph has none."""
    rows = []
    with h5py.File(sidecar_path, 'r') as sidecars:
        for name in sidecars:
            attrs = sidecars[name].attrs
            if not all(key in attrs for key in ('fnat', 'irmsd', 'lrmsd')):
                if not quiet:
                    print(f'  {name}: sidecar has no Fnat/iRMSD/LRMSD, skipped', flush=True)
                continue
            corrected = dockq_from_parts(float(attrs['fnat']), float(attrs['irmsd']), float(attrs['lrmsd']))
            stored = float('nan')
            if name in graph and 'target_scores' in graph[name] and 'DockQ' in graph[name]['target_scores']:
                stored = float(graph[name]['target_scores']['DockQ'][()])
            rows.append((name, stored, corrected))
    return rows


def spearman(a, b):
    """Spearman's rho, average ranks for ties; NaN when either side is constant."""
    def ranks(values):
        order = np.argsort(values, kind='stable')
        out = np.empty(len(values), dtype=float)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            out[order[i:j + 1]] = (i + j) / 2.0
            i = j + 1
        return out
    ra, rb = ranks(np.asarray(a, dtype=float)), ranks(np.asarray(b, dtype=float))
    if ra.std() == 0 or rb.std() == 0:
        return float('nan')
    return float(np.corrcoef(ra, rb)[0, 1])


def summarise(target, rows):
    """Per-target comparison of the stored and corrected labels."""
    stored = np.array([r[1] for r in rows], dtype=float)
    corrected = np.array([r[2] for r in rows], dtype=float)
    keep = np.isfinite(stored)
    summary = dict(target=target, n_decoys=len(rows), n_with_stored=int(keep.sum()),
                   max_corrected=float(corrected.max()) if len(corrected) else float('nan'))
    if not keep.any():
        return summary
    stored, corrected = stored[keep], corrected[keep]
    delta = corrected - stored
    high = 0.8                                   # the CAPRI "high quality" cut, for a sense of what moves
    summary.update(max_stored=float(stored.max()), mean_abs_delta=float(np.abs(delta).mean()),
                   max_abs_delta=float(np.abs(delta).max()), delta_at_best=float(delta[corrected.argmax()]),
                   rho=spearman(stored, corrected), n_high_stored=int((stored >= high).sum()),
                   n_high_corrected=int((corrected >= high).sum()))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sidecar-dir', required=True, type=Path)
    parser.add_argument('--graph-dir', required=True, type=Path, action='append',
                        help='cohort directory of graph files; repeatable')
    parser.add_argument('--out', required=True, type=Path, help='per-decoy CSV; the summary goes beside it')
    parser.add_argument('--targets', nargs='*', default=list(BROKEN_DOCKQ_LABEL_TARGETS),
                        help='the targets to relabel; "all" audits every sidecar, which is how to see what '
                             f'relabelling the whole set would change (default: {" ".join(BROKEN_DOCKQ_LABEL_TARGETS)})')
    parser.add_argument('--report', type=float, default=0.01,
                        help='print the targets whose mean |delta| is at least this (default 0.01)')
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args(argv)

    sidecars = sorted(args.sidecar_dir.glob('*.hdf5'))
    if [item.lower() for item in args.targets] != ['all']:
        wanted = set(args.targets)
        found = {p.stem for p in sidecars}
        sidecars = [p for p in sidecars if p.stem in wanted]
        for target in sorted(wanted - found):
            print(f'no sidecar for {target} in {args.sidecar_dir}')
    if not sidecars:
        parser.error(f'no sidecars to relabel in {args.sidecar_dir}')

    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary_path = args.out.with_name(f'{args.out.stem}_by_target.csv')
    summaries, missing = [], []
    fields = ['target', 'n_decoys', 'n_with_stored', 'max_stored', 'max_corrected', 'mean_abs_delta',
              'max_abs_delta', 'delta_at_best', 'rho', 'n_high_stored', 'n_high_corrected']
    with open(args.out, 'w', newline='') as decoy_file:
        writer = csv.writer(decoy_file)
        writer.writerow(['target', 'model', 'stored', 'corrected', 'delta'])
        for index, sidecar_path in enumerate(sidecars, 1):
            target = sidecar_path.stem
            path = graph_path(target, args.graph_dir)
            if path is None:
                missing.append(target)
                continue
            with h5py.File(path, 'r') as graph:
                rows = target_rows(sidecar_path, graph, quiet=args.quiet)
            for name, stored, corrected in rows:
                writer.writerow([target, name, f'{stored:.6f}' if np.isfinite(stored) else '',
                                 f'{corrected:.6f}',
                                 f'{corrected - stored:.6f}' if np.isfinite(stored) else ''])
            summaries.append(summarise(target, rows))
            if not args.quiet and index % 25 == 0:
                print(f'  {index}/{len(sidecars)} targets', flush=True)

    with open(summary_path, 'w', newline='') as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in summaries:
            writer.writerow({k: row.get(k, '') for k in fields})

    moved = sorted((s for s in summaries if s.get('mean_abs_delta', 0) >= args.report),
                   key=lambda s: -s['mean_abs_delta'])
    print(f'\n{len(summaries)} targets relabelled -> {args.out}\nper-target summary -> {summary_path}')
    if missing:
        print(f'no graph found for {len(missing)} targets: {", ".join(missing[:10])}'
              + (' ...' if len(missing) > 10 else ''))
    print(f'\n{len(moved)} targets with mean |delta| >= {args.report}:')
    print(f"  {'target':8s}{'mean|d|':>9s}{'max|d|':>8s}{'rho':>8s}{'stored max':>12s}"
          f"{'corrected max':>15s}{'high: stored->corrected':>26s}")
    for s in moved:
        print(f"  {s['target']:8s}{s['mean_abs_delta']:9.4f}{s['max_abs_delta']:8.4f}{s['rho']:8.4f}"
              f"{s['max_stored']:12.3f}{s['max_corrected']:15.3f}"
              f"{s['n_high_stored']:16d} ->{s['n_high_corrected']:6d}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
