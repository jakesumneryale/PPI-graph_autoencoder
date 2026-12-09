"""Write the per-target geometry/packing/native sidecar that the next-generation experiments read.

One sidecar HDF5 per target, with one group per decoy whose rows line up with the graph's node and contact
order (checked by sequence; a model whose residues do not match the graph is skipped and reported).

    python build_geometry_sidecars.py --graph <graphs>/1acb.hdf5 --native <natives>/1acb_complex_H.pdb \
        --pdb-dir <pdbs>/sampled_1acb --out <sidecars>/1acb.hdf5

Model structures come either from a directory of PDB files (``--pdb-dir``, repeatable, with ``--pdb-pattern``
naming them from the graph's group name) or from the extra-scoring model HDF5 (``--models-h5``, PDB text as a
uint8 dataset at ``/<set>/<model>/H``).

``--check`` recomputes DockQ from the parts and compares it with the graph's stored DockQ, which is the test
that the whole pipeline - node alignment, contacts, superposition - is right.
"""
from __future__ import annotations

import argparse
import gzip
import sys
import time
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry_features import (PACKING_COLUMNS, align_native_chains, align_nodes,  # noqa: E402
                               dockq_from_parts, native_reference, packing_features, read_pdb)


def model_structure(name, pdb_dirs, pattern, models):
    """The decoy's structure, from a PDB directory or from the extra-scoring model HDF5."""
    for directory in pdb_dirs:
        path = Path(directory) / pattern.format(model=name)
        if path.exists():
            return read_pdb(str(path))
    for handle in models:
        for group in ('sampled', 'random'):
            if group in handle and name in handle[group]:
                raw = np.asarray(handle[group][name]['H'][()], dtype=np.uint8).tobytes()
                # The dataset is plain PDB text written with HDF5's own gzip filter, which h5py has already
                # undone by the time we see it; only decompress when the bytes really are a gzip member.
                if raw[:2] == b'\x1f\x8b':
                    raw = gzip.decompress(raw)
                return read_pdb(raw.decode())
    return None


def build(graph_path, native_path, out_path, pdb_dirs=(), pattern='{model}.pdb', models_h5=(),
          limit=None, sasa_points=200, check=False, quiet=False):
    with open(native_path) as handle:
        native_lines = handle.readlines()
    native = read_pdb(native_lines)
    matched = False                        # whether the native's chain order has been checked against a model
    opened = [h5py.File(p, 'r') for p in models_h5]
    written, skipped, checks = 0, [], []
    try:
        with h5py.File(graph_path, 'r') as graphs, h5py.File(out_path, 'w') as out:
            out.attrs['packing_columns'] = list(PACKING_COLUMNS)
            out.attrs['graph'] = str(graph_path)
            out.attrs['native'] = str(native_path)
            names = list(graphs.keys())[:limit]
            for name in names:
                group = graphs[name]
                # A few decoy groups in the original cohort's graph files are incomplete (no node_reference or
                # no contacts), so skip them with a reason rather than failing the whole target.
                if not isinstance(group, h5py.Group) or 'node_reference' not in group \
                        or 'edge_features' not in group or 'contacts' not in group['edge_features']:
                    skipped.append((name, 'incomplete graph group'))
                    continue
                structure = model_structure(name, pdb_dirs, pattern, opened)
                if structure is None:
                    skipped.append((name, 'no structure'))
                    continue
                if not matched:
                    native, matched = align_native_chains(native_lines, native, structure), True
                try:
                    chain_index = align_nodes(structure, group['node_reference'][()])
                    contacts = np.asarray(group['edge_features']['contacts'][()], dtype=np.int64)
                    if contacts.size and contacts.min() >= 1 and contacts.max() == len(structure):
                        contacts = contacts - 1            # the dataset applies the same 1-based correction
                    reference = native_reference(structure, native, chain_index, contacts)
                    packing = packing_features(structure, chain_index, sasa_points=sasa_points)
                except ValueError as error:
                    skipped.append((name, str(error)))
                    continue
                destination = out.create_group(name)
                destination.create_dataset('pos', data=structure.ca.astype(np.float32), compression='gzip')
                destination.create_dataset('packing', data=packing, compression='gzip')
                destination.create_dataset('node_dev', data=reference['node_dev'], compression='gzip')
                destination.create_dataset('target_shift', data=reference['target_shift'], compression='gzip')
                destination.create_dataset('edge_native', data=reference['edge_native'], compression='gzip')
                for key in ('fnat', 'irmsd', 'lrmsd', 'n_native_contacts'):
                    destination.attrs[key] = reference[key]
                written += 1
                if check and 'target_scores' in group and 'DockQ' in group['target_scores']:
                    checks.append((float(group['target_scores']['DockQ'][()]),
                                   dockq_from_parts(reference['fnat'], reference['irmsd'], reference['lrmsd'])))
                if not quiet and written % 100 == 0:
                    print(f'  {written}/{len(names)}', flush=True)
    finally:
        for handle in opened:
            handle.close()
    report = dict(written=written, skipped=skipped)
    if checks:
        stored, computed = np.array(checks).T
        report.update(dockq_mean_abs_error=float(np.abs(stored - computed).mean()),
                      dockq_max_abs_error=float(np.abs(stored - computed).max()),
                      dockq_correlation=float(np.corrcoef(stored, computed)[0, 1]) if len(stored) > 2 else float('nan'))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--graph', required=True, help='the target graph HDF5')
    parser.add_argument('--native', required=True, help='the target native PDB')
    parser.add_argument('--out', required=True)
    parser.add_argument('--pdb-dir', action='append', default=[], help='directory of model PDBs (repeatable)')
    parser.add_argument('--pdb-pattern', default='{model}_corrected_H_0001.pdb')
    parser.add_argument('--models-h5', action='append', default=[], help='extra-scoring model HDF5 (repeatable)')
    parser.add_argument('--limit', type=int, default=None, help='only the first N decoys (for testing)')
    parser.add_argument('--sasa-points', type=int, default=200)
    parser.add_argument('--check', action='store_true', help='recompute DockQ and compare with the stored value')
    parser.add_argument('--model-list-out', default=None,
                        help='write the names of the models actually written, as a dataset model list')
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    report = build(args.graph, args.native, args.out, args.pdb_dir, args.pdb_pattern, args.models_h5,
                   args.limit, args.sasa_points, args.check, args.quiet)
    if args.model_list_out:
        Path(args.model_list_out).parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(args.out, 'r') as handle:
            Path(args.model_list_out).write_text('\n'.join(sorted(handle.keys())) + '\n')
    elapsed = time.time() - start
    print(f'{Path(args.graph).stem}: wrote {report["written"]} models in {elapsed / 60:.1f} min '
          f'({elapsed / max(report["written"], 1):.2f} s/model), skipped {len(report["skipped"])}')
    for name, reason in report['skipped'][:5]:
        print(f'  skipped {name}: {reason}')
    if 'dockq_mean_abs_error' in report:
        print(f'  DockQ check: mean |error| {report["dockq_mean_abs_error"]:.4f}, '
              f'max {report["dockq_max_abs_error"]:.4f}, r {report["dockq_correlation"]:.4f}')
    if not report['written']:
        raise SystemExit('no models written')


if __name__ == '__main__':
    main()
