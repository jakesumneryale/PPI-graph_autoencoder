"""Relabelling decoys from their geometry sidecars.

Builds a two-target fixture: one target whose stored DockQ matches its geometry, and one whose stored label
is monotonically compressed the way the broken original-cohort targets are, then checks that the relabeller
leaves the first alone and recovers the second.
"""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / 'gate_run' / 'next_gen'))

from geometry_features import BROKEN_DOCKQ_LABEL_TARGETS, dockq_from_parts
import relabel_from_sidecars


def parts(n=120):
    """Decoys spanning the quality range: Fnat falls and both RMSDs rise together."""
    quality = np.linspace(1.0, 0.0, n)
    fnat = quality ** 2
    irmsd = 0.3 + 14.0 * (1.0 - quality) ** 1.5
    lrmsd = 0.5 + 40.0 * (1.0 - quality) ** 1.5
    return fnat, irmsd, lrmsd


def write_fixture(tmp_path, compress_second=True):
    """Sidecar and graph directories holding 'good' (honest labels) and 'bad' (compressed labels)."""
    sidecar_dir, graph_dir = tmp_path / 'sidecars', tmp_path / 'graphs'
    sidecar_dir.mkdir(), graph_dir.mkdir()
    fnat, irmsd, lrmsd = parts()
    truth = np.array([dockq_from_parts(f, i, l) for f, i, l in zip(fnat, irmsd, lrmsd)])
    for target in ('good', 'bad'):
        # A compressed label: rank order preserved, the scale squashed and capped, as seen on 4je3 and 1us7.
        stored = truth if target == 'good' or not compress_second else 0.45 * truth ** 2.2
        with h5py.File(sidecar_dir / f'{target}.hdf5', 'w') as sidecars, \
                h5py.File(graph_dir / f'{target}.hdf5', 'w') as graphs:
            for index in range(len(truth)):
                group = sidecars.create_group(f'model_{index}')
                group.attrs['fnat'] = float(fnat[index])
                group.attrs['irmsd'] = float(irmsd[index])
                group.attrs['lrmsd'] = float(lrmsd[index])
                scores = graphs.create_group(f'model_{index}').create_group('target_scores')
                scores.create_dataset('DockQ', data=np.float32(round(float(stored[index]), 3)))
    return sidecar_dir, graph_dir, truth


def run(tmp_path, sidecar_dir, graph_dir, targets=('all',)):
    out = tmp_path / 'corrected_labels.csv'
    assert relabel_from_sidecars.main(['--sidecar-dir', str(sidecar_dir), '--graph-dir', str(graph_dir),
                                       '--out', str(out), '--quiet', '--targets', *targets]) == 0
    import csv
    with open(out.with_name('corrected_labels_by_target.csv')) as handle:
        summary = {row['target']: row for row in csv.DictReader(handle)}
    with open(out) as handle:
        decoys = list(csv.DictReader(handle))
    return summary, decoys


def test_the_loader_relabels_with_the_sidecars_own_definition():
    """One definition of DockQ, in geometry_features, shared by the sidecar writer and the loader."""
    pytest.importorskip('torch')                 # protein_hdf5_dataset imports torch at module level
    import protein_hdf5_dataset
    assert protein_hdf5_dataset.dockq_from_parts is dockq_from_parts
    assert protein_hdf5_dataset.BROKEN_DOCKQ_LABEL_TARGETS is BROKEN_DOCKQ_LABEL_TARGETS


def test_honest_labels_are_left_alone(tmp_path):
    sidecar_dir, graph_dir, _ = write_fixture(tmp_path)
    summary, _ = run(tmp_path, sidecar_dir, graph_dir)
    good = summary['good']
    assert float(good['mean_abs_delta']) < 1e-3          # only the 3-decimal rounding of the stored label
    assert float(good['rho']) > 0.9999                   # ties from that rounding keep it off exactly 1
    assert int(good['n_high_stored']) == int(good['n_high_corrected'])


def test_compressed_labels_are_recovered(tmp_path):
    sidecar_dir, graph_dir, truth = write_fixture(tmp_path)
    summary, _ = run(tmp_path, sidecar_dir, graph_dir)
    bad = summary['bad']
    assert float(bad['mean_abs_delta']) > 0.1
    assert float(bad['rho']) > 0.99                      # compression preserves the ranking
    assert float(bad['max_stored']) < 0.5 < float(bad['max_corrected'])
    assert int(bad['n_high_stored']) == 0 < int(bad['n_high_corrected'])
    assert float(bad['max_corrected']) == pytest.approx(truth.max(), abs=1e-6)


def test_every_decoy_is_written_with_its_delta(tmp_path):
    sidecar_dir, graph_dir, truth = write_fixture(tmp_path)
    _, decoys = run(tmp_path, sidecar_dir, graph_dir)
    assert len(decoys) == 2 * len(truth)
    for row in decoys:
        assert float(row['delta']) == pytest.approx(float(row['corrected']) - float(row['stored']), abs=1e-6)


def test_a_decoy_without_a_stored_label_still_gets_one(tmp_path):
    """A sidecar decoy the graph has no DockQ for is relabelled, with an empty stored column."""
    sidecar_dir, graph_dir, _ = write_fixture(tmp_path)
    with h5py.File(graph_dir / 'good.hdf5', 'a') as graphs:
        del graphs['model_0']['target_scores']
    _, decoys = run(tmp_path, sidecar_dir, graph_dir)
    row = next(r for r in decoys if r['target'] == 'good' and r['model'] == 'model_0')
    assert row['stored'] == '' and row['delta'] == ''
    assert float(row['corrected']) > 0.9


def test_a_sidecar_without_a_graph_is_reported_not_fatal(tmp_path, capsys):
    sidecar_dir, graph_dir, _ = write_fixture(tmp_path)
    (graph_dir / 'bad.hdf5').unlink()
    summary, _ = run(tmp_path, sidecar_dir, graph_dir)
    assert set(summary) == {'good'}
    assert 'no graph found for 1 targets: bad' in capsys.readouterr().out


def test_loader_takes_its_label_from_the_sidecar(tmp_path):
    """ProteinGraphHDF5Dataset(relabel_from_sidecar=True) composes y from the sidecar instead of the stored label."""
    pytest.importorskip('torch')
    pytest.importorskip('torch_geometric')
    from protein_hdf5_dataset import ProteinGraphHDF5Dataset
    sidecar_dir, graph_dir, truth = write_fixture(tmp_path)
    fnat, irmsd, lrmsd = parts()
    _add_loadable_decoy(graph_dir / 'bad.hdf5', sidecar_dir / 'bad.hdf5')
    stored = round(float(0.45 * truth[0] ** 2.2), 3)
    plain = ProteinGraphHDF5Dataset(graph_dir / 'bad.hdf5', geometry_sidecar_dir=sidecar_dir)
    assert float(plain[0].y) == pytest.approx(stored, abs=1e-6)          # the default path is untouched
    relabelled = ProteinGraphHDF5Dataset(graph_dir / 'bad.hdf5', geometry_sidecar_dir=sidecar_dir,
                                         relabel_from_sidecar=True, relabel_targets=('bad',))
    assert float(relabelled[0].y) == pytest.approx(dockq_from_parts(fnat[0], irmsd[0], lrmsd[0]), abs=1e-6)
    assert float(relabelled[0].y) == pytest.approx(truth[0], abs=1e-6)
    assert float(relabelled[0].y) > stored + 0.5                         # the compression really is undone


def test_only_the_named_targets_are_relabelled(tmp_path, capsys):
    sidecar_dir, graph_dir, _ = write_fixture(tmp_path)
    summary, decoys = run(tmp_path, sidecar_dir, graph_dir, targets=('bad',))
    assert set(summary) == {'bad'}
    assert {row['target'] for row in decoys} == {'bad'}


def test_a_named_target_without_a_sidecar_is_reported(tmp_path, capsys):
    sidecar_dir, graph_dir, _ = write_fixture(tmp_path)
    summary, _ = run(tmp_path, sidecar_dir, graph_dir, targets=('bad', 'nosuchtarget'))
    assert set(summary) == {'bad'}
    assert f'no sidecar for nosuchtarget in {sidecar_dir}' in capsys.readouterr().out


def test_the_default_target_list_is_the_broken_five(tmp_path):
    """Relabelling defaults to the five targets whose stored label contradicts its geometry, not to all."""
    assert BROKEN_DOCKQ_LABEL_TARGETS == ('1fc2', '1us7', '2bkr', '2wmp', '4je3')
    sidecar_dir, graph_dir, _ = write_fixture(tmp_path)
    out = tmp_path / 'corrected_labels.csv'
    with pytest.raises(SystemExit):              # the fixture holds none of the five, so there is nothing to do
        relabel_from_sidecars.main(['--sidecar-dir', str(sidecar_dir), '--graph-dir', str(graph_dir),
                                    '--out', str(out), '--quiet'])


def test_loader_relabels_only_the_listed_targets(tmp_path):
    """A target outside relabel_targets keeps its stored label even with relabelling on."""
    pytest.importorskip('torch')
    pytest.importorskip('torch_geometric')
    from protein_hdf5_dataset import ProteinGraphHDF5Dataset
    sidecar_dir, graph_dir, truth = write_fixture(tmp_path)
    fnat, irmsd, lrmsd = parts()
    _add_loadable_decoy(graph_dir / 'bad.hdf5', sidecar_dir / 'bad.hdf5')
    stored = round(float(0.45 * truth[0] ** 2.2), 3)
    composed = dockq_from_parts(fnat[0], irmsd[0], lrmsd[0])
    for relabel_targets, expected in ((('bad',), composed), (('other',), stored), (None, composed)):
        dataset = ProteinGraphHDF5Dataset(graph_dir / 'bad.hdf5', geometry_sidecar_dir=sidecar_dir,
                                          relabel_from_sidecar=True, relabel_targets=relabel_targets)
        assert float(dataset[0].y) == pytest.approx(expected, abs=1e-6)


def _add_loadable_decoy(graph_path, sidecar_path):
    """Give model_0 the node/edge groups and sidecar pos the loader needs to build a Data object."""
    with h5py.File(graph_path, 'a') as graphs, h5py.File(sidecar_path, 'a') as sidecars:
        group = graphs['model_0']
        nodes = group.create_group('node_features')
        for name in ('aa_type', 'chain', 'interface_nodes'):
            nodes.create_dataset(name, data=np.zeros((4, 1), dtype=np.float32))
        edges = group.create_group('edge_features')
        edges.create_dataset('contacts', data=np.array([[0, 1], [2, 3]], dtype=np.int64))
        for name in ('interface_edges', 'ca_dist'):
            edges.create_dataset(name, data=np.ones((2, 1), dtype=np.float32))
        sidecars['model_0'].create_dataset('pos', data=np.zeros((4, 3), dtype=np.float32))
