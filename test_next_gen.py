"""Tests for the next-generation experiment pieces (next_gen.py and the equivariant correction field)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch, Data

from EGNN_model import EquivariantGraphAutoencoder
from next_gen import (NextGenHeads, TopHeavyGroupedBatchSampler, annealed_temperature, compose_dockq,
                      expected_utility_loss, field_statistics, lambda_rank_loss)

sys.path.insert(0, str(Path(__file__).resolve().parent / 'gate_run' / 'next_gen'))
from geometry_features import Structure, dockq_from_parts, kabsch, residue_contacts  # noqa: E402


def make_graph(n_nodes=12, n_edges=30, n_feats=8, seed=0):
    generator = torch.Generator().manual_seed(seed)
    edge_index = torch.randint(0, n_nodes, (2, n_edges), generator=generator)
    data = Data(x=torch.randn(n_nodes, n_feats, generator=generator),
                edge_index=edge_index,
                edge_attr=torch.randn(n_edges, 2, generator=generator),
                pos=torch.randn(n_nodes, 3, generator=generator) * 10)
    data.interface_mask = torch.ones(n_nodes, dtype=torch.bool)
    data.y = torch.tensor([0.5])
    data.n_native_contacts = torch.tensor([float(n_edges)])
    return data


# --------------------------------------------------------------------------- equivariance
def test_correction_field_is_equivariant_and_its_score_invariant():
    """Rotating and translating the input must rotate the correction field and leave the score unchanged."""
    torch.manual_seed(0)
    model = EquivariantGraphAutoencoder(in_node_feats=8, in_edge_feats=2, hidden_dim=16, latent_dim=8,
                                        residual_connections=True, num_gat_layers=3).eval()
    heads = NextGenHeads(8, 16, correction=True).eval()
    data = make_graph()
    batch = Batch.from_data_list([data])

    angle = torch.tensor(0.7)
    rotation = torch.tensor([[torch.cos(angle), -torch.sin(angle), 0.0],
                             [torch.sin(angle), torch.cos(angle), 0.0],
                             [0.0, 0.0, 1.0]])
    moved = Batch.from_data_list([data.clone()])
    moved.pos = data.pos @ rotation.T + torch.tensor([3.0, -2.0, 1.0])

    with torch.no_grad():
        plain = heads(model(batch), batch)
        turned = heads(model(moved), moved)
    assert torch.allclose(plain['correction'] @ rotation.T, turned['correction'], atol=1e-4)
    assert torch.allclose(plain['correction_pred'], turned['correction_pred'], atol=1e-5)


def test_field_statistics_separate_coherent_and_residual_motion():
    """A pure translation is wholly coherent; a zero-mean field is wholly residual."""
    data = make_graph()
    batch = Batch.from_data_list([data])
    shift = torch.zeros(len(data.x), 3)
    shift[:, 0] = 2.0
    coherent, residual = field_statistics(shift, batch)[0, 2], field_statistics(shift, batch)[0, 3]
    assert torch.expm1(coherent).item() == pytest.approx(2.0, abs=1e-5)
    assert torch.expm1(residual).item() == pytest.approx(0.0, abs=5e-3)   # float32 cancellation

    noise = torch.randn(len(data.x), 3, generator=torch.Generator().manual_seed(3))
    noise = noise - noise.mean(dim=0)
    statistics = field_statistics(noise, batch)[0]
    assert torch.expm1(statistics[2]).item() == pytest.approx(0.0, abs=1e-5)
    assert torch.expm1(statistics[3]).item() > 0.5


# --------------------------------------------------------------------------- decomposed DockQ
def test_compose_dockq_recovers_dockq_from_perfect_parts():
    """With the right contact probabilities and deviations, the composition is DockQ's own formula."""
    data = make_graph(n_nodes=6, n_edges=8)
    data.n_native_contacts = torch.tensor([4.0])
    batch = Batch.from_data_list([data])
    logit = torch.full((8,), -20.0)
    logit[:4] = 20.0                                  # 4 of the 8 directed edges are native contacts
    deviation = torch.full((6,), np.log1p(2.0))       # every interface residue 2 A from native
    ligand = torch.tensor([np.log1p(6.0)])
    parts = compose_dockq(dict(contact_logit=logit, log_deviation=deviation, log_ligand=ligand), batch)
    assert parts['fnat'].item() == pytest.approx(0.5, abs=1e-6)
    assert parts['irmsd'].item() == pytest.approx(2.0, abs=1e-4)
    assert parts['lrmsd'].item() == pytest.approx(6.0, abs=1e-4)
    assert parts['dockq'].item() == pytest.approx(dockq_from_parts(0.5, 2.0, 6.0), abs=1e-5)


def test_composed_fnat_cannot_exceed_one_on_a_large_interface():
    """The weakness of a learned sum over contacts: here Fnat stays a fraction however many contacts there are."""
    data = make_graph(n_nodes=40, n_edges=400)
    data.n_native_contacts = torch.tensor([10.0])
    batch = Batch.from_data_list([data])
    parts = compose_dockq(dict(contact_logit=torch.full((400,), 20.0),
                               log_deviation=torch.zeros(40), log_ligand=torch.zeros(1)), batch)
    assert parts['fnat'].item() == pytest.approx(1.0)


# --------------------------------------------------------------------------- selection objectives
def test_expected_utility_prefers_ranking_the_best_decoy_first():
    target = torch.tensor([0.1, 0.4, 0.9])
    groups = torch.zeros(3, dtype=torch.long)
    good = torch.tensor([0.0, 0.5, 5.0])
    bad = torch.tensor([5.0, 0.5, 0.0])
    assert expected_utility_loss(good, target, groups)[0] < expected_utility_loss(bad, target, groups)[0]


def test_expected_utility_approaches_the_top_one_value_as_temperature_falls():
    target = torch.tensor([0.2, 0.95])
    groups = torch.zeros(2, dtype=torch.long)
    prediction = torch.tensor([0.0, 1.0])
    loss, _ = expected_utility_loss(prediction, target, groups, temperature=0.005)
    assert -loss.item() == pytest.approx(0.95, abs=1e-3)       # the realised top-1 DockQ


def test_lambda_loss_weights_errors_at_the_head_of_the_list():
    """Swapping ranks 1 and 2 must cost more than swapping two poses further down."""
    target = torch.tensor([0.95, 0.90, 0.30, 0.25])
    groups = torch.zeros(4, dtype=torch.long)
    top_swap = torch.tensor([0.90, 0.95, 0.30, 0.25])
    tail_swap = torch.tensor([0.95, 0.90, 0.25, 0.30])
    assert lambda_rank_loss(top_swap, target, groups)[0] > lambda_rank_loss(tail_swap, target, groups)[0]


def test_selection_temperature_anneals_geometrically():
    assert annealed_temperature(0.1, 0.02, 0.0) == pytest.approx(0.1)
    assert annealed_temperature(0.1, 0.02, 1.0) == pytest.approx(0.02)
    assert annealed_temperature(0.1, 0.02, 0.5) == pytest.approx(np.sqrt(0.1 * 0.02))


# --------------------------------------------------------------------------- top-heavy sampling
def _sampler(top_fraction=0.5, warmup=0, chunk=4):
    groups = [list(range(0, 40)), list(range(40, 80))]
    labels = [list(np.linspace(0, 1, 40)), list(np.linspace(0, 1, 40))]
    return TopHeavyGroupedBatchSampler(groups, labels, batch_size=2 * chunk, targets_per_batch=2, seed=1,
                                       top_fraction=top_fraction, warmup_epochs=warmup)


def test_top_heavy_sampling_keeps_the_epoch_length():
    plain = _sampler(top_fraction=0.0)
    heavy = _sampler(top_fraction=0.5)
    assert len(plain) == len(heavy) == 10
    assert sum(len(b) for b in heavy) == sum(len(b) for b in plain)


def test_top_heavy_sampling_fills_the_reserved_slots_from_the_top_decile():
    sampler = _sampler(top_fraction=0.5)
    top = set(sampler.top[0]) | set(sampler.top[1])
    batches = list(sampler)
    drawn = [index for batch in batches for index in batch]
    share = sum(index in top for index in drawn) / len(drawn)
    assert 0.45 < share < 0.75        # half reserved, plus the top decile's own share of the shuffled stream
    assert len(sampler.top[0]) == 4   # the top decile of 40 decoys


def test_top_heavy_warmup_ramps_the_reserved_share():
    sampler = _sampler(top_fraction=1.0, warmup=3)
    shares = []
    for _ in range(4):
        shares.append(sampler._reserved())
        list(sampler)
    assert shares == sorted(shares) and shares[0] < shares[-1]


# --------------------------------------------------------------------------- geometry
def _two_chain_pdb(offset=0.0):
    lines, serial = [], 1
    for chain, base in (('A', np.zeros(3)), ('B', np.array([4.0 + offset, 0.0, 0.0]))):
        for i in range(3):
            for name, element in (('N', 'N'), ('CA', 'C'), ('C', 'C'), ('O', 'O')):
                x, y, z = base + np.array([0.0, 1.5 * i, {'N': 0.0, 'CA': 0.5, 'C': 1.0, 'O': 1.4}[name]])
                line = list(' ' * 80)
                line[0:6] = 'ATOM  '
                line[6:11] = f'{serial:5d}'
                line[12:16] = f'{name:<4s}'
                line[17:20] = 'ALA'
                line[21] = chain
                line[22:26] = f'{i + 1:4d}'
                line[30:54] = f'{x:8.3f}{y:8.3f}{z:8.3f}'
                line[76:78] = f'{element:>2s}'
                lines.append(''.join(line))
                serial += 1
    return lines


def test_structure_parses_chains_and_sequence():
    structure = Structure(_two_chain_pdb())
    assert len(structure) == 6
    assert structure.sequence == 'AAAAAA'
    assert structure.chain_index().tolist() == [0, 0, 0, 1, 1, 1]


def test_residue_contacts_are_cross_chain_only_and_follow_the_cutoff():
    close = residue_contacts(Structure(_two_chain_pdb(0.0)), Structure(_two_chain_pdb()).chain_index())
    far = residue_contacts(Structure(_two_chain_pdb(20.0)), Structure(_two_chain_pdb()).chain_index())
    assert close and all(a < 3 <= b for a, b in close)
    assert not far


def test_kabsch_recovers_a_known_rigid_motion():
    generator = np.random.default_rng(0)
    points = generator.normal(size=(10, 3))
    angle = 0.9
    true_rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    moved = points @ true_rotation.T + np.array([1.0, 2.0, 3.0])
    rotation, translation = kabsch(points, moved)
    assert np.allclose(points @ rotation.T + translation, moved, atol=1e-8)
