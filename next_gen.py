"""Next-generation PPI-GATE training pieces: top-heavy sampling, selection objectives, a selection head,
decomposed DockQ supervision, and a correction-field head for the equivariant encoder.

Each piece is off by default and switched on by one train_gate.py option, so the production recipe is
unchanged when none of them is set. See gate_run/NEXT_MODEL_PROPOSAL.md for why each exists.
"""
from __future__ import annotations

import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Sampler


# --------------------------------------------------------------------------------------------------
# 1. Top-heavy sampling
# --------------------------------------------------------------------------------------------------
class TopHeavyGroupedBatchSampler(Sampler):
    """GroupedTargetBatchSampler with a share of every chunk reserved for the target's best decoys.

    The production sampler draws each target's chunk uniformly, and with roughly 8% of decoys above DockQ 0.8
    a chunk of eight almost never holds two good poses, so the ranking loss is never asked to separate 0.85
    from 0.92. Here ``top_fraction`` of every chunk is drawn from the target's own top decile, which is the
    comparison that top-1 selection depends on.

    The number of batches per epoch is unchanged: the reserved slots replace entries of the shuffled stream,
    so an epoch still visits every decoy at most once plus the resampled top ones.
    """

    def __init__(self, groups, labels, batch_size, targets_per_batch, seed, top_fraction=0.5,
                 top_quantile=0.9, warmup_epochs=0):
        if targets_per_batch < 1 or batch_size % targets_per_batch:
            raise ValueError('batch_size must be a positive multiple of targets_per_batch')
        if not 0 <= top_fraction <= 1:
            raise ValueError('top_fraction must lie in [0, 1]')
        if not 0 < top_quantile < 1:
            raise ValueError('top_quantile must lie in (0, 1)')
        if len(groups) != len(labels) or any(len(g) != len(l) for g, l in zip(groups, labels)):
            raise ValueError('one label per decoy per group is required')
        self.groups = [list(g) for g in groups]
        self.chunk = batch_size // targets_per_batch
        self.targets_per_batch = targets_per_batch
        self.seed = seed
        self.top_fraction = top_fraction
        self.warmup_epochs = max(0, int(warmup_epochs))
        self.epoch = 0
        self.top = []
        for group, label in zip(self.groups, labels):
            values = np.asarray(label, dtype=float)
            cut = np.quantile(values, top_quantile) if len(values) > 1 else -np.inf
            picked = [index for index, value in zip(group, values) if value >= cut]
            self.top.append(picked or list(group))

    def _reserved(self):
        """Reserved slots per chunk, ramped in over the warmup epochs."""
        if self.epoch < self.warmup_epochs:
            share = self.top_fraction * (self.epoch + 1) / (self.warmup_epochs + 1)
        else:
            share = self.top_fraction
        return min(self.chunk - 1, int(round(share * self.chunk)))

    def _chunks(self, rng):
        reserved = self._reserved()
        chunks = []
        for group, top in zip(self.groups, self.top):
            order = group[:]
            rng.shuffle(order)
            pool = top[:]
            rng.shuffle(pool)
            cursor = 0
            for k in range(0, len(order), self.chunk):
                chunk = order[k:k + self.chunk]
                take = min(reserved, len(chunk))
                for slot in range(take):
                    if cursor >= len(pool):
                        rng.shuffle(pool)
                        cursor = 0
                    chunk[slot] = pool[cursor]
                    cursor += 1
                chunks.append(chunk)
        rng.shuffle(chunks)
        return chunks

    def __len__(self):
        chunks = sum(math.ceil(len(group) / self.chunk) for group in self.groups)
        return math.ceil(chunks / self.targets_per_batch)

    def __iter__(self):
        rng = random.Random(self.seed * 1_000_003 + self.epoch)
        chunks = self._chunks(rng)
        self.epoch += 1
        for k in range(0, len(chunks), self.targets_per_batch):
            yield [index for chunk in chunks[k:k + self.targets_per_batch] for index in chunk]


# --------------------------------------------------------------------------------------------------
# 2. Selection objectives
# --------------------------------------------------------------------------------------------------
def expected_utility_loss(prediction, target, groups, temperature=0.1):
    """Negative expected DockQ of a pose drawn from softmax(score / temperature), within each target.

    As the temperature goes to zero the draw concentrates on the top-ranked pose, so this is a smooth
    surrogate for top-1 itself: annealing the temperature turns the evaluation metric into a curriculum.
    Unlike a pairwise loss there is no gain function or discount to choose.
    """
    prediction, target, groups = prediction.view(-1), target.view(-1), groups.view(-1)
    total, counted = prediction.new_tensor(0.0), 0
    for group in torch.unique(groups):
        mask = groups == group
        if int(mask.sum()) < 2:
            continue
        weights = torch.softmax(prediction[mask] / temperature, dim=0)
        total = total - (weights * target[mask]).sum()
        counted += 1
    if not counted:
        return prediction.sum() * 0.0, 0
    return total / counted, counted


def lambda_rank_loss(prediction, target, groups, gain='linear', temperature=0.1):
    """LambdaLoss as used for docking by Zhu et al. (arXiv 2610.00191), with a choice of gain.

    Pairs are weighted by |g(q_i) - g(q_j)| and by the difference of 1 / log(1 + rank) at the two
    ground-truth ranks, so errors at the head of the list dominate. Their published gain is 2**q; that
    rewards telling an acceptable pose from a bad one, and in their own results top-1 *high-quality* success
    fell from 7.2% to 1.4%, so ``linear`` (g(q) = q) is the default here.
    """
    prediction, target, groups = prediction.view(-1), target.view(-1), groups.view(-1)
    gains = target if gain == 'linear' else torch.pow(2.0, target)
    total, counted, pairs = prediction.new_tensor(0.0), 0, 0
    for group in torch.unique(groups):
        mask = groups == group
        if int(mask.sum()) < 2:
            continue
        q, s, g = target[mask], prediction[mask], gains[mask]
        rank = torch.argsort(torch.argsort(q, descending=True)).float() + 1.0
        discount = 1.0 / torch.log1p(rank)
        i, j = torch.triu_indices(len(q), len(q), offset=1, device=q.device)
        keep = q[i] != q[j]
        if not keep.any():
            continue
        i, j = i[keep], j[keep]
        weight = (g[i] - g[j]).abs() * (discount[i] - discount[j]).abs()
        margin = torch.sign(q[i] - q[j]) * (s[i] - s[j]) / temperature
        denominator = weight.sum().clamp_min(1e-8)
        total = total + (weight * F.softplus(-margin)).sum() / denominator
        counted += 1
        pairs += int(len(i))
    if not counted:
        return prediction.sum() * 0.0, 0
    return total / counted, pairs


def selection_loss(kind, prediction, target, groups, temperature):
    if kind == 'expected_utility':
        return expected_utility_loss(prediction, target, groups, temperature)
    if kind in ('lambda', 'lambda_linear'):
        return lambda_rank_loss(prediction, target, groups, 'linear', temperature)
    if kind == 'lambda_exp':
        return lambda_rank_loss(prediction, target, groups, 'exp', temperature)
    raise ValueError(f'unknown selection loss {kind!r}')


def annealed_temperature(start, final, progress):
    """Geometric anneal from ``start`` to ``final`` over a training fraction in [0, 1]."""
    if final <= 0 or start <= 0:
        raise ValueError('temperatures must be positive')
    return float(start * (final / start) ** min(max(progress, 0.0), 1.0))


class SelectionHead(nn.Module):
    """A second scalar head used only for ranking, so the regression head keeps its calibration.

    The regression head is trained on DockQ with MSE and reports rho; this one is trained with the selection
    objective and makes the pick. One scalar cannot serve both without compromise.
    """

    def __init__(self, latent_dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden_dim, 1))

    def forward(self, graph_z):
        return self.net(graph_z).view(-1)


# --------------------------------------------------------------------------------------------------
# 3. Decomposed DockQ supervision
# --------------------------------------------------------------------------------------------------
class DecomposedDockQHead(nn.Module):
    """Predicts the parts DockQ is made of and composes them with the real formula.

    * per cross-chain contact: the probability that this residue pair is also in contact in the native,
      summed and divided by the native contact count -> Fnat, by its definition;
    * per interface residue: its distance from the native position -> iRMSD as the root mean square;
    * one graph-level scalar for the ligand RMSD, which has no per-residue counterpart.

    DockQ is then (Fnat + 1/(1+(iRMSD/1.5)^2) + 1/(1+(LRMSD/8.5)^2)) / 3, with nothing learned in the
    aggregation. Because Fnat is a fraction, the estimate cannot be inflated by interface size, which is the
    weakness of a learned sum over contacts.
    """

    def __init__(self, latent_dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.contact = nn.Sequential(nn.Linear(2 * latent_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout),
                                     nn.Linear(hidden_dim, 1))
        self.deviation = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout),
                                       nn.Linear(hidden_dim, 1))
        self.ligand = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout),
                                    nn.Linear(hidden_dim, 1))

    def forward(self, node_z, graph_z, batch):
        src, dst = batch.edge_index
        contact_logit = self.contact(torch.cat((node_z[src], node_z[dst]), dim=-1)).view(-1)
        log_deviation = self.deviation(node_z).view(-1)                 # log1p(distance in angstrom)
        log_ligand = self.ligand(graph_z).view(-1)
        return dict(contact_logit=contact_logit, log_deviation=log_deviation, log_ligand=log_ligand)


def _graph_of_node(batch):
    return batch.batch if getattr(batch, 'batch', None) is not None else torch.zeros(
        len(batch.x), dtype=torch.long, device=batch.x.device)


def compose_dockq(output, batch, eps=1e-6):
    """Fnat, iRMSD and LRMSD from the dense predictions, and the DockQ they imply, per graph."""
    node_graph = _graph_of_node(batch)
    n_graphs = int(node_graph.max()) + 1 if len(node_graph) else 1
    edge_graph = node_graph[batch.edge_index[0]]
    probability = torch.sigmoid(output['contact_logit'])
    recovered = torch.zeros(n_graphs, device=probability.device).index_add_(0, edge_graph, probability)
    native_count = batch.n_native_contacts.view(-1).clamp_min(1.0)
    fnat = (recovered / 2.0) / native_count                    # edges are stored in both directions
    fnat = fnat.clamp(0.0, 1.0)

    deviation = torch.expm1(output['log_deviation'].clamp(-5, 6)).clamp_min(0.0)
    mask = batch.interface_mask.float() if getattr(batch, 'interface_mask', None) is not None \
        else torch.ones(len(deviation), device=deviation.device)
    squared = torch.zeros(n_graphs, device=deviation.device).index_add_(0, node_graph, mask * deviation.square())
    counts = torch.zeros(n_graphs, device=deviation.device).index_add_(0, node_graph, mask).clamp_min(1.0)
    irmsd = (squared / counts + eps).sqrt()
    lrmsd = torch.expm1(output['log_ligand'].clamp(-5, 8)).clamp_min(0.0)

    dockq = (fnat + 1.0 / (1.0 + (irmsd / 1.5) ** 2) + 1.0 / (1.0 + (lrmsd / 8.5) ** 2)) / 3.0
    return dict(fnat=fnat, irmsd=irmsd, lrmsd=lrmsd, dockq=dockq)


def decomposed_losses(output, parts, batch):
    """Binary cross-entropy on contact state, smooth L1 on the two RMS terms (in log space)."""
    losses = {}
    losses['contact_bce'] = F.binary_cross_entropy_with_logits(output['contact_logit'],
                                                               batch.edge_native.view(-1).float())
    mask = batch.interface_mask if getattr(batch, 'interface_mask', None) is not None \
        else torch.ones(len(output['log_deviation']), dtype=torch.bool, device=output['log_deviation'].device)
    if mask.any():
        losses['deviation_l1'] = F.smooth_l1_loss(output['log_deviation'][mask],
                                                  torch.log1p(batch.node_dev.view(-1)[mask]))
    else:
        losses['deviation_l1'] = output['log_deviation'].sum() * 0.0
    losses['ligand_l1'] = F.smooth_l1_loss(output['log_ligand'], torch.log1p(batch.lrmsd.view(-1).clamp_min(0)))
    losses['composed_mse'] = F.mse_loss(parts['dockq'], batch.y.view(-1).float())
    return losses


# --------------------------------------------------------------------------------------------------
# 4. Correction field (equivariant encoder)
# --------------------------------------------------------------------------------------------------
FIELD_STATISTICS = 6


class CorrectionScoreHead(nn.Module):
    """Turns the predicted correction field into a score.

    The field is the displacement the encoder applies to each residue. Its *coherent* part - the length of
    the mean displacement - is the rigid-body error of the pose, and the spread around it is local error. A
    near-native pose needs a small, coherent correction; a pose in the wrong basin needs a large one. Only
    invariants of the field reach the score, so the score is invariant while the field stays equivariant.
    """

    def __init__(self, hidden_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(FIELD_STATISTICS, hidden_dim), nn.SiLU(),
                                 nn.Linear(hidden_dim, 1), nn.Sigmoid())

    def forward(self, statistics):
        return self.net(statistics).view(-1)


def field_statistics(correction, batch, eps=1e-6):
    """Invariant summaries of the correction field, per graph: scale, coherence and spread."""
    node_graph = _graph_of_node(batch)
    n_graphs = int(node_graph.max()) + 1 if len(node_graph) else 1
    device = correction.device
    norms = correction.norm(dim=-1)
    counts = torch.zeros(n_graphs, device=device).index_add_(0, node_graph, torch.ones_like(norms)).clamp_min(1.0)
    mean_norm = torch.zeros(n_graphs, device=device).index_add_(0, node_graph, norms) / counts
    rms = (torch.zeros(n_graphs, device=device).index_add_(0, node_graph, norms.square()) / counts + eps).sqrt()
    mean_vector = torch.zeros(n_graphs, 3, device=device).index_add_(0, node_graph, correction) / counts.unsqueeze(-1)
    coherent = mean_vector.norm(dim=-1)                       # the rigid-body part of the correction
    residual = (rms.square() - coherent.square()).clamp_min(0).sqrt()      # what is left after it
    mask = batch.interface_mask.float() if getattr(batch, 'interface_mask', None) is not None \
        else torch.ones_like(norms)
    interface_counts = torch.zeros(n_graphs, device=device).index_add_(0, node_graph, mask).clamp_min(1.0)
    interface_mean = torch.zeros(n_graphs, device=device).index_add_(0, node_graph, mask * norms) / interface_counts
    statistics = torch.stack((mean_norm, rms, coherent, residual, interface_mean,
                              coherent / (rms + eps)), dim=-1)
    return torch.log1p(statistics.clamp_min(0)) if statistics.numel() else statistics


def correction_loss(correction, batch):
    """Smooth L1 between the predicted displacement field and the true shift toward the native pose."""
    return F.smooth_l1_loss(correction, batch.target_shift.view(-1, 3))


# --------------------------------------------------------------------------------------------------
# 5. One container for the new heads, so the trainer handles them where it handles the CAPRI head
# --------------------------------------------------------------------------------------------------
class NextGenHeads(nn.Module):
    """Whichever of the new heads a run switches on.

    Keeping them in one module means the optimizer, the checkpoints, the train/eval switch and the snapshot
    export treat them exactly as they already treat the CAPRI head.
    """

    def __init__(self, latent_dim, hidden_dim, dropout=0.0, selection=False, decomposed=False,
                 correction=False):
        super().__init__()
        self.selection = SelectionHead(latent_dim, hidden_dim, dropout) if selection else None
        self.decomposed = DecomposedDockQHead(latent_dim, hidden_dim, dropout) if decomposed else None
        self.correction_score = CorrectionScoreHead(hidden_dim) if correction else None

    @property
    def active(self):
        return any(head is not None for head in (self.selection, self.decomposed, self.correction_score))

    def forward(self, output, batch):
        extra = {}
        if self.selection is not None:
            extra['selection_pred'] = self.selection(output['graph_embeddings'])
        if self.decomposed is not None:
            dense = self.decomposed(output['node_embeddings'], output['graph_embeddings'], batch)
            extra['dense'] = dense
            extra['parts'] = compose_dockq(dense, batch)
        if self.correction_score is not None:
            correction = output.get('correction')
            if correction is None:
                raise ValueError('the correction head needs the equivariant encoder (--architecture egnn)')
            extra['correction'] = correction
            extra['field'] = field_statistics(correction, batch)
            extra['correction_pred'] = self.correction_score(extra['field'])
        return extra

    def losses(self, extra, batch, args):
        """Every supervised term the new heads add, unweighted."""
        losses = {}
        if 'parts' in extra:
            losses.update(decomposed_losses(extra['dense'], extra['parts'], batch))
        if 'correction' in extra:
            losses['correction_l1'] = correction_loss(extra['correction'], batch)
            if getattr(args, 'score_from_correction', False):
                losses['correction_mse'] = F.mse_loss(extra['correction_pred'], batch.y.view(-1).float())
        return losses


def ranking_score(output, extra, args):
    """The score the selection objective trains and, with --use-composed-dockq, the reported prediction."""
    if getattr(args, 'selection_head', False) and 'selection_pred' in extra:
        return extra['selection_pred']
    return reported_quality(output, extra, args)


def reported_quality(output, extra, args):
    """The DockQ estimate a run reports: the regression head unless another head replaces it."""
    if getattr(args, 'use_composed_dockq', False) and 'parts' in extra:
        return extra['parts']['dockq']
    if getattr(args, 'score_from_correction', False) and 'correction_pred' in extra:
        return extra['correction_pred']
    return output['quality_pred']


def export_columns(extra, args):
    """Extra per-decoy columns for the prediction CSVs, as plain lists."""
    columns = {}
    if 'selection_pred' in extra:
        columns['selection_score'] = extra['selection_pred'].detach().cpu().tolist()
    if 'parts' in extra:
        for name in ('fnat', 'irmsd', 'lrmsd', 'dockq'):
            columns['composed_' + name] = extra['parts'][name].detach().cpu().tolist()
    if 'correction_pred' in extra:
        columns['correction_score'] = extra['correction_pred'].detach().cpu().tolist()
        columns['correction_rms'] = torch.expm1(extra['field'][:, 1]).detach().cpu().tolist()
        columns['correction_coherent'] = torch.expm1(extra['field'][:, 2]).detach().cpu().tolist()
    return columns


NEXT_GEN_LOSS_NAMES = ('contact_bce', 'deviation_l1', 'ligand_l1', 'composed_mse', 'correction_l1',
                       'correction_mse')
NEXT_GEN_HISTORY_NAMES = ('selection_loss', 'selection_groups') + NEXT_GEN_LOSS_NAMES


# Which option scales each new loss term.
NEXT_GEN_LOSS_WEIGHTS = {'contact_bce': 'decomposed_weight', 'deviation_l1': 'decomposed_weight',
                         'ligand_l1': 'decomposed_weight', 'composed_mse': 'composed_dockq_weight',
                         'correction_l1': 'correction_weight', 'correction_mse': 'correction_score_weight'}
