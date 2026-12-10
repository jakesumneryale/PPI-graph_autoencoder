"""Train the GATE model on PPI graph HDF5 files."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
import csv
import json
import math
from pathlib import Path
import random
import shutil
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.utils import negative_sampling

try:
    from torch_geometric.utils import batched_negative_sampling
except ImportError:  # pragma: no cover - compatibility fallback for older PyG.
    batched_negative_sampling = None

from dockq_objectives import fit_range_weights, read_training_labels, weighted_dockq_mse, prediction_report, bin_indices
from dockq_objectives import (CAPRI_CLASSES, CapriHead, capri_class, fit_hinge_normalizer, hinge_dockq_mse,
                              pairwise_rank_loss)
from next_gen import (NEXT_GEN_HISTORY_NAMES, NEXT_GEN_LOSS_NAMES, NEXT_GEN_LOSS_WEIGHTS, NextGenHeads,
                      TopHeavyGroupedBatchSampler,
                      annealed_temperature, export_columns, ranking_score, reported_quality, selection_loss)

from GATE_model import GraphAttentionAutoencoder
from anti_memorization import (
    GroupedTargetBatchSampler,
    ModelEMA,
    TargetAdversary,
    TargetBalancedSampler,
    adversary_loss,
    augment_batch,
    dann_coefficient,
)
from EGNN_model import build_graph_model
from gate_config import parse_args_with_config, render_config, write_run_config
from evaluate_gate_reconstruction import evaluate_checkpoint, write_csv
from protein_hdf5_dataset import (
    DEFAULT_EDGE_FEATURES,
    DEFAULT_NODE_FEATURES,
    HDF5GraphKey,
    ProteinGraphHDF5Dataset,
    apply_cluster_path_defaults,
    compute_edge_feature_stats,
)


LOSS_METRIC_NAMES = ("loss", "node_mse", "edge_attr_mse", "edge_presence_bce", "target_mse")
LOSS_TERM_NAMES = ("node_mse", "edge_attr_mse", "edge_presence_bce", "target_mse")
ADVERSARY_HISTORY_NAMES = ("target_adversary_ce", "target_adversary_acc", "target_adversary_coefficient")
CAPRI_HISTORY_NAMES = ("capri_ce", "capri_acc")
RANK_HISTORY_NAMES = ("rank_loss", "rank_pairs")
VALIDATION_STEP_FIELDS = ("epoch", "global_step", "end_of_epoch", "ema", "val_target_mse",
                          "val_macro_target_mse", "val_macro_bin_mse", "saved")
NODE_FEATURE_SET_CHOICES = {
    "all": DEFAULT_NODE_FEATURES,
    "no-aa-identity": ("chain", "interface_nodes"),
}


def parse_feature_transforms(raw: str | None) -> dict[str, str]:
    """Parse ``--edge-feature-transforms`` (``NAME=TRANSFORM,...``)."""
    if not raw:
        return {}
    transforms: dict[str, str] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected NAME=TRANSFORM in --edge-feature-transforms, got {item!r}.")
        name, transform = item.split("=", 1)
        transforms[name.strip()] = transform.strip()
    return transforms


def resolve_relabel_targets(args) -> dict:
    """The dataset's relabel_targets keyword, or nothing so it keeps its own default of the broken five."""
    if args.relabel_targets is None:
        return {}
    if [item.lower() for item in args.relabel_targets] == ["all"]:
        return {"relabel_targets": None}
    return {"relabel_targets": tuple(args.relabel_targets)}


def resolve_edge_recon_features(args, edge_features: tuple[str, ...]) -> tuple[str, ...]:
    if args.edge_recon_features is None:
        return edge_features
    requested = tuple(item.strip() for item in args.edge_recon_features.split(",") if item.strip())
    unknown = [name for name in requested if name not in edge_features]
    if unknown:
        raise ValueError(
            f"--edge-recon-features contains feature(s) not in --edge-features: {unknown}"
        )
    return requested


def edge_recon_column_indices(
    edge_feature_slices: dict[str, slice], edge_recon_features: tuple[str, ...]
) -> list[int]:
    columns: list[int] = []
    for name in edge_recon_features:
        span = edge_feature_slices[name]
        columns.extend(range(span.start, span.stop))
    return columns


def parse_feature_list(raw: str | None, defaults: tuple[str, ...]) -> tuple[str, ...]:
    if raw is None:
        return defaults
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def resolve_worker_start_method(args) -> str:
    if args.worker_start_method == "auto":
        return "spawn" if args.cluster else "default"
    return args.worker_start_method


def make_dataloader_kwargs(args, device: torch.device, shuffle: bool) -> dict[str, object]:
    kwargs: dict[str, object] = {
        "batch_size": args.batch_size,
        "shuffle": shuffle,
        "num_workers": args.num_workers,
    }
    if device.type == "cuda":
        kwargs["pin_memory"] = True

    worker_start_method = resolve_worker_start_method(args)
    if args.num_workers > 0:
        if worker_start_method != "default":
            kwargs["multiprocessing_context"] = worker_start_method
        kwargs["persistent_workers"] = args.persistent_workers
        if args.prefetch_factor is not None:
            kwargs["prefetch_factor"] = args.prefetch_factor

    return kwargs


def resolve_node_features(args) -> tuple[str, ...]:
    if args.node_features is not None:
        base_features = list(parse_feature_list(args.node_features, DEFAULT_NODE_FEATURES))
    else:
        base_features = list(NODE_FEATURE_SET_CHOICES[args.node_feature_set])

    if args.use_rsasa_i and "rsasa_i" not in base_features:
        base_features.append("rsasa_i")
    if args.use_drsasa and "drsasa" not in base_features:
        base_features.append("drsasa")
    return tuple(base_features)


def bounded_split_count(total_items: int, fraction: float, min_remaining: int) -> int:
    if fraction <= 0 or total_items <= min_remaining:
        return 0

    proposed = int(round(total_items * fraction))
    proposed = max(1, proposed)
    return min(proposed, total_items - min_remaining)


def parse_snapshot_epochs(raw) -> set[int]:
    return {int(e) for e in str(raw or "").split(",") if e.strip()}


def target_name_from_path(path: Path) -> str:
    return path.stem


def split_dataset_by_target(
    samples: list[HDF5GraphKey],
    test_fraction: float,
    val_fraction: float,
    seed: int,
) -> tuple[dict[str, list[int]], dict[str, list[Path]]]:
    unique_paths = sorted({sample.path for sample in samples})
    if len(unique_paths) < 3:
        raise ValueError("Need at least 3 target files to create train/val/test splits.")

    shuffled_paths = unique_paths[:]
    random.Random(seed).shuffle(shuffled_paths)

    test_count = bounded_split_count(len(shuffled_paths), test_fraction, min_remaining=2)
    remaining_paths = shuffled_paths[test_count:]
    test_paths = shuffled_paths[:test_count]

    val_count = bounded_split_count(len(remaining_paths), val_fraction, min_remaining=1)
    val_paths = remaining_paths[:val_count]
    train_paths = remaining_paths[val_count:]

    split_paths = {
        "train": sorted(train_paths),
        "val": sorted(val_paths),
        "test": sorted(test_paths),
    }
    path_to_split = {
        path: split_name
        for split_name, split_path_list in split_paths.items()
        for path in split_path_list
    }
    split_indices = {"train": [], "val": [], "test": []}
    for index, sample in enumerate(samples):
        split_indices[path_to_split[sample.path]].append(index)

    for split_name, indices in split_indices.items():
        if not indices:
            raise ValueError(f"{split_name} split is empty; adjust the split fractions.")

    return split_indices, split_paths


def load_target_split_manifest(
    manifest_path: Path,
    samples: list[HDF5GraphKey],
) -> tuple[dict[str, list[int]], dict[str, list[Path]]]:
    payload = json.loads(manifest_path.read_text(encoding="ascii"))
    unique_paths = sorted({sample.path for sample in samples})
    available_paths = {path.resolve() for path in unique_paths}

    split_paths: dict[str, list[Path]] = {}
    for split_name in ("train", "val", "test"):
        raw_paths = payload["splits"][split_name]["paths"]
        split_paths[split_name] = [Path(raw_path).resolve() for raw_path in raw_paths]

    manifest_paths = {
        path
        for split_path_list in split_paths.values()
        for path in split_path_list
    }
    if manifest_paths != available_paths:
        missing_from_manifest = sorted(str(path) for path in available_paths - manifest_paths)
        missing_from_dataset = sorted(str(path) for path in manifest_paths - available_paths)
        details = []
        if missing_from_manifest:
            details.append(f"missing from manifest: {missing_from_manifest[:5]}")
        if missing_from_dataset:
            details.append(f"missing from dataset: {missing_from_dataset[:5]}")
        raise ValueError(
            f"Split manifest {manifest_path} does not match the current dataset target files. "
            + "; ".join(details)
        )

    path_to_split = {
        path: split_name
        for split_name, split_path_list in split_paths.items()
        for path in split_path_list
    }
    split_indices = {"train": [], "val": [], "test": []}
    for index, sample in enumerate(samples):
        split_indices[path_to_split[sample.path.resolve()]].append(index)

    for split_name, indices in split_indices.items():
        if not indices:
            raise ValueError(f"{split_name} split from {manifest_path} is empty.")

    return split_indices, split_paths


def summarize_split(indices: list[int], samples: list[HDF5GraphKey]) -> dict[str, int]:
    target_count = len({samples[index].path for index in indices})
    return {"targets": target_count, "samples": len(indices)}


def save_target_split_manifest(
    output_path: Path,
    split_paths: dict[str, list[Path]],
    split_indices: dict[str, list[int]],
    samples: list[HDF5GraphKey],
    args,
) -> None:
    payload = {
        "data_path": args.data,
        "seed": args.seed,
        "test_fraction": args.test_fraction,
        "val_fraction": args.val_fraction,
        "splits": {},
    }
    for split_name, paths in split_paths.items():
        payload["splits"][split_name] = {
            "target_count": len(paths),
            "sample_count": len(split_indices[split_name]),
            "targets": [target_name_from_path(path) for path in paths],
            "paths": [str(path) for path in paths],
        }

    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")


def make_history_fieldnames(adversary: bool = False, capri: bool = False, rank: bool = False,
                            next_gen: tuple[str, ...] = ()) -> list[str]:
    fieldnames = ["epoch"]
    for split_name in ("train", "val", "test"):
        fieldnames.extend(f"{split_name}_{metric_name}" for metric_name in LOSS_METRIC_NAMES)
        # RMSE is sqrt(target_mse) and is recorded explicitly so DockQ error can be read
        # in label units without transforming the history.
        fieldnames.append(f"{split_name}_target_rmse")
    fieldnames.extend(f"weight_{term_name}" for term_name in LOSS_TERM_NAMES)
    fieldnames.extend(f"train_weighted_{term_name}" for term_name in LOSS_TERM_NAMES)
    if adversary:
        fieldnames.extend(f"train_{name}" for name in ADVERSARY_HISTORY_NAMES)
    if capri:
        fieldnames.extend(f"{split}_{name}" for split in ("train", "val") for name in CAPRI_HISTORY_NAMES)
    if rank:
        fieldnames.extend(f"train_{name}" for name in RANK_HISTORY_NAMES)
    for name in next_gen:
        fieldnames.extend(f"{split}_{name}" for split in ("train", "val"))
    if next_gen:
        fieldnames.append("train_selection_temperature")
    return fieldnames


def flatten_history_row(epoch: int, metrics_by_split: dict[str, dict[str, float]]) -> dict[str, float | int]:
    row: dict[str, float | int] = {"epoch": epoch}
    for split_name, metrics in metrics_by_split.items():
        for metric_name in LOSS_METRIC_NAMES:
            row[f"{split_name}_{metric_name}"] = metrics.get(metric_name, 0.0)
        target_mse = row.get(f"{split_name}_target_mse")
        row[f"{split_name}_target_rmse"] = (
            math.sqrt(target_mse) if isinstance(target_mse, (int, float)) and target_mse >= 0 else float("nan"))
    train_metrics = metrics_by_split.get("train", {})
    for term_name in LOSS_TERM_NAMES:
        row[f"weight_{term_name}"] = train_metrics.get(f"weight_{term_name}", 0.0)
        row[f"train_weighted_{term_name}"] = train_metrics.get(f"weighted_{term_name}", 0.0)
    for name in ADVERSARY_HISTORY_NAMES + CAPRI_HISTORY_NAMES + RANK_HISTORY_NAMES:
        if name in train_metrics:
            row[f"train_{name}"] = train_metrics[name]
    for name in CAPRI_HISTORY_NAMES:
        if name in metrics_by_split.get("val", {}):
            row[f"val_{name}"] = metrics_by_split["val"][name]
    return row


def collect_prediction_rows(model, loader, device, args, node_feature_set: str, node_features: tuple[str, ...],
                            capri_head=None, next_heads=None):
    model.eval()
    for module in (capri_head, next_heads):
        if module is not None:
            module.eval()
    rows = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            output = model(batch)
            extra = next_heads(output, batch) if next_heads is not None else {}
            quality_pred = reported_quality(output, extra, args)
            if quality_pred is None:
                raise ValueError("Model did not produce quality predictions.")
            extra_columns = export_columns(extra, args)

            graph_names = list(batch.graph_name)
            hdf5_paths = list(batch.hdf5_path)
            sample_indices = batch.sample_index.view(-1).detach().cpu().tolist()
            true_values = batch.y.float().view(-1).detach().cpu().tolist()
            predicted_values = quality_pred.detach().cpu().tolist()
            capri_probs = (torch.softmax(capri_head(output["graph_embeddings"]), dim=1).cpu().tolist()
                           if capri_head is not None else [None] * len(predicted_values))

            for row_index, (sample_index, hdf5_path, graph_name, true_value, predicted_value, probs) in enumerate(zip(
                sample_indices,
                hdf5_paths,
                graph_names,
                true_values,
                predicted_values,
                capri_probs,
                strict=True,
            )):
                rows.append(
                    {
                        "sample_index": int(sample_index),
                        "target_name": args.target_name,
                        "target_id": target_name_from_path(Path(hdf5_path)),
                        "hdf5_path": hdf5_path,
                        "graph_name": graph_name,
                        "true_target": float(true_value),
                        "predicted_target": float(predicted_value),
                        "node_feature_set": node_feature_set,
                        "node_features": ",".join(node_features),
                        **({f"p_{name}": float(v) for name, v in zip(CAPRI_CLASSES, probs)} if probs else {}),
                        **{name: float(values[row_index]) for name, values in extra_columns.items()},
                    }
                )
    return rows


def save_prediction_rows(output_path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "sample_index",
        "target_name",
        "target_id",
        "hdf5_path",
        "graph_name",
        "true_target",
        "predicted_target",
        "node_feature_set",
        "node_features",
    ]
    if rows:
        fieldnames.extend(name for name in rows[0] if name not in fieldnames)
    with output_path.open("w", newline="", encoding="ascii") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def sample_negative_edges(batch, num_neg_samples: int) -> torch.Tensor:
    if num_neg_samples <= 0:
        return batch.edge_index.new_empty((2, 0))

    if batched_negative_sampling is not None and hasattr(batch, "batch"):
        return batched_negative_sampling(
            batch.edge_index,
            batch.batch,
            num_neg_samples=num_neg_samples,
        )
    return negative_sampling(
        batch.edge_index,
        num_nodes=batch.num_nodes,
        num_neg_samples=num_neg_samples,
    )


class LossShareBalancer:
    """Turn requested loss *shares* into per-term weights.

    The four GATE terms differ by orders of magnitude: edge-attribute MSE is
    computed on raw Angstrom-scale features (~2 without Voronoi area, ~10-35 with
    it) while DockQ MSE sits around 0.08.  Using the shares directly as weights
    therefore does not produce those shares -- a 0.60 weight on a 0.08 term still
    loses to a 0.15 weight on a 10.0 term by more than an order of magnitude.

    Each term is divided by a running (bias-corrected EMA) estimate of its own
    magnitude before the share is applied, so the requested share is the fraction
    of the total loss, and therefore of the gradient signal, that the term
    actually contributes.  Statistics are only updated on training batches.
    """

    def __init__(self, shares: dict[str, float], momentum: float = 0.99, eps: float = 1e-8) -> None:
        total = sum(shares.values())
        if total <= 0.0:
            raise ValueError("Loss shares must sum to a positive value.")
        if any(value < 0.0 for value in shares.values()):
            raise ValueError("Loss shares must be non-negative.")
        self.shares = {name: value / total for name, value in shares.items()}
        self.momentum = momentum
        self.eps = eps
        self._ema = {name: 0.0 for name in self.shares}
        self._steps = 0

    def observe(self, losses: dict[str, torch.Tensor]) -> None:
        self._steps += 1
        for name in self.shares:
            magnitude = abs(float(losses[name].detach()))
            self._ema[name] = self.momentum * self._ema[name] + (1.0 - self.momentum) * magnitude

    def weights(self) -> dict[str, float]:
        if self._steps == 0:
            return dict(self.shares)
        correction = 1.0 - self.momentum ** self._steps
        return {
            name: share / max(self._ema[name] / correction, self.eps)
            for name, share in self.shares.items()
        }


def build_lr_scheduler(optimizer, args, steps_per_epoch: int):
    """Optional linear warmup into cosine decay.

    Returns ``None`` for ``--lr-schedule constant``, which is the default and
    reproduces the original fixed-rate behaviour.
    """
    if args.lr_schedule == "constant":
        return None
    schedule_epochs = getattr(args, "lr_schedule_epochs", None) or args.epochs
    total_steps = max(steps_per_epoch * schedule_epochs, 1)
    warmup_steps = min(max(args.warmup_steps, 0), total_steps - 1)
    final_fraction = args.lr_final_fraction

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return final_fraction + (1.0 - final_fraction) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def resolve_loss_weights(args) -> dict[str, float]:
    return {
        "node_mse": args.node_weight * getattr(args, "reconstruction_lambda", 1.0),
        "edge_attr_mse": args.edge_attr_weight * getattr(args, "reconstruction_lambda", 1.0),
        "edge_presence_bce": args.edge_presence_weight * getattr(args, "reconstruction_lambda", 1.0),
        "target_mse": args.target_weight,
    }


def build_loss_balancer(args) -> "LossShareBalancer | None":
    if args.loss_weight_mode != "shares":
        return None
    shares = {
        "node_mse": args.node_share,
        "edge_attr_mse": args.edge_attr_share,
        "edge_presence_bce": args.edge_presence_share,
        "target_mse": args.target_share,
    }
    return LossShareBalancer(shares, momentum=args.loss_share_momentum)


def compute_gate_loss(model, batch, output, args, balancer=None, update_balancer: bool = False) -> tuple[torch.Tensor, dict[str, float]]:
    losses: dict[str, torch.Tensor] = {}

    losses["node_mse"] = F.mse_loss(output["node_recon"], batch.x.float())

    if (
        getattr(batch, "edge_attr", None) is not None
        and batch.edge_attr.numel() > 0
        and output["edge_recon"].size(1) > 0
    ):
        edge_targets = model.select_edge_recon_targets(batch.edge_attr.float())
        losses["edge_attr_mse"] = F.mse_loss(output["edge_recon"], edge_targets)
    else:
        losses["edge_attr_mse"] = output["node_recon"].new_tensor(0.0)

    pos_logits = output["edge_logits"]
    neg_edge_index = sample_negative_edges(batch, num_neg_samples=pos_logits.numel())
    if neg_edge_index.numel() > 0:
        neg_logits = model.decode_edge_logits(output["node_embeddings"], neg_edge_index)
        link_logits = torch.cat([pos_logits, neg_logits], dim=0)
        link_labels = torch.cat(
            [torch.ones_like(pos_logits), torch.zeros_like(neg_logits)],
            dim=0,
        )
        losses["edge_presence_bce"] = F.binary_cross_entropy_with_logits(link_logits, link_labels)
    else:
        losses["edge_presence_bce"] = output["node_recon"].new_tensor(0.0)

    if getattr(batch, "y", None) is not None and output["quality_pred"] is not None:
        if update_balancer and getattr(args, "_hinge", None) is not None:
            hinge = args._hinge
            losses["target_mse"] = hinge_dockq_mse(
                output["quality_pred"], batch.y.float(), hinge["beta"], hinge["start"], hinge["normalizer"],
                use_prediction=args.dockq_range_weighting == "hinge-max")
        else:
            losses["target_mse"] = weighted_dockq_mse(
                output["quality_pred"], batch.y.float(),
                getattr(args, "dockq_bin_weights", None) if update_balancer else None)
    else:
        losses["target_mse"] = output["node_recon"].new_tensor(0.0)

    if balancer is not None:
        if update_balancer:
            balancer.observe(losses)
        weights = balancer.weights()
    else:
        weights = resolve_loss_weights(args)

    total = sum(
        (weights[name] * losses[name] for name in LOSS_TERM_NAMES),
        start=output["node_recon"].new_tensor(0.0),
    )
    metrics = {name: float(value.detach().cpu()) for name, value in losses.items()}
    metrics["loss"] = float(total.detach().cpu())
    for name in LOSS_TERM_NAMES:
        metrics[f"weight_{name}"] = weights[name]
        metrics[f"weighted_{name}"] = weights[name] * metrics[name]
    if getattr(args, "_log_objective_gradients", False):
        # Shared latent-node representation, not decoder parameter gradients.
        z = output["node_embeddings"]
        for name, objective in [("dockq", weights["target_mse"] * losses["target_mse"]),
                                ("structure", sum(weights[k] * losses[k] for k in LOSS_TERM_NAMES if k != "target_mse"))]:
            grad = torch.autograd.grad(objective, z, retain_graph=True, allow_unused=True)[0]
            metrics["gradient_" + name] = 0.0 if grad is None else float(grad.detach().norm().cpu())
    return total, metrics


def augmentation_enabled(args) -> bool:
    return bool(getattr(args, "edge_dropout", 0) or getattr(args, "node_feature_mask", 0)
                or getattr(args, "ca_dist_noise", 0))


def forward_for_training(model, batch, args):
    """Encode a corrupted copy when augmentation is on; decode and score against the clean graph."""
    if not augmentation_enabled(args):
        return model(batch)
    corrupted = augment_batch(
        batch,
        edge_dropout=args.edge_dropout,
        node_feature_mask=args.node_feature_mask,
        ca_dist_noise=args.ca_dist_noise,
        ca_dist_column=getattr(args, "_ca_dist_column", None),
    )
    node_z, graph_z = model.encode(corrupted)
    decoded = model.decode(node_z, graph_z, batch)
    return {**decoded, "node_embeddings": node_z, "graph_embeddings": graph_z}


class TrainingState(SimpleNamespace):
    """Mutable step bookkeeping shared by run_epoch and mid-epoch validation."""


# Options that may differ between the jobs of one chunked (--resume) run: they change how a job runs, not what it trains.
RESUME_JOB_OPTIONS = frozenset({
    "resume", "stop_after_epoch", "snapshot_epochs", "num_workers", "cpu_threads", "persistent_workers",
    "prefetch_factor", "worker_start_method", "config", "device", "eval_log_every", "print_config",
})
RESUME_STATE_NAME = "resume_state.pt"


def rng_state() -> dict:
    import numpy as np
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def set_rng_state(saved: dict) -> None:
    import numpy as np
    random.setstate(saved["python"])
    np.random.set_state(saved["numpy"])
    torch.set_rng_state(saved["torch"])
    if saved["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(saved["cuda"])


def trim_resumed_history(output_dir: Path, epoch: int, global_step: int) -> None:
    """Drop rows written after the saved state (a job that died part-way through an epoch), so a resumed run's
    history files read as if it had never stopped."""
    for name, keep in (("loss_history.csv", lambda row: int(row["epoch"]) <= epoch),
                       ("validation_steps.csv", lambda row: int(row["global_step"]) <= global_step)):
        path = output_dir / name
        if not path.exists():
            continue
        with path.open(newline="", encoding="ascii") as fh:
            reader = csv.DictReader(fh)
            fields, rows = reader.fieldnames, [row for row in reader if keep(row)]
        with path.open("w", newline="", encoding="ascii") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    path = output_dir / "dockq_epoch_metrics.jsonl"
    if path.exists():
        lines = [line for line in path.read_text().splitlines() if line and json.loads(line)["epoch"] <= epoch]
        path.write_text("".join(line + "\n" for line in lines))


def run_epoch(model, loader, optimizer, device, args, train: bool, balancer=None, scheduler=None,
              adversary=None, state=None, ema=None, step_callback=None, capri_head=None,
              next_heads=None) -> dict[str, float]:
    model.train(train)
    for module in (adversary, capri_head, next_heads):
        if module is not None:
            module.train(train)
    totals: dict[str, float] = {}
    num_batches = 0
    truth, predictions, targets = [], [], []
    gradient_report = {}

    for batch in loader:
        batch = batch.to(device)
        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            output = forward_for_training(model, batch, args) if train else model(batch)
            extra = next_heads(output, batch) if next_heads is not None else {}
            args._log_objective_gradients = bool(train and num_batches == 0 and getattr(args, "dockq_range_diagnostics", False))
            loss, metrics = compute_gate_loss(
                model, batch, output, args, balancer=balancer, update_balancer=train
            )
            if getattr(args, "dockq_range_diagnostics", False) and not train:
                truth.extend(batch.y.detach().cpu().view(-1).tolist())
                predictions.extend(reported_quality(output, extra, args).detach().cpu().view(-1).tolist())
                targets.extend(Path(p).stem for p in batch.hdf5_path)
            for key in list(metrics):
                if key.startswith("gradient_"):
                    gradient_report[key] = metrics.pop(key)
            if train and adversary is not None:
                labels = torch.tensor([state.target_index[Path(p).stem] for p in batch.hdf5_path],
                                      dtype=torch.long, device=device)
                coefficient = dann_coefficient(state.global_step / max(state.total_steps, 1))
                adv_ce, adv_acc = adversary_loss(adversary(output["graph_embeddings"], coefficient), labels)
                loss = loss + args.target_adversary_weight * adv_ce
                metrics["target_adversary_ce"] = float(adv_ce.detach().cpu())
                metrics["target_adversary_acc"] = adv_acc
                metrics["target_adversary_coefficient"] = coefficient
            if capri_head is not None:
                capri_logits = capri_head(output["graph_embeddings"])
                capri_labels = capri_class(batch.y.float())
                capri_ce = F.cross_entropy(capri_logits, capri_labels)
                if train:
                    loss = loss + args.capri_head_weight * capri_ce
                metrics["capri_ce"] = float(capri_ce.detach().cpu())
                metrics["capri_acc"] = float((capri_logits.argmax(dim=1) == capri_labels).float().mean().cpu())
            if train and getattr(args, "rank_loss_weight", 0):
                groups = torch.tensor([state.target_index[Path(p).stem] for p in batch.hdf5_path], device=device)
                rank_loss, n_pairs = pairwise_rank_loss(output["quality_pred"], batch.y.float(), groups,
                                                        args.dockq_hinge_start, args.rank_temperature)
                loss = loss + args.rank_loss_weight * rank_loss
                metrics["rank_loss"] = float(rank_loss.detach().cpu())
                metrics["rank_pairs"] = n_pairs
            if next_heads is not None:
                for name, value in next_heads.losses(extra, batch, args).items():
                    weight = getattr(args, NEXT_GEN_LOSS_WEIGHTS[name])
                    if train:
                        loss = loss + weight * value
                    metrics[name] = float(value.detach().cpu())
            if train and getattr(args, "selection_loss_weight", 0):
                groups = torch.tensor([state.target_index[Path(p).stem] for p in batch.hdf5_path], device=device)
                progress = state.global_step / max(state.total_steps, 1) if state is not None else 0.0
                temperature = annealed_temperature(args.selection_temperature,
                                                   args.selection_temperature_final, progress)
                value, n_groups = selection_loss(args.selection_objective, ranking_score(output, extra, args),
                                                 batch.y.float(), groups, temperature)
                loss = loss + args.selection_loss_weight * value
                metrics["selection_loss"] = float(value.detach().cpu())
                metrics["selection_groups"] = n_groups
                metrics["selection_temperature"] = temperature
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(state.parameters if state is not None else model.parameters(),
                                               args.grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                if ema is not None:
                    ema.update(model)
                if state is not None:
                    state.global_step += 1
                    if (step_callback is not None and args.val_every_steps
                            and state.global_step % args.val_every_steps == 0):
                        step_callback()
                        model.train(True)
                        for module in (adversary, capri_head, next_heads):
                            if module is not None:
                                module.train(True)

        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + value
        num_batches += 1

    result = {name: value / max(num_batches, 1) for name, value in totals.items()}
    if predictions:
        report = prediction_report(truth, predictions, targets)
        result["_dockq_report"] = report
        # Sweep checkpoints use exact graph-weighted unweighted MSE, regardless of training weights.
        result["target_mse"] = report["pooled_mse"]
    if gradient_report:
        result["_gradients"] = gradient_report
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GATE on PPI graph HDF5 files.")
    parser.add_argument("--cluster", action="store_true", help="Use the cluster default data directories.")
    parser.add_argument("--data", default=None, help="HDF5 file or directory.")
    parser.add_argument(
        "--model-list-dir",
        default=None,
        help="Optional directory containing <target>.txt files of HDF5 model keys to include.",
    )
    parser.add_argument("--target-name", default="DockQ")
    parser.add_argument(
        "--node-feature-set",
        choices=tuple(NODE_FEATURE_SET_CHOICES),
        default="all",
        help="Named node feature configuration to use when --node-features is not provided.",
    )
    parser.add_argument("--node-features", default=None, help="Comma-separated node feature names.")
    parser.add_argument("--use-rsasa-i", action="store_true", help="Append the per-decoy avg rSASA_i scalar to each node.")
    parser.add_argument("--use-drsasa", action="store_true", help="Append the per-decoy avg dRSASA scalar to each node.")
    parser.add_argument(
        "--optional-node-features-dir",
        default=None,
        help="Directory containing optional rsasa/drsasa CSV files.",
    )

    parser.add_argument("--exclude_random_negatives", action="store_true", help="Prevent random negative models from being used in training.")
    parser.add_argument("--edge-features", default=None, help="Comma-separated edge feature names.")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--worker-start-method",
        choices=("auto", "default", "spawn", "fork", "forkserver"),
        default="auto",
        help="DataLoader worker start method. On cluster runs, auto uses spawn to avoid HDF5/fork hangs.",
    )
    parser.add_argument(
        "--persistent-workers",
        action="store_true",
        help="Keep DataLoader workers alive across epochs when num_workers > 0.",
    )
    parser.add_argument(
        "--prefetch-factor",
        type=int,
        default=2,
        help="PyTorch DataLoader prefetch factor when num_workers > 0.",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument(
        "--lr-schedule",
        choices=("constant", "cosine"),
        default="constant",
        help="'cosine' applies linear warmup then cosine decay to --lr-final-fraction of --lr.",
    )
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--lr-final-fraction", type=float, default=0.03)
    parser.add_argument("--lr-schedule-epochs", type=int, default=None,
        help="Length of the cosine schedule in epochs (default --epochs). Larger than --epochs trains "
             "only the first part of a longer schedule, e.g. the first 20 epochs of a 50-epoch decay.")
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--gat-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--residual-connections",
        "--residual_connections",
        action="store_true",
        help="Use four GAT layers with residual connections instead of the original two-layer encoder.",
    )
    parser.add_argument("--test-fraction", type=float, default=0.2, help="Fraction of target files reserved for test.")
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.1,
        help="Fraction of the remaining non-test target files reserved for validation.",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument(
        "--split-manifest",
        default=None,
        help="Optional JSON split manifest. If it exists, reuse that exact train/val/test target split.",
    )
    parser.add_argument(
        "--prepare-splits-only",
        action="store_true",
        help=(
            "Write the split manifest and exit without training. Run this once before dispatching "
            "seed replicates so they share one split instead of racing to create their own."
        ),
    )
    parser.add_argument(
        "--edge-recon-features",
        default=None,
        help=(
            "Comma-separated subset of --edge-features that the decoder is trained to reconstruct. "
            "Defaults to all of them. Features left out are still encoder inputs (they inform "
            "attention) but are not regression targets -- use this for voronoi_contact_area, whose "
            "raw-scale reconstruction otherwise takes over the loss."
        ),
    )
    parser.add_argument(
        "--edge-feature-transforms",
        default=None,
        help=(
            "Comma-separated NAME=TRANSFORM pairs applied to edge features on load, "
            "e.g. 'voronoi_contact_area=log1p'. Supported transforms: none, log1p."
        ),
    )
    parser.add_argument(
        "--standardize-edge-features",
        default=None,
        help=(
            "Comma-separated edge features to z-score after their transform, using statistics "
            "computed from the training split only. Leave features whose reconstruction metrics "
            "are reported in physical units (ca_dist) out of this list."
        ),
    )
    parser.add_argument(
        "--edge-stats-seed",
        type=int,
        default=None,
        help=(
            "Seed for sampling graphs when estimating edge-feature statistics. Defaults to --seed. "
            "Fix it across seed replicates so every run normalises inputs identically."
        ),
    )
    parser.add_argument(
        "--edge-stats-max-graphs",
        type=int,
        default=200,
        help="Number of training graphs sampled when estimating edge-feature statistics.",
    )
    parser.add_argument(
        "--loss-weight-mode",
        choices=("fixed", "shares"),
        default="fixed",
        help=(
            "'fixed' multiplies each raw loss term by its --*-weight. "
            "'shares' instead normalises every term by a running estimate of its own "
            "magnitude and then applies --*-share, so each term contributes that "
            "fraction of the total loss regardless of its natural scale."
        ),
    )
    parser.add_argument("--node-weight", type=float, default=1.0)
    parser.add_argument("--edge-attr-weight", type=float, default=1.0)
    parser.add_argument("--edge-presence-weight", type=float, default=0.1)
    parser.add_argument("--target-weight", type=float, default=1.0)
    parser.add_argument("--node-share", type=float, default=0.15)
    parser.add_argument("--edge-attr-share", type=float, default=0.15)
    parser.add_argument("--edge-presence-share", type=float, default=0.10)
    parser.add_argument("--target-share", type=float, default=0.60)
    parser.add_argument(
        "--loss-share-momentum",
        type=float,
        default=0.99,
        help="EMA momentum for the per-term magnitude estimates used by --loss-weight-mode shares.",
    )
    parser.add_argument(
        "--checkpoint-metric",
        choices=LOSS_METRIC_NAMES,
        default="loss",
        help=(
            "Validation metric used to pick the saved checkpoint. The default total 'loss' is "
            "dominated by edge-attribute reconstruction; use 'target_mse' to keep the epoch that "
            "actually predicts DockQ best."
        ),
    )
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-edge-threshold", type=float, default=0.5)
    parser.add_argument("--eval-negative-ratio", type=float, default=1.0)
    parser.add_argument("--eval-log-every", type=int, default=1000)
    parser.add_argument("--strict-hdf5", action="store_true", help="Fail instead of skipping unreadable HDF5 files.")
    parser.add_argument("--architecture", choices=("gat", "egnn"), default="gat")
    parser.add_argument("--pooling", choices=("all", "interface", "combined"), default="all")
    parser.add_argument("--use-esm", action="store_true")
    parser.add_argument("--esm-sidecar-dir", default=None)
    parser.add_argument("--esm-projection-dim", type=int, default=64)
    parser.add_argument("--esm-scale", type=float, default=1.0,
        help="Multiply the projected ESM block by this factor before concatenating it with the "
             "structural node features. Values below 1 reduce how much the encoder input is sequence.")
    parser.add_argument("--esm-dropout", type=float, default=0.0,
        help="Dropout applied to the projected ESM block only, leaving structural features untouched.")
    parser.add_argument("--esm-gate", action="store_true",
        help="Make the ESM scale a learnable scalar initialised at --esm-scale.")
    parser.add_argument("--validation-only-during-training", action="store_true",
                        help="Keep the test set sealed until the best validation checkpoint is chosen.")
    parser.add_argument("--no-test-evaluation", action="store_true",
                        help="Diagnostic tuning: evaluate validation only, including after training; export validation predictions.")
    parser.add_argument("--snapshot-epochs", default="",
                        help="Comma-separated epochs (before the last) after which the best checkpoint so far is "
                             "evaluated on validation and test into <output-dir>/epochNN/; training then continues.")
    parser.add_argument("--stop-after-epoch", type=int, default=0,
                        help="Chunked training: end this job after the given epoch. The best checkpoint so far is "
                             "then evaluated on validation and test into <output-dir>/epochNN/ (as --snapshot-epochs), "
                             "and the final evaluation runs only when this equals --epochs. Continue with --resume. "
                             "0 = train to --epochs.")
    parser.add_argument("--resume", action="store_true",
                        help="Continue the run in --output-dir from its resume_state.pt (written at every epoch end). "
                             "Training options must match the original run; job-level options (workers, threads, "
                             "--stop-after-epoch, --snapshot-epochs) may differ. The cosine schedule keeps its "
                             "original length (--epochs), so a run cannot be extended past it.")
    parser.add_argument("--dockq-weight-exponent", type=float, default=.5)
    parser.add_argument("--initialize-checkpoint", default=None)
    parser.add_argument("--evaluation-only", action="store_true")
    parser.add_argument("--export-training-predictions", action="store_true")
    parser.add_argument("--cpu-threads", type=int, default=None)
    parser.add_argument("--reconstruction-lambda", type=float, default=1.0)
    parser.add_argument("--dockq-range-weighting", choices=("none", "inverse-sqrt", "hinge", "hinge-max"), default="none",
        help="Training-only DockQ label weighting. 'hinge': weight 1 below --dockq-hinge-start, rising linearly to "
             "--dockq-hinge-beta at DockQ 1, normalized to mean 1 over training labels. 'hinge-max': the same weight "
             "evaluated at max(true, predicted) so confident false highs are penalized as well.")
    parser.add_argument("--dockq-hinge-beta", type=float, default=5.0)
    parser.add_argument("--dockq-hinge-start", type=float, default=0.23,
        help="CAPRI 'acceptable' threshold; also the minimum DockQ of a pair for --rank-loss-weight.")
    parser.add_argument("--dockq-weight-cap", type=float, default=3.0,
                        help="Maximum ratio between largest and smallest training bin weights")
    parser.add_argument("--dockq-range-diagnostics", action="store_true",
                        help="Export per-epoch range metrics; select checkpoints by exact graph-average MSE")
    nxt = parser.add_argument_group("next-generation experiments (gate_run/NEXT_MODEL_PROPOSAL.md)")
    nxt.add_argument("--geometry-sidecar-dir", default=None,
        help="Directory of per-target sidecars from gate_run/next_gen/build_geometry_sidecars.py (C-alpha "
             "positions, packing descriptors, per-residue deviation from native, per-edge native contacts).")
    nxt.add_argument("--use-packing", action="store_true",
        help="Append the sidecar's packing descriptors to the node features (experiment 3).")
    nxt.add_argument("--relabel-from-sidecar", action="store_true",
        help="Take DockQ from the sidecar's own Fnat/iRMSD/LRMSD instead of the graph's stored label, for "
             "the targets whose stored label contradicts its geometry (geometry_features."
             "BROKEN_DOCKQ_LABEL_TARGETS; see gate_run/NEXT_GEN.md). Needs --geometry-sidecar-dir.")
    nxt.add_argument("--relabel-targets", nargs="*", default=None, metavar="TARGET",
        help="Override which targets --relabel-from-sidecar applies to. 'all' relabels every target, which "
             "also replaces labels that are already right; name targets to relabel just those.")
    nxt.add_argument("--top-heavy-fraction", type=float, default=0.0,
        help="Share of every grouped chunk reserved for the target's own top decile (experiment 1). "
             "Needs --targets-per-batch.")
    nxt.add_argument("--top-heavy-quantile", type=float, default=0.9)
    nxt.add_argument("--top-heavy-warmup-epochs", type=int, default=2,
        help="Epochs over which the reserved share ramps up from uniform sampling.")
    nxt.add_argument("--selection-loss-weight", type=float, default=0.0,
        help="Weight of the top-weighted selection objective (experiment 2).")
    nxt.add_argument("--selection-objective", choices=("expected_utility", "lambda", "lambda_exp"),
                     default="expected_utility",
        help="'expected_utility': negative expected DockQ under softmax(score/T), which becomes top-1 as T "
             "falls. 'lambda': LambdaLoss with a linear gain; 'lambda_exp': the published 2**q gain.")
    nxt.add_argument("--selection-temperature", type=float, default=0.1)
    nxt.add_argument("--selection-temperature-final", type=float, default=0.02,
        help="The temperature is annealed geometrically to this value over training.")
    nxt.add_argument("--selection-head", action="store_true",
        help="Train a second scalar head with the selection objective and rank with it, leaving the "
             "regression head to keep its calibration (experiment 2).")
    nxt.add_argument("--decomposed-weight", type=float, default=0.0,
        help="Weight of the dense DockQ-component losses: per-contact native state, per-residue deviation "
             "and ligand RMSD (experiment 4). Needs --geometry-sidecar-dir.")
    nxt.add_argument("--composed-dockq-weight", type=float, default=0.0,
        help="Weight of the MSE between the analytically composed DockQ and the label.")
    nxt.add_argument("--use-composed-dockq", action="store_true",
        help="Report and rank with the composed DockQ instead of the regression head's scalar.")
    nxt.add_argument("--correction-weight", type=float, default=0.0,
        help="Weight of the correction-field loss: the equivariant encoder's displacement against the true "
             "shift toward the native pose (experiment 5). Needs --architecture egnn and the sidecars.")
    nxt.add_argument("--correction-score-weight", type=float, default=0.0,
        help="Weight of the MSE between the DockQ read off the correction field's invariants and the label.")
    nxt.add_argument("--score-from-correction", action="store_true",
        help="Report and rank with the score derived from the correction field.")
    anti = parser.add_argument_group("anti-memorization (DockQ generalization)")
    anti.add_argument("--val-every-steps", type=int, default=0,
        help="Also validate (and checkpoint if better) every N optimizer steps, not only at epoch ends.")
    anti.add_argument("--dockq-head-mode", choices=("joint", "detached"), default="joint",
        help="'detached' stops DockQ gradients at the node embeddings: only reconstruction trains the encoder.")
    anti.add_argument("--target-adversary-weight", type=float, default=0.0,
        help="Weight of a training-target classifier behind gradient reversal on the graph embedding (0 = off).")
    anti.add_argument("--edge-dropout", type=float, default=0.0,
        help="Training-only probability of dropping each contact from the encoder input.")
    anti.add_argument("--node-feature-mask", type=float, default=0.0,
        help="Training-only fraction of nodes whose input feature row is zeroed.")
    anti.add_argument("--ca-dist-noise", type=float, default=0.0,
        help="Training-only Gaussian noise SD (Angstrom) added to the ca_dist encoder input.")
    anti.add_argument("--decoys-per-target", type=int, default=0,
        help="Target-balanced epochs: draw this many training decoys per target each epoch (0 = all, shuffled).")
    anti.add_argument("--ema-decay", type=float, default=0.0,
        help="Validate and checkpoint an exponential moving average of the weights with this decay (0 = off).")
    dockq = parser.add_argument_group("high-DockQ objectives")
    dockq.add_argument("--capri-head-weight", type=float, default=0.0,
        help="Weight of an auxiliary CAPRI-class head (softmax over incorrect/acceptable/medium/high, cross-entropy) "
             "on the graph embedding, trained alongside the DockQ MSE (0 = off).")
    dockq.add_argument("--rank-loss-weight", type=float, default=0.0,
        help="Weight of a within-target pairwise ranking loss on the DockQ prediction (0 = off); needs "
             "--targets-per-batch so batches contain several decoys per target.")
    dockq.add_argument("--rank-temperature", type=float, default=0.1,
        help="DockQ-difference scale of the ranking logistic: predicted gaps of this size count as confident.")
    dockq.add_argument("--targets-per-batch", type=int, default=0,
        help="Build each training batch from this many targets (batch-size / this decoys each); 0 = plain shuffle.")
    args = parse_args_with_config(parser)   # --config file.toml: config values, overridden by CLI flags
    if not all(math.isfinite(v) and v >= 0 for v in (args.capri_head_weight, args.rank_loss_weight)):
        parser.error("capri-head-weight and rank-loss-weight must be finite and nonnegative")
    if args.rank_loss_weight and not args.targets_per_batch:
        parser.error("rank-loss-weight requires --targets-per-batch")
    if args.targets_per_batch and (args.targets_per_batch < 1 or args.batch_size % args.targets_per_batch
                                   or args.batch_size // args.targets_per_batch < 2):
        parser.error("targets-per-batch must divide batch-size with at least 2 decoys per target")
    if args.capri_head_weight and args.ema_decay:
        parser.error("capri-head-weight with ema-decay is unsupported: EMA averages only the GATE model")
    if args.targets_per_batch and args.decoys_per_target:
        parser.error("targets-per-batch and decoys-per-target are separate samplers; use one")
    if args.rank_temperature <= 0 or not 0 <= args.dockq_hinge_start < 1 or args.dockq_hinge_beta < 1:
        parser.error("rank-temperature must be positive, dockq-hinge-start in [0, 1), dockq-hinge-beta >= 1")
    if args.val_every_steps < 0 or args.decoys_per_target < 0:
        parser.error("val-every-steps and decoys-per-target must be nonnegative")
    try:
        snapshot_epochs = parse_snapshot_epochs(args.snapshot_epochs)
    except ValueError:
        parser.error("snapshot-epochs must be a comma-separated list of epoch numbers")
    if any(not 1 <= e < args.epochs for e in snapshot_epochs):
        parser.error("snapshot-epochs must lie between 1 and epochs - 1 (the last epoch is always evaluated)")
    if args.stop_after_epoch and not 1 <= args.stop_after_epoch <= args.epochs:
        parser.error("stop-after-epoch must lie between 1 and epochs")
    if args.resume and (args.initialize_checkpoint or args.evaluation_only or args.prepare_splits_only):
        parser.error("resume continues a from-scratch training run")
    if not math.isfinite(args.target_adversary_weight) or args.target_adversary_weight < 0:
        parser.error("target-adversary-weight must be finite and nonnegative")
    if not (0 <= args.edge_dropout < 1 and 0 <= args.node_feature_mask < 1 and args.ca_dist_noise >= 0):
        parser.error("edge-dropout/node-feature-mask must be in [0, 1); ca-dist-noise must be nonnegative")
    if not (args.ema_decay == 0 or 0 < args.ema_decay < 1):
        parser.error("ema-decay must be 0 (off) or in (0, 1)")
    # Step validation is measurement only and works with either loss-weight mode; the
    # training interventions were built and tested against the fixed-weight objective.
    anti_memorization_requested = (args.dockq_head_mode != "joint" or args.target_adversary_weight
        or augmentation_enabled(args) or args.decoys_per_target or args.ema_decay
        or args.capri_head_weight or args.rank_loss_weight or args.targets_per_batch)
    next_gen_weights = (args.decomposed_weight, args.composed_dockq_weight, args.correction_weight,
                        args.correction_score_weight, args.selection_loss_weight, args.top_heavy_fraction)
    if not all(math.isfinite(v) and v >= 0 for v in next_gen_weights):
        parser.error("the next-generation weights must be finite and nonnegative")
    needs_sidecars = bool(args.use_packing or args.decomposed_weight or args.composed_dockq_weight
                          or args.use_composed_dockq or args.correction_weight or args.correction_score_weight
                          or args.score_from_correction or args.relabel_from_sidecar)
    if args.relabel_targets is not None and not args.relabel_from_sidecar:
        parser.error("--relabel-targets needs --relabel-from-sidecar")
    if needs_sidecars and not args.geometry_sidecar_dir:
        parser.error("these options need --geometry-sidecar-dir (gate_run/next_gen/build_geometry_sidecars.py)")
    if (args.correction_weight or args.correction_score_weight or args.score_from_correction) \
            and args.architecture != "egnn":
        parser.error("the correction field needs --architecture egnn")
    if args.score_from_correction and not args.correction_score_weight:
        parser.error("--score-from-correction needs --correction-score-weight to train that head")
    if args.use_composed_dockq and not (args.decomposed_weight and args.composed_dockq_weight):
        parser.error("--use-composed-dockq needs --decomposed-weight and --composed-dockq-weight")
    if args.top_heavy_fraction and not args.targets_per_batch:
        parser.error("--top-heavy-fraction needs --targets-per-batch")
    if not 0 <= args.top_heavy_fraction <= 1 or not 0 < args.top_heavy_quantile < 1:
        parser.error("top-heavy-fraction must be in [0, 1] and top-heavy-quantile in (0, 1)")
    if args.selection_loss_weight and not args.targets_per_batch:
        parser.error("--selection-loss-weight needs --targets-per-batch so a batch holds decoys of one target")
    if min(args.selection_temperature, args.selection_temperature_final) <= 0:
        parser.error("the selection temperatures must be positive")
    if args.selection_head and not args.selection_loss_weight:
        parser.error("--selection-head needs --selection-loss-weight to train it")
    next_gen_requested = bool(needs_sidecars or args.selection_loss_weight or args.top_heavy_fraction)
    if anti_memorization_requested and args.architecture != "gat" and not next_gen_requested:
        parser.error("anti-memorization and high-DockQ options are implemented for the GAT architecture only")
    if anti_memorization_requested and (args.loss_weight_mode != "fixed" or args.checkpoint_metric != "target_mse"):
        parser.error("anti-memorization and high-DockQ options require fixed loss weights and --checkpoint-metric target_mse")
    if args.val_every_steps and args.checkpoint_metric != "target_mse":
        parser.error("val-every-steps requires --checkpoint-metric target_mse")
    if (anti_memorization_requested or args.val_every_steps) and (args.initialize_checkpoint or args.evaluation_only):
        parser.error("anti-memorization options are for from-scratch training")
    if args.lr_schedule_epochs is not None and (args.lr_schedule_epochs < 1 or args.lr_schedule != "cosine"):
        parser.error("lr-schedule-epochs must be positive and requires --lr-schedule cosine")
    if not math.isfinite(args.reconstruction_lambda) or args.reconstruction_lambda < 0:
        parser.error("reconstruction-lambda must be finite and nonnegative")
    if args.loss_weight_mode != "fixed" and (args.reconstruction_lambda != 1 or args.dockq_range_weighting != "none"):
        parser.error("DockQ objective sweeps require fixed loss weights")
    if args.dockq_range_weighting != "none" and not args.dockq_range_diagnostics:
        parser.error("Range weighting requires --dockq-range-diagnostics")
    if args.dockq_range_diagnostics and args.target_name != "DockQ":
        parser.error("Range diagnostics require target-name DockQ")

    if args.evaluation_only and not args.initialize_checkpoint:
        parser.error("evaluation-only requires initialize-checkpoint")
    if (args.evaluation_only or args.initialize_checkpoint) and not (args.no_test_evaluation and args.dockq_range_diagnostics):
        parser.error("Checkpoint follow-ups require no-test-evaluation and dockq-range-diagnostics")
    if not math.isfinite(args.dockq_weight_exponent) or not 0 <= args.dockq_weight_exponent <= 1:
        parser.error("dockq-weight-exponent must be in [0, 1]")
    if args.no_test_evaluation:
        args.validation_only_during_training = True
    if args.cpu_threads is not None:
        if args.cpu_threads < 1:
            parser.error("cpu-threads must be positive")
        torch.set_num_threads(args.cpu_threads)
        torch.set_num_interop_threads(1)
        print(f"CPU execution: main PyTorch threads={torch.get_num_threads()}, interop={torch.get_num_interop_threads()}, loader workers={args.num_workers}; persistent workers={args.persistent_workers}", flush=True)
    apply_cluster_path_defaults(args)
    # Options as given (before the run adds derived attributes), for the --resume consistency check.
    resume_options = {k: v for k, v in vars(args).items() if not k.startswith("_") and k not in RESUME_JOB_OPTIONS}

    if not 0.0 <= args.test_fraction < 1.0:
        raise ValueError("--test-fraction must be in [0, 1).")
    if not 0.0 <= args.val_fraction < 1.0:
        raise ValueError("--val-fraction must be in [0, 1).")

    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    node_features = resolve_node_features(args)
    edge_features = parse_feature_list(args.edge_features, DEFAULT_EDGE_FEATURES)
    worker_start_method = resolve_worker_start_method(args)

    print("Indexing dataset...")

    edge_feature_transforms = parse_feature_transforms(args.edge_feature_transforms)
    dataset = ProteinGraphHDF5Dataset(
        args.data,
        node_features=node_features,
        edge_features=edge_features,
        target_name=args.target_name,
        require_target=True,
        max_samples=args.max_samples,
        skip_invalid_files=not args.strict_hdf5,
        optional_node_features_dir=args.optional_node_features_dir,
        model_list_dir=args.model_list_dir,
        edge_feature_transforms=edge_feature_transforms,
        use_esm=args.use_esm, require_pos=False,
        esm_sidecar_dir=args.esm_sidecar_dir,
        exclude_models=args.exclude_random_negatives,
        geometry_sidecar_dir=args.geometry_sidecar_dir,
        use_packing=args.use_packing,
        use_native_reference=bool(args.decomposed_weight or args.composed_dockq_weight
                                  or args.correction_weight or args.correction_score_weight),
        relabel_from_sidecar=args.relabel_from_sidecar,
        **resolve_relabel_targets(args),
    )
    print("Dataset indexed.")
    first_graph = dataset[0]

    edge_feature_slices = dataset.edge_feature_slices()
    edge_recon_features = resolve_edge_recon_features(args, edge_features)
    recon_columns = edge_recon_column_indices(edge_feature_slices, edge_recon_features)

    model = build_graph_model(
        architecture=args.architecture, pooling=args.pooling,
        esm_dim=first_graph.esm.size(1) if args.use_esm else 0,
        esm_projection_dim=args.esm_projection_dim,
        esm_scale=args.esm_scale,
        esm_dropout=args.esm_dropout,
        esm_gate=args.esm_gate,
        in_node_feats=first_graph.x.size(1),
        in_edge_feats=first_graph.edge_attr.size(1),
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        gat_heads=args.gat_heads,
        dropout=args.dropout,
        residual_connections=args.residual_connections,
        predict_target=True,
        out_edge_feats=len(recon_columns),
    ).to(device)
    if args.dockq_head_mode == "detached":
        model.detach_quality_input = True
    if args.ca_dist_noise > 0:
        if "ca_dist" not in edge_feature_slices:
            raise ValueError("--ca-dist-noise requires ca_dist among --edge-features")
        if "ca_dist" in (args.standardize_edge_features or "").split(","):
            raise ValueError("--ca-dist-noise is in Angstrom; ca_dist must not be standardized")
        args._ca_dist_column = edge_feature_slices["ca_dist"].start
    if edge_recon_features != edge_features:
        model.set_edge_recon_index(recon_columns)
        skipped = [name for name in edge_features if name not in edge_recon_features]
        print(f"Edge features reconstructed: {edge_recon_features} (input-only: {tuple(skipped)})")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    resume_state_path = output_dir / RESUME_STATE_NAME
    resumed = None
    if args.resume:
        if not resume_state_path.exists():
            raise FileNotFoundError(f"--resume: no {RESUME_STATE_NAME} in {output_dir}")
        resumed = torch.load(resume_state_path, map_location="cpu", weights_only=False)
        changed = {k: (resumed["options"].get(k), v) for k, v in resume_options.items() if resumed["options"].get(k) != v}
        changed.update({k: (v, None) for k, v in resumed["options"].items() if k not in resume_options})
        if changed:
            raise ValueError(f"--resume: training options differ from the original run: {changed}")
        last = args.stop_after_epoch or args.epochs
        if resumed["epoch"] >= last:
            raise ValueError(f"--resume: the run has already completed epoch {resumed['epoch']} (asked to stop after {last})")
        config_path = output_dir / f"run_config_resume_epoch{resumed['epoch']:02d}.toml"
        config_path.write_text(render_config(args, parser))
        print(f"Resuming after epoch {resumed['epoch']} (global step {resumed['global_step']}); job configuration "
              f"written to {config_path}", flush=True)
    else:
        if resume_state_path.exists():
            raise FileExistsError(f"{output_dir} holds a resumable run ({RESUME_STATE_NAME}); pass --resume or use a new "
                                  "--output-dir")
        print(f"Run configuration written to {write_run_config(args, parser, output_dir)}", flush=True)
    checkpoint_path = output_dir / "gate_model.pt"
    history_path = output_dir / "loss_history.csv"
    test_predictions_path = output_dir / "test_predictions.csv"
    reconstruction_summary_path = output_dir / "reconstruction_summary.csv"
    reconstruction_by_target_path = output_dir / "reconstruction_by_target.csv"
    split_manifest_path = Path(args.split_manifest) if args.split_manifest else output_dir / "target_splits.json"
    split_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if args.split_manifest and split_manifest_path.exists():
        split_indices, split_paths = load_target_split_manifest(split_manifest_path, dataset.samples)
        split_manifest_status = "loaded"
    else:
        split_indices, split_paths = split_dataset_by_target(
            dataset.samples,
            test_fraction=args.test_fraction,
            val_fraction=args.val_fraction,
            seed=args.seed,
        )
        save_target_split_manifest(split_manifest_path, split_paths, split_indices, dataset.samples, args)
        split_manifest_status = "saved"

    if args.prepare_splits_only:
        counts = {name: len(paths) for name, paths in split_paths.items()}
        print(
            f"Split manifest {split_manifest_status}: {split_manifest_path}\n"
            f"Targets: train={counts['train']}, val={counts['val']}, test={counts['test']}\n"
            f"Samples: train={len(split_indices['train'])}, val={len(split_indices['val'])}, "
            f"test={len(split_indices['test'])}\n"
            "Exiting before training (--prepare-splits-only)."
        )
        return

    standardize_features = tuple(
        item.strip() for item in (args.standardize_edge_features or "").split(",") if item.strip()
    )
    unknown_standardize = [name for name in standardize_features if name not in edge_features]
    if unknown_standardize:
        raise ValueError(
            f"--standardize-edge-features contains feature(s) not in --edge-features: {unknown_standardize}"
        )
    edge_feature_stats: dict[str, tuple[float, float]] = {}
    if standardize_features:
        print(f"Estimating edge-feature statistics from the training split ({len(split_paths['train'])} targets)...")
        edge_feature_stats = compute_edge_feature_stats(
            split_paths["train"],
            standardize_features,
            edge_feature_transforms,
            max_graphs=args.edge_stats_max_graphs,
            model_list_dir=args.model_list_dir,
            seed=args.seed if args.edge_stats_seed is None else args.edge_stats_seed,
        )
        absent_stats = set(standardize_features) - set(edge_feature_stats)
        if absent_stats:
            raise ValueError(f"No valid training observations to standardize: {sorted(absent_stats)}")
        # Applied in place: the single dataset object is shared by all three
        # Subsets, and the dataloaders below have not been built yet.
        dataset.edge_feature_stats = edge_feature_stats
        for name, (mean, std) in sorted(edge_feature_stats.items()):
            transform = edge_feature_transforms.get(name, "none")
            print(f"  {name}: transform={transform} mean={mean:.4f} std={std:.4f}")

    train_dataset = torch.utils.data.Subset(dataset, split_indices["train"])
    val_dataset = torch.utils.data.Subset(dataset, split_indices["val"])
    test_dataset = torch.utils.data.Subset(dataset, split_indices["test"])

    print(
        "Building dataloaders with "
        f"num_workers={args.num_workers}, worker_start_method={worker_start_method}, "
        f"pin_memory={'yes' if device.type == 'cuda' else 'no'}..."
    )
    train_groups: dict[Path, list[int]] = {}
    for position, index in enumerate(split_indices["train"]):
        train_groups.setdefault(dataset.samples[index].path, []).append(position)
    if args.targets_per_batch:
        kwargs = make_dataloader_kwargs(args, device, shuffle=False)
        kwargs.pop("batch_size"); kwargs.pop("shuffle")
        ordered_groups = [train_groups[path] for path in sorted(train_groups)]
        if args.top_heavy_fraction:
            # One read of the training labels, per target, in the sampler's own group order.
            group_labels = [read_training_labels(dataset, [split_indices["train"][p] for p in group])
                            for group in ordered_groups]
            batch_sampler = TopHeavyGroupedBatchSampler(
                ordered_groups, group_labels, args.batch_size, args.targets_per_batch, seed=args.seed,
                top_fraction=args.top_heavy_fraction, top_quantile=args.top_heavy_quantile,
                warmup_epochs=args.top_heavy_warmup_epochs)
            reserved = int(round(args.top_heavy_fraction * (args.batch_size // args.targets_per_batch)))
            print(f"Top-heavy sampling: {reserved} of every {args.batch_size // args.targets_per_batch} chunk "
                  f"slots drawn from each target's top {100 * (1 - args.top_heavy_quantile):.0f}% by DockQ, "
                  f"ramped over {args.top_heavy_warmup_epochs} epochs")
        else:
            batch_sampler = GroupedTargetBatchSampler(ordered_groups, args.batch_size, args.targets_per_batch,
                                                      seed=args.seed)
        train_loader = DataLoader(train_dataset, batch_sampler=batch_sampler, **kwargs)
        print(f"Grouped batches: {args.targets_per_batch} targets x {args.batch_size // args.targets_per_batch} "
              f"decoys; {len(batch_sampler)} batches per epoch")
    elif args.decoys_per_target:
        groups = train_groups
        train_sampler = TargetBalancedSampler([groups[path] for path in sorted(groups)],
                                              args.decoys_per_target, seed=args.seed)
        train_loader = DataLoader(train_dataset, sampler=train_sampler,
                                  **make_dataloader_kwargs(args, device, shuffle=False))
        print(f"Target-balanced epochs: {args.decoys_per_target} decoys/target x {len(groups)} targets "
              f"= {len(train_sampler)} graphs per epoch")
    else:
        train_loader = DataLoader(train_dataset, **make_dataloader_kwargs(args, device, shuffle=True))
    val_loader = DataLoader(val_dataset, **make_dataloader_kwargs(args, device, shuffle=False))
    test_loader = DataLoader(test_dataset, **make_dataloader_kwargs(args, device, shuffle=False))
    print("Dataloaders ready.")

    if args.dockq_range_diagnostics:
        training_labels = read_training_labels(dataset, split_indices["train"])
        profile = fit_range_weights(training_labels, args.dockq_weight_cap, args.dockq_weight_exponent)
        args.dockq_bin_weights = profile["weights"] if args.dockq_range_weighting == "inverse-sqrt" else None
        args._hinge = None
        if args.dockq_range_weighting in ("hinge", "hinge-max"):
            args._hinge = fit_hinge_normalizer(training_labels, args.dockq_hinge_beta, args.dockq_hinge_start)
            profile["hinge"] = {**args._hinge, "mode": args.dockq_range_weighting}
            print(f"DockQ hinge weighting ({args.dockq_range_weighting}): beta={args.dockq_hinge_beta:g} from "
                  f"DockQ {args.dockq_hinge_start:g}, normalizer {args._hinge['normalizer']:.4f}", flush=True)
        (output_dir / "dockq_training_distribution.json").write_text(json.dumps(profile, indent=2) + "\n")
        print(f"DockQ training bins: {profile['counts']}; active weights: {args.dockq_bin_weights}", flush=True)
        if resumed is None:
            (output_dir / "dockq_epoch_metrics.jsonl").write_text("")

    initial_checkpoint = None
    if args.initialize_checkpoint:
        initial_checkpoint = torch.load(args.initialize_checkpoint, map_location=device)
        for key, expected in [("node_features", dataset.node_features), ("edge_features", dataset.edge_features),
                              ("edge_feature_transforms", edge_feature_transforms), ("edge_feature_stats", edge_feature_stats)]:
            if initial_checkpoint[key] != expected:
                raise ValueError(f"Initialization checkpoint differs in {key}")
        for split_name, paths in split_paths.items():
            if {Path(p).stem for p in initial_checkpoint['target_splits'][split_name]} != {p.stem for p in paths}:
                raise ValueError(f"Initialization target split differs: {split_name}")
        model.load_state_dict(initial_checkpoint["model_state_dict"], strict=True)

    capri_head = None

    def export_diagnostic_predictions(eval_model=None, eval_capri_head=None, out_dir=None):
        if eval_model is None:
            eval_model, eval_capri_head = model, capri_head
        if out_dir is None:
            out_dir = output_dir
        report = {}
        loaders = {"validation": val_loader}
        if args.export_training_predictions or args.evaluation_only:
            loaders["training"] = DataLoader(train_dataset, **make_dataloader_kwargs(args, device, shuffle=False))
        for split_name, loader in loaders.items():
            rows = collect_prediction_rows(eval_model, loader, device, args,
                node_feature_set=args.node_feature_set, node_features=dataset.node_features,
                capri_head=eval_capri_head, next_heads=next_heads)
            save_prediction_rows(out_dir / f"{split_name}_predictions.csv", rows)
            if args.dockq_range_diagnostics:
                report[split_name] = prediction_report([r['true_target'] for r in rows],
                    [r['predicted_target'] for r in rows], [r['target_id'] for r in rows])
                if split_name == 'training':
                    coverage = {}
                    for row, bin_id in zip(rows, bin_indices([r['true_target'] for r in rows])):
                        target = row['target_id']
                        if target not in coverage:
                            coverage[target] = dict(target=target, n=0, **{f'bin_{i}_count': 0 for i in range(5)})
                        coverage[target]['n'] += 1
                        coverage[target][f'bin_{bin_id}_count'] += 1
                    write_csv(out_dir / 'training_target_coverage.csv', list(coverage.values()))
        (out_dir / "prediction_metrics.json").write_text(json.dumps(report, indent=2) + "\n")

    def export_test_predictions(eval_model, eval_capri_head, out_dir, checkpoint) -> None:
        """Test predictions (and test metrics in prediction_metrics.json) for the checkpoint chosen on validation."""
        test_prediction_rows = collect_prediction_rows(
            eval_model,
            test_loader,
            device,
            args,
            node_feature_set=args.node_feature_set,
            node_features=dataset.node_features,
            capri_head=eval_capri_head,
            next_heads=next_heads,
        )
        save_prediction_rows(out_dir / "test_predictions.csv", test_prediction_rows)
        if args.dockq_range_diagnostics:
            metrics_path = out_dir / "prediction_metrics.json"
            report = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
            report["test"] = prediction_report([r["true_target"] for r in test_prediction_rows],
                                               [r["predicted_target"] for r in test_prediction_rows],
                                               [r["target_id"] for r in test_prediction_rows])
            report["selected_checkpoint"] = dict(best_epoch=checkpoint["best_epoch"], best_step=checkpoint.get("best_step"),
                                                 validation_target_mse=checkpoint["best_metric_value"])
            metrics_path.write_text(json.dumps(report, indent=2) + "\n")
            print(f"Test DockQ MSE at the selected checkpoint (epoch {checkpoint['best_epoch']}): "
                  f"{report['test']['pooled_mse']:.5f}", flush=True)

    if args.evaluation_only:
        export_diagnostic_predictions()
        print("Evaluation-only complete; training/validation predictions exported; no optimizer or test evaluation.")
        return

    adversary = None
    target_index = {path.stem: i for i, path in enumerate(sorted(split_paths["train"]))}
    if args.target_adversary_weight > 0:
        adversary = TargetAdversary(args.latent_dim, args.hidden_dim, len(target_index), args.dropout).to(device)
        print(f"Target adversary: {len(target_index)} training targets (chance accuracy "
              f"{1 / len(target_index):.4f}), weight {args.target_adversary_weight:g}, DANN ramp")
    if args.capri_head_weight > 0:
        capri_head = CapriHead(args.latent_dim, args.hidden_dim, args.dropout).to(device)
        print(f"CAPRI head: 4 classes (edges 0.23/0.49/0.80), cross-entropy weight {args.capri_head_weight:g}")
    if args.rank_loss_weight > 0:
        print(f"Within-target ranking loss: weight {args.rank_loss_weight:g}, pairs with max DockQ >= "
              f"{args.dockq_hinge_start:g}, temperature {args.rank_temperature:g}")
    next_heads = NextGenHeads(args.latent_dim, args.hidden_dim, args.dropout,
                              selection=args.selection_head,
                              decomposed=bool(args.decomposed_weight or args.composed_dockq_weight),
                              correction=bool(args.correction_score_weight)).to(device)
    if not next_heads.active:
        next_heads = None
    else:
        print("Next-generation heads: " + ", ".join(
            name for name, on in (("selection", args.selection_head),
                                  ("decomposed DockQ", bool(args.decomposed_weight)),
                                  ("correction score", bool(args.correction_score_weight))) if on))
    active_next_gen_metrics = tuple(
        name for name in NEXT_GEN_HISTORY_NAMES
        if (name in ("selection_loss", "selection_groups") and args.selection_loss_weight)
        or (name in NEXT_GEN_LOSS_NAMES and getattr(args, NEXT_GEN_LOSS_WEIGHTS[name], 0)))
    trainable = list(model.parameters()) + [p for m in (adversary, capri_head, next_heads)
                                            if m is not None for p in m.parameters()]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = build_lr_scheduler(optimizer, args, steps_per_epoch=len(train_loader))
    ema = ModelEMA(model, args.ema_decay) if args.ema_decay else None
    state = TrainingState(global_step=0, total_steps=len(train_loader) * args.epochs, parameters=trainable,
                          target_index=target_index, last_validated_step=None, last_val_metrics=None)
    if args.dockq_head_mode == "detached":
        print("DockQ head mode: detached (encoder trained by reconstruction only)")
    if augmentation_enabled(args):
        print(f"Augmentation (training encoder input only): edge_dropout={args.edge_dropout:g}, "
              f"node_feature_mask={args.node_feature_mask:g}, ca_dist_noise={args.ca_dist_noise:g} A")
    if ema is not None:
        print(f"Validation/checkpoints use EMA weights (decay {args.ema_decay:g})")
    if args.val_every_steps:
        print(f"Validation every {args.val_every_steps} steps and at each epoch end "
              f"({len(train_loader)} steps/epoch)")
    if scheduler is None:
        print(f"Learning rate: {args.lr:g} (constant)")
    else:
        print(
            f"Learning rate: {args.lr:g} with {args.warmup_steps}-step warmup then cosine decay "
            f"to {args.lr * args.lr_final_fraction:g} over {len(train_loader) * (args.lr_schedule_epochs or args.epochs)} steps "
            f"(training stops after {len(train_loader) * args.epochs})"
        )

    train_summary = summarize_split(split_indices["train"], dataset.samples)
    val_summary = summarize_split(split_indices["val"], dataset.samples)
    test_summary = summarize_split(split_indices["test"], dataset.samples)

    print(f"Device: {device}")
    print(f"Data path: {args.data}")
    if dataset.skipped_files:
        print(f"Skipped unreadable HDF5 file(s): {len(dataset.skipped_files)}")
    print(
        "Targets: "
        f"total={len(split_paths['train']) + len(split_paths['val']) + len(split_paths['test'])}, "
        f"train={train_summary['targets']}, val={val_summary['targets']}, test={test_summary['targets']}"
    )
    print(
        "Samples: "
        f"total={len(dataset)}, train={train_summary['samples']}, "
        f"val={val_summary['samples']}, test={test_summary['samples']}"
    )
    print(f"Node feature set: {args.node_feature_set}")
    print(f"Node features: {dataset.node_features} ({first_graph.x.size(1)} columns)")
    print(f"Edge features: {dataset.edge_features} ({first_graph.edge_attr.size(1)} columns)")
    print(f"Loss history: {history_path}")
    print(f"Target splits ({split_manifest_status}): {split_manifest_path}")
    if args.no_test_evaluation:
        print('Diagnostic mode: validation predictions only; test evaluation is disabled.')
    else:
        print(f"Test predictions: {test_predictions_path}")
        print(f"Reconstruction summary: {reconstruction_summary_path}")

    balancer = build_loss_balancer(args)
    if balancer is not None:
        share_text = ", ".join(f"{name}={share:.0%}" for name, share in balancer.shares.items())
        print(f"Loss weighting: normalised shares ({share_text})")
    else:
        weight_text = ", ".join(f"{name}={value:g}" for name, value in resolve_loss_weights(args).items())
        print(f"Loss weighting: fixed weights ({weight_text})")
    print(f"Checkpoint selected on: val_{args.checkpoint_metric}")

    state.best_val_metric = float("inf")
    start_epoch = 0
    if resumed is not None:
        # Everything the epoch loop carries from one epoch to the next, as it stood at the end of the saved epoch.
        if resumed["edge_feature_stats"] != edge_feature_stats:
            raise ValueError("--resume: edge-feature statistics differ from the original run")
        if resumed["train_batches"] != len(train_loader):
            raise ValueError("--resume: the training split has a different number of batches than the original run")
        model.load_state_dict(resumed["model_state_dict"])
        optimizer.load_state_dict(resumed["optimizer_state_dict"])
        if scheduler is not None:
            scheduler.load_state_dict(resumed["scheduler_state_dict"])
        for name, module in (("capri_head", capri_head), ("adversary", adversary),
                             ("next_heads", next_heads)):
            if module is not None:
                module.load_state_dict(resumed[f"{name}_state_dict"])
        if ema is not None:
            ema.shadow, ema.updates = resumed["ema_shadow"], resumed["ema_updates"]
        if balancer is not None:
            balancer = resumed["balancer"]
        for sampler in (train_loader.batch_sampler, train_loader.sampler):
            if hasattr(sampler, "epoch"):
                sampler.epoch = resumed["sampler_epoch"]
        state.global_step = resumed["global_step"]
        state.best_val_metric = resumed["best_val_metric"]
        state.last_validated_step, state.last_val_metrics = resumed["last_validated_step"], resumed["last_val_metrics"]
        # The best checkpoint as of the saved epoch (a job that died later may have overwritten it).
        if resumed["best_checkpoint"] is not None:
            checkpoint_path.write_bytes(resumed["best_checkpoint"])
        trim_resumed_history(output_dir, resumed["epoch"], resumed["global_step"])
        start_epoch = resumed["epoch"]
        set_rng_state(resumed["rng"])
    last_epoch = args.stop_after_epoch or args.epochs
    if initial_checkpoint is not None:
        initial_metrics = run_epoch(model, val_loader, optimizer, device, args, train=False, balancer=balancer,
                                next_heads=next_heads)
        state.best_val_metric = initial_metrics[args.checkpoint_metric]
        (output_dir / "initial_validation.json").write_text(json.dumps(initial_metrics["_dockq_report"], indent=2) + "\n")
        initial_checkpoint.update(args=vars(args), best_epoch=0, best_loss=state.best_val_metric,
            best_metric=args.checkpoint_metric, best_metric_value=state.best_val_metric)
        torch.save(initial_checkpoint, checkpoint_path)

    def save_checkpoint(epoch: int) -> None:
        payload = {
            "model_state_dict": model.state_dict(),
            "args": vars(args),
            "node_features": dataset.node_features,
            "node_feature_set": args.node_feature_set,
            "edge_features": dataset.edge_features,
            "edge_recon_features": edge_recon_features,
            "edge_recon_columns": recon_columns,
            "edge_feature_transforms": edge_feature_transforms,
            "edge_feature_stats": edge_feature_stats,
            "in_node_feats": first_graph.x.size(1),
            "esm_dim": first_graph.esm.size(1) if args.use_esm else 0,
            "in_edge_feats": first_graph.edge_attr.size(1),
            "best_loss": state.best_val_metric,
            "best_metric": args.checkpoint_metric,
            "best_metric_value": state.best_val_metric,
            "best_epoch": epoch,
            "best_step": state.global_step,
            "ema_weights": ema is not None,
            "target_splits": {
                split_name: [str(path) for path in paths]
                for split_name, paths in split_paths.items()
            },
        }
        if capri_head is not None:
            payload["capri_head_state_dict"] = capri_head.state_dict()
        if next_heads is not None:
            payload["next_heads_state_dict"] = next_heads.state_dict()
        if adversary is not None:
            payload["target_adversary_state_dict"] = adversary.state_dict()
            payload["target_adversary_targets"] = sorted(target_index, key=target_index.get)
        torch.save(payload, checkpoint_path)

    validation_steps_path = output_dir / "validation_steps.csv"
    if resumed is None:
        with validation_steps_path.open("w", newline="", encoding="ascii") as steps_file:
            csv.DictWriter(steps_file, fieldnames=VALIDATION_STEP_FIELDS).writeheader()

    def save_resume_state(epoch: int) -> None:
        """Written at every epoch end (atomically), so a job can stop after any epoch and --resume continues it."""
        payload = dict(
            epoch=epoch, global_step=state.global_step, options=resume_options, train_batches=len(train_loader),
            edge_feature_stats=edge_feature_stats, model_state_dict=model.state_dict(),
            optimizer_state_dict=optimizer.state_dict(),
            scheduler_state_dict=scheduler.state_dict() if scheduler is not None else None,
            capri_head_state_dict=capri_head.state_dict() if capri_head is not None else None,
            next_heads_state_dict=next_heads.state_dict() if next_heads is not None else None,
            adversary_state_dict=adversary.state_dict() if adversary is not None else None,
            ema_shadow=ema.shadow if ema is not None else None, ema_updates=ema.updates if ema is not None else None,
            balancer=balancer,
            sampler_epoch=next((s.epoch for s in (train_loader.batch_sampler, train_loader.sampler) if hasattr(s, "epoch")),
                               None),
            best_val_metric=state.best_val_metric, last_validated_step=state.last_validated_step,
            last_val_metrics=state.last_val_metrics,
            best_checkpoint=checkpoint_path.read_bytes() if checkpoint_path.exists() else None,
            rng=rng_state(),
        )
        tmp = resume_state_path.with_suffix(".tmp")
        torch.save(payload, tmp)
        tmp.replace(resume_state_path)

    def validate(epoch: int, end_of_epoch: bool) -> tuple[dict[str, float], bool]:
        """Validate the current (or EMA) weights; checkpoint them if they beat the best so far."""
        if state.last_validated_step == state.global_step and state.last_val_metrics is not None:
            return state.last_val_metrics, False
        with (ema.applied(model) if ema is not None else nullcontext()), torch.no_grad():
            val_metrics = run_epoch(model, val_loader, optimizer, device, args, train=False, balancer=balancer,
                                    capri_head=capri_head, next_heads=next_heads)
            saved = val_metrics[args.checkpoint_metric] < state.best_val_metric
            if saved:
                state.best_val_metric = val_metrics[args.checkpoint_metric]
                save_checkpoint(epoch)
        report = val_metrics.get("_dockq_report", {})
        with validation_steps_path.open("a", newline="", encoding="ascii") as steps_file:
            csv.DictWriter(steps_file, fieldnames=VALIDATION_STEP_FIELDS).writerow(dict(
                epoch=epoch, global_step=state.global_step, end_of_epoch=int(end_of_epoch), ema=int(ema is not None),
                val_target_mse=val_metrics["target_mse"], val_macro_target_mse=report.get("macro_target_mse", ""),
                val_macro_bin_mse=report.get("macro_bin_mse", ""), saved=int(saved)))
        if not end_of_epoch:
            print(f"  step {state.global_step} val target_mse={val_metrics['target_mse']:.5f}"
                  + (" saved" if saved else ""), flush=True)
        state.last_validated_step, state.last_val_metrics = state.global_step, val_metrics
        return val_metrics, saved

    def write_snapshot(epoch: int) -> None:
        """Mid-training results: the best checkpoint so far, evaluated like the final one, on copies of the model
        and heads so the training state is untouched. No reconstruction evaluation (that is final-only)."""
        snapshot_dir = output_dir / f"epoch{epoch:02d}"
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        # Iterating the evaluation loaders draws from the global RNGs; restore them afterwards so training continues
        # exactly as it would have without the snapshot.
        rng_states = (random.getstate(), torch.get_rng_state(),
                      torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        shutil.copy2(checkpoint_path, snapshot_dir / checkpoint_path.name)
        snapshot = torch.load(checkpoint_path, map_location=device)
        snapshot_model = copy.deepcopy(model)
        snapshot_model.load_state_dict(snapshot["model_state_dict"])
        snapshot_capri_head = None
        if capri_head is not None:
            snapshot_capri_head = copy.deepcopy(capri_head)
            snapshot_capri_head.load_state_dict(snapshot["capri_head_state_dict"])
        export_diagnostic_predictions(snapshot_model, snapshot_capri_head, snapshot_dir)
        if not args.no_test_evaluation:
            export_test_predictions(snapshot_model, snapshot_capri_head, snapshot_dir, snapshot)
        (snapshot_dir / "snapshot.json").write_text(json.dumps(dict(
            after_epoch=epoch, global_step=state.global_step, best_epoch=snapshot["best_epoch"],
            best_step=snapshot.get("best_step"), validation_target_mse=snapshot["best_metric_value"]), indent=2) + "\n")
        del snapshot_model, snapshot_capri_head, snapshot
        if device.type == "cuda":
            torch.cuda.empty_cache()
        random.setstate(rng_states[0])
        torch.set_rng_state(rng_states[1])
        if rng_states[2] is not None:
            torch.cuda.set_rng_state_all(rng_states[2])
        print(f"Snapshot after epoch {epoch}: {snapshot_dir} ({(time.monotonic() - start) / 60:.1f} min)", flush=True)

    with history_path.open("w" if resumed is None else "a", newline="", encoding="ascii") as history_file:
        writer = csv.DictWriter(history_file, fieldnames=make_history_fieldnames(
            adversary is not None, capri=capri_head is not None, rank=bool(args.rank_loss_weight),
            next_gen=active_next_gen_metrics))
        if resumed is None:
            writer.writeheader()

        for epoch in range(start_epoch + 1, last_epoch + 1):
            print(f"Starting epoch {epoch:03d}...")
            epoch_start = time.monotonic()
            train_metrics = run_epoch(
                model, train_loader, optimizer, device, args, train=True, balancer=balancer, scheduler=scheduler,
                adversary=adversary, state=state, ema=ema, capri_head=capri_head, next_heads=next_heads,
                step_callback=lambda epoch=epoch: validate(epoch, end_of_epoch=False),
            )
            val_metrics, saved = validate(epoch, end_of_epoch=True)
            with torch.no_grad():
                test_metrics = ({name: float("nan") for name in LOSS_METRIC_NAMES}
                                if args.validation_only_during_training else
                                run_epoch(model, test_loader, optimizer, device, args, train=False, balancer=balancer,
                                          next_heads=next_heads))

            writer.writerow(
                flatten_history_row(
                    epoch,
                    {
                        "train": train_metrics,
                        "val": val_metrics,
                        "test": test_metrics,
                    },
                )
            )
            history_file.flush()

            if args.dockq_range_diagnostics:
                record = dict(epoch=epoch, validation=val_metrics["_dockq_report"],
                              first_train_batch_gradients=train_metrics.get("_gradients", {}))
                with (output_dir / "dockq_epoch_metrics.jsonl").open("a") as metrics_file:
                    metrics_file.write(json.dumps(record, allow_nan=False) + "\n")
            message = (
                f"Epoch {epoch:03d} "
                f"train loss={train_metrics['loss']:.5f} "
                f"val loss={val_metrics['loss']:.5f} "
                f"test loss={test_metrics['loss']:.5f} "
                f"val target_mse={val_metrics['target_mse']:.5f}"
            )
            if "target_adversary_acc" in train_metrics:
                message += f" adversary acc={train_metrics['target_adversary_acc']:.3f}"
            if saved:
                message += " saved"
            message += f" ({(time.monotonic() - epoch_start) / 60:.1f} min)"
            print(message, flush=True)
            if epoch in parse_snapshot_epochs(args.snapshot_epochs) or epoch == args.stop_after_epoch < args.epochs:
                write_snapshot(epoch)
            save_resume_state(epoch)

    if last_epoch < args.epochs:
        print(f"Stopped after epoch {last_epoch} of {args.epochs} (--stop-after-epoch). Best checkpoint so far evaluated in "
              f"{output_dir / f'epoch{last_epoch:02d}'}; continue with --resume.", flush=True)
        return

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    if capri_head is not None:
        capri_head.load_state_dict(checkpoint["capri_head_state_dict"])
    if next_heads is not None:
        next_heads.load_state_dict(checkpoint["next_heads_state_dict"])
    # Validation predictions/metrics from the selected checkpoint are exported in every mode.
    export_diagnostic_predictions()
    if args.no_test_evaluation:
        print(f'Diagnostic run complete; best checkpoint: {checkpoint_path}; no test evaluation.')
        return
    # The test split is touched only here (and at any --snapshot-epochs), always with the checkpoint chosen on
    # validation DockQ MSE.
    export_test_predictions(model, capri_head, output_dir, checkpoint)

    reconstruction_eval_args = SimpleNamespace(
        cluster=args.cluster,
        split_manifest=str(split_manifest_path),
        target_name=args.target_name,
        optional_node_features_dir=args.optional_node_features_dir,
        model_list_dir=args.model_list_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        worker_start_method=args.worker_start_method,
        persistent_workers=args.persistent_workers,
        prefetch_factor=args.prefetch_factor,
        edge_threshold=args.eval_edge_threshold,
        negative_ratio=args.eval_negative_ratio,
        seed=args.seed,
        max_samples=None,
        strict_hdf5=args.strict_hdf5,
        log_every=args.eval_log_every,
        data=args.data,
    )
    summary_row, per_target_rows = evaluate_checkpoint(
        checkpoint_path=checkpoint_path,
        model_label=output_dir.name,
        args=reconstruction_eval_args,
        device=device,
    )
    write_csv(reconstruction_summary_path, [summary_row])
    write_csv(reconstruction_by_target_path, per_target_rows)

    print(f"Best checkpoint: {checkpoint_path}")
    print(f"Reconstruction summary CSV: {reconstruction_summary_path}")
    print(f"Reconstruction by target CSV: {reconstruction_by_target_path}")


if __name__ == "__main__":
    main()
