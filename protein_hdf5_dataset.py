"""PyTorch/PyG dataset utilities for protein graph HDF5 files."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import os
import sys
from pathlib import Path
from typing import Iterable, Sequence
import warnings

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data


DEFAULT_NODE_FEATURES = ("aa_type", "chain", "interface_nodes")
DEFAULT_EDGE_FEATURES = ("interface_edges", "ca_dist")
DEFAULT_PROCESSED_GRAPH_DATA_DIR = Path("/scratch/ppi_autoencoder_code/processed_graph_data")
DEFAULT_OPTIONAL_NODE_FEATURES_DIR = Path("/scratch/ppi_autoencoder_code/rsasa_i_data")
CLUSTER_PROJECT_ROOT = Path("/home/jas485/project_pi_co54/jas485/ppi_autoencoder_project")
CLUSTER_PROCESSED_GRAPH_DATA_DIR = Path("/home/jas485/project_pi_co54/jas485/ppi_processed_graphs")
CLUSTER_OPTIONAL_NODE_FEATURES_DIR = Path("/home/jas485/project_pi_co54/jas485/rsasa_i_graph_data")
DATA_PATH_ENV_VAR = "PPI_HDF5_DATA"
OPTIONAL_NODE_FEATURE_SPECS = {
    "rsasa_i": {
        "file_suffix": "_avg_rSASA_i.csv",
        "value_column": "avg_rsasa_i",
    },
    "drsasa": {
        "file_suffix": "_avg_dRSASA.csv",
        "value_column": "avg_d_rsasa",
    },
}



def default_hdf5_data_path(cluster: bool = False) -> str:
    if cluster:
        return str(CLUSTER_PROCESSED_GRAPH_DATA_DIR)

    env_path = os.environ.get(DATA_PATH_ENV_VAR)
    if env_path:
        return env_path

    for candidate in (
        DEFAULT_PROCESSED_GRAPH_DATA_DIR,
        Path("data_for_testing"),
        Path("data_for_training"),
    ):
        if candidate.exists():
            return str(candidate)
    return "data_for_testing"


def default_optional_node_features_dir(cluster: bool = False) -> str:
    if cluster:
        return str(CLUSTER_OPTIONAL_NODE_FEATURES_DIR)
    return str(DEFAULT_OPTIONAL_NODE_FEATURES_DIR)


def apply_cluster_path_defaults(args) -> None:
    cluster_enabled = bool(getattr(args, "cluster", False))
    if getattr(args, "data", None) is None:
        args.data = default_hdf5_data_path(cluster=cluster_enabled)
    if hasattr(args, "optional_node_features_dir") and getattr(args, "optional_node_features_dir", None) is None:
        args.optional_node_features_dir = default_optional_node_features_dir(cluster=cluster_enabled)


@dataclass(frozen=True)
class HDF5GraphKey:
    path: Path
    group_name: str
    format: str


def _resolve_hdf5_paths(paths: str | Path | Sequence[str | Path]) -> list[Path]:
    if isinstance(paths, (str, Path)):
        paths = [paths]

    files: list[Path] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_dir():
            files.extend(sorted(path.glob("*.h5")))
            files.extend(sorted(path.glob("*.hdf5")))
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(f"HDF5 path does not exist: {path}")

    unique_files = sorted({file.resolve() for file in files})
    if not unique_files:
        raise FileNotFoundError(f"No .h5 or .hdf5 files found in: {paths}")
    return unique_files


def _as_float_matrix(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError(f"Expected a 1D or 2D feature array, got shape {array.shape}.")
    return array.astype(np.float32, copy=False)


def _stack_feature_group(group: h5py.Group, feature_names: Sequence[str]) -> np.ndarray:
    arrays = []
    missing = []
    for name in feature_names:
        if name not in group:
            missing.append(name)
            continue
        arrays.append(_as_float_matrix(group[name][()]))

    if missing:
        available = ", ".join(sorted(group.keys()))
        raise KeyError(f"Missing feature(s) {missing}; available features: {available}")
    if not arrays:
        return np.empty((0, 0), dtype=np.float32)
    return np.concatenate(arrays, axis=1)


EDGE_FEATURE_TRANSFORMS = ("none", "log1p")


def compute_edge_feature_stats(
    paths,
    feature_names,
    transforms: dict[str, str],
    max_graphs: int = 200,
    seed: int = 7,
    model_list_dir: str | Path | None = None,
) -> dict[str, tuple[float, float]]:
    """Mean and std of each named edge feature, after its transform.

    Sampled from the training split only, so the statistics never see validation
    or test graphs. Returned values are stored in the checkpoint and reused at
    evaluation time, so a model is always fed the scaling it was trained on.
    """
    import random as _random

    rng = _random.Random(seed)
    accumulated: dict[str, list[np.ndarray]] = {name: [] for name in feature_names}
    resolved_paths = _resolve_hdf5_paths(paths)
    graphs_seen = 0
    for path in resolved_paths:
        if graphs_seen >= max_graphs:
            break
        try:
            handle = h5py.File(path, "r")
        except OSError:
            continue
        with handle:
            group_names = sorted(handle.keys())
            if model_list_dir is not None:
                allowed = {line.split("\t", 1)[0].strip() for line in
                           (Path(model_list_dir) / f"{path.stem}.txt").read_text().splitlines()}
                group_names = [name for name in group_names if name in allowed]
            if not group_names:
                continue
            take = min(len(group_names), max(1, max_graphs // max(len(resolved_paths), 1)))
            for group_name in rng.sample(group_names, take):
                edge_group = handle[group_name].get("edge_features")
                if edge_group is None:
                    continue
                for name in feature_names:
                    if name not in edge_group:
                        continue
                    values = _as_float_matrix(edge_group[name][()])
                    if name.startswith("apbs_pair_") and name != "apbs_pair_missing":
                        valid = np.asarray(edge_group["apbs_pair_missing"][()]).reshape(-1) == 0
                        if name == "apbs_pair_area_product":
                            valid &= np.asarray(edge_group["voronoi_contact_missing"][()]).reshape(-1) == 0
                        values = values[valid]
                        if not values.size:
                            continue
                    accumulated[name].append(apply_feature_transform(values, transforms.get(name, "none")))
                graphs_seen += 1
                if graphs_seen >= max_graphs:
                    break

    stats: dict[str, tuple[float, float]] = {}
    for name, blocks in accumulated.items():
        if not blocks:
            continue
        stacked = np.concatenate(blocks, axis=0)
        stats[name] = (float(stacked.mean()), float(stacked.std()))
    return stats


def apply_feature_transform(values: np.ndarray, transform: str) -> np.ndarray:
    """Apply a value transform to one feature block before standardisation.

    ``log1p`` suits heavy-tailed non-negative quantities such as Voronoi contact
    area: it compresses the tail, keeps 0 mapped to 0, and is monotone, so the
    ordering the GNN attends to is preserved.
    """
    if transform == "none":
        return values
    if transform == "log1p":
        if np.any(values < 0.0):
            raise ValueError("log1p transform requires non-negative feature values.")
        return np.log1p(values)
    raise ValueError(f"Unsupported feature transform {transform!r}; expected one of {EDGE_FEATURE_TRANSFORMS}.")


def normalize_feature_block(values: np.ndarray, transform: str, stats: tuple[float, float] | None) -> np.ndarray:
    transformed = apply_feature_transform(values, transform)
    if stats is None:
        return transformed
    mean, std = stats
    return (transformed - mean) / max(float(std), 1e-6)


def _concatenate_feature_matrices(matrices: Sequence[np.ndarray]) -> np.ndarray:
    non_empty = [matrix for matrix in matrices if matrix.size > 0]
    if not non_empty:
        return np.empty((0, 0), dtype=np.float32)
    row_counts = {matrix.shape[0] for matrix in non_empty}
    if len(row_counts) != 1:
        raise ValueError(f"Cannot concatenate feature matrices with mismatched row counts: {sorted(row_counts)}")
    return np.concatenate(non_empty, axis=1)


_NEXT_GEN = Path(__file__).resolve().parent / "gate_run" / "next_gen"
if str(_NEXT_GEN) not in sys.path:
    sys.path.insert(0, str(_NEXT_GEN))
from geometry_features import PACKING_SCALES as _PACKING_SCALES_TUPLE  # noqa: E402
# Both re-exported: dockq_from_parts recomposes a relabelled decoy, and the broken-target list is the
# default scope of that relabelling. geometry_features is the definition the sidecars are built with.
from geometry_features import BROKEN_DOCKQ_LABEL_TARGETS, dockq_from_parts  # noqa: E402,F401
PACKING_SCALES = np.asarray(_PACKING_SCALES_TUPLE, dtype=np.float32)

# One open sidecar handle per process, keyed by pid so a forked or spawned loader worker never inherits or
# pickles another process's handle (h5py objects cannot be pickled). The samplers walk one target at a time,
# so a handful of handles covers a whole epoch and saves an open per decoy.
_SIDECAR_HANDLES: dict[tuple[int, Path], h5py.File] = {}


def _open_sidecar(path: Path) -> h5py.File:
    key = (os.getpid(), path)
    handle = _SIDECAR_HANDLES.get(key)
    if handle is None:
        for stale in [k for k in _SIDECAR_HANDLES if k[0] != os.getpid()]:
            _SIDECAR_HANDLES.pop(stale)
        if len(_SIDECAR_HANDLES) > 4:
            _SIDECAR_HANDLES.popitem()[1].close()
        handle = _SIDECAR_HANDLES[key] = h5py.File(path, "r")
    return handle


class ProteinGraphHDF5Dataset(Dataset):
    """Lazily read PPI graph samples from one or more HDF5 files.

    Rich graph files created by ``create_graph_format.py`` are exposed as PyG
    ``Data`` objects with:

    - ``x``: residue node features built from ``node_features``.
    - ``edge_index``: contact pairs from ``edge_features/contacts``.
    - ``edge_attr``: edge/contact features built from ``edge_features``.
    - ``y``: scalar target, usually ``target_scores/DockQ`` when present.

    The older ``test_targets/test-data.h5`` format with ``X`` node features and
    dense ``A`` adjacency matrices is also supported for smoke testing.
    """

    def __init__(
        self,
        paths: str | Path | Sequence[str | Path],
        node_features: Sequence[str] = DEFAULT_NODE_FEATURES,
        edge_features: Sequence[str] = DEFAULT_EDGE_FEATURES,
        target_name: str = "DockQ",
        require_target: bool = False,
        make_undirected: bool = True,
        include_self_edges: bool = False,
        max_samples: int | None = None,
        skip_invalid_files: bool = True,
        optional_node_features_dir: str | Path = DEFAULT_OPTIONAL_NODE_FEATURES_DIR,
        model_list_dir: str | Path | None = None,
        edge_feature_transforms: dict[str, str] | None = None,
        edge_feature_stats: dict[str, tuple[float, float]] | None = None,
        use_esm: bool = False,
        require_pos: bool = False,
        esm_sidecar_dir: str | Path | None = None,
        exclude_models: bool | None = None,
        geometry_sidecar_dir: str | Path | None = None,
        use_packing: bool = False,
        use_native_reference: bool = False,
        relabel_from_sidecar: bool = False,
        relabel_targets: Sequence[str] | None = BROKEN_DOCKQ_LABEL_TARGETS,
    ) -> None:
        self.paths = _resolve_hdf5_paths(paths)
        # Sidecars written by gate_run/next_gen/build_geometry_sidecars.py: C-alpha positions, packing
        # descriptors, per-residue deviation from native and per-edge native-contact labels.
        self.geometry_sidecar_dir = Path(geometry_sidecar_dir) if geometry_sidecar_dir else None
        self.use_packing = bool(use_packing)
        self.use_native_reference = bool(use_native_reference)
        # The stored target_scores/DockQ of a few original-cohort targets disagrees with the geometry it is
        # supposed to describe (see gate_run/next_gen/relabel_from_sidecars.py). With this on, y is composed
        # from the sidecar's own Fnat/iRMSD/LRMSD instead, so the label and the geometry agree by
        # construction. Only BROKEN_DOCKQ_LABEL_TARGETS are relabelled unless relabel_targets says otherwise;
        # None relabels every target, which is a deliberate choice, not the safe default.
        self.relabel_from_sidecar = bool(relabel_from_sidecar)
        self.relabel_targets = None if relabel_targets is None else frozenset(relabel_targets)
        if (self.use_packing or self.use_native_reference or self.relabel_from_sidecar) \
                and self.geometry_sidecar_dir is None:
            raise ValueError("packing features, native references and relabelling need geometry_sidecar_dir")
        self.esm_sidecar_dir = Path(esm_sidecar_dir) if esm_sidecar_dir else None
        self.use_esm = use_esm
        self.require_pos = require_pos
        self.node_features = tuple(node_features)
        self.edge_features = tuple(edge_features)
        self.target_name = target_name
        self.require_target = require_target
        self.make_undirected = make_undirected
        self.include_self_edges = include_self_edges
        self.skip_invalid_files = skip_invalid_files
        self.optional_node_features_dir = Path(optional_node_features_dir)
        self.model_list_dir = Path(model_list_dir) if model_list_dir is not None else None
        self.edge_feature_transforms = dict(edge_feature_transforms or {})
        self.edge_feature_stats = dict(edge_feature_stats or {})
        self.exclude_models = bool(exclude_models) if exclude_models is not None else False
        unknown_transform_features = sorted(set(self.edge_feature_transforms) - set(self.edge_features))
        if unknown_transform_features:
            raise KeyError(
                f"Transform requested for edge feature(s) not in use: {unknown_transform_features}"
            )
        for feature_name, transform in self.edge_feature_transforms.items():
            if transform not in EDGE_FEATURE_TRANSFORMS:
                raise ValueError(
                    f"Unsupported transform {transform!r} for {feature_name!r}; "
                    f"expected one of {EDGE_FEATURE_TRANSFORMS}."
                )
        self.allowed_models = self._load_allowed_models()
        self.hdf5_node_features = tuple(
            feature_name
            for feature_name in self.node_features
            if feature_name not in OPTIONAL_NODE_FEATURE_SPECS
        )
        self.optional_node_features = tuple(
            feature_name
            for feature_name in self.node_features
            if feature_name in OPTIONAL_NODE_FEATURE_SPECS
        )
        unknown_node_features = sorted(
            set(self.node_features) - set(self.hdf5_node_features) - set(self.optional_node_features)
        )
        if unknown_node_features:
            raise KeyError(f"Unsupported node feature(s): {unknown_node_features}")
        self.skipped_files: list[tuple[Path, str]] = []
        self.optional_node_feature_values = self._load_optional_node_feature_values()
        self.samples = self._build_index(max_samples=max_samples)
        if not self.samples:
            raise ValueError("No usable graph samples were found in the provided HDF5 files.")

    def _build_index(self, max_samples: int | None) -> list[HDF5GraphKey]:
        samples: list[HDF5GraphKey] = []
        for path in self.paths:
            try:
                h5 = h5py.File(path, "r")
            except OSError as exc:
                if not self.skip_invalid_files:
                    raise
                message = f"Skipping unreadable HDF5 file {path}: {exc}"
                warnings.warn(message, RuntimeWarning, stacklevel=2)
                self.skipped_files.append((path, str(exc)))
                continue

            with h5:
                allowed = self.allowed_models.get(path.stem) if self.allowed_models is not None else None
                if allowed is not None:
                    missing_allowed = allowed - set(h5.keys())
                    if missing_allowed:
                        examples = ", ".join(sorted(missing_allowed)[:5])
                        raise KeyError(
                            f"{path} is missing {len(missing_allowed)} model(s) named in its model list; "
                            f"examples: {examples}"
                        )
                for group_name in sorted(h5.keys()):
                    if self.exclude_models and self._default_exclude_model(group_name):
                        continue
                    if allowed is not None and group_name not in allowed:
                        continue
                    group = h5[group_name]
                    if self._is_rich_graph_group(group):
                        has_target = self._has_target(group)
                        sample = HDF5GraphKey(path, group_name, "rich")
                        if self.require_target and not has_target:
                            continue
                        if not self._sample_has_optional_features(sample):
                            continue
                        samples.append(sample)
                    elif self._is_legacy_graph_group(group) and not self.require_target:
                        samples.append(HDF5GraphKey(path, group_name, "legacy_ax"))

                    if max_samples is not None and len(samples) >= max_samples:
                        return samples
        return samples

    def _default_exclude_model(self, model_name: str) -> bool:
        if model_name.startswith("random"):
            return True
        if model_name.startswith("complex") and len(model_name.split("_")) == 2:
            return True
        return False

    

    def _load_allowed_models(self) -> dict[str, set[str]] | None:
        if self.model_list_dir is None:
            return None
        if not self.model_list_dir.is_dir():
            raise FileNotFoundError(f"Model-list directory does not exist: {self.model_list_dir}")

        allowed_models: dict[str, set[str]] = {}
        for path in self.paths:
            target = path.stem
            list_path = self.model_list_dir / f"{target}.txt"
            if not list_path.is_file():
                raise FileNotFoundError(f"No model list found for target {target}: {list_path}")
            names = {
                line.strip().split("\t", 1)[0]
                for line in list_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
            # An empty list is valid for a target with complete Voronoi attrition;
            # that target file contributes no samples but does not block the run.
            allowed_models[target] = names
        return allowed_models

    def _load_optional_node_feature_values(self) -> dict[str, dict[str, dict[str, float]]]:
        feature_values: dict[str, dict[str, dict[str, float]]] = {}
        if not self.optional_node_features:
            return feature_values
        if not self.optional_node_features_dir.exists():
            raise FileNotFoundError(
                f"Optional node feature directory does not exist: {self.optional_node_features_dir}"
            )

        for feature_name in self.optional_node_features:
            spec = OPTIONAL_NODE_FEATURE_SPECS[feature_name]
            target_values: dict[str, dict[str, float]] = {}
            matching_files = sorted(self.optional_node_features_dir.glob(f"*{spec['file_suffix']}"))
            if not matching_files:
                raise FileNotFoundError(
                    f"No files matching *{spec['file_suffix']} were found in {self.optional_node_features_dir}"
                )
            for csv_path in matching_files:
                target_id = csv_path.name[:4]
                decoy_values: dict[str, float] = {}
                with csv_path.open(newline="", encoding="ascii") as csv_file:
                    reader = csv.DictReader(csv_file)
                    if reader.fieldnames is None or "Decoy" not in reader.fieldnames or spec["value_column"] not in reader.fieldnames:
                        raise ValueError(
                            f"{csv_path} must contain Decoy and {spec['value_column']} columns; "
                            f"found {reader.fieldnames}"
                        )
                    for row in reader:
                        decoy_name = row["Decoy"].strip()
                        if not decoy_name:
                            continue
                        raw_value = row[spec["value_column"]].strip()
                        if not raw_value:
                            continue
                        if decoy_name in decoy_values:
                            raise ValueError(f"Duplicate decoy entry {decoy_name!r} in {csv_path}")
                        decoy_values[decoy_name] = float(raw_value)
                target_values[target_id] = decoy_values
            feature_values[feature_name] = target_values
        return feature_values

    def _sample_has_optional_features(self, sample: HDF5GraphKey) -> bool:
        if not self.optional_node_features:
            return True
        target_id = sample.path.stem[:4]
        for feature_name in self.optional_node_features:
            target_values = self.optional_node_feature_values[feature_name].get(target_id)
            if target_values is None or sample.group_name not in target_values:
                return False
        return True

    def _is_rich_graph_group(self, group: h5py.Group) -> bool:
        if not all(name in group for name in ("node_features", "edge_features")):
            return False
        node_group = group["node_features"]
        edge_group = group["edge_features"]
        required_node_features = all(name in node_group for name in self.hdf5_node_features)
        required_edge_features = all(name in edge_group for name in self.edge_features)
        return required_node_features and required_edge_features and "contacts" in edge_group

    def _is_legacy_graph_group(self, group: h5py.Group) -> bool:
        return "X" in group and "A" in group

    def _has_target(self, group: h5py.Group) -> bool:
        return "target_scores" in group and self.target_name in group["target_scores"]

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def num_node_features(self) -> int:
        return int(self[0].x.size(1))

    @property
    def num_edge_features(self) -> int:
        edge_attr = getattr(self[0], "edge_attr", None)
        return 0 if edge_attr is None else int(edge_attr.size(1))

    def __getitem__(self, index: int) -> Data:
        sample = self.samples[index]
        with h5py.File(sample.path, "r") as h5:
            group = h5[sample.group_name]
            if sample.format == "rich":
                data = self._read_rich_graph(sample, group)
            elif sample.format == "legacy_ax":
                data = self._read_legacy_graph(group)
            else:
                raise ValueError(f"Unsupported graph format: {sample.format}")

        data.sample_index = torch.tensor([index], dtype=torch.long)
        data.graph_name = sample.group_name
        data.hdf5_path = str(sample.path)
        data.graph_format = sample.format
        return data

    def _stack_edge_features(self, edge_group: h5py.Group) -> np.ndarray:
        """Read each edge feature separately so transforms apply to the right columns."""
        if not self.edge_features:
            return np.empty((0, 0), dtype=np.float32)
        missing = [name for name in self.edge_features if name not in edge_group]
        if missing:
            available = ", ".join(sorted(edge_group.keys()))
            raise KeyError(f"Missing feature(s) {missing}; available features: {available}")

        blocks = []
        for feature_name in self.edge_features:
            values = _as_float_matrix(edge_group[feature_name][()])
            transform = self.edge_feature_transforms.get(feature_name, "none")
            stats = self.edge_feature_stats.get(feature_name)
            if transform != "none" or stats is not None:
                values = normalize_feature_block(values, transform, stats).astype(np.float32)
            if feature_name.startswith("apbs_pair_") and feature_name != "apbs_pair_missing":
                missing = np.asarray(edge_group["apbs_pair_missing"][()]).reshape(-1) != 0
                if feature_name == "apbs_pair_area_product":
                    missing |= np.asarray(edge_group["voronoi_contact_missing"][()]).reshape(-1) != 0
                values[missing] = 0
            blocks.append(values)
        return np.concatenate(blocks, axis=1)

    def edge_feature_slices(self) -> dict[str, slice]:
        """Column span of each edge feature inside ``edge_attr``."""
        slices: dict[str, slice] = {}
        start = 0
        for feature_name, width in zip(self.edge_features, self.edge_feature_widths()):
            slices[feature_name] = slice(start, start + width)
            start += width
        return slices

    def edge_feature_widths(self) -> tuple[int, ...]:
        sample = self.samples[0]
        with h5py.File(sample.path, "r") as h5:
            edge_group = h5[sample.group_name]["edge_features"]
            return tuple(
                int(_as_float_matrix(edge_group[name][()]).shape[1]) for name in self.edge_features
            )

    def _build_optional_node_feature_matrix(self, sample: HDF5GraphKey, num_nodes: int) -> np.ndarray:
        if not self.optional_node_features:
            return np.empty((num_nodes, 0), dtype=np.float32)
        target_id = sample.path.stem[:4]
        feature_columns = []
        for feature_name in self.optional_node_features:
            scalar_value = self.optional_node_feature_values[feature_name][target_id][sample.group_name]
            feature_columns.append(np.full((num_nodes, 1), scalar_value, dtype=np.float32))
        return np.concatenate(feature_columns, axis=1)

    def _read_rich_graph(self, sample: HDF5GraphKey, group: h5py.Group) -> Data:
        x_hdf5 = _stack_feature_group(group["node_features"], self.hdf5_node_features)
        if x_hdf5.shape[0] > 0:
            num_nodes = x_hdf5.shape[0]
        else:
            first_node_dataset = next(iter(group["node_features"].values()))
            num_nodes = int(first_node_dataset.shape[0])
        x_optional = self._build_optional_node_feature_matrix(sample, num_nodes)
        x = _concatenate_feature_matrices((x_hdf5, x_optional))
        contacts = np.asarray(group["edge_features"]["contacts"][()], dtype=np.int64)
        edge_attr = self._stack_edge_features(group["edge_features"])
        sidecar = self._read_geometry_sidecar(sample, num_nodes, len(contacts))
        if self.use_packing:
            x = _concatenate_feature_matrices((x, sidecar["packing"]))

        if contacts.ndim != 2 or contacts.shape[1] != 2:
            raise ValueError(f"contacts must have shape [num_edges, 2], got {contacts.shape}.")
        if contacts.size and contacts.min() >= 1 and contacts.max() == x.shape[0]:
            contacts = contacts - 1

        valid_edges = (
            (contacts[:, 0] >= 0)
            & (contacts[:, 0] < x.shape[0])
            & (contacts[:, 1] >= 0)
            & (contacts[:, 1] < x.shape[0])
        )
        if not self.include_self_edges:
            valid_edges &= contacts[:, 0] != contacts[:, 1]
        contacts = contacts[valid_edges]
        edge_attr = edge_attr[valid_edges]
        edge_native = sidecar["edge_native"][valid_edges] if sidecar.get("edge_native") is not None else None

        edge_index = torch.from_numpy(contacts.T.copy()).long()
        edge_attr_tensor = torch.from_numpy(edge_attr).float()
        if self.make_undirected and edge_index.numel() > 0:
            edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
            edge_attr_tensor = torch.cat([edge_attr_tensor, edge_attr_tensor], dim=0)
            if edge_native is not None:
                edge_native = np.concatenate([edge_native, edge_native])

        data = Data(
            x=torch.from_numpy(x).float(),
            edge_index=edge_index,
            edge_attr=edge_attr_tensor,
        )
        if "interface_nodes" in group["node_features"]:
            data.interface_mask = torch.from_numpy(
                np.asarray(group["node_features/interface_nodes"][()]).reshape(-1) > 0)
        for required, key, attr in ((self.use_esm, "esm2", "esm"), (self.require_pos, "pos", "pos")):
            if required:
                if key == "esm2" and self.esm_sidecar_dir is not None:
                    from esm_sidecars import read_sidecar
                    values = np.asarray(read_sidecar(self.esm_sidecar_dir, sample.path.stem, sample.group_name, group), dtype=np.float32)
                else:
                    if key not in group:
                        raise KeyError(f"{sample}: missing prepared {key}")
                    values = np.asarray(group[key][()], dtype=np.float32)
                if values.ndim != 2 or len(values) != num_nodes or not np.isfinite(values).all():
                    raise ValueError(f"{sample}: invalid {key}")
                if key == "pos" and values.shape[1] != 3:
                    raise ValueError("pos must have shape [N, 3]")
                setattr(data, attr, torch.from_numpy(values))
        if sidecar.get("pos") is not None:
            data.pos = torch.from_numpy(sidecar["pos"])
        if edge_native is not None:
            data.edge_native = torch.from_numpy(edge_native.astype(np.float32))
        if sidecar.get("node_dev") is not None:
            data.node_dev = torch.from_numpy(sidecar["node_dev"])
            data.target_shift = torch.from_numpy(sidecar["target_shift"])
            data.lrmsd = torch.tensor([sidecar["lrmsd"]], dtype=torch.float32)
            data.n_native_contacts = torch.tensor([sidecar["n_native_contacts"]], dtype=torch.float32)
            data.fnat = torch.tensor([sidecar["fnat"]], dtype=torch.float32)
        if sidecar.get("dockq") is not None:
            data.y = torch.tensor([sidecar["dockq"]], dtype=torch.float32)
        elif self._has_target(group):
            target = float(group["target_scores"][self.target_name][()])
            data.y = torch.tensor([target], dtype=torch.float32)
        return data

    def _read_geometry_sidecar(self, sample: HDF5GraphKey, num_nodes: int, num_edges: int) -> dict:
        """pos / packing / node_dev / edge_native for this decoy, or empty when sidecars are off."""
        if self.geometry_sidecar_dir is None:
            return {}
        path = self.geometry_sidecar_dir / f"{sample.path.stem}.hdf5"
        if not path.exists():
            raise FileNotFoundError(f"{sample}: no geometry sidecar at {path}")
        handle = _open_sidecar(path)
        if sample.group_name not in handle:
            raise KeyError(f"{sample}: {sample.group_name} missing from {path}")
        group = handle[sample.group_name]
        out = {"pos": np.asarray(group["pos"][()], dtype=np.float32)}
        if self.use_packing:
            out["packing"] = np.asarray(group["packing"][()], dtype=np.float32) / PACKING_SCALES
        if self.use_native_reference:
            out["node_dev"] = np.asarray(group["node_dev"][()], dtype=np.float32)
            out["target_shift"] = np.asarray(group["target_shift"][()], dtype=np.float32)
            out["edge_native"] = np.asarray(group["edge_native"][()], dtype=np.float32)
            out["n_native_contacts"] = float(group.attrs["n_native_contacts"])
            out["fnat"] = float(group.attrs["fnat"])
            out["lrmsd"] = float(group.attrs["lrmsd"])
        if self.relabel_from_sidecar \
                and (self.relabel_targets is None or sample.path.stem in self.relabel_targets):
            missing = [key for key in ("fnat", "irmsd", "lrmsd") if key not in group.attrs]
            if missing:
                # Silently falling back to the stored label would train on exactly what relabelling is
                # meant to replace, so an incomplete sidecar is fatal rather than ignored.
                raise KeyError(f"{sample}: cannot relabel, sidecar is missing {', '.join(missing)}; "
                               f"rebuild {path} with build_geometry_sidecars.py")
            out["dockq"] = dockq_from_parts(float(group.attrs["fnat"]), float(group.attrs["irmsd"]),
                                            float(group.attrs["lrmsd"]))
        for key, expected in (("pos", num_nodes), ("packing", num_nodes), ("node_dev", num_nodes),
                              ("target_shift", num_nodes), ("edge_native", num_edges)):
            if out.get(key) is not None and len(out[key]) != expected:
                raise ValueError(f"{sample}: sidecar {key} has {len(out[key])} rows, expected {expected}")
        return out

    def _read_legacy_graph(self, group: h5py.Group) -> Data:
        x = _as_float_matrix(group["X"][()])
        adjacency = np.asarray(group["A"][()], dtype=np.float32)
        if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
            raise ValueError(f"A must be a square adjacency matrix, got {adjacency.shape}.")

        src, dst = np.nonzero(adjacency)
        if not self.include_self_edges:
            mask = src != dst
            src = src[mask]
            dst = dst[mask]

        edge_index = torch.from_numpy(np.vstack([src, dst]).astype(np.int64))
        edge_values = adjacency[src, dst].astype(np.float32)[:, None]
        return Data(
            x=torch.from_numpy(x).float(),
            edge_index=edge_index,
            edge_attr=torch.from_numpy(edge_values).float(),
        )


def build_dataloader(
    paths: str | Path | Sequence[str | Path],
    batch_size: int = 4,
    shuffle: bool = True,
    num_workers: int = 0,
    **dataset_kwargs,
):
    from torch_geometric.loader import DataLoader

    dataset = ProteinGraphHDF5Dataset(paths, **dataset_kwargs)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )
    return dataset, loader


def _parse_feature_list(raw: str | None, defaults: Iterable[str]) -> tuple[str, ...]:
    if raw is None:
        return tuple(defaults)
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect PPI graph HDF5 files.")
    parser.add_argument("--cluster", action="store_true", help="Use the cluster default data directories.")
    parser.add_argument("--data", default=None, help="HDF5 file or directory.")
    parser.add_argument("--target-name", default="DockQ")
    parser.add_argument("--node-features", default=None, help="Comma-separated node feature names.")
    parser.add_argument("--edge-features", default=None, help="Comma-separated edge feature names.")
    parser.add_argument("--use-rsasa-i", action="store_true", help="Append the per-decoy avg rSASA_i scalar to each node.")
    parser.add_argument("--use-drsasa", action="store_true", help="Append the per-decoy avg dRSASA scalar to each node.")
    parser.add_argument(
        "--optional-node-features-dir",
        default=None,
        help="Directory containing optional rsasa/drsasa CSV files.",
    )
    parser.add_argument("--max-samples", type=int, default=3)
    parser.add_argument("--require-target", action="store_true")
    parser.add_argument("--strict-hdf5", action="store_true", help="Fail instead of skipping unreadable HDF5 files.")
    args = parser.parse_args()
    apply_cluster_path_defaults(args)

    node_features = list(_parse_feature_list(args.node_features, DEFAULT_NODE_FEATURES))
    if args.use_rsasa_i and "rsasa_i" not in node_features:
        node_features.append("rsasa_i")
    if args.use_drsasa and "drsasa" not in node_features:
        node_features.append("drsasa")

    dataset = ProteinGraphHDF5Dataset(
        args.data,
        node_features=tuple(node_features),
        edge_features=_parse_feature_list(args.edge_features, DEFAULT_EDGE_FEATURES),
        target_name=args.target_name,
        require_target=args.require_target,
        max_samples=args.max_samples,
        skip_invalid_files=not args.strict_hdf5,
        optional_node_features_dir=args.optional_node_features_dir,
    )

    print(f"Loaded {len(dataset)} sample(s) from {len(dataset.paths)} HDF5 file(s).")
    if dataset.skipped_files:
        print(f"Skipped unreadable HDF5 file(s): {len(dataset.skipped_files)}")
    print(f"Node features: {dataset.node_features} -> {dataset.num_node_features} columns")
    print(f"Edge features: {dataset.edge_features} -> {dataset.num_edge_features} columns")
    for idx in range(min(len(dataset), args.max_samples)):
        data = dataset[idx]
        target = getattr(data, "y", None)
        target_text = "none" if target is None else f"{float(target.item()):.4f}"
        print(
            f"[{idx}] {data.graph_name}: nodes={data.num_nodes}, "
            f"edges={data.num_edges}, x={tuple(data.x.shape)}, "
            f"edge_attr={tuple(data.edge_attr.shape)}, target={target_text}"
        )


if __name__ == "__main__":
    main()
