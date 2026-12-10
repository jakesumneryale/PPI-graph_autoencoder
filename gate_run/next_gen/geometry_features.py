"""Per-model geometry, packing and native-reference features for the next-generation PPI-GATE experiments.

Everything here is computed from the decoy's own PDB plus the target's native structure, and is written into a
per-target sidecar HDF5 whose rows line up with the graph's ``node_reference`` / ``edge_features/contacts``
ordering (verified by sequence, see ``align_nodes``).

Four blocks per model:

``pos``          (N, 3)  float32  C-alpha coordinates, for the equivariant architecture.
``packing``      (N, P)  float32  the packing descriptors (``PACKING_COLUMNS``), all from solvent accessibility
                                  and neighbour geometry: no Voronoi tessellation is used.
``node_dev``     (N,)    float32  distance of each residue from its native position after superposing chain 1.
``edge_native``  (E,)    uint8    per graph edge (original contact order, before the undirected duplication),
                                  1 when that residue pair is also in contact in the native structure.

Group attributes: ``n_native_contacts`` (cross-chain residue pairs in contact in the native), ``fnat``,
``irmsd`` (over interface residues), ``lrmsd`` (chain 2 after superposing chain 1).
"""
from __future__ import annotations

import gzip
import numpy as np
from scipy.spatial import cKDTree

AA3TO1 = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E', 'GLY': 'G',
          'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S',
          'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V', 'MSE': 'M', 'SEC': 'C', 'PYL': 'K'}
VDW = {'C': 1.70, 'N': 1.55, 'O': 1.52, 'S': 1.80, 'P': 1.80, 'SE': 1.90}
APOLAR_ELEMENTS = ('C', 'S', 'SE')
# Charged atom names used for the salt-bridge count (side-chain termini only).
CATIONIC = {('ARG', 'NH1'), ('ARG', 'NH2'), ('ARG', 'NE'), ('LYS', 'NZ'), ('HIS', 'ND1'), ('HIS', 'NE2')}
ANIONIC = {('ASP', 'OD1'), ('ASP', 'OD2'), ('GLU', 'OE1'), ('GLU', 'OE2')}

PACKING_COLUMNS = ('dsasa_total', 'dsasa_apolar', 'dsasa_polar', 'burial_asymmetry',
                   'shell4', 'shell6', 'shell8', 'own_neighbors',
                   'clash_count', 'clash_energy', 'hbond_count', 'saltbridge_count', 'complementarity')
# Fixed divisors applied when the features are loaded, so every column is O(1) for the network while the
# sidecar keeps interpretable units (square angstroms, counts). Chosen from the p99 of a sample of decoys.
PACKING_SCALES = (80.0, 60.0, 35.0, 1.0, 13.0, 110.0, 320.0, 1300.0, 2.0, 0.5, 2.0, 1.0, 1.0)

CONTACT_CUTOFF = 5.0        # heavy-atom distance defining a residue-residue contact, as in DockQ's Fnat
INTERFACE_CUTOFF = 10.0     # interface residues for iRMSD, as in DockQ


class Structure:
    """Heavy atoms of a PDB, grouped into residues in file order."""

    __slots__ = ('xyz', 'element', 'radius', 'atom_residue', 'atom_name', 'res_chain', 'res_name', 'res_ca',
                 'res_atom_slices', 'sequence')

    def __init__(self, lines):
        xyz, element, atom_name, atom_residue = [], [], [], []
        res_chain, res_name, res_ca = [], [], []
        current, index = None, -1
        for line in lines:
            if not (line.startswith('ATOM') or line.startswith('HETATM')):
                continue
            name = line[12:16].strip()
            el = (line[76:78].strip() or name[:1]).upper()
            if el == 'H' or el == 'D' or (not line[76:78].strip() and name[:1] in 'HD' and name[:2] != 'HG'):
                continue                                    # heavy atoms only; SASA and contacts ignore hydrogens
            resname = line[17:20].strip()
            if resname not in AA3TO1:
                continue
            key = (line[21], line[22:27])
            if key != current:
                current, index = key, index + 1
                res_chain.append(line[21])
                res_name.append(resname)
                res_ca.append(-1)
            if name == 'CA':
                res_ca[index] = len(xyz)
            xyz.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
            element.append(el)
            atom_name.append(name)
            atom_residue.append(index)
        if not xyz:
            raise ValueError('no protein heavy atoms found')
        self.xyz = np.asarray(xyz, dtype=np.float64)
        self.element = np.asarray(element)
        self.radius = np.asarray([VDW.get(e, 1.70) for e in element], dtype=np.float64)
        self.atom_residue = np.asarray(atom_residue, dtype=np.int64)
        self.atom_name = np.asarray(atom_name)
        self.res_chain = np.asarray(res_chain)
        self.res_name = np.asarray(res_name)
        self.res_ca = np.asarray(res_ca, dtype=np.int64)
        if (self.res_ca < 0).any():
            raise ValueError('every residue must have a CA atom')
        order = np.argsort(self.atom_residue, kind='stable')
        if not np.array_equal(order, np.arange(len(order))):
            raise ValueError('atoms are not grouped by residue')
        starts = np.searchsorted(self.atom_residue, np.arange(len(res_chain)))
        ends = np.append(starts[1:], len(self.atom_residue))
        self.res_atom_slices = list(zip(starts.tolist(), ends.tolist()))
        self.sequence = ''.join(AA3TO1[r] for r in self.res_name)

    def __len__(self):
        return len(self.res_name)

    @property
    def ca(self):
        return self.xyz[self.res_ca]

    def chain_index(self):
        """0 for the first chain in file order, 1 for the second, ... (the graph's chain column order)."""
        names = list(dict.fromkeys(self.res_chain.tolist()))
        lookup = {name: i for i, name in enumerate(names)}
        return np.asarray([lookup[c] for c in self.res_chain], dtype=np.int64)


def reorder_chains(lines, order):
    """The same PDB lines with their chains emitted in ``order`` (a list of chain ids)."""
    groups = {}
    for line in lines:
        if line.startswith('ATOM') or line.startswith('HETATM'):
            groups.setdefault(line[21], []).append(line)
    return [line for chain in order for line in groups.get(chain, [])]


def align_native_chains(native_lines, native, model):
    """The native with its chains in the model's chain order.

    Some native files list the two chains in the opposite order to the models, which makes the
    residue-by-residue comparison in ``native_reference`` fail although the structures hold the same
    residues. Reordering is only accepted when it makes the sequences agree exactly.
    """
    if native.sequence == model.sequence:
        return native
    order = list(dict.fromkeys(model.res_chain.tolist()))
    if sorted(order) != sorted(set(native.res_chain.tolist())):
        return native
    try:
        candidate = read_pdb(reorder_chains(native_lines, order))
    except ValueError:
        return native
    return candidate if candidate.sequence == model.sequence else native


def read_pdb(path_or_text):
    if isinstance(path_or_text, (list, tuple)):
        return Structure(path_or_text)
    text = path_or_text
    if not isinstance(text, str):
        raise TypeError('expected a path, text or a list of lines')
    if text.endswith('.pdb') or text.endswith('.pdb.gz') or text.endswith('.ent'):
        opener = gzip.open if text.endswith('.gz') else open
        with opener(text, 'rt') as handle:
            return Structure(handle.readlines())
    return Structure(text.splitlines())


def align_nodes(structure, node_reference):
    """Check that the structure's residues are the graph's nodes, in the same order.

    ``node_reference`` is the graph's (index, chain, one-letter) table. The graph numbers chains 1, 2, ... in
    the order they appear in the file, which is how ``Structure.chain_index`` numbers them, so the check is a
    straight comparison of the chain pattern and the one-letter sequence.
    """
    reference = np.asarray(node_reference).astype(str)
    if len(reference) != len(structure):
        raise ValueError(f'graph has {len(reference)} nodes, structure has {len(structure)} residues')
    if ''.join(reference[:, 2]) != structure.sequence:
        raise ValueError('graph sequence does not match the structure sequence')
    graph_chain = reference[:, 1].astype(int) - 1
    if not np.array_equal(graph_chain, structure.chain_index()):
        raise ValueError('graph chain assignment does not match the structure')
    return graph_chain


try:                                        # freesasa's C implementation when it is installed, else the fallback
    import freesasa as _freesasa
    _freesasa.setVerbosity(_freesasa.silent)
except ImportError:
    _freesasa = None


def _per_atom_sasa(xyz, radius, probe=1.4, n_points=200):
    """Shrake-Rupley per-atom solvent accessible surface area."""
    if _freesasa is not None:
        result = _freesasa.calcCoord(xyz.reshape(-1).tolist(), radius.tolist(),
                                     _freesasa.Parameters({'probe-radius': probe, 'n-points': n_points}))
        return np.asarray([result.atomArea(i) for i in range(len(radius))])
    return _shrake_rupley(xyz, radius, probe, n_points)


def _shrake_rupley(xyz, radius, probe=1.4, n_points=200):
    """Pure-numpy fallback, so a cluster job needs no extra dependency."""
    golden = np.pi * (3 - np.sqrt(5.0))
    k = np.arange(n_points, dtype=np.float64)
    z = 1 - (2 * k + 1) / n_points
    r = np.sqrt(np.maximum(0.0, 1 - z * z))
    sphere = np.stack((np.cos(golden * k) * r, np.sin(golden * k) * r, z), axis=1)
    extended = radius + probe
    tree = cKDTree(xyz)
    neighbours = tree.query_ball_point(xyz, r=2 * extended.max(), return_sorted=False)
    areas = np.empty(len(xyz))
    for i, nb in enumerate(neighbours):
        nb = np.asarray([j for j in nb if j != i], dtype=np.int64)
        points = xyz[i] + extended[i] * sphere
        if len(nb):
            close = nb[np.linalg.norm(xyz[nb] - xyz[i], axis=1) < extended[i] + extended[nb]]
            if len(close):
                d2 = ((points[:, None, :] - xyz[close][None, :, :]) ** 2).sum(-1)
                buried = (d2 < (extended[close] ** 2)[None, :]).any(axis=1)
            else:
                buried = np.zeros(n_points, dtype=bool)
        else:
            buried = np.zeros(n_points, dtype=bool)
        areas[i] = 4 * np.pi * extended[i] ** 2 * (~buried).mean()
    return areas


def _residue_sums(values, atom_residue, n_residues, mask=None):
    v = values if mask is None else np.where(mask, values, 0.0)
    return np.bincount(atom_residue, weights=v, minlength=n_residues)


def packing_features(structure, chain_index, sasa_points=200):
    """The ``PACKING_COLUMNS`` descriptors, per residue."""
    n = len(structure)
    atom_chain = chain_index[structure.atom_residue]
    apolar = np.isin(structure.element, APOLAR_ELEMENTS)

    complex_sasa = _per_atom_sasa(structure.xyz, structure.radius, n_points=sasa_points)
    free_sasa = np.empty_like(complex_sasa)
    for c in np.unique(atom_chain):
        m = atom_chain == c
        free_sasa[m] = _per_atom_sasa(structure.xyz[m], structure.radius[m], n_points=sasa_points)
    buried = np.maximum(free_sasa - complex_sasa, 0.0)

    dsasa_total = _residue_sums(buried, structure.atom_residue, n)
    dsasa_apolar = _residue_sums(buried, structure.atom_residue, n, apolar)
    dsasa_polar = dsasa_total - dsasa_apolar
    asymmetry = np.divide(dsasa_apolar, dsasa_total, out=np.zeros(n), where=dsasa_total > 1e-6)

    tree = cKDTree(structure.xyz)
    pairs = np.asarray(sorted(tree.query_pairs(r=8.0)), dtype=np.int64).reshape(-1, 2)
    if len(pairs):
        i, j = pairs[:, 0], pairs[:, 1]
        same_residue = structure.atom_residue[i] == structure.atom_residue[j]
        pairs, i, j = pairs[~same_residue], i[~same_residue], j[~same_residue]
        distance = np.linalg.norm(structure.xyz[i] - structure.xyz[j], axis=1)
        cross = atom_chain[i] != atom_chain[j]
    else:
        i = j = distance = cross = np.zeros(0, dtype=np.int64)

    def residue_pair_count(mask, weights=None):
        """Count (or sum) atom pairs per residue, adding to both residues of the pair."""
        out = np.zeros(n)
        if not len(i):
            return out
        w = (np.ones(len(i)) if weights is None else weights)[mask]
        for side in (i[mask], j[mask]):
            out += np.bincount(structure.atom_residue[side], weights=w, minlength=n)
        return out

    shell4 = residue_pair_count(cross & (distance <= 4.0))
    shell6 = residue_pair_count(cross & (distance <= 6.0))
    shell8 = residue_pair_count(cross)
    own = residue_pair_count(~cross)

    overlap = (structure.radius[i] + structure.radius[j]) - distance if len(i) else np.zeros(0)
    clash = cross & (overlap > 0.4)
    clash_count = residue_pair_count(clash)
    clash_energy = residue_pair_count(clash, np.maximum(overlap, 0.0) ** 2)

    polar_atom = np.isin(structure.element, ('N', 'O'))
    hbond = cross & (distance <= 3.5) & polar_atom[i] & polar_atom[j]
    hbond_count = residue_pair_count(hbond)

    charge = np.zeros(len(structure.xyz), dtype=np.int8)
    names = list(zip(structure.res_name[structure.atom_residue], structure.atom_name))
    for index, key in enumerate(names):
        if key in CATIONIC:
            charge[index] = 1
        elif key in ANIONIC:
            charge[index] = -1
    salt = cross & (distance <= 4.0) & (charge[i] * charge[j] < 0) if len(i) else np.zeros(0, dtype=bool)
    saltbridge_count = residue_pair_count(salt)

    complementarity = _complementarity(structure, chain_index)
    columns = (dsasa_total, dsasa_apolar, dsasa_polar, asymmetry, shell4, shell6, shell8, own,
               clash_count, clash_energy, hbond_count, saltbridge_count, complementarity)
    return np.stack(columns, axis=1).astype(np.float32)


def _complementarity(structure, chain_index):
    """cos(angle) between a residue's outward normal and the direction to the nearest other-chain residue.

    The normal is the C-alpha's offset from the centroid of its sequence neighbourhood, which points away from
    the local surface; +1 means the residue faces its partner head-on, -1 means it faces away.
    """
    ca = structure.ca
    n = len(ca)
    out = np.zeros(n)
    if n < 3:
        return out
    window = 4
    normals = np.zeros_like(ca)
    for k in range(n):
        lo, hi = max(0, k - window), min(n, k + window + 1)
        same = chain_index[lo:hi] == chain_index[k]
        normals[k] = ca[k] - ca[lo:hi][same].mean(axis=0)
    norm = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, norm, out=np.zeros_like(normals), where=norm > 1e-6)
    for c in np.unique(chain_index):
        mine, theirs = np.flatnonzero(chain_index == c), np.flatnonzero(chain_index != c)
        if not len(theirs):
            continue
        distance, nearest = cKDTree(ca[theirs]).query(ca[mine])
        direction = ca[theirs][nearest] - ca[mine]
        length = np.linalg.norm(direction, axis=1, keepdims=True)
        direction = np.divide(direction, length, out=np.zeros_like(direction), where=length > 1e-6)
        out[mine] = (normals[mine] * direction).sum(axis=1)
    return out


def residue_contacts(structure, chain_index, cutoff=CONTACT_CUTOFF):
    """Set of cross-chain residue index pairs (i < j) with any heavy-atom pair within ``cutoff``."""
    atom_chain = chain_index[structure.atom_residue]
    pairs = cKDTree(structure.xyz).query_pairs(r=cutoff)
    contacts = set()
    for a, b in pairs:
        if atom_chain[a] != atom_chain[b]:
            ra, rb = int(structure.atom_residue[a]), int(structure.atom_residue[b])
            contacts.add((ra, rb) if ra < rb else (rb, ra))
    return contacts


def kabsch(mobile, reference):
    """Rotation and translation that best superpose ``mobile`` onto ``reference``."""
    mu_m, mu_r = mobile.mean(axis=0), reference.mean(axis=0)
    u, _, vt = np.linalg.svd((mobile - mu_m).T @ (reference - mu_r))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return rotation, mu_r - rotation @ mu_m


def native_reference(model, native, chain_index, graph_contacts):
    """Per-residue deviation from native, per-edge native-contact labels, and the DockQ ingredients.

    ``graph_contacts`` is the graph's (E, 2) contact table in its own order. The larger chain is the receptor,
    as in DockQ: it is superposed, so the remaining deviation of the ligand chain is the docking error. The
    graph's chain 1 is not always the larger one, and superposing the smaller chain inflates LRMSD.
    """
    if model.sequence != native.sequence:
        raise ValueError('model and native sequences differ')
    receptor = chain_index == (0 if (chain_index == 0).sum() >= (chain_index == 1).sum() else 1)
    rotation, translation = kabsch(model.ca[receptor], native.ca[receptor])
    aligned = model.ca @ rotation.T + translation
    deviation = np.linalg.norm(aligned - native.ca, axis=1)
    # The same displacement written in the model's own frame: what an equivariant network should output for
    # this pose, and what rotating the input rotates with. Its norm is the deviation above.
    target_shift = (native.ca - translation) @ rotation - model.ca

    native_contacts = residue_contacts(native, chain_index)
    edge_native = np.zeros(len(graph_contacts), dtype=np.uint8)
    for k, (a, b) in enumerate(np.asarray(graph_contacts, dtype=np.int64)):
        pair = (int(a), int(b)) if a < b else (int(b), int(a))
        if pair in native_contacts:
            edge_native[k] = 1

    model_contacts = residue_contacts(model, chain_index)
    fnat = len(model_contacts & native_contacts) / max(len(native_contacts), 1)
    interface = np.zeros(len(model), dtype=bool)
    for a, b in native_contacts if native_contacts else ():
        interface[a] = interface[b] = True
    for a, b in residue_contacts(native, chain_index, INTERFACE_CUTOFF):
        interface[a] = interface[b] = True
    if interface.any():
        r_i, t_i = kabsch(model.ca[interface], native.ca[interface])
        irmsd = float(np.sqrt((np.linalg.norm(model.ca[interface] @ r_i.T + t_i - native.ca[interface], axis=1) ** 2).mean()))
    else:
        irmsd = float('nan')
    ligand = ~receptor
    lrmsd = float(np.sqrt((deviation[ligand] ** 2).mean())) if ligand.any() else float('nan')
    return dict(node_dev=deviation.astype(np.float32), target_shift=target_shift.astype(np.float32),
                edge_native=edge_native, fnat=float(fnat),
                irmsd=irmsd, lrmsd=lrmsd, n_native_contacts=len(native_contacts))


# The targets whose stored target_scores/DockQ is incompatible with its own geometry: the label is
# monotonically compressed, capping at 0.42-0.54 where the structures put the best poses at 0.88-0.95, and
# solving DockQ for the implied Fnat gives a negative number. gate_run/NEXT_GEN.md has the evidence. These
# are the only targets whose labels are worth replacing: elsewhere the stored and recomposed labels agree to
# about 0.001, and on 1fle and 3sgb the recomposition is the less accurate of the two, because the RMSDs here
# are over C-alpha atoms where DockQ's iRMSD is over the backbone.
BROKEN_DOCKQ_LABEL_TARGETS = ('1fc2', '1us7', '2bkr', '2wmp', '4je3')


def scale_rms(value, d):
    """DockQ's RMS scaling, 1 / (1 + (x/d)^2)."""
    return 1.0 / (1.0 + (value / d) ** 2)


def dockq_from_parts(fnat, irmsd, lrmsd):
    """DockQ as defined by Basu & Wallner (2016): the mean of Fnat and the two scaled RMS terms."""
    return (fnat + scale_rms(irmsd, 1.5) + scale_rms(lrmsd, 8.5)) / 3.0
