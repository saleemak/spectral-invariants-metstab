"""Spectral, entropic and classical descriptors from the molecular graph.

All invariants are defined in Section 2 of the manuscript. Hydrogens are
suppressed and bond orders are not weighted.
"""
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors, rdmolops

RDLogger.DisableLog("rdApp.*")

SPEC = ["vn_entropy", "vn_entropy_norm", "graph_energy_n", "spectral_radius",
        "fiedler", "lap_spread", "estrada_n", "shannon_degree", "shannon_rank",
        "shannon_dist", "randic"] + [f"{a}_moment_{k}" for a in ("adj", "lap")
                                     for k in (2, 3, 4, 5)]
SIZE = ["heavy_atoms", "mol_wt", "n_bonds"]
TOPO = ["zagreb1", "zagreb2", "wiener", "n_rings", "n_arom_rings", "n_rotb", "frac_csp3"]
SIZE_ORTH = ["adj_moment_2", "adj_moment_3", "adj_moment_5",
             "graph_energy_n", "shannon_degree"]


def _H(counts):
    """Shannon entropy in bits of a class-count vector."""
    c = counts[counts > 0].astype(float)
    if c.size == 0:
        return 0.0
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def descriptors_for(smiles):
    """Return a dict of all descriptors for one SMILES, or None if unparseable."""
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    n = m.GetNumAtoms()
    if n < 3:
        return None

    A = np.asarray(rdmolops.GetAdjacencyMatrix(m), float)
    deg = A.sum(1)
    L = np.diag(deg) - A
    ev_a = np.linalg.eigvalsh(A)
    ev_l = np.linalg.eigvalsh(L)

    # von Neumann entropy: Laplacian scaled by its trace as a density matrix
    rho = ev_l / ev_l.sum()
    rp = rho[rho > 1e-12]
    vn = float(-(rp * np.log2(rp)).sum())

    D = np.asarray(rdmolops.GetDistanceMatrix(m))
    iu = np.triu_indices(n, 1)
    dist_vals = D[iu].astype(int)

    ranks = np.fromiter(Chem.CanonicalRankAtoms(m, breakTies=False), int, n)

    nz = deg > 0
    randic = float((1.0 / np.sqrt(np.outer(deg, deg)[np.where(A > 0)])).sum() / 2.0) \
        if nz.any() else 0.0

    d = {
        "vn_entropy": vn,
        "vn_entropy_norm": vn / np.log2(n) if n > 1 else 0.0,
        "graph_energy_n": float(np.abs(ev_a).sum() / n),
        "spectral_radius": float(ev_a.max()),
        "fiedler": float(np.sort(ev_l)[1]) if n > 1 else 0.0,
        "lap_spread": float(ev_l.max() - np.sort(ev_l)[1]) if n > 1 else 0.0,
        "estrada_n": float(np.log(np.exp(ev_a).sum()) / np.log(n)) if n > 1 else 0.0,
        "shannon_degree": _H(np.unique(deg.astype(int), return_counts=True)[1]),
        "shannon_rank": _H(np.unique(ranks, return_counts=True)[1]),
        "shannon_dist": _H(np.unique(dist_vals, return_counts=True)[1]),
        "randic": randic,
        "heavy_atoms": float(n),
        "mol_wt": float(Descriptors.MolWt(m)),
        "n_bonds": float(m.GetNumBonds()),
        "zagreb1": float((deg ** 2).sum()),
        "zagreb2": float(sum(deg[b.GetBeginAtomIdx()] * deg[b.GetEndAtomIdx()]
                             for b in m.GetBonds())),
        "wiener": float(D[iu].sum()),
        "n_rings": float(rdMolDescriptors.CalcNumRings(m)),
        "n_arom_rings": float(rdMolDescriptors.CalcNumAromaticRings(m)),
        "n_rotb": float(rdMolDescriptors.CalcNumRotatableBonds(m)),
        "frac_csp3": float(rdMolDescriptors.CalcFractionCSP3(m)),
    }
    for k in (2, 3, 4, 5):
        d[f"adj_moment_{k}"] = float((ev_a ** k).sum() / n)
        d[f"lap_moment_{k}"] = float((ev_l ** k).sum() / n)
    return d


def build_table(smiles_list, targets):
    """Compute descriptors for a list of SMILES. Returns a DataFrame."""
    rows = []
    for smi, y in zip(smiles_list, targets):
        d = descriptors_for(smi)
        if d is None:
            continue
        d["smiles"] = smi
        d["y"] = y
        rows.append(d)
    return pd.DataFrame(rows)
