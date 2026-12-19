"""Descriptor arms, baselines, paired comparison and the permutation null."""
import numpy as np
from scipy.stats import spearmanr, wilcoxon
from sklearn.ensemble import HistGradientBoostingRegressor
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from descriptors import SPEC, SIZE, TOPO, SIZE_ORTH

CFG = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=1)

ARMS = {
    "size":                 SIZE,
    "size+topo":            SIZE + TOPO,
    "size+topo+invariants": SIZE + TOPO + SPEC,
    "invariants only":      SPEC,
    "size-orthogonal":      SIZE_ORTH,
}


def fit_score(Xtr, ytr, Xte, yte, cfg=None):
    model = HistGradientBoostingRegressor(**(cfg or CFG))
    model.fit(Xtr, ytr)
    return float(spearmanr(model.predict(Xte), yte).statistic)


def ecfp4(smiles_list, n_bits=2048, radius=2):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    out = np.zeros((len(smiles_list), n_bits), np.uint8)
    for i, s in enumerate(smiles_list):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            out[i] = np.frombuffer(
                gen.GetFingerprintAsNumPy(m).tobytes(), np.uint8)[:n_bits]
    return out


def paired_comparison(a, b):
    """Per-split increment of b over a: mean, wins, min, Wilcoxon p."""
    a, b = np.asarray(a), np.asarray(b)
    d = b - a
    p = float(wilcoxon(a, b).pvalue) if len(a) > 5 else float("nan")
    return dict(mean_gain=float(d.mean()), wins=int((d > 0).sum()),
                n=len(d), min_gain=float(d.min()), wilcoxon_p=p)


def permutation_null(X, y, train, test, n_draws=500, seed=0):
    """Shuffle labels with features and partition fixed."""
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_draws):
        yp = rng.permutation(y)
        null.append(fit_score(X[train], yp[train], X[test], yp[test]))
    null = np.asarray(null)
    real = fit_score(X[train], y[train], X[test], y[test])
    p = (1 + (null >= real).sum()) / (1 + len(null))
    return dict(real=real, null_mean=float(null.mean()), null_sd=float(null.std()),
                null_max=float(null.max()), p=float(p))
