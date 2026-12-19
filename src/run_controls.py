"""Re-run the control analyses on the released partitions.

    python src/run_controls.py --stage tune     # per-arm hyperparameter selection
    python src/run_controls.py --stage perm     # 500-draw permutation null
    python src/run_controls.py --stage nested   # nested forward selection
    python src/run_controls.py --stage shift    # graded applicability-domain sweep
    python src/run_controls.py --stage augment  # descriptors on top of ECFP4, + importance
"""
import argparse, os, pickle
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

from descriptors import SPEC, SIZE, TOPO
from splits import scaffold_groups, group_split
from evaluate import fit_score, ecfp4, CFG, paired_comparison
from selection import nested_forward

CACHE = os.environ.get("MS_CACHE", "cache")
N_REP = 10
GRID = [dict(max_iter=m, learning_rate=lr, max_leaf_nodes=n, random_state=1)
        for m in (200, 400) for lr in (0.05, 0.1) for n in (15, 31)]
ARMS = {"size + topological": SIZE + TOPO, "size + topo + spectral": SIZE + TOPO + SPEC}


def load(sp):
    t = pickle.load(open(os.path.join(CACHE, f"desc_{sp}.pkl"), "rb"))
    smi = t["smiles"].values if "smiles" in t else t["_smiles"].values
    y = t["y"].values if "y" in t else np.log10(t["_y"].values + 0.1)
    return t, smi, y, scaffold_groups(list(smi))


def stage_tune():
    rows = []
    for sp in ("human", "rat"):
        t, smi, y, g = load(sp)
        itr, ite = group_split(g, seed=99)          # inner validation split
        for arm, cols in ARMS.items():
            X = t[cols].values
            best = max(GRID, key=lambda c: fit_score(X[itr], y[itr], X[ite], y[ite], cfg=c))
            for rep in range(N_REP):
                tr, te = group_split(g, seed=rep)
                rows.append(dict(species=sp, arm=arm, rep=rep,
                                 spearman=fit_score(X[tr], y[tr], X[te], y[te], cfg=best),
                                 max_iter=best["max_iter"], learning_rate=best["learning_rate"],
                                 max_leaf_nodes=best["max_leaf_nodes"]))
            print(f"  {sp} {arm}: {best['max_iter']}/{best['learning_rate']}/{best['max_leaf_nodes']}", flush=True)
    return pd.DataFrame(rows)


def stage_perm(n_draws=500):
    rows = []
    for sp in ("human", "rat"):
        t, smi, y, g = load(sp)
        tr, te = group_split(g, seed=0)
        for arm, cols in ARMS.items():
            X = t[cols].values
            real = fit_score(X[tr], y[tr], X[te], y[te])
            rng = np.random.default_rng(0)
            null = np.array([fit_score(X[tr], yp[tr], X[te], yp[te])
                             for yp in (rng.permutation(y) for _ in range(n_draws))])
            rows.append(dict(species=sp, arm=arm, real=real, null_mean=null.mean(),
                             null_sd=null.std(), null_max=null.max(),
                             p=(1 + (null >= real).sum()) / (1 + n_draws), n_draws=n_draws))
            print(f"  {sp} {arm}: real {real:.3f} null {null.mean():.3f}+-{null.std():.3f} max {null.max():.3f}", flush=True)
    return pd.DataFrame(rows)


def stage_nested():
    rows = []
    for sp in ("human", "rat"):
        t, smi, y, g = load(sp)
        Xb, Xp = t[SIZE + TOPO].values, t[SPEC].values
        for rep in range(N_REP):
            tr, te = group_split(g, seed=rep)
            names, scores = nested_forward(Xb, Xp, y, g, tr, te, SPEC, max_k=5, seed=rep)
            rows.append(dict(species=sp, rep=rep, k=0,
                             outer_rho=fit_score(Xb[tr], y[tr], Xb[te], y[te]), feature=""))
            for k, (nm, s) in enumerate(zip(names, scores), start=1):
                rows.append(dict(species=sp, rep=rep, k=k, outer_rho=s, feature=nm))
            Xf = np.hstack([Xb, Xp])
            rows.append(dict(species=sp, rep=rep, k=19,
                             outer_rho=fit_score(Xf[tr], y[tr], Xf[te], y[te]), feature="all"))
            print(f"  {sp} rep {rep}: first={names[0]}", flush=True)
    return pd.DataFrame(rows)


def stage_shift():
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rows = []
    for sp in ("human", "rat"):
        t, smi, y, g = load(sp)
        fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smi]
        Xa, Xb = t[SIZE + TOPO].values, t[SIZE + TOPO + SPEC].values
        for rep in range(N_REP):
            tr, te = group_split(g, seed=rep)
            trf = [fps[i] for i in np.where(tr)[0]]
            d = np.array([1.0 - max(DataStructs.BulkTanimotoSimilarity(fps[i], trf))
                          for i in np.where(te)[0]])
            ma = HistGradientBoostingRegressor(**CFG).fit(Xa[tr], y[tr]).predict(Xa[te])
            mb = HistGradientBoostingRegressor(**CFG).fit(Xb[tr], y[tr]).predict(Xb[te])
            yt = y[te]
            edges = np.quantile(d, [0, .2, .4, .6, .8, 1.0])
            for b in range(5):
                lo, hi = edges[b], edges[b + 1]
                m = (d >= lo) & (d <= hi if b == 4 else d < hi)
                if m.sum() < 20:
                    continue
                ra = spearmanr(ma[m], yt[m]).statistic
                rb = spearmanr(mb[m], yt[m]).statistic
                rows.append(dict(species=sp, rep=rep, bin=b, dist_mid=float(d[m].mean()),
                                 base=float(ra), augmented=float(rb),
                                 increment=float(rb - ra), n=int(m.sum())))
        print(f"  {sp} done", flush=True)
    return pd.DataFrame(rows)


def stage_augment():
    rows, imp = [], []
    for sp in ("human", "rat"):
        t, smi, y, g = load(sp)
        F = ecfp4(list(smi))
        blocks = {"ECFP4": None, "ECFP4 + size/topo": SIZE + TOPO,
                  "ECFP4 + spectral": SPEC, "ECFP4 + all": SIZE + TOPO + SPEC}
        for rep in range(N_REP):
            tr, te = group_split(g, seed=rep)
            for name, cols in blocks.items():
                X = F if cols is None else np.hstack([F, np.nan_to_num(t[cols].values)])
                rows.append(dict(species=sp, rep=rep, arm=name,
                                 spearman=fit_score(X[tr], y[tr], X[te], y[te])))
        # out-of-fold permutation importance over the full descriptor block
        cols = SIZE + TOPO + SPEC
        X = t[cols].values
        for rep in range(N_REP):
            tr, te = group_split(g, seed=rep)
            m = HistGradientBoostingRegressor(**CFG).fit(X[tr], y[tr])
            base = spearmanr(m.predict(X[te]), y[te]).statistic
            rng = np.random.default_rng(rep)
            for j, c in enumerate(cols):
                Xp = X[te].copy(); Xp[:, j] = rng.permutation(Xp[:, j])
                imp.append(dict(species=sp, rep=rep, feature=c,
                                drop=float(base - spearmanr(m.predict(Xp), y[te]).statistic)))
        print(f"  {sp} done", flush=True)
    pd.DataFrame(imp).to_csv("results/permutation_importance_new.csv", index=False)
    return pd.DataFrame(rows)


def main(stage):
    os.makedirs("results", exist_ok=True)
    df = {"tune": stage_tune, "perm": stage_perm, "nested": stage_nested,
          "shift": stage_shift, "augment": stage_augment}[stage]()
    df.to_csv(f"results/stage_{stage}.csv", index=False)
    print(f"wrote results/stage_{stage}.csv", df.shape)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True,
                   choices=["tune", "perm", "nested", "shift", "augment"])
    main(p.parse_args().stage)
