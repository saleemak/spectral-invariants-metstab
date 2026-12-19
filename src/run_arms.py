"""Regenerate the full descriptor-arm comparison (results/splits_all.csv).

Stages, run one at a time so each finishes inside a single session:

    python src/run_arms.py --stage desc    # 7 descriptor blocks, 3 regimes
    python src/run_arms.py --stage ecfp    # ECFP4 fingerprint baseline
    python src/run_arms.py --stage gin     # GIN graph neural network
    python src/run_arms.py --stage merge   # combine into results/splits_all.csv

Each stage appends to results/stage_<name>.csv, so an interrupted run resumes
by re-running the stage.
"""
import argparse, os, pickle
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

from descriptors import SPEC, SIZE, TOPO, SIZE_ORTH
from splits import scaffold_groups, group_split, scaffold_overlap, random_groups, cluster_groups
from evaluate import fit_score, ecfp4, CFG
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

CACHE = os.environ.get("MS_CACHE", "cache")
N_REP, N_REP_GIN = 10, 5

BLOCKS = {
    "size only":                   SIZE,
    "topological counts":          TOPO,
    "size + topological":          SIZE + TOPO,
    "spectral/entropic":           SPEC,
    "size-orthogonal spectral":    SIZE_ORTH,
    "size + topo + orth-spectral": SIZE + TOPO + SIZE_ORTH,
    "size + topo + spectral":      SIZE + TOPO + SPEC,
}


def load_table(sp):
    tab = pickle.load(open(os.path.join(CACHE, f"desc_{sp}.pkl"), "rb"))
    smi = tab["smiles"].values if "smiles" in tab else tab["_smiles"].values
    y = tab["y"].values if "y" in tab else np.log10(tab["_y"].values + 0.1)
    return tab, smi, y


def regimes_for(tab, smi):
    Xall = tab[SIZE + TOPO + SPEC].values
    return {"random":   random_groups(len(smi)),
            "scaffold": scaffold_groups(list(smi)),
            "cluster":  cluster_groups(Xall, k=50, seed=0)}


def score_both(Xtr, ytr, Xte, yte):
    out = {}
    for name, mdl in (("gbt", HistGradientBoostingRegressor(**CFG)),
                      ("ridge", Ridge(alpha=1.0))):
        if name == "ridge":
            sc = StandardScaler().fit(np.nan_to_num(Xtr))
            a, b = sc.transform(np.nan_to_num(Xtr)), sc.transform(np.nan_to_num(Xte))
        else:
            a, b = Xtr, Xte
        mdl.fit(a, ytr)
        p = mdl.predict(b)
        out[name] = (float(spearmanr(p, yte).statistic), float(r2_score(yte, p)))
    return out


def stage_desc():
    rows = []
    for sp in ("human", "rat"):
        tab, smi, y = load_table(sp)
        for regime, g in regimes_for(tab, smi).items():
            for rep in range(N_REP):
                tr, te = group_split(g, seed=rep)
                ov = scaffold_overlap(smi[tr], smi[te])
                for arm, cols in BLOCKS.items():
                    X = tab[cols].values
                    for model, (rho, r2) in score_both(X[tr], y[tr], X[te], y[te]).items():
                        rows.append(dict(split=regime, rep=rep, arm=arm, model=model,
                                         spearman=rho, r2=r2, scaffold_overlap=ov,
                                         species=sp, n_test=int(te.sum())))
            print(f"  {sp} {regime} done", flush=True)
    return pd.DataFrame(rows)


def stage_ecfp():
    rows = []
    for sp in ("human", "rat"):
        tab, smi, y = load_table(sp)
        F = ecfp4(list(smi))
        print(f"  {sp} fingerprints: {F.shape}", flush=True)
        for regime, g in regimes_for(tab, smi).items():
            for rep in range(N_REP):
                tr, te = group_split(g, seed=rep)
                ov = scaffold_overlap(smi[tr], smi[te])
                m = HistGradientBoostingRegressor(**CFG).fit(F[tr], y[tr])
                p = m.predict(F[te])
                rows.append(dict(split=regime, rep=rep, arm="ECFP4", model="gbt",
                                 spearman=float(spearmanr(p, y[te]).statistic),
                                 r2=float(r2_score(y[te], p)), scaffold_overlap=ov,
                                 species=sp, n_test=int(te.sum())))
            print(f"  {sp} {regime} done", flush=True)
    return pd.DataFrame(rows)


def stage_gin():
    import torch
    from gnn import mol_to_graph, collate, GIN
    rows = []
    for sp in ("human", "rat"):
        tab, smi, y = load_table(sp)
        graphs, keep = [], []
        for i, s in enumerate(smi):
            gph = mol_to_graph(s)
            if gph is not None:
                graphs.append(gph); keep.append(i)
        keep = np.array(keep); yk = y[keep]; smik = smi[keep]
        nin = graphs[0][0].shape[1]
        gr = regimes_for(tab, smi)
        for regime in ("scaffold", "cluster"):
            g = gr[regime][keep]
            for rep in range(N_REP_GIN):
                tr, te = group_split(g, seed=rep)
                torch.manual_seed(rep)
                net = GIN(nin); opt = torch.optim.Adam(net.parameters(), lr=1e-3)
                idx = np.where(tr)[0]
                yt = torch.tensor(yk[tr], dtype=torch.float)
                for epoch in range(100):
                    perm = np.random.default_rng(epoch).permutation(len(idx))
                    for b0 in range(0, len(idx), 128):
                        sel = perm[b0:b0 + 128]
                        x, ei, bt = collate([graphs[idx[k]] for k in sel])
                        opt.zero_grad()
                        loss = ((net(x, ei, bt) - yt[sel]) ** 2).mean()
                        loss.backward(); opt.step()
                net.eval()
                with torch.no_grad():
                    ti = np.where(te)[0]
                    preds = []
                    for b0 in range(0, len(ti), 256):
                        x, ei, bt = collate([graphs[k] for k in ti[b0:b0 + 256]])
                        preds.append(net(x, ei, bt).numpy())
                    p = np.concatenate(preds)
                rows.append(dict(split=regime, rep=rep, arm="GIN (graph NN)", model="gin",
                                 spearman=float(spearmanr(p, yk[te]).statistic),
                                 r2=float(r2_score(yk[te], p)),
                                 scaffold_overlap=scaffold_overlap(smik[tr], smik[te]),
                                 species=sp, n_test=int(te.sum())))
                print(f"  {sp} {regime} rep {rep} rho={rows[-1]['spearman']:.3f}", flush=True)
    return pd.DataFrame(rows)


def main(stage):
    os.makedirs("results", exist_ok=True)
    if stage == "merge":
        parts = [pd.read_csv(f"results/stage_{s}.csv") for s in ("desc", "ecfp", "gin")]
        out = pd.concat(parts, ignore_index=True)
        out.to_csv("results/splits_all.csv", index=False)
        print("wrote results/splits_all.csv", out.shape)
        return
    df = {"desc": stage_desc, "ecfp": stage_ecfp, "gin": stage_gin}[stage]()
    df.to_csv(f"results/stage_{stage}.csv", index=False)
    print(f"wrote results/stage_{stage}.csv", df.shape)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["desc", "ecfp", "gin", "merge"])
    main(p.parse_args().stage)
