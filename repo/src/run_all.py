"""Rebuild the descriptor tables and the main descriptor-arm comparison.

    python src/run_all.py            # human and rat, 10 scaffold splits
    python src/run_all.py --quick    # human only, 3 splits

Writes cache/desc_{species}.pkl and results/reproduction.csv. The full study
also includes the GIN arm, the 500-draw permutation null, hyperparameter
selection, nested feature selection and the graded-shift sweep; the published
outputs of those are in results/ and are redrawn by src/figures.py.
"""
import argparse, os, pickle
import numpy as np
import pandas as pd

from data import load
from descriptors import build_table, SPEC, SIZE, TOPO
from splits import scaffold_groups, group_split, scaffold_overlap, random_groups
from evaluate import fit_score, ARMS, paired_comparison

CACHE = os.environ.get("MS_CACHE", "cache")


def table_for(species):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"desc_{species}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    df = load(species, cache_dir=CACHE)
    tab = build_table(df["smiles"].tolist(), df["y"].tolist())
    pickle.dump(tab, open(path, "wb"))
    return tab


def main(quick=False):
    os.makedirs("results", exist_ok=True)
    species = ["human"] if quick else ["human", "rat"]
    n_rep = 3 if quick else 10
    rows = []

    for sp in species:
        tab = table_for(sp)
        smi = tab["smiles"].values if "smiles" in tab else tab["_smiles"].values
        y = tab["y"].values if "y" in tab else np.log10(tab["_y"].values + 0.1)
        groups = {"scaffold": scaffold_groups(list(smi)),
                  "random": random_groups(len(smi))}

        print(f"{sp}: {len(smi)} molecules, "
              f"{len(set(groups['scaffold']))} scaffolds")

        for regime, g in groups.items():
            for rep in range(n_rep):
                tr, te = group_split(g, seed=rep)
                ov = scaffold_overlap(smi[tr], smi[te])
                for arm, cols in ARMS.items():
                    X = tab[cols].values
                    rows.append(dict(species=sp, split=regime, rep=rep, arm=arm,
                                     spearman=fit_score(X[tr], y[tr], X[te], y[te]),
                                     scaffold_overlap=ov))

    out = pd.DataFrame(rows)
    out.to_csv("results/reproduction.csv", index=False)

    print("\nmean Spearman by arm and split regime")
    print(out.pivot_table(index="arm", columns=["species", "split"],
                          values="spearman").round(3).to_string())

    for sp in species:
        s = out[(out.species == sp) & (out.split == "scaffold")]
        a = s[s.arm == "size+topo"].sort_values("rep").spearman.values
        b = s[s.arm == "size+topo+invariants"].sort_values("rep").spearman.values
        c = paired_comparison(a, b)
        print(f"\n{sp} scaffold split, increment from the invariant block: "
              f"{c['mean_gain']:+.3f}  ({c['wins']}/{c['n']} splits, "
              f"min {c['min_gain']:+.3f})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    main(**vars(p.parse_args()))
