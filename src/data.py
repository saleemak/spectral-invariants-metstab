"""Load and deduplicate the curated ChEMBL metabolic stability sets.

Source: Wojtuch, Jankowski & Podlewska (2021), J. Cheminform. 13, 74.
https://doi.org/10.1186/s13321-021-00542-y
Data files are fetched from the metstab-shap repository.
"""
import io
import numpy as np
import pandas as pd
import requests
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

BASE = "https://raw.githubusercontent.com/gmum/metstab-shap/master/data"
PARTS = {
    "human": [f"human_random_1821-fold-{i}.csv" for i in range(1, 6)]
             + ["human_random_1821-test.csv"],
    "rat":   [f"rat_random_1960-fold-{i}.csv" for i in range(1, 6)]
             + ["rat_random_1960-test.csv"],
}


def load(species, cache_dir=None):
    """Return a deduplicated DataFrame with columns smiles, y (log10(score+0.1))."""
    frames = []
    for name in PARTS[species]:
        if cache_dir is not None:
            path = f"{cache_dir}/{name}"
            try:
                frames.append(pd.read_csv(path))
                continue
            except FileNotFoundError:
                pass
        r = requests.get(f"{BASE}/{name}", timeout=60)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        if cache_dir is not None:
            df.to_csv(f"{cache_dir}/{name}", index=False)
        frames.append(df)

    df = pd.concat(frames, ignore_index=True)
    smi_col = [c for c in df.columns if c.lower() in ("smiles", "canonical_smiles")][0]
    y_col = [c for c in df.columns if "stab" in c.lower() or c.lower() == "y"][0]

    canon = []
    for s in df[smi_col]:
        m = Chem.MolFromSmiles(str(s))
        canon.append(Chem.MolToSmiles(m) if m is not None else None)
    df["smiles"] = canon
    df = df.dropna(subset=["smiles"]).drop_duplicates("smiles")

    df["y"] = np.log10(pd.to_numeric(df[y_col], errors="coerce") + 0.1)
    return df.dropna(subset=["y"])[["smiles", "y"]].reset_index(drop=True)
