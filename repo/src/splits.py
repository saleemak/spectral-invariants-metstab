"""Random, Bemis-Murcko scaffold and descriptor-cluster partitions.

Each regime holds out 20% of molecules with whole groups withheld.
"""
import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def scaffold_of(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return ""
    return MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)


def group_split(groups, seed, test_frac=0.2):
    """Hold out whole groups until test_frac of molecules is reached."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    uniq = rng.permutation(np.unique(groups))
    n_target = int(len(groups) * test_frac)
    test_mask = np.zeros(len(groups), bool)
    for g in uniq:
        if test_mask.sum() >= n_target:
            break
        test_mask |= (groups == g)
    return ~test_mask, test_mask


def random_groups(n):
    return np.arange(n)


def scaffold_groups(smiles_list):
    return np.array([scaffold_of(s) for s in smiles_list])


def cluster_groups(X, k=50, seed=0):
    """KMeans on standardised descriptors; whole clusters are withheld."""
    Xs = StandardScaler().fit_transform(np.nan_to_num(X))
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Xs)


def scaffold_overlap(smiles_train, smiles_test):
    """Fraction of test molecules sharing a scaffold with the training set."""
    tr = {scaffold_of(s) for s in smiles_train}
    te = [scaffold_of(s) for s in smiles_test]
    return float(np.mean([s in tr for s in te])) if te else 0.0
