"""Three-layer graph isomorphism network with sum pooling (Xu et al., 2019).

Implemented directly in PyTorch so the repository has no PyTorch Geometric
dependency.
"""
import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem

ELEMENTS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si"]


def atom_features(a):
    oh = [float(a.GetSymbol() == e) for e in ELEMENTS]
    oh.append(float(a.GetSymbol() not in ELEMENTS))
    return oh + [a.GetDegree() / 4.0, a.GetFormalCharge(),
                 float(a.GetIsAromatic()), float(a.IsInRing()),
                 a.GetTotalNumHs() / 4.0]


def mol_to_graph(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    x = torch.tensor([atom_features(a) for a in m.GetAtoms()], dtype=torch.float)
    src, dst = [], []
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        src += [i, j]
        dst += [j, i]
    ei = torch.tensor([src, dst], dtype=torch.long) if src else torch.zeros((2, 0), dtype=torch.long)
    return x, ei


class GIN(nn.Module):
    def __init__(self, nin, h=64, layers=3):
        super().__init__()
        self.mlps = nn.ModuleList()
        d = nin
        for _ in range(layers):
            self.mlps.append(nn.Sequential(nn.Linear(d, h), nn.ReLU(),
                                           nn.Linear(h, h), nn.ReLU()))
            d = h
        self.head = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, x, ei, b):
        for mlp in self.mlps:
            agg = torch.zeros_like(x)
            if ei.shape[1] > 0:
                agg = agg.index_add(0, ei[1], x[ei[0]])
            x = mlp(x + agg)
        pooled = torch.zeros(int(b.max()) + 1, x.shape[1]).index_add(0, b, x)
        return self.head(pooled).squeeze(-1)


def collate(graphs):
    xs, eis, bs, off = [], [], [], 0
    for k, (x, ei) in enumerate(graphs):
        xs.append(x)
        eis.append(ei + off)
        bs.append(torch.full((x.shape[0],), k, dtype=torch.long))
        off += x.shape[0]
    return torch.cat(xs), torch.cat(eis, 1), torch.cat(bs)
