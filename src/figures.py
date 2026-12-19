"""Reproduce Figures 1-6 and the graphical abstract.

Run from the repository root:
    python src/figures.py

Figures 1-3 read the cached descriptor tables in cache/; Figures 4-6 and the
graphical abstract are drawn from the CSV files in results/.
"""
import os, pickle, numpy as np, pandas as pd, matplotlib, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdmolops, AllChem
RDLogger.DisableLog("rdApp.*")

CACHE = os.environ.get("MS_CACHE", "cache")
OUT = "figures"; os.makedirs(OUT, exist_ok=True)


def serif():
    """Style used for the published figures.

    Liberation Serif is metrically identical to Times New Roman and is the
    standard substitute where that font is absent. A machine that has Times
    New Roman picks it up first from the list below.
    """
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif"],
        "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10,
        "legend.fontsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "axes.titlelocation": "left",
        "mathtext.fontset": "stix", "savefig.dpi": 400,
        "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


serif()
data = {sp: pickle.load(open(os.path.join(CACHE, f"desc_{sp}.pkl"), "rb")) for sp in ("human", "rat")}
allr = pd.read_csv("results/splits_all.csv"); nest = pd.read_csv("results/nested_selection.csv")
gs = pd.read_csv("results/graded_shift.csv")

# ---- Fig 1 graph + matrix ----
m = Chem.MolFromSmiles("CN1C=NC2=C1C(=O)N(C(=O)N2C)C"); AllChem.Compute2DCoords(m)
conf = m.GetConformer(); n = m.GetNumAtoms()
pos = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(n)])
A = np.asarray(rdmolops.GetAdjacencyMatrix(m), float); syms = [a.GetSymbol() for a in m.GetAtoms()]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.3), gridspec_kw={"width_ratios": [1.05, 1]})
for i, j in zip(*np.where(np.triu(A) > 0)):
    ax1.plot(pos[[i, j], 0], pos[[i, j], 1], "-", color="#8A8A8A", lw=1.0, zorder=1)
for i in range(n):
    col = "#1D6F8B" if syms[i] == "C" else ("#C06A2E" if syms[i] == "N" else "#5E5E5E")
    ax1.scatter(*pos[i], s=160, color="white", edgecolors=col, linewidths=1.0, zorder=2)
    ax1.text(pos[i, 0], pos[i, 1], str(i + 1), ha="center", va="center", fontsize=8, color=col, zorder=3)
ax1.set_aspect("equal"); ax1.axis("off"); ax1.set_title("Hydrogen-suppressed graph G")
ax2.imshow(A, cmap="Greys", vmin=0, vmax=1.6, interpolation="nearest")
ax2.set_xticks(range(0, n, 2)); ax2.set_xticklabels([str(i + 1) for i in range(0, n, 2)])
ax2.set_yticks(range(0, n, 2)); ax2.set_yticklabels([str(i + 1) for i in range(0, n, 2)])
ax2.set_xticks(np.arange(-.5, n, 1), minor=True); ax2.set_yticks(np.arange(-.5, n, 1), minor=True)
ax2.grid(which="minor", color="#D8D8D8", lw=0.4); ax2.tick_params(which="minor", length=0)
for s in ax2.spines.values(): s.set_visible(True); s.set_linewidth(0.5); s.set_color("#9E9E9E")
ax2.set_title("Adjacency matrix A")
fig.tight_layout(); fig.savefig(f"{OUT}/Fig1.png"); plt.close(fig)

# ---- Fig 2 methodology ----
fig, ax = plt.subplots(figsize=(7.0, 3.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 5.2); ax.axis("off")
def box(x, y, w, h, t, s, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.10",
                                facecolor=fc, edgecolor=ec, linewidth=0.6))
    ax.text(x + w / 2, y + h * 0.63, t, ha="center", va="center", fontsize=9, color="#2C2C2C")
    ax.text(x + w / 2, y + h * 0.27, s, ha="center", va="center", fontsize=8, color="#5E5E5E")
def arr(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7,
                                 color="#8A8A8A", linewidth=0.7, shrinkA=0, shrinkB=0))
B, O, G, EB, EO, EG = "#E3EEF3", "#F6E9DF", "#F0F0F0", "#1D6F8B", "#C06A2E", "#9E9E9E"
box(0.1, 3.5, 2.0, 1.1, "ChEMBL stability", "3,498 human / 1,795 rat", G, EG)
box(0.1, 1.9, 2.0, 1.1, "Molecular graphs", "H-suppressed, A and L", G, EG); arr(1.1, 3.5, 1.1, 3.0)
box(2.6, 3.7, 2.1, 0.9, "Size (3)", "n, MW, m", B, EB)
box(2.6, 2.65, 2.1, 0.9, "Topological (7)", "Zagreb, Wiener, rings", B, EB)
box(2.6, 1.6, 2.1, 0.9, "Spectral (19)", "entropy, spread, moments", B, EB)
box(2.6, 0.45, 2.1, 0.9, "Baselines", "ECFP4, GIN", O, EO)
for yy in (4.15, 3.1, 2.05, 0.9): arr(2.1, 2.45, 2.58, yy)
box(5.2, 2.5, 2.0, 1.6, "Split regimes", "random / scaffold /\ncluster, 10 repeats", B, EB)
box(5.2, 0.45, 2.0, 1.6, "Controls", "500 permutations,\ntuning, nested\nselection", O, EO)
arr(4.7, 3.1, 5.18, 3.3); arr(4.7, 2.05, 5.18, 3.3); arr(4.7, 0.9, 5.18, 1.25); arr(4.7, 3.7, 5.18, 3.3)
box(7.7, 1.6, 2.2, 1.6, "Evaluation", "paired Spearman,\napplicability-domain\nbands", G, EG)
arr(7.2, 3.3, 7.68, 2.6); arr(7.2, 1.25, 7.68, 2.2)
fig.tight_layout(); fig.savefig(f"{OUT}/Fig2.png"); plt.close(fig)

# ---- Fig 3 size dependence ----
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharex=True)
for ax, (f, lab) in zip(axes, [("randic", "Randic index"), ("lap_spread", "Laplacian spread")]):
    d = data["human"]; ax.scatter(d["heavy_atoms"], d[f], s=3, alpha=0.25, color="#1D6F8B", edgecolors="none")
    ax.set_xlabel("heavy-atom count"); ax.set_ylabel(lab)
    ax.set_title(f"r = {np.corrcoef(d['heavy_atoms'], d[f])[0,1]:.3f}"); ax.margins(0.04)
fig.tight_layout(); fig.savefig(f"{OUT}/Fig3.png"); plt.close(fig)

# ---- Fig 4 descriptor arms ----
ORDER = ["size only", "size-orthogonal spectral", "topological counts", "size + topological",
         "size + topo + orth-spectral", "spectral/entropic", "size + topo + spectral", "ECFP4", "GIN (graph NN)"]
NICE = dict(zip(ORDER, ["size only", "size-orthogonal spectral", "topological counts", "size + topological",
    "size + topo + orth-spectral", "spectral / entropic", "size + topo + spectral", "ECFP4 fingerprint", "GIN (learned graph)"]))
CONDS = [("random split", "random", "s", "#9E9E9E"), ("scaffold split", "scaffold", "D", "#5A8CA8"),
         ("descriptor-cluster split", "cluster", "o", "#1D6F8B")]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.2), sharex=True); handles = []
for ax, sp, nm in zip(axes, ("human", "rat"), (3498, 1795)):
    g = allr[allr.species == sp]; ys = np.arange(len(ORDER))
    for lab, key, mk, col in CONDS:
        mm = [g[(g.arm == a) & (g.split == key)]["spearman"].mean() for a in ORDER]
        sd = [g[(g.arm == a) & (g.split == key)]["spearman"].std() for a in ORDER]
        ax.errorbar(mm, ys, xerr=sd, fmt="none", ecolor=col, elinewidth=1, zorder=2)
        h, = ax.plot(mm, ys, mk, ms=4.5, color=col, lw=0, zorder=3, label=lab)
        if sp == "human": handles.append(h)
    for i, a in enumerate(ORDER):
        v = [x for x in (g[(g.arm == a) & (g.split == k)]["spearman"].mean() for _, k, _, _ in CONDS) if not np.isnan(x)]
        if len(v) > 1: ax.plot([min(v), max(v)], [i, i], color="#D0D0D0", lw=0.8, zorder=1)
    ax.set_yticks(ys); ax.set_ylim(-0.5, len(ORDER) - 0.4)
    ax.set_xlabel("Spearman correlation, held-out molecules"); ax.set_title(f"{sp.capitalize()} ({nm:,} molecules)"); ax.margins(0.04)
axes[0].set_yticklabels([NICE[a] for a in ORDER]); axes[1].set_yticklabels([])
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{OUT}/Fig4.png"); plt.close(fig)

# ---- Fig 5 nested selection ----
nv = nest.pivot_table(index="k", columns="species", values="outer_rho", aggfunc="mean")
nsd = nest.pivot_table(index="k", columns="species", values="outer_rho", aggfunc="std")
fig, ax = plt.subplots(figsize=(3.4, 2.8)); ks = [0, 1, 2, 3, 4, 5]
for sp, col, mk in (("human", "#1D6F8B", "o"), ("rat", "#C06A2E", "^")):
    ax.errorbar(ks, [nv.loc[k, sp] for k in ks], yerr=[nsd.loc[k, sp] / np.sqrt(10) for k in ks],
                fmt=mk + "-", color=col, ms=4, lw=1.2, capsize=2, elinewidth=0.8, label=sp)
    ax.axhline(nv.loc[19, sp], color=col, ls=":", lw=0.9)
ax.set_xlabel("spectral invariants added"); ax.set_ylabel("Spearman, outer test folds")
ax.legend(loc="lower right"); ax.margins(0.08)
fig.tight_layout(); fig.savefig(f"{OUT}/Fig5.png"); plt.close(fig)

# ---- Fig 6 graded shift ----
agg = gs.groupby(["species", "bin"]).agg(dist=("dist_mid", "mean"), inc=("increment", "mean"),
                                         sd=("increment", "std")).reset_index()
fig, ax = plt.subplots(figsize=(3.4, 2.8))
for sp, col, mk in (("human", "#1D6F8B", "o"), ("rat", "#C06A2E", "^")):
    a = agg[agg.species == sp]
    ax.errorbar(a["dist"], a["inc"], yerr=a["sd"] / np.sqrt(10), fmt=mk + "-", color=col,
                ms=4, lw=1.2, capsize=2, elinewidth=0.8, label=sp)
ax.axhline(0, color="#9E9E9E", lw=0.8, ls=":")
ax.set_xlabel("Tanimoto distance to nearest training molecule"); ax.set_ylabel("gain from invariant block")
ax.legend(loc="lower left"); ax.margins(0.08)
fig.tight_layout(); fig.savefig(f"{OUT}/Fig6.png"); plt.close(fig)

# ---- Graphical abstract ----
fig = plt.figure(figsize=(7.5, 3.4))
gsp = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.25, 1.1], wspace=0.55)
axA = fig.add_subplot(gsp[0])
for i, j in zip(*np.where(np.triu(A) > 0)): axA.plot(pos[[i, j], 0], pos[[i, j], 1], "-", color="#8A8A8A", lw=1.0, zorder=1)
axA.scatter(pos[:, 0], pos[:, 1], s=70, color="white", edgecolors="#1D6F8B", linewidths=1.0, zorder=2)
axA.set_aspect("equal"); axA.axis("off"); axA.set_title("19 spectral and\nentropic invariants", fontsize=10)
axB = fig.add_subplot(gsp[1])
g = allr[allr.species == "human"]
labs = ["size +\ntopo.", "+ inv.", "ECFP4", "GIN"]
vals = [g[(g.arm == "size + topological") & (g.split == "scaffold")]["spearman"].mean(),
        g[(g.arm == "size + topo + spectral") & (g.split == "scaffold")]["spearman"].mean(),
        g[(g.arm == "ECFP4") & (g.split == "scaffold")]["spearman"].mean(),
        g[(g.arm == "GIN (graph NN)") & (g.split == "scaffold")]["spearman"].mean()]
cols = ["#B8CEDA", "#1D6F8B", "#C06A2E", "#C06A2E"]
axB.bar(range(4), vals, color=cols, width=0.62)
for i, v in enumerate(vals): axB.text(i, v + 0.012, f"{v:.2f}", ha="center", fontsize=8.5)
axB.set_xticks(range(4)); axB.set_xticklabels(labs, fontsize=8.5)
axB.tick_params(axis="x", pad=2)
axB.set_ylabel("Spearman (scaffold split)"); axB.set_ylim(0, 0.72)
axB.set_title("Real gain, but no gain\nover learned baselines", fontsize=10)
axC = fig.add_subplot(gsp[2])
a = agg[agg.species == "human"]
axC.plot(a["dist"], a["inc"], "o-", color="#1D6F8B", ms=4, lw=1.3)
axC.axhline(0, color="#9E9E9E", lw=0.8, ls=":")
axC.set_xlabel("distance to training set"); axC.set_ylabel("gain")
axC.set_title("Gain confined to an\nintermediate band", fontsize=10)
fig.tight_layout()
fig.savefig(f"{OUT}/graphical_abstract.png", dpi=400)
plt.close(fig)
print("figures written to", OUT)
