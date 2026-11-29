"""Refinement 2 robustness check: re-cluster on one descriptor per correlated group.
Run from the repo root: python cluster_robustness.py
Uses data/ and outputs/ only (no model is refit). Reproduces the original all-41
clustering first (silhouette 0.179 at K=2, same as 04_results.ipynb) for comparison."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import silhouette_score

NAMES = ["SpMax_L","J_Dz(e)","nHM","F01[N-N]","F04[C-N]","NssssC","nCb-","C%","nCp","nO","F03[C-N]","SdssC",
         "HyWi_B(m)","LOC","SM6_L","F03[C-O]","Me","Mi","nN-N","nArNO2","nCRX3","SpPosA_B(p)","nCIR","B01[C-Br]",
         "B03[C-Cl]","N-073","SpMax_A","Psi_i_1d","B04[C-Br]","SdO","TI2_L","nCrt","C-026","F02[C-N]","nHDon",
         "SpMax_B(m)","Psi_i_A","nN","SM6_B(m)","nArCOOR","nX"]
rd = lambda p: pd.read_csv(f"data/biodeg_{p}_strat.xls", sep=";", header=None)
dev = pd.concat([rd("train"), rd("val")]).reset_index(drop=True)
X = dev.iloc[:, :41].astype(float); X.columns = NAMES
y = (dev[41] == "NRB").astype(int).values

# 1. correlated groups (|Spearman| > 0.8), same rule as notebook 01
rho = pd.DataFrame(spearmanr(X.values).correlation, index=NAMES, columns=NAMES)
parent = {n: n for n in NAMES}
def find(a):
    while parent[a] != a: a = parent[a]
    return a
for i, a in enumerate(NAMES):
    for b in NAMES[i + 1:]:
        if abs(rho.loc[a, b]) > 0.8: parent[find(a)] = find(b)
groups = {}
for n in NAMES: groups.setdefault(find(n), []).append(n)
zero = (X == 0).mean()

# 2. one representative per group = member most correlated with the rest of its group (no labels used)
reps = [max(g, key=lambda a: np.mean([abs(rho.loc[a, b]) for b in g if b != a])) for g in groups.values() if len(g) > 1]
singles = [g[0] for g in groups.values() if len(g) == 1]

def pct(cols):
    out = np.zeros((len(X), len(cols)))
    for j, c in enumerate(cols):
        r = np.sort(X[c].values); v = X[c].values
        lo, hi = np.searchsorted(r, v, "left"), np.searchsorted(r, v, "right")
        out[:, j] = (lo + 0.5 * (hi - lo)) / len(r)
    return out

def kmeans_pp(P, K, restarts=20, seed=1):
    rng, best = np.random.default_rng(seed), None
    for _ in range(restarts):
        C = [P[rng.integers(len(P))]]
        for _ in range(1, K):
            d2 = np.min(((P[:, None] - np.array(C)[None]) ** 2).sum(-1), 1)
            C.append(P[rng.choice(len(P), p=d2 / d2.sum())])
        C = np.array(C)
        for _ in range(200):
            a = np.argmin(((P[:, None] - C[None]) ** 2).sum(-1), 1)
            Cn = np.array([P[a == j].mean(0) if (a == j).any() else C[j] for j in range(K)])
            if np.allclose(Cn, C): break
            C = Cn
        cost = ((P - C[a]) ** 2).sum()
        if best is None or cost < best[1]: best = (a, cost)
    a = best[0]; order = np.argsort([-(a == j).sum() for j in range(K)])
    return np.argsort(order)[a]

base = kmeans_pp(pct(NAMES), 2)
print("original (all 41): silhouette K=2..5",
      [round(silhouette_score(pct(NAMES), kmeans_pp(pct(NAMES), K)), 3) for K in range(2, 6)])

ar = pd.read_csv("outputs/all_results.csv")
for cut in [0.5, 0.85]:                      # drop descriptors that are mostly zeros
    cols = [c for c in reps + singles if zero[c] <= cut]
    P = pct(cols); a = kmeans_pp(P, 2)
    sil = [round(silhouette_score(P, kmeans_pp(P, K)), 3) for K in range(2, 6)]
    keep = max((a == base).mean(), (a != base).mean())
    print(f"\nzero cut {cut}: {len(cols)} descriptors {cols}\n  silhouette K=2..5 {sil}; chemicals keeping their group {keep:.1%}")
    for m, t in [("OCT", "oct"), ("CART", "cart"), ("Logistic", "logistic")]:
        o = pd.read_csv(f"outputs/oof_{t}.csv"); p = o[o.set == "all"].sort_values("dev_row").score.values
        thr = ar[(ar.set == "all") & (ar.model == m)].thr_bal.iloc[0]; pred = p >= thr
        g1 = a == 0
        print(f"  {m:9s} larger-molecule group: RB cleared {100 * (~pred[g1 & (y == 0)]).mean():.0f}%")
