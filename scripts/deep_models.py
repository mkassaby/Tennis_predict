"""Can a bigger model beat the leak-safe gradient-boosting result?  Neural networks, a Siamese deep network and a stacked
ensemble, all on the features of leak_safe_model.py. Same split: fit on <=2020, choose settings on 2021-22, refit on
<=2022, score ONCE on all 2023-2025 matches. The stack is built with an expanding time window, so it never sees the future.

    python scripts/deep_models.py [TML-Database folder]      (about 6 minutes, needs PyTorch)
"""
import sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import leak_safe_model as lsm

torch.set_num_threads(8)
TAB = [c for g in lsm.GROUPS.values() for c in g] + lsm.CONTEXT
PLAYER = ["elo32", "elo_dyn", "elo_surf", "n_all", "n_surf", "win10", "win25", "rest", "m14", "min14", "spw", "rpw", "first_in",
          "first_won", "second_won", "ace", "bp_save", "h2h_w", "rank", "pts", "age", "ht", "seed"]
SKEWED = {"n_all", "n_surf", "rest", "m14", "min14", "rank", "pts", "h2h_w"}
CTX = lsm.CONTEXT


def player_matrix(D, side):
    M = D[[f"{k}_{side}" for k in PLAYER]].to_numpy(float).copy()
    for j, k in enumerate(PLAYER):
        if k in SKEWED: M[:, j] = np.log1p(np.clip(M[:, j], 0, None))
    return M


class Prep:
    """Median-impute, missing flags for sparse columns, standardise. Fitted on the training rows only."""
    def fit(self, D):
        both = np.vstack([player_matrix(D, "1"), player_matrix(D, "2")])
        self.med = np.nanmedian(both, axis=0); self.flag = np.isnan(both).mean(axis=0) > 0.02
        filled = np.where(np.isnan(both), self.med, both); self.mu, self.sd = filled.mean(0), filled.std(0) + 1e-6
        c = D[CTX].to_numpy(float); self.cmed = np.nanmedian(c, axis=0); cf = np.where(np.isnan(c), self.cmed, c)
        self.cmu, self.csd = cf.mean(0), cf.std(0) + 1e-6
        return self

    def player(self, D, side):
        M = player_matrix(D, side); nan = np.isnan(M)
        M = (np.where(nan, self.med, M) - self.mu) / self.sd
        return np.hstack([M, nan[:, self.flag].astype(float)]).astype(np.float32)

    def context(self, D):
        c = D[CTX].to_numpy(float); return ((np.where(np.isnan(c), self.cmed, c) - self.cmu) / self.csd).astype(np.float32)


class Siamese(nn.Module):
    """logit(a beats b) = g(a, b) - g(b, a): swapping the two players flips the sign, by construction."""
    def __init__(self, dp, dc, h, drop):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(dp, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, h), nn.ReLU())
        self.g = nn.Sequential(nn.Linear(2 * h + dc, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, 1))

    def forward(self, x1, x2, c):
        e1, e2 = self.enc(x1), self.enc(x2)
        return (self.g(torch.cat([e1, e2, c], 1)) - self.g(torch.cat([e2, e1, c], 1))).squeeze(1)


def tensors(prep, D):
    return [torch.tensor(a) for a in (prep.player(D, "1"), prep.player(D, "2"), prep.context(D))]


def train_siamese(tr, va, params, epochs, seed=0, record=None):
    h, drop, wd = params
    torch.manual_seed(seed); np.random.seed(seed)
    prep = Prep().fit(tr)
    a, b, c = tensors(prep, tr); y = torch.tensor(tr.y.to_numpy(), dtype=torch.float32)
    net = Siamese(a.shape[1], c.shape[1], h, drop)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=wd)
    if va is not None: va_t = tensors(prep, va)
    lossf, hist = nn.BCEWithLogitsLoss(), []
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(y))
        for i in range(0, len(y), 512):
            idx = perm[i:i + 512]; opt.zero_grad()
            lossf(net(a[idx], b[idx], c[idx]), y[idx]).backward(); opt.step()
        if va is not None:
            net.eval()
            with torch.no_grad(): p = torch.sigmoid(net(*va_t)).numpy()
            hist.append(log_loss(va.y, p))
    if record is not None: record.extend(hist)
    net.eval()
    return lambda D: torch.sigmoid(net(*tensors(prep, D))).detach().numpy()


def acc(y, p): return accuracy_score(y, p >= .5)


def tabular_models():
    return {
        "Logistic regression": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)),
        "Gradient boosting": lambda: HistGradientBoostingClassifier(learning_rate=0.06, max_depth=3, min_samples_leaf=150, max_iter=250, l2_regularization=5, random_state=0),
        "Random forest": lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=300, min_samples_leaf=25, max_features=0.3, n_jobs=8, random_state=0)),
        "Extra trees": lambda: make_pipeline(SimpleImputer(strategy="median"), ExtraTreesClassifier(n_estimators=300, min_samples_leaf=25, max_features=0.3, n_jobs=8, random_state=0)),
        "Neural net (sklearn MLP)": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                                          MLPClassifier((64, 32), alpha=1e-2, early_stopping=True, n_iter_no_change=10, max_iter=200, random_state=0)),
    }


if __name__ == "__main__":
    t0 = time.time()
    X = lsm.assemble(lsm.snapshots(lsm.load(sys.argv[1] if len(sys.argv) > 1 else "TML-Database")))
    tr, va, te, full = X[X.year <= 2020], X[X.year.between(2021, 2022)], X[X.year >= 2023], X[X.year <= 2022]
    print(f"train {len(tr):,} | validation {len(va):,} | test {len(te):,}\n")

    # ---- 1. pick the Siamese network's settings on validation only ----
    best, best_ll = None, 9
    for params in [(32, 0.1, 1e-3), (64, 0.1, 1e-3), (64, 0.3, 1e-3), (128, 0.3, 1e-2)]:
        hist = []; train_siamese(tr, va, params, 60, record=hist)
        ep = int(np.argmin(hist)) + 1
        print(f"  Siamese {params}: best validation log-loss {min(hist):.4f} at epoch {ep}")
        if min(hist) < best_ll: best, best_ll, best_ep = params, min(hist), ep
    print(f"chosen {best}, {best_ep} epochs  [{time.time()-t0:.0f}s]\n")

    # ---- 2. every model refit on <=2022, scored once on 2023-2025 ----
    results, test_p = {}, {}
    for name, make in tabular_models().items():
        m = make().fit(full[TAB], full.y); test_p[name] = m.predict_proba(te[TAB])[:, 1]
    preds = [train_siamese(full, None, best, best_ep, seed=s)(te) for s in range(5)]
    test_p["Siamese deep network (5 seeds)"] = np.mean(preds, axis=0)
    for name, p in test_p.items():
        results[name] = (acc(te.y, p), roc_auc_score(te.y, p), log_loss(te.y, p))
    print(f"{'model':36s} {'accuracy':>9s} {'ROC-AUC':>8s} {'log-loss':>9s}")
    for name, (a_, u_, l_) in results.items(): print(f"{name:36s} {a_:>9.3f} {u_:>8.3f} {l_:>9.3f}")

    # ---- 3. stacking with an expanding time window: each year is predicted by models fit on earlier years only ----
    print(f"\nstacking: out-of-fold predictions for 2014-2022, each year from models trained on earlier years  [{time.time()-t0:.0f}s]")
    bases = dict(tabular_models()); names = list(bases) + ["Siamese"]
    oof = {n: [] for n in names}; oof_y = []
    for year in range(2014, 2023):
        a, b = X[X.year < year], X[X.year == year]; oof_y.append(b.y.to_numpy())
        for n, make in bases.items(): oof[n].append(make().fit(a[TAB], a.y).predict_proba(b[TAB])[:, 1])
        oof["Siamese"].append(train_siamese(a, None, best, best_ep)(b))
    logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    Z = np.column_stack([logit(np.concatenate(oof[n])) for n in names]); yz = np.concatenate(oof_y)
    blender = LogisticRegression(C=1.0).fit(Z, yz)
    print("blender weights:", {n: round(float(w), 2) for n, w in zip(names, blender.coef_[0])})
    Zt = np.column_stack([logit(test_p[n]) for n in tabular_models()] + [logit(test_p["Siamese deep network (5 seeds)"])])
    ps = blender.predict_proba(Zt)[:, 1]
    print(f"{'STACKED ENSEMBLE':36s} {acc(te.y, ps):>9.3f} {roc_auc_score(te.y, ps):>8.3f} {log_loss(te.y, ps):>9.3f}")
    conf, hit = np.maximum(ps, 1 - ps), (ps >= .5) == (te.y.to_numpy() == 1)
    print("\nstacked ensemble: accuracy when confident")
    for t in (0.60, 0.70, 0.75, 0.80):
        s = conf >= t; print(f"  confidence >= {t:.0%}: accuracy {hit[s].mean():.3f} on {s.mean():.0%} of matches")
    print(f"\ndone in {time.time()-t0:.0f}s")
