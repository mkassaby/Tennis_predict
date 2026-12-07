"""Ceiling check. Run from the repo root: python scripts/odds_ceiling.py
The repo's own data/atp_tennis.csv has betting odds. How far can a model get WITH the market's prices?
Features use only what is known before each match; train <=2022 (hyper-parameters on 2021-22), test 2023-2025."""
import sys, warnings; warnings.filterwarnings("ignore")
from collections import defaultdict, deque
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "data/atp_tennis.csv", parse_dates=["Date"])
RO = {"1st Round": 0, "2nd Round": 1, "3rd Round": 2, "4th Round": 3, "Round Robin": 2, "Quarterfinals": 4, "Semifinals": 5, "The Final": 6}
d["ro"] = d.Round.map(RO).fillna(0)
d = d.sort_values(["Date", "ro"], kind="stable").reset_index(drop=True)
for c in ("Rank_1", "Rank_2", "Pts_1", "Pts_2", "Odd_1", "Odd_2"):
    d.loc[d[c] <= 0, c] = np.nan
print(f"{len(d):,} matches | Player_1 wins {np.mean(d.Winner == d.Player_1):.3f} of the time (orientation is not informative)")

elo = defaultdict(lambda: 1500.0); form = defaultdict(lambda: deque(maxlen=10)); h2h = defaultdict(int); n = defaultdict(int)
exp = lambda a, b: 1 / (1 + 10 ** ((b - a) / 400)); rows = []
for p1, p2, w in zip(d.Player_1, d.Player_2, d.Winner):
    y = 1.0 if w == p1 else 0.0
    f1, f2 = form[p1], form[p2]
    rows.append((elo[p1] - elo[p2], (np.mean(f1) if f1 else np.nan) - (np.mean(f2) if f2 else np.nan), h2h[(p1, p2)], h2h[(p2, p1)], n[p1] - n[p2], y))
    e1, e2 = elo[p1], elo[p2]
    k1, k2 = 250 / ((n[p1] + 5) ** .4), 250 / ((n[p2] + 5) ** .4)
    elo[p1] += k1 * (y - exp(e1, e2)); elo[p2] += k2 * ((1 - y) - exp(e2, e1))
    form[p1].append(y); form[p2].append(1 - y); h2h[(p1 if y else p2, p2 if y else p1)] += 1; n[p1] += 1; n[p2] += 1
r = pd.DataFrame(rows, columns=["elo_d", "win10_d", "h2h_1", "h2h_2", "exp_d", "y"])
X = pd.DataFrame({"year": d.Date.dt.year, "y": r.y, "elo_d": r.elo_d, "win10_d": r.win10_d, "h2h_1": r.h2h_1, "h2h_2": r.h2h_2, "exp_d": r.exp_d,
                  "rank_d": d.Rank_1 - d.Rank_2, "pts_d": d.Pts_1 - d.Pts_2, "best_of": d["Best of"]})
for col, pre in (("Surface", "s_"), ("Court", "c_"), ("Series", "t_")):
    X = X.join(pd.get_dummies(d[col], prefix=pre, dtype=float))
p_mkt = (1 / d.Odd_1) / (1 / d.Odd_1 + 1 / d.Odd_2)
X["mkt_logit"] = np.log(p_mkt / (1 - p_mkt)); X["p_mkt"] = p_mkt
X = X[X.year >= 2005]
base = [c for c in X.columns if c not in ("year", "y", "mkt_logit", "p_mkt")]
tr, va, te, full = X[X.year <= 2020], X[X.year.between(2021, 2022)], X[X.year >= 2023], X[X.year <= 2022]
# same matches for everyone: only those with usable odds
tr, va, te, full = (z[z.p_mkt.notna()] for z in (tr, va, te, full))
print(f"matches with odds | train {len(tr):,} | validation {len(va):,} | test {len(te):,}\n")
def rep(name, p): print(f"{name:52s} accuracy {accuracy_score(te.y, p >= .5):.3f} | ROC-AUC {roc_auc_score(te.y, p):.3f} | log-loss {log_loss(te.y, p):.3f}")
rep("market favourite (implied probability)", te.p_mkt.to_numpy())
lr = make_pipeline(StandardScaler(), LogisticRegression()).fit(full[["mkt_logit"]], full.y); rep("odds only, recalibrated", lr.predict_proba(te[["mkt_logit"]])[:, 1])
def best_hgb(cols):
    best, bs = None, -1
    for lrn in (0.03, 0.06):
        for depth in (2, 3, 5):
            m = HistGradientBoostingClassifier(learning_rate=lrn, max_depth=depth, min_samples_leaf=100, max_iter=200, l2_regularization=5, random_state=0).fit(tr[cols], tr.y)
            pv = m.predict_proba(va[cols])[:, 1]; s = accuracy_score(va.y, pv >= .5) + roc_auc_score(va.y, pv)
            if s > bs: best, bs = (lrn, depth), s
    return HistGradientBoostingClassifier(learning_rate=best[0], max_depth=best[1], min_samples_leaf=100, max_iter=200, l2_regularization=5, random_state=0).fit(full[cols], full.y)
rep("our features only (Elo, form, rank, h2h, surface)", best_hgb(base).predict_proba(te[base])[:, 1])
rep("our features + the market's odds", best_hgb(base + ["mkt_logit"]).predict_proba(te[base + ["mkt_logit"]])[:, 1])
lrall = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)).fit(full[base + ["mkt_logit"]], full.y)
rep("logistic: our features + the market's odds", lrall.predict_proba(te[base + ["mkt_logit"]])[:, 1])
