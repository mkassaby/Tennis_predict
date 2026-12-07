"""A leak-safe rebuild of the ATP match predictor, run on all matches rather than a 10,000-match sample.

Every feature of a match is computed from matches played BEFORE it (`check_no_look_ahead` proves it).
Handedness is deliberately NOT a feature: in the TML files for 2019 to 2021 the loser_hand column is corrupted (77% of
2019 losers are listed as left-handed, against about 15% normally), so "left-handed" meant "lost" and leaked the result.
Train on 2005-2020, choose hyper-parameters on 2021-2022, report once on 2023-2025.

    python scripts/leak_safe_model.py [TML-Database folder] [data/atp_tennis.csv]
"""
import glob, itertools, os, sys, time, warnings
warnings.filterwarnings("ignore")
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WARMUP_FROM, TRAIN_FROM = 1995, 2005  # earlier years only warm up ratings and form
ROUND_ORDER = {"R128": 0, "R64": 1, "R32": 2, "R16": 3, "RR": 3, "QF": 4, "SF": 5, "BR": 5, "F": 6}
SURFACES, LEVELS = ["Hard", "Clay", "Grass", "Carpet"], list("GMAFDC")


def load(data_dir):
    frames = []
    for path in glob.glob(f"{data_dir}/*.csv"):
        year = os.path.basename(path)[:-4]
        if year.isdigit() and WARMUP_FROM <= int(year) <= 2025:
            frames.append(pd.read_csv(path, parse_dates=["tourney_date"], low_memory=False))
    d = pd.concat(frames, ignore_index=True)
    numeric = ["minutes", "best_of", "draw_size"] + [c for c in d.columns if c.startswith(("w_", "l_"))] + \
              [f"{t}_{k}" for t in ("winner", "loser") for k in ("rank", "rank_points", "age", "ht", "seed")]
    for c in numeric:  # a few files carry stray text in numeric columns
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["ro"] = d["round"].map(ROUND_ORDER).fillna(0)
    # matches of one tournament share its start date: order them by round so nothing sees a later round
    return d.sort_values(["tourney_date", "ro"], kind="stable").reset_index(drop=True)


def ratio(a, b):
    return a / b if (b == b and b > 0 and a == a) else np.nan


def snapshots(d):
    """One pass in time order. For each match from TRAIN_FROM on, the state of both players BEFORE it is played."""
    elo32, elo_dyn, elo_surf = (defaultdict(lambda: 1500.0) for _ in range(3))
    n_all, n_surf = defaultdict(int), defaultdict(int)
    form, stats = defaultdict(lambda: deque(maxlen=25)), defaultdict(lambda: deque(maxlen=20))
    recent, last_date, h2h = defaultdict(deque), {}, defaultdict(int)
    expected = lambda ra, rb: 1 / (1 + 10 ** ((rb - ra) / 400))
    k_dyn = lambda n: 250 / ((n + 5) ** 0.4)  # large for newcomers, decays with experience
    c = {name: d[name].to_numpy() for name in d.columns}
    c["tourney_date"] = d["tourney_date"].tolist()
    out = []
    for i in range(len(d)):
        W, L, date, surf = c["winner_id"][i], c["loser_id"][i], c["tourney_date"][i], c["surface"][i]
        if W != W or L != L:
            continue
        snap = {}
        for tag, p, opp, side in (("w", W, L, "winner"), ("l", L, W, "loser")):
            hist = np.array(stats[p], dtype=float) if stats[p] else np.full((1, 7), np.nan)
            m = np.full(7, np.nan) if np.isnan(hist).all() else np.nanmean(hist, axis=0)
            last14 = [(dt, mn) for dt, mn in recent[p] if (date - dt).days <= 14]
            snap[tag] = dict(
                elo32=elo32[p], elo_dyn=elo_dyn[p], elo_surf=elo_surf[(p, surf)], n_all=n_all[p], n_surf=n_surf[(p, surf)],
                win10=np.mean(list(form[p])[-10:]) if form[p] else np.nan, win25=np.mean(form[p]) if form[p] else np.nan,
                rest=(date - last_date[p]).days if p in last_date else np.nan,
                m14=len(last14), min14=sum(mn for _, mn in last14 if mn == mn),
                spw=m[0], rpw=m[1], first_in=m[2], first_won=m[3], second_won=m[4], ace=m[5], bp_save=m[6],
                h2h_w=h2h[(p, opp)], rank=c[f"{side}_rank"][i], pts=c[f"{side}_rank_points"][i],
                age=c[f"{side}_age"][i], ht=c[f"{side}_ht"][i], seed=c[f"{side}_seed"][i])
        if date.year >= TRAIN_FROM:
            out.append((date.year, surf, c["tourney_level"][i], c["best_of"][i], c["round"][i], c["draw_size"][i], snap["w"], snap["l"]))
        # ---- only now learn from the result ----
        ew, el = elo32[W], elo32[L]
        elo32[W] += 32 * (1 - expected(ew, el)); elo32[L] += 32 * (0 - expected(el, ew))
        dw, dl = elo_dyn[W], elo_dyn[L]
        elo_dyn[W] += k_dyn(n_all[W]) * (1 - expected(dw, dl)); elo_dyn[L] += k_dyn(n_all[L]) * (0 - expected(dl, dw))
        sw, sl = elo_surf[(W, surf)], elo_surf[(L, surf)]
        elo_surf[(W, surf)] += k_dyn(n_surf[(W, surf)]) * (1 - expected(sw, sl))
        elo_surf[(L, surf)] += k_dyn(n_surf[(L, surf)]) * (0 - expected(sl, sw))
        for p, won in ((W, 1), (L, 0)):
            n_all[p] += 1; n_surf[(p, surf)] += 1; form[p].append(won); last_date[p] = date
            mn = c["minutes"][i]
            recent[p].append((date, mn if mn == mn else 0.0))
            while recent[p] and (date - recent[p][0][0]).days > 30:
                recent[p].popleft()
        h2h[(W, L)] += 1
        for tag, p in (("w", W), ("l", L)):
            g = lambda k: c[f"{tag}_{k}"][i]
            o = lambda k: c[f"{'l' if tag == 'w' else 'w'}_{k}"][i]
            if g("svpt") == g("svpt") and g("svpt") > 0:
                stats[p].append((ratio(g("1stWon") + g("2ndWon"), g("svpt")), 1 - ratio(o("1stWon") + o("2ndWon"), o("svpt")),
                                 ratio(g("1stIn"), g("svpt")), ratio(g("1stWon"), g("1stIn")),
                                 ratio(g("2ndWon"), g("svpt") - g("1stIn")), ratio(g("ace"), g("svpt")),
                                 ratio(g("bpSaved"), g("bpFaced"))))
    return out


def check_no_look_ahead(d):
    """Features of the matches before 2023 must not change when the 2023-2025 matches are removed."""
    cut = d[d["tourney_date"] < "2023-01-01"]
    a = snapshots(cut)
    b = snapshots(d)[:len(a)]
    assert len(a) > 40000
    for ra, rb in zip(a, b):
        for sa, sb in ((ra[6], rb[6]), (ra[7], rb[7])):
            assert all((x == y) or (x != x and y != y) for x, y in zip(sa.values(), sb.values())), "a feature depends on a later match"
    return len(a)


def assemble(rows, seed=42):
    """Player_1 / Player_2 are assigned at random, and EVERY per-player column moves with its player."""
    rng = np.random.default_rng(seed)
    swap = rng.random(len(rows)) < 0.5
    out = {"year": np.array([r[0] for r in rows]), "y": (~swap).astype(int)}
    for k in rows[0][6]:
        a = np.array([r[6][k] for r in rows], dtype=float); b = np.array([r[7][k] for r in rows], dtype=float)
        out[k + "_1"], out[k + "_2"] = np.where(swap, b, a), np.where(swap, a, b)
        out[k + "_d"] = out[k + "_1"] - out[k + "_2"]
    out["h2h_n"] = out["h2h_w_1"] + out["h2h_w_2"]
    out["best_of"] = np.array([r[3] for r in rows], dtype=float)
    out["draw"] = np.array([r[5] for r in rows], dtype=float)
    out["ro"] = np.array([ROUND_ORDER.get(r[4], 0) for r in rows], dtype=float)
    for s in SURFACES: out["s_" + s] = np.array([1.0 if r[1] == s else 0.0 for r in rows])
    for lv in LEVELS: out["lv_" + lv] = np.array([1.0 if r[2] == lv else 0.0 for r in rows])
    return pd.DataFrame(out)


GROUPS = {
    "Elo (K=32) + rank": ["elo32_d", "elo32_1", "elo32_2", "rank_d", "rank_1", "rank_2"],
    "+ rank points, age, height, seed": ["pts_d", "pts_1", "pts_2", "age_d", "ht_d", "seed_d"],
    "+ dynamic and surface Elo": ["elo_dyn_d", "elo_surf_d", "elo_dyn_1", "elo_dyn_2", "elo_surf_1", "elo_surf_2", "n_all_d", "n_surf_d"],
    "+ recent form and head-to-head": ["win10_d", "win25_d", "h2h_w_1", "h2h_w_2", "h2h_n"],
    "+ serve and return form (last 20)": ["spw_d", "rpw_d", "first_in_d", "first_won_d", "second_won_d", "ace_d", "bp_save_d"],
    "+ rest and workload": ["rest_d", "m14_d", "min14_d", "rest_1", "rest_2"],
}
CONTEXT = ["best_of", "draw", "ro"] + ["s_" + s for s in SURFACES] + ["lv_" + lv for lv in LEVELS]


def boosting(params):
    return HistGradientBoostingClassifier(learning_rate=params[0], max_depth=params[1], min_samples_leaf=params[2],
                                          max_iter=250, l2_regularization=5, random_state=0)


def market_benchmark(csv_path):
    """How often the bookmakers' favourite wins, from the odds in data/atp_tennis.csv."""
    m = pd.read_csv(csv_path, parse_dates=["Date"])
    m = m[(m.Odd_1 > 1) & (m.Odd_2 > 1) & m.Date.dt.year.between(2023, 2025)]
    return ((m.Odd_1 < m.Odd_2) == (m.Player_1 == m.Winner)).mean(), len(m)


if __name__ == "__main__":
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "TML-Database"
    odds_csv = sys.argv[2] if len(sys.argv) > 2 else "data/atp_tennis.csv"
    t0 = time.time()
    d = load(data_dir)
    print(f"{len(d):,} matches loaded ({WARMUP_FROM}-2025)")
    print(f"look-ahead check passed on {check_no_look_ahead(d):,} matches: no feature depends on a later match")
    X = assemble(snapshots(d))
    tr, va, te, full = X[X.year <= 2020], X[(X.year >= 2021) & (X.year <= 2022)], X[X.year >= 2023], X[X.year <= 2022]
    print(f"train {len(tr):,} | validation {len(va):,} | test {len(te):,} (2023-2025, every match)\n")
    ok = te.rank_1.notna() & te.rank_2.notna()
    print("no-model baselines on the test set")
    print(f"  higher Elo wins : {((te.elo32_1 > te.elo32_2) == (te.y == 1)).mean():.3f}")
    print(f"  better rank wins: {((te.rank_1 < te.rank_2) == (te.y == 1))[ok].mean():.3f}")
    if os.path.exists(odds_csv):
        acc, n = market_benchmark(odds_csv)
        print(f"  bookmaker favourite wins: {acc:.3f} ({n:,} matches, from {odds_csv})")
    print(f"\n{'features added one group at a time':40s} {'LogReg acc / auc':>17s}   {'Boosting acc / auc':>18s}")
    cols, final = [], None
    for name, group in GROUPS.items():
        cols += group
        use = cols + CONTEXT
        lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)).fit(full[use], full.y)
        pl = lr.predict_proba(te[use])[:, 1]
        best, best_score = None, -1
        for params in itertools.product((0.03, 0.06), (3, 5), (50, 150)):  # chosen on 2021-2022 only
            pv = boosting(params).fit(tr[use], tr.y).predict_proba(va[use])[:, 1]
            score = accuracy_score(va.y, pv >= .5) + roc_auc_score(va.y, pv)
            if score > best_score: best, best_score = params, score
        model = boosting(best).fit(full[use], full.y)
        pb = model.predict_proba(te[use])[:, 1]
        print(f"{name:40s} {accuracy_score(te.y, pl >= .5):.3f} / {roc_auc_score(te.y, pl):.3f}   "
              f"{accuracy_score(te.y, pb >= .5):.3f} / {roc_auc_score(te.y, pb):.3f}")
        final = pb
    conf, hit = np.maximum(final, 1 - final), (final >= .5) == (te.y.to_numpy() == 1)
    print("\naccuracy on the matches the final model is most confident about")
    print(f"{'confidence >=':>14s} {'accuracy':>9s} {'share of matches':>17s}")
    for t in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
        s = conf >= t
        print(f"{t:>14.0%} {hit[s].mean():>9.3f} {s.mean():>17.0%}")
    print(f"\ndone in {time.time() - t0:.0f}s")
