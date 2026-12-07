# ATP match predictor

Who wins a professional tennis match? This project cleans two decades of ATP results, builds features such as an Elo rating and recent form, trains four models, and ends with a live "what if" simulator for any two players.

Everything lives in one notebook, [`notebooks/Tennis_Matches.ipynb`](notebooks/Tennis_Matches.ipynb), written as four parts: preprocessing, feature engineering, modelling, and a live demo. The notebook and the two reports in [`reports/`](reports/) are in French.

## How it works

```mermaid
flowchart TD
    A["Yearly ATP CSVs<br/>2005 to 2025<br/>58,506 matches"] --> B["Clean + randomise<br/>Player_1 / Player_2"]
    B --> C["Features<br/>Elo · form · head-to-head<br/>rank, age, height gaps"]
    C --> D["Time split<br/>train to 2022<br/>test 2023 to 2025"]
    D --> E["4 models<br/>LogReg · Random Forest<br/>tuned RF · Gradient Boosting"]
    E --> F["Calibrated RF<br/>+ live what-if demo"]
```

**Features**

| Feature | How it's built |
|---|---|
| Elo rating | Both players start at 1500, K = 32. The rating *before* the match is stored, then updated |
| Recent form | Win rate over each player's last 10 matches, before the match |
| Head-to-head | Number of earlier meetings between the two players |
| Rankings | ATP rank and ranking points, seed, age and height, with the gaps between the two players |
| Context | Surface, tournament level, round, best-of, plus flags for imputed values |

Features come from information known before the match. Duration, the score and serve statistics are left out. The one exception is how missing seeds and ranking points are filled in (see [Next steps](#next-steps)).

## Results

Trained on matches up to 2022 and tested on 2023 to 2025, using a random sample of 10,000 matches (8,913 train, 1,087 test).

| Model | CV ROC-AUC | Test accuracy | Test F1 | Test ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.748 | 64.5% | 0.645 | 0.713 |
| Random Forest | 0.768 | 63.4% | 0.628 | 0.711 |
| Random Forest, tuned | 0.767 | 64.2% | 0.637 | 0.716 |
| Gradient Boosting | 0.768 | 64.3% | 0.642 | 0.713 |

**How good is that?** About as good as simple rules. On the same test matches, picking the higher-Elo player is right 63.6% of the time, the better-ranked player 62.9%, and the player with more ranking points 62.8%.

- The four models can't be told apart. With 1,087 test matches, an accuracy near 64% carries a margin of error of about ±1.5 points.
- The cross-validation AUC (about 0.77) is higher than the test AUC (0.71) because its folds are shuffled across years, so they see the future. The 2023 to 2025 test is the honest number.

The tuned forest is then calibrated with isotonic regression, and the final notebook turns it into a simulator: pick two players, a surface and a date, and get a win probability and their head-to-head record.

## What was fixed: a data leak

An earlier version of this notebook reported **82% accuracy and a 0.93 ROC-AUC**. Those numbers were too good to be true, and they came from a leak.

The columns were named after the match *winner* and *loser* (`winner_rank`, `loser_seed`, and so on), but the players were then randomly swapped into `Player_1` and `Player_2`. The winner-and-loser columns stayed where they were. Elo and recent form are computed per `Player_1` and `Player_2`, so a tree model could match them against the winner-named columns and read off who won.

I re-ran the original on the same data first: it reproduced the old scores to three decimals. Then I fixed it one step at a time. Scores below are for the tuned Random Forest on the 2023 to 2025 test.

| Version | Test accuracy | Test ROC-AUC |
|---|---|---|
| Original notebook | 82.1% | 0.923 |
| Winner/loser columns swapped together with the players | 78.8% | 0.887 |
| "Was this value missing" flags swapped too | 64.2% | 0.717 |
| Post-match columns and player ids dropped | 64.7% | 0.705 |
| Chronological order within a tournament (the final version) | 64.2% | 0.716 |

The flags were the big one. They were built from the winner and loser as well, and in the partly fixed notebook they were the forest's two most important features.

The fixes, all in the notebook:

- **Swap everything together.** Every winner/loser column and every "missing" flag moves with its player. An assertion in the swap cell checks it.
- **Drop post-match columns.** Duration, score and serve statistics are only known after the match. Player ids are identifiers, not features.
- **Order matches within a tournament by round.** All matches of one tournament share a start date, so a rating taken "before the match" could include the player's later rounds.
- **Fix the demo.** It read a player's stats from the wrong side half of the time, and it ignored the rating differences and head-to-head count. It now recomputes them.

The French reports in [`reports/`](reports/) still describe the old scores. Each now starts with a correction note.

## A stronger model, still leak-free

[`scripts/leak_safe_model.py`](scripts/leak_safe_model.py) rebuilds the predictor from scratch, on every match instead of a 10,000-match sample. Every feature is computed from matches played *before* the one being predicted, and the script checks it: it removes the 2023 to 2025 matches and confirms that no earlier feature changes. It trains on 2005 to 2020, picks hyper-parameters on 2021 and 2022, and reports once on all 6,099 matches from 2023 to 2025 (margin of error about ±0.6 points).

| Features added, one group at a time | Logistic Regression | Gradient boosting | Boosting ROC-AUC |
|---|---|---|---|
| Elo (K = 32) and rank | 64.3% | 64.6% | 0.710 |
| + rank points, age, height, seed | 64.1% | 64.4% | 0.714 |
| + dynamic and surface-specific Elo | 64.8% | 65.2% | 0.717 |
| + recent form and head-to-head | 65.0% | 65.2% | 0.717 |
| + serve and return form of the last 20 matches | 65.6% | 65.1% | 0.719 |
| + rest days and recent workload | 65.4% | **65.3%** | 0.720 |

**The honest ceiling is near 68%.** The best model is right 65.3% of the time. That is 1.3 points above picking the higher-Elo player (64.0%) and 1.8 above the better-ranked player (63.5%). The betting market is better: its favourite wins 68.2% of the same period, from the odds in `data/atp_tennis.csv`. The market prices in everything known before a match, so 80% accuracy on every match isn't reachable without leaking the result.

**Where the model is right.** Its probabilities are reasonably calibrated (a little overconfident in the middle), so it can tell which matches it is sure about:

| Model confidence at least | Accuracy | Share of matches |
|---|---|---|
| 60% | 70.6% | 68% |
| 65% | 74.2% | 53% |
| 70% | 77.4% | 41% |
| 75% | 80.9% | 29% |
| 80% | 85.6% | 18% |

This is accuracy on a chosen subset, not on every match. Read it as "how often the model is right when it is confident".

**Does adding the betting odds help?** No. [`scripts/odds_ceiling.py`](scripts/odds_ceiling.py) trains on `data/atp_tennis.csv` with the odds included as features, and tests on the 6,044 matches from 2023 to 2025 that have odds:

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Market favourite | 67.7% | 0.750 |
| Our features only | 64.5% | 0.710 |
| Our features + the odds | 67.8% to 68.0% | 0.749 to 0.751 |

With the odds, the model is no better than the odds alone. Whatever our features know, the market already prices in. About 68% is the ceiling.

```bash
python scripts/leak_safe_model.py path/to/TML-Database data/atp_tennis.csv
```

The folder needs the yearly files from 1995 on. Earlier years only warm up the ratings and form. It takes about 90 seconds.

## Do bigger models help? No

[`scripts/deep_models.py`](scripts/deep_models.py) tries neural networks, a deep network built for this task, and a stacked ensemble, on the same features and the same split. The **Siamese network** encodes each player with a shared network and is antisymmetric by construction: swap the two players and the probability flips. The **stack** blends the models with weights learned on out-of-fold predictions from an expanding time window, so each year is predicted only by models trained on earlier years.

| Model | Accuracy | ROC-AUC | Log-loss |
|---|---|---|---|
| Logistic regression | 65.4% | 0.719 | 0.615 |
| Gradient boosting | 65.4% | 0.719 | 0.613 |
| Random forest | 65.8% | 0.720 | 0.613 |
| Extra trees | 64.9% | 0.717 | 0.613 |
| Neural network (scikit-learn MLP) | 65.4% | 0.723 | 0.614 |
| Siamese deep network (5 seeds) | 65.4% | 0.723 | 0.609 |
| Stacked ensemble | 65.6% | 0.724 | 0.608 |

Every model lands within about half a point of the others, which is inside the test's margin of error. The deep networks overfit after one or two passes over the data. A more powerful model can't add information the features don't contain, and the betting market (68.2%) shows how much information there is to find.

```bash
python scripts/deep_models.py path/to/TML-Database
```

It takes about six minutes and needs PyTorch.

## A second leak, in the data itself

While testing bigger models, one feature stood out. In the TML files for 2019 to 2021 the `loser_hand` column is corrupted: 77% of 2019 losers are listed as left-handed, against about 15% in other years (40% in 2020 and 2021). So "left-handed" meant "probably lost", and a model trained on those years learned it. In a within-year test, removing that single feature dropped 2019 accuracy from 86% to 65%.

My first version of `leak_safe_model.py` used handedness, so its numbers were contaminated. Handedness is now left out, and every number in this README was re-run without it. The notebook is not affected: it drops text columns, so handedness never reached its models. Scanning every other feature on its own, year by year, found nothing else.

## Run it

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
jupyter lab notebooks/Tennis_Matches.ipynb
```

The notebook reads yearly match files from a `TML-Database/` folder (one CSV per year, 2005 to 2025), which isn't in this repo. Set `DATA_DIR` in the first code cell if you keep it elsewhere. Running the notebook writes `clean_matches.csv`, `features.csv` and the trained models as `.pkl` files.

## What's in the repo

| Path | What it is |
|---|---|
| `notebooks/Tennis_Matches.ipynb` | The full pipeline described above |
| `scripts/leak_safe_model.py` | A leak-safe rebuild on every match, with a look-ahead check |
| `scripts/odds_ceiling.py` | How far a model gets with the betting odds as features |
| `scripts/deep_models.py` | Neural networks, a Siamese network and a stacked ensemble |
| `reports/Explications_Projet_Tennis.md` | Step-by-step explanation, in French |
| `reports/Conclusion_Projet_Tennis.md` | Findings and limits, in French |
| `data/atp_tennis.csv` | 65,005 matches from 2000 to April 2025, including betting odds. A different file from the one the notebook reads |
| `models/xgboost.pkl` | A saved XGBoost model. The current notebook doesn't use it |

## Next steps

- Information the market doesn't have, or has late: injuries, withdrawals, travel and conditions. Odds already absorb the rest.
- Fill missing seeds and ranking points in the notebook without looking ahead. It uses each player's career median, which includes later years. The script doesn't have this problem.
- Move the notebook's feature code onto the script's, so there is one pipeline instead of two.
