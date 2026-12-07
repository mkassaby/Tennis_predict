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
| `reports/Explications_Projet_Tennis.md` | Step-by-step explanation, in French |
| `reports/Conclusion_Projet_Tennis.md` | Findings and limits, in French |
| `data/atp_tennis.csv` | 65,005 matches from 2000 to April 2025, including betting odds. A different file from the one the notebook reads |
| `models/xgboost.pkl` | A saved XGBoost model. The current notebook doesn't use it |

## Next steps

- Surface-specific Elo, rest days and recent workload.
- Use the betting odds in `data/atp_tennis.csv` as a benchmark. They are the standard yardstick for match prediction.
- Fill missing seeds and ranking points without looking ahead. Today they use each player's career median, which includes later years.
- A larger test set. 1,087 matches is too few to rank models that close together.
