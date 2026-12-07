# ATP match predictor

Who wins a professional tennis match? This project cleans two decades of ATP results, builds features such as an Elo rating and recent form, trains four models, and ends with a live "what if" simulator for any two players.

Everything lives in one notebook, [`notebooks/Tennis_Matches.ipynb`](notebooks/Tennis_Matches.ipynb), written as four parts: preprocessing, feature engineering, modelling, and a live demo. The notebooks and the two reports in [`reports/`](reports/) are in French.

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
| Gaps | Rank, age and height differences |
| Context | Surface, tournament level, round, plus flags for imputed values |

## Results

From the notebook's own output. The models were trained on matches up to 2022 and tested on 2023 to 2025, using a random sample of 10,000 matches (8,913 train, 1,087 test).

| Model | CV ROC-AUC | Test accuracy | Test F1 | Test ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.729 | 64.1% | 0.652 | 0.691 |
| Random Forest | 0.933 | 82.2% | 0.824 | 0.921 |
| Random Forest, tuned | 0.933 | 82.1% | 0.823 | 0.923 |
| Gradient Boosting | 0.927 | 81.6% | 0.817 | 0.918 |

The tuned forest is then calibrated with isotonic regression, and the final notebook turns it into a simulator: pick two players, a surface and a date, and get a win probability and their head-to-head record.

> **Read these numbers with care.** See [Known issue](#known-issue) below.

## Known issue

Found while documenting this repo, and not yet fixed.

The columns are renamed from *winner* and *loser* (`winner_rank` becomes `Rank_1`, `loser_rank` becomes `Rank_2`, and the same for age and height) **before** `Player_1` and `Player_2` are randomly swapped. After the swap, `Rank_1`, `Age_1` and `Height_1` still describe the match *winner*, not `Player_1`. Other winner-or-loser-named numeric columns, such as rank points and seeds, appear to be left in the feature set the same way.

Elo and recent form are computed per `Player_1` and `Player_2`, so a tree model can compare them with the winner-named columns and work out who won. That would inflate the scores above. The large gap between Logistic Regression (64%) and the forests (82%) fits this explanation. I haven't re-run the notebook to confirm it.

**Fix to try:** swap every `_1` and `_2` column together with the players, drop any post-match columns (such as `minutes`), then re-evaluate. Treat the scores above as optimistic until then.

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
| `data/atp_tennis.csv` | 65,005 matches from 2000 to April 2025. A different file from the one the notebook reads |
| `models/xgboost.pkl` | A saved XGBoost model. The current notebook doesn't use it |
