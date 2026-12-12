# ⚽ FIFA Predictor

Predict the outcome of a match between **any two national teams** by blending three signals: World Cup match history, the current FIFA ranking, and player-level squad strength.

Give it two teams and it returns Win / Draw / Loss probabilities plus a blended strength score for each side.

```python
predict_match('Argentina', 'France')
# {'team_a': 'Argentina', 'team_b': 'France',
#  'elo_model_probs': {'team_a_win': 0.485, 'draw': 0.218, 'team_b_win': 0.297},
#  'strength_a': 1641.5, 'strength_b': 1685.2,
#  'fifa_rank_a': 1, 'fifa_rank_b': 3}
```

---

## How it works

| Signal | Source | What it contributes |
|---|---|---|
| **Match history** | All World Cup matches, 1930–2022 | An Elo rating per team that updates match by match |
| **Current FIFA ranking** | `fifa_ranking_2026-06-08.csv` | An up-to-date strength snapshot for every team |
| **Squad strength** | `CLEAN_FIFA23_official_data.csv` | Average `Overall` rating of each nation's best 23 players, split into GK / DEF / MID / FWD |

**Pipeline**

1. **Reconcile team names.** Historical names (`West Germany`, `Czechoslovakia`, `Soviet Union`, `Yugoslavia`, …) are mapped to their present-day successors. Spelling differences between files (`IR Iran` vs `Iran`, `Cabo Verde` vs `Cape Verde Islands`, `Curaçao` vs `Curacao`) are fixed so history, rank and squad line up.
2. **Build Elo ratings.** Standard football Elo (base 1500, K = 30, +60 for the nominal home/host team), with a larger update for bigger goal margins.
3. **Compute squad strength.** Top 23 players per nationality by `Overall`, averaged overall and by position group.
4. **Train the outcome model.** A logistic regression on `elo_diff` predicts away win / draw / home win.
5. **Bridge sparse-history teams.** Elo only comes from World Cup matches, so some teams have stale or missing ratings. A linear regression (`elo ~ fifa_points + squad_overall`) estimates an Elo-equivalent strength for any team. Teams with history get `0.6 × Elo + 0.4 × bridge estimate`. Teams without history use the bridge estimate alone.
6. **Expected goals (Poisson model).** Attack and defense factors per team, built from historical World Cup goals, give expected goals and a Monte Carlo scoreline simulation. This part is implemented but currently commented out of the `predict_match()` output.

## Project structure

```
.
├── Predictor.ipynb              # Full pipeline and predict_match()
├── 1930-2022/
│   ├── matches_1930_2022.csv        # Match-level World Cup data
│   ├── world_cup.csv                # Tournament summaries (host, champion, top scorer, ...)
│   ├── fifa_ranking_2026-06-08.csv  # Current FIFA ranks and points
│   ├── fifa_ranking_2022-10-06.csv  # Earlier ranking snapshot (not used yet)
│   └── schedule_2026.csv            # 2026 World Cup fixtures (not used yet)
└── CLEAN_DATA/
    └── CLEAN_FIFA17_official_data.csv ... CLEAN_FIFA23_official_data.csv
                                     # Player-level data; only FIFA 23 is used
```

## Getting started

**Requirements:** Python 3.9+, `pandas`, `numpy`, `scikit-learn`, and Jupyter.

```bash
git clone <your-repo-url>
cd <your-repo-name>
pip install pandas numpy scikit-learn jupyter
jupyter notebook Predictor.ipynb
```

Unzip the two data archives in the repo root first so the folders match the structure above, then run the notebook top to bottom.

## Usage

```python
# Neutral venue (default)
predict_match('Brazil', 'Japan')

# Team A at home
predict_match('Spain', 'France', neutral=False)
```

Team names go through the same normalisation as the data, so `'United States'` and `'USA'` both work.

**Example output**

| Match (neutral venue) | Team A win | Draw | Team B win |
|---|---|---|---|
| Argentina vs France | 48.5% | 21.8% | 29.7% |
| Brazil vs Japan | 65.6% | 23.2% | 11.2% |
| Spain vs France | 51.6% | 22.4% | 26.0% |
| Argentina vs England | 55.0% | 22.9% | 22.1% |
| Argentina vs Spain | 55.3% | 22.9% | 21.8% |

## Model performance and limitations

Evaluated on a random 80/20 split of historical World Cup matches (193 test matches):

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Away win | 0.37 | 0.17 | 0.24 |
| Draw | 0.00 | 0.00 | 0.00 |
| Home win | 0.61 | 0.96 | 0.75 |
| **Accuracy** | | | **0.59** |

Please read these numbers with the following in mind:

- **Draws are never predicted.** This is common in football models, but it means accuracy alone flatters the model. The class distribution favors home wins, and the model leans heavily toward them.
- **The probabilities matter more than the labels.** The model is better used as a probability estimator than as a hard classifier.
- **The bridge model is a rough fit** (R² ≈ 0.56 on 78 teams), so strength scores for teams with little World Cup history are approximate.
- **"Home" in World Cup data is nominal.** Only host nations play at home, so the home-advantage term is learned from limited data.
- **The train/test split is random, not chronological.** A time-based split would be a stricter test of how the model predicts future matches.
- **Squad strength uses FIFA 23 ratings.** They predate the current FIFA ranking snapshot and may not reflect current squads.

## Roadmap

- [ ] Re-enable the Poisson scoreline output in `predict_match()`
- [ ] Use a chronological train/test split and report log loss / Brier score alongside accuracy
- [ ] Use the 2026 schedule to simulate the full tournament
- [ ] Add the unused FIFA editions and the 2022 ranking as features
- [ ] Explore models that handle draws better (e.g. ordinal regression)

## Data sources

Match history, FIFA rankings and player ratings come from publicly available football datasets. Add links and licenses for each source here before publishing.

## License

Add a license of your choice (e.g. MIT).
