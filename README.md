# Kaggle_Competition_Spotify_Churn_Prediction

**Churn Prediction 26/27**: predicting which users of a music streaming service will cancel in the 10 days after 20 November 2018.

Final project, Python for Data Science (instructor: Mathurin Massias). Gaspard Ceccato & Maxime Arbey.

📄 **Full report: [Churn_Prediction_Final_Report.pdf](Churn_Prediction_Final_Report.pdf)**. This README summarises it.

## Results at a glance

| | |
|---|---|
| Final model | class-weighted **HistGradientBoosting** on **11 features** |
| Validation (temporal CV) | balanced accuracy **0.690** |
| Kaggle public leaderboard | **0.667** (best public submission: 0.702) |
| Kaggle private leaderboard | **0.638** (all serious submissions: 0.636–0.644) |
| Submissions | 18 |

## Where to start

| Notebook | What it does |
|---|---|
| [`Kaggle_Final_Version.ipynb`](Kaggle_Final_Version.ipynb) | **Final version**: features, time cut-offs, model comparison, predictions, permutation importance |
| [`Kaggle_exploration_Maxime.ipynb`](Kaggle_exploration_Maxime.ipynb) | Data exploration and correlation matrix of the first version |

```
├── Kaggle_Final_Version.ipynb       final version
├── Kaggle_exploration_Maxime.ipynb  exploration
├── Churn_Prediction_Final_Report.pdf  final report
├── data/                            train.parquet and test.parquet (not on GitHub, see below)
├── predictions/                     Kaggle submission files (CSV)
├── graphiques/                      correlation matrix, permutation importance
├── brouillon_Maxime/                intermediate versions of the notebooks
└── claude/                          Claude-assisted exploration (nuit, nuit2, nuit3), each with a LISEZMOI.md
```

## The task

For each of the 2,904 users of the test set, predict whether they will reach the page `Cancellation Confirmation` in the 10 days following 20 November 2018. The metric is the **balanced accuracy** (BA), the mean of recall and specificity, and the output is a 0/1 label per user.

## 1. Understanding the data

The training file is an event log: 17.5 million rows, one per action, from 1 October to 20 November 2018, for 19,140 users. Four columns carry almost everything:

- **`page`** is the heart of the dataset: counting pages per user gives listening volume, likes, dislikes, ads and errors.
- **`auth`** switches to `Cancelled` exactly 4,271 times, the same number as `Cancellation Confirmation`: it is the target itself, so it cannot be a feature.
- **`time`** lets us build history, recency and trends. It is also where we created a leak at first (see below).
- **`level`** tells free from paid users, which turned out to matter a lot.

The other columns (location, device, gender, artists) describe who the user is rather than what happens in the app. NextSong is 82% of the log, while a `Cancel` is rare and only ever appears right after four pages (Roll Advert, Downgrade, Settings, Thumbs Down), with very different odds for free and paid users.

## 2. Feature engineering: build wide, then cut

Our first `clean` function produced around 45 variables per user, computed over the whole period, evaluated with a random cross-validation. The correlation matrix taught us two things:

- Almost all raw counts are correlated at 0.8–0.99 with NextSong: they all measure how much a person listens. We replaced counts by **ratios per song** and **rates per day** of history.
- The time-based features were too good to be true (0.61 for the inactivity at 20/11, −0.41 for the listening trend). This was **leakage**: a user who has already cancelled simply stops appearing, so "inactive lately" is the consequence of churn, not a warning sign. This is what made us move to a **split on time**.

Permutation importance then removed what did nothing. We ended with **11 features**: four ratios (likes, dislikes, ads, downgrade visits), average inactivity, active days over the last 10 days, a listening trend, the subscription path (e.g. free→paid), thumbs down and sessions per day, and **`expo_pj`**.

`expo_pj` is a weighted version of the "frustrations": each trigger page counts with its measured probability of being followed by a `Cancel`, summed per day of history. It is the best single variable we found (AUC 0.712 vs 0.700 for `frustrations_per_day`), it replaced the latter and became the model's most important feature.

![Permutation importance of the 11 final features](graphiques/importance_variables_finales.png)

## 3. Modelling

**Turning a log into a supervised problem.** We cut the training log at 8 dates (every 4 days, last one on 10 November). For each cut-off, features are computed only on what happened before, users who had already left are removed, and the label is 1 if the user churns in the following 10 days. Stacking the snapshots gives 122,588 rows with 5.1% of churners. Each validation fold trains on snapshots at least 10 days older than the one it is evaluated on, so no label from the future leaks into training.

**The pipeline.** A `make_column_transformer` (one-hot encoding for `subscription_type`, standard scaling for the numbers), then one of five classifiers, tuned with `GridSearchCV` on the temporal folds and directly maximising the balanced accuracy. Every model uses **class weights**: one churner weighs as much as ~19 non-churners.

| Model | Balanced accuracy (temporal CV) |
|---|---|
| **HistGradientBoosting** | **0.690** |
| XGBoost | 0.687 |
| LightGBM | 0.687 |
| Random Forest | 0.681 |
| Logistic Regression | 0.668 |

The three boosting models finish within 0.003 of each other.

## 4. Predictions, results and lessons

The final file predicts 43.8% of 1s, which looks absurd for a 5% churn rate but is what the metric asks for: missing a churner costs as much as wrongly flagging 19 loyal users. Churn here behaves like a lottery drawn at each ad or thumbs down: we can rank risk, not guess the draw.

What we learned:
- **We misread the test set** at first, hence the static first version and its leak (last connection alone reached an AUC of 0.875).
- **Computation time**: features for many cut-offs on 17.5 M rows, times grid searches, took too long. We kept 8 cut-offs, loaded only the needed columns and reduced the grids.
- **Every search pushed towards strong regularisation**: the signal is weak and noisy, and a simple model generalises better.
- **The public leaderboard is noisy**: with ~1,450 users, the same model can move by ±0.03. Our best public file (0.702) scored 0.643 in private.

## 5. How we used Claude

Once our own model was built, we used Claude to try to push the score further: new variables (locations, artists, listening diversity, devices, local time, music-taste clusters) and other ways to model (Optuna, ensembles, a survival model, a neural network). The profile variables carry no signal (AUC ≈ 0.50) and adding them lowers the BA. Every approach hit the same ceiling of BA ≈ 0.69–0.70 in validation. The one idea we kept is `expo_pj`. These experiments are in [`claude/`](claude/).

Caveat: `expo_pj`'s probabilities use the whole training log, so its validation score is slightly optimistic.

## How to run

1. Download `train.parquet` and `test.parquet` from the Kaggle competition page and put them in `data/`.
2. Install `pandas`, `numpy`, `scikit-learn`, `xgboost`, `lightgbm`, `matplotlib` and `seaborn`.
3. Open `Kaggle_Final_Version.ipynb` from the root of the repository and run all cells. The submission CSV is written to `predictions/`, the figure to `graphiques/`.
