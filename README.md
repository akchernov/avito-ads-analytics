# Avito Ads: User Behavior Analysis & CTR Prediction

This independent course-derived project uses a historical advertising schema to study contextual click-through rate and forecast click probabilities on a later period. It brings together PostgreSQL data quality checks, SQL analytics, cluster-aware inference and chronological model evaluation.

The [synthetic demo](reports/demo/index.html) processes **72,000 stream rows**, including **48,000 contextual impressions and 692 clicks**. The joined table preserves the contextual impression count. The validation-selected random forest reduced holdout log loss from **0.06321** to **0.06270**, with a user-cluster 95% interval for the improvement of **[−0.00088, 0.00172]**. These results describe generated traffic. Open the demo HTML in a browser or use the [saved aggregates](reports/demo/summary.json).

## Questions

- How does observed CTR vary with time, position, login status, ad category and price?
- How much ranking information does the supplied historical CTR contain? How sensitive are forecasts to removing it?
- Which model gives the best validation log loss, and how does it calibrate on later traffic and previously unseen cookie IDs?

## Data and grain

The data contract follows the **2015 Kaggle Avito Context Ad Clicks** competition. A fact row is a logged impression. The analytical cohort includes `ObjectType = 3` with a known binary click label. A left join preserves impressions with missing dimensions. The surrogate `stream_row` preserves source order, while repeated `(search_id, ad_id, position)` combinations and conflicting labels are reported separately. The project is unaffiliated with Avito and Kaggle. [Kaggle schema](https://www.kaggle.com/competitions/avito-context-ad-clicks/data)

```mermaid
erDiagram
    SEARCH_INFO o|--o{ TRAIN_SEARCH_STREAM : "search_id"
    ADS_INFO o|--o{ TRAIN_SEARCH_STREAM : "ad_id"
    USER_INFO o|--o{ SEARCH_INFO : "user_id"
    CATEGORY o|--o{ SEARCH_INFO : "search category"
    CATEGORY o|--o{ ADS_INFO : "ad category"
    LOCATION o|--o{ SEARCH_INFO : "search location"
```

The diagram shows analytical joins with optional dimension matches. The SQL schema enforces dimension-key uniqueness and measures missing relationships. Ad geo-targeting is preserved as an input column. The source documentation describes it as null for contextual ads.

## Method

1. **Load and validate.** Stream selected columns from six TSVs into PostgreSQL with `COPY FROM STDIN`. Count labels, missing keys, unexpected positions, invalid probabilities, duplicates and the row delta after joining.
2. **Describe traffic.** Compute daily volume, weighted seven-day CTR, segment CTR and ranks, Wilson intervals and missingness. Compare the raw login groups using a bootstrap that resamples whole cookie clusters and keeps both exposure groups together. Use the search as the fallback cluster when no cookie is known.
3. **Forecast.** Hold timestamp ties together in an approximately 60/20/20 split. Fit medians, category frequencies, encoders and scalers on the training period. Compare training prevalence, supplied HistCTR, logistic regression with and without HistCTR, a tree, a forest and histogram boosting. Select hyperparameters by validation log loss.
4. **Evaluate.** Report log loss, average precision, ROC-AUC, Brier score, precision–recall and reliability curves on the final period. Measure the winner’s log-loss gain over the constant baseline with paired user-level resampling. Report error slices, logistic coefficients and holdout permutation importance where a fitted model wins validation.

## Results on generated traffic

| Holdout comparison | Log loss | ROC-AUC | Average precision | Brier |
|---|---:|---:|---:|---:|
| Training CTR baseline | 0.063212 | 0.500 | 0.01146 | 0.011344 |
| Provided HistCTR | 0.064472 | 0.621 | 0.01853 | 0.011577 |
| Logistic regression | 0.062296 | 0.621 | 0.01815 | 0.011350 |
| Logistic without HistCTR | 0.062872 | 0.584 | 0.01655 | 0.011352 |
| Random forest, selected on validation | 0.062704 | 0.616 | 0.01777 | 0.011368 |

The holdout contains **9,600 impressions and 110 clicks**. The supplied HistCTR ranks clicks better than training prevalence in this generated setting, while its log loss is worse. Both logistic variants tuned regularization over the same grid. The selected forest overpredicts on the later period and its gain interval includes zero. The generated logged-in CTR is 0.524 percentage points below guest CTR, with a user-cluster 95% interval of [−0.732, −0.302] points.

![Synthetic traffic and CTR by day and position](reports/demo/traffic.png)

## Run

Use Python 3.12, PostgreSQL and a fresh local database. Install dependencies in an isolated virtual environment. On Windows use `.venv\Scripts\python.exe` in place of `.venv/bin/python` in the commands below.

```sh
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
createdb -h 127.0.0.1 -U YOUR_LOCAL_ROLE avito_demo
```

Set `AVITO_DSN` in your shell to `host=127.0.0.1 dbname=avito_demo user=YOUR_LOCAL_ROLE`, using local PostgreSQL credentials or a service if required. Then run:

```sh
.venv/bin/python -m src demo --output runs/demo
.venv/bin/python -m pytest -q
.venv/bin/python -m http.server 8000 --bind 127.0.0.1 --directory runs/demo
```

Open http://127.0.0.1:8000/ for the HTML report. To rerun analysis against the existing database use `python -m src analyze --output runs/demo`. To include the PostgreSQL integration test, set `AVITO_TEST_DSN` to a separate empty test database before running pytest. The smoke run and SQL test were executed against PostgreSQL 19 on Windows. The GitHub Actions workflow runs the fast unit suite.

See [data contract and loading](data/README.md) for authorized historical use, the search hash sample and memory guard. `sql/` holds the schema, views and SQL analyses. `src/` holds the loader, generator, statistics, modeling and report. `reports/demo/` contains the checked-in synthetic run.

## Limitations

The competition observed selected users and logged positions, and a file prefix may cover different dates or cohorts than the entire stream. The original TSVs were unavailable locally and the competition restricts use. The historical execution path was not run against those files. The supplied HistCTR is described as computed at impression time, but its production lineage and future-data exclusion cannot be verified with the schema alone. User-level resampling addresses dependence within cookie clusters. Dependence across users who see the same ads and temporal correlation can still affect uncertainty. Wilson intervals assume independent Bernoulli rows and are presented as descriptive intervals. Segment ranks are exploratory, and observed CTR differences reflect selection as well as user behavior.

## Authors and provenance

Course notebook credited by source filename to Andrey Chernov, Stepchenko and Erokhin. The original group contribution breakdown is undocumented. This portfolio version adds PostgreSQL, chronological evaluation, statistical estimates and reports through AI-assisted development. The original coursework and its outputs are kept separately.

[Kaggle competition rules](https://www.kaggle.com/c/avito-context-ad-clicks/rules) · [PostgreSQL COPY](https://www.postgresql.org/docs/17/sql-copy.html)
