"""Chronological probability forecasting for contextual ad impressions."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

FREQ = ["search_location_id", "search_category_id", "ad_category_id", "user_device_id"]
CONTINUOUS = ["hour_sin", "hour_cos", "weekday_sin", "weekday_cos", "log_price", *FREQ]
DISCRETE = ["position", "logged_on", "category_match"]
FEATURE_INPUTS = ["search_date", "hist_ctr", "price", "position", "logged_on", *FREQ]


@dataclass
class Experiment:
    summary: dict
    holdout: pd.DataFrame
    predictions: dict[str, np.ndarray]


def chronological_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Divide dated rows into about 60/20/20%, preserving ties and searches."""
    dated = frame.dropna(subset=["search_date"]).sort_values(["search_date", "stream_row"])
    if len(dated) < 5:
        raise ValueError("At least five dated impressions are required")
    t1 = dated["search_date"].iloc[3 * len(dated) // 5]
    t2 = dated["search_date"].iloc[4 * len(dated) // 5]
    partitions = (
        dated[dated["search_date"] < t1],
        dated[(dated["search_date"] >= t1) & (dated["search_date"] < t2)],
        dated[dated["search_date"] >= t2],
    )
    if any(part["is_click"].nunique() != 2 for part in partitions):
        raise ValueError("Each time partition must contain both labels. Use a broader period.")
    return partitions


class ContextFeatures(TransformerMixin, BaseEstimator):
    """Learn relative frequency encoding from training data only."""

    def fit(self, frame: pd.DataFrame, y=None):
        self.frequencies_ = {column: frame[column].value_counts() / len(frame) for column in FREQ}
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        date = frame["search_date"]
        hour_angle = date.dt.hour * (2 * np.pi / 24)
        weekday_angle = date.dt.dayofweek * (2 * np.pi / 7)
        features = frame[["hist_ctr", "position", "logged_on"]].astype(float).copy()
        for column, values in self.frequencies_.items():
            features[column] = frame[column].map(values).fillna(0)
        positive_price = frame["price"].where(frame["price"] >= 0)
        features["log_price"] = np.log1p(positive_price)
        features["hour_sin"], features["hour_cos"] = np.sin(hour_angle), np.cos(hour_angle)
        features["weekday_sin"], features["weekday_cos"] = np.sin(weekday_angle), np.cos(weekday_angle)
        comparable = frame[["search_category_id", "ad_category_id"]].notna().all(axis=1)
        features["category_match"] = frame["search_category_id"].eq(frame["ad_category_id"]).where(comparable).astype(float)
        return features


def pipeline(estimator, history: bool = True):
    numerical = [*CONTINUOUS, "hist_ctr"] if history else CONTINUOUS
    transformer = ColumnTransformer(
        [
            ("numeric", make_pipeline(SimpleImputer(add_indicator=True, keep_empty_features=True), StandardScaler()), numerical),
            ("category", make_pipeline(SimpleImputer(strategy="constant", fill_value=-1),
                                       OneHotEncoder(handle_unknown="ignore", sparse_output=False)), DISCRETE),
        ],
        verbose_feature_names_out=False,
    )
    return make_pipeline(ContextFeatures(), transformer, estimator)


def metrics(y, predictions) -> dict[str, float]:
    return {
        "log_loss": float(log_loss(y, predictions, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y, predictions)),
        "average_precision": float(average_precision_score(y, predictions)),
        "brier": float(brier_score_loss(y, predictions)),
        "mean_prediction": float(np.mean(predictions)),
    }


def summarize_fold(part: pd.DataFrame) -> dict:
    return {
        "impressions": len(part), "clicks": int(part["is_click"].sum()),
        "ctr": float(part["is_click"].mean()), "searches": int(part["search_id"].nunique()),
        "known_users": int(part["user_id"].nunique()),
        "first": part["search_date"].min().isoformat(), "last": part["search_date"].max().isoformat(),
    }


def error_slices(train: pd.DataFrame, holdout: pd.DataFrame, predictions) -> list[dict]:
    known_users = holdout["user_id"].isin(train["user_id"].dropna().unique())
    slices = holdout.assign(
        cohort=np.select([holdout["user_id"].isna(), known_users], ["Unknown", "Seen"], default="Unseen"),
        probability=predictions,
    )
    result = []
    for field in ("cohort", "position", "logged_on"):
        for value, rows in slices.groupby(field, dropna=False):
            y, p = rows["is_click"], rows["probability"]
            result.append({
                "field": field, "value": "Unknown" if pd.isna(value) else str(value),
                "impressions": len(rows), "clicks": int(y.sum()),
                "ctr": float(y.mean()), "mean_prediction": float(p.mean()),
                "log_loss": float(log_loss(y, p, labels=[0, 1])),
                "average_precision": float(average_precision_score(y, p)) if y.nunique() == 2 else None,
            })
    return result


def run(frame: pd.DataFrame, seed: int = 42, importance_repeats: int = 3) -> Experiment:
    """Select on validation log loss and evaluate once on future impressions."""
    training, validation, holdout = chronological_split(frame)
    x_train, x_val, x_test = (part[FEATURE_INPUTS] for part in (training, validation, holdout))
    y_train, y_val, y_test = (part["is_click"] for part in (training, validation, holdout))
    prevalence = float(y_train.mean())

    def constant(x):
        return np.full(len(x), prevalence)

    def source_history(x):
        return x["hist_ctr"].fillna(prevalence).clip(1e-7, 1 - 1e-7).to_numpy()

    methods = {
        "Train CTR": constant,
        "Provided HistCTR": source_history,
    }
    config = {
        "Logistic regression": [LogisticRegression(C=c, max_iter=300) for c in (0.1, 1.0)],
        "Logistic without HistCTR": [LogisticRegression(C=c, max_iter=300) for c in (0.1, 1.0)],
        "Decision tree": [DecisionTreeClassifier(max_depth=d, min_samples_leaf=100, random_state=seed)
                          for d in (2, 5)],
        "Random forest": [RandomForestClassifier(n_estimators=60, max_depth=d, min_samples_leaf=60,
                                                  n_jobs=2, random_state=seed) for d in (5, 10)],
        "Histogram gradient boosting": [
            HistGradientBoostingClassifier(max_iter=i, max_leaf_nodes=15, min_samples_leaf=60,
                                           learning_rate=0.05, random_state=seed, early_stopping=False)
            for i in (60, 120)
        ],
    }
    validation_loss = {name: metrics(y_val, score(x_val))["log_loss"] for name, score in methods.items()}
    estimators = {}
    grid = []
    test_scores = {}
    with threadpool_limits(limits=2):
        for name, candidates in config.items():
            best = float("inf")
            for candidate in candidates:
                estimate = pipeline(candidate, history=name != "Logistic without HistCTR").fit(x_train, y_train)
                val_loss = float(log_loss(y_val, estimate.predict_proba(x_val)[:, 1], labels=[0, 1]))
                grid.append({"model": name, "params": repr(candidate), "validation_log_loss": val_loss})
                if val_loss < best:
                    best, estimators[name] = val_loss, estimate
            validation_loss[name] = best
        winner = min(validation_loss, key=validation_loss.get)
        for name, score in methods.items():
            test_scores[name] = score(x_test)
        for name, estimate in estimators.items():
            test_scores[name] = estimate.predict_proba(x_test)[:, 1]
        logistic = estimators["Logistic regression"]
        coefs = dict(zip(
            logistic.steps[1][1].get_feature_names_out(),
            logistic.steps[2][1].coef_[0].tolist(),
        ))
        importance = {}
        if winner in estimators and importance_repeats > 0:
            sampled = x_test.sample(min(len(x_test), 25_000), random_state=seed)
            diagnostics = permutation_importance(
                estimators[winner], sampled, y_test.loc[sampled.index],
                scoring="neg_log_loss", n_repeats=importance_repeats, random_state=seed,
            )
            importance = dict(zip(sampled.columns, diagnostics.importances_mean.tolist()))
    summary = {
        "validation_winner": winner,
        "splits": {name: summarize_fold(part) for name, part in
                   zip(("train", "validation", "test"), (training, validation, holdout))},
        "excluded_without_timestamp": int(frame["search_date"].isna().sum()),
        "validation_grid": grid,
        "metrics": [{"model": name, "validation_log_loss": validation_loss[name], **metrics(y_test, values)}
                    for name, values in test_scores.items()],
        "logistic_coefficients": coefs,
        "permutation_log_loss_increase": importance,
        "test_error_slices": error_slices(training, holdout, test_scores[winner]),
    }
    return Experiment(summary, holdout, test_scores)
