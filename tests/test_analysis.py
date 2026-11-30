from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.database import project_rows
from src.modeling import ContextFeatures, chronological_split, metrics
from src.statistics import login_contrast, paired_log_loss_gain, wilson


def test_import_projects_columns_and_preserves_nulls(tmp_path: Path):
    path = tmp_path / "SearchInfo.tsv"
    path.write_text("SearchCategoryID\tSearchID\tSearchQuery\n\\N\t2\tquery with \"quote\"\n", encoding="utf-8-sig")
    assert list(project_rows(path, ("SearchID", "SearchCategoryID|CategoryID"))) == [("2", None)]


def test_import_rejects_structural_mismatch(tmp_path):
    path = tmp_path / "SearchInfo.tsv"
    path.write_text("SearchID\tUserID\n1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="wrong number"):
        list(project_rows(path, ("SearchID",)))


def test_chronological_split_keeps_searches_and_ties_together():
    data = pd.DataFrame({
        "stream_row": np.arange(40),
        "search_id": np.arange(40) // 2,
        "search_date": pd.Timestamp("2025-01-01") + pd.to_timedelta(np.arange(40) // 4, unit="D"),
        "is_click": np.arange(40) % 2,
    })
    train, val, test = chronological_split(data.sample(frac=1, random_state=19))
    assert len(train) + len(val) + len(test) == len(data)
    for earlier, later in ((train, val), (val, test)):
        assert earlier.search_date.max() < later.search_date.min()
        assert not set(earlier.search_id) & set(later.search_id)


def test_split_requires_clicks_in_each_period():
    frame = pd.DataFrame({
        "stream_row": np.arange(10),
        "search_date": pd.date_range("2025-01-01", periods=10),
        "is_click": [0, 1] * 4 + [0, 0],
    })
    with pytest.raises(ValueError, match="both labels"):
        chronological_split(frame)


def test_frequencies_are_fitted_on_train_and_unknown_price_stays_missing():
    frame = pd.DataFrame({
        "search_date": pd.date_range("2025-01-01", periods=3),
        "hist_ctr": [0.02, 0.04, 0.03], "position": [1, 7, 1],
        "logged_on": [1, 0, np.nan], "price": [0.0, 150.0, -1.0],
        "search_location_id": [2, 2, 3], "search_category_id": [1, 2, 1],
        "ad_category_id": [2, 2, np.nan], "user_device_id": [1, 2, 2],
    })
    fit = ContextFeatures().fit(frame.iloc[:2])
    transformed = fit.transform(frame)
    assert transformed["search_location_id"].tolist() == [1.0, 1.0, 0.0]
    assert transformed["user_device_id"].tolist() == [0.5, 0.5, 0.5]
    assert transformed.loc[0, "log_price"] == 0
    assert np.isnan(transformed.loc[2, "log_price"])
    assert np.isnan(transformed.loc[2, "category_match"])


def test_rare_event_metrics_match_constant_baseline():
    values = metrics([0, 0, 0, 1], np.full(4, 0.25))
    assert values["roc_auc"] == pytest.approx(0.5)
    assert values["average_precision"] == pytest.approx(0.25)
    assert values["brier"] == pytest.approx(0.1875)


def test_wilson_intervals_at_boundary():
    low, high = wilson([0, 100], [100, 100])
    assert list(low) == pytest.approx([0, 0.9630065])
    assert list(high) == pytest.approx([0.0369935, 1])


def test_paired_cluster_contrast():
    cohort = pd.DataFrame({
        "search_id": range(12), "user_id": np.repeat([21, 22, 23], 4),
        "logged_on": [0, 0, 1, 1] * 3, "is_click": [1, 0, 1, 1] * 3,
    })
    result = login_contrast(cohort, repeats=100, seed=17)
    assert result["clusters"] == 3
    assert result["absolute_95_ci"] == pytest.approx([0.5, 0.5])
    assert result["ratio_95_ci"] == pytest.approx([2, 2])


def test_paired_log_loss_gain_matches_metric_difference():
    frame = pd.DataFrame({"search_id": [7, 7, 8, 8], "user_id": [21, 21, 22, 22],
                          "is_click": [0, 1, 0, 1]}, index=[7, 11, 12, 15])
    baseline = np.full(4, 0.50)
    candidate = [0.25, 0.75] * 2
    result = paired_log_loss_gain(frame, baseline, candidate, repeats=20, seed=17)
    difference = metrics(frame["is_click"], baseline)["log_loss"] - metrics(frame["is_click"], candidate)["log_loss"]
    assert result["clusters"] == 2
    assert result["mean_log_loss_gain"] == pytest.approx(difference)
    assert result["cluster_95_ci"] == pytest.approx([difference, difference])
