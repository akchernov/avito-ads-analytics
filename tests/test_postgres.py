"""Optional integration check. Set AVITO_TEST_DSN to an empty test database."""
import os

import pytest

from src.database import connect, dataframe, load, script
from src.synthetic import generate


@pytest.mark.skipif(not os.environ.get("AVITO_TEST_DSN"), reason="requires an empty PostgreSQL test database")
def test_postgresql_copy_join_and_segments(tmp_path, monkeypatch):
    monkeypatch.setenv("AVITO_DSN", os.environ["AVITO_TEST_DSN"])
    generate(tmp_path, searches=550, seed=3)
    with connect() as db:
        assert db.execute("SELECT to_regnamespace('avito')").fetchone()[0] is None, "Use an empty database"
    load(tmp_path, "synthetic", limit=1200)
    with connect() as db:
        quality = dataframe(db, script("quality.sql")).iloc[0]
        assert quality["stream_rows"] == 1200
        assert quality["joined_rows"] == 800
        assert quality["join_row_delta"] == 0
        assert quality["missing_search_key"] == 0
        assert quality["missing_ad_key"] == 0
        daily = dataframe(db, "SELECT * FROM avito.daily_ctr ORDER BY day")
        assert daily["impressions"].sum() == 800
        first_window = daily.iloc[:7]
        assert first_window.iloc[-1]["rolling_ctr_7d"] == pytest.approx(
            first_window["clicks"].sum() / first_window["impressions"].sum()
        )
        segments = dataframe(db, script("segments.sql"))
        assert (segments.groupby("segment")["impressions"].sum() == 800).all()
        assert set(segments[segments["segment"] == "Login"]["value"]) == {"0", "1", "Unknown"}
    with pytest.raises(ValueError, match="already contains"):
        load(tmp_path, "synthetic")
