"""Generate fictional search sessions and clicks to exercise the full pipeline."""
import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from .database import TABLES


def write_tsv(path: Path, fields, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow([field.split("|")[0] for field in fields])
        writer.writerows(rows)


def generate(directory: Path, searches: int = 24_000, seed: int = 42) -> None:
    """Create synthetic dimension/stream TSVs with repeated users and temporal drift."""
    if searches < 500:
        raise ValueError("Use at least 500 searches")
    rng = np.random.default_rng(seed)
    users = max(60, searches // 5)
    ads = max(90, searches // 15)
    ad_category = rng.integers(1, 10, size=ads)
    ad_signal = rng.normal(0, 0.8, size=ads)
    prices = np.round(rng.lognormal(8, 1.4, size=ads), 2)
    login_prob = rng.beta(1.8, 3.5, size=users)
    user_signal = rng.normal(0, 0.65, size=users)
    start = datetime(2025, 1, 1)
    search_rows = []
    stream_rows = []
    for i in range(searches):
        day = i * 30 // searches
        # New cohorts arrive throughout the month. A common core remains available.
        pool = max(1, users * (12 + day) // 42)
        user = rng.integers(pool)
        hour = rng.integers(24)
        timestamp = start + timedelta(days=day, hours=int(hour), seconds=int(rng.integers(3600)))
        login = int(rng.random() < login_prob[user])
        query_category = rng.integers(1, 10)
        search_rows.append((i + 1, timestamp.isoformat(sep=" "), user + 1, login if i % 91 else None,
                            rng.integers(1, 15), query_category))
        for index, (position, ad) in enumerate(zip((1, 7, 2), rng.choice(ads, 3, replace=False))):
            is_context = index < 2
            hist = expit(logit(0.012) + 0.65 * ad_signal[ad] + rng.normal(0, 0.8))
            log_odds = (
                logit(0.007) + ad_signal[ad] + user_signal[user]
                + 0.65 * (position == 1) - 0.50 * login
                + 0.45 * (query_category == ad_category[ad]) + 0.25 * np.sin(hour / 24 * 2 * np.pi)
                + 0.12 * (np.log1p(prices[ad]) - 8) - 0.35 * (day >= 23)
            )
            click = int(rng.random() < expit(log_odds)) if is_context else None
            stream_rows.append((i + 1, ad + 1, position, 3 if is_context else 1,
                                round(float(hist), 7) if is_context and rng.random() > 0.07 else None, click))
    rows = {
        "Category": ((i, 2, None, None) for i in range(1, 10)),
        "Location": ((i, 2, i, None) for i in range(1, 15)),
        "UserInfo": ((i + 1, int(rng.integers(1, 10))) for i in range(users)),
        "AdsInfo": ((i + 1, None, ad_category[i], prices[i] if i % 17 else None) for i in range(ads)),
        "SearchInfo": search_rows,
        "trainSearchStream": stream_rows,
    }
    for name, (_, fields) in TABLES.items():
        write_tsv(directory / f"{name}.tsv", fields, rows[name])
