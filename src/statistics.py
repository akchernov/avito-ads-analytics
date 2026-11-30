"""CTR intervals for descriptive counts and a clustered observational contrast."""
import numpy as np
import pandas as pd
from scipy.stats import norm


def wilson(clicks, impressions, confidence: float = 0.95):
    """Return binomial score bounds; impressions within a user may be dependent."""
    k = np.asarray(clicks, dtype=float)
    n = np.asarray(impressions, dtype=float)
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between zero and one")
    if np.any(~np.isfinite(n) | ~np.isfinite(k) | (n <= 0) | (k < 0) | (k > n)):
        raise ValueError("Wilson intervals require 0 <= clicks <= impressions and positive impressions")
    z = norm.ppf((1 + confidence) / 2)
    raw = k / n
    denom = 1 + z**2 / n
    center = (raw + z**2 / (2 * n)) / denom
    radius = z * np.sqrt(raw * (1 - raw) / n + z**2 / (4 * n**2)) / denom
    return np.maximum(0, center - radius), np.minimum(1, center + radius)


def user_clusters(frame: pd.DataFrame) -> pd.Series:
    """Namespace cookie IDs and fall back to search ID when the cookie is missing."""
    user = frame["user_id"].astype("Int64").astype("string")
    search = frame["search_id"].astype("Int64").astype("string")
    return ("user:" + user).fillna("search:" + search)


def login_contrast(frame: pd.DataFrame, repeats: int = 1000, seed: int = 42) -> dict:
    """Resample whole users, retaining exposures in both login groups together."""
    known = frame.loc[frame["logged_on"].isin([0, 1]), ["logged_on", "search_id", "user_id", "is_click"]].copy()
    known["cluster"] = user_clusters(known)
    table = (
        known.groupby(["cluster", "logged_on"])["is_click"].agg(["size", "sum"])
        .unstack(fill_value=0).reindex(columns=pd.MultiIndex.from_product([["size", "sum"], [0, 1]]), fill_value=0)
    )
    counts = table.to_numpy(dtype=np.int64)
    total = counts.sum(axis=0)
    if repeats <= 0 or len(counts) < 2 or min(total[:2]) == 0:
        return {"status": "insufficient data", "clusters": len(counts)}
    ctr_guest, ctr_login = total[2:] / total[:2]
    rng = np.random.default_rng(seed)
    deltas = []
    relative = []
    for _ in range(repeats):
        sampled = counts[rng.integers(len(counts), size=len(counts))].sum(axis=0)
        if min(sampled[:2]) > 0:
            guest, login = sampled[2:] / sampled[:2]
            deltas.append(login - guest)
            if guest > 0:
                relative.append(login / guest)
    # When many resamples lose one cohort or all guest clicks, suppress unstable bounds.
    return {
        "status": "estimated",
        "clusters": len(counts),
        "cookie_unknown_impressions": int(known["user_id"].isna().sum()),
        "guest_ctr": float(ctr_guest),
        "logged_in_ctr": float(ctr_login),
        "absolute_ctr_difference": float(ctr_login - ctr_guest),
        "absolute_95_ci": np.quantile(deltas, [0.025, 0.975]).tolist() if len(deltas) >= 0.95 * repeats else None,
        "risk_ratio": float(ctr_login / ctr_guest) if ctr_guest > 0 else None,
        "ratio_95_ci": np.quantile(relative, [0.025, 0.975]).tolist() if len(relative) >= 0.95 * repeats else None,
        "repeats": repeats,
        "valid_difference_draws": len(deltas),
        "valid_ratio_draws": len(relative),
    }


def paired_log_loss_gain(frame: pd.DataFrame, baseline, candidate, repeats: int, seed: int) -> dict:
    """Bootstrap the fixed forecasts' per-impression log-loss difference by user."""
    y = frame["is_click"].to_numpy()
    epsilon = np.finfo(float).eps
    baseline, candidate = np.clip(np.asarray([baseline, candidate]), epsilon, 1 - epsilon)
    gain = np.where(y == 1, np.log(candidate / baseline), np.log((1 - candidate) / (1 - baseline)))
    clusters = pd.DataFrame({"cluster": user_clusters(frame), "gain": gain}).groupby("cluster")["gain"]
    table = clusters.agg(["size", "sum"]).to_numpy()
    low_high = None
    if len(table) >= 2 and repeats > 0:
        rng = np.random.default_rng(seed)
        draws = np.empty(repeats)
        for i in range(repeats):
            total = table[rng.integers(len(table), size=len(table))].sum(axis=0)
            draws[i] = total[1] / total[0]
        low_high = np.quantile(draws, [0.025, 0.975]).tolist()
    return {"mean_log_loss_gain": float(np.mean(gain)), "cluster_95_ci": low_high,
            "clusters": len(table), "repeats": repeats}
