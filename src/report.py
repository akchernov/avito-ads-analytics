"""Write aggregate tables and a portable HTML report."""
import json
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from .modeling import Experiment

COLORS = ["#688398", "#b7602d", "#096855", "#884b83", "#315d92", "#a88120", "#b33d53"]


def write_figures(
    directory: Path, daily: pd.DataFrame, segments: pd.DataFrame, frame: pd.DataFrame,
    study: Experiment, provenance: str, compact: bool = False,
) -> None:
    grid = (4, 1) if compact else (2, 2)
    suffix = "-compact" if compact else ""
    fig, panels = plt.subplots(*grid, figsize=(5.8, 12) if compact else (11, 6.5), layout="constrained")
    axes = panels.reshape((2, 2))
    axes[0, 0].bar(daily["day"], daily["impressions"], color=COLORS[0])
    axes[0, 0].set(title="Dated impressions by day", ylabel="Impressions")
    axes[0, 1].plot(daily["day"], 100 * daily["ctr"], color=COLORS[0], label="Daily")
    axes[0, 1].plot(daily["day"], 100 * daily["rolling_ctr_7d"], color=COLORS[2], label="7-day weighted")
    axes[0, 1].set(title="CTR over time", ylabel="CTR (%)")
    axes[0, 1].legend(frameon=False)
    for ax in axes[0]:
        ax.tick_params(axis="x", labelrotation=25)
    pos = segments.loc[segments["segment"] == "Position"].sort_values("value")
    ctr, low, high = (100 * pos[name].to_numpy() for name in ("ctr", "wilson_low", "wilson_high"))
    axes[1, 0].bar(pos["value"], ctr, color=COLORS[2], alpha=0.7)
    axes[1, 0].errorbar(pos["value"], ctr, [np.maximum(0, ctr - low), np.maximum(0, high - ctr)],
                       fmt="none", capsize=4, color="#182c34")
    axes[1, 0].set(title="CTR by position, binomial Wilson intervals", xlabel="Position", ylabel="CTR (%)")
    hist = frame["hist_ctr"].dropna()
    positives = hist[hist > 0]
    if len(positives):
        floor = min(float(positives.min()), 1e-3)
        axes[1, 1].hist(positives, bins=np.geomspace(floor * 0.99, 1.0, 26), color=COLORS[0])
        axes[1, 1].set_xscale("log")
    axes[1, 1].set(title=f"Positive HistCTR values ({int((hist == 0).sum()):,} zeros excluded)",
                   xlabel="Provided probability", ylabel="Impressions")
    fig.suptitle(f"Traffic and CTR — {provenance}")
    fig.savefig(directory / f"traffic{suffix}.png", dpi=135, metadata={"Software": "Avito Ads Analytics"})
    plt.close(fig)

    fig, axes = plt.subplots(
        *((3, 1) if compact else (1, 3)), figsize=(5.8, 10.0) if compact else (13, 4.1), layout="constrained"
    )
    y = study.holdout["is_click"]
    axes[0].plot([0, 1], [0, 1], color="#777777", linestyle=":")
    axes[1].axhline(y.mean(), color="#777777", linestyle=":", label="Holdout prevalence")
    for color, (name, p) in zip(COLORS, study.predictions.items()):
        fpr, tpr, _ = roc_curve(y, p)
        precision, recall, _ = precision_recall_curve(y, p)
        observed, forecast = calibration_curve(y, p, n_bins=8, strategy="quantile")
        axes[0].plot(fpr, tpr, color=color, label=name)
        axes[1].plot(recall, precision, color=color, alpha=0.8)
        axes[2].plot(forecast, observed, marker="o", markersize=3, color=color, alpha=0.8)
    maximum = max(axes[2].get_xlim()[1], axes[2].get_ylim()[1])
    axes[2].plot([0, maximum], [0, maximum], color="#777777", linestyle=":")
    axes[0].set(title="ROC", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(title="Precision–recall", xlabel="Recall", ylabel="Precision")
    axes[2].set(title="Reliability (quantile bins)", xlabel="Mean prediction", ylabel="Observed CTR")
    axes[2].set_xlim(left=0)
    axes[2].set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"Chronological holdout — {provenance}")
    fig.savefig(directory / f"evaluation{suffix}.png", dpi=135, metadata={"Software": "Avito Ads Analytics"})
    plt.close(fig)


def display_number(number) -> str:
    if number is None:
        return "Unavailable"
    if isinstance(number, (float, np.floating)):
        return f"{number:.6f}"
    return f"{number:,}" if isinstance(number, int) else escape(str(number))


def write_html(directory: Path, payload: dict) -> None:
    experiment = payload["model"]
    summary = payload["quality"]
    login = payload["login_contrast"]
    provenance = escape(payload["provenance"])
    confidence = login.get("absolute_95_ci")
    contrast = (
        f'<p>Logged-in minus guest CTR was {100 * login["absolute_ctr_difference"]:+.3f} percentage points '
        f'(95% user-cluster bootstrap interval {100 * confidence[0]:+.3f} to {100 * confidence[1]:+.3f}).</p>'
        if confidence is not None else "<p>The login contrast had insufficient data for an interval.</p>"
    )
    display_metrics = ("validation_log_loss", "log_loss", "roc_auc", "average_precision", "brier")
    gain = experiment["winner_against_train_ctr"]
    interval = gain["cluster_95_ci"]
    interval_text = (
        f' (95% user-cluster interval {interval[0]:+.6f} to {interval[1]:+.6f})' if interval else ""
    )
    rows = "\n".join(
        "<tr><th scope='row'>" + escape(row["model"]) + "</th>"
        + "".join(f"<td>{display_number(row[metric])}</td>" for metric in display_metrics) + "</tr>"
        for row in sorted(experiment["metrics"], key=lambda r: r["validation_log_loss"])
    )
    table_names = ("daily.csv", "segments.csv", "error_slices.csv", "summary.json")
    links = " · ".join(f"<a href='{filename}'>{filename}</a>" for filename in table_names)
    sample = "<p>The stream load was limited to a file prefix.</p>" if payload["row_limit"] is not None else ""
    if payload["search_sample_rate"] < 1:
        sample += (f'<p>Python diagnostics and modeling use {payload["python_impressions"]:,} impressions from a '
                   f'{payload["search_sample_rate"]:.2%} hash sample of searches. '
                   'SQL volumes and CTR tables cover the loaded stream.</p>')
    text = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Avito Ads Analytics · {provenance}</title>
<style>
body{{margin:0;background:#f3f6f5;color:#172d33;font:16px/1.57 system-ui,sans-serif}}
main{{max-width:1080px;margin:auto;padding:2rem clamp(1rem,4vw,3.7rem) 4rem}}
header,section{{background:white;border:1px solid #d9e2e1;margin-bottom:1rem;padding:clamp(1rem,3vw,2rem);border-radius:12px}}
h1,h2{{line-height:1.18}} h1{{margin:.25rem 0}} h2{{margin-top:0}}
.provenance{{display:inline-block;margin:0;color:#096855;font-weight:700;text-transform:uppercase}}
.numbers{{display:flex;flex-wrap:wrap;gap:1rem 3rem;margin-top:1.5rem}} .numbers b{{display:block;font-size:1.65rem}}
img{{display:block;width:100%;height:auto}} a{{color:#135754}}
.scroll{{overflow-x:auto}} table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
th,td{{padding:.55rem .7rem;border-bottom:1px solid #e2eae8;text-align:right;white-space:nowrap}}
th:first-child{{text-align:left}} caption{{text-align:left;margin:.4rem 0}} details{{margin-top:1rem}}
</style></head><body><main><header>
<p class="provenance">{provenance} data</p><h1>Avito Ads Analytics</h1>
<p>Contextual impression analysis and chronological click-probability evaluation.</p>{sample}
<div class="numbers">
<div><b>{display_number(summary["joined_rows"])}</b>Contextual impressions</div>
<div><b>{display_number(summary["clicks"])}</b>Clicks</div>
<div><b>{100 * summary["clicks"] / summary["joined_rows"]:.3f}%</b>Observed CTR</div>
</div></header>
<section><h2>Traffic and observed CTR</h2>{contrast}
<picture><source media="(max-width: 680px)" srcset="traffic-compact.png">
<img src="traffic.png" alt="Daily impression volume, daily and rolling CTR, position CTR, and HistCTR distribution"></picture></section>
<section><h2>Click probability on the holdout</h2>
<p>Validation log loss selected <strong>{escape(experiment["validation_winner"])}</strong>. The remaining columns use the last period.</p>
<p>Holdout log-loss gain over the constant baseline was {gain["mean_log_loss_gain"]:+.6f}{interval_text}.</p>
<div class="scroll"><table><caption>Configured model families and baselines</caption>
<thead><tr><th>Model</th><th>Validation loss</th><th>Log loss</th><th>ROC-AUC</th><th>Average precision</th><th>Brier</th></tr></thead>
<tbody>{rows}</tbody></table></div>
<picture><source media="(max-width: 680px)" srcset="evaluation-compact.png">
<img src="evaluation.png" alt="ROC, precision–recall and reliability curves for the chronological holdout"></picture>
<details><summary>Coverage and interpretation</summary>
<p>{display_number(experiment["excluded_without_timestamp"])} impressions without timestamps were excluded from modeling.
User cookie overlap is allowed across periods. The error-slice table distinguishes seen, unseen and unknown cookies.
The login comparison is observational. Position intervals use a binomial approximation and may be narrow under clustering.</p>
</details></section><section><h2>Download aggregates</h2><p>{links}</p></section>
</main></body></html>"""
    (directory / "index.html").write_text(text, encoding="utf-8")


def save(
    directory: Path, payload: dict, daily: pd.DataFrame, segments: pd.DataFrame, frame: pd.DataFrame,
    study: Experiment,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    daily.to_csv(directory / "daily.csv", index=False)
    segments.to_csv(directory / "segments.csv", index=False)
    pd.DataFrame(study.summary["test_error_slices"]).to_csv(directory / "error_slices.csv", index=False)
    (directory / "summary.json").write_text(
        json.dumps(payload, default=str, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    write_figures(directory, daily, segments, frame, study, payload["provenance"])
    write_figures(directory, daily, segments, frame, study, payload["provenance"], compact=True)
    write_html(directory, payload)
