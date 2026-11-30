"""Load documented inputs, then generate SQL/Python analytics and model evaluation."""
import argparse
import tempfile
from pathlib import Path

import numpy as np
from sklearn import __version__ as sklearn_version

from .database import connect, dataframe, load, script
from .modeling import run
from .report import save
from .statistics import login_contrast, paired_log_loss_gain, wilson
from .synthetic import generate

MODEL_COLUMNS = """stream_row, search_id, search_date, user_id, position, logged_on,
                   price, hist_ctr, search_category_id, ad_category_id,
                   search_location_id, user_device_id, is_click"""


def analyze(directory: Path, max_rows: int, seed: int, bootstrap_repeats: int, search_sample_rate: float) -> None:
    with connect() as db:
        # Share one snapshot across analytical queries.
        db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        state = db.execute("SELECT provenance, row_limit FROM avito.dataset").fetchone()
        if state is None:
            raise ValueError("Load a dataset first")
        provenance, row_limit = state
        quality = dataframe(db, script("quality.sql")).iloc[0].to_dict()
        if quality["join_row_delta"] != 0 or quality["conflicting_label_keys"] > 0:
            raise ValueError(f"Invalid joined dataset: join_row_delta={quality['join_row_delta']}, "
                             f"conflicting_label_keys={quality['conflicting_label_keys']}")
        condition = ""
        params = None
        model_rows = quality["joined_rows"]
        if search_sample_rate < 1:
            condition = "WHERE (hashint8extended(search_id, 17) & 2147483647::bigint) < %s"
            params = (int(search_sample_rate * 2**31),)
            model_rows = db.execute(
                f"SELECT count(*) FROM avito.context_impressions {condition}", params
            ).fetchone()[0]
        if model_rows > max_rows:
            raise ValueError(f"{model_rows:,} rows exceed the --max-rows memory guard. "
                             "Reduce --search-sample-rate or increase the guard if RAM permits.")
        daily = dataframe(db, "SELECT * FROM avito.daily_ctr ORDER BY day")
        segments = dataframe(db, script("segments.sql"))
        frame = dataframe(
            db, f"SELECT {MODEL_COLUMNS} FROM avito.context_impressions {condition} ORDER BY stream_row", params
        )
        date_coverage = dataframe(
            db, "SELECT min(search_date) AS first, max(search_date) AS last FROM avito.search_info"
        ).iloc[0].to_dict()
        postgres_version = db.info.server_version
    if frame.empty:
        raise ValueError("No eligible labeled contextual impressions")
    if frame["search_date"].isna().all():
        raise ValueError("No matched search timestamps are available")
    segments["wilson_low"], segments["wilson_high"] = wilson(segments["clicks"], segments["impressions"])
    contrast = login_contrast(frame, repeats=bootstrap_repeats, seed=seed)
    result = run(frame, seed=seed)
    winner = result.summary["validation_winner"]
    result.summary["winner_against_train_ctr"] = paired_log_loss_gain(
        result.holdout, result.predictions["Train CTR"], result.predictions[winner],
        repeats=bootstrap_repeats, seed=seed,
    )
    clean_quality = {key: value.item() if isinstance(value, np.generic) else value for key, value in quality.items()}
    payload = {
        "provenance": provenance,
        "row_limit": row_limit,
        "seed": seed,
        "python_impressions": len(frame),
        "search_sample_rate": search_sample_rate,
        "versions": {"postgres_server_version_num": postgres_version, "scikit_learn": sklearn_version},
        "quality": clean_quality,
        "search_dimension_date_range": date_coverage,
        "login_contrast": contrast,
        "model": result.summary,
    }
    save(directory, payload, daily, segments, frame, result)
    print(f"{provenance}: wrote {directory / 'index.html'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    demo = subparsers.add_parser("demo", help="generate, load and analyze synthetic TSVs in a fresh database")
    demo.add_argument("--searches", type=int, default=24_000)
    historical = subparsers.add_parser("load", help="load locally held TSVs in a fresh database")
    historical.add_argument("directory", type=Path)
    historical.add_argument("--authorized-historical-data", action="store_true", required=True,
                            help="affirm that your authorization covers the intended data use")
    historical.add_argument("--stream-limit", type=int, help="load a file prefix, for diagnostic use")
    analysis = subparsers.add_parser("analyze", help="analyze the loaded dataset")
    analysis.add_argument("--search-sample-rate", type=float, default=1.0,
                          help="deterministic fraction of whole searches for Python analysis, in (0,1]")
    for command in (demo, analysis):
        command.add_argument("--output", type=Path, default=Path("runs/demo" if command is demo else "runs/analysis"))
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--max-rows", type=int, default=1_000_000)
        command.add_argument("--bootstrap-repeats", type=int, default=1000)
    args = parser.parse_args()
    if args.command == "load":
        load(args.directory, "authorized historical", args.stream_limit)
        return
    if args.max_rows <= 0 or args.bootstrap_repeats <= 0 or args.seed < 0:
        parser.error("--max-rows and --bootstrap-repeats must be positive and --seed must be nonnegative")
    rate = getattr(args, "search_sample_rate", 1.0)
    if not 0 < rate <= 1:
        parser.error("--search-sample-rate must be in (0,1]")
    if args.command == "demo":
        with tempfile.TemporaryDirectory() as path:
            generate(Path(path), args.searches, args.seed)
            load(Path(path), "synthetic")
    analyze(args.output, args.max_rows, args.seed, args.bootstrap_repeats, rate)


if __name__ == "__main__":
    main()
