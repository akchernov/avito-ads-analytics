"""Project the six documented TSVs into PostgreSQL using transactional COPY."""
import csv
import os
from itertools import islice
from pathlib import Path

import pandas as pd
import psycopg
from psycopg import sql

SQL_DIR = Path(__file__).resolve().parents[1] / "sql"
# Entries match the destination column order. Alternatives cover the search
# category/location headers seen in the course notebook and the Kaggle schema.
TABLES = {
    "Category": ("category", ("CategoryID", "Level", "ParentCategoryID", "SubcategoryID")),
    "Location": ("location", ("LocationID", "Level", "RegionID", "CityID")),
    "UserInfo": ("user_info", ("UserID", "UserDeviceID")),
    "SearchInfo": (
        "search_info",
        ("SearchID", "SearchDate", "UserID", "IsUserLoggedOn",
         "SearchLocationID|LocationID", "SearchCategoryID|CategoryID"),
    ),
    "AdsInfo": ("ads_info", ("AdID", "LocationID", "CategoryID", "Price")),
    "trainSearchStream": (
        "train_search_stream", ("SearchID", "AdID", "Position", "ObjectType", "HistCTR", "IsClick")
    ),
}


def connect() -> psycopg.Connection:
    """Use AVITO_DSN or PostgreSQL's normal PG* environment/service settings."""
    return psycopg.connect(os.environ.get("AVITO_DSN", ""))


def script(name: str) -> str:
    return (SQL_DIR / name).read_text(encoding="utf-8")


def project_rows(path: Path, fields: tuple[str, ...], limit: int | None = None):
    """Yield required scalars without keeping raw text or full tables in memory."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(rows, None)
        if not header or len(header) != len(set(header)):
            raise ValueError(f"{path.name}: missing or duplicate header")
        indices = []
        for field in fields:
            matches = [header.index(name) for name in field.split("|") if name in header]
            if len(matches) != 1:
                raise ValueError(f"{path.name}: expected one header for {field}")
            indices.append(matches[0])
        for line_number, row in enumerate(islice(rows, limit), 2):
            if len(row) != len(header):
                raise ValueError(f"{path.name}, line {line_number}: wrong number of TSV fields")
            values = (row[index].strip() for index in indices)
            yield tuple(None if v.upper() in {"", "NULL", "\\N"} else v for v in values)


def load(directory: Path, provenance: str, limit: int | None = None) -> None:
    """Create a new dataset in a dedicated database and roll back on failure."""
    paths = {name: directory / f"{name}.tsv" for name in TABLES}
    missing = [path.name for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing input files: {', '.join(missing)}")
    if limit is not None and limit < 1:
        raise ValueError("The row limit must be positive")
    with connect() as db:
        # Serialize this CLI's import operations. The provenance row guards
        # against mixing a new batch into a previously loaded database.
        db.execute("SELECT pg_advisory_xact_lock(hashtext('avito portfolio import')::bigint)")
        db.execute(script("schema.sql"))
        if db.execute("SELECT 1 FROM avito.dataset").fetchone():
            raise ValueError("Database already contains an Avito dataset. Use a new database.")
        with db.cursor() as cursor:
            for name, (table, fields) in TABLES.items():
                destination = sql.Identifier("avito", table)
                if db.execute(sql.SQL("SELECT 1 FROM {} LIMIT 1").format(destination)).fetchone():
                    raise ValueError(f"Destination table {table} is already populated")
                command = sql.SQL("COPY {} FROM STDIN").format(destination)
                if name == "trainSearchStream":
                    command = sql.SQL(
                        "COPY {} (search_id, ad_id, position, object_type, hist_ctr, is_click) FROM STDIN"
                    ).format(destination)
                nrows = 0
                with cursor.copy(command) as copy:
                    for row in project_rows(paths[name], fields, limit if name == "trainSearchStream" else None):
                        copy.write_row(row)
                        nrows += 1
                if nrows == 0:
                    raise ValueError(f"{paths[name].name}: loaded zero rows")
                print(f"{name}: {nrows:,} rows")
            cursor.execute(script("analytics.sql"))
            cursor.execute(
                "INSERT INTO avito.dataset (provenance, row_limit) VALUES (%s, %s)",
                (provenance, limit),
            )
        for table, _ in TABLES.values():
            db.execute(sql.SQL("ANALYZE {}").format(sql.Identifier("avito", table)))


def dataframe(db: psycopg.Connection, query: str, params: tuple | None = None) -> pd.DataFrame:
    result = db.execute(query, params)
    return pd.DataFrame.from_records(result.fetchall(), columns=[column.name for column in result.description])
