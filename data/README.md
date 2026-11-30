# Data contract and loading

The synthetic demo creates its own temporary UTF-8 TSV files and deletes them after loading. No Kaggle download is required for this path.

## TSV inputs

The loader resolves required fields by exact header name. Column order and extra columns can vary. Empty fields, `NULL` and `\N` are parsed as null. Input is a tab-separated export with one record per line. It checks every field count. Quoted multiline records or literal tab characters inside fields need normalization to this input format.

| File | Columns kept | Key |
|---|---|---|
| trainSearchStream.tsv | SearchID, AdID, Position, ObjectType, HistCTR, IsClick | Generated stream row ID |
| SearchInfo.tsv | SearchID, SearchDate, UserID, IsUserLoggedOn, SearchLocationID, SearchCategoryID | SearchID |
| AdsInfo.tsv | AdID, LocationID, CategoryID, Price | AdID |
| UserInfo.tsv | UserID, UserDeviceID | UserID |
| Category.tsv | CategoryID, Level, ParentCategoryID, SubcategoryID | CategoryID |
| Location.tsv | LocationID, Level, RegionID, CityID | LocationID |

SearchInfo also accepts the short `LocationID` and `CategoryID` header variants seen in the course notebook. No test stream labels, natural-language text, phone request records, visits or IP identifiers are loaded. The timezone behind `SearchDate` is unspecified, so analysis describes source-clock hours.

The loader projects rows on the client and writes them through PostgreSQL's COPY protocol. PK checks run while loading. It creates secondary indexes afterward and runs `ANALYZE`. A single transaction covers the import, and a subsequent load requires another database. Full historical input may take substantial disk space and time. The synthetic demo uses 72,000 stream rows and was validated on a local CPU.

## Historical data

The competition rules limit use of the original data to the competition's purpose and duration unless an exception applies, and restrict distribution. Only if your authorization covers the intended use, sign in with your own account and open the official competition data page. Follow the access terms there or contact the rights holder for permission. Use your authorized local copies with the documented headers.

```sh
python -m src load PATH_TO_AUTHORIZED_TSVS --authorized-historical-data
python -m src analyze --output runs/historical --search-sample-rate 0.01
```

The Python data size is capped by `--max-rows` (1,000,000 by default). Set a deterministic sampling fraction with `--search-sample-rate`, which retains or excludes whole search events. SQL quality and segment totals still use the loaded stream. The report records the fraction and realized Python row count. Make sure enough dated clicks exist in each time period. An optional `--stream-limit` limits the number of leading fact rows read for a diagnostic run and preserves all dimensions. The summary records joined and dimension date ranges to help detect prefix selection effects. PostgreSQL hash output is deterministic for the verified installation. Compare dataset versions and server settings before asserting exact cross-installation row equivalence.

Keep restricted inputs, row-level outputs and credentials outside the repository. `runs/` is ignored. [Kaggle rules](https://www.kaggle.com/c/avito-context-ad-clicks/rules) · [Official data access](https://www.kaggle.com/competitions/avito-context-ad-clicks/data)
