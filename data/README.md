# Данные и загрузка

Демо создаёт временные TSV в UTF-8 и удаляет их после импорта. Доступ к Kaggle для этого запуска не нужен.

## Формат TSV

Порядок колонок может меняться, лишние поля пропускаются. Пустые значения, `NULL` и `\N` считаются пропусками. Каждая запись занимает одну строку. Если в полях встречаются буквальные табуляции и переносы, перед импортом приведите поля к этому формату.

| Файл | Колонки | Ключ |
|---|---|---|
| trainSearchStream.tsv | SearchID, AdID, Position, ObjectType, HistCTR, IsClick | Сгенерированный ID строки |
| SearchInfo.tsv | SearchID, SearchDate, UserID, IsUserLoggedOn, SearchLocationID, SearchCategoryID | SearchID |
| AdsInfo.tsv | AdID, LocationID, CategoryID, Price | AdID |
| UserInfo.tsv | UserID, UserDeviceID | UserID |
| Category.tsv | CategoryID, Level, ParentCategoryID, SubcategoryID | CategoryID |
| Location.tsv | LocationID, Level, RegionID, CityID | LocationID |

У `SearchInfo.tsv` также поддерживаются имена `LocationID` и `CategoryID`. Часовой пояс `SearchDate` не указан, поэтому анализ по часам использует время из источника.

Импорт выполняется одной транзакцией. Загрузчик проверяет первичные ключи, добавляет вторичные индексы после загрузки и запускает `ANALYZE`. Для другого набора данных понадобится новая база.

## Исторические данные

Правила Kaggle ограничивают использование и распространение исходных данных. Если разрешение покрывает этот анализ, получите TSV через страницу соревнования. [Правила Kaggle](https://www.kaggle.com/c/avito-context-ad-clicks/rules) · [Страница данных](https://www.kaggle.com/competitions/avito-context-ad-clicks/data)

```sh
python -m src load PATH_TO_AUTHORIZED_TSVS --authorized-historical-data
python -m src analyze --output runs/historical --search-sample-rate 0.01
```

- `--max-rows` ограничивает объём анализа в Python. По умолчанию это 1 000 000 строк.
- `--search-sample-rate` отбирает поисковые события целиком по хешу. SQL-проверки и итоговые показатели охватывают весь загруженный поток. Отчёт сохраняет заданную долю и фактическое число показов в выборке.
- `--stream-limit` читает первые строки потока, сохраняя все справочники. Используйте этот режим для диагностики. Сравните диапазоны дат в отчёте, чтобы заметить возможное смещение.

Исходные данные, построчные результаты и параметры доступа храните вне Git. Папка `runs/` игнорируется.
