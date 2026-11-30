CREATE SCHEMA IF NOT EXISTS avito;

CREATE TABLE IF NOT EXISTS avito.dataset (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    provenance text NOT NULL CHECK (provenance IN ('synthetic', 'authorized historical')),
    row_limit bigint CHECK (row_limit > 0)
);

CREATE TABLE IF NOT EXISTS avito.category (
    category_id bigint PRIMARY KEY,
    level smallint,
    parent_category_id bigint,
    subcategory_id bigint
);

CREATE TABLE IF NOT EXISTS avito.location (
    location_id bigint PRIMARY KEY,
    level smallint,
    region_id bigint,
    city_id bigint
);

CREATE TABLE IF NOT EXISTS avito.user_info (
    user_id bigint PRIMARY KEY,
    user_device_id bigint
);

CREATE TABLE IF NOT EXISTS avito.search_info (
    search_id bigint PRIMARY KEY,
    search_date timestamp,
    user_id bigint,
    is_user_logged_on smallint CHECK (is_user_logged_on IN (0, 1)),
    location_id bigint,
    category_id bigint
);

CREATE TABLE IF NOT EXISTS avito.ads_info (
    ad_id bigint PRIMARY KEY,
    location_id bigint,
    category_id bigint,
    price double precision
);

CREATE TABLE IF NOT EXISTS avito.train_search_stream (
    stream_row bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    search_id bigint NOT NULL,
    ad_id bigint NOT NULL,
    position smallint,
    object_type smallint NOT NULL CHECK (object_type IN (1, 2, 3)),
    hist_ctr double precision,
    is_click smallint CHECK (is_click IN (0, 1))
);
