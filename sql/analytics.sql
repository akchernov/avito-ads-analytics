CREATE INDEX IF NOT EXISTS stream_context_search_idx
    ON avito.train_search_stream (search_id) WHERE object_type = 3 AND is_click IS NOT NULL;
CREATE INDEX IF NOT EXISTS search_date_idx ON avito.search_info (search_date);

-- Each join targets an enforced unique dimension key. Missing keys preserve the impression.
CREATE OR REPLACE VIEW avito.context_impressions AS
SELECT f.stream_row, f.search_id, f.ad_id, f.position,
       CASE WHEN f.hist_ctr BETWEEN 0 AND 1 THEN f.hist_ctr END AS hist_ctr,
       f.is_click, s.search_date, s.user_id, s.is_user_logged_on AS logged_on,
       s.location_id AS search_location_id, s.category_id AS search_category_id,
       a.category_id AS ad_category_id, a.location_id AS ad_location_id,
       CASE WHEN a.price >= 0 AND a.price < 'Infinity'::double precision
            THEN a.price END AS price,
       u.user_device_id,
       s.search_id IS NOT NULL AS has_search, a.ad_id IS NOT NULL AS has_ad,
       u.user_id IS NOT NULL AS has_user,
       sc.category_id IS NOT NULL AS has_search_category,
       ac.category_id IS NOT NULL AS has_ad_category,
       l.location_id IS NOT NULL AS has_search_location
FROM avito.train_search_stream f
LEFT JOIN avito.search_info s ON f.search_id = s.search_id
LEFT JOIN avito.ads_info a ON f.ad_id = a.ad_id
LEFT JOIN avito.user_info u ON s.user_id = u.user_id
LEFT JOIN avito.category sc ON s.category_id = sc.category_id
LEFT JOIN avito.category ac ON a.category_id = ac.category_id
LEFT JOIN avito.location l ON s.location_id = l.location_id
WHERE f.object_type = 3 AND f.is_click IS NOT NULL;

CREATE OR REPLACE VIEW avito.daily_ctr AS
WITH daily AS (
    SELECT search_date::date AS day, count(*) AS impressions, sum(is_click) AS clicks
    FROM avito.context_impressions
    WHERE search_date IS NOT NULL
    GROUP BY 1
), calendar AS (
    SELECT generate_series(min(day), max(day), interval '1 day')::date AS day
    FROM daily
), filled AS (
    SELECT calendar.day, coalesce(daily.impressions, 0) AS impressions,
           coalesce(daily.clicks, 0) AS clicks
    FROM calendar LEFT JOIN daily USING (day)
)
SELECT day, impressions, clicks, clicks::float8 / nullif(impressions, 0) AS ctr,
       (sum(clicks) OVER daily_window)::float8 / nullif(sum(impressions) OVER daily_window, 0) AS rolling_ctr_7d,
       impressions - lag(impressions) OVER (ORDER BY day) AS daily_impression_change
FROM filled
WINDOW daily_window AS (ORDER BY day ROWS BETWEEN 6 PRECEDING AND CURRENT ROW);
