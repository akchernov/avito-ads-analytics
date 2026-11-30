WITH labeled AS (
    SELECT position, logged_on, ad_category_id, search_date,
           CASE WHEN price IS NULL THEN 'Unknown'
                WHEN price = 0 THEN 'Zero'
                WHEN price < 1000 THEN '0–999'
                WHEN price < 10000 THEN '1,000–9,999'
                ELSE '10,000+' END AS price_band,
           is_click
    FROM avito.context_impressions
), segments AS (
    SELECT segment, coalesce(value, 'Unknown') AS value, count(*) AS impressions,
           sum(is_click) AS clicks
    FROM labeled
    CROSS JOIN LATERAL (
        VALUES ('Position', position::text),
               ('Login', logged_on::text),
               ('Ad category', ad_category_id::text),
               ('Hour', extract(hour FROM search_date)::text),
               ('ISO weekday', extract(isodow FROM search_date)::text),
               ('Price band', price_band)
    ) AS dimensions(segment, value)
    GROUP BY 1, 2
), scored AS (
    SELECT *, clicks::float8 / impressions AS ctr,
           sum(impressions) OVER (PARTITION BY segment) AS segment_denominator
    FROM segments
)
SELECT segment, value, impressions, clicks, ctr,
       impressions::float8 / segment_denominator AS impression_share,
       dense_rank() OVER (PARTITION BY segment ORDER BY ctr DESC) AS ctr_rank,
       rank() OVER (PARTITION BY segment ORDER BY impressions DESC) AS volume_rank
FROM scored
ORDER BY segment, volume_rank, value;
