WITH source_checks AS (
    SELECT count(*) AS stream_rows,
           count(*) FILTER (WHERE object_type = 3) AS context_rows,
           count(*) FILTER (WHERE object_type = 3 AND is_click IS NULL) AS missing_context_labels,
           count(*) FILTER (WHERE object_type <> 3 AND is_click IS NOT NULL) AS unexpected_labels,
           count(*) FILTER (WHERE hist_ctr IS NOT NULL AND NOT hist_ctr BETWEEN 0 AND 1) AS invalid_hist_ctr,
           count(*) FILTER (WHERE position IS NULL OR position NOT IN (1, 2, 6, 7, 8)) AS unexpected_positions
    FROM avito.train_search_stream
), duplicate_keys AS (
    SELECT coalesce(sum(copies - 1), 0)::bigint AS repeated_impression_keys,
           count(*) FILTER (WHERE min_label IS DISTINCT FROM max_label) AS conflicting_label_keys
    FROM (
        SELECT count(*) AS copies, min(is_click) AS min_label, max(is_click) AS max_label
        FROM avito.train_search_stream
        WHERE object_type = 3 AND is_click IS NOT NULL
        GROUP BY search_id, ad_id, position
        HAVING count(*) > 1
    ) repeated
), joined_checks AS (
    SELECT count(*) AS joined_rows, sum(is_click) AS clicks,
           count(*) FILTER (WHERE NOT has_search) AS missing_search_key,
           count(*) FILTER (WHERE NOT has_ad) AS missing_ad_key,
           count(*) FILTER (WHERE user_id IS NOT NULL AND NOT has_user) AS missing_user_key,
           count(*) FILTER (WHERE ad_category_id IS NOT NULL AND NOT has_ad_category) AS missing_ad_category_key,
           count(*) FILTER (WHERE search_category_id IS NOT NULL AND NOT has_search_category) AS missing_search_category_key,
           count(*) FILTER (WHERE search_location_id IS NOT NULL AND NOT has_search_location) AS missing_location_key,
           count(*) FILTER (WHERE search_date IS NULL) AS missing_time,
           count(*) FILTER (WHERE logged_on IS NULL) AS missing_login,
           count(*) FILTER (WHERE user_id IS NULL) AS missing_user_id,
           count(*) FILTER (WHERE position IS NULL) AS missing_position,
           count(*) FILTER (WHERE hist_ctr IS NULL) AS missing_or_invalid_hist_ctr,
           count(*) FILTER (WHERE price IS NULL) AS missing_or_invalid_price,
           count(*) FILTER (WHERE price = 0) AS zero_price,
           min(search_date) AS first_search, max(search_date) AS last_search
    FROM avito.context_impressions
)
SELECT *, joined_rows - (context_rows - missing_context_labels) AS join_row_delta
FROM source_checks CROSS JOIN duplicate_keys CROSS JOIN joined_checks;
