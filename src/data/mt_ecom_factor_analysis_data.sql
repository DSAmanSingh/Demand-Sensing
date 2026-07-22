SELECT
    last_day(as_on_date) AS month_date,
    channel_name,
    -- asm_area_code,
    -- parent_material_code,
   
    delivery_plant AS depot_code,
    -- SUM(sec_plan_m1) AS Sec_Vol_Apo_Plan_Rum_Month_from_sl_query
      -- SUM(sec_plan_m1) AS Sec_Vol_Apo_Plan_Rum_Month_from_sl_query
    SUM(pri_plan_m1) AS Sec_Vol_Apo_Plan_Rum_Month_from_sl_query
FROM
    trn_sl_query_mode
WHERE
    -- as_on_date = '2024-12-12'
    AND
     unit = 'Ruom'
    AND channel_name IN ('ECOM-B2C', 'B2B', 'MT-B2C')
GROUP BY
    1, 2, 3


select * from trn_sl_query_mode limit 10