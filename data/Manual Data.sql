-- Combined SL and Sec Plan BPM with Volumes and Channel Filter
SELECT
    CASE 
        WHEN channel_name = 'GENERAL TRADE' THEN 'GT'
        WHEN channel_name = 'ECOM-B2C' THEN 'E-Commerce'
        WHEN channel_name = 'MT-B2C' THEN 'MT'
        ELSE channel_name  -- Keeps other values unchanged
    END AS channel_name,
    ROUND(SUM(SL_Query_BPM), 2) AS SL_Query_BPM,
    ROUND(SUM(Prim_SL_Plan_BPM), 2) AS Prim_SL_Plan_BPM,
    ROUND(SUM(Plan_BPM), 2) AS Plan_BPM,
    ROUND(SUM(Sec_Plan_Vol), 2) AS Sec_Plan_Vol,  -- New column
    ROUND(SUM(Prim_SL_Plan_Vol), 2) AS Prim_SL_Plan_Vol,  -- New column
    ROUND(SUM(Plan_BPM), 2) - ROUND(SUM(SL_Query_BPM), 2) AS Plan_SL_Diff_BPM,
    ROUND(
      (ROUND(SUM(Plan_BPM), 2) - ROUND(SUM(SL_Query_BPM), 2)) 
      / NULLIF(ROUND(SUM(Plan_BPM), 2), 0) * 100, 2
    ) AS Percent_Diff_BPM

FROM (
    SELECT
        COALESCE(slq.channel_name, planq.channel_name) AS channel_name,
        COALESCE(slq.SL_Query_BPM, 0) AS SL_Query_BPM,
        COALESCE(slq.Prim_SL_Plan_BPM, 0) AS Prim_SL_Plan_BPM,
        COALESCE(slq.Sec_Plan_Vol, 0) AS Sec_Plan_Vol,  -- Included Sec_Plan_Vol
        COALESCE(slq.Prim_SL_Plan_Vol, 0) AS Prim_SL_Plan_Vol,  -- Included Prim_SL_Plan_Vol
        COALESCE(planq.Plan_BPM, 0) AS Plan_BPM
    FROM (
        -- First subquery: SL_Query_BPM calculation
        SELECT
            channel_name,
            SUM(SL_Plan_BPM) AS SL_Query_BPM,
            SUM(Prim_SL_Plan_BPM) AS Prim_SL_Plan_BPM,
            SUM(Sec_Plan_Vol) AS Sec_Plan_Vol,  -- Aggregated Sec_Plan_Vol
            SUM(Prim_SL_Plan_Vol) AS Prim_SL_Plan_Vol  -- Aggregated Prim_SL_Plan_Vol
        FROM (
            SELECT
                channel_name,
                (SUM(sec_plan_m1) / POWER(10, 7) * COALESCE(tmp_x_turnover_qtr.Turnover, 0)) AS SL_Plan_BPM,
                (SUM(pri_plan_m1) / POWER(10, 7) * COALESCE(tmp_x_turnover_qtr.Turnover, 0)) AS Prim_SL_Plan_BPM,
                SUM(sec_plan_m1) AS Sec_Plan_Vol,  -- Raw Sec Plan Vol
                SUM(pri_plan_m1) AS Prim_SL_Plan_Vol  -- Raw Prim SL Plan Vol
            FROM
                trn_sl_query_mode
            LEFT JOIN
                tmp_x_turnover_qtr ON trn_sl_query_mode.MATERIAL_GROUP_CODE = tmp_x_turnover_qtr.BRAND_CODE
            WHERE
                as_on_date = '2025-01-13'
                AND unit = 'Ruom'
            GROUP BY
                channel_name, tmp_x_turnover_qtr.Turnover
        ) AS temp
        GROUP BY
            channel_name
    ) AS slq

    FULL OUTER JOIN (
        -- Second subquery: Plan_BPM calculation
        SELECT
            channel_name,
            SUM(sec_apo_plan_vol_rum * turn.turnover / POWER(10, 7)) AS Plan_BPM
        FROM
            dwh_bpm_dist_sku_daily trn
        LEFT JOIN (
            SELECT DISTINCT customer_code, channel_name
            FROM mst_sap_customer_master
            WHERE company_code = 'MIL'
              AND latest_record_ind = 1
        ) mst_cust ON trn.distributor_code = mst_cust.customer_code
        LEFT JOIN (
            SELECT brand_code, turnover
            FROM tmp_x_turnover_qtr
        ) turn ON trn.Material_Group_Code = turn.brand_code
        WHERE
            month_date BETWEEN '2025-01-01' AND '2025-01-31'
        GROUP BY
            channel_name
    ) AS planq
    ON slq.channel_name = planq.channel_name
) AS combined_results

WHERE
    channel_name IN ('ECOM-B2C', 'MT-B2C', 'B2B')  -- Channel filter applied

GROUP BY
    CASE 
        WHEN channel_name = 'GENERAL TRADE' THEN 'GT'
        WHEN channel_name = 'ECOM-B2C' THEN 'E-Commerce'
        WHEN channel_name = 'MT-B2C' THEN 'MT'
        ELSE channel_name
    END

ORDER BY
    SL_Query_BPM DESC, Plan_BPM DESC;
