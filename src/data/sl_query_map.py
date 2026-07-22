

from ..helper import pd, sqlalchemy, np
from ..helper import SnowflakeConnectionManager
from ..helper import read_files
from configs import config

# from maricovault.MaricoDB import MaricoSnowflake

# from ..helper import azure_snowflake_key_vault

from datetime import datetime, timedelta
from calendar import monthrange

class SLQuery():
    
    def __init__(self):

        self.snowflake_df = pd.DataFrame()
        self.connection_manager = SnowflakeConnectionManager()
        self.dev_db_connection = self.connection_manager.create_connection('dev')
        self.prod_db_connection = self.connection_manager.create_connection('prod')
        self.historical_sl_path = 'data/processed/Historical_SL_Query.csv'
        self.regression_co_path = f"data/interim/{config.MONTH:01d}_{config.YEAR:04d}/REGRESSION_PROCESSED_CO_category.parquet.gzip"
        self.day = int(config.DAY)
        # self.day = 21

    def download_sl_query_data(self):
        try:

            snowflake_table_name = 'trn_sl_query_mode'

            # Formatting the date using the values from config
            date = f"{config.YEAR:04d}-{config.MONTH:02d}-{config.DAY:02d}"

            print("SL Query Plan Date:", date)

            query = f"""
                SELECT
                    last_day(as_on_date) AS month_date,
                    channel_name,
                    asm_area_code,
                    parent_material_code,
                    delivery_plant AS depot_code,
                    -- SUM(sec_plan_m1) AS Sec_Vol_Apo_Plan_Rum_Month_from_sl_query
                    SUM(pri_plan_m1) AS Sec_Vol_Apo_Plan_Rum_Month_from_sl_query
                FROM
                    {snowflake_table_name}
                WHERE
                    as_on_date = '{date}'
                    AND unit = 'Ruom'
                    AND channel_name IN ('ECOM-B2C', 'B2B', 'MT-B2C','Q-Commerce') --- add channel name 14May25
                GROUP BY
                        1, 2, 3, 4, 5
                having SUM(pri_plan_m1)>0;
                    """



            
            results = pd.read_sql(con=self.prod_db_connection, sql=query) 

            # azure_key_vault_obj = azure_snowflake_key_vault()

            # results = azure_key_vault_obj.fetch(query)

            df_sl = pd.DataFrame(results)
            
            
            print(f'Sucessfully Fetched:{snowflake_table_name}')

            df_size_mb = df_sl.memory_usage(deep=True).sum() / (1024 * 1024)  # Convert bytes to MB
            print(f'Size of {snowflake_table_name}: {df_size_mb:.2f} MB')


            #Convert the datatype after downloading from snowflake. Now, convert the sqlalchemy.sql cols to str type

            for col_name in df_sl.columns:
                if isinstance(col_name, sqlalchemy.sql.elements.quoted_name):
                    df_sl.rename(columns={col_name: str(col_name)}, inplace=True)
                    
            df_sl.columns = df_sl.columns.astype(str)
            df_sl.columns = df_sl.columns.str.lower()
           
            return df_sl
        
        except Exception as e:
            print(e)


    def update_historical_data(self,updated_historcial_sl):
        """
        Updates the historical_sl by appending values from df_sl to historical_sl and saving the file
        in 'data/processed/Historical_SL_Query.csv'.
        """
        try:
            # Load historical data
            updated_historcial_sl.to_csv(self.historical_sl_path,index= False)


            print(f"Historical data updated and saved to {self.historical_sl_path}")
            print(f"New updated saved SL query has data from {updated_historcial_sl['month_date'].unique()[0]} till {updated_historcial_sl['month_date'].unique()[-1]}")

        except Exception as e:
            print(f"Error during updating historical data: {e}")



    
    def combine(self,new_sl):

        historical_sl = pd.read_csv(self.historical_sl_path)

        print(historical_sl.shape)
        print("Historical SL has Data from", historical_sl['month_date'].unique()[0])
        print("Till", historical_sl['month_date'].unique()[-1])
        print("And New SL Data", new_sl['month_date'].unique()[-1])

        historical_sl['month_date'] = pd.to_datetime(historical_sl['month_date'])
        new_sl['month_date'] = pd.to_datetime(new_sl['month_date'])

        # Step 1: Remove rows from historical_sl where the month_date matches any in new_sl
        historical_sl['month_date'] = pd.to_datetime(historical_sl['month_date'])
        new_sl['month_date'] = pd.to_datetime(new_sl['month_date'])

        # Step 1: Remove rows from historical_sl where the month_date matches any in new_sl
        cleaned_historical_sl = historical_sl[~historical_sl['month_date'].isin(new_sl['month_date'].unique())]

        # Step 2: Remove rows with NaT in the 'month_date' column
        cleaned_historical_sl = cleaned_historical_sl.dropna(subset=['month_date'])

        # Check the unique month_date values in the cleaned DataFrame
        print("cleaned df",cleaned_historical_sl['month_date'].unique())

        # Step 2: Concatenate new_sl to the cleaned historical_sl
        cols = ['month_date', 'asm_area_code', 'parent_material_code',
                        'depot_code', 'sec_vol_apo_plan_rum_month_from_sl_query']
        
        updated_historical_sl = pd.concat([cleaned_historical_sl, new_sl[cols]], ignore_index=True)

        updated_historical_sl['month_date'] = pd.to_datetime(updated_historical_sl['month_date'])

        return updated_historical_sl



    def final_merge(self,sl):

        reg_co = pd.read_parquet(self.regression_co_path)

        reg_co['month_date'] = reg_co.apply(lambda x: pd.Timestamp(year=x['year'], month=x['month'], day=monthrange(x['year'], x['month'])[1]), axis=1)

        reg_co.rename(columns={'Sec_Vol_Apo_Plan_Rum_Month_sum': 'Sec_Vol_Apo_Plan_Rum_Month_sum_mesr'}, inplace=True)
 

        sl['parent_material_code'] = sl['parent_material_code'].astype(int).astype(str)

        #Key
        reg_co['key'] = reg_co['month_date'].astype(str)+"__" + reg_co['train_sku'].astype(str)
        sl['key'] = sl['month_date'].astype(str)+"__" + sl['parent_material_code'].astype(str)+"__" + sl['depot_code'].astype(str)+"__" + sl['asm_area_code'].astype(str)

        # Filtering ASMs # add asm area code 14may
        sl = sl[sl['asm_area_code'].isin(['MCS1', 'MCS2', 'MCW2', 'MCN2', 'MCW1', 'MCE1', 'BCN1', 
                                          'ECN2', 'MCN1', 'ECN1', 'BCN2', 'BCE1', 'ECE1', 'ECE2', 
                                          'BCW1', 'ECW1', 'BCW2', 'ECW2', 'BCS1', 'ECS1', 'ECS2', 
                                          'BCE2', 'BCS2', 'MCE2','QCN1','QCW1','QCS2','QCS1','QCW2',
                                            'QCE2','QCN2','QCE1'])]
        
        print("Before shape:", reg_co.shape)

        df1 = pd.merge(reg_co, sl[['key', 'sec_vol_apo_plan_rum_month_from_sl_query']], on='key', how='left')
        print("After shape:", df1.shape)

        print("Sum before filling NaN:", df1['sec_vol_apo_plan_rum_month_from_sl_query'].sum())
        df1['sec_vol_apo_plan_rum_month_from_sl_query'].fillna(0, inplace=True)
        print("Sum after filling NaN:", df1['sec_vol_apo_plan_rum_month_from_sl_query'].sum())

        # # Filter only matched rows
        # matched_rows = df1[df1['key'].isin(sl['key'])]

        # # Verify the sum of the matched rows
        # print("Shape of matched rows DataFrame:", matched_rows.shape)
        # print("Sum for matched rows only (verified):", matched_rows['sec_vol_apo_plan_rum_month_from_sl_query'].sum())

        #For QC
        pd.options.display.float_format = '{:.2f}'.format
        result = df1.groupby(['year', 'month']).agg({

            'Sec_Vol_Apo_Plan_Rum_Month_sum_mesr': 'sum',
            'sec_vol_apo_plan_rum_month_from_sl_query': 'sum',

        }).reset_index()

        # Optionally, you can reorder the columns to match the desired output
        result = result[['year', 'month',  'Sec_Vol_Apo_Plan_Rum_Month_sum_mesr', 'sec_vol_apo_plan_rum_month_from_sl_query' ]]

        # Sort the result by year and month
        result = result.sort_values(['year', 'month'])

        # Display the result
        result['diff'] = result['Sec_Vol_Apo_Plan_Rum_Month_sum_mesr'] -result['sec_vol_apo_plan_rum_month_from_sl_query']
        result['diff_pecentage'] = (result['diff']/result['Sec_Vol_Apo_Plan_Rum_Month_sum_mesr'] ) *100

        print(result.tail())
        threshould = 5 #if the diff is >=5% then it will you give a warning

        filter_date = result[(result['year']>=2024)&((result['month']>=1))]
        filter_date['Warning'] = 0
        filter_date['Warning'] = filter_date['diff_pecentage']> threshould

        if filter_date['Warning'].sum() > 0:
            print("Warning SL query Plan is 5% < to MESR Plan")

        print(filter_date)

        filter_date.to_excel("Sl VS MESR.xlsx", index=False)

        # -------------- to avoid mapping of sl query plan
        # df1['Sec_Vol_Apo_Plan_Rum_Month_sum'] = np.where(df1['month_date'] < '2024-01-31',
        #                                                 df1['Sec_Vol_Apo_Plan_Rum_Month_sum_mesr'],
        #                                                 df1['sec_vol_apo_plan_rum_month_from_sl_query'])


        df1['Sec_Vol_Apo_Plan_Rum_Month_sum'] = df1['Sec_Vol_Apo_Plan_Rum_Month_sum_mesr']

        df1['Sec_Vol_Apo_Plan_Rum_Month_sum'] = df1['Sec_Vol_Apo_Plan_Rum_Month_sum'].fillna(0)

        

        columns_to_keep = [
            'train_sku',
            'Sec_Vol_Actuals_Rum_Month_sum',
            'Sec_Vol_Apo_Plan_Rum_Month_sum',
            'month',
            'lag1',
            'lag2',
            'lag3',
            'lag4',
            'lag6',
            'lag12',
            'CO_applicable_sum',
            '10_kl_invoice_sum',
            'portfolio_name_first',
            'year',
            'rum_sum',
            '10_kl_order_sum'
        ]


    #     # Filter DataFrame to keep only the specified columns
        filtered_df = df1[columns_to_keep]

        location = f"data/interim/{config.MONTH:01d}_{config.YEAR:04d}/SL_Updated_REGRESSION_PROCESSED_CO_category.parquet.gzip"
        df1.to_parquet(location, compression='gzip')

        print("IS any Error:",df1.shape[0] -reg_co.shape[0])

        return location, df1


    def run(self):

        new_sl_data = self.download_sl_query_data()

        updated_historcial_sl = self.combine(new_sl_data)

        
            # Check the condition outside the function
        if self.day >= 21:
            self.update_historical_data(updated_historcial_sl)
            # print("PLEASE UNCOMMENT THIS PART SL QUERY LINE 265")
        else:
            print("Day is less than 21. No update will be performed.")

        location, df_sl = self.final_merge(updated_historcial_sl)

        print("SL Query Data Processing Completed")

        print("Data Preparation is Completed")
        print("Data File stored at:", location)
        return df_sl


