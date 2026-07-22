from ..helper import pd, np, sc, write_pandas, tqdm, sqlalchemy

from ..helper import SnowflakeConnectionManager, azure_snowflake_key_vault
from snowflake.connector.pandas_tools import write_pandas
from datetime import datetime, timedelta
# from ..helper import MaricoSnowflake
from dateutil.relativedelta import relativedelta
from datetime import timedelta

from ..helper import write_pandas

class DataProcessor:
    def __init__(self):

        self.azure_key_vault_obj = azure_snowflake_key_vault()
        self.Mtecom_newdata_snowflake_table = "dwh_demand_sensing_mtecom_legacy_data"
        self.mtecom_histdata_snowflake_table = "temp_prim_sec_data"
        


    def check_data(self, cu_date):
        try:    
            print("Checking Current Date", cu_date)

            

            end_date = cu_date.replace(day=1) - timedelta(days=1)
            #end is current month end date, if cu date is 2023/08/11 then my end date is 2023/08/31
            print("Check End Date", end_date)

            query = f"SELECT SUM(SEC_VOL_ACTUALS_RUM_MTH) FROM { self.mtecom_histdata_snowflake_table} WHERE YEAR = {end_date.year} AND Month = {end_date.month}"

            print("Query",query)
            df = self.azure_key_vault_obj.fetch(query)
        
            print("Shape",df.shape)

            print(df)
            
            if df.iloc[0, 0] is None or df.iloc[0, 0] == 0:
                print(datetime.now(), ">>> Last Month Actual Sales Volume is Not Available currently....>>>")
            else:
                print(datetime.now(), ">>> Last Month Actual Sales Volume is Available and Predictions are generating....")
            
        except Exception as e:
            print(f"Error connecting to Snowflake account Prod_db':", str(e))

    def update_and_check_data(self, cu_date):

        '''
            Calling the MTEcom Stored Procedure
        '''
        try:

            pre_me_date = cu_date.replace(day=1) - timedelta(days=1)

            print("Previous Month End Date:", pre_me_date)


            pre_me_date_str = pre_me_date.strftime('%Y-%m-%d')
            query = f"call mt_ecom('{pre_me_date_str}')"
            print("Query", query)
            engine = self.azure_key_vault_obj.create_dev_connection(snowflake_connection=False)
            with engine.connect() as con:
                con.execute(query)

            # Current Date Month
            cu_date_str = cu_date.strftime('%Y-%m-%d')
            query = f"call mt_ecom ('{cu_date_str}')"
            print("Query", query)
            with engine.connect() as con:
                con.execute(query)

            end_date = cu_date.replace(day=1) - timedelta(days=1)
            check = self.check_data(end_date)

            if check is None or check == 0:
                print(datetime.now(), ">> Plan is not updated....")
            else:
                print(datetime.now(), ">> Predictions are generating....")

        except Exception as e:

            print("Error update_and_check_data:", e)


    def generate_var_str(self, cu_date):

            var1 = f'pri_actuals_vol_rum_day{cu_date.day}'
            var2 = f'sec_vol_actuals_rum_day{cu_date.day}'
            var3 = f'total_scheme_day{cu_date.day}'
            

            var_str = 'Year, Month, channel_name, region_name, sub_channel_group,\
                        asm_area_code, parent_material1_code, depot_code, CO, "TO", \
                        pri_vol_apo_plan_rum_month, Sec_Vol_Apo_Plan_Rum_Month, sec_vol_actuals_rum_mth '
            var_str = f'{var_str}, {var1}'
            var_str = f'{var_str}, {var2}'
            var_str = f'{var_str}, {var3}'

            return var_str
    
    def fetch_and_prepare_data(self,cu_date):
            '''
            Downloading the Realignment data, Month code data
            '''
            try:


                var_str = self.generate_var_str(cu_date)
                hist_query = f"select {var_str} from {self.mtecom_histdata_snowflake_table}"
                
                data = self.azure_key_vault_obj.fetch(hist_query)
               #data data['year'].unique() - > array([2019, 2017, 2018, 2020, 2021, 2023, 2022])
                print("Historical Data Download Sucess")

                # Clean up column names by removing leading and trailing whitespace and double quotes
                var_str_list = var_str.split(',')
                data.columns = [col.strip('" ') for col in var_str_list]
                print("Done-1")

                # Add a new column 'Month_Date' by combining 'Year' and 'Month' columns
                data.dropna(subset=['Year'], inplace=True)

                data['Month_Date'] = pd.to_datetime(data['Year'].astype(int).astype(str) + '-' + data['Month'].astype(int).astype(str) + '-01')

                data['Month_Date'] = pd.to_datetime(data['Month_Date'])

                # Set the day of 'Month_Date' to the last day of the month
                data['Month_Date'] = data['Month_Date'] + pd.offsets.MonthEnd()

                data['asm_area_code'] = data['asm_area_code'].astype(str)
                print("Done-2")

                # Create 'PSKU_realign'
                cu_monthend = data['Month_Date'].max()  # Get the maximum date from 'Month_Date' column
                PSKU_realign_query = f"select * from mst_demand_sensing_psku_realignment where month_date='{cu_monthend}' and channel='GT'"
                PSKU_realign = self.azure_key_vault_obj.fetch(PSKU_realign_query)

                print("PSKU_realign  Sucess")

                # Create 'MonthDayCode'
                MonthDayCode_query = "select * from vw_month_days"
                MonthDayCode =self.azure_key_vault_obj.fetch(MonthDayCode_query)
                print("MonthDayCode Sucess")
                MonthDayCode.columns = ["Month", "DaysInMonth", "DayCode", "MonthCode"]

                return data, PSKU_realign, MonthDayCode

            except Exception as e:
                print("Error:", e)
                return None, None, None
        
    def feature_engineering(self, data, PSKU_realign, MonthDayCode, cu_date):
        try:
            #Backup
            data_bkp = data.copy()

            # Replace NA with 0
            data = data.fillna(0)

            print("All Channels:", data['channel_name'].unique())
             # Set 'Channel' column to "MT Ecom"
            data = data[data['channel_name'].isin(['MT', 'E-Commerce'])]

            print("Selected Channels:", data['channel_name'].unique())

            # Extract ASM_PSKU_realign and channel_PSKU_realign
            PSKU_realign.columns = [col.lower() for col in PSKU_realign.columns]

            ASM_PSKU_realign = PSKU_realign[PSKU_realign['asm'] != "All_ASM"][["asm", "old_psku", "new_psku"]]
            channel_PSKU_realign = PSKU_realign[PSKU_realign['asm'] == "All_ASM"][["channel", "old_psku", "new_psku"]]

            print("shape before ASM realignment mapping", data.shape)
            # Merge ASM_PSKU_realign with 'data'
            data = pd.merge(data, ASM_PSKU_realign, left_on=["asm_area_code", "parent_material1_code"],
                            right_on=["asm", "old_psku"], how="left")

            print("shape After ASM realignment mapping", data.shape)
            



            print("shape before psku realignment mapping", data.shape)
            # Merge channel_PSKU_realign with 'data'
            data = pd.merge(data, channel_PSKU_realign, left_on=["channel_name", "parent_material1_code"],
                            right_on=["channel", "old_psku"], how="left")

            print("shape After psku realignment mapping", data.shape)

            # Empty 'NEW_PSKU' column
            data['NEW_PSKU'] = None

            # Set 'NEW_PSKU' based on 'new_psku_x' and 'new_psku_y'
            not_na_index_x = ~data['new_psku_x'].isna()
            data.loc[not_na_index_x, 'NEW_PSKU'] = data.loc[not_na_index_x, 'new_psku_x']

            not_na_index_y = ~data['new_psku_y'].isna()
            data.loc[not_na_index_y, 'NEW_PSKU'] = data.loc[not_na_index_y, 'new_psku_y']

            # Set 'parent_material1_code' based on 'NEW_PSKU'
            not_na_index_psku = ~data['NEW_PSKU'].isna()
            data.loc[not_na_index_psku, 'parent_material1_code'] = data.loc[not_na_index_psku, 'NEW_PSKU']

            data = data[data_bkp.columns]

            # Create pri_block and sec_block columns
            day_value = str(cu_date.day)  
            data['pri_block'] = data['pri_actuals_vol_rum_day' + day_value]
            data['sec_block'] = data['sec_vol_actuals_rum_day' + day_value]

            # Convert sec_block to numeric
            data['sec_block'] = pd.to_numeric(data['sec_block'], errors='coerce')

            # Aggregating Data
            data = data.groupby(['Month_Date', 'Year', 'Month', 'asm_area_code', 'parent_material1_code','depot_code']).agg(
                TO=('TO', 'max'),
                CO=('CO', 'max'),
                pri_vol_apo_plan_rum_month=('pri_vol_apo_plan_rum_month', 'sum'),
                Sec_Vol_Apo_Plan_Rum_Month=('Sec_Vol_Apo_Plan_Rum_Month', 'sum'),
                sec_vol_actuals_rum_mth=('sec_vol_actuals_rum_mth', 'sum'),
                pri_actuals_vol_rum_block1=('pri_block', 'sum'),
                sec_vol_actuals_rum_block1=('sec_block', 'sum')
            ).reset_index()

            # data['Market_Type'] = 'GEN'

            # Creating Offer Month
            data['Offer.Month'] = 0
            data.loc[(data['CO'] == 1) | (data['TO'] == 1), 'Offer.Month'] = 1
            # data['Market_Type'] = data['Market_Type'].astype(str)
            data['combo'] = data['asm_area_code'] + data['parent_material1_code'] + data['depot_code']

   

            # Removing ambiguous data
            data1 = data.dropna(subset=['asm_area_code'])

            # Replacing NA with 0
            data1 = data1.fillna(0)

            # Making ASM-SKU combination
            data1['asm_psku_depot'] = data1['asm_area_code'] + data1['parent_material1_code'] + data1['depot_code']

            # Keeping only required variables
            data1 = data1[['Month_Date', 'asm_psku_depot', 'asm_area_code', 'parent_material1_code', 'depot_code',
                        'Year', 'Month', 'Offer.Month', 'sec_vol_actuals_rum_mth', 'Sec_Vol_Apo_Plan_Rum_Month',
                        'pri_vol_apo_plan_rum_month', 'pri_actuals_vol_rum_block1', 'sec_vol_actuals_rum_block1']]

            data1['block'] = data1['sec_vol_actuals_rum_block1']
            data1['prim_act_block'] = data1['pri_actuals_vol_rum_block1']

            # # Convert 'Month' column to int64 in both DataFrames
            # data1['Month'] = data1['Month'].astype(int)
            # MonthDayCode['Month'] = MonthDayCode['Month'].astype(int)

            # # Merge data1 with MonthDayCode using 'Month' as the key
            # data1 = data1.merge(MonthDayCode, on='Month')

            # # Drop the 'DaysInMonth' column
            # data1.drop(columns='DaysInMonth', inplace=True)

            # # Create dummy variables for 'MonthCode' and 'DayCode' using pandas get_dummies
            # month_dummies = pd.get_dummies(data1['MonthCode'], prefix='MonthCode_dummy')
            # day_dummies = pd.get_dummies(data1['DayCode'], prefix='DayCode_dummy')

            # # Remove 'MonthCode' and 'DayCode' columns from data1
            # data1.drop(columns=['MonthCode', 'DayCode'], inplace=True)

            # # Concatenate the month and day dummy variables back to data1
            # data1 = pd.concat([data1, month_dummies, day_dummies], axis=1)

            # # Replace True and False with 1 and 0 in the specified columns
            # columns_to_replace = ['MonthCode_dummy_1', 'MonthCode_dummy_2', 'MonthCode_dummy_3', 'DayCode_dummy_1',
            #                     'DayCode_dummy_2', 'DayCode_dummy_3']
            # data1[columns_to_replace] = data1[columns_to_replace].astype(int)

            # Fill any NaN values with 0
            data1.fillna(0, inplace=True)

            return data1  # Add this line to return the processed data
        
        except Exception as e:
            print("Error:", str(e))
            return None

    def process_data(self, cu_date):
        try:
  
            # Fetch and prepare data
            data, PSKU_realign, MonthDayCode = self.fetch_and_prepare_data(cu_date)
            # Feature engineering
            if cu_date is None:
                cu_date = datetime.datetime.today()
            processed_data = self.feature_engineering(data, PSKU_realign, MonthDayCode, cu_date)
            float_columns = processed_data.select_dtypes(include=['float64']).columns
            processed_data[float_columns] = processed_data[float_columns].round(10)
            processed_data.rename(columns= {'Offer.Month': "Offer_Month"},inplace= True)
            processed_data['Month_Date'] = pd.to_datetime(processed_data['Month_Date'])
            processed_data['Month_Date'] = processed_data['Month_Date'].dt.tz_localize('UTC')
            
            return processed_data
        except Exception as e:
            print("Error:", str(e))
            return None
        
    def push_to_snowflake(self ,df):
            try:
                snowflake_table_name = "dwh_demand_sensing_mtecom_legacy_data"

                print(f"Uploading Data to {snowflake_table_name} ")

                conn = self.azure_key_vault_obj.create_dev_connection(snowflake_connection=True)

                output =   write_pandas(
                            conn,
                            df= df,
                            table_name=snowflake_table_name,
                            auto_create_table= True,
                            overwrite= True
                        
                            )
              
                df['check'] = int(1)
                total_rows = len(df)
                current_date = datetime.now()

                # Extract the year and month from the current date
                # current_year = current_date.year
                # current_month = current_date.month

                if not config.DATA_PREPARATION_MANUAL:
                # Extract the year and month from the current date
                    current_date = datetime.now()
                
                # current_date =datetime.strptime('2024-11-30', '%Y-%m-%d')
                    current_year = current_date.YEAR
                    current_month = current_date.MONTH

                else:
                    current_date = datetime.strptime(f'{config.YEAR}-{config.MONTH}-01', '%Y-%m-%d')
                    current_year = current_date.YEAR
                    current_month = current_date.MONTH

                print(f"Selected current month: {current_month}")
                print(f"Selected current year: {current_year}")

                # Filter the DataFrame for the current year and month
                filtered_df = df[(df['Month_Date'].dt.year == current_year) & (df['Month_Date'].dt.month == current_month)]

                # Check if there are rows in the filtered DataFrame
                if filtered_df.empty:
                    print(f"No data available for {current_year}-{current_month}. Data not pushed to Snowflake.")
                    # return

                # Calculate the sum of numeric columns for the current month
                numeric_columns = filtered_df.select_dtypes(include=['int64', 'float64'])
                column_sums = numeric_columns.sum()

                # Create a DataFrame to store the column names and sums
                sum_df = pd.DataFrame({"Column": column_sums.index, "Sum": column_sums.values})

                # Save the sums to an Excel file
                sum_df.to_excel(f"check_run/Data_sums_for_{current_year}-{current_month}.xlsx", index=False)
                print(f"Sums for {current_year}-{current_month} saved to Excel file.")

                df.drop('check', axis=1, inplace=True)

                print(f"Uploaded Data to {snowflake_table_name} ")
                tqdm.write(f"All {total_rows} rows uploaded successfully.")
            except Exception as e:
                df.to_csv("acc_error_df.csv", index=False)
                tqdm.write(f"Error pushing data to Snowflake: {str(e)}")
                raise


    def run(self,cu_date_str ):

        cu_date = datetime.strptime(cu_date_str, "%Y-%m-%d")
        
        self.check_data(cu_date)

        # self.update_and_check_data(cu_date)

        #Process the data
        processed_data = self.process_data(cu_date)

        if processed_data is not None:
            print("Process_Data Completed")
        else:
            print("Data processing failed.")
        
        # Call push_to_snowflake with your processed data using the data_processor instance
        print("pushing data")
        self.push_to_snowflake(processed_data)
    