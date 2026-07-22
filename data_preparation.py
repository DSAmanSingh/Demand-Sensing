from src import Datafetch, Datamerge, feature_enginnerring, SLQuery, FillRate, write_pandas, sc, pd, tqdm
from src.data.material_master import MaterialMaster
import openpyxl as ox
from datetime import datetime
from configs import config

class DataPrep:
    def __init__(self):
        self.today_date = datetime.now().date()
        self.day = config.DAY
        self.month = config.MONTH
        self.year = config.YEAR
        self.start_time_ob = datetime.now()

    def prepare_fill_rate_data(self):
        """Prepare fill rate data."""
        if config.FILL_RATE:
            print("Preparing Fill Rate Data")
            fill_rate_obj = FillRate()
            fill_rate_obj.snowflake_fill_rate_download()

    def run_data_fetch_merge_engg(self):
        """Run data fetch, merge, and feature engineering."""
        print("Data Fetch, Merge, and Feature Engineering Preprocessing:")
        data_fetch = Datafetch(self.day, self.month, self.year)
        data_merge = Datamerge(self.day, self.month, self.year)
        feature_engineering = feature_enginnerring(self.month, self.year)

        data_fetch.run()
        data_merge.run()
        feature_engineering.run()

        del data_fetch, data_merge, feature_engineering

    def run_sl_query(self):
        """Run SL Query."""
        if config.SL_QUERRY:
            sl_query = SLQuery()
            df_sl = sl_query.run()
        return df_sl

    def log_execution_time(self):
        """Log the execution time."""
        end_time_ob = datetime.now()
        elapsed_time_ob = end_time_ob - self.start_time_ob
        elapsed_minutes_ob = elapsed_time_ob.total_seconds() / 60
        log_message = f'{self.day, self.month, self.year} Data Fetch, Merge and Feature Engineering run completed in: {elapsed_minutes_ob} minutes'
        
        print(log_message)
        # with open('outputs/execution_log.txt', 'a') as log_file:
        #     log_file.write(log_message + '\n')


    def get_balanced_batch_no(self, df, key_list, nob=config.BATCHES, min_key=config.MIN_KEYS, max_keys=config.MAX_KEYS):
        """
        Function to distribute data into batches with a minimum and maximum number of keys.

        Arguments:
            df: pandas DataFrame
                - The data to be divided into batches.
            key_list: list
                - Names of hierarchy columns.
            nob: int, optional
                - Number of batches (default is 5).
            min_keys: int, optional
                - Minimum number of keys per batch (default is 700).
            max_keys: int, optional
                - Approximate maximum number of keys per batch (default is 1500).

        Returns:
            df: pandas DataFrame
                - Updated DataFrame with a "batch" column indicating the batch number.
        """
        # Create a batch key to group by portfolio and brand
        df['batch_key'] = df[key_list].astype(str).agg('_'.join, axis=1)

        # Group by batch key and count unique keys
        grouped = df.groupby('batch_key').size().reset_index(name='key_count')
        portfolio_groups = grouped.sort_values(by='key_count', ascending=False)

        # Initialize batches
        batches = [[] for _ in range(nob)]
        batch_key_counts = [0] * nob

        # Function to find the best batch for allocation
        def find_best_batch(key_count):
            # Prioritize underloaded batches
            candidates = [
                i for i, count in enumerate(batch_key_counts)
                if count + key_count <= max_keys
            ]
            if not candidates:
                # If no batches fit within the max limit, return the batch with the minimum count
                return batch_key_counts.index(min(batch_key_counts))
            # Return the batch with the minimum keys from the candidates
            return min(candidates, key=lambda x: batch_key_counts[x])

        # Assign each portfolio to the best batch
        for _, row in portfolio_groups.iterrows():
            key_count = row['key_count']
            best_batch_idx = find_best_batch(key_count)
            batches[best_batch_idx].append(row['batch_key'])
            batch_key_counts[best_batch_idx] += key_count

        # Assign batch numbers back to the DataFrame
        for count, batch in enumerate(batches):
            df.loc[df['batch_key'].isin(batch), 'batch'] = count + 1

        # Drop the batch key as it's no longer needed
        df.drop(['batch_key'], axis=1, inplace=True)

        return df
    def push_to_snowflake(self, df):
        try:

            # Define create_table_query and date here
    
            snowflake_table_name = "dwh_demand_sensing_batch_wise_mtecom_legacy_data" 

            # snowflake_table_name = "DWH_DEMAND_SENSING_GT_LEGACY_DATA"

            conn = sc.connect(
            user='dev_ds',
            password='Devds@2022',
            account='marico-analytics',
            warehouse='PRD_BI_COMPUTE_WHS',
            database='DEV_DB',
            schema='DATA_SCIENCE'
            )
            #1) filter data from 2020
            df =df[df['year'] >= 2020]
            # material_master_obj = MaterialMaster()
        
            # df_mst =material_master_obj.snowflake_material_master_download()

        

            # df_mst['material_code'] = df_mst['material_code'].astype(str)

            # df['parent_material1_code'] = df['parent_material1_code'].astype(str)
            # df = df.merge(df_mst[['material_code', 'brand','portfolio']],
            #                         left_on='parent_material1_code',
            #                         right_on='material_code')
            
            # df = df.drop('material_code', axis=1)

            # gran_cols = ['asm_area_code','parent_material1_code', 'Market_Type']

            # df['key'] = df[gran_cols].astype(str).agg('_'.join, axis=1)

            df['key'] = df['train_sku']

            # Extract the year and month from the current date
            if config.LIVE_RUN:
                
                current_date = datetime.now()
               
                # current_date = datetime.strptime('2026-06-15', '%Y-%m-%d')
                
                

                # Format the current date as a string in 'YYYY-MM-DD' format
                formatted_date = current_date.strftime('%Y-%m-%d')

                # Convert the formatted string back to a datetime object if needed
                current_date = datetime.strptime(formatted_date, '%Y-%m-%d')

            else:
                current_date =datetime.strptime(config.BACKTEST_TRAIN_TILL_LIST[0], '%Y-%m-%d')
            current_year = current_date.year
            current_month = current_date.month

            print("current_date:", current_date)
            print("current_year:", current_year)
            print("current_month:", current_month)
            # current_year = 2024
            # current_month = 11

            # if not config.DATA_PREPARATION_MANUAL:
            # # Extract the year and month from the current date
            #     current_date = datetime.now()
            
            # # current_date =datetime.strptime('2024-11-30', '%Y-%m-%d')
            #     current_year = current_date.YEAR
            #     current_month = current_date.MONTH

            # else:
            #     current_date = datetime.strptime(f'{config.YEAR}-{config.MONTH}-01', '%Y-%m-%d')
            #     current_year = current_date.YEAR
            #     current_month = current_date.MONTH

            # print(f"Selected current month: {current_month}")
            # print(f"Selected current year: {current_year}")


            # filter based on it 15th and 23rd run
            filtered_df = df[(df['year'] == current_year) & 
                            (df['month'] == current_month) & 
                            (df['Sec_Vol_Apo_Plan_Rum_Month_sum'] > 0)]
            
            # # filter for 21st run - asm*brand level
            # filtered_df = df[(df['year'] == current_year) & 
            #                 (df['month'] == current_month)]
            
            
            # Get the 'key' values as a list
            filtered_keys = filtered_df['key'].unique().tolist()

            print(f"Uploading For {filtered_df['month'].unique()}th Month and {len(filtered_keys)} unique Products/Keys")
            df = df[df['key'].isin(filtered_keys)]

            ### This will 
            
            # df = self.get_batch_no(df=df, key_list=['portfolio'],nob = 5) #nob is no of keys

            

            # df = self.get_optimized_batch_no()
            df =self.get_balanced_batch_no(df=df, key_list=['portfolio_name_first'],nob = config.BATCHES)

            print("Keys Distribution batch wise")
            df['month_date'] = pd.to_datetime(df['month_date'])

            # Sort the DataFrame by 'month_date' in ascending order
            df = df.sort_values(by='month_date', ascending=True)

            # Find the maximum date in the 'month_date' column
            latest_date = df['month_date'].max()
            
            # latest_date = '2026-06-30'
        

            # Filter rows for the latest date and calculate the sum of 'batch' counts
            batch_sum = df[df['month_date'] == latest_date]['batch'].value_counts().sum()
            value_count = df[df['month_date'] == latest_date]['batch'].value_counts().reset_index().sort_values(by='batch', ascending=True)

            print(f"Latest Date: {latest_date}")
            print(f"Value Counts per Batch: {value_count}")
            print(f"Batch Count: {batch_sum}")
            print(f"Uploading Data to {snowflake_table_name} ")

            # filter_keys = ['DELM725330GEN', 'AURG718519GEN', 'AURG718463GEN', 'AURG718297GEN', 'AURG718288GEN']
            # df_filtered = df[df['asm_sku_market'].isin(filter_keys)]

            # df = df_filtered.copy()

            # df.columns = [col.upper() for col in df.columns]
            df['parent_material1_code_first'] = df['parent_material1_code_first'].astype(int)

            df = df.drop(['key'], axis=1)

            # df.to_csv("temp.csv", index =False)

            write_pandas(
                        conn,
                        df= df,
                        table_name=snowflake_table_name,
                        auto_create_table= True,
                        overwrite= True
                      
                        )
            print("Uploading completed")
            df['check'] = int(1)
            total_rows = len(df)
            
            

            
            # Month_Date
            # Filter the DataFrame for the current year and month
            # filtered_df = df[(df['MONTH_DATE'].dt.year == current_year) & (df['MONTH_DATE'].dt.month == current_month)]

            filtered_df = df[(df['month_date'].dt.year == current_year) & (df['month_date'].dt.month == current_month)]

            # Check if there are rows in the filtered DataFrame
            if filtered_df.empty:
                print(f"No data available for {current_year}-{current_month}. Data not pushed to Snowflake.")
                return

            # Calculate the sum of numeric columns for the current month
            numeric_columns = filtered_df.select_dtypes(include=['int64', 'float64'])
            column_sums = numeric_columns.sum()

            # Create a DataFrame to store the column names and sums
            sum_df = pd.DataFrame({"Column": column_sums.index, "Sum": column_sums.values})

            # Save the sums to an Excel file
            today = datetime.today().strftime('%Y-%m-%d')

            # today = '2026-06-15'

            # Save the DataFrame with today's date in the filename
            sum_df.to_excel(f"check_run/Data_sums_for_{today}.xlsx", index=False)
            print(f"Sums for {today} saved to Excel file.")
            # sum_df.to_excel(f"check_run/Data_sums_for_{current_year}-{current_month}.xlsx", index=False)
            # print(f"Sums for {current_year}-{current_month} saved to Excel file.")
            # df.to_csv('sl query testing.csv')
            df.drop('check', axis=1, inplace=True)

            print(f"Uploaded Data to {snowflake_table_name} ")
            tqdm.write(f"All {total_rows} rows uploaded successfully.")
        except Exception as e:
            tqdm.write(f"Error pushing data to Snowflake: {str(e)}")
            df.to_csv("acc_error_df.csv", index=False)
            
            raise



    def run(self):
        """Execute the complete data preparation process."""
        if config.DATA_PREPARATION:
            self.prepare_fill_rate_data()
            
            if config.DATA_FETCH_MERGE_ENGG:
                self.run_data_fetch_merge_engg()
            
            df_sl = self.run_sl_query()

            self.push_to_snowflake(df_sl)

            self.log_execution_time()
        else: 
            print("Backtesting Mode :Data Preparation done Mannualy")


if __name__ == '__main__':
    data_prep = DataPrep()
    data_prep.run()
