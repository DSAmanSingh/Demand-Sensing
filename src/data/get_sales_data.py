"""
Author: Aishwarya Verma
Version: 0.0.2
Description: This file reads and preprocess the sales data
"""
from ..helper import json, sqlalchemy, URL, pd, MonthEnd, ChainMap
from ..helper import read_files, run_parallel_functions, concatenate_pandas_dataframe, get_diff_month, get_diff_days
from configs import config
from .psku_encoding import SKUEncoding
from ..helper import azure_snowflake_key_vault 
class GetSalesDataClass(object):
    """
    This class reads and preprocess the sales data and updates the 
    remaining inputs
    """
    def __init__(self, input_dict, day,month, year, level):
        """
        """
        self.input_dict = input_dict
        self.DATE_COL = input_dict['input_template_data_processed']["DATE_COL"]
        self.target_column = input_dict['input_template_data_processed']["target_column"]
        self.di_model_input = input_dict['input_template_data_processed']["di_model_input"]
        self.actual_forecast_period = input_dict['cutoffs']['actual_forecast_period']
        self.cutoffs_periods = input_dict['cutoffs']["cutoffs_periods"]
        self.cv_periods = input_dict['cutoffs']["cv_periods"]
        self.input_variables = input_dict['input_template_data_processed']['input_vars']
        self.day = day
        self.month =month
        self.year = year
        self.portfolio_fetaures = {}
        self.portfolio_not_to_include =[]
        self.level =level
        self.azure_key_vault_obj = azure_snowflake_key_vault()


    def filter_sales_on_past_sales(self, df):
        """
        This function will filter the sales data by checking the last freq sales.
        Given by the user, it will check past 'm' months or 'd' days and if the sales the 
        combined 'm'/'d' is zero, it will remove those key.

        Arguments:
         
            df: pandas dataframe
            - contain the sales data

        Return:

            df: pandas dataframe
            - contains the filtered sales data
        """
        if self.input_dict['past_sales_check']:
            if self.input_dict['data_frequency']=='M':
                date_to_filter = get_diff_month(x=self.di_model_input['train_till_date'],
                                months=self.input_dict['past_sales_check'])
            if self.input_dict['data_frequency']=='D':
                date_to_filter = get_diff_days(x=self.di_model_input['train_till_date'], 
                                days=self.input_dict['past_sales_check'])
            
            past_sales_data = df[(df[self.DATE_COL]<=date_to_filter) &
                                (df[self.DATE_COL]<=self.di_model_input['train_till_date'])]
            grouped_past_sales = past_sales_data.groupby(['key'], as_index=False)\
                                .agg({self.target_column:sum})
            grouped_past_sales = grouped_past_sales[grouped_past_sales[self.target_column]>=0]

            keys_to_filter = grouped_past_sales["key"].values.tolist()      
            df = df[df['key'].isin(keys_to_filter)]
            del past_sales_data, grouped_past_sales
        return df


    def filter_sales_data_on_series_length(self, df):
        """
        This function will filter the data on the key level and take only those
        combination whose series length is greater than 12.

        Argument:
         
            df: pandas dataframe
            - contain the sales data

        Return:

            df: pandas dataframe
            - contains the filtered sales data
        """
        df_copy = df.copy()
        df_copy = df_copy[~df_copy[self.DATE_COL].isin(self.actual_forecast_period)]
        min_max_date_pmc = df_copy.groupby('key',as_index=False).agg(count = ('key','count'))
        keys_to_filter = min_max_date_pmc[min_max_date_pmc['count']>4]["key"].values.tolist() 
        count_series = min_max_date_pmc['count']
        key_series = min_max_date_pmc['key']
        
        count_series = pd.Series(count_series)
        key_series = pd.Series(key_series)


        new_df = pd.DataFrame({'key': key_series, 'count': count_series })

        new_df.to_excel('MTECOM_Keys_Month_Sales_count_to_filter.xlsx', index =False)
        df = df[df['key'].isin(keys_to_filter)]
        del df_copy
        return df

    def fetch_data_from_snowflake(self):
        """
        This function will fetch the data fron snowflake

        Arguments:
                None
        Return:
            df: pandas dataframe
            - contains the sales data along with all the demand drivers
        """
        try:
            snowflake_table_name = self.input_dict['snowflake_table_name']
            snowflake_table_filter_date = self.input_dict['snowflake_table_filter_date']
            snowflake_table_date_filter_col = self.input_dict['snowflake_table_date_filter_col']   
            sql_credential = self.input_dict['snowflake_creds']

            #checking if the date filter provided in input template exists in snowflake db

            print(f'Checking Data :{snowflake_table_name}')

            data_check_query = f'SELECT * FROM {snowflake_table_name} where "year" >= {2020} limit {10}'

            df_check =self.azure_key_vault_obj.fetch(data_check_query, default='dev')
        
            # unique_date_from_snowflake =self.azure_key_vault_obj.fetch(data_check_query, default='dev')
            # unique_date_from_snowflake.columns = [col.lower() for col in unique_date_from_snowflake.columns]

            if df_check.shape[0] > 0:
                print(f'Data Exist in :{snowflake_table_name}')

                df_check['month_date'] = df_check['month_date'] // 1_000_000

                # Convert to datetime
                df_check['month_date'] = pd.to_datetime(df_check['month_date'], unit='ms')
                print(df_check['month_date'])


                df_check =df_check[['month_date', 'train_sku', 'asm_area_code_first',
                        'parent_material1_code_first','depot_code_first', 'channel_name_first',
                        'Sec_Vol_Actuals_Rum_Month_sum','Sec_Vol_Apo_Plan_Rum_Month_sum', 'rum_sum',
                        'batch']]

                print(f'Data Preview :{df_check.tail()}')
                print(f'Data Shape :{df_check.shape}')

            else:
                raise RuntimeError(f'No data found in {snowflake_table_name}.')
            

            print("Batch:", self.input_dict["batch_run"])

            self.input_dict["batch_run"] = float(self.input_dict["batch_run"])
            print("Batch:", self.input_dict["batch_run"])

            data_fetch_query_one = f'SELECT * FROM {snowflake_table_name} where "year" >= {2020} and "batch" = {self.input_dict["batch_run"]} '
        

            
            
            
            df =self.azure_key_vault_obj.fetch(data_fetch_query_one, default='dev')
            # df =pd.read_csv("temp.csv")
            print(df.shape)

            df = df[df['batch'] == self.input_dict["batch_run"]]
            print(df.shape)
            df['month_date'] = df['month_date'] // 1_000_000

                # Convert to datetime
            df['month_date'] = pd.to_datetime(df['month_date'], unit='ms')
            print(df['month_date'])
  

            print(f'Sucessfully Fetched:{snowflake_table_name}')

            df_size_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)  # Convert bytes to MB
            print(f'Size of {snowflake_table_name}: {df_size_mb:.2f} MB')


            #Convert the datatype after downloading from snowflake. Now, convert the sqlalchemy.sql cols to str type

            for col_name in df.columns:
                if isinstance(col_name, sqlalchemy.sql.elements.quoted_name):
                    df.rename(columns={col_name: str(col_name)}, inplace=True)

            df['month_date'] = pd.to_datetime(df['month_date'], unit='ns')

            # Format 'Month_Date' column to 'yyyy-mm-dd' format
            df['month_date'] = df['month_date'].dt.strftime('%Y-%m-%d')
            

            return df
        except Exception as e:
            print(e)
    
    def impute_missing_date_col_data(self, df, Key):
        """
        This function will impute missing data on key X date_col level depending on the 
        freq provided

        Arguments:

            df: pandas dataframe

            Key: string
            - defines the combination for which we have to filter ds_data

            freq: str
            - defines the frequency of the data(monthly, daily)
        """
        data_key = df[df['key']==Key]
        max_date = df[self.DATE_COL].max()
        min_date = data_key[self.DATE_COL].min()
        date_range = pd.DataFrame(pd.date_range(min_date,max_date,
                                                freq=self.input_dict['data_frequency']),columns=[self.DATE_COL])
       
        if self.input_dict['data_frequency']=='M':
             date_range[self.DATE_COL] = date_range[self.DATE_COL]+MonthEnd(0)
        date_range['key'] = Key
        data_key_updated = pd.merge(date_range,data_key.drop(["key"],axis=1),
                                    how="left", on=[self.DATE_COL])
        data_key_updated[self.input_dict['gran_cols']] =  data_key_updated[self.input_dict['gran_cols']].bfill().ffill()
        data_key_updated.fillna(0,inplace=True)
        
        # data_key_updated['Sec_Vol_Actuals_Rum_Month_sum'].fillna(0, inplace=True)
    
        data_key_updated[self.input_dict['gran_cols']] = data_key_updated[self.input_dict['gran_cols']].bfill().ffill()
    
        return data_key_updated

    
    def group_sales_data_at_given_freq(self, df):
        """
        This function will change the granularity of the data if given at different level.

        Arguments:

            df: pandas dataframe
            - dataframe which contain the sales data + dd 

        Return:
            df: pandas dataframe
            - updated dataframe which contain the sales data + dd 

            freq: string
            - defines the frequency of the data(daily, monthlys)

        """
        df[self.DATE_COL] = pd.to_datetime(df[self.DATE_COL])
        #replace with last value
        object_cols = list(df.select_dtypes(include=['object']))
        object_cols = list(set(object_cols)-set(self.input_dict['gran_cols']))
        num_cols = list(df.select_dtypes(include=['int','float']))
        object_cols_dict = dict.fromkeys(object_cols, "last")
        num_cols_dict = dict.fromkeys(num_cols, "sum")
        agg_parameter_dict = {**object_cols_dict, **num_cols_dict}


        if (self.di_model_input['frequency_given']=="Daily") & (self.di_model_input['frequency_forecast']=="Monthly"):


            df[f'{self.DATE_COL}'] = df[self.DATE_COL]+MonthEnd(0)
       
            df = (df.groupby(['key', self.DATE_COL])
                            .agg(agg_parameter_dict
                                )
                            .reset_index()
                        )
            df = df.reset_index(drop=True)

        if (self.di_model_input['frequency_given']=="Monthly") & (self.di_model_input['frequency_forecast']=="Monthly"):
            df[self.DATE_COL]=df[self.DATE_COL]+MonthEnd(0)

        return df

    def create_granualarity(self, df):
        """
        This function will create the granularity column(represented)
        by "key" in the dataframe

        Arguments:

            df: pandas dataframe
            - contains the sales data
        
        Return:

            df: pandas dataframe
            - updated dataframe with key column
        """
        sales_dtypes = df.dtypes
      

        if pd.isnull(self.di_model_input['Granularity'])!=True:
            for col in self.di_model_input['Granularity'].split(','):
                if sales_dtypes[col]==int:
                    df[col] = df[col].astype(int).astype(str)
        #adding granularity to sales data            
        if pd.isnull(self.di_model_input['Granularity'])!=True:
            gran_cols = self.di_model_input['Granularity'].split(',')
            df['key'] = df[gran_cols].astype(str).agg('_'.join, axis=1)
            self.input_dict["gran_cols"] = gran_cols
        else:
            df['key'] = "A"
            self.input_dict["gran_cols"] = []       
        return df

    def preprocess_sales_data(self, df):
        """
        This function will preprocess the dataframe passed into it

        Arguments:

            df: pandas dataframe
            - pandas dataframe with sales+dd
        """
        #filtering the columns for which the flag is 1 in input template data

        if self.level == 'portfolio' and config.PORTFOLIO_PSKU_ENCODING:

            encoding_obj = SKUEncoding()
            #label encoding of the PSKU
            df = encoding_obj.run(df, column_name='sku', categorical= True)

            # Step 1: Identify columns in the DataFrame that start with "encoded"
            encoded_columns = [col for col in df.columns if col.startswith('encoded')]

            # Step 2: Update `input_vars` to include the "encoded" columns
            self.input_dict['input_template_data_processed']['input_vars'].extend(encoded_columns)

            # Synchronize self.input_variables with the updated input_vars
            self.input_variables = self.input_dict['input_template_data_processed']['input_vars']

            # Step 3: Subset the DataFrame using the updated `self.input_variables`
            df = df[self.input_variables]
        
        else:

            df = df[self.input_variables ]

        df[self.DATE_COL] = pd.to_datetime(df[self.DATE_COL],format="%Y-%m-%d")
        #converting the dtypes of key columns
        df = self.create_granualarity(df)
        #check the granularity of data and if not at the one mentioned in input template convert it
        df = self.group_sales_data_at_given_freq(df=df)
        #filtering the data for minimum date provided in input template
        if self.input_dict['min_date_for_modeling_data']:
            df = df[df[self.DATE_COL]>=self.input_dict['min_date_for_modeling_data']]      
######################################################################################################################################              
        if config.BACKTEST == True:

            portfolio_list = ['Saffola Oils']

            # if self.level == 'portfolio':

                # dp = pd.read_excel("/data/processed/Faulty_PSKU.xlsx")
                
                # df = df[df['key'].isin(config.PORTFOLIO_KEY_FILTER_LIST)]

                # df = df[df['portfolio_name_first'].isin(portfolio_list)]
            # else:
                # dp = pd.read_excel("/home/admanjuc/Demand Sensing/MTEcom_Legacy/demand_sensing-mil-sc/data/processed/key_rerun.xlsx")
                
                # df = df[df['key'].isin(config.PSKU_KEY_FILTER_LIST)]

                # df = df[df['portfolio_name_first'].isin(portfolio_list)]
            
            

        # # Use the isin() method to filter df based on multiple values
        # df = df[df['key'].isin(dp['Key'].unique())]
##############################################################################################################################################3        


        
        #if input_missing_data == True, then it will run the function of input missing datas
        if self.level == 'sku':
            if (self.input_dict['impute_missing_data']==True) or (self.input_dict['impute_missing_data']=="True") \
                or (self.input_dict['impute_missing_data']=="true") or (self.input_dict['impute_missing_data']=="TRUE"):
                missin_date_col_dict={}
                # impute_missing_month
                df_with_missing_date_col_data = run_parallel_functions(func=self.impute_missing_date_col_data,
                                                                    df=df,
                                                                    argument_dict=missin_date_col_dict,
                                                                    desc="Imputing Missing Dates",
                                                                    iter_col="key",
                                                                    is_iter_idx=False,
                                                                    is_df_arg=True,
                                                                    colour= 'blue',
                                                                    backend= 'threading')
                df = concatenate_pandas_dataframe(data_list=df_with_missing_date_col_data)
                
        print('Start Date:', df[self.DATE_COL].min(),'\n','End Date:',df[self.DATE_COL].max())
        #creating covid and post covid flag if dates are given
        if self.input_dict["covid_months"]!=None:
            df.loc[df[self.DATE_COL].isin(self.input_dict["covid_months"]), "covid_flag"] = 1
            df['covid_flag'].fillna(0, inplace=True)
        if self.input_dict["post_covid_months"]!=None:
            df.loc[df[self.DATE_COL].isin(self.input_dict["post_covid_months"]), "post_covid_flag"] = 1
            df['post_covid_flag'].fillna(0, inplace=True)
        #filtering the data
        df = df[df[self.DATE_COL]<=max(self.actual_forecast_period)]
        #replacing the negative value in target value with zero
        df.loc[df[self.target_column]<0,self.target_column] = 0 
        #replacing the target values of actual forecast period with zero 
        # df.loc[df[self.DATE_COL].isin(self.actual_forecast_period),self.target_column] = 0
        
        return df
    
    def filter_key_for_test(self, df, Key):
        """
        """
        res = {}
        data_key = df[df['key']==Key]
        test_dates = data_key[data_key[self.DATE_COL].isin(self.actual_forecast_period)][self.DATE_COL]
        check = (set(test_dates) == set(self.actual_forecast_period))
        res[Key] = check
        return res
    


 
    def select_columns_and_start_model(self, data, portfolio_not_to_include):
 
        data = data[data.year >= 2020]
        data = data.drop(data[(data['month'] > self.month) & (data['year'] >= self.year)].index)

        # Keep only rows with Sec_Vol_Apo_Plan_Rum_Month_sum > 0 for the specified month and year
        key_keep = data[(data['Sec_Vol_Apo_Plan_Rum_Month_sum'] > 0) & (data['month'] == self.month) & (data['year'] == self.year)]
        key_keep = key_keep[['train_sku']].drop_duplicates()
        data = data[data['train_sku'].isin(key_keep['train_sku'])]
        data.fillna(0, inplace=True)

        # Filter data based on the provided portfolio_not_to_include
        if len(portfolio_not_to_include) > 0:
            data = data[~data["portfolio_name_first"].isin(portfolio_not_to_include)]

        # Select columns based on the self.day value
        common_features = [
            'train_sku',
            'Sec_Vol_Apo_Plan_Rum_Month_sum',
            'Sec_Vol_Actuals_Rum_Month_sum',
            'rum_sum',
            'month',
            'lag1',
            'lag2',
            'lag3',
            'lag4',
            'lag6',
            'CO_applicable_sum',
            'lag12',
            '10_kl_invoice_sum',
            'portfolio_name_first',
            'year'
        ]

        if self.day < 21:
            data["rum_sum_2.2"] = data[["rum_sum","10_kl_order_sum"]].values.max(1)
            selected_features = common_features + ['rum_sum_2.2']
        else:
            selected_features = common_features + ['10_kl_order_sum']
            
            # Select columns in the DataFrame
        data = data[selected_features]  

        self.portfolio_fetaures = {port: selected_features for port in data["portfolio_name_first"].unique()}
        
         # Calculate df_month_counts
        df_month_counts = data.groupby(['train_sku'], as_index=False)['month'].count()
        df_month_counts["month"].unique()
        df_month_counts['remove'] = 0
        df_month_counts['remove'][df_month_counts['month'] <= 4] = 1
        df_month_counts["remove"].value_counts()
        df_month_counts = df_month_counts[df_month_counts["remove"] == 1]
        
        # Calculate data_quality
        un_sq = df_month_counts["train_sku"].unique().tolist()
        data['data_quality'] = ''
        ind = data[(data["train_sku"].isin(un_sq))].index.tolist()
        data.loc[ind, 'data_quality'] = 'Less'
        ind = data[~(data["train_sku"].isin(un_sq))].index.tolist()
        data.loc[ind, 'data_quality'] = 'Good'
        data = data.reset_index(drop=True)
        
        # Further processing, if any
        tmp = data["train_sku"].str.split("__", expand=True)
        data["sku"] = tmp[0]
        data["asm"] = tmp[2]
        data["depot"] = tmp[1]
        
        data['date'] = pd.to_datetime(data['year'].astype(str) + '-' + data['month'].astype(str) + '-01') + pd.offsets.MonthEnd(0)

        # Convert 'date' column to yyyy-mm-dd format
        data['date'] = data['date'].dt.strftime('%Y-%m-%d')
        data['date'] = pd.to_datetime(data['date'])
                
        #We dont need this FE input template will handle this
        # data["combine"] = data["portfolio_name_first"].astype("str") + data["depot"].astype("str") + data["asm"].astype("str") + data['data_quality'].astype("str")
  
        

        return data

    
    def run(self):
        """
        This is the main function to run this class which executes all the functions mentioned above.
        """
        extra_cols_to_drop = self.input_dict['extra_cols_to_drop']
        if self.input_dict['read_data_from_snowflake'] in [
            True,
            "TRUE",
            "True",
            "true",
        ]:

            df = self.fetch_data_from_snowflake()
            df = self.select_columns_and_start_model(df, self.portfolio_not_to_include)
        else:
            input_sales_file_path = self.input_dict['input_sales_file_path']
            df = read_files(input_file_path=input_sales_file_path)

            df = self.select_columns_and_start_model(df, self.portfolio_not_to_include)




        #dropping the extra column from dataframe(mentioned in the input template datga)
        if len(extra_cols_to_drop)>0:
            df.drop(extra_cols_to_drop,axis=1,inplace=True,errors='ignore')


        #preprocess sales data
        df = self.preprocess_sales_data(df=df)
        #checking the sales data 
        # if df[['key',self.DATE_COL]].duplicated().sum()>0:
        #     df.drop_duplicates(subset=['key', self.DATE_COL], inplace=True)

        #     print(f"Sales data contains the duplicate at key X {self.DATE_COL} level")
        #     exit(0) # Successful exit

        if self.level == 'sku':

            duplicates_count = df[['key', self.DATE_COL]].duplicated().sum()

            if duplicates_count > 0:
                df.drop_duplicates(subset=['key', self.DATE_COL], inplace=True)

                print(f"Removed {duplicates_count} duplicates from Sales data at key X {self.DATE_COL} level")
            else:
                print(f"No duplicates found in Sales data at key X {self.DATE_COL} level")
        #adding master data (if present) to sales data
        master_data = self.input_dict['master_data']
        old_df_rows = df.shape[0]
        if master_data.empty==False:
            df['mst_key'] = df['key']
            df = pd.merge(df,
                        master_data,
                        how="left",
                        on='mst_key')
            df.drop(['mst_key'],axis=1,inplace=True)
            master_data_cols = master_data.drop(["mst_key"],axis=1).columns.tolist()
        else:
            master_data_cols = []
        self.input_dict['master_data_cols'] = master_data_cols
        del self.input_dict['master_data']

        if old_df_rows==df.shape[0]:
            # filter_df =pd.read_excel('data/processed/Key_8months_class.xlsx')
            # key_filter = filter_df['key'].tolist()
            # df = df[df['key'].isin(key_filter)]
            #saving the sales data with master data
            # df.to_csv(f"{self.input_dict['location_to_save']}/data.csv",index=False)

            columns_to_convert_to_str = ['train_sku','portfolio_name_first', 'data_quality', 'asm', 'depot', 'sku']

            for col in columns_to_convert_to_str:
                df[col] = df[col].apply(lambda x: str(x) if not isinstance(x, str) else x)

            df.to_parquet(f"{self.input_dict['location_to_save']}/data.parquet.gzip",compression = 'gzip',index=False)
            #filtering all non-npd combinations, if the data has npd column
            if self.input_dict['npd_col']:
                df =df[df[self.input_dict['npd_col']]==0]
            #filtering the data combination whose length is >12   
            df = self.filter_sales_data_on_series_length(df=df)
            #filtering the data combination whose target column is for past dates not zero
            df = self.filter_sales_on_past_sales(df=df)
            #special case for ds: to filter the data where forecast dates are not present



            keys_filter_check_output = run_parallel_functions(
                                                                func=self.filter_key_for_test,
                                                                df=df,
                                                                argument_dict={},
                                                                desc="Checking  Dates",
                                                                iter_col="key",
                                                                is_iter_idx=False,
                                                                is_df_arg=True,
                                                                backend='threading',
                                                                colour='cyan'
                                                            )

            keys_filter_check_output = dict(ChainMap(*keys_filter_check_output))
            keys_filter_check_output = pd.DataFrame(keys_filter_check_output.items(), columns=['key', 'check_result'])
            keys_filter_check_output.to_csv(f"{self.input_dict['location_to_save']}/keys_check_result.csv", index=False)

            keys_filter_check_output.to_parquet(f"{self.input_dict['location_to_save']}/keys_check_result.parquet.gzip",index=False,compression='gzip')
# 

            df = pd.merge(df, keys_filter_check_output,how="left",on=['key'])
            df = df[df['check_result']==True]
            df.drop(['check_result'],axis=1,inplace=True)
            # df = df[df['key']=="Skin Care_715100__D117__ECN1"]
            # df =df[df['key'].isin(["715098__D115__ECN1"]) ]
            # df =df[df['key'].isin(["718288__D356__MCW2","718398__D356__MCW2","718341__D356__MCW2","718825__D356__MCW2","721843__D115__MCN1","718825__D530__MCS1"])]
            df.to_csv(f"{self.input_dict['location_to_save']}/data_for_modeling.csv",index=False)

            df.to_parquet(f"{self.input_dict['location_to_save']}/data_for_modeling.parquet.gzip",compression = 'gzip',index=False)
        else:
            print("shape of dataframe is different after merging with master data")
            exit(0)
        return df

    # TODO Rename this here and in `run`
    def _extracted_from_run_15(self):
        input_sales_file_path = self.input_dict['input_sales_file_path']
        result = read_files(input_file_path=input_sales_file_path)
        print(result.columns)

        # You should define or pass portfolio_not_to_include here.
        portfolio_not_to_include = []  # Define it as needed.

        result = self.process_data(
            result, self.year, self.month, self.day, portfolio_not_to_include
        )
        print(result.columns)

        return result

