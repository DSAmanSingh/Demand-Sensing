"""
Author : Anuj Chavan

Description: This code calculates the Factor for all channels
"""

# from create_summary import CreateSummary
from datetime import datetime
from ..helper.helper_classes import azure_snowflake_key_vault
from configs import config
from ..helper import  pd, sqlalchemy
from sklearn.linear_model import LinearRegression
import numpy as np

class RegressionFactorAnalysis:
    
    
    def __init__(self):

        self.azure_key_vault_obj = azure_snowflake_key_vault()
        # self.snowflake_df = snowflake_df

        
    def download_master_data(self):
        """
       
        
        """
        try:

            print("Fetching MT Regression CO Data")
            snowflake_table_name = '"dwh_demand_sensing_batch_wise_mtecom_legacy_data"'

            query = f"select * from {snowflake_table_name}"
           
                
            df= self.azure_key_vault_obj.fetch(query, default='dev')
            df_gt_master = pd.DataFrame(df)


            print(f'Sucessfully Fetched:{snowflake_table_name}')


            df_size_mb = df_gt_master.memory_usage(deep=True).sum() / (1024 * 1024)  # Convert bytes to MB
            print(f'Size of {snowflake_table_name}: {df_size_mb:.2f} MB')


            #Convert the datatype after downloading from snowflake. Now, convert the sqlalchemy.sql cols to str type

            for col_name in df_gt_master.columns:
                if isinstance(col_name, sqlalchemy.sql.elements.quoted_name):
                    df_gt_master.rename(columns={col_name: str(col_name)}, inplace=True)
            



            # df =pd.read_parquet(f"data/interim/{config.MONTH}_{config.YEAR}/SL_Updated_REGRESSION_PROCESSED_CO_category.parquet.gzip")

            df = df[df['channel_name_first'].isin(['MT', 'B2B', 'E-Commerce'])]
            
            aggregated_df = df.groupby(['year', 'month', 'channel_name_first','portfolio_name_first']).agg(
                        {'Sec_Vol_Actuals_Rum_Month_sum':'sum',
                        'Sec_Vol_Apo_Plan_Rum_Month_sum':'sum',
                        'sec_vol_apo_plan_rum_month_from_sl_query':'sum',
                        'Sec_Vol_Apo_Plan_Rum_Month_sum_mesr':'sum',
                        'rum_sum':'sum'

                        }
                    ).reset_index()

            print(aggregated_df)
                    

            return aggregated_df
        except Exception as e:
            
            print(f'Error as {e}')

    def validate_data(self,df):

        

        df = df.sort_values(by=['year', 'month'])  # Sort by year, month, and DAY

# Create a list to store results
        forecast_results = []

        # Process each channel
        for channel in df['channel_name_first'].unique():
            channel_filtered_df = df[df['channel_name_first'] == channel]
            
            # Process each portfolio within the channel
            for portfolio in channel_filtered_df['portfolio_name_first'].unique():
                try:
                    print("Processing Portfolio:", portfolio)
                    portfolio_data = channel_filtered_df[channel_filtered_df['portfolio_name_first'] == portfolio]

                    # Handle missing values
                    portfolio_data[['sec_vol_apo_plan_rum_month_from_sl_query', 'rum_sum', 'Sec_Vol_Actuals_Rum_Month_sum']] = portfolio_data[['sec_vol_apo_plan_rum_month_from_sl_query', 'rum_sum', 'Sec_Vol_Actuals_Rum_Month_sum']].fillna(0)

                    # Define features (sec_vol_apo_plan_rum_month_from_sl_query and rum_sum) and target (ACTA_BPM)
                    X = portfolio_data[['sec_vol_apo_plan_rum_month_from_sl_query', 'rum_sum']].iloc[:-1]  # Exclude the last row for training
                    y = portfolio_data['Sec_Vol_Actuals_Rum_Month_sum'].iloc[:-1]                 # Exclude the last row for training

                    # Define the last row for prediction
                    X_last = portfolio_data[['sec_vol_apo_plan_rum_month_from_sl_query', 'rum_sum']].iloc[-1:].values.reshape(1, -1)
                    last_row = portfolio_data.iloc[-1]

                    # Train linear regression model
                    model = LinearRegression()
                    model.fit(X, y)

                    # Predict ACTA_BPM for the last row
                    forecasted_value = model.predict(X_last)[0]

                except Exception as e:
                    print(f"Error processing portfolio {portfolio}: {e}")
                    # Set forecasted value to 0.00 in case of error
                    forecasted_value = 0.00
                    # Use the last available row or set dummy values
                    last_row = portfolio_data.iloc[-1] if not portfolio_data.empty else {'year': None, 'month': None}

                # Calculate Block % and Actual % based on values
                block_percentage = round((last_row['rum_sum'] / last_row['sec_vol_apo_plan_rum_month_from_sl_query']) * 100, 1) if last_row['sec_vol_apo_plan_rum_month_from_sl_query'] != 0 else 0
                actual_percentage = round((forecasted_value / last_row['sec_vol_apo_plan_rum_month_from_sl_query']) * 100, 1) if last_row['sec_vol_apo_plan_rum_month_from_sl_query'] != 0 else 0

                # Append the result for the portfolio
                forecast_results.append({
                    'year': last_row['year'],
                    'month': last_row['month'],
                    # 'DAY': last_row['DAY'],
                    'PORTFOLIO_NEW': portfolio,
                    'sec_vol_apo_plan_rum_month_from_sl_query': last_row['sec_vol_apo_plan_rum_month_from_sl_query'],
                    'rum_sum': last_row['rum_sum'],
                    'Regression_ACTA_vol': forecasted_value,
                    'Block %': block_percentage,
                    'Actual %': actual_percentage,
                    'Channel': channel  # Add channel information to the result
                })

        # Create a DataFrame with the forecast results after processing all channels
        regression_factor_df = pd.DataFrame(forecast_results)

        # Sort the DataFrame by the forecasted values
        regression_factor_df.sort_values(by='Regression_ACTA_vol', ascending=False, inplace=True)
        print(regression_factor_df)

        # Calculate total sec_vol_apo_plan_rum_month_from_sl_query, rum_sum, and Forecasted_ACTA_BPM
        total_sec_vol_apo_plan_Rum_Month_from_sl_query = regression_factor_df['sec_vol_apo_plan_rum_month_from_sl_query'].sum()
        total_rum_sum = regression_factor_df['rum_sum'].sum()
        total_forecasted_acta_bpm = regression_factor_df['Regression_ACTA_vol'].sum()

        # Calculate the total Block % and Actual % based on the sums
        total_block_percentage = round((total_rum_sum / total_sec_vol_apo_plan_Rum_Month_from_sl_query) * 100, 1) if total_sec_vol_apo_plan_Rum_Month_from_sl_query != 0 else 0
        total_actual_percentage = round((total_forecasted_acta_bpm / total_sec_vol_apo_plan_Rum_Month_from_sl_query) * 100, 1) if total_sec_vol_apo_plan_Rum_Month_from_sl_query != 0 else 0

        # Print the sum of values and the total percentages in one line
        total = {
            'Channel': [regression_factor_df['Channel'].unique()],
            'Total sec_vol_apo_plan_rum_month_from_sl_query': [total_sec_vol_apo_plan_Rum_Month_from_sl_query],
            'Total rum_sum': [total_rum_sum],
            'Total Regression_ACTA_vol': [total_forecasted_acta_bpm],
            'Total Block %': [total_block_percentage],
            'Total Actual %': [total_actual_percentage]

        }

        total_df = pd.DataFrame(total)
        print(total_df)

        # Return the final DataFrame with results
        return regression_factor_df


    def factor_calculate(self, df_model_pred, regression_factor_df):

        regression_factor_df = regression_factor_df[pd.notna(regression_factor_df['PORTFOLIO_NEW'])]
        df_model_pred = df_model_pred[pd.notna(df_model_pred['portfolio'])]
      
        # Identify integer and object columns
        int_cols = df_model_pred.select_dtypes(include=['int64', 'float64']).columns
        obj_cols = df_model_pred.select_dtypes(include=['object']).columns
        # df_model_pred['final_BPM'] = df_model_pred['final_BPM']
        # Group by 'month_Date' and 'portfolio'
        aggregated_df = df_model_pred.groupby(['Channel','Month_Date', 'portfolio']).agg(
            {'Sec_Vol_Apo_Plan_Rum_Month':'sum'}
        ).reset_index()


        regression_factor_df = regression_factor_df.merge(aggregated_df, 
                                                          right_on = ['portfolio','Channel'],
                                                          left_on = ['PORTFOLIO_NEW','Channel'],
                                                          how = 'left')
        regression_factor_df = regression_factor_df[pd.notna(regression_factor_df['portfolio'])]
        regression_factor_df = regression_factor_df[pd.notna(regression_factor_df['PORTFOLIO_NEW'])]
        
        regression_factor_df['Factor'] = regression_factor_df['Regression_ACTA_vol']/( regression_factor_df['Sec_Vol_Apo_Plan_Rum_Month'])
        

        columns = ['Month_Date','portfolio', 'rum_sum',
                    'Regression_ACTA_vol',  'Sec_Vol_Apo_Plan_Rum_Month', 'Factor']
        
        print("MT")
        print(regression_factor_df[regression_factor_df['Channel']== 'MT'][columns])

        print("E-Commerce")
        print(regression_factor_df[regression_factor_df['Channel']== 'E-Commerce'][columns])

        print("B2B")
        print(regression_factor_df[regression_factor_df['Channel']== 'B2B'][columns])

        return regression_factor_df



        
    def run(self, df_model_pred):
        """
        Returns:
            df: Mapped the BTL data with GT Source data
        """
        
        print("running MTEcom Master Data ")
        
        #Download BTL data fro snowflake
        download_channel_master_data =self.download_master_data()

        

        self.current_day = datetime.now().day



        regression_factor_df = self.validate_data(download_channel_master_data)

        factor = self.factor_calculate(df_model_pred,regression_factor_df)
        
        

        return factor







    
    
        
    
    