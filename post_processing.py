from src.helper import pd, np, datetime, timedelta, relativedelta, tqdm, os
from src.data import MaterialMaster
from configs import config
from src.results.factor_analysis import RegressionFactorAnalysis

from src.results.mt_prediction import MTPredictions
class PostDataProcessor:
    def __init__(self, date_list):
        self.date_list = date_list
        self.today_date = datetime.now()  # Define today_date attribute here
    
        self.output_path = "outputs/final_results/"

    
    def convert_date_format(self, date):
        # Convert date from 'YYYY-MM-DD' to '31_Jul_2023' format
        date_obj = datetime.strptime(date, "%Y-%m-%d")  # Use a different variable name
        return date_obj.strftime("%d_%b_%Y")
    


    def process_data(self, model_output = None, final_combine =None,portfolio_output=None,psku_output =None, all=None, m3=None, deviation_m3=None):
        from datetime import datetime
        for date in tqdm(self.date_list):
            formatted_date = self.convert_date_format(date)
            formatted_date_obj = datetime.strptime(formatted_date, "%d_%b_%Y")

            # Calculate the date one month ahead
            one_month_ahead = formatted_date_obj + relativedelta(months=1)

            # Calculate the first day of the next month
            first_day_of_next_month = one_month_ahead.replace(day=1)

            # Calculate the last day of the next month
            last_day_of_next_month = first_day_of_next_month + relativedelta(day=31)

            print('Filtering for Date/Month:', last_day_of_next_month)
       


            # portfolio_file_path = f"outputs/results/train_till_{formatted_date}_portfolio_level/trend_file_train_till_{formatted_date}.parquet.gzip"
            # psku_file_path = f"outputs/results/train_till_{formatted_date}_psku_level/trend_file_train_till_{formatted_date}.parquet.gzip"
     
# /home/admanjuc/Demand Sensing/MTEcom_Legacy/demand_sensing-mil-sc/outputs/results/train_till_30_Sep_2023_portfolio_level/trend_file_train_till_30_Sep_2023.xlsx
            try:
 
                
                
                # portfolio_output = pd.read_parquet(portfolio_file_path)
                # psku_output = pd.read_parquet(psku_file_path)
                # psku_output.drop(['pred_rfx_sku', 'train_sku_y'], axis=1, inplace=True)
                # print(f'Completed Reading File:{psku_file_path}')


                
                print('Portfolio Trend File Shape:', portfolio_output.shape)
                print('PSKU Trend File Shape:', psku_output.shape)
            except FileNotFoundError:
                print(f"Data file for date {formatted_date} not found.")
                continue

            ## Key at PSKU level
        
            
            portfolio_output['Key_M'] = portfolio_output["train_sku"].astype("str")+ portfolio_output["date"].astype("str")

            psku_output['Key_M'] = psku_output["train_sku_x"].astype("str") + psku_output["date"].astype("str")
            columns = [ 'pred_rf', 'pred_rfx', 'train_sku', 'Key_M']
            df_merge = pd.merge(psku_output,portfolio_output[columns], on = 'Key_M' , how= 'left')
            df_merge =df_merge.dropna()
            
            
            column_list = ['train_sku', 'date', 'pred_rf', 'pred_rfx', 'pred_rfx_sku',
                'Sec_Vol_Actuals_Rum_Month_sum', 'Sec_Vol_Apo_Plan_Rum_Month_sum',
                'month', 'lag1', 'lag2', 'lag3', 'lag4', 'lag6', 'lag12',
                'CO_applicable_sum', '10_kl_invoice_sum', 'portfolio_name_first',
                'year', 
                'rum_sum',
                'data_quality', 'sku', 'asm', 'depot',
                'covid_flag', 'post_covid_flag', 'train_till']


            output = df_merge[column_list]
            output['date'] = pd.to_datetime(output['date'])
            output = output[output['date'] == last_day_of_next_month]
            output['delete_flag'] = np.where(output['Sec_Vol_Apo_Plan_Rum_Month_sum'] == 0, 1, 0)
            # port_map = pd.read_excel("data/processed/Brand_Index_Portfolio_mapping.xlsx", sheet_name="Sheet1")
            
            material_master_obj = MaterialMaster()
        
            port_map =material_master_obj.snowflake_material_master_download()
            # Rename the column
            port_map.rename(columns={'parent_material_code': 'parent_material1_code'}, inplace=True)

            port_map['parent_material1_code'] = port_map['parent_material1_code'].astype(int)
            # Reorder the columns
            cols = port_map.columns.tolist()
            cols = ['parent_material1_code'] + [col for col in cols if col != 'parent_material1_code']
            port_map = port_map[cols]
            print(port_map.shape)

            
            # Split the 'train_sku' column and create new columns
            output[['Parent_Material1_Code', 'Depot_Code', 'ASM_Area_Code']] = output['train_sku'].str.split('__', expand=True)

         #Renaming the columns 
            output.rename(columns={ "ASM_Area_Code":"Asm_Area_Code",
                                "rum_sum": "Sec_vol_actuals_rum_till_date",
                                "Sec_Vol_Actuals_Rum_Month_sum": "Sec_Vol_Actuals_Rum_Month",
                                "Sec_Vol_Apo_Plan_Rum_Month_sum": "Sec_Vol_Apo_Plan_Rum_Month",
                                "pred_rf": "prediction_M1",
                                "pred_rfx": "prediction_M2",
                                "pred_rfx_sku": "prediction_M3",
                                "date":'Month_Date',
                                "depot" : "Depot"}, inplace=True)

            # Define constants
            plan_factor = 1.10
            deviation_threshold = 0.1  # 20% deviation threshold

            def calculate_max_and_avg(output, models):
                """Calculate max and average predictions from valid models."""
                output['max_pred'] = output[models].max(axis=1, skipna=True)
                output['avg_pred'] = output[models].mean(axis=1, skipna=True)
                output['avg_pred'].replace(np.nan, np.nan, inplace=True)
                return output

            def apply_final_prediction_logic(output, plan_factor):
                """Apply the final prediction logic based on max_pred and avg_pred."""
                output['Prediction'] = output.apply(
                    lambda row: row['avg_pred'] if row['max_pred'] > row['Sec_Vol_Apo_Plan_Rum_Month'] * plan_factor 
                    else row['max_pred'], axis=1)
                return output

            def select_required_columns(output, columns_to_keep):
                """Select the required columns from the output."""
                return output[columns_to_keep]

            def apply_m3_only_model(output):
                """Apply the logic when ONLY_M3_MODEL is set."""
                output = calculate_max_and_avg(output, ['prediction_M3'])
                output = apply_final_prediction_logic(output, plan_factor)
                columns_to_keep = ["train_sku", "Asm_Area_Code", "Depot", "Parent_Material1_Code",
                                "Month_Date", "Sec_Vol_Actuals_Rum_Month", "Sec_Vol_Apo_Plan_Rum_Month", 
                                "Sec_vol_actuals_rum_till_date", "Prediction", "prediction_M3", "delete_flag"]
                return select_required_columns(output, columns_to_keep)

            def apply_deviation_m3_model(output):
                """Apply the logic when DEVITAION_M3_MODEL is set."""
                # Calculate deviations from M3 for M1 and M2
                output['m1_deviation'] = np.abs(output['prediction_M1'] - output['prediction_M3']) / output['prediction_M3']
                output['m2_deviation'] = np.abs(output['prediction_M2'] - output['prediction_M3']) / output['prediction_M3']

                # Check if M1 and M2 are within acceptable deviation limits
                output['m1_valid'] = output['m1_deviation'] <= deviation_threshold
                output['m2_valid'] = output['m2_deviation'] <= deviation_threshold

                # Adjust predictions based on validity of M1 and M2
                output['valid_predictions'] = output.apply(lambda row: [row['prediction_M3']] +
                                                        ([row['prediction_M1']] if row['m1_valid'] else []) +
                                                        ([row['prediction_M2']] if row['m2_valid'] else []), axis=1)

                # Calculate max and average only from valid predictions
                output['max_pred'] = output['valid_predictions'].apply(lambda preds: max(preds))
                output['avg_pred'] = output['valid_predictions'].apply(lambda preds: np.mean(preds))
                output['avg_pred'].replace(np.nan, np.nan, inplace=True)

                # Apply final prediction logic
                output = apply_final_prediction_logic(output, plan_factor)

                columns_to_keep = ["train_sku", "Asm_Area_Code", "Depot", "Parent_Material1_Code",
                                "Month_Date", "Sec_Vol_Actuals_Rum_Month", "Sec_Vol_Apo_Plan_Rum_Month", 
                                "Sec_vol_actuals_rum_till_date", "Prediction", "prediction_M1", 
                                "prediction_M2", "prediction_M3", "delete_flag"]
                return select_required_columns(output, columns_to_keep)

            def apply_all_models(output):
                """Apply the logic when all models (M1, M2, M3) are considered."""
                output = calculate_max_and_avg(output, ['prediction_M1', 'prediction_M2', 'prediction_M3'])
                output = apply_final_prediction_logic(output, plan_factor)

                columns_to_keep = ["train_sku", "Asm_Area_Code", "Depot", "Parent_Material1_Code",
                                "Month_Date", "Sec_Vol_Actuals_Rum_Month", "Sec_Vol_Apo_Plan_Rum_Month", 
                                "Sec_vol_actuals_rum_till_date", "Prediction", "prediction_M1", 
                                "prediction_M2", "prediction_M3", "delete_flag"]
                return select_required_columns(output, columns_to_keep)

            # Main logic
            if model_output == "ONLY_M3_MODEL":
                output = apply_m3_only_model(output)
            elif model_output == "DEVITAION_M3_MODEL":
                output = apply_deviation_m3_model(output)
            else:
                output = apply_all_models(output)
            
            
            output.rename(columns={'Parent_Material1_Code': 'parent_material1_code'}, inplace=True)
            
            output['parent_material1_code'] = output['parent_material1_code'].astype(int)
            
            # Remove duplicate rows based on 'parent_material1_code'
            port_map_unique = port_map.drop_duplicates(subset='parent_material1_code')

            # Check the shape of the DataFrame after removing duplicates
            print("Shape of port_map after removing duplicates:", port_map_unique.shape)


            print("Shape Before PSKU, Portfolio, Brand, Index Rate Mapping:", output.shape)
            output_rules_psku_index_portfolio = pd.merge(output, port_map_unique, on="parent_material1_code", how="left")
            
            print("Shape After PSKU, Portfolio, Brand, Index Rate Mapping:", output_rules_psku_index_portfolio.shape)
            
            asm_area_map = pd.read_excel('data/processed/ASM_code_ChannelSubChannel_AreaName.xlsx')
            depot_map = pd.read_excel('data/processed/DEPOT.xlsx')
            
            output_rules_asm_area = pd.merge(output_rules_psku_index_portfolio, asm_area_map, on="Asm_Area_Code", how="left")
            output_rules = pd.merge(output_rules_asm_area, depot_map, on="Depot", how="left")
            

            # Rule 2: For BAS -ve Prediction and +ve block1 data then push logical output i.e. block1/block1_per
            output_rules['logical'] = output_rules['Sec_vol_actuals_rum_till_date'] / 0.15

            mask_rule2 = (output_rules['Prediction'] < 0) & (
                        output_rules['Sec_vol_actuals_rum_till_date'] > 0) & (~output_rules['logical'].isna()) & (
                                ~np.isinf(output_rules['logical']))
            output_rules.loc[mask_rule2, 'Prediction'] = output_rules.loc[mask_rule2, 'logical']

            # Rule 3: For BAS -ve Prediction and -ve block1 data then push plan
            mask_rule3 = (output_rules['Prediction'] <= 0) & (output_rules['Sec_vol_actuals_rum_till_date'] <= 0)
            output_rules.loc[mask_rule3, 'Prediction'] = output_rules.loc[mask_rule3, 'Sec_Vol_Apo_Plan_Rum_Month']

            # Rule 5: Wherever NA is generated or prediction is -ve there prediction should be plan * 1.01
            mask_rule5 = (output_rules['Prediction'] < 0) | (output_rules['Prediction'].isna())
            output_rules.loc[mask_rule5, 'Prediction'] = output_rules.loc[mask_rule5, 'Sec_Vol_Apo_Plan_Rum_Month'] * 1.01

            # Additional Rules
            output_rules['till_date_to_pred'] = output_rules['Sec_vol_actuals_rum_till_date'] / output_rules['Prediction']
            output_rules['pred_to_plan'] = output_rules['Prediction'] / output_rules['Sec_Vol_Apo_Plan_Rum_Month']
            output_rules['till_date_to_plan'] = output_rules['Sec_vol_actuals_rum_till_date'] / output_rules[
                'Sec_Vol_Apo_Plan_Rum_Month']
            output_rules['new_pred'] = output_rules['Prediction']
            
            
 

            cu_date = self.today_date
            cu_day = cu_date.day
            # cu_day = 15

            if cu_day < 11:

            
                print("Applying 7th Rule......")
                for i in range(len(output_rules)):
                    if output_rules.loc[i,'pred_to_plan'] > 2:
                        output_rules.loc[i,'new_pred'] = 2 * output_rules.loc[i,'Sec_Vol_Apo_Plan_Rum_Month']
                        output_rules.loc[i,'till_date_to_plan'] = output_rules.loc[i, 'Sec_vol_actuals_rum_till_date'] / output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month']
                        output_rules.loc[i,'pred_to_plan'] = output_rules.loc[i, 'Prediction'] / output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month']
                        # output_rules.loc[i,'Pred_BPM'] = output_rules.loc[i,'Pred'] * output_rules.loc[i,'index_rate']
            
            
                for i in range(len(output_rules)):
                    if output_rules.loc[i,'till_date_to_pred'] > 0.4:
                        output_rules.loc[i,'new_pred'] = 2 * output_rules.loc[i,'Sec_vol_actuals_rum_till_date']
                        output_rules.loc[i,'till_date_to_plan'] = output_rules.loc[i, 'Sec_vol_actuals_rum_till_date'] / output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month']
                        output_rules.loc[i,'pred_to_plan'] = output_rules.loc[i, 'Prediction'] / output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month']
          

                for i in range(len(output_rules)):
                    if output_rules.loc[i,'Sec_vol_actuals_rum_till_date'] > 0 and output_rules.loc[i,'Prediction'] == 0:
                        output_rules.loc[i,'Prediction'] = 2 * output_rules.loc[i,'Block 1 Vol']
                        output_rules.loc[i,'till_date_to_plan'] = output_rules.loc[i, 'Sec_vol_actuals_rum_till_date'] / output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month']
                        output_rules.loc[i,'pred_to_plan'] = output_rules.loc[i, 'Prediction'] / output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month']
                     
            
            
            
            
            
            elif 11 <= cu_day <= 19: #11th rule
    
                
                print("Applying 11th Rule.........")
                # for i in range(len(output_rules)):
                    # if output_rules.loc[i,'pred_to_plan'] > 2:
                        # output_rules.loc[i,'new_pred'] = 2 * output_rules.loc[i,'Sec_Vol_Apo_Plan_Rum_Month']
                        # output_rules.loc[i,'till_date_to_plan'] = output_rules.loc[i, 'Sec_vol_actuals_rum_till_date'] / output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month']
                        # output_rules.loc[i,'pred_to_plan'] = output_rules.loc[i, 'Prediction'] / output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month']
                        # output_rules.loc[i,'Pred_BPM'] = output_rules.loc[i,'Pred'] * output_rules.loc[i,'index_rate']
            

                for i in range(len(output_rules)):
                    # if output_rules.loc[i,'till_date_to_pred'] > 0.5:
                    #     output_rules.loc[i,'new_pred'] = 2 * output_rules.loc[i,'Sec_vol_actuals_rum_till_date']
                    #     output_rules.loc[i,'till_date_to_plan'] = output_rules.loc[i, 'Sec_vol_actuals_rum_till_date'] / output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month']
                    #     output_rules.loc[i,'pred_to_plan'] = output_rules.loc[i, 'Prediction'] / output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month']
                    #     # output_rules.loc[i,'Pred_BPM'] = output_rules.loc[i,'Pred'] * output_rules.loc[i,'index_rate']
            

                    if output_rules.loc[i, 'till_date_to_pred'] > 0.5:

                        till_date_to_pred = output_rules.loc[i, 'till_date_to_pred']
                        prediction = output_rules.loc[i, 'Prediction']

                        if 0.5 <= till_date_to_pred < 0.6:
                            output_rules.loc[i, 'new_pred'] = prediction

                        elif 0.6 <= till_date_to_pred < 0.7:
                            output_rules.loc[i, 'new_pred'] = prediction * 1.1

                        elif 0.7 <= till_date_to_pred < 0.8:
                            output_rules.loc[i, 'new_pred'] = prediction * 1.2

                        elif till_date_to_pred >= 0.8:
                            output_rules.loc[i, 'new_pred'] = prediction * 1.5

                        output_rules.loc[i, 'till_date_to_plan'] = (output_rules.loc[i, 'Sec_vol_actuals_rum_till_date']/ output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month'])

                        output_rules.loc[i, 'pred_to_plan'] = (output_rules.loc[i, 'Prediction']/ output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month'])

                for i in range(len(output_rules)):
                    if output_rules.loc[i,'pred_to_plan'] > 0.9 and output_rules.loc[i,'till_date_to_plan'] < 0.1:
                        output_rules.loc[i,'new_pred'] = 0.9 * output_rules.loc[i,'Sec_Vol_Apo_Plan_Rum_Month']
                        output_rules.loc[i,'till_date_to_plan'] = output_rules.loc[i, 'Sec_vol_actuals_rum_till_date'] / output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month']
                        output_rules.loc[i,'pred_to_plan'] = output_rules.loc[i, 'Prediction'] / output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month']
                        # output_rules.loc[i,'Pred_BPM'] = output_rules.loc[i,'Pred'] * output_rules.loc[i,'index_rate']
            

                for i in range(len(output_rules)):
                    if output_rules.loc[i,'Sec_vol_actuals_rum_till_date'] > 0 and output_rules.loc[i,'new_pred'] == 0:
                        output_rules.loc[i,'new_pred'] = 2 * output_rules.loc[i,'Sec_vol_actuals_rum_till_date']
                        output_rules.loc[i,'till_date_to_plan'] = output_rules.loc[i, 'Sec_vol_actuals_rum_till_date'] / output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month']
                        output_rules.loc[i,'pred_to_plan'] = output_rules.loc[i, 'Prediction'] / output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month']
                        # output_rules.loc[i,'Pred_BPM'] = output_rules.loc[i,'Pred'] * output_rules.loc[i,'index_rate']
            
            elif cu_day >= 20: #cu means current date
            # elif cu_day >= 17:

                print("Applying 21st Rule..........")
                for i in range(len(output_rules)):
                    if output_rules.loc[i,'pred_to_plan'] > 2:
                        output_rules.loc[i,'new_pred'] = 2 * output_rules.loc[i,'Sec_Vol_Apo_Plan_Rum_Month']
                        output_rules.loc[i,'till_date_to_plan'] = output_rules.loc[i, 'Sec_vol_actuals_rum_till_date'] / output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month']
                        output_rules.loc[i,'pred_to_plan'] = output_rules.loc[i, 'Prediction'] / output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month']
              

                for i in range(len(output_rules)):
                    if output_rules.loc[i,'till_date_to_pred'] > 0.8:
                        output_rules.loc[i,'new_pred'] = 1.3 * output_rules.loc[i,'Sec_vol_actuals_rum_till_date']
                        output_rules.loc[i,'till_date_to_plan'] = output_rules.loc[i, 'Sec_vol_actuals_rum_till_date'] / output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month']
                        output_rules.loc[i,'pred_to_plan'] = output_rules.loc[i, 'Prediction'] / output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month']
                        # output_rules.loc[i,'Pred_BPM'] = output_rules.loc[i,'Pred'] * output_rules.loc[i,'index_rate']

                for i in range(len(output_rules)):
                    if output_rules.loc[i,'Sec_vol_actuals_rum_till_date'] > 0 and output_rules.loc[i,'new_pred'] == 0:
                        output_rules.loc[i,'new_pred'] = 1.3 * output_rules.loc[i,'Sec_vol_actuals_rum_till_date']
                        output_rules.loc[i,'till_date_to_plan'] = output_rules.loc[i, 'Sec_vol_actuals_rum_till_date'] / output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month']
                        output_rules.loc[i,'pred_to_plan'] = output_rules.loc[i, 'Prediction'] / output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month']

            
                    if output_rules.loc[i,'pred_to_plan'] > 0.8 and output_rules.loc[i,'till_date_to_plan'] < 0.2:
                        output_rules.loc[i,'new_pred'] = 0.8 * output_rules.loc[i,'Sec_Vol_Apo_Plan_Rum_Month']
                        output_rules.loc[i,'till_date_to_plan'] = output_rules.loc[i, 'Sec_vol_actuals_rum_till_date'] / output_rules.loc[i, 'Prediction']
                        output_rules.loc[i,'pred_to_plan'] = output_rules.loc[i, 'Prediction'] / output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month']
          

            print("Rules applied...............")
            # print("Pred_BPM after rules: ", output_rules["new_pred"].sum())


            output_rules['plan_value'] = output_rules['Sec_Vol_Apo_Plan_Rum_Month'] * output_rules['index_rate']
            output_rules['till_date_value'] = output_rules['Sec_vol_actuals_rum_till_date'] * output_rules['index_rate']
            output_rules['pred_value'] = output_rules['Prediction'] * output_rules['index_rate']
            output_rules['new_pred_value'] = output_rules['new_pred'] * output_rules['index_rate']
            output_rules['Sec_Vol_Actuals_Rum_Month_value'] = output_rules['Sec_Vol_Actuals_Rum_Month'] * output_rules['index_rate']

            factor_obj = RegressionFactorAnalysis()
            regression_factor_df = factor_obj.run(output_rules)

            cols = [ 'Channel', 'Month_Date', 'portfolio',  'Factor']

            print(output_rules.shape)

            output_rules = output_rules.merge(regression_factor_df[cols],
                                              right_on=['Month_Date','Channel',  'portfolio'],
                                              left_on=['Month_Date','Channel',  'portfolio'],
                                              how='left') 
            print(output_rules.shape)

            output_rules['Factor_vol'] = output_rules['Factor']*output_rules['new_pred']
            output_rules['Factor_value'] = output_rules['Factor_vol']*output_rules['index_rate']



            if model_output == "ONLY_M3_MODEL":
                output_rules['pred_m3_value'] = output_rules['prediction_M3'] * output_rules['index_rate']
            
            else:
                output_rules['pred_m1_value'] = output_rules['prediction_M1'] * output_rules['index_rate']
                output_rules['pred_m2_value'] = output_rules['prediction_M2'] * output_rules['index_rate']
                output_rules['pred_m3_value'] = output_rules['prediction_M3'] * output_rules['index_rate']

            # Calculating values

            # Rename column names
            output_rules.rename(columns={'turnover': 'index_rate'}, inplace=True)
            output_rules.fillna(0, inplace=True)
    




            # Save the result to an Excel file
            # sum_df.to_excel('Output_Check.xlsx', index=False)

            # output_rules[output_rules['delete_flag'] == 0].to_excel(f"outputs/results/train_till{formatted_date} - For Analysis.xlsx", index=False)


             # Check if the "Month_Date" column matches one month ahead

            # Define the common columns for both scenarios
            common_columns = [
                'train_sku', 'Channel', 'Sub Channel', 'Asm_Area_Code', 'Depot', 'parent_material1_code',
                'Month_Date', 'Sec_Vol_Actuals_Rum_Month', 'Sec_Vol_Apo_Plan_Rum_Month',
                'Sec_vol_actuals_rum_till_date', 'Prediction', 'prediction_M3', 'delete_flag',
                'brand', 'portfolio', 'index_rate', 'ASM Area Name ', 'Region', 'depot_name',
                'logical', 'till_date_to_pred', 'pred_to_plan', 'till_date_to_plan',
                'new_pred', 'plan_value', 'till_date_value', 'pred_m3_value', 'pred_value',
                'new_pred_value', 'Sec_Vol_Actuals_Rum_Month_value', 'Factor_vol', 'Factor_value'
            ]

            # Define additional columns when ONLY_M3_MODEL is False
            additional_columns = ['prediction_M1', 'prediction_M2', 'pred_m1_value', 'pred_m2_value']

            # Build the column order based on the configuration
            if model_output == "ONLY_M3_MODEL":
                column_order = common_columns
            else:
                column_order = common_columns + additional_columns

            # Reorder output_rules based on the final column order
            output_rules = output_rules[column_order]


            import datetime
            today = datetime.date.today()


            # BTL_END_DATE and FORECAST_DATE: Adjust to the nearest 7th, 12th, or 21st
            day = today.day
            if day <= 7:
                block_date = today.replace(day=7).strftime('%Y-%m-%d')
            elif day <= 20 :
                block_date = today.replace(day=12).strftime('%Y-%m-%d')
            else:
                block_date = today.replace(day=23).strftime('%Y-%m-%d')

            mt_predictions_obj = MTPredictions( block_date= block_date, day=day, push =False)

            

            if  model_output == "ONLY_M3_MODEL":
                print(f'Saving : train_till{formatted_date} - M3 For Analysis.xlsx ')
                output_rules.to_excel(f"{self.output_path}train_till_{formatted_date} - M3 For Analysis.xlsx", index=False)
                self.pivot_table(output_rules, model_output)
                pred_push_status, table = mt_predictions_obj.run(output_rules)

                if pred_push_status:
                    print("MT Post Results Data Uploaded to the table:", table)
                else:
                    print("MT Post Results Data Push Error")

            elif  model_output == "DEVITAION_M3_MODEL":
                print(f'Saving : train_till{formatted_date} - Deviation Models  For Analysis.xlsx ')
                output_rules.to_excel(f"{self.output_path}train_till_{formatted_date} - Deviation Models For Analysis.xlsx", index=False)
            else:
                print(f'Saving : train_till{formatted_date} - For Analysis.xlsx ')
                output_rules.to_excel(f"{self.output_path}train_till_{formatted_date} - For Analysis.xlsx", index=False)
            

            #combine all results
            if final_combine:
                self.combine_files(formatted_date, all, m3, deviation_m3)
        return output_rules

    def pivot_table(self,df, model_output):
            
            if model_output == "ONLY_M3_MODEL":
                bpm_columns = ['plan_value','till_date_value', 'pred_m3_value',
                            'pred_value', 'new_pred_value','Factor_value']

            else:
        
                bpm_columns = ['plan_value','till_date_value','pred_m1_value', 'pred_m2_value', 'pred_m3_value',
                                'pred_value', 'new_pred_value','Factor_value']

                            # Create the pivot table
            pivot_table = df.pivot_table(
                index='portfolio',
                values=bpm_columns,
                aggfunc='sum'
            )

            # Calculate the grand total row
            grand_total = pivot_table.sum().rename('Total')

            # Add grand total row using pd.concat
            pivot_table = pd.concat([pivot_table, grand_total.to_frame().T])

            
            # Calculate the percentages


            pivot_table['Block %'] = (pivot_table['till_date_value'] / pivot_table['plan_value'] * 100).round(2)
            pivot_table['Final %'] = (pivot_table['new_pred_value'] / pivot_table['plan_value'] * 100).round(2)
            pivot_table['Factor %'] = (pivot_table['Factor_value'] / pivot_table['plan_value'] * 100).round(2)

            # Reorder the columns to include the percentage columns
            columns_order = bpm_columns + ['Block %', 'Final %', 'Factor %']
            pivot_table = pivot_table[columns_order]

            # Divide all BPM values by 10^7 and round to 2 decimal places
            for col in bpm_columns:
                pivot_table[col] = (pivot_table[col] / 10**7).round(2)

            # Print the pivot table
            return print(pivot_table)

    def combine_files(self,formatted_date,all=None, m3=None, deviation_m3=None):

        # Define the file paths
        # file_paths = [
        #     (f"outputs/final_results/train_till{formatted_date} - M3 For Analysis.xlsx", "ONLY_M3_MODEL"),
        #     (f"outputs/final_results/train_till{formatted_date} - Deviation Models For Analysis.xlsx", "DEVITAION_M3_MODEL"),
        #     (f"outputs/final_results/train_till{formatted_date} - For Analysis.xlsx", "All 3 models")
        # ]
        
        # # Initialize an empty list to hold the dataframes
        # dfs = []
        
        # # Loop through each file, read the data, and add the 'post_processing' column
        # for file_path, model_type in file_paths:
        #     if os.path.exists(file_path):
        #         df = pd.read_excel(file_path)
        #         df['post_processing'] = model_type
        #         dfs.append(df)
        #     else:
        #         print(f"File not found: {file_path}")

        # Concatenate all dataframes
        # if dfs:
        #     combined_df = pd.concat(dfs, ignore_index=True)

        if all.shape[0]>0:
            combined_df = pd.concat([all, m3, deviation_m3], ignore_index=True)

            
            # Save the combined dataframe to a new file
            
            combined_df.to_excel(f"{self.output_path}train_till_{formatted_date}- Combined Analysis.xlsx", index=False)
            print(f'Saving : Combined')
        else:
            print("No files found to combine.")

# if __name__ == "__main__":
#     from configs import config
#     from colorama import Fore, Back

#     # if config.POST_PROCESSING_GT_BUISNESS_RESULTS == True:
#     print(Fore.GREEN + Back.GREEN + "Applying GT MARICO DS Rules" + Fore.RESET + Back.RESET)

#     # train_till_date = '2024-12-31'
#     # train_till_date = pd.to_datetime(train_till_date).strftime('%Y-%m-%d')
#     # train_till_date = pd.Timestamp(train_till_date)
#     # print(train_till_date)
    
#     psku_level_trend = pd.read_csv("outputs/final_results/train_till_31_Dec_2024/psku_level_final_trend.csv")
#     portfolio_level_trend = pd.read_csv('outputs/final_results/train_till_31_Dec_2024/portfolio_level_final_trend.csv')

#     train_till = ['2024-12-31']
#     print(f"[DEBUG] train_till: {train_till}, type: {type(train_till)}")

#     print(f"[DEBUG] psku_level_trend type: {type(psku_level_trend)}, shape: {psku_level_trend.shape}")
#     print(f"[DEBUG] portfolio_level_trend type: {type(portfolio_level_trend)}, shape: {portfolio_level_trend.shape}")

#     print("[DEBUG] Running PostDataProcessor")
#     if config.DATA_POSTPROCESSING:
#         print("[DEBUG] PostDataProcessor enabled")
#         PostDataProcessor_obj = PostDataProcessor(train_till)
#         # PostDataProcessor_obj.process_data(model_output="DEVITAION_M3_MODEL", portfolio_output=portfolio_level_trend, psku_output=psku_level_trend)
#         # PostDataProcessor_obj.process_data(model_output="ONLY_M3_MODEL", portfolio_output=portfolio_level_trend, psku_output=psku_level_trend)
#         # PostDataProcessor_obj.process_data(portfolio_output=portfolio_level_trend, psku_output=psku_level_trend)
#         PostDataProcessor_obj.process_data(final_combine=True, portfolio_output=portfolio_level_trend, psku_output=psku_level_trend)
#         del PostDataProcessor_obj
