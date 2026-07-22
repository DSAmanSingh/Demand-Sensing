from ..helper import pd, np, datetime, timedelta, relativedelta, tqdm
class PostDataProcessor:
    def __init__(self, date_list):
        self.date_list = date_list
        self.today_date = datetime.now()  # Define today_date attribute here

    
    def convert_date_format(self, date):
        # Convert date from 'YYYY-MM-DD' to '31_Jul_2023' format
        date_obj = datetime.strptime(date, "%Y-%m-%d")  # Use a different variable name
        return date_obj.strftime("%d_%b_%Y")
    

    def process_data(self):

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
       




            # portfolio_file_path = f"outputs/results/train_till_{formatted_date}_portfolio_level/trend_file_train_till_{formatted_date}.xlsx"
            # psku_file_path = f"outputs/results/train_till_{formatted_date}_psku_level/trend_file_train_till_{formatted_date}.xlsx"
            
            portfolio_file_path = f"outputs/results/train_till_{formatted_date}_portfolio_level/trend_file_train_till_{formatted_date}.parquet.gzip"
            psku_file_path = f"outputs/results/train_till_{formatted_date}_psku_level/trend_file_train_till_{formatted_date}.parquet.gzip"
     
# /home/admanjuc/Demand Sensing/MTEcom_Legacy/demand_sensing-mil-sc/outputs/results/train_till_30_Sep_2023_portfolio_level/trend_file_train_till_30_Sep_2023.xlsx
            try:
                # print(f'Reading File:{portfolio_file_path}')
                # portfolio_output = pd.read_excel(portfolio_file_path, engine='openpyxl')
                # print(f'Completed Reading File:{portfolio_file_path}')
                
                # print(f'Reading File:{psku_file_path}')
                # psku_output = pd.read_excel(psku_file_path, engine='openpyxl')
                
                portfolio_output = pd.read_parquet(portfolio_file_path)
                psku_output = pd.read_parquet(psku_file_path)
                # psku_output.drop(['pred_rfx_sku', 'train_sku_y'], axis=1, inplace=True)
                print(f'Completed Reading File:{psku_file_path}')
                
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
            output = output[output['date'] == last_day_of_next_month]
            output['delete_flag'] = np.where(output['Sec_Vol_Apo_Plan_Rum_Month_sum'] == 0, 1, 0)
            # port_map = pd.read_excel("data/processed/Brand_Index_Portfolio_mapping.xlsx", sheet_name="Sheet1")
            port_map = pd.read_excel("data/processed/PSKU_Portfolio_Brand_Qtr.xlsx")
            # port_map = pd.read_parquet("data/processed/Port_Brand_Class.parquet.gzip")
            
            # Split the 'train_sku' column and create new columns
            output[['Parent_Material1_Code', 'Depot_Code', 'ASM_Area_Code']] = output['train_sku'].str.split('__', expand=True)

            # Convert the 'Parent_Material1_Code' column to int
            output['Parent_Material1_Code'] = output['Parent_Material1_Code'].astype(int)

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

            plan_factor = 1.10
            
            # max of predictions
            output['max_pred'] = output[['prediction_M1', 'prediction_M3']].max(axis=1, skipna=True)

            # avg of predictions
            output['avg_pred'] = output[['prediction_M1', 'prediction_M3']].mean(axis=1, skipna=True)
            output['avg_pred'].replace(np.nan, np.nan, inplace=True)

            # Final Prediction
            output['Prediction'] = output.apply(
                lambda row: row['avg_pred'] if row['max_pred'] > row['Sec_Vol_Apo_Plan_Rum_Month'] * plan_factor else row[
                    'max_pred'], axis=1)

            # Required_Columns
            columns_to_keep = ["train_sku","Asm_Area_Code","Depot", "Parent_Material1_Code",
                            "Month_Date", "Sec_Vol_Actuals_Rum_Month",
                            "Sec_Vol_Apo_Plan_Rum_Month", "Sec_vol_actuals_rum_till_date",
                            "Prediction", "prediction_M1", 
                            # "prediction_M2", 
                            "prediction_M3", 
                            "delete_flag"]

            output = output[columns_to_keep]
            output['parent_material1_code'] = output['Parent_Material1_Code'].astype(int)
            output_rules_psku_index_portfolio = pd.merge(output, port_map, on="parent_material1_code", how="left")
            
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
                     if output_rules.loc[i,'till_date_to_pred'] > 0.5:
                        output_rules.loc[i,'new_pred'] = 2 * output_rules.loc[i,'Sec_vol_actuals_rum_till_date']
                        output_rules.loc[i,'till_date_to_plan'] = output_rules.loc[i, 'Sec_vol_actuals_rum_till_date'] / output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month']
                        output_rules.loc[i,'pred_to_plan'] = output_rules.loc[i, 'Prediction'] / output_rules.loc[i, 'Sec_Vol_Apo_Plan_Rum_Month']
                        # output_rules.loc[i,'Pred_BPM'] = output_rules.loc[i,'Pred'] * output_rules.loc[i,'index_rate']
            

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
            
            elif cu_day >= 20:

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

            # Calculating values
            output_rules['plan_value'] = output_rules['Sec_Vol_Apo_Plan_Rum_Month'] * output_rules['index_rate']
            output_rules['till_date_value'] = output_rules['Sec_vol_actuals_rum_till_date'] * output_rules['index_rate']
            output_rules['pred_m1_value'] = output_rules['prediction_M1'] * output_rules['index_rate']
            # output_rules['pred_m2_value'] = output_rules['prediction_M2'] * output_rules['index_rate']
            output_rules['pred_m3_value'] = output_rules['prediction_M3'] * output_rules['index_rate']
            output_rules['pred_value'] = output_rules['Prediction'] * output_rules['index_rate']
            output_rules['new_pred_value'] = output_rules['new_pred'] * output_rules['index_rate']
            output_rules['Sec_Vol_Actuals_Rum_Month_value'] = output_rules['Sec_Vol_Actuals_Rum_Month'] * output_rules['index_rate']

            # Rename column names
            output_rules.rename(columns={'turnover': 'index_rate'}, inplace=True)
            output_rules.fillna(0, inplace=True)
       
            output_rules['Count'] = int(10**7)
            # Calculate the sum of each int and float column
            sums = output_rules.select_dtypes(include=['int64', 'float64']).sum()/(10**7)

            # Create a new DataFrame to store the results
            sum_df = pd.DataFrame({'Feature': sums.index, 'Sum': sums.values})
            
            sum_df 
            
            print(sum_df)

            # Save the result to an Excel file
            sum_df.to_excel('Output_Check.xlsx', index=False)

            # output_rules[output_rules['delete_flag'] == 0].to_excel(f"outputs/results/train_till{formatted_date} - For Analysis.xlsx", index=False)


             # Check if the "Month_Date" column matches one month ahead

            column_order = [
                                        'train_sku', 'Asm_Area_Code', 'Depot', 'Parent_Material1_Code',
                            'Month_Date', 'Sec_Vol_Actuals_Rum_Month', 'Sec_Vol_Apo_Plan_Rum_Month',
                            'Sec_vol_actuals_rum_till_date', 'Prediction', 'prediction_M1',
                            # 'prediction_M2', 
                            'prediction_M3', 
                            'delete_flag',
                            'parent_material1_code', 'brand', 'portfolio', 'class', 'index_rate',
                            'Channel', 'Sub Channel', 'ASM Area Name ', 'Region', 'depot_name',
                            'logical', 'till_date_to_pred', 'pred_to_plan', 'till_date_to_plan',
                            'new_pred', 'plan_value', 'till_date_value', 'pred_m1_value',
                            # 'pred_m2_value', 
                            'pred_m3_value', 
                            'pred_value', 'new_pred_value',
                            'Sec_Vol_Actuals_Rum_Month_value'
                            ]

                
  

            output_rules = output_rules[column_order]
            output_rules.to_excel(f"outputs/results/M1_M3_train_till{formatted_date} - For Analysis.xlsx", index=False)
            
            

