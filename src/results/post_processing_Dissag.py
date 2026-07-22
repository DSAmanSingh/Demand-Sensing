from ..helper import pd, np, datetime, timedelta, relativedelta, tqdm, os
from ..data import MaterialMaster
from configs import config
class PostDataProcessor:
    def __init__(self, date_list):
        self.date_list = date_list
        self.today_date = datetime.now()  # Define today_date attribute here

        # Define constants
        self.plan_factor = 1.10
        self.deviation_threshold = 0.1  # 20% deviation threshold


    
    def convert_date_format(self, date):
        # Convert date from 'YYYY-MM-DD' to '31_Jul_2023' format
        date_obj = datetime.strptime(date, "%Y-%m-%d")  # Use a different variable name
        return date_obj.strftime("%d_%b_%Y")
    
    def disagg_calculate_ratio(self,df):
        condition = (df['Month_Flag'] == 1)

        df_filtered = df[condition].groupby(['Month_Date', 'Asm_Area_Code', 'parent_material1_code', 'train_till'])['Prediction'].sum().reset_index()
        df_merged = pd.merge(df, df_filtered, on=['Month_Date','Asm_Area_Code', 'parent_material1_code', 'train_till'], suffixes=('', '_sum'), how='left')

        df['current_asm_psku_pred_contri'] = df['Prediction'] / df_merged['Prediction_sum'].where(df_merged['Prediction_sum'] != 0, 0)

        return df
    
    def filter_date(self,row):
        '''
            if the month is date is less than train till it will be 0 else 1
        
        '''
        if row['Month_Date'] <= row['train_till']:
            return 0
        else:
            return 1 
    
    def disaggregation(self,asm_depo_psku,asm_psku):

        asm_psku['key_asm_psku'] = asm_psku['Asm_Area_Code'].astype(str)+asm_psku['parent_material1_code'].astype(str) + asm_psku['Month_Date'].astype(str) + asm_psku['train_till'].astype(str)
        asm_depo_psku['key_asm_psku'] = asm_depo_psku['Asm_Area_Code'].astype(str)+asm_depo_psku['parent_material1_code'].astype(str) + asm_depo_psku['Month_Date'].astype(str) + asm_depo_psku['train_till'].astype(str)
 

        # Drop rows where 'key_psku' is 'nanNaTNaT'
        asm_psku = asm_psku[asm_psku['key_asm_psku'] != 'nanNaTNaT']
        asm_depo_psku = asm_depo_psku[asm_depo_psku['key_asm_psku'] != 'nanNaTNaT']

        asm_psku['ASM_PSKU_Pred'] = asm_psku['Prediction']

        colums = ['key_asm_psku','ASM_PSKU_Pred' ]
        df_asm_depo_psku_disagg = pd.merge(asm_depo_psku, asm_psku[colums], how= 'left', on='key_asm_psku')


        # Apply the custom function row-wise and create a new column 'current_psku_BP_pred_contri'
        df_asm_depo_psku_disagg = self.disagg_calculate_ratio(df_asm_depo_psku_disagg)
       
        df_asm_depo_psku_disagg['ASM_PSKU_contri'] = df_asm_depo_psku_disagg['current_asm_psku_pred_contri']*df_asm_depo_psku_disagg['ASM_PSKU_Pred']
        df_asm_depo_psku_disagg['new_asm_psku_pred'] = (df_asm_depo_psku_disagg['ASM_PSKU_contri'] + df_asm_depo_psku_disagg['Prediction']) / 2

        

        return df_asm_depo_psku_disagg


    def asm_level(self,formatted_date,last_day_of_next_month, model_output = None):
            asm_portfolio_file_path = f"outputs/asm_psku/train_till_{formatted_date}_portfolio_level/trend_file_train_till_{formatted_date}.parquet.gzip"
            asm_psku_file_path = f"outputs/asm_psku/train_till_{formatted_date}_psku_level/trend_file_train_till_{formatted_date}.parquet.gzip"

            try:
 
                asm_portfolio_output = pd.read_parquet(asm_portfolio_file_path)
                asm_psku_output = pd.read_parquet(asm_psku_file_path)
                
             
                # psku_output.drop(['pred_rfx_sku', 'train_sku_y'], axis=1, inplace=True)
                print(f'Completed Reading File:{asm_portfolio_file_path}')
                print(f'Completed Reading File:{asm_psku_file_path}')
                
                print('Portfolio Trend File Shape:', asm_portfolio_output.shape)
                print('PSKU Trend File Shape:', asm_psku_output.shape)
            except FileNotFoundError:
                print(f"Data file for date {formatted_date} not found.")
                
   
            
            asm_portfolio_output['Key_M'] = asm_portfolio_output["train_sku"].astype("str")+ asm_portfolio_output["date"].astype("str")

            asm_psku_output['Key_M'] = asm_psku_output["train_sku_x"].astype("str") + asm_psku_output["date"].astype("str")
            columns = [ 'pred_rf', 'pred_rfx', 'train_sku', 'Key_M']
            df_merge = pd.merge(asm_psku_output,asm_portfolio_output[columns], on = 'Key_M' , how= 'left')
            df_merge =df_merge.dropna()
            
            
            column_list = ['train_sku', 'date', 'pred_rf', 'pred_rfx', 'pred_rfx_sku',
                'Sec_Vol_Actuals_Rum_Month_sum', 'Sec_Vol_Apo_Plan_Rum_Month_sum',
                'month', 'lag1', 'lag2', 'lag3', 'lag4', 'lag6', 'lag12',
                'CO_applicable_sum', '10_kl_invoice_sum', 'portfolio_name_first',
                'year', 
                'rum_sum',
                'data_quality', 'sku', 'asm', 
                # 'depot',
                'covid_flag', 'post_covid_flag', 'train_till']


            asm_output = df_merge[column_list]
            asm_output = asm_output[asm_output['date'] == last_day_of_next_month]
            asm_output['delete_flag'] = np.where(asm_output['Sec_Vol_Apo_Plan_Rum_Month_sum'] == 0, 1, 0)
            # port_map = pd.read_excel("data/processed/Brand_Index_Portfolio_mapping.xlsx", sheet_name="Sheet1")
            
            material_master_obj = MaterialMaster()
        
            asm_port_map =material_master_obj.snowflake_material_master_download()
            # Rename the column
            asm_port_map.rename(columns={'parent_material_code': 'parent_material1_code'}, inplace=True)

            asm_port_map['parent_material1_code'] = asm_port_map['parent_material1_code'].astype(int)
            # Reorder the columns
            cols = asm_port_map.columns.tolist()
            cols = ['parent_material1_code'] + [col for col in cols if col != 'parent_material1_code']
            asm_port_map = asm_port_map[cols]
            print(asm_port_map.shape)

            
            # Split the 'train_sku' column and create new columns
            asm_output[['Parent_Material1_Code', 'ASM_Area_Code']] = asm_output['train_sku'].str.split('_', expand=True)

         #Renaming the columns 
            asm_output.rename(columns={ "ASM_Area_Code":"Asm_Area_Code",
                                "rum_sum": "Sec_vol_actuals_rum_till_date",
                                "Sec_Vol_Actuals_Rum_Month_sum": "Sec_Vol_Actuals_Rum_Month",
                                "Sec_Vol_Apo_Plan_Rum_Month_sum": "Sec_Vol_Apo_Plan_Rum_Month",
                                "pred_rf": "prediction_M1",
                                "pred_rfx": "prediction_M2",
                                "pred_rfx_sku": "prediction_M3",
                                "date":'Month_Date',
                                # "depot" : "Depot"
                                }, inplace=True)

            if model_output == "ONLY_M3_MODEL":
                asm_output = self.apply_m3_only_model(asm_output, asm=True)
            elif model_output == "DEVITAION_M3_MODEL":
                asm_output = self.apply_deviation_m3_model(asm_output, asm=True)
            else:
                asm_output = self.apply_all_models(asm_output, asm=True)
                
                
            asm_output.rename(columns={'Parent_Material1_Code': 'parent_material1_code'}, inplace=True)
            
            asm_output['parent_material1_code'] = asm_output['parent_material1_code'].astype(int)
            
            # Remove duplicate rows based on 'parent_material1_code'
            asm_port_map_unique = asm_port_map.drop_duplicates(subset='parent_material1_code')

            # Check the shape of the DataFrame after removing duplicates
            print("Shape of asm_port_map after removing duplicates:", asm_port_map_unique.shape)


            print("Shape Before PSKU, Portfolio, Brand, Index Rate Mapping:", asm_output.shape)
            asm_output_rules_psku_index_portfolio = pd.merge(asm_output, asm_port_map_unique, on="parent_material1_code", how="left")
            
            print("Shape After PSKU, Portfolio, Brand, Index Rate Mapping:", asm_output_rules_psku_index_portfolio.shape)
            
            asm_area_map = pd.read_excel('data/processed/ASM_code_ChannelSubChannel_AreaName.xlsx')
            asm_output_rules_asm_area = pd.merge(asm_output_rules_psku_index_portfolio, asm_area_map, on="Asm_Area_Code", how="left")

            asm_output_rules_asm_area['Month_Flag'] = asm_output_rules_asm_area.apply(self.filter_date, axis=1)


            return asm_output_rules_asm_area


    def calculate_max_and_avg(self,output, models):
        """Calculate max and average predictions from valid models."""
        output['max_pred'] = output[models].max(axis=1, skipna=True)
        output['avg_pred'] = output[models].mean(axis=1, skipna=True)
        output['avg_pred'].replace(np.nan, np.nan, inplace=True)
        return output

    def apply_final_prediction_logic(self,output, plan_factor):
        """Apply the final prediction logic based on max_pred and avg_pred."""
        output['Prediction'] = output.apply(
            lambda row: row['avg_pred'] if row['max_pred'] > row['Sec_Vol_Apo_Plan_Rum_Month'] * self.plan_factor 
            else row['max_pred'], axis=1)
        return output


    def apply_m3_only_model(self,output, asm=None):
        """Apply the logic when ONLY_M3_MODEL is set."""
        output = self.calculate_max_and_avg(output, ['prediction_M3'])
        output = self.apply_final_prediction_logic(output, self.plan_factor)
        if asm:
            columns_to_keep = ["train_sku", "Asm_Area_Code", "Parent_Material1_Code",
                            "Month_Date", "Sec_Vol_Actuals_Rum_Month", "Sec_Vol_Apo_Plan_Rum_Month", 
                            "Sec_vol_actuals_rum_till_date", "Prediction", "prediction_M1", 
                            "prediction_M2", "prediction_M3", "delete_flag",'train_till']
        else:
            columns_to_keep = ["train_sku", "Asm_Area_Code", "Depot", "Parent_Material1_Code",
                "Month_Date", "Sec_Vol_Actuals_Rum_Month", "Sec_Vol_Apo_Plan_Rum_Month", 
                "Sec_vol_actuals_rum_till_date", "Prediction", "prediction_M1", 
                "prediction_M2", "prediction_M3", "delete_flag",'train_till']
        return output[columns_to_keep]

    
    def apply_deviation_m3_model(self,output, asm=None):
        """Apply the logic when DEVITAION_M3_MODEL is set."""
        # Calculate deviations from M3 for M1 and M2
        output['m1_deviation'] = np.abs(output['prediction_M1'] - output['prediction_M3']) / output['prediction_M3']
        output['m2_deviation'] = np.abs(output['prediction_M2'] - output['prediction_M3']) / output['prediction_M3']

        # Check if M1 and M2 are within acceptable deviation limits
        output['m1_valid'] = output['m1_deviation'] <= self.deviation_threshold
        output['m2_valid'] = output['m2_deviation'] <= self.deviation_threshold

        # Adjust predictions based on validity of M1 and M2
        output['valid_predictions'] = output.apply(lambda row: [row['prediction_M3']] +
                                                ([row['prediction_M1']] if row['m1_valid'] else []) +
                                                ([row['prediction_M2']] if row['m2_valid'] else []), axis=1)

        # Calculate max and average only from valid predictions
        output['max_pred'] = output['valid_predictions'].apply(lambda preds: max(preds))
        output['avg_pred'] = output['valid_predictions'].apply(lambda preds: np.mean(preds))
        output['avg_pred'].replace(np.nan, np.nan, inplace=True)

        # Apply final prediction logic
        output = self.apply_final_prediction_logic(output, self.plan_factor)
        if asm:
            columns_to_keep = ["train_sku", "Asm_Area_Code", "Parent_Material1_Code",
                            "Month_Date", "Sec_Vol_Actuals_Rum_Month", "Sec_Vol_Apo_Plan_Rum_Month", 
                            "Sec_vol_actuals_rum_till_date", "Prediction", "prediction_M1", 
                            "prediction_M2", "prediction_M3", "delete_flag",'train_till']
        else:
            columns_to_keep = ["train_sku", "Asm_Area_Code", "Depot", "Parent_Material1_Code",
                "Month_Date", "Sec_Vol_Actuals_Rum_Month", "Sec_Vol_Apo_Plan_Rum_Month", 
                "Sec_vol_actuals_rum_till_date", "Prediction", "prediction_M1", 
                "prediction_M2", "prediction_M3", "delete_flag",'train_till']
        return output[columns_to_keep]

    def apply_all_models(self,output, asm=None):
        """Apply the logic when all models (M1, M2, M3) are considered."""
        output = self.calculate_max_and_avg(output, ['prediction_M1', 'prediction_M2', 'prediction_M3'])
        output = self.apply_final_prediction_logic(output, self.plan_factor)

        if asm:
            columns_to_keep = ["train_sku", "Asm_Area_Code", "Parent_Material1_Code",
                            "Month_Date", "Sec_Vol_Actuals_Rum_Month", "Sec_Vol_Apo_Plan_Rum_Month", 
                            "Sec_vol_actuals_rum_till_date", "Prediction", "prediction_M1", 
                            "prediction_M2", "prediction_M3", "delete_flag",'train_till']
        else:
            columns_to_keep = ["train_sku", "Asm_Area_Code", "Depot", "Parent_Material1_Code",
                "Month_Date", "Sec_Vol_Actuals_Rum_Month", "Sec_Vol_Apo_Plan_Rum_Month", 
                "Sec_vol_actuals_rum_till_date", "Prediction", "prediction_M1", 
                "prediction_M2", "prediction_M3", "delete_flag",'train_till']
        return output[columns_to_keep]
    


        
    def process_data(self, model_output = None, final_combine =None):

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

            portfolio_file_path = f"outputs/results/train_till_{formatted_date}_portfolio_level/trend_file_train_till_{formatted_date}.parquet.gzip"
            psku_file_path = f"outputs/results/train_till_{formatted_date}_psku_level/trend_file_train_till_{formatted_date}.parquet.gzip"
     
# /home/admanjuc/Demand Sensing/MTEcom_Legacy/demand_sensing-mil-sc/outputs/results/train_till_30_Sep_2023_portfolio_level/trend_file_train_till_30_Sep_2023.xlsx
            try:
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




            # Main logic
            if model_output == "ONLY_M3_MODEL":
                output = self.apply_m3_only_model(output)
            elif model_output == "DEVITAION_M3_MODEL":
                output = self.apply_deviation_m3_model(output)
            else:
                output = self.apply_all_models(output)
            
            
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
            
            asm_depo_psku = output_rules.copy()

            asm_depo_psku['Month_Flag'] = asm_depo_psku.apply(self.filter_date, axis=1)
            ## ASM PSKU Dissagregation
            asm_psku= self.asm_level(formatted_date,last_day_of_next_month, model_output =model_output )

            df = self.disaggregation(asm_depo_psku,asm_psku)

            df.rename(columns={'Prediction':'asm_depo_psku_pred'}, inplace=True)

            df.rename(columns={'new_asm_psku_pred':'Prediction'}, inplace=True)

            output_rules = df.copy()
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
            
            
 

            
            cu_day = config.DAY
         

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

            if model_output == "ONLY_M3_MODEL":
                output_rules['pred_m3_value'] = output_rules['prediction_M3'] * output_rules['index_rate']
            
            else:
                output_rules['pred_m1_value'] = output_rules['prediction_M1'] * output_rules['index_rate']
                output_rules['pred_m2_value'] = output_rules['prediction_M2'] * output_rules['index_rate']
                output_rules['pred_m3_value'] = output_rules['prediction_M3'] * output_rules['index_rate']


            output_rules['asm_depo_psku_pred_value'] = output_rules['asm_depo_psku_pred'] * output_rules['index_rate']
            output_rules['ASM_PSKU_Pred_value'] = output_rules['ASM_PSKU_Pred'] * output_rules['index_rate']
            output_rules['ASM_PSKU_contri_value'] = output_rules['ASM_PSKU_contri'] * output_rules['index_rate']

            output_rules['plan_value'] = output_rules['Sec_Vol_Apo_Plan_Rum_Month'] * output_rules['index_rate']
            output_rules['till_date_value'] = output_rules['Sec_vol_actuals_rum_till_date'] * output_rules['index_rate']
            output_rules['pred_value'] = output_rules['Prediction'] * output_rules['index_rate']
            output_rules['new_pred_value'] = output_rules['new_pred'] * output_rules['index_rate']
            output_rules['Sec_Vol_Actuals_Rum_Month_value'] = output_rules['Sec_Vol_Actuals_Rum_Month'] * output_rules['index_rate']



            # Calculating values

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

            # Define the common columns for both scenarios
            common_columns = [
                'train_sku', 'Channel', 'Sub Channel', 'Asm_Area_Code', 'Depot', 'parent_material1_code',
                'Month_Date', 'Sec_Vol_Actuals_Rum_Month', 'Sec_Vol_Apo_Plan_Rum_Month',
                'Sec_vol_actuals_rum_till_date', 'Prediction', 'prediction_M3', 'delete_flag',
                'brand', 'portfolio', 'index_rate', 'ASM Area Name ', 'Region', 'depot_name',
                'logical', 'till_date_to_pred', 'pred_to_plan', 'till_date_to_plan',
                'new_pred', 'plan_value', 'till_date_value', 'pred_m3_value','asm_depo_psku_pred_value', 
                'ASM_PSKU_Pred_value','ASM_PSKU_contri_value','pred_value',
                'new_pred_value', 'Sec_Vol_Actuals_Rum_Month_value'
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

            if  model_output == "ONLY_M3_MODEL":
                print(f'Saving : train_till{formatted_date} - M3 For Analysis.xlsx ')
                output_rules.to_excel(f"outputs/results/train_till{formatted_date} - M3 For Analysis.xlsx", index=False)

            elif  model_output == "DEVITAION_M3_MODEL":
                print(f'Saving : train_till{formatted_date} - Deviation Models  For Analysis.xlsx ')
                output_rules.to_excel(f"outputs/results/train_till{formatted_date} - Deviation Models For Analysis.xlsx", index=False)
            else:
                print(f'Saving : train_till{formatted_date} - For Analysis.xlsx ')
                output_rules.to_excel(f"outputs/results/train_till{formatted_date} - For Analysis.xlsx", index=False)
            

            #combine all results
            if final_combine:
                self.combine_files(formatted_date)


    def combine_files(self,formatted_date):

        # Define the file paths
        file_paths = [
            (f"outputs/results/train_till{formatted_date} - M3 For Analysis.xlsx", "ONLY_M3_MODEL"),
            (f"outputs/results/train_till{formatted_date} - Deviation Models For Analysis.xlsx", "DEVITAION_M3_MODEL"),
            (f"outputs/results/train_till{formatted_date} - For Analysis.xlsx", "All 3 models")
        ]
        
        # Initialize an empty list to hold the dataframes
        dfs = []
        
        # Loop through each file, read the data, and add the 'post_processing' column
        for file_path, model_type in file_paths:
            if os.path.exists(file_path):
                df = pd.read_excel(file_path)
                df['post_processing'] = model_type
                dfs.append(df)
            else:
                print(f"File not found: {file_path}")

        # Concatenate all dataframes
        if dfs:
            combined_df = pd.concat(dfs, ignore_index=True)
            
            # Save the combined dataframe to a new file
            output_file = f"outputs/results/train_till{formatted_date} - Combined Models For Analysis.xlsx"
            combined_df.to_excel(output_file, index=False)
            print(f'Saving : {output_file}')
        else:
            print("No files found to combine.")

            
    

