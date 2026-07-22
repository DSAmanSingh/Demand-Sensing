"""
Author: Aishwarya Verma
Version: 0.0.2
Description: This file is the main file to run the forecast engine pipeline
"""

# file to run the project
from src import pd, GetInputTemplateDataClass, GetSalesDataClass, OutlierTreatmentClass, \
  FeatureSelectionModuleClass,GetMlModelsResultsClass, GetProphetModelResultsClass, \
    GetCtsModelResultsClass, GetDLResultsClass, CreateSummary, Datafetch, Datamerge,\
    feature_enginnerring, DataProcessor, SLQuery, FillRate
import openpyxl as ox
from datetime import datetime, timedelta
import joblib
import threading
from multiprocessing import cpu_count
from configs import config
from colorama import Fore, Back, Style

if config.DAY <= 20:
    print(f"{Style.BRIGHT}{Fore.BLUE}{Back.RED}{'<'*50} Input template 7th and 11th {'<'*50}{Style.RESET_ALL}")
    input_template_location = r'input/Inputs_Template 7th and 11th.xlsx'
else:
    print(f"{Style.BRIGHT}{Fore.BLUE}{Back.RED}{'<'*50} Input template 21st {'<'*50}{Style.RESET_ALL}")
    input_template_location = r'input/Inputs_Template 21st.xlsx'



def main_run(day, month, year, level,  batch =None):
    """
    """
    input_template_data = pd.read_excel(input_template_location,
                          engine = 'openpyxl',sheet_name = None)
    #get input template data
    get_input_template_data_obj =  GetInputTemplateDataClass(input_template_data = input_template_data, level=level, batch=batch)
    get_input_template_data_obj.run()
    input_dict = get_input_template_data_obj.input_dict
    
    # delete the class using del keyword
    del get_input_template_data_obj



    #get sales data
    get_sales_data_obj = GetSalesDataClass(input_dict=input_dict, day= day, month = month, year= year, level=level)
    df = get_sales_data_obj.run()
    input_dict = get_sales_data_obj.input_dict
    del get_sales_data_obj
    
    #get basic feature selection done
    feature_selection_module_obj = FeatureSelectionModuleClass(input_dict=input_dict)
    df = feature_selection_module_obj.run_basic_feature_selection_process(df=df)


    #run ml pipeline
    ml_results_obj = GetMlModelsResultsClass(df=df, 
                                              input_dict=input_dict, 
                                            feature_selection_module_obj=feature_selection_module_obj)


    ml_results_obj.run()
    del ml_results_obj


    #create summary files
    cs = CreateSummary(input_dict=input_dict, level=level)
    cs.run()
    del df, input_dict


if __name__=='__main__':

    from azureml.core import Run
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument("--batch", type=int)
    args = parser.parse_args()
    if config.AZURE_BATCH_TEST:
       args.batch =  config.FILTER_BATCH_NUMBER

    print(args.batch)


    # Print the batch number
    print(f"Batch number: {args.batch}")
    
    # def get_previous_month_end_date():
    #   # Get the current date
    #   current_date = datetime.now()
      
    #   # Calculate the first day of the current month
    #   first_day_of_current_month = current_date.replace(day=1)
      
    #   # The last day of the previous month is the day before the first day of the current month
    #   last_day_of_previous_month = first_day_of_current_month - timedelta(days=1)
      
    #   # Convert the last day of the previous month to string format and put it in a list
    #   return [last_day_of_previous_month.strftime("%Y-%m-%d")]

    # if config.LIVE_RUN:
    #     train_till_list = get_previous_month_end_date()
    #     # train_till_list =  config.BACKTEST_TRAIN_TILL_LIST #Remove this before 7th jan
    # else:
    #     train_till_list =  config.BACKTEST_TRAIN_TILL_LIST

    train_till_list =  config.TRAIN_TILL_LIST

    print("Train till for  :",train_till_list)
    

############################################################## Run MTEcom SP ########################33
    if config.SP:
        train_till = '2024-04-12'
        dataprocess_obj = DataProcessor()
        forecast = dataprocess_obj.run(train_till)
##########################################################################################################################    


    start_time_ob = datetime.now()

    
    today_date = datetime.now().date()
    #day = datetime.datetime.now().day-1 
    day = config.DAY

    #month = datetime.datetime.now().month 
    month = config.MONTH

    #year = datetime.datetime.now().year
    year= config.YEAR



    def update_spreadsheet(updated_value, path=input_template_location, startcol=6, startrow=14, sheet_name="Model_Inputs"):
        wb = ox.load_workbook(path)
        ws = wb[sheet_name]
        print(ws.cell(row=startrow, column=startcol).value)

        if isinstance(updated_value, list):

            updated_value = ','.join(updated_value)

        ws.cell(row=startrow, column=startcol).value = updated_value
        wb.save(path)


    for train_till in train_till_list:
        update_spreadsheet(pd.to_datetime(train_till), path=input_template_location, startcol=6, startrow=13, sheet_name="Model_Inputs")

        if config.FORECASTING_ENGINE_ON:
            
            for recency in [None, 'rfx', 'rfx_sku']:
                if recency == None:
                    update_spreadsheet(None, path=input_template_location, startcol=4, startrow=9, sheet_name="Model_Inputs")
                    update_spreadsheet(0, path=input_template_location, startcol=6, startrow=9, sheet_name="Model_Inputs")
                    update_spreadsheet(["portfolio_name_first", "depot", "asm"], path=input_template_location, startcol=6, startrow=19, sheet_name="Model_Inputs")
                    update_spreadsheet(["RandomForest","RandomForest_EX"], path=input_template_location, startcol=4, startrow=2, sheet_name="Model_Inputs")
                
                elif recency == 'rfx':
                    update_spreadsheet('Exponential', path=input_template_location, startcol=6, startrow=9, sheet_name="Model_Inputs")
                    update_spreadsheet(1, path=input_template_location, startcol=6, startrow=9, sheet_name="Model_Inputs")
                    update_spreadsheet(["portfolio_name_first", "depot", "asm"], path=input_template_location, startcol=6, startrow=19, sheet_name="Model_Inputs")
                    update_spreadsheet(["RandomForest","RandomForest_EX"], path=input_template_location, startcol=4, startrow=2, sheet_name="Model_Inputs")
                    
                    start_time_port = datetime.now()
                    
                    if config.PORTFOLIO == True:
                        print("Running Portfolio Level Model")
                        main_run(day, month, year, 'portfolio',batch = args.batch)

                    else:
                        print( " Not Running Portfolio Level Run")
                    
                    end_time_port = datetime.now()
                    elapsed_time_port = end_time_port - start_time_port
                    elapsed_minutes_port = elapsed_time_port.total_seconds() / 60
                    log_message = f'{train_till} Porfolio level run completed in: {elapsed_minutes_port} minutes'

                    print(log_message)
                    # with open('outputs/execution_log.txt', 'a') as log_file:
                    #     log_file.write(log_message + '\n')  

                    
                elif recency == 'rfx_sku':
                    update_spreadsheet('Exponential', path=input_template_location, startcol=6, startrow=9, sheet_name="Model_Inputs")
                    update_spreadsheet("train_sku", path=input_template_location, startcol=6, startrow=19, sheet_name="Model_Inputs")
                    update_spreadsheet("RandomForest_EX_SKU", path=input_template_location, startcol=4, startrow=2, sheet_name="Model_Inputs")
                    
                    start_time_psku = datetime.now()
                    
        


                    if config.SKU == True:
                        print("Running SKU Level Model")
                        main_run(day, month, year, 'sku',batch = args.batch)
                    else:
                        print( " Not Running SKU Level Run")

                    
                    end_time_psku = datetime.now()
                    elapsed_time_psku = end_time_psku - start_time_psku
                    elapsed_minutes_psku = elapsed_time_psku.total_seconds() / 60
                    log_message = f'{train_till} PSKU level run completed in: {elapsed_minutes_psku} minutes'

                    print(log_message)
                    # with open('outputs/execution_log.txt', 'a') as log_file:
                    #     log_file.write(log_message + '\n')  

                    # del main_run

        # if config.DATA_POSTPROCESSING == True:
                
        #     print("Post Data Processing")
            
        #     PostDataProcessor_obj = PostDataProcessor(train_till_list)
        #     PostDataProcessor_obj.process_data(model_output= "DEVITAION_M3_MODEL")

        #     PostDataProcessor_obj.process_data(model_output= "ONLY_M3_MODEL")

        #     PostDataProcessor_obj.process_data()

        #     PostDataProcessor_obj.process_data(final_combine= True)

            
        #     del PostDataProcessor_obj

        run = Run.get_context()
        # Simulate training process
        print(f"Training on batch {args.batch}")
        # Log the run ID
        run_id = run.id
        if hasattr(run,"experiment"):
            
            parent_run = run.parent
            run.parent.log(f'training_batch_{args.batch}', run_id)
            # print(res1)
            parent_run.log("train_till", train_till)

        else:
            pass
        
        end_time = datetime.now()
        elapsed_time_ob = end_time - start_time_port
        elapsed_minutes_ob = elapsed_time_ob.total_seconds() / 60
        log_message = f'{train_till} run completed in: {elapsed_minutes_ob} minutes'

        print(log_message)
        # with open('outputs/execution_log.txt', 'a') as log_file:
        #     log_file.write(log_message + '\n')

