"""
"""
from ..helper import pd, os, BlobClient, np, BlobStorage
from ..helper import concatenate_pandas_dataframe
# from .post_processing import PostDataProcessor

from post_processing import PostDataProcessor
# from no_plan_post_processing import NoPlanPostDataProcessor
from configs import config

from colorama import Fore, Style
from tabulate import tabulate

class PrepareFinalResults(object):
    """
    """
    def __init__(self, batch_list, train_till_date, current_run_id):
        """
        """
        self.batch_list = batch_list
        self.train_till = pd.to_datetime(train_till_date)
        self.bs_object = BlobStorage(container_name="azureml")
        day = self.train_till.strftime('%d')
        month_name = self.train_till.strftime('%b')
        year = self.train_till.strftime('%Y')
        self.suffix = f"train_till_{day}_{month_name}_{year}"
        
        if os.path.exists(f"outputs/final_results/{self.suffix}/"):
            print(f'[DEBUG] Folder already exists: outputs/final_results/{self.suffix}/')
        else:
            os.makedirs(f"outputs/final_results/{self.suffix}/")
            print(f'[DEBUG] Folder created: outputs/final_results/{self.suffix}/')
        self.location_to_save = f"outputs/final_results/{self.suffix}"
        self.current_run_id = current_run_id
    
    # def loop_batch_list(self, folder, filename, is_suffix=None, loc = None):
    #         """
    #         """
    #         ## Jan 15 Anuj: Making changes in value from " for key, value in self.batch_list.items():"
    #         ## As we are running MTEcom and GT parallely, the MTEcom runs gets completed first and then GT
    #         ## Thus 'value' has ['MTEcom_ID','GT_ID'], that's why we are taking value[1] insted of just 'value' variable
    #         try:
    #             print(f"[DEBUG] Combining results for folder: {folder}, filename: {filename}, is_suffix: {is_suffix}")
    #             data = []
    #             for key, value in self.batch_list.items():
    #                 # print(f"[DEBUG]Value MTEcom + GT :  {len(value)}")
    #                 if config.DS_DAILY:
    #                     value = value
    #                     if len(value) == 2:
    #                         value = value[0]
    #                 else: 
    #                     value = value

    #                 batch = key.split("_")[-1]
    #                 print(f"[DEBUG] Processing batch: {batch}")
    #                 print(f"[DEBUG]Value MTEcom + GT :  {value}")
    #                 print(f"[DEBUG] Value of MT: {value}")

                    
    #                 sub_folder = self.bs_object.list_blobs_in_folder(f"ExperimentRun/dcid.{value}/outputs/")
    #                 location = f"ExperimentRun/dcid.{value}/outputs/"
    #                 print(f"[DEBUG] Azure Location : {location}")

    #                 print(f"[DEBUG] Sub-folder retrieved: {sub_folder}")
    #                 if len(sub_folder)==1:
    #                     if "retry" in sub_folder[0]:
    #                         print("Retrying")
    #                         actual_sub_folder = f"{sub_folder[0]}/results"
    #                         print("actual_sub_folder:", actual_sub_folder)
    #                     else:
    #                         actual_sub_folder = sub_folder[0]
    #                         print("actual_sub_folder:", actual_sub_folder)
    #                     if is_suffix:

    #                         file_location = f"ExperimentRun/dcid.{value}/outputs/{actual_sub_folder}/{self.suffix}/{batch}/{folder}/{filename}_{self.suffix}.csv"
    #                     else:
    #                         file_location = f"ExperimentRun/dcid.{value}/outputs/{actual_sub_folder}/{self.suffix}/{batch}/{folder}/{filename}.csv"

    #                     print("<"*100)
    #                     print("file_location:",file_location)
                        

    #                     # Debug statements with colorama
    #                     print(f"{Fore.CYAN}[DEBUG]{Style.RESET_ALL} File location constructed: {Fore.RED}{file_location}{Style.RESET_ALL}")
    #                     print(f"{Fore.CYAN}[DEBUG]{Style.RESET_ALL} train_till list: {Fore.RED}{self.train_till}{Style.RESET_ALL}")

                        
    #                     file_data = self.bs_object.read_file(
    #                         file=file_location,
    #                         _type="csv"
    #                     )
                        
    #                     print(f"{Fore.CYAN}[DEBUG]{Style.RESET_ALL} File data loaded for batch: {Fore.YELLOW}{batch}{Style.RESET_ALL}, shape: {Fore.GREEN}{file_data.shape}{Style.RESET_ALL}")
                
    #                     data.append(file_data)
                
    #             data_df = concatenate_pandas_dataframe(data_list=data)
    #             print(f"[DEBUG] Data concatenated, final shape: {data_df.shape}")
    #             return data_df
    #         except Exception as e:
    #             print(f"[ERROR] Error in preparation final results: {e}")

    def loop_batch_list(self, folder, filename, is_suffix=None, loc=None):
        """
        Process batch files and find the correct location based on the 'rum_sum' column.
        """
        try:
            print(f"[DEBUG] Combining results for folder: {folder}, filename: {filename}, is_suffix: {is_suffix}")
            data = []

            for key, value in self.batch_list.items():
                batch = key.split("_")[-1]
                print(f"[DEBUG] Processing batch: {batch}")

                # Ensure value is always a list for consistency
                value_list = value if isinstance(value, list) else [value]
                
                selected_value = None
                for val in value_list:
                    location = f"ExperimentRun/dcid.{val}/outputs/"
                    sub_folder = self.bs_object.list_blobs_in_folder(location)
                    print(f"[DEBUG] Checking location: {location}, Found sub-folders: {sub_folder}")

                    if len(sub_folder) == 1:
                        actual_sub_folder = f"{sub_folder[0]}/results" if "retry" in sub_folder[0] else sub_folder[0]
                        file_location = f"{location}{actual_sub_folder}/{self.suffix}/{batch}/{folder}/{filename}_{self.suffix}.csv"

                        print(f"[DEBUG] Trying file: {file_location}")
                        
                        # Attempt to read the file
                        try:
                            file_data = self.bs_object.read_file(file=file_location, _type="csv")
                            if 'rum_sum' in file_data.columns:
                                selected_value = val
                                print(f"[DEBUG] Found 'rum_sum' in batch: {batch}, using ID: {selected_value}")
                                break  # Stop checking once we find the correct ID
                        except Exception as e:
                            print(f"[WARNING] Could not read file at {file_location}. Error: {e}")

                if not selected_value:
                    print(f"[ERROR] No valid batch ID found for batch: {batch}")
                    continue

                # Construct final file path using the identified selected_value
                final_file_location = f"ExperimentRun/dcid.{selected_value}/outputs/{actual_sub_folder}/{self.suffix}/{batch}/{folder}/{filename}_{self.suffix}.csv"
                print(f"[DEBUG] Final file location: {final_file_location}")

                file_data = self.bs_object.read_file(file=final_file_location, _type="csv")
                print(f"[DEBUG] Loaded data shape: {file_data.shape}")

                data.append(file_data)

            data_df = concatenate_pandas_dataframe(data_list=data)
            print(f"[DEBUG] Data concatenated, final shape: {data_df.shape}")
            return data_df

        except Exception as e:
            print(f"[ERROR] Error in processing batch list: {e}")
    def psku_level_forecast(self):
        """
        """
        print("[DEBUG] Looping PSKU level forecast")
        psku_level_trend = self.loop_batch_list(
            folder="psku_level",
            filename="trend_file",
            is_suffix=True
        )
        psku_level_trend.to_csv(f"{self.location_to_save}/psku_level_final_trend.csv", index=False)
        print(f"[DEBUG] PSKU level trend saved at: {self.location_to_save}/psku_level_final_trend.csv")
        return psku_level_trend 
    
    def portfolio_level_forecast(self):
        """
        """
        print("[DEBUG] Looping Portfolio level forecast")
        portfolio_level_trend = self.loop_batch_list(
            folder="portfolio_level",
            filename="trend_file",
            is_suffix=True
        )
        portfolio_level_trend.to_csv(f"{self.location_to_save}/portfolio_level_final_trend.csv", index=False)
        print(f"[DEBUG] Portfolio level trend saved at: {self.location_to_save}/portfolio_level_final_trend.csv")
        return portfolio_level_trend

    def convert_date_cols_to_pd_time(self, df):
        """
        """
        df['month_date'] = pd.to_datetime(df['month_date'])
        df['train_till'] = pd.to_datetime(df['train_till'])
        print("[DEBUG] Date columns converted to pandas datetime")
        return df

    def run(self):
        """
        """
        print("[DEBUG] Preparing Final Results")
        psku_level_trend = self.psku_level_forecast()
        portfolio_level_trend = self.portfolio_level_forecast()

        train_till = [self.train_till.strftime('%Y-%m-%d')]
        print(f"[DEBUG] train_till: {train_till}, type: {type(train_till)}")

        print(f"[DEBUG] psku_level_trend type: {type(psku_level_trend)}, shape: {psku_level_trend.shape}")
        print(f"[DEBUG] portfolio_level_trend type: {type(portfolio_level_trend)}, shape: {portfolio_level_trend.shape}")


        data = [
                ["portfolio_level_trend", type(portfolio_level_trend).__name__, portfolio_level_trend.shape, len(portfolio_level_trend[portfolio_level_trend['date'] == portfolio_level_trend['date'].max()]['key_x'].unique())],
                ["psku_level_trend", type(psku_level_trend).__name__, psku_level_trend.shape, len(psku_level_trend[psku_level_trend['date'] == psku_level_trend['date'].max()]['key'].unique())],
                
                ]

        headers = [
            f"{Fore.CYAN}Variable Name{Style.RESET_ALL}",
            f"{Fore.CYAN}Type{Style.RESET_ALL}",
            f"{Fore.CYAN}Shape{Style.RESET_ALL}",
            f"{Fore.CYAN}Keys Counts{Style.RESET_ALL}",
        ]


        table = tabulate(data, headers=headers, tablefmt="fancy_grid")
        print(table)
        
        print("[DEBUG] Running PostDataProcessor")
        if config.DATA_POSTPROCESSING:
            print("[DEBUG] PostDataProcessor enabled")
            PostDataProcessor_obj = PostDataProcessor(train_till)
            # deviation_m3 = PostDataProcessor_obj.process_data(model_output="DEVITAION_M3_MODEL", portfolio_output=portfolio_level_trend, psku_output=psku_level_trend)
            m3 = PostDataProcessor_obj.process_data(model_output="ONLY_M3_MODEL", portfolio_output=portfolio_level_trend, psku_output=psku_level_trend)
            # all = PostDataProcessor_obj.process_data(portfolio_output=portfolio_level_trend, psku_output=psku_level_trend)
            # PostDataProcessor_obj.process_data(final_combine=True, portfolio_output=portfolio_level_trend, psku_output=psku_level_trend, all= all,
            #                                    m3= m3, deviation_m3= deviation_m3)
            del PostDataProcessor_obj
        else:
            print("[DEBUG] PostDataProcessor disabled")
