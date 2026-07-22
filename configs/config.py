########################### BAtches #############3
AZURE_TCL = False       #No Change, Keep it False
BATCHES = 5                 #No Change, Keep it 5
MIN_KEYS = 1000             #No Change, Keep it 1000
MAX_KEYS = 2000             #No Change, Keep it 2000

########################### Run SP / Data PReparation #############3


SP = False                            #No Change, Keep it False
DATA_PREPARATION = True           #True for Live Run, False for Backtesting <<<<<<<<<<<----1

AZURE_BATCH_TEST = False       #No Change, Keep it False
FILTER_BATCH_NUMBER = 3               #No Change, Keep it 3

FILL_RATE = True              #True for Live Run, False for Backtesting <<<<<<<<<<<<----2
DATA_FETCH_MERGE_ENGG =True        #True for Live Run, False for Backtesting <<<<<<<<<<<<----3
SL_QUERRY = True                   #True for Live Run, False for Backtesting <<<<<<<<<<<<----4

# BASE_DIRECTORY = "/data/anuj/MTEcom Legacy/demand_sensing-mil-sc/"

BASE_DIRECTORY = ""

################## Backtest #####################################

LIVE_RUN = True                   #True for Live Run, False for Backtesting <<<<<<<<<<<<----5
BACKTEST = False                 #False for Live Run, True for Backtesting <<<<<<<<<<<<----6(R)
COMBINE_MANNUAL =False                 #No Change, Keep it False
DS_DAILY = True                        #No Change, Keep it True 

######################### Date Input ###########################

import datetime
today = datetime.date.today()
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta


#MODE = 'Auto'

MODE = 'Mannual'

if MODE == 'Auto':
    today = datetime.date.today()
    # today = 15

    if today.day <= 7:
        chosen_day = 7
    elif today.day <= 20:
        chosen_day = 17    
    else:
        chosen_day = 21

    DAY = chosen_day
    MONTH = today.month
    YEAR = today.year

else:                   #For MODE = 'Mannual'

    DAY = 16
    MONTH = 7
    YEAR = 2026
# Calculate last day of the previous month
current_date = datetime.strptime(f'{YEAR}-{MONTH}-01', '%Y-%m-%d')
prev_month_last_date = (current_date - timedelta(days=1)).strftime('%Y-%m-%d')
 
# TRAIN_TILL_LIST
TRAIN_TILL_LIST = [prev_month_last_date]

day = today.day 
# day = 15
if day <= 15:
    chosen_day = today.replace(day=15).strftime('%Y-%m-%d')
elif day <= 21 :
    chosen_day = today.replace(day=21).strftime('%Y-%m-%d')
else:
    chosen_day = today.replace(day=23).strftime('%Y-%m-%d')


from datetime import datetime
FORECAST_DATE = chosen_day                       #ignore, only for GT UID
UID = f"TT:{FORECAST_DATE}_CT:{datetime.now().strftime('%Y-%m-%d_%H-%M')}"


####################################3Back Test ####################
BACKTEST_TRAIN_TILL_LIST = [

                            "2026-06-30"  #Backtest date, previous month end date
                            ]


######################## Run Level ##############################

FORECASTING_ENGINE_ON = True                            #No Change, Keep it True 
PORTFOLIO = True #portfolio_asm_depo level run          #No Change, Keep it True 
SKU = True #asm_depo_psku level run                     #No Change, Keep it True 


############################# Trnaformation ######################

MA_EMA_ROC = False      #No Change, Keep it False 

######################## Post Processing #########################

DATA_POSTPROCESSING = True      #No Change, Keep it True 
ONLY_M3_MODEL = True            #No Change, Keep it True 
DEVITAION_M3_MODEL = True       #No Change, Keep it True 

######################## ASM PSKU Dissagregation ##################

DISAGGREGATION = False          #No Change, Keep it False 

######################## PSKU Encoding ###########################

PORTFOLIO_PSKU_ENCODING =True           #No Change, Keep it True 

############### Random Forest Small Trees ########################

SMALL_TREES = True              #No Change, Keep it True 
SMALL_TREES_PLOTS =False        #No Change, Keep it False 
SMALL_TREES_PRINTS = False      #No Change, Keep it False 

######################## Shap Plots ##############################

SHAP_PLOTS = False              #No Change, Keep it False 
SHAP_PLOTS_EXCEL = False        #No Change, Keep it False 

###################################################################

if __name__ == "__main__":
    from colorama import Fore, Style
    from tabulate import tabulate

    def color_boolean(value):
        """Formats boolean values with color."""
        if isinstance(value, bool):
            return Fore.GREEN + "True" + Style.RESET_ALL if value else Fore.RED + "False" + Style.RESET_ALL
        return value  # Return unchanged if not a boolean

    config_data = [
        ["AZURE_TCL", color_boolean(AZURE_TCL)],
        ["BATCHES", BATCHES],
        ["MIN_KEYS", MIN_KEYS],
        ["MAX_KEYS", MAX_KEYS],
        ["SP", Fore.GREEN + "Enabled" + Style.RESET_ALL if SP else Fore.RED + "Disabled" + Style.RESET_ALL],
        ["DATA_PREPARATION", Fore.GREEN + "Enabled" + Style.RESET_ALL if DATA_PREPARATION else Fore.RED + "Disabled" + Style.RESET_ALL],
        ["AZURE_BATCH_TEST", Fore.GREEN + "Enabled" + Style.RESET_ALL if AZURE_BATCH_TEST else Fore.RED + "Disabled" + Style.RESET_ALL],
        ["FILTER_BATCH_NUMBER", FILTER_BATCH_NUMBER if AZURE_BATCH_TEST else "N/A"],
        ["FILL_RATE", FILL_RATE],
        ["DATA_FETCH_MERGE_ENGG", DATA_FETCH_MERGE_ENGG],
        ["SL_QUERRY", SL_QUERRY],
        ["BASE_DIRECTORY", BASE_DIRECTORY],
        ["LIVE_RUN", Fore.GREEN + "Enabled" + Style.RESET_ALL if LIVE_RUN else Fore.RED + "Disabled" + Style.RESET_ALL],
        ["BACKTEST", Fore.GREEN + "Enabled" + Style.RESET_ALL if BACKTEST else Fore.RED + "Disabled" + Style.RESET_ALL],
        ["COMBINE_MANNUAL", COMBINE_MANNUAL],
        ["DS_DAILY", DS_DAILY],
        ["DAY", DAY],
        ["MONTH", MONTH],
        ["YEAR", YEAR],
        ["FORECAST_DATE", FORECAST_DATE],
        ["TRAIN_TILL_LIST",  f"{Fore.YELLOW}{TRAIN_TILL_LIST}{Style.RESET_ALL}"],
        ["UID", UID],
        ["FORECASTING_ENGINE_ON", color_boolean(FORECASTING_ENGINE_ON)],
        ["PORTFOLIO", PORTFOLIO],
        ["SKU", SKU],
        ["MA_EMA_ROC", MA_EMA_ROC],
        ["DATA_POSTPROCESSING", color_boolean(DATA_POSTPROCESSING)],
        ["ONLY_M3_MODEL", color_boolean(ONLY_M3_MODEL)],
        ["DEVITAION_M3_MODEL", color_boolean(DEVITAION_M3_MODEL)],
        ["DISAGGREGATION", color_boolean(DISAGGREGATION)],
        ["PORTFOLIO_PSKU_ENCODING", color_boolean(PORTFOLIO_PSKU_ENCODING)],
        ["SMALL_TREES", color_boolean(SMALL_TREES)],
        ["SMALL_TREES_PLOTS", color_boolean(SMALL_TREES_PLOTS)],
        ["SMALL_TREES_PRINTS", color_boolean(SMALL_TREES_PRINTS)],
        ["SHAP_PLOTS", color_boolean(SHAP_PLOTS)],
        ["SHAP_PLOTS_EXCEL", color_boolean(SHAP_PLOTS_EXCEL)],
        ["BACKTEST_TRAIN_TILL_LIST", BACKTEST_TRAIN_TILL_LIST]
    ]

    # Print the table with fancy_grid format
    print(tabulate(config_data, headers=["Config Parameter", "Value"], tablefmt="fancy_grid"))
