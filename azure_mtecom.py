import json
import os # acsascdasdasdcascsc
# from azure.identity import InteractiveBrowserCredential
# from azure.ai.ml import MLClient
import azureml.core
from azureml.core import Workspace, Environment, Experiment, ComputeTarget, ScriptRunConfig
from azureml.pipeline.core import Pipeline, StepSequence
from azureml.pipeline.steps import PythonScriptStep
from azureml.core.runconfig import RunConfiguration
from configs import config
from datetime import datetime, timedelta


import azureml._restclient.snapshots_client
azureml._restclient.snapshots_client.SNAPSHOT_MAX_SIZE_BYTES = 10000000000

experiment_name = 'DS_Demand_Sensing_MTEcom'

# Get the current date and time
now = datetime.now()

# Format the time as HH:MM AM/PM
time_str = now.strftime("%I:%M %p").lower()  # Convert to lowercase for AM/PM

# Get the day of the month
day_of_month = now.day

# Determine the month format based on the day of the month
if day_of_month <= 7:
    month_format = now.strftime("%b") + "_07"
elif day_of_month <= 20:
    month_format = now.strftime("%b") + "_12"
else:
    month_format = now.strftime("%b") + "_21"


def get_previous_month_end_date():
      # Get the current date
      current_date = datetime.now()
      
      # Calculate the first day of the current month
      first_day_of_current_month = current_date.replace(day=1)
      
      # The last day of the previous month is the day before the first day of the current month
      last_day_of_previous_month = first_day_of_current_month - timedelta(days=1)
      
      # Convert the last day of the previous month to string format and put it in a list
      return [last_day_of_previous_month.strftime("%Y-%m-%d")]

if config.LIVE_RUN:
    experiment_display_name = f"MTEcom_Live Run Train_Till:{get_previous_month_end_date()[0]} Batches:{config.BATCHES} Day:{config.DAY} Time:{time_str} Test_Batch: {config.AZURE_BATCH_TEST} Data Prep:{config.DATA_PREPARATION} Fill_Rate:{config.FILL_RATE} Fetc_Merg_FEngg:{config.DATA_FETCH_MERGE_ENGG} SL_Query_Plan:{config.SL_QUERRY}"
else:
    experiment_display_name = f"MTEcom_BackTest Run Train_Till:{config.BACKTEST_TRAIN_TILL_LIST[0]} Batches:{config.BATCHES} Day:{config.DAY} Time:{time_str} Test_Batch: {config.AZURE_BATCH_TEST} Data Prep:{config.DATA_PREPARATION} Fill_Rate:{config.FILL_RATE} Fetc_Merg_FEngg:{config.DATA_FETCH_MERGE_ENGG} SL_Query_Plan:{config.SL_QUERRY}"

# Print the result
print(experiment_display_name)

def run_azure_ml_pipeline():

    
    
    
    ## ---------------------Step 1: Azure credentials and client configuration--------------------##
    
    # credential = InteractiveBrowserCredential()
    # credential.get_token("https://management.azure.com/.default")
    # client_config = {
    #     "subscription_id": "270822f0-6211-4d3c-9d40-e2bc2a0fa3f0",
    #     "resource_group": "MILAZRSGOPENAI",
    #     "workspace_name": "Pranay-TestV3"
    # }
    

    ##-------------------- Step 2: Save and load client configuration from file-------------------##
    
    # config_path = "../.azureml/config.json"
    # os.makedirs(os.path.dirname(config_path), exist_ok=True)
    # with open(config_path, "w") as fo:
    #     fo.write(json.dumps(client_config))

    # ml_client = MLClient.from_config(credential=credential, path=config_path)
    # print(ml_client)


    ##------------------------------- Step 3: Workspace setup-----------------------------------##
    ws = Workspace.get(name="Pranay-TestV3",
                       subscription_id="270822f0-6211-4d3c-9d40-e2bc2a0fa3f0",
                       resource_group="MILAZRSGOPENAI")
    

    ##-------------------------------- Step 4: Experiment setup----------------------------------##
    
    exp = Experiment(workspace=ws, name=experiment_name)
  

    ##-------------------------------- Step 5: Compute target setup------------------------------##
    # if config.AZURE_TCL:
    #     amlarc_compute = ws.compute_targets["az-tcl-cluster"]
    # else:
        # amlarc_compute = ws.compute_targets["az-prod-cluster"]
    # amlarc_compute_dev = ws.compute_targets["az-dev-cluster"]

    amlarc_compute = ws.compute_targets["az-tcl-cluster"]

    ##------------------------------ Step 6: Azure ML environment setup--------------------------##
    azure_ml_environment = Environment.get(ws, name='MIL_Demand_Sensing')
    
    

    ##------------------------------- Step 7: Run configuration setup------------------------------##
    run_config = RunConfiguration()
    run_config.environment = azure_ml_environment


    ##------------------------------ Step 8: Pipeline steps configuration----------------------------##
    # for 
    
    # step0 =   PythonScriptStep(name="data_preparation",
    #                         script_name="data_preparation.py",
    #                          arguments=[
    #                                 ],
    #                         compute_target=amlarc_compute,
    #                         source_directory='./',
    #                         allow_reuse = False,
    #                         runconfig=run_config)
    # step0.display_name = "data_preparation" 


    # step1 = PythonScriptStep(name="training_batch_1",
    #                         script_name=r"main.py", 
    #                         arguments=["--batch", 1,
    #                                     ],
    #                         compute_target=amlarc_compute, 
    #                         source_directory=r'./',
    #                         allow_reuse = False,
    #                         runconfig=run_config )
    # step1.display_name = "training_batch_1"

    # step2 = PythonScriptStep(name="training_batch_2",
    #                         script_name=r"main.py", 
    #                         arguments=["--batch", 2,
    #                                     ],
    #                         compute_target=amlarc_compute, 
    #                         source_directory=r'./',
    #                         allow_reuse = False,
    #                         runconfig=run_config )
    
    # step2.display_name = "training_batch_2"
    # step2.tags = {"display_name": "training_batch_2"}

    # step3 = PythonScriptStep(name="training_batch_3",
    #                         script_name=r"main.py", 
    #                         arguments=["--batch", 3,
    #                                     ],
    #                         compute_target=amlarc_compute, 
    #                         source_directory=r'./',
    #                         allow_reuse = False,
    #                         runconfig=run_config )

    # step3.display_name = "training_batch_3"
    # step3.tags = {"display_name": "training_batch_3"}

    # step4 = PythonScriptStep(name="training_batch_4",
    #                         script_name=r"main.py", 
    #                         arguments=["--batch", 4,
    #                                     ],
    #                         compute_target=amlarc_compute, 
    #                         source_directory=r'./',
    #                         allow_reuse = False,
    #                         runconfig=run_config )
    
    # step4.display_name = "training_batch_4"
    # step4.tags = {"display_name": "training_batch_4"}



    # step5 = PythonScriptStep(name="results-post-processing",
    #                         script_name=r"combine.py", 
                      
    #                         compute_target=amlarc_compute, 
    #                         source_directory=r'./',
    #                         allow_reuse = False,
    #                         runconfig=run_config )
    
    # step5.display_name = "results-post-processing"
    # step5.tags = {"display_name": "results-post-processing"}

    # all_steps = StepSequence([step0, [step1,step2,step3,step4],step5])

    # all_steps = StepSequence([step6])


    # all_steps = StepSequence([[step1,step2,step3,step4,step5],step6])
 

    # Step 0: Data Preparation
    step0 = PythonScriptStep(
        name="data_preparation",
        script_name="data_preparation.py",
        arguments=[],
        compute_target=amlarc_compute,
        source_directory='./',
        allow_reuse=False,
        runconfig=run_config
    )
    step0.display_name = "data_preparation"

    # Create batch training steps dynamically
    batch_steps = []
    for batch_num in range(1, config.BATCHES + 1):  # Use config.BATCHES
        step = PythonScriptStep(
            name=f"training_batch_{batch_num}",
            script_name="main.py",
            arguments=["--batch", batch_num],
            compute_target=amlarc_compute,
            source_directory='./',
            allow_reuse=False,
            runconfig=run_config
        )
        step.display_name = f"training_batch_{batch_num}"
        step.tags = {"display_name": f"training_batch_{batch_num}"}
        batch_steps.append(step)

    # Step N+1: Combine/Results Post-Processing
    step_post_processing = PythonScriptStep(
        name="results-post-processing",
        script_name="combine.py",
        compute_target=amlarc_compute,
        source_directory='./',
        allow_reuse=False,
        runconfig=run_config
    )
    step_post_processing.display_name = "results-post-processing"
    step_post_processing.tags = {"display_name": "results-post-processing"}

    # Define the pipeline step sequence
    # Dynamically adjust the StepSequence structure based on the number of batches
    print(batch_steps)
    print(step_post_processing)
    all_steps = StepSequence([step0, batch_steps, step_post_processing])

    ##-----------------------------Step 10: Create and validate the pipeline----------------------##
    pipeline1 = Pipeline(workspace=ws, steps=all_steps)
    pipeline1.validate()


    ##--------------------------Step 11: Submit the pipeline to the experiment-------------------------##
    # pipeline_run2 = Experiment(ws, 'DS_Demand_Sensing_MTEcom').submit(pipeline1)
    run = exp.submit(pipeline1, wait_for_completion=True)
    run.display_name = experiment_display_name
    
    print(f"{experiment_display_name}  Pipeline submitted successfully!")
   


# Call the function to run the pipeline
if __name__ == "__main__":
    run_azure_ml_pipeline()
