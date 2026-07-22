"""
"""
try:
    from collections.abc import Iterable
except ImportError:
    from collections import Iterable
from azureml.core import (
    Run
)
import json
from src import PrepareFinalResults
from configs import config

from src import pd, datetime


if config.COMBINE_MANNUAL:

    #Normal:

    # batch_list ={'training_batch_1': 'e5613ebd-25e3-44a9-a200-b1259e68cf60', 'training_batch_2': ['60bfc3a9-cfb6-4c50-b7ad-a0f8fc0a55fc', 'b9ceba36-b3e6-4287-b005-f95c6665523e'], 'training_batch_3': ['ff908a40-c470-4f65-9463-2df93eae7637', '8d3dbd9e-ae24-4b4a-8783-05c2693547fe'], 'training_batch_4': ['7b6f31df-e735-443f-971e-ac9a418a2ae3', 'b8b66fa6-692b-463a-8a22-8e37676a4edb'], 'training_batch_5': ['62ca4224-f637-4511-a755-a08eca8c4b3e', '128b534c-435b-40f1-ab6d-0bbcd672acf7']}

    # train_till_date = '2024-12-31'
    # current_run_id = 'a5541dea-84d8-435b-a776-09932f7dcf1c'

    batch_list ={'training_batch_1': ['c24ca3fe-8a9e-4724-acb9-25445f4a96c2','f2f64523-20c6-4ec0-97cf-2999b74acb49','3bcaf847-c42a-49c8-9eb3-3d60d374cf5b', '5df0b04c-a300-45de-8159-6f6fda38b944', '0960f1ff-ea51-4252-bfeb-0aca33b43757']}

    train_till_date = '2025-03-31'
    current_run_id = 'f2f64523-20c6-4ec0-97cf-2999b74acb49'

else:

    run = Run.get_context()
    parent_run = run.parent
    # Collect parameter values from the parent run's metrics
    batch_list = {}
    for i in range(1, config.BATCHES + 1):  # Assuming you have 4 batches
        param_value = parent_run.get_metrics().get(f'training_batch_{i}')
        if param_value is not None:
            batch_list[f'training_batch_{i}'] = param_value

    train_till_date = list(set(parent_run.get_metrics().get('train_till')))[0]

    train_till_date = pd.to_datetime(train_till_date).strftime('%Y-%m-%d')
    train_till_date = pd.Timestamp(train_till_date)
    current_run_id = run.id

print('*' *100)
print("batch_list")
print(batch_list)

print('*' *100)

print("train_till_date")
print(train_till_date) 

print('*' *100)





pfr_object = PrepareFinalResults(
    batch_list = batch_list,
    train_till_date = train_till_date,
    current_run_id = current_run_id
)
pfr_object.run()