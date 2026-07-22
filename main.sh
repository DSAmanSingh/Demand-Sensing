#!/bin/bash
env_path=forecast_engine_env
pipeline_mode=prod
echo "$pipeline_mode"
echo "$PWD"
if [ -d "$env_path" ]; then
  source "$env_path"/bin/activate
  echo "$env_path exist."
else

    if [ "$pipeline_mode" == dev ]; then
      python3.8 -m venv "$env_path"
    fi
    if [ "$pipeline_mode" == prod ]; then
      python3 -m venv "$env_path"
    fi

    source "$env_path"/bin/activate

    pip3 install pip --upgrade

    if [ "$pipeline_mode" == dev ]; then
      pip3 install -r requirements.txt  --no-cache-dir
    fi
    if [ "$pipeline_mode" == prod ]; then
      pip3 install -r requirements_prod.txt  --no-cache-dir
    fi
    echo "$env_path created."
fi

py3clean .
if [ "$pipeline_mode" == dev ]; then
  python3.8 main.py
fi
if [ "$pipeline_mode" == prod ]; then
  python3 main.py
fi
py3clean .

dev:

source /data/anuj/DS_GT_git_final/backup_code/demand_sensing-mil-sc/env_forecast_engine/bin/activate
