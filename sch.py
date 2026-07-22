import time
import subprocess
from datetime import datetime, timedelta
import schedule

def run_main_script():
    print("\nRunning main.py")  # Newline to avoid overwriting countdown output
    try:
        subprocess.run([
            "/data/anuj/DS_MTEcom_Devlopement/MTEcom Channel Separation/env_forecast_engine/bin/python",
            "/data/anuj/MTEcom Legacy/demand_sensing-mil-sc/main.py"
        ], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error occurred: {e}")

def job():
    """This function will only run once at the target time."""
    run_main_script()
    return schedule.CancelJob  # Stop the job after it runs once

# Set the target time
target_time = datetime(2024, 10, 21, 8, 40)

# Schedule the job for the target time
schedule.every().day.at(target_time.strftime("%H:%M")).do(job)

while True:
    now = datetime.now()
    remaining_time = target_time - now

    if remaining_time.total_seconds() > 0:
        print(f"\rTime left: {remaining_time}", end='')  # Overwrites the same line
    else:
        print("\rTime left: 0:00:00.000000", end='')  # Stop countdown when time reaches

    schedule.run_pending()
    time.sleep(1)  # Wait for a second before checking again
