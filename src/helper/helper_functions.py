"""
Author: Aishwarya Verma
Version: 0.0.2
Description: This file contains the helper functions for he pipeline to use.
"""

from .forecast_engine_packages import os, np, pd, MonthEnd, Parallel, cpu_count, delayed, tqdm, \
    variance_inflation_factor, PCA, relativedelta, r2_score, mean_squared_error, pickle, sm, plt
import multiprocessing

from configs import config
from sklearn.metrics import mean_absolute_error ,r2_score, accuracy_score
import copy
import json
import os

def read_files(input_file_path):
    """
    This function will read file(csv/xlsx) if given the correct file path

    Arguments:

        input_file_path: str
        - contains the path of the file to be read

    Return:

        file_data: pandas dataframe
        - contains the data of the file read

    """
    #reading the files
    if input_file_path.endswith(".csv"):
        file_data = pd.read_csv(input_file_path)
    
    if input_file_path.endswith(".parquet.gzip"):
        file_data = pd.read_parquet(input_file_path)

    if input_file_path.endswith(".xlsx"):
        file_data = pd.read_excel(input_file_path)

    

    return file_data

    # try: #$ debug

    #     if input_file_path.endswith(".csv"):
    #         file_data = pd.read_csv(input_file_path)
    #     elif input_file_path.endswith(".xlsx"):
    #         file_data = pd.read_excel(input_file_path)
    #     else:
    #         raise ValueError("Unsupported file format: " + input_file_path)
        
    #     print("Successfully read file:", input_file_path)
    #     print("File data shape:", file_data.shape)
    #     return file_data
    # except Exception as e:
    #     print("Error reading file:", input_file_path)
    #     print("Error message:", str(e))
    #     return None




def read_pickle_file( input_file_path):
    """
    This function will read file pickle objects if given the correct file path

    Arguments:

        input_file_path: str
        - contains the path of the file to be read

    Return:

        obj: Any
        - pickle file object

    """
    with open( input_file_path, 'rb') as file:
        obj = pickle.load( file)
    return  obj


def convert_date_to_month_end(x):
        """
        This function return the end of month date

        Argument:
            x: pandas datetime
        
        Return:
            end of month date
        """
        return x+MonthEnd(0)

def get_diff_month(x, months=1):
    """
    """
    return x-relativedelta(months=months)+MonthEnd(0)

def get_diff_days(x, days=1):
    """
    """
    return x-relativedelta(days=days)

def get_add_month(x, months=1):
    """
    """
    return x+relativedelta(months=months)+MonthEnd(0)

def get_add_days(x, days=1):
    """
    """
    return x+relativedelta(days=days)

def create_date_range(start_date, end_date, freq):
    """
    """
    return pd.date_range(start=start_date, end=end_date, freq=freq)


def concatenate_pandas_dataframe(data_list, axis=0, ignore_index=True):
    """
    """
    if len(data_list)>0:
        data_df = pd.concat(data_list, axis=axis, ignore_index=ignore_index)
        data_df = data_df.reset_index(drop=True)
    else:
        data_df = pd.DataFrame()
    return data_df

# def concatenate_pandas_dataframe(data_list, axis=0, ignore_index=True): # $ debug
#     if len(data_list) > 0:
#         try:
#             data_df = pd.concat(data_list, axis=axis, ignore_index=ignore_index)
#             data_df = data_df.reset_index(drop=True)
#             print("Successfully concatenated data.")
#         except Exception as e:
#             print("Error during concatenation:", e)
#             data_df = pd.DataFrame()
#     else:
#         data_df = pd.DataFrame()
    
#     print("Data shape after concatenation:", data_df.shape)
#     return data_df


def create_dir(location, message):
        """
        This function will create directory at the location specified
        in the parameter
        
        Arguments:

            location: str
            - contains the path where the folder needs to get created

            message:
            - contains the purpose of the folder 
        """
        if os.path.exists(location):
            print(f'{message} folder already exist..!!')
        else:
            os.makedirs(location)
            print(f'{message} folder Created..!!')
            
def run_parallel_functions(func, df, argument_dict, desc, iter_col, is_iter_idx=False, is_df_arg=True, backend=None, colour=None, use_tqdm=True):
    """
    This function will run the passed function in parallel fashion instead of running it serially.

    Arguments:

    func: function
    - Name of the function to run in parallel.

    df: pandas dataframe
    - DataFrame to iterate over.

    argument_dict: dictionary
    - Contains the arguments to be passed to the running function.

    desc: string
    - Description to show while running the parallel function.

    iter_col: string
    - Defines the column name over which the DataFrame has to be iterated.

    is_iter_idx: bool
    - Flag indicating whether to iterate over the DataFrame indices.

    is_df_arg: bool
    - Flag indicating whether the DataFrame should be passed as an argument.

    backend: string, optional
    - The backend to use for parallel processing (default is None, which uses 'multiprocessing').

    colour: string, optional
    - Color for tqdm (default is None).

    use_tqdm: bool, optional
    - Flag indicating whether to use tqdm progress bar (default is True).
    """
    if backend is None:
        backend = 'multiprocessing'
    if is_df_arg:
        argument_dict["df"] = df

    if not is_iter_idx:
        # num_cores = multiprocessing.cpu_count() - 10
        num_cores = 15

        if use_tqdm:
            output = Parallel(n_jobs=num_cores, backend=backend, prefer='processes', max_nbytes=None)(
                delayed(func)(**argument_dict, Key=Key)
                for Key in tqdm(df[iter_col].unique(), desc=desc, colour=colour)
            )
        else:
            output = Parallel(n_jobs=num_cores, backend=backend, prefer='processes', max_nbytes=None)(
                delayed(func)(**argument_dict, Key=Key)
                for Key in df[iter_col].unique()
            )
    if use_tqdm:
        print("*" * 91)
        print()
        print()
    return output


# def run_parallel_functions(func, df, argument_dict, desc, iter_col, is_iter_idx=False, is_df_arg=True, backend=None, colour=None):
#     """
#     This function will run the passed function in parallel fashion instead of running it serially.

#     Arguments:
   

#     """
  
#     if backend is None:
#         backend = 'multiprocessing'
    
#     if is_df_arg:
#         argument_dict["df"] = df

#     num_cores = max(1, multiprocessing.cpu_count() - 3)  # Ensure at least 1 core is used

#     # Limit CPU usage at the OS level
#     # os.environ["MKL_NUM_THREADS"] = "1"
#     # os.environ["OMP_NUM_THREADS"] = "1"
#     # os.environ["OPENBLAS_NUM_THREADS"] = "1"
#     available_cores = list(range(num_cores))
#     limit = int(0.8 * num_cores)  # Limit CPU usage to 80%
#     cores_to_use = available_cores[:limit]
#     os.sched_setaffinity(0, cores_to_use)

#     if not is_iter_idx:
#         unique_keys = df[iter_col].unique()
#         if len(unique_keys) > 0:
#             # Run the outer and inner parallel function
#             output = Parallel(n_jobs=limit//2)(
#                 delayed(func)(**argument_dict, Key=key)
#                 for key in tqdm(unique_keys, desc=desc, colour=colour)
#             )
#         else:
#             output = []

#     print("***********************************************************************************************")
#     print()
#     print()
#     return output

def calculate_r2(y_true, y_pred):
    """
    This function will calculate r2.

    Arguments:

        y_true: numpy array/ pandas dataframe/ list
        - contains the actual value

        y_pred:  numpy array/ pandas dataframe/ list
        - contains the predicted value
    
    Return:
        float: required r2 no.
    """
    return r2_score(y_true, y_pred)


# def calculate_root_mean_sqaured_error(y_true, y_pred):
#     """
#     This function will calculate mean squared error.

#     Arguments:

#         y_true: numpy array/ pandas dataframe/ list
#         - contains the actual value

#         y_pred:  numpy array/ pandas dataframe/ list
#         - contains the predicted value
    
#     Return:
#         float: required rmse no.
#     """
#     return mean_squared_error(y_true, y_pred, squared = False)

from sklearn.metrics import mean_squared_error
import numpy as np
 
def calculate_root_mean_sqaured_error(y_true, y_pred):
    """
    This function will calculate root mean squared error (RMSE).
 
    Arguments:
        y_true: numpy array / pandas dataframe / list
            - Contains the actual values.
        y_pred: numpy array / pandas dataframe / list
            - Contains the predicted values.
   
    Return:
        float: Required RMSE value.
    """
    mse = mean_squared_error(y_true, y_pred)  # Calculate mean squared error
    rmse = np.sqrt(mse)  # Take square root of MSE to get RMSE
    return rmse

def calculate_bias(data, target_column, pred_column):
    """
    This function will calculate rmse.

    Arguments:

        data: numpy array/ pandas dataframe/ list
        - contains the actual value

        target_column: string
        - contains the name of target column

        pred_column:  string
        - contains the name of predicted column
    
    Return:
        float: required rmse no.
    """
    data.loc[:,'bias'] = ((data[pred_column] - data[target_column])/data[target_column])*100
    return data


def calculate_mape(y_true, y_pred):
    """
    """
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


def calculate_wape(y_true, y_pred):
    """
    This function will calculate wape.

    Arguments:

        y_true: numpy array/ pandas dataframe/ list
        - contains the actual value

        y_pred:  numpy array/ pandas dataframe/ list
        - contains the predicted value
    
    Return:
        float: required wape no.
    """
    return (abs(y_true-y_pred).sum()/y_true.sum())

def calculate_vif(train, to_drop, suffix):
        """
        """

        VIF             = pd.DataFrame()
        VIF['feature']  = train.drop(to_drop,axis=1).columns.tolist()
        VIF['VIF']      = [variance_inflation_factor(train.drop(to_drop,axis=1).values, i) for i in range(train.drop(to_drop,axis=1).shape[1])]
        VIF['Model_Type'] = suffix
        return VIF


def calculate_pca(train, test, to_drop, model, target_column, suffix):
    """
    """
    pca = PCA(n_components=0.99)
    pca.fit_transform(train.drop(to_drop,axis=1))
    _PCA = pd.DataFrame(pca.components_,columns=train.drop(to_drop,axis=1).columns)
    _PCA["variance_explained"] = pca.explained_variance_ratio_
    _PCA['Model_Type'] = suffix

    n_pcs= pca.components_.shape[0]
    most_important = [np.abs(pca.components_[i]).argmax() for i in range(n_pcs)]
    initial_feature_names = train.drop(to_drop,axis=1).columns
    # get the names
    most_important_names = [initial_feature_names[most_important[i]] for i in range(n_pcs)]
    # using LIST COMPREHENSION HERE AGAIN
    dic = {'PC{}'.format(i+1): most_important_names[i] for i in range(n_pcs)}
    # build the dataframe
    PCA_mst_imp_feat = pd.DataFrame(sorted(dic.items()))
    PCA_mst_imp_feat['Model_Type'] = suffix

    if suffix=="extra":
        targe_col = train[target_column]
        train_scaled = pca.fit_transform(train.drop(to_drop,axis=1))
        test_scaled = pca.transform(test.drop(to_drop,axis=1))
        model.fit(train_scaled,targe_col)
        train_pred  = model.predict(train_scaled)
        pred = model.predict(test_scaled)
        
    else:
        model.fit(train.drop(to_drop,axis=1), train[target_column])
        train_pred  = model.predict(train.drop(to_drop,axis=1))
        pred = model.predict(test.drop(to_drop,axis = 1))
    
    return _PCA, PCA_mst_imp_feat, train_pred, pred



# Function to calculate VIF
def calculate_vif(data):
    vif_df = pd.DataFrame(columns = ['Var', 'Vif'])
    x_var_names = data.columns
    for i in range(0, x_var_names.shape[0]):
        y = data[x_var_names[i]]
        x = data[x_var_names.drop([x_var_names[i]])]
        r_squared = sm.OLS(y,x).fit().rsquared
        vif = round(1/(1-r_squared),2)
        vif_df.loc[i] = [x_var_names[i], vif]
    return vif_df.sort_values(by = 'Vif', axis = 0, ascending=False, inplace=False)


def calculate_metrics(model_predictions, true_values):
    """
    This function calculates the MAE and R² scores for a given model's predictions
    and the true target values. It handles cases where the calculated values may
    result in NaN or Inf.
    
    Parameters:
    - model_predictions: Predicted values from the model
    - true_values: True target values
    
    Returns:
    - mae: Mean Absolute Error (MAE) rounded to 2 decimal places or NaN if invalid
    - r2: R² score rounded to 2 decimal places or NaN if invalid
    """

    # Calculate MAE
    mae_value = np.mean(np.abs(model_predictions - true_values))
    mae = round(mae_value, 2) if np.isfinite(mae_value) else float('nan')

    # Calculate R²
    r2_value = r2_score(true_values, model_predictions)
    r2 = round(r2_value, 2) if np.isfinite(r2_value) else float('nan')

    return mae, r2

def evaluate_model_performance(best_model, train, test, drop_columns, target_column, Key=None, suffix = None, Folder = None):
    # Initialize a list to store MAE scores
    model_mae_scores = []

    # Calculate MAE for each tree in the forest
    for idx, tree in enumerate(best_model.estimators_):
        y_pred = tree.predict(test.drop(drop_columns, axis=1))  # Predict using the individual tree on the test set
        mae = mean_absolute_error(test[target_column], y_pred)  # Calculate MAE for the test set
        model_mae_scores.append([idx, mae])  # Store the index and MAE

    model_mae_scores = np.array(model_mae_scores)

    # Sort indices based on the MAE (lower MAE is better)
    sorted_indices = np.argsort(model_mae_scores[:, 1])

    # Rearrange the trees in the ensemble based on the sorted MAE scores
    model_ids = model_mae_scores[sorted_indices][:, 0].astype(int)
    best_model.estimators_ = np.array(best_model.estimators_)[model_ids].tolist()

    # Initialize the result list
    result = []
    total_models = len(best_model.estimators_)

    # Evaluate the model with an increasing number of trees
    for i in range(2, total_models):
        small_model = copy.deepcopy(best_model)
        small_model.estimators_ = best_model.estimators_[:i]

        # Calculate MAE for train and test sets
        result.append([
            i,
            mean_absolute_error(test[target_column], small_model.predict(test.drop(drop_columns, axis=1))),  # MAE on test set
            mean_absolute_error(train[target_column], small_model.predict(train.drop(drop_columns, axis=1)))  # MAE on train set
        ])

    result = np.array(result)

    colors = ['blue', 'red']

    # Ensure index is within range
    if len(result) > 0:
        min_index = np.argmin(result[:, 1])
        if min_index < len(result):
            fig, ax = plt.subplots()
            
            # Plot validation MAE
            ax.plot(result[:, 0], result[:, 1], c=colors[0], label="Validation MAE")
            
            # Plot train MAE
            ax.plot(result[:, 0], result[:, 2], c=colors[1], label="Train MAE")
            
            # Add vertical line and scatter point
            ax.axvline(x=result[min_index][0], ymax=0.95, ls="--")
            plt.scatter([result[min_index][0]], [result[min_index][1]], zorder=0, s=60, c=colors[1])
            
            # Set labels and title
            ax.set_xlabel("Number of Trees", fontsize=15, fontweight="bold")
            ax.set_ylabel("Mean Absolute Error (MAE)", fontsize=15, fontweight="bold")
            ax.set_title("Cumulative MAE Plot", fontsize=20, fontweight="bold")
            plt.legend()
            
            # Save and show the plot
            if config.SMALL_TREES_PLOTS:
                print("Saving Plots")
                plt.savefig(f"{Folder}/{suffix}_{Key}_Cumulative_mae.jpeg", dpi=600, bbox_inches="tight")
                plt.show()
            else:
                print("Not Saving Plots")
        else:
            print(f"min_index {min_index} is out of range for result array")
    else:
        print("Result array is empty")

    # Find the index of the model with the minimum training MAE
    min_index = np.argmin(result[:, 1])

    # Get the number of trees for the best model
    best_num_trees = int(result[min_index][0])

    # Create a deepcopy of the best model
    small_model = copy.deepcopy(best_model)

    # Set the number of trees for the small model
    small_model.estimators_ = best_model.estimators_[:best_num_trees]

    # Optionally, you can fit this final model on the entire training data again if needed
    small_model.fit(train.drop(drop_columns, axis=1), train[target_column])

    # Predict on the train and test sets with the small model
    train_pred_small = small_model.predict(train.drop(drop_columns, axis=1))
    test_pred_small = small_model.predict(test.drop(drop_columns, axis=1))


    # Calculate MAE and R² for the small model using the function
    train_mae_small, train_r2_small = calculate_metrics(train_pred_small, train[target_column])
    test_mae_small, test_r2_small = calculate_metrics(test_pred_small, test[target_column])



    # Print the results for the final small model
    if config.SMALL_TREES_PRINTS:
        print(f"Final Small Model - Number of Trees: {best_num_trees}")
        print(f"Train MAE: {train_mae_small}, Train R²: {train_r2_small}")
        print(f"Test MAE: {test_mae_small}, Test R²: {test_r2_small}")
        print('*' * 90)
        print('*' * 90)

    # Refit the best model on the entire training data
    best_model.fit(train.drop(drop_columns, axis=1), train[target_column])

    # Predict on the train and test sets with the best model
    train_pred_best = best_model.predict(train.drop(drop_columns, axis=1))
    pred_best = best_model.predict(test.drop(drop_columns, axis=1))

    # Calculate MAE and R² for the best model using the function
    train_mae_best, train_r2_best = calculate_metrics(train_pred_best, train[target_column])
    test_mae_best, test_r2_best = calculate_metrics(pred_best, test[target_column])


    # Print MAE and R² for the best model
    if config.SMALL_TREES_PRINTS:
        print(f"Best Model - Train MAE: {train_mae_best}, Train R²: {train_r2_best}")
        print(f"Test MAE: {test_mae_best}, Test R²: {test_r2_best}")
        print('*' * 90)
        print('*' * 90)

    # if train_mae_best < train_mae_small:
    #     train_pred = train_pred_best
    # else:
    #     train_pred = train_pred_small

    # if test_mae_best < test_mae_small:
    #     pred = pred_best
    # else:
    #     pred = test_pred_small

    # Call the compare_models_and_log function
    log_file=f"{Folder}/model_selection_log.json"
    train_pred, pred = compare_models_and_log(train_mae_best, train_mae_small, 
                                            test_mae_best, test_mae_small, 
                                            train_r2_best, train_r2_small, 
                                            test_r2_best, test_r2_small, 
                                            train_pred_best, train_pred_small, 
                                            pred_best, test_pred_small,
                                            key= Key, suffix = suffix, log_file=log_file)



    return small_model, best_model, train_pred, pred

def compare_models_and_log(train_mae_best, train_mae_small, test_mae_best, test_mae_small, 
                           train_r2_best, train_r2_small, test_r2_best, test_r2_small, 
                           train_pred_best, train_pred_small, pred_best, test_pred_small,
                           key, suffix, log_file=None):
    
    # Initialize a dictionary to log the selection
    selection_log = {
        "key": key,
        "suffix": suffix,
        "model_selected": None,
        "test_model_selected": None,
        "train_mae_best": train_mae_best,
        "train_mae_small": train_mae_small,
        "test_mae_best": test_mae_best,
        "test_mae_small": test_mae_small,
        "train_r2_best": train_r2_best,
        "train_r2_small": train_r2_small,
        "test_r2_best": test_r2_best,
        "test_r2_small": test_r2_small
    }

    def handle_nan(value1, value2):
        return value1 if np.isfinite(value1) else (value2 if np.isfinite(value2) else float('nan'))

    # Handle cases where any MAE or R² values are NaN or Inf
    if (np.isfinite(train_mae_best) and np.isfinite(train_mae_small)):
        if (train_mae_best < train_mae_small) and (train_r2_best >= train_r2_small):
            train_pred = train_pred_best
            selection_log["model_selected"] = "best"
        elif train_mae_best == train_mae_small:
            if (train_r2_best >= train_r2_small):
                train_pred = train_pred_best
                selection_log["model_selected"] = "best"
            else:
                train_pred = train_pred_small
                selection_log["model_selected"] = "small"
        else:
            train_pred = train_pred_small
            selection_log["model_selected"] = "small"
    else:
        # Default to the best model if metrics are NaN or Inf
        train_pred = train_pred_best
        selection_log["model_selected"] = "best"

    if (np.isfinite(test_mae_best) and np.isfinite(test_mae_small)):
        if (test_mae_best < test_mae_small) and (test_r2_best >= test_r2_small):
            pred = pred_best
            selection_log["test_model_selected"] = "best"
        elif test_mae_best == test_mae_small:
            if (test_r2_best >= test_r2_small):
                pred = pred_best
                selection_log["test_model_selected"] = "best"
            else:
                pred = test_pred_small
                selection_log["test_model_selected"] = "small"
        else:
            pred = test_pred_small
            selection_log["test_model_selected"] = "small"
    else:
        # Default to the best model if metrics are NaN or Inf
        pred = pred_best
        selection_log["test_model_selected"] = "best"

    # Log the result to a JSON file
    # log_selection_to_file(selection_log, log_file)

    return train_pred, pred

def log_selection_to_file(selection_log, log_file):
    if log_file:
        try:
            # Try to read existing data
            try:
                with open(log_file, "r") as file:
                    try:
                        logs = json.load(file)
                    except json.JSONDecodeError:
                        # If the file is empty or corrupted, initialize with an empty list
                        logs = []
            except FileNotFoundError:
                # If the file does not exist, start with an empty list
                logs = []

            # Append the new log entry
            logs.append(selection_log)

            # Write the updated logs back to the file
            with open(log_file, "w") as file:
                json.dump(logs, file, indent=4)

            print("Log successfully written to file.")
        except Exception as e:
            print(f"Error logging selection to file: {e}")



def custom_accuracy(y_true, y_pred, epsilon=1e-10):
    # Calculate the absolute relative error
    relative_error = (np.abs((y_pred - y_true)) / y_true)
    
    # Replace inf values with a high number or the maximum finite value if any
    if np.any(np.isinf(relative_error)):
        relative_error[np.isinf(relative_error)] = np.max(relative_error[np.isfinite(relative_error)])
    
    # Calculate mean relative error
    mean_relative_error = np.mean(relative_error)
    
    # Convert to percentage
    percentage_accuracy = mean_relative_error * 100

    if percentage_accuracy > 1:
        percentage_accuracy = percentage_accuracy/100
    
    return percentage_accuracy

def evaluate_model_performance_with_custom_accuracy(best_model, train, test, drop_columns, target_column, Key= None, suffix = None):
    # Initialize a list to store custom accuracy scores
    model_custom_accuracy_scores = []

    # Calculate custom accuracy for each tree in the forest
    for idx, tree in enumerate(best_model.estimators_):
        y_pred = tree.predict(train.drop(drop_columns, axis=1))  # Predict using the individual tree on the test set
        accuracy = custom_accuracy(train[target_column], y_pred)  # Calculate custom accuracy for the test set
        model_custom_accuracy_scores.append([idx, accuracy])  # Store the index and accuracy

    model_custom_accuracy_scores = np.array(model_custom_accuracy_scores)

    # Sort indices based on the custom accuracy (lower custom accuracy is better)
    sorted_indices = np.argsort(model_custom_accuracy_scores[:, 1])

    # Rearrange the trees in the ensemble based on the sorted accuracy scores
    model_ids = model_custom_accuracy_scores[sorted_indices][:, 0].astype(int)
    best_model.estimators_ = np.array(best_model.estimators_)[model_ids].tolist()

    # Initialize the result list
    result = []
    total_models = len(best_model.estimators_)

    # Evaluate the model with an increasing number of trees
    for i in range(2, total_models):
        small_model = copy.deepcopy(best_model)
        small_model.estimators_ = best_model.estimators_[:i]

        # Calculate custom accuracy for train and test sets
        result.append([
            i,
            custom_accuracy(test[target_column], small_model.predict(test.drop(drop_columns, axis=1))),  # Custom accuracy on test set
            custom_accuracy(train[target_column], small_model.predict(train.drop(drop_columns, axis=1)))  # Custom accuracy on train set
        ])

    result = np.array(result)

    colors = ['blue', 'red']

    # Ensure index is within range
    if len(result) > 0:
        max_index = np.argmax(result[:, 2])  # Find the index with the highest custom accuracy
        if max_index < len(result):
            fig, ax = plt.subplots()
            
            # Plot validation custom accuracy
            ax.plot(result[:, 0], result[:, 1], c=colors[0], label="Validation Custom Accuracy")
            
            # Plot train custom accuracy
            ax.plot(result[:, 0], result[:, 2], c=colors[1], label="Train Custom Accuracy")
            
            # Add vertical line and scatter point
            ax.axvline(x=result[max_index][0], ymax=0.95, ls="--")
            plt.scatter([result[max_index][0]], [result[max_index][1]], zorder=0, s=60, c=colors[1])
            
            # Set labels and title
            ax.set_xlabel("Number of Trees", fontsize=15, fontweight="bold")
            ax.set_ylabel("Custom Accuracy", fontsize=15, fontweight="bold")
            ax.set_title(f"Cumulative Custom Accuracy Plot {suffix}", fontsize=20, fontweight="bold")
            plt.legend()
            
            # Save and show the plot
            plt.savefig(f"outputs/results/Images/{suffix}_{Key}_Cumulative_mae.jpeg", dpi=600, bbox_inches="tight")
            plt.show()
        else:
            print(f"max_index {max_index} is out of range for result array")
    else:
        print("Result array is empty")


    # Find the index of the model with the minimum training custom accuracy
    max_index = np.argmax(result[:, 2])

    # Get the number of trees for the best model
    best_num_trees = int(result[max_index][0])

    # Create a deepcopy of the best model
    small_model = copy.deepcopy(best_model)

    # Set the number of trees for the small model
    small_model.estimators_ = best_model.estimators_[:best_num_trees]

    # Optionally, you can fit this final model on the entire training data again if needed
    small_model.fit(train.drop(drop_columns, axis=1), train[target_column])

    # Predict on the train and test sets with the small model
    train_pred_small = small_model.predict(train.drop(drop_columns, axis=1))
    test_pred_small = small_model.predict(test.drop(drop_columns, axis=1))

    # Calculate custom accuracy for the final small model
    train_custom_accuracy_small = round(custom_accuracy(train[target_column], train_pred_small), 2)
    test_custom_accuracy_small = round(custom_accuracy(test[target_column], test_pred_small), 2)

    # Print the results for the final small model
    print(f"Final Small Model - Number of Trees: {best_num_trees}")
    print(f"Train Custom Accuracy: {train_custom_accuracy_small}")
    print(f"Test Custom Accuracy: {test_custom_accuracy_small}")
    print('*' * 90)
    print('*' * 90)

    # Refit the best model on the entire training data
    best_model.fit(train.drop(drop_columns, axis=1), train[target_column])

    # Predict on the train and test sets with the best model
    train_pred = best_model.predict(train.drop(drop_columns, axis=1))
    pred = best_model.predict(test.drop(drop_columns, axis=1))

    # Calculate custom accuracy for the best model
    train_custom_accuracy_best = round(custom_accuracy(train[target_column], train_pred), 2)
    test_custom_accuracy_best = round(custom_accuracy(test[target_column], pred), 2)

    # Print custom accuracy for the best model
    print(f"Best Model - Train Custom Accuracy: {train_custom_accuracy_best}")
    print(f"Test Custom Accuracy: {test_custom_accuracy_best}")
    print('*' * 90)
    print('*' * 90)

    return small_model, best_model, train_pred, pred
