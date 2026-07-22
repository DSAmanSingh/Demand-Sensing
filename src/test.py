import pandas as pd

df_portfolio = pd.read_excel('outputs/results/train_till_31_Jul_2023_portfolio_level/trend_file_train_till_31_Jul_2023.xlsx')

df_portfolio['Key_M'] = df_portfolio["train_sku"].astype("str")+ df_portfolio["date"].astype("str")

df_psku = pd.read_excel('outputs/results/train_till_31_Jul_2023_psku_level/trend_file_train_till_31_Jul_2023.xlsx')
df_psku.drop(columns=['train_sku_y'], axis=1, inplace= True)

df_psku['Key_M'] = df_psku["train_sku_x"].astype("str") + df_psku["date"].astype("str")

print("Columns in df_portfolio:", df_portfolio.columns)
print("Columns in df_psku:", df_psku.columns)

columns = ['pred_rfx_sku', 'Key_M']
df_merge = pd.merge(df_psku[columns],df_portfolio, on = 'Key_M' , how= 'left')
df_merge =df_merge.dropna()


column_list = ['key_x','train_sku', 'date', 'pred_rf', 'pred_rfx', 'pred_rfx_sku',
                'Sec_Vol_Actuals_Rum_Month_sum', 'Sec_Vol_Apo_Plan_Rum_Month_sum',
                'month', 'lag1', 'lag2', 'lag3', 'lag4', 'lag6', 'lag12',
                'CO_applicable_sum', '10_kl_invoice_sum', 'portfolio_name_first',
                'year', 'rum_sum_2.2', 'data_quality', 'sku', 'asm', 'depot',
                'covid_flag', 'post_covid_flag', 'train_till']

df_final = df_merge[column_list]

df_final.to_excel('Merge.xlsx', index =False)

print(df_merge.head())