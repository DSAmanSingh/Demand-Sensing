import pandas as pd
import numpy as np

import os
import datetime
import gc
from configs import config

class feature_enginnerring():
    def __init__(self, month, year):
        self.df = pd.DataFrame()
        self.agg = None
        self.month = month
        self.year = year
        # base_directory = "/data/anuj/MTEcom Legacy/10 Nov"
        base_directory = config.BASE_DIRECTORY
        self.outer_path = os.path.join(base_directory, "data", "interim")

        self.data_path = os.path.join(base_directory,  "data", "interim", str(self.month) + "_" + str(self.year))
        
    def load_dataset(self):
        """This function is used for loading the dataset for
        which features has to be extracted.."""
        try:
            # self.df = pd.read_csv(self.data_path + '\processed_frame.csv')
            self.df = pd.read_parquet(self.data_path + '/processed_frame.parquet.gzip')
            print()
          
        except Exception as e:
            print("Error in reading dataset in feature enginnering..", e)

        gc.collect()

    def merge_data(self, month, year):
        """This function is for merging initia data.."""
        # Read material master..
        # mat = pd.read_csv(os.path.join(self.data_path, "".join(("material", str(self.month), str(self.year), '.csv'))))

        mat = pd.read_parquet(os.path.join(self.data_path, "".join(("material", str(self.month), str(self.year), '.parquet.gzip'))))

        # Read brand master.
        # brand = pd.read_csv(os.path.join(self.data_path, "".join(("brand", str(self.month), str(self.year), '.csv'))))

        brand = pd.read_parquet(os.path.join(self.data_path, "".join(("brand", str(self.month), str(self.year), '.parquet.gzip'))))

        brand.drop('portfolio_name',axis=1,inplace=True)
        brand.rename(columns={'portfolio_new':'portfolio_name'},inplace=True)

        # Read customer master.
        # cust = pd.read_csv(os.path.join(self.data_path, "".join(("customer", str(self.month), str(self.year), '.csv'))))

        cust = pd.read_parquet(os.path.join(self.data_path, "".join(("customer", str(self.month), str(self.year), '.parquet.gzip'))))
        

        #cust.loc[cust['sub_channel_group'] == 'B2B','channel_name'] = 'B2B'
        brand = brand.groupby(by=["material_group_code"], as_index=False).first()
        mat = mat.groupby(by=["parent_material1_code"], as_index=False).first()

        mat = pd.merge(mat, brand, left_on=["material_group_code"], right_on=["material_group_code"], how="left")
        
        mat1 = mat[["parent_material1_code", "portfolio_name", "material_group_code", "parent_material1_desc"]]
        mat1.drop_duplicates() 

        mat1["parent_material1_code"] = mat1["parent_material1_code"].astype(str)
        self.df["parent_material1_code"] = self.df["parent_material1_code"].astype(str)

        # self.df = pd.concat([self.df, mat1[["parent_material1_code", "portfolio_name", "material_group_code", "parent_material1_desc"]]], axis=0)

 

        self.df = pd.merge(self.df,
                           mat1[["parent_material1_code", "portfolio_name", "material_group_code", "parent_material1_desc"]],
                           left_on=["parent_material1_code"],
                           right_on=["parent_material1_code"], how='left')
        
        self.df.loc[self.df['sub_channel_group'] == 'B2B','channel_name'] = 'B2B'
		

        cols_to_use = ["material_group_code", "parent_material1_desc",'parent_material1_code', 'asm_area_code','depot_code','portfolio_name', 'channel_name', "month",
                       "year", 'Sec_Vol_Actuals_Rum_Month', 'Sec_Vol_Apo_Plan_Rum_Month', "rum",
                       'Invoice Qty in Base Unit', 'Order Qty in Base unit', 'vol_per_unit', 'kl_invoice', 'kl_order',
                       '10_Order Qty in Base unit', '10_Invoice Qty in Base Unit', '10_kl_invoice', '10_kl_order',
                        'uom_reporting', 'value_uom_reporting', 'region_name',
                       'CO_applicable', "train_sku",'inactive', 'sub_channel_group']

        self.df = self.df[cols_to_use]
        # self.df= self.df[(self.df['asm_area_code']=='MCE2')&(self.df['parent_material1_code']=='718288')&(self.df['depot_code']=='D248')]
        # self.df.to_csv('Merge_after.csv',index=False)
        print()
        

    def make_aggregation(self):
        self.df.fillna(0, inplace=True)

        agg_cols = {'Sec_Vol_Actuals_Rum_Month': ['sum'],
                    'Sec_Vol_Apo_Plan_Rum_Month': ['sum'],
                    'rum': ['sum'],
                    'CO_applicable': ['sum', 'count']}
        # self.df['CO_applicable'] = self.df['CO_applicable'].map({True: 1, False: 0})
        for col in self.df.columns:
            if col not in ['Sec_Vol_Actuals_Rum_Month', 'Sec_Vol_Apo_Plan_Rum_Month'
                , 'rum', 'train_sku', 'year', 'month', 'day', 'CO_applicable']:
                if self.df[col].dtype == int or self.df[col].dtype == float:
                    agg_cols[col] = ['mean', 'min', 'max', 'sum']
                else:
                    agg_cols[col] = ['first']

        print("Aggregation to be applied is..", agg_cols)
        self.df = self.df.sort_values(by=["train_sku", "year", "month"])
        self.df = self.df.reset_index(drop=True)
        self.agg = agg_cols
        print("Aggregation Completed")


    def start_fetaure_engineering(self):
        """This function is for making external features.."""
        try:
        
            # self.df.query("parent_material1_code == '721843'").to_excel("Before.xlsx", index =False)
            # self.df.to_csv('before.csv',index=False)
            self.df = self.df.groupby(['train_sku', 'year', 'month'], as_index=False).agg(self.agg)
            
            print("dry")
        except Exception as e:
            print("Error while agrregating in feature enginerring..", e)

        self.df.columns = ['_'.join(x) if x[1] != '' else x[0] for x in self.df.columns]
        print("saving after")
        # self.df.to_excel("After.xlsx", index =False)
        # self.df.to_csv('after.csv',index=False)

        # Making extra feature for fill rate columns
        #self.df["fill_rate_shift_1_sum"] = self.df["fill_rate_sum"].shift(1)
        self.df["kl_invoice_shift_1_sum"] = self.df["kl_invoice_sum"].shift(1)
        self.df["kl_order_shift_1_sum"] = self.df["kl_order_sum"].shift(1)
        self.df["Order Qty in Base unit_shift_1_sum"] = self.df["Order Qty in Base unit_sum"].shift(1)
        self.df["Invoice Qty in Base Unit_shift_1_sum"] = self.df["Invoice Qty in Base Unit_sum"].shift(1)

        #self.df["fill_rate_shift_1_min"] = self.df["fill_rate_min"].shift(1)
        self.df["kl_invoice_shift_1_min"] = self.df["kl_invoice_min"].shift(1)
        self.df["kl_order_shift_1_min"] = self.df["kl_order_min"].shift(1)
        self.df["Order Qty in Base unit_shift_1_min"] = self.df["Order Qty in Base unit_min"].shift(1)
        self.df["Invoice Qty in Base Unit_shift_1_min"] = self.df["Invoice Qty in Base Unit_min"].shift(1)

        #self.df["fill_rate_shift_1_max"] = self.df["fill_rate_max"].shift(1)
        self.df["kl_invoice_shift_1_max"] = self.df["kl_invoice_max"].shift(1)
        self.df["kl_order_shift_1_max"] = self.df["kl_order_max"].shift(1)
        self.df["Order Qty in Base unit_shift_1_max"] = self.df["Order Qty in Base unit_max"].shift(1)
        self.df["Invoice Qty in Base Unit_shift_1_max"] = self.df["Invoice Qty in Base Unit_max"].shift(1)

#        self.df["fill_rate_shift_1_std"] = self.df["fill_rate_std"].shift(1)
#        self.df["kl_invoice_shift_1_std"] = self.df["kl_invoice_std"].shift(1)
#        self.df["kl_order_shift_1_std"] = self.df["kl_order_std"].shift(1)
#        self.df["Order Qty in Base unit_shift_1_std"] = self.df["Order Qty in Base unit_std"].shift(1)
#        self.df["Invoice Qty in Base Unit_shift_1_std"] = self.df["Invoice Qty in Base Unit_std"].shift(1)

        #self.df["fill_rate_shift_1_mean"] = self.df["fill_rate_mean"].shift(1)
        self.df["kl_invoice_shift_1_mean"] = self.df["kl_invoice_mean"].shift(1)
        self.df["kl_order_shift_1_mean"] = self.df["kl_order_mean"].shift(1)
        self.df["Order Qty in Base unit_shift_1_mean"] = self.df["Order Qty in Base unit_mean"].shift(1)
        self.df["Invoice Qty in Base Unit_shift_1_mean"] = self.df["Invoice Qty in Base Unit_mean"].shift(1)

        #self.df["fill_rate_shift_2_sum"] = self.df["fill_rate_sum"].shift(2)
        self.df["kl_invoice_shift_2_sum"] = self.df["kl_invoice_sum"].shift(2)
        self.df["kl_order_shift_2_sum"] = self.df["kl_order_sum"].shift(2)
        self.df["Order Qty in Base unit_shift_2_sum"] = self.df["Order Qty in Base unit_sum"].shift(2)
        self.df["Invoice Qty in Base Unit_shift_2_sum"] = self.df["Invoice Qty in Base Unit_sum"].shift(2)

        #self.df["fill_rate_shift_2_min"] = self.df["fill_rate_min"].shift(2)
        self.df["kl_invoice_shift_2_min"] = self.df["kl_invoice_min"].shift(2)
        self.df["kl_order_shift_2_min"] = self.df["kl_order_min"].shift(2)
        self.df["Order Qty in Base unit_shift_2_min"] = self.df["Order Qty in Base unit_min"].shift(2)
        self.df["Invoice Qty in Base Unit_shift_2_min"] = self.df["Invoice Qty in Base Unit_min"].shift(2)

        #self.df["fill_rate_shift_2_max"] = self.df["fill_rate_max"].shift(2)
        self.df["kl_invoice_shift_2_max"] = self.df["kl_invoice_max"].shift(2)
        self.df["kl_order_shift_2_max"] = self.df["kl_order_max"].shift(2)
        self.df["Order Qty in Base unit_shift_2_max"] = self.df["Order Qty in Base unit_max"].shift(2)
        self.df["Invoice Qty in Base Unit_shift_2_max"] = self.df["Invoice Qty in Base Unit_max"].shift(2)

#        self.df["fill_rate_shift_2_std"] = self.df["fill_rate_std"].shift(2)
#        self.df["kl_invoice_shift_2_std"] = self.df["kl_invoice_std"].shift(2)
#        self.df["kl_order_shift_2_std"] = self.df["kl_order_std"].shift(2)
#        self.df["Order Qty in Base unit_shift_2_std"] = self.df["Order Qty in Base unit_std"].shift(2)
#        self.df["Invoice Qty in Base Unit_shift_2_std"] = self.df["Invoice Qty in Base Unit_std"].shift(2)

        #self.df["fill_rate_shift_2_mean"] = self.df["fill_rate_mean"].shift(2)
        self.df["kl_invoice_shift_2_mean"] = self.df["kl_invoice_mean"].shift(2)
        self.df["kl_order_shift_2_mean"] = self.df["kl_order_mean"].shift(2)
        self.df["Order Qty in Base unit_shift_2_mean"] = self.df["Order Qty in Base unit_mean"].shift(2)
        self.df["Invoice Qty in Base Unit_shift_2_mean"] = self.df["Invoice Qty in Base Unit_mean"].shift(2)

        #self.df["fill_rate_shift_3_sum"] = self.df["fill_rate_sum"].shift(3)
        self.df["kl_invoice_shift_3_sum"] = self.df["kl_invoice_sum"].shift(3)
        self.df["kl_order_shift_3_sum"] = self.df["kl_order_sum"].shift(3)
        self.df["Order Qty in Base unit_shift_3_sum"] = self.df["Order Qty in Base unit_sum"].shift(3)
        self.df["Invoice Qty in Base Unit_shift_3_sum"] = self.df["Invoice Qty in Base Unit_sum"].shift(3)

        #self.df["fill_rate_shift_3_min"] = self.df["fill_rate_min"].shift(3)
        self.df["kl_invoice_shift_3_min"] = self.df["kl_invoice_min"].shift(3)
        self.df["kl_order_shift_3_min"] = self.df["kl_order_min"].shift(3)
        self.df["Order Qty in Base unit_shift_3_min"] = self.df["Order Qty in Base unit_min"].shift(3)
        self.df["Invoice Qty in Base Unit_shift_3_min"] = self.df["Invoice Qty in Base Unit_min"].shift(3)

        #self.df["fill_rate_shift_3_max"] = self.df["fill_rate_max"].shift(3)
        self.df["kl_invoice_shift_3_max"] = self.df["kl_invoice_max"].shift(3)
        self.df["kl_order_shift_3_max"] = self.df["kl_order_max"].shift(3)
        self.df["Order Qty in Base unit_shift_3_max"] = self.df["Order Qty in Base unit_max"].shift(3)
        self.df["Invoice Qty in Base Unit_shift_3_max"] = self.df["Invoice Qty in Base Unit_max"].shift(3)

#        self.df["fill_rate_shift_3_std"] = self.df["fill_rate_std"].shift(3)
#        self.df["kl_invoice_shift_3_std"] = self.df["kl_invoice_std"].shift(3)
#        self.df["kl_order_shift_3_std"] = self.df["kl_order_std"].shift(3)
#        self.df["Order Qty in Base unit_shift_3_std"] = self.df["Order Qty in Base unit_std"].shift(3)
#        self.df["Invoice Qty in Base Unit_shift_3_std"] = self.df["Invoice Qty in Base Unit_std"].shift(3)

        #self.df["fill_rate_shift_3_mean"] = self.df["fill_rate_mean"].shift(3)
        self.df["kl_invoice_shift_3_mean"] = self.df["kl_invoice_mean"].shift(3)
        self.df["kl_order_shift_3_mean"] = self.df["kl_order_mean"].shift(3)
        self.df["Order Qty in Base unit_shift_3_mean"] = self.df["Order Qty in Base unit_mean"].shift(3)
        self.df["Invoice Qty in Base Unit_shift_3_mean"] = self.df["Invoice Qty in Base Unit_mean"].shift(3)

        #self.df["fill_rate_shift_4_sum"] = self.df["fill_rate_sum"].shift(4)
        self.df["kl_invoice_shift_4_sum"] = self.df["kl_invoice_sum"].shift(4)
        self.df["kl_order_shift_4_sum"] = self.df["kl_order_sum"].shift(4)
        self.df["Order Qty in Base unit_shift_4_sum"] = self.df["Order Qty in Base unit_sum"].shift(4)
        self.df["Invoice Qty in Base Unit_shift_4_sum"] = self.df["Invoice Qty in Base Unit_sum"].shift(4)

        #self.df["fill_rate_shift_4_min"] = self.df["fill_rate_min"].shift(4)
        self.df["kl_invoice_shift_4_min"] = self.df["kl_invoice_min"].shift(4)
        self.df["kl_order_shift_4_min"] = self.df["kl_order_min"].shift(4)
        self.df["Order Qty in Base unit_shift_4_min"] = self.df["Order Qty in Base unit_min"].shift(4)
        self.df["Invoice Qty in Base Unit_shift_4_min"] = self.df["Invoice Qty in Base Unit_min"].shift(4)

        #self.df["fill_rate_shift_4_max"] = self.df["fill_rate_max"].shift(4)
        self.df["kl_invoice_shift_4_max"] = self.df["kl_invoice_max"].shift(4)
        self.df["kl_order_shift_4_max"] = self.df["kl_order_max"].shift(4)
        self.df["Order Qty in Base unit_shift_4_max"] = self.df["Order Qty in Base unit_max"].shift(4)
        self.df["Invoice Qty in Base Unit_shift_4_max"] = self.df["Invoice Qty in Base Unit_max"].shift(4)

#        self.df["fill_rate_shift_4_std"] = self.df["fill_rate_std"].shift(4)
#        self.df["kl_invoice_shift_4_std"] = self.df["kl_invoice_std"].shift(4)
#        self.df["kl_order_shift_4_std"] = self.df["kl_order_std"].shift(4)
#        self.df["Order Qty in Base unit_shift_4_std"] = self.df["Order Qty in Base unit_std"].shift(4)
#        self.df["Invoice Qty in Base Unit_shift_4_std"] = self.df["Invoice Qty in Base Unit_std"].shift(4)

        #self.df["fill_rate_shift_4_mean"] = self.df["fill_rate_mean"].shift(4)
        self.df["kl_invoice_shift_4_mean"] = self.df["kl_invoice_mean"].shift(4)
        self.df["kl_order_shift_4_mean"] = self.df["kl_order_mean"].shift(4)
        self.df["Order Qty in Base unit_shift_4_mean"] = self.df["Order Qty in Base unit_mean"].shift(4)
        self.df["Invoice Qty in Base Unit_shift_4_mean"] = self.df["Invoice Qty in Base Unit_mean"].shift(4)

        #self.df["fill_rate_shift_5_sum"] = self.df["fill_rate_sum"].shift(5)
        self.df["kl_invoice_shift_5_sum"] = self.df["kl_invoice_sum"].shift(5)
        self.df["kl_order_shift_5_sum"] = self.df["kl_order_sum"].shift(5)
        self.df["Order Qty in Base unit_shift_5_sum"] = self.df["Order Qty in Base unit_sum"].shift(5)
        self.df["Invoice Qty in Base Unit_shift_5_sum"] = self.df["Invoice Qty in Base Unit_sum"].shift(5)

        #self.df["fill_rate_shift_5_min"] = self.df["fill_rate_min"].shift(5)
        self.df["kl_invoice_shift_5_min"] = self.df["kl_invoice_min"].shift(5)
        self.df["kl_order_shift_5_min"] = self.df["kl_order_min"].shift(5)
        self.df["Order Qty in Base unit_shift_5_min"] = self.df["Order Qty in Base unit_min"].shift(5)
        self.df["Invoice Qty in Base Unit_shift_5_min"] = self.df["Invoice Qty in Base Unit_min"].shift(5)

        #self.df["fill_rate_shift_5_max"] = self.df["fill_rate_max"].shift(5)
        self.df["kl_invoice_shift_5_max"] = self.df["kl_invoice_max"].shift(5)
        self.df["kl_order_shift_5_max"] = self.df["kl_order_max"].shift(5)
        self.df["Order Qty in Base unit_shift_5_max"] = self.df["Order Qty in Base unit_max"].shift(5)
        self.df["Invoice Qty in Base Unit_shift_5_max"] = self.df["Invoice Qty in Base Unit_max"].shift(5)

#        self.df["fill_rate_shift_5_std"] = self.df["fill_rate_std"].shift(5)
#        self.df["kl_invoice_shift_5_std"] = self.df["kl_invoice_std"].shift(5)
#        self.df["kl_order_shift_5_std"] = self.df["kl_order_std"].shift(5)
#        self.df["Order Qty in Base unit_shift_5_std"] = self.df["Order Qty in Base unit_std"].shift(5)
#        self.df["Invoice Qty in Base Unit_shift_5_std"] = self.df["Invoice Qty in Base Unit_std"].shift(5)

        #self.df["fill_rate_shift_5_mean"] = self.df["fill_rate_mean"].shift(5)
        self.df["kl_invoice_shift_5_mean"] = self.df["kl_invoice_mean"].shift(5)
        self.df["kl_order_shift_5_mean"] = self.df["kl_order_mean"].shift(5)
        self.df["Order Qty in Base unit_shift_5_mean"] = self.df["Order Qty in Base unit_mean"].shift(5)
        self.df["Invoice Qty in Base Unit_shift_5_mean"] = self.df["Invoice Qty in Base Unit_mean"].shift(5)

        #self.df["fill_rate_shift_6_sum"] = self.df["fill_rate_sum"].shift(6)
        self.df["kl_invoice_shift_6_sum"] = self.df["kl_invoice_sum"].shift(6)
        self.df["kl_order_shift_6_sum"] = self.df["kl_order_sum"].shift(6)
        self.df["Order Qty in Base unit_shift_6_sum"] = self.df["Order Qty in Base unit_sum"].shift(6)
        self.df["Invoice Qty in Base Unit_shift_6_sum"] = self.df["Invoice Qty in Base Unit_sum"].shift(6)

        #self.df["fill_rate_shift_6_min"] = self.df["fill_rate_min"].shift(6)
        self.df["kl_invoice_shift_6_min"] = self.df["kl_invoice_min"].shift(6)
        self.df["kl_order_shift_6_min"] = self.df["kl_order_min"].shift(6)
        self.df["Order Qty in Base unit_shift_6_min"] = self.df["Order Qty in Base unit_min"].shift(6)
        self.df["Invoice Qty in Base Unit_shift_6_min"] = self.df["Invoice Qty in Base Unit_min"].shift(6)

        #self.df["fill_rate_shift_6_max"] = self.df["fill_rate_max"].shift(6)
        self.df["kl_invoice_shift_6_max"] = self.df["kl_invoice_max"].shift(6)
        self.df["kl_order_shift_6_max"] = self.df["kl_order_max"].shift(6)
        self.df["Order Qty in Base unit_shift_6_max"] = self.df["Order Qty in Base unit_max"].shift(6)
        self.df["Invoice Qty in Base Unit_shift_6_max"] = self.df["Invoice Qty in Base Unit_max"].shift(6)

#        self.df["fill_rate_shift_6_std"] = self.df["fill_rate_std"].shift(6)
#        self.df["kl_invoice_shift_6_std"] = self.df["kl_invoice_std"].shift(6)
#        self.df["kl_order_shift_6_std"] = self.df["kl_order_std"].shift(6)
#        self.df["Order Qty in Base unit_shift_6_std"] = self.df["Order Qty in Base unit_std"].shift(6)
#        self.df["Invoice Qty in Base Unit_shift_6_std"] = self.df["Invoice Qty in Base Unit_std"].shift(6)

        #self.df["fill_rate_shift_6_mean"] = self.df["fill_rate_mean"].shift(6)
        self.df["kl_invoice_shift_6_mean"] = self.df["kl_invoice_mean"].shift(6)
        self.df["kl_order_shift_6_mean"] = self.df["kl_order_mean"].shift(6)
        self.df["Order Qty in Base unit_shift_6_mean"] = self.df["Order Qty in Base unit_mean"].shift(6)
        self.df["Invoice Qty in Base Unit_shift_6_mean"] = self.df["Invoice Qty in Base Unit_mean"].shift(6)

        self.df.drop([ "kl_invoice_sum", "kl_order_sum", "Order Qty in Base unit_sum",
                      "Invoice Qty in Base Unit_sum"], axis=1, inplace=True)

        self.df.drop([ "kl_invoice_min", "kl_order_min", "Order Qty in Base unit_min",
                      "Invoice Qty in Base Unit_min"], axis=1, inplace=True)

        self.df.drop([ "kl_invoice_max", "kl_order_max", "Order Qty in Base unit_max",
                      "Invoice Qty in Base Unit_max"], axis=1, inplace=True)

        self.df.drop([ "kl_invoice_mean", "kl_order_mean", "Order Qty in Base unit_mean",
                      "Invoice Qty in Base Unit_mean"], axis=1, inplace=True)

#        self.df.drop(["fill_rate_std", "kl_invoice_std", "kl_order_std", "Order Qty in Base unit_std",
#                      "Invoice Qty in Base Unit_std"], axis=1, inplace=True)

        # Making crosston features..
        df_croston = self.df.groupby(['train_sku'])['Sec_Vol_Actuals_Rum_Month_sum'].apply(
            lambda x: self.Croston_TSB(x))

        df_croston = df_croston[df_croston['Demand'].notnull()]
        df_croston.reset_index(inplace=True)
        self.df['croston_fc'] = df_croston['Forecast']

        # MAKING LAG AND SHIFT VARIABLES..

        self.df['lag1'] = self.df.groupby(['train_sku'])['Sec_Vol_Actuals_Rum_Month_sum'].shift(1)
        self.df['lag2'] = self.df.groupby(['train_sku'])['Sec_Vol_Actuals_Rum_Month_sum'].shift(2)
        self.df['lag3'] = self.df.groupby(['train_sku'])['Sec_Vol_Actuals_Rum_Month_sum'].shift(3)
        self.df['lag4'] = self.df.groupby(['train_sku'])['Sec_Vol_Actuals_Rum_Month_sum'].shift(4)
        self.df['lag5'] = self.df.groupby(['train_sku'])['Sec_Vol_Actuals_Rum_Month_sum'].shift(5)
        self.df['lag6'] = self.df.groupby(['train_sku'])['Sec_Vol_Actuals_Rum_Month_sum'].shift(6)
        self.df['lag7'] = self.df.groupby(['train_sku'])['Sec_Vol_Actuals_Rum_Month_sum'].shift(7)
        self.df['lag8'] = self.df.groupby(['train_sku'])['Sec_Vol_Actuals_Rum_Month_sum'].shift(8)
        self.df['lag9'] = self.df.groupby(['train_sku'])['Sec_Vol_Actuals_Rum_Month_sum'].shift(9)
        self.df['lag10'] = self.df.groupby(['train_sku'])['Sec_Vol_Actuals_Rum_Month_sum'].shift(10)
        self.df['lag11'] = self.df.groupby(['train_sku'])['Sec_Vol_Actuals_Rum_Month_sum'].shift(11)
        self.df['lag12'] = self.df.groupby(['train_sku'])['Sec_Vol_Actuals_Rum_Month_sum'].shift(12)

        self.df['lag1_window3'] = self.df.groupby(['train_sku'])['Sec_Vol_Actuals_Rum_Month_sum'].shift(1).rolling(
            3).mean()
        self.df['lag1_window6'] = self.df.groupby(['train_sku'])['Sec_Vol_Actuals_Rum_Month_sum'].shift(1).rolling(
            6).mean()
        self.df['lag1_window9'] = self.df.groupby(['train_sku'])['Sec_Vol_Actuals_Rum_Month_sum'].shift(1).rolling(
            9).mean()
        self.df['lag1_window12'] = self.df.groupby(['train_sku'])['Sec_Vol_Actuals_Rum_Month_sum'].shift(1).rolling(
            12).mean()
        self.df['lag1_window15'] = self.df.groupby(['train_sku'])['Sec_Vol_Actuals_Rum_Month_sum'].shift(1).rolling(
            15).mean()
        self.df['lag1_window18'] = self.df.groupby(['train_sku'])['Sec_Vol_Actuals_Rum_Month_sum'].shift(1).rolling(
            18).mean()

        # lags = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        # column_name = 'Sec_Vol_Actuals_Rum_Month_sum'

        # # Create lag variables using list comprehension
        # for lag in lags:
        #     self.df[f'lag{lag}'] = [group.shift(lag) for _, group in self.df.groupby('train_sku')[column_name]]


        self.df = self.df.reset_index(drop=True)

#        self.df['fill_rate_shift_1_sum_window_3'] = self.df.groupby(['train_sku'])['fill_rate_shift_1_sum'].shift(
#            0).rolling(
#            3).mean()
        self.df["Order Qty in Base unit_shift_1_sum_window_3"] = self.df.groupby(['train_sku'])[
            'Order Qty in Base unit_shift_1_sum'].shift(0).rolling(3).mean()
        self.df["Invoice Qty in Base Unit_shift_1_sum_window_3"] = self.df.groupby(['train_sku'])[
            'Invoice Qty in Base Unit_shift_1_sum'].shift(0).rolling(3).mean()
        self.df['kl_invoice_shift_1_sum_window_3'] = self.df.groupby(['train_sku'])['kl_invoice_shift_1_sum'].shift(
            0).rolling(3).mean()
        self.df['kl_order_shift_1_sum_window_3'] = self.df.groupby(['train_sku'])['kl_order_shift_1_sum'].shift(
            0).rolling(3).mean()

#        self.df['fill_rate_shift_1_sum_window_6'] = self.df.groupby(['train_sku'])['fill_rate_shift_1_sum'].shift(
#            0).rolling(6).mean()
        self.df["Order Qty in Base unit_shift_1_sum_window_6"] = self.df.groupby(['train_sku'])[
            'Order Qty in Base unit_shift_1_sum'].shift(0).rolling(6).mean()
        self.df["Invoice Qty in Base Unit_shift_1_sum_window_6"] = self.df.groupby(['train_sku'])[
            'Invoice Qty in Base Unit_shift_1_sum'].shift(0).rolling(6).mean()
        self.df['kl_invoice_shift_1_sum_window_6'] = self.df.groupby(['train_sku'])['kl_invoice_shift_1_sum'].shift(
            0).rolling(6).mean()
        self.df['kl_order_shift_1_sum_window_6'] = self.df.groupby(['train_sku'])['kl_order_shift_1_sum'].shift(
            0).rolling(6).mean()

#        self.df['fill_rate_shift_1_sum_window_6'] = self.df.groupby(['train_sku'])['fill_rate_shift_1_sum'].shift(
#            0).rolling(6).mean()
        self.df["Order Qty in Base unit_shift_1_sum_window_6"] = self.df.groupby(['train_sku'])[
            'Order Qty in Base unit_shift_1_sum'].shift(0).rolling(6).mean()
        self.df["Invoice Qty in Base Unit_shift_1_sum_window_6"] = self.df.groupby(['train_sku'])[
            'Invoice Qty in Base Unit_shift_1_sum'].shift(0).rolling(6).mean()
        self.df['kl_invoice_shift_1_sum_window_6'] = self.df.groupby(['train_sku'])['kl_invoice_shift_1_sum'].shift(
            0).rolling(6).mean()
        self.df['kl_order_shift_1_sum_window_6'] = self.df.groupby(['train_sku'])['kl_order_shift_1_sum'].shift(
            0).rolling(6).mean()

#        self.df['fill_rate_shift_3_sum_window_3'] = self.df.groupby(['train_sku'])['fill_rate_shift_3_sum'].shift(
#            0).rolling(3).mean()
        self.df["Order Qty in Base unit_shift_3_sum_window_3"] = self.df.groupby(['train_sku'])[
            'Order Qty in Base unit_shift_3_sum'].shift(0).rolling(3).mean()
        self.df["Invoice Qty in Base Unit_shift_3_sum_window_3"] = self.df.groupby(['train_sku'])[
            'Invoice Qty in Base Unit_shift_3_sum'].shift(0).rolling(3).mean()
        self.df['kl_invoice_shift_3_sum_window_3'] = self.df.groupby(['train_sku'])['kl_invoice_shift_3_sum'].shift(
            0).rolling(3).mean()
        self.df['kl_order_shift_3_sum_window_3'] = self.df.groupby(['train_sku'])['kl_order_shift_3_sum'].shift(
            0).rolling(3).mean()

#        self.df['fill_rate_shift_2_sum_window_3'] = self.df.groupby(['train_sku'])['fill_rate_shift_2_sum'].shift(
#            0).rolling(3).mean()
        self.df["Order Qty in Base unit_shift_2_sum_window_3"] = self.df.groupby(['train_sku'])[
            'Order Qty in Base unit_shift_2_sum'].shift(0).rolling(3).mean()
        self.df["Invoice Qty in Base Unit_shift_2_sum_window_3"] = self.df.groupby(['train_sku'])[
            'Invoice Qty in Base Unit_shift_2_sum'].shift(0).rolling(3).mean()
        self.df['kl_invoice_shift_2_sum_window_3'] = self.df.groupby(['train_sku'])['kl_invoice_shift_2_sum'].shift(
            0).rolling(3).mean()
        self.df['kl_order_shift_2_sum_window_3'] = self.df.groupby(['train_sku'])['kl_order_shift_2_sum'].shift(
            0).rolling(3).mean()

#        self.df['fill_rate_shift_5_sum_window_3'] = self.df.groupby(['train_sku'])['fill_rate_shift_5_sum'].shift(
#            0).rolling(3).mean()
        self.df["Order Qty in Base unit_shift_5_sum_window_3"] = self.df.groupby(['train_sku'])[
            'Order Qty in Base unit_shift_5_sum'].shift(0).rolling(3).mean()
        self.df["Invoice Qty in Base Unit_shift_5_sum_window_3"] = self.df.groupby(['train_sku'])[
            'Invoice Qty in Base Unit_shift_5_sum'].shift(0).rolling(3).mean()
        self.df['kl_invoice_shift_5_sum_window_3'] = self.df.groupby(['train_sku'])['kl_invoice_shift_5_sum'].shift(
            0).rolling(3).mean()
        self.df['kl_order_shift_5_sum_window_3'] = self.df.groupby(['train_sku'])['kl_order_shift_5_sum'].shift(
            0).rolling(3).mean()
        
#        self.df['fill_rate_shift_6_sum_window_3'] = self.df.groupby(['train_sku'])['fill_rate_shift_6_sum'].shift(
#            0).rolling(3).mean()
        self.df["Order Qty in Base unit_shift_6_sum_window_3"] = self.df.groupby(['train_sku'])[
            'Order Qty in Base unit_shift_6_sum'].shift(0).rolling(3).mean()
        self.df["Invoice Qty in Base Unit_shift_6_sum_window_3"] = self.df.groupby(['train_sku'])[
            'Invoice Qty in Base Unit_shift_6_sum'].shift(0).rolling(3).mean()
        self.df['kl_invoice_shift_6_sum_window_3'] = self.df.groupby(['train_sku'])['kl_invoice_shift_6_sum'].shift(
            0).rolling(3).mean()
        self.df['kl_order_shift_6_sum_window_3'] = self.df.groupby(['train_sku'])['kl_order_shift_6_sum'].shift(
            0).rolling(3).mean()

#        self.df['fill_rate_shift_4_sum_window_3'] = self.df.groupby(['train_sku'])['fill_rate_shift_4_sum'].shift(
#            0).rolling(3).mean()
        self.df["Order Qty in Base unit_shift_4_sum_window_3"] = self.df.groupby(['train_sku'])[
            'Order Qty in Base unit_shift_4_sum'].shift(0).rolling(3).mean()
        self.df["Invoice Qty in Base Unit_shift_4_sum_window_3"] = self.df.groupby(['train_sku'])[
            'Invoice Qty in Base Unit_shift_4_sum'].shift(0).rolling(3).mean()
        self.df['kl_invoice_shift_4_sum_window_3'] = self.df.groupby(['train_sku'])['kl_invoice_shift_4_sum'].shift(
            0).rolling(3).mean()
        self.df['kl_order_shift_4_sum_window_3'] = self.df.groupby(['train_sku'])['kl_order_shift_4_sum'].shift(
            0).rolling(3).mean()

        self.df.fillna(0, inplace=True)

        # Events
        # self.df["EVENTS"] = 0
        # ind = self.df[self.df["month"] == 1].index
        # self.df.loc[ind, "EVENTS"] = 1

        # ind = self.df[self.df["month"] == 5].index
        # self.df.loc[ind, "EVENTS"] = 1

        # ind = self.df[self.df["month"] == 8].index
        # self.df.loc[ind, "EVENTS"] = 1

        # ind = self.df[self.df["month"] == 10].index
        # self.df.loc[ind, "EVENTS"] = 1

        event_months = [1, 5, 8, 10]
        self.df["EVENTS"] = self.df["month"].isin(event_months).astype(int)


        condition = ~((self.df["month"].isin([1, 2, 3])) & (self.df["year"] == 2020))
        df_nov = self.df[condition]

        # reming data from month 1 to 10 in 2017 due to
        # df_nov = self.df[(self.df["month"] != 1) | (self.df["year"] != 2017)]
        # df_nov = df_nov[(df_nov["month"] != 2) | (df_nov["year"] != 2017)]
        # df_nov = df_nov[(df_nov["month"] != 3) | (df_nov["year"] != 2017)]
        # df_nov = df_nov[(df_nov["month"] != 4) | (df_nov["year"] != 2017)]
        # df_nov = df_nov[(df_nov["month"] != 5) | (df_nov["year"] != 2017)]
        # df_nov = df_nov[(df_nov["month"] != 6) | (df_nov["year"] != 2017)]
        # df_nov = df_nov[(df_nov["month"] != 7) | (df_nov["year"] != 2017)]
        # df_nov = df_nov[(df_nov["month"] != 8) | (df_nov["year"] != 2017)]
        # df_nov = df_nov[(df_nov["month"] != 9) | (df_nov["year"] != 2017)]
        # df_nov = df_nov[(df_nov["month"] != 10) | (df_nov["year"] != 2017)]

        try:

            df_nov['portfolio_name_first'] = df_nov['portfolio_name_first'].replace(0, 'NA')
            df_nov['sub_channel_group_first'] = df_nov['sub_channel_group_first'].replace(0, 'NA')
            # df_nov.to_csv(os.path.join(self.data_path, "REGRESSION_PROCESSED_CO_category.csv"), index=False)
            df_nov.to_parquet(os.path.join(self.data_path, "REGRESSION_PROCESSED_CO_category.parquet.gzip"), index=False, compression= "gzip")
        except Exception as e:
            print("Error while saving fetaure engineering dataset...", e)
            raise (e)

    def Croston_TSB(self, ts, extra_periods=1, alpha=0.4, beta=0.4):
        d = np.array(ts)  # Transform the input into a numpy array
        cols = len(d)  # Historical period length
        d = np.append(d, [np.nan] * extra_periods)  # Append np.nan into the demand array to cover future periods

        # level (a), probability(p) and forecast (f)
        a, p, f = np.full((3, cols + extra_periods), np.nan)
        # Initialization
        first_occurence = np.argmax(d[:cols] > 0)
        a[0] = d[first_occurence]
        p[0] = 1 / (1 + first_occurence)
        f[0] = p[0] * a[0]

        # Create all the t+1 forecasts
        for t in range(0, cols):
            if d[t] > 0:
                a[t + 1] = alpha * d[t] + (1 - alpha) * a[t]
                p[t + 1] = beta * (1) + (1 - beta) * p[t]
            else:
                a[t + 1] = a[t]
                p[t + 1] = (1 - beta) * p[t]
            f[t + 1] = p[t + 1] * a[t + 1]

        # Future Forecast
        a[cols + 1:cols + extra_periods] = a[cols]
        p[cols + 1:cols + extra_periods] = p[cols]
        f[cols + 1:cols + extra_periods] = f[cols]

        df = pd.DataFrame.from_dict({"Demand": d, "Forecast": f, "Period": p, "Level": a, "Error": d - f})
        return df
    
    def run(self):
        """It is the driver function of data merge.."""
        print("In driver function of datamerge..")
        print("loading Dataset")
        self.load_dataset()

        print("Merge Dataset")
        self.merge_data(self.month, self.year)
        #All good

        print("Aggregation")
        self.make_aggregation()
        #All Good
        
        print("Feature Enigneering")
        self.start_fetaure_engineering()


if __name__ == "__main__":
    fe = feature_enginnerring()
    print(fe.data_path)
    fe.run()

