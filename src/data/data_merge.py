import pandas as pd
import numpy as np
import time
import datetime
import os
import gc

from dateutil.relativedelta import relativedelta
from tqdm import tqdm

from configs import config

class Datamerge():
    def __init__(self, day,month, year):
        """Calling constructor function of datamerge class"""
        self.vw =  None
        self.sku_daily = None
        self.mtds = None
        self.fill_rate = None
        self.CO = None
        self.customer = None
        self.material = None
        self.brand = None
        self.turnover = None
        self.realignment = None
        self.sku_realignment = None
        self.inactive = None
        self.merge_vw_mtds = None
        self.vw_mtds_fill_rate = None
        # self.vw_mtds_fill_rate_masters_in_realignmnet = None
        self.vw_mtds_fill_rate_masters_in_realignmnet = None
        self.day = day
        self.month = month
        self.year = year
		#self.fill_rate_fy18 = None
		#self.fill_rate_fy19=None
		#self.fill_rate_fy20=None
		#self.fill_rate_fy21=None
		#self.fill_rate_fy22=None
        # base_directory = "/data/anuj/MTEcom Legacy/10 Nov"
        base_directory = config.BASE_DIRECTORY
        self.outer_path = os.path.join(base_directory, "data", "interim")

        self.data_path = os.path.join(base_directory,  "data", "interim", str(self.month) + "_" + str(self.year))

        

									  
		
    def start_preprocess_data(self):
        # """In this function we make data to new version. So that we can merge
        # according to current month and current year.."""
        #
        # # 1. Read fetched and current version of vw table.
        #
        # sample = open('logs.txt', 'a')
        print("Reading vw table...")
        self.vw = pd.read_parquet(os.path.join(self.outer_path, "vw_till_feb_2020.parquet.gzip"))
        self.vw = self.vw[self.vw['year'] >= 2020] # Year Filter, data from 2020 and above
        #self.vw.drop("Unnamed: 0", axis=1, inplace=True)
        #print(self.vw.info())
        print("Reading of vw table completed...")


        print("preprocessing on vw table started...")
        #Reading Previous month's vw table...

        tmp_vw = pd.read_parquet(os.path.join(self.data_path, "".join(("vw", str(self.month), str(self.year), '.parquet.gzip'))))


        #Converting the date column in date time format...
        try:
            tmp_vw["month_date"] = pd.to_datetime(tmp_vw["month_date"], format="%Y-%m-%d")
            tmp_vw["month"] = tmp_vw["month_date"].dt.month
            tmp_vw["year"] = tmp_vw["month_date"].dt.year
            tmp_vw.rename(columns={'distributor_code':'Distributor_Code'},inplace=True)
        except Exception as e:
            print("Error while converting month_date column in date time format..")

        # group by vw table according to dist-code, mat_code, year, month
        tmp_vw.rename(columns={'distributor_code':'Distributor_Code','sec_vol_actuals_rum_month':'Sec_Vol_Actuals_Rum_Month','sec_vol_apo_plan_rum_month':'Sec_Vol_Apo_Plan_Rum_Month'},inplace=True)
        
        # List of columns to sum
        columns_to_sum = ['Sec_Vol_Actuals_Rum_Month', 'Sec_Vol_Apo_Plan_Rum_Month']

        # Group by and sum specific columns
        tmp_vw = tmp_vw.groupby(by=["material_code", "Distributor_Code", "month", "year"], as_index=False)[columns_to_sum].sum()

        # tmp_vw.to_parquet(os.path.join(self.data_path, "0000.parquet.gzip"), compression='gzip', index=False)

        # Updating the data of vw table..
        # self.vw = self.vw.append(tmp_vw)
        self.vw = pd.concat([self.vw, tmp_vw])

        self.vw = self.vw.groupby(by=["material_code", "Distributor_Code", "month", "year"], as_index=False).sum()
 
        #Following 1 line code added by AMEY on 16-12-2020 to remove data of months greater than or equal to current month    
        self.vw = self.vw.drop(self.vw[(self.vw['month'] >= self.month) & (self.vw['year'] >= self.year)].index)

        # self.vw.to_csv(os.path.join(self.data_path, "1111.csv"), index=False)

        del tmp_vw
        gc.collect()

        print("Preprocessing of vw table completed...")
        # Reading sku daily

        print("Reading sku daily table..")
        self.sku_daily = pd.read_parquet(
            os.path.join(self.data_path, "".join(("sku_daily", str(self.month), str(self.year), '.parquet.gzip'))))

        print("Reading of  sku daily table completed..")

       # print(self.sku_daily.info())
        print(self.sku_daily)


        print("Preprocessing sku daily table...")
        # converting month-date into date time format
        try:
            self.sku_daily["month_date"] = pd.to_datetime(self.sku_daily["month_date"], format="%Y-%m-%d")
            self.sku_daily["month"] = self.sku_daily["month_date"].dt.month
            self.sku_daily["year"] = self.sku_daily["month_date"].dt.year
        except Exception as e:
            print("Error while converting month date column into date format in sku daily..", e)

        # Formatting sku daily table.
        print("Performing cleaning operation on sku daily table...")

        self.sku_daily.rename(columns={"apo": "Sec_Vol_Apo_Plan_Rum_Month"}, inplace=True)
        self.sku_daily.drop("month_date", axis=1, inplace=True)
        self.sku_daily["Sec_Vol_Actuals_Rum_Month"] = 0
        self.sku_daily.rename(columns={"distributor_code": "Distributor_Code"}, inplace=True)

                # if self.sku_daily["Distributor_Code"].dtype != 'int64' and self.sku_daily["Distributor_Code"].dtype != 'int32':
                #     self.sku_daily['Distributor_Code'] = self.sku_daily["Distributor_Code"].astype(str).str.replace(' ', '')

        desired_dtypes = ['int64', 'int32']
        if self.sku_daily["Distributor_Code"].dtype not in desired_dtypes:
            self.sku_daily['Distributor_Code'] = self.sku_daily['Distributor_Code'].str.replace(' ', '')



                # Formatting column type of vw and sku daily data type.
                # self.sku_daily['material_code'] = self.sku_daily['material_code'].astype('float')
                # self.sku_daily['material_code'] = self.sku_daily['material_code'].astype('int')

                # self.vw['material_code'] = self.vw['material_code'].astype('float')
                # self.vw['material_code'] = self.vw['material_code'].astype('int')

                # self.sku_daily['Distributor_Code'] = self.sku_daily['Distributor_Code'].astype('float')
                # self.sku_daily['Distributor_Code'] = self.sku_daily['Distributor_Code'].astype('int')

                # self.vw['Distributor_Code'] = self.vw['Distributor_Code'].astype('float')
                # self.vw['Distributor_Code'] = self.vw['Distributor_Code'].astype('int')

        columns_to_convert_to_int = ["material_code", "Distributor_Code"]

        # Use applymap to convert multiple columns to int
        self.sku_daily[columns_to_convert_to_int] = self.sku_daily[columns_to_convert_to_int].applymap(lambda x: int(float(x)))
        self.vw[columns_to_convert_to_int] = self.vw[columns_to_convert_to_int].applymap(lambda x: int(float(x)))


        print("Cleaning on sku_daily table finished....")

        # appending sku_daily into appended version of vw table.
        if self.vw.shape[1] == self.sku_daily.shape[1]:

            self.vw.reset_index(drop=True, inplace=True)
            print("Merging vw table and sku_daily table...")
            # self.vw = self.vw.append(self.sku_daily)
            self.vw = pd.concat([self.vw, self.sku_daily])

            # Saving new VW table...
            self.vw = self.vw.groupby(by=["material_code", "Distributor_Code", "month", "year"], as_index=False).sum()
            print("Merging of vw table and sku_daily table finished...")

            # self.vw.to_csv(os.path.join(self.data_path, "2222.csv"), index=False)

            print("Saving updated vw table....")

                        # self.vw.to_csv(os.path.join(self.data_path, "vw_current1.csv"))

            # self.vw.to_parquet(self.data_path, "vw_current1.parquet.gzip", index=False, engine='pyarrow')
            data_path = self.data_path  # Replace with the correct path

            # Ensure the directory exists
            os.makedirs(data_path, exist_ok=True)

            # Save the DataFrame to a Parquet file with gzip compression
            self.vw.to_parquet(os.path.join(data_path, "vw_current1.parquet.gzip"), compression='gzip', index=False)


            print("Updated vw table saved....")
        else:
            print("Can't merge vw table and sku daily due to different shape", self.vw.shape[1],
                  self.sku_daily.shape[1])
            raise ("Raise error")


        # Garbage collection...

        self.sku_daily = None
        print("garbage collected...", gc.collect())

        # Reading current version and fetched version of mtds table
        print("Reading mtds table....")
        try:
            tmp_mtds = pd.read_parquet(os.path.join(self.data_path, "".join(("ret_sku_daily", str(self.month), str(self.year), ".parquet.gzip"))))
            tmp_mtds.rename(columns = {'distributor_code':'Distributor_code','sec_vol_actuals_rum':'rum'},inplace=True)
            
            #tmp_mtds = pd.read_csv("D:\\Amey\\Multiple_MT\\data\\9_2020\\mtds92020.csv")
            tmp_mtds = tmp_mtds[['Distributor_code', 'material_code', 'month_date', 'rum']]
            
            self.mtds = pd.read_parquet(os.path.join(self.outer_path, "".join(("mtds_10_2_2020", '.parquet.gzip'))))
            # self.mtds = self.mtds[self.mtds['year'] >= '2020'] # there is no year column
            self.mtds.drop('finalChains_Ho',axis=1,inplace=True)
            
            ret_sku_fy21 = pd.read_parquet(os.path.join(self.outer_path, "".join(("ret_sku_fy_21", '.parquet.gzip'))))
            ret_sku_fy22 = pd.read_parquet(os.path.join(self.outer_path, "".join(("ret_sku_fy_22", '.parquet.gzip'))))
			
			# Appending sec_actuals rum
            if self.mtds.shape[1] == ret_sku_fy21.shape[1]:
                self.mtds = pd.concat([self.mtds, ret_sku_fy21], ignore_index=True)

            if self.mtds.shape[1] == ret_sku_fy22.shape[1]:
                self.mtds = pd.concat([self.mtds, ret_sku_fy22], ignore_index=True)

						
				
            #self.mtds = self.mtds[self.mtds['ýear'] >= '2018'] # It will take data from 2018 and above
            #mtds = pd.read_csv("D:\\Amey\\Multiple_MT\\data\\mtds_10_2_2020.csv")

        except Exception as e:
            print("Error while reading mtds table..")
            raise ("Error")

        print("Reading mtds table finished...")

        print("Cleaning mtds table started...")
        try:
            tmp_mtds["month_date"] = pd.to_datetime(tmp_mtds["month_date"], infer_datetime_format=True)
            tmp_mtds["month"] = tmp_mtds["month_date"].dt.month
            tmp_mtds["day"] = tmp_mtds["month_date"].dt.day
            tmp_mtds["year"] = tmp_mtds["month_date"].dt.year
            

            self.mtds["month_date"] = pd.to_datetime(self.mtds["month_date"], infer_datetime_format=True)
            self.mtds["month"] = self.mtds["month_date"].dt.month
            self.mtds["day"] = self.mtds["month_date"].dt.day
            self.mtds["year"] = self.mtds["month_date"].dt.year





        except Exception as e:
            print("Error while date column in mtds..", e)

        # Coverting column into proper format for appending.

        try:
            # tmp_mtds["Distributor_code"] = tmp_mtds["Distributor_code"].astype('float')
            # tmp_mtds["Distributor_code"] = tmp_mtds["Distributor_code"].astype('int')
            # tmp_mtds["material_code"] = tmp_mtds["material_code"].astype('float')
            # tmp_mtds["material_code"] = tmp_mtds["material_code"].astype('int')

            # self.mtds["Distributor_code"] = self.mtds["Distributor_code"].astype('float')
            # self.mtds["Distributor_code"] = self.mtds["Distributor_code"].astype('int')
            # self.mtds["material_code"] = self.mtds["material_code"].astype('float')
            # self.mtds["material_code"] = self.mtds["material_code"].astype('int')

            # List of columns to convert to int
            columns_to_convert_to_int = ["material_code", "Distributor_code"]

            # Use applymap to convert multiple columns to int
            tmp_mtds[columns_to_convert_to_int] = tmp_mtds[columns_to_convert_to_int].applymap(lambda x: int(float(x)))
            self.mtds[columns_to_convert_to_int] = self.mtds[columns_to_convert_to_int].applymap(lambda x: int(float(x)))

        except Exception as e:
            print("Error while converting columns into proper data types of mtds..", e)

        print("Cleaning in mtds table finished...")


        

        # Updating mtds table....
        if self.mtds.shape[1] == tmp_mtds.shape[1]:
            self.mtds = pd.concat([self.mtds, tmp_mtds])
            
            #Following 1 line code added by AMEY on 16-12-2020 to remove data of months greater than current month
            self.mtds = self.mtds.drop(self.mtds[(self.mtds['month'] > self.month) & (self.mtds['year'] >= self.year)].index)

            print("Saving updated version of mtds table....")
            self.mtds.to_csv(os.path.join(self.data_path, "mtds_current1.csv"), index=False)
            print("Mtds table saved...")

        else:
            print("Current and fetched version of mtds are different can't append.")
            raise ("Error")

        del tmp_mtds
        gc.collect()

        # Taking first 10 days of data
        # Changing this code for block level data
        self.mtds = self.mtds[self.mtds['day'] < self.day]



        # Grouping of mtds table
        # self.mtds = self.mtds.groupby(by=["Distributor_code", "material_code", "year", "month"], as_index=False).sum()

        columns_to_sum = ['rum'] 

        # # Group by specified columns and aggregate other columns
        self.mtds = self.mtds.groupby(by=["Distributor_code", "material_code", "year", "month"], as_index=False)[columns_to_sum].sum()


        print("shape of mtds and vw table is...", self.mtds.shape, self.vw.shape)


        # Coverting column into proper format for merging
        # self.vw["material_code"] = self.vw["material_code"].astype('str')
        # self.mtds["material_code"] = self.mtds["material_code"].astype('str')

        # self.vw["Distributor_Code"] = self.vw["Distributor_Code"].astype('str')
        # self.mtds["Distributor_code"] = self.mtds["Distributor_code"].astype('str')

        # List of columns to convert to string
        columns_to_convert = ["material_code", "Distributor_Code"]
    
        # Use applymap to convert multiple columns to string
        self.vw[columns_to_convert] = self.vw[columns_to_convert].applymap(lambda x: str(x))

        columns_to_convert = ["material_code", "Distributor_code"]
        self.mtds[columns_to_convert] = self.mtds[columns_to_convert].applymap(lambda x: str(x))


        # Merging of vw table for mtds table...
        print("Merging vw table and mtds table.....")
        try:
            self.merge_vw_mtds = pd.merge(self.vw,
                                          self.mtds[["Distributor_code", "material_code", "year", "month", "rum"]],
                                          right_on=['Distributor_code', 'material_code', 'year', 'month'],
                                          left_on=["Distributor_Code", "material_code", "year", "month"], how="left")
        except Exception as e:
            print("Error while merging of mtds and vw table..", e)
            raise ("Error")

        self.vw = None
        self.mtds = None

        print("shape of merge_vw_mtds is..", self.merge_vw_mtds.shape)

        print(self.merge_vw_mtds[self.merge_vw_mtds['Distributor_code'].isnull()])
############################################################################################## Fill Rate ##########################33
        # Fill_rate.......
        
        
        # Reading historical fill rate file
        # fill_rate_fy18 = pd.read_csv(os.path.join(self.outer_path, "fill_rate_fy18.csv")) # fill rate fy18 file
        fill_rate_fy18 = pd.read_parquet(os.path.join(self.outer_path, "fill_rate_fy18.parquet.gzip"))
        fill_rate_fy18["P.O. Date"] = pd.to_datetime(fill_rate_fy18["P.O. Date"], format="%Y-%m-%d")
        
        
        index_names = fill_rate_fy18[(fill_rate_fy18['Reason Category'] == 'Chain issue') | (fill_rate_fy18['Reason Category'] == 'Forecast mismatch') | (fill_rate_fy18['Reason Category'] == 'Commercial issue')].index
        
        # drop these given row indexes from dataFrame
        fill_rate_fy18.drop(index_names, inplace = True)
        
        # fill_rate_fy19 = pd.read_csv(os.path.join(self.outer_path, "fill_rate_fy19.csv")) # fill rate fy19 file
        fill_rate_fy19 = pd.read_parquet(os.path.join(self.outer_path, "fill_rate_fy19.parquet.gzip"))
        fill_rate_fy19["P.O. Date"] = pd.to_datetime(fill_rate_fy19["P.O. Date"], format="%Y-%m-%d")
        
        index_names = fill_rate_fy19[(fill_rate_fy19['Reason Category'] == 'Chain issue') | (fill_rate_fy19['Reason Category'] == 'Forecast mismatch') | (fill_rate_fy19['Reason Category'] == 'Commercial issue')].index
        
        # drop these given row indexes from dataFrame
        fill_rate_fy19.drop(index_names, inplace = True)
        
        
        
        fill_rate_fy20 = pd.read_parquet(os.path.join(self.outer_path, "fill_rate_fy20.parquet.gzip")) # fill rate fy20 file
        
        fill_rate_fy20.drop(['Unnamed: 0'],axis=1,inplace=True)
        
        index_names = fill_rate_fy20[(fill_rate_fy20['Reason Category'] == 'Chain issue') | (fill_rate_fy20['Reason Category'] == 'Forecast mismatch') | (fill_rate_fy20['Reason Category'] == 'Commercial issue')].index
        
        # drop these given row indexes from dataFrame
        fill_rate_fy20.drop(index_names, inplace = True)
        
        fill_rate_fy21 = pd.read_parquet(os.path.join(self.outer_path, "fill_rate_fy21_.parquet.gzip")) # fill rate fy21 file
        fill_rate_fy21["P.O. Date"] = pd.to_datetime(fill_rate_fy21["P.O. Date"], format="%Y-%m-%d")
        fill_rate_fy21.drop(['Unnamed: 0'],axis=1,inplace=True)
        
        index_names = fill_rate_fy21[(fill_rate_fy21['Reason Category'] == 'Chain issue') | (fill_rate_fy21['Reason Category'] == 'Forecast mismatch') | (fill_rate_fy21['Reason Category'] == 'Commercial issue')].index
        
        # drop these given row indexes from dataFrame
        fill_rate_fy21.drop(index_names, inplace = True)

        
        fill_rate_fy22 = pd.read_parquet(os.path.join(self.outer_path, "fill_rate_fy22_.parquet.gzip")) # fill rate fy22 file
        fill_rate_fy22["P.O. Date"] = pd.to_datetime(fill_rate_fy22["P.O. Date"], format="%Y-%m-%d")
        fill_rate_fy22.drop(['Unnamed: 0'],axis=1,inplace=True)
        
        index_names = fill_rate_fy22[(fill_rate_fy22['Reason Category'] == 'Chain issue') | (fill_rate_fy22['Reason Category'] == 'Forecast mismatch') | (fill_rate_fy22['Reason Category'] == 'Commercial issue')].index
        
        # drop these given row indexes from dataFrame
        fill_rate_fy22.drop(index_names, inplace = True)
        
        fill_rate_fy23 = pd.read_parquet(os.path.join(self.outer_path, "fill_rate_fy23_.parquet.gzip")) # fill rate fy23 file

        # fill_rate_fy23["P.O. Date"] = pd.to_datetime(fill_rate_fy23["P.O. Date"], format="%Y-%m-%d")
        fill_rate_fy23["P.O. Date"] = pd.to_datetime(fill_rate_fy23["P.O. Date"], format="%Y-%m-%d %H:%M:%S")

        fill_rate_fy23.drop(['Unnamed: 0'],axis=1,inplace=True)
        
        index_names = fill_rate_fy23[(fill_rate_fy23['Reason Category'] == 'Chain issue') | (fill_rate_fy23['Reason Category'] == 'Forecast mismatch') | (fill_rate_fy23['Reason Category'] == 'Commercial issue')].index
        
        # drop these given row indexes from dataFrame
        fill_rate_fy23.drop(index_names, inplace = True)


        
        
        # Reading current and fetched version of fill rate..
        print("Reading fill rate files...")
        fill_rate_new = pd.read_parquet(os.path.join(self.data_path, "fill_rate_new.parquet.gzip"))
        # ,encoding='cp1252')
        #fill_rate_new = pd.read_csv("D:\\Amey\\Multiple_MT\\data\\9_2021\\fill_rate_new.csv",encoding='cp1252')
        
        # get names of indexes for which Reason category - Chain issue , Forecast mismatch, Commercial issue

        index_names = fill_rate_new[(fill_rate_new['Reason Category'] == 'Chain issue') | (fill_rate_new['Reason Category'] == 'Forecast mismatch') | (fill_rate_new['Reason Category'] == 'Commercial issue')].index
        
        #print(index_names)
        # drop these given row indexes from dataFrame
        fill_rate_new.drop(index_names, inplace = True)
        
                #self.fill_rate = pd.read_csv(os.path.join(self.outer_path, "fill_rate_current.csv"),encoding='cp1252')  # Rename april fy23 file as fill rate current
        
        #self.fill_rate = self.fill_rate.append(self.fill_rate_fy22,ignore_index=True)
        #self.fill_rate = self.fill_rate.append(self.fill_rate_fy21,ignore_index=True)
        #self.fill_rate = self.fill_rate.append(self.fill_rate_fy19,ignore_index=True)
        #self.fill_rate = self.fill_rate.append(self.fill_rate_fy18,ignore_index=True)
        
        # get names of indexes for which Reason category - Chain issue , Forecast mismatch, Commercial issue
        
        #index_names = self.fill_rate[(self.fill_rate['Reason category'] == 'Chain issue') | (self.fill_rate['Reason category'] == 'Forecast mismatch') | (self.fill_rate['Reason category'] == 'Commercial issue')].index
        
        # drop these given row indexes from dataFrame
        
        #self.fill_rate.drop(index_names, inplace = True)
        #Following 3 lines edited by Amey for daily code
        #fill_rate = pd.read_csv("D:\\Amey\\Multiple_MT\\data\\fill_rate_current.csv",  encoding="ISO-8859–1")
        #fill_rate.dtypes
        #self.fill_rate = self.fill_rate.drop(self.fill_rate[(self.fill_rate['month'] >= self.month) & (self.fill_rate['year'] >= self.year)].index)
        
        #fill_rate = fill_rate.drop(fill_rate[(fill_rate['month'] > 9) & (fill_rate['year'] >= 2020)].index)
        #fill_rate1 = fill_rate.drop(fill_rate[(fill_rate['year'] < 2020)].index)
        #fill_rate2 = fill_rate1.drop(fill_rate1[(fill_rate1['month'] <= 5)].index)
        #fill_rate2.to_csv("D:\\Amey\\Multiple_MT\\data\\fill_rate_current21.csv", index=False)

        
        
        
        
        # Cleaning of new fill_rate
        print("preprocessing fill rate files...")
        try:
            fill_rate_new.rename(columns={"P/O/ Date": "P.O. Date"}, inplace=True)
            fill_rate_new.rename(columns={"Expection type": "Exception type"}, inplace=True)
            fill_rate_new.rename(columns={"Reason code Description": "Reason for not service"}, inplace=True)
            fill_rate_new.rename(columns={"Order_NOS": "Order Qty in Base unit"}, inplace=True)
            fill_rate_new.rename(columns={"Invoice_Nos ": "Invoice Qty in Base Unit"}, inplace=True)
            #fill_rate_new.rename(columns={"Reason code Description": "Reason for not service"}, inplace=True)
        except Exception as e:
            print("Fill rate renaming po date column.")

        try:
            fill_rate_new["P.O. Date"] = pd.to_datetime(fill_rate_new["P.O. Date"], format="%Y-%m-%d")
            #fill_rate_new["P.O. Date"] = pd.to_datetime(fill_rate_new["P.O. Date"])
            fill_rate_new["month"] = fill_rate_new["P.O. Date"].dt.month
            fill_rate_new["day"] = fill_rate_new["P.O. Date"].dt.day
            fill_rate_new["year"] = fill_rate_new["P.O. Date"].dt.year
            fill_rate_new["Invoice Date"] = fill_rate_new["P.O. Date"]
        except Exception as e:
            print("Error while converting date column in fill rate..")
            raise ("Error")
        
        if self.month == 5:
            self.fill_rate = fill_rate_new
            
        else: 
            self.fill_rate = pd.read_parquet(os.path.join(self.outer_path, "fill_rate_current.parquet.gzip"))
            # ,encoding='cp1252')  # Rename april fy23 file as fill rate current
            self.fill_rate.to_csv(os.path.join(self.outer_path, "fill_rate_current_bkp.csv"), index=False)

        
        #AMEY modified code on 21-12-2020
        
        #Date to drop last month fill rate data
#        fill
#        x = datetime.datetime(self.year, self.month, 1)
#        x = datetime.datetime(year, month, 1)
#        cut_date = x + relativedelta(months=-1)
#        cut_date = pd.to_datetime(cut_date,format="%Y-%m-%d")
#        #self.fill_rate = self.fill_rate[self.fill_rate.P.O. Date <= cut_date ]
#        self.fill_rate=self.fill_rate[~(self.fill_rate['P.O. Date']<'cut_date')]
#        fill_rate1 = fill_rate[fill_rate['P.O. Date'] < cut_date]
#        
#        min(fill_rate["P.O. Date"])
#        max(fill_rate["P.O. Date"])
#        min(fill_rate1["P.O. Date"])
#        max(fill_rate1["P.O. Date"])
        # Removing fill rate data of current month from previous data
#        if self.month == 1:
#            self.fill_rate = self.fill_rate[(self.fill_rate['month'] != 12) | (self.fill_rate['year'] != self.year - 1)]
#        else:
#            self.fill_rate = self.fill_rate[
#                (self.fill_rate['month'] != self.month - 1) | (self.fill_rate['year'] != self.year)]
#
#        self.fill_rate = self.fill_rate[
#                (self.fill_rate['month'] != self.month) | (self.fill_rate['year']!=self.year)]
        
        
        # Removing fill rate data of current month from previous data
        if self.month == 1:
            self.fill_rate = self.fill_rate.drop(self.fill_rate[(self.fill_rate.month == 12) & (self.fill_rate.year >= self.year - 1)].index)
            self.fill_rate = self.fill_rate.drop(self.fill_rate[(self.fill_rate.month == self.month) & (self.fill_rate.year >= self.year)].index)
            
        elif self.month == 5:
            print("Do nothing to fill_rate df. It will be same as above")
        
        else:
            self.fill_rate = self.fill_rate.drop(self.fill_rate[(self.fill_rate.month >= (self.month-1)) & (self.fill_rate.year == self.year)].index)
            
        self.fill_rate.to_csv(os.path.join(self.outer_path, "fill_rate_file_check.csv"), index=False)
        

        #cols_to_include_fill_rate = ["Sales Order No.", "SKU", "Plant", "P.O. Date", 'Order Qty in Base unit',
         #                            'Invoice Qty in Base Unit',
          #                           'Chain Name', 'Reason for not service', 'Case pack', 'Chain Type',
           #                          'Price per Case', 'Customer',
            #                         'month', "Invoice Date", "Exception type", 'day', 'year']
                                     
        cols_to_include_fill_rate = ['P.O. Number','Sales Order No.','Customer','P.O. Date','year','month','day',
                                        'Plant','SKU','Order Qty in Base unit',
                                   'Invoice Qty in Base Unit','Invoice Date','Case pack',
                                   'Price per Case','Reason for not service','Reason Category']

        print("preprocessing of fill rate files completed...")

        self.fill_rate = self.fill_rate[cols_to_include_fill_rate]
        fill_rate_new = fill_rate_new[cols_to_include_fill_rate]
        
        # Appending fill rate
        if self.month == 5:
            self.fill_rate = fill_rate_new
            self.fill_rate.to_csv(os.path.join(self.outer_path, "fill_rate_current.csv"), index=False)
            
        else:
            # self.fill_rate = self.fill_rate.append(fill_rate_new)
            self.fill_rate = pd.concat([self.fill_rate, fill_rate_new], ignore_index=True)
			#self.fill_rate = self.fill_rate.append(fill_rate_new)
            self.fill_rate.to_csv(os.path.join(self.outer_path, "fill_rate_current.csv"), index=False)
			
        # Appending historical fill rate
            #self.fill_rate = self.fill_rate.append(fill_rate_fy18, ignore_index=True)
            #self.fill_rate = self.fill_rate.append(fill_rate_fy19, ignore_index=True)
            # self.fill_rate = self.fill_rate.append(fill_rate_fy20, ignore_index=True)
            # self.fill_rate = self.fill_rate.append(fill_rate_fy21, ignore_index=True)
            # self.fill_rate = self.fill_rate.append(fill_rate_fy22, ignore_index=True)
            # self.fill_rate = self.fill_rate.append(fill_rate_fy23, ignore_index=True)

        dataframes_to_concat = [self.fill_rate, fill_rate_fy21, fill_rate_fy22, fill_rate_fy23]
        dataframes_to_concat = [self.fill_rate, fill_rate_fy20, fill_rate_fy21, fill_rate_fy22, fill_rate_fy23]
        self.fill_rate = pd.concat(dataframes_to_concat, ignore_index=True)
        
        

                # self.fill_rate = self.fill_rate.dropna(subset=["SKU"])
                # self.fill_rate['SKU'] = self.fill_rate["SKU"].astype('float')
                # self.fill_rate['SKU'] = self.fill_rate["SKU"].astype('int')
                # self.fill_rate['SKU'] = self.fill_rate["SKU"].astype('str')
        self.fill_rate = self.fill_rate.dropna(subset=["SKU"])
        self.fill_rate['SKU'] = self.fill_rate['SKU'].astype(str)

#####################################################################3 Material Master #####################################################################3 Material Master
        
                # # Reading material_master
                # self.material = pd.read_parquet(
                #     os.path.join(self.data_path, "".join(('material', str(self.month), str(self.year), '.parquet.gzip'))))
                # self.material = self.material.dropna(subset=["material_code"])
                # self.material['material_code'] = self.material['material_code'].astype('float')
                # self.material['material_code'] = self.material['material_code'].astype('int')
                # self.material["material_code"] = self.material["material_code"].astype("str")



        # Reading material_master
        material_path = os.path.join(self.data_path, f"material{self.month}{self.year}.parquet.gzip")
        self.material = pd.read_parquet(material_path)

        # Drop rows with NaN values in the 'material_code' column and convert it to string
        self.material = self.material.dropna(subset=["material_code"])
        self.material['material_code'] = self.material['material_code'].astype(str)

        # Group by materila master..
        self.material = self.material.groupby(by="material_code", as_index=False).first()

        print("Merging fill rate with material master table...")
        # Merge material with fill_rate
        try:
            fill_rate1 = pd.merge(self.fill_rate, self.material[["material_code", "vol_per_unit", "uom_reporting"]],
                                  left_on=["SKU"],
                                  right_on=["material_code"], how="left")
        except Exception as e:
            print("Error while merging fill rate and material..", e)

        print("Cleaning fill rate file started...")
        # Cleaning fill rate file
        fill_rate1["aa"] = fill_rate1['Invoice Qty in Base Unit'].astype(str).str.replace(',', '')

        fill_rate1["ab"] = fill_rate1['Order Qty in Base unit'].astype(str).str.replace(',', '')

        ind = fill_rate1[fill_rate1["aa"].isnull()].index.tolist()
        fill_rate1.loc[ind, "aa"] = fill_rate1.loc[ind, "Invoice Qty in Base Unit"]
        ind = fill_rate1[fill_rate1["ab"].isnull()].index.tolist()
        fill_rate1.loc[ind, "ab"] = fill_rate1.loc[ind, "Order Qty in Base unit"]

        # fill_rate1["Order Qty in Base unit"] = fill_rate1["ab"]
        # fill_rate1["Invoice Qty in Base Unit"] = fill_rate1["aa"]

        # fill_rate1["Order Qty in Base unit"] = fill_rate1["Order Qty in Base unit"].astype("float")
        # fill_rate1["Invoice Qty in Base Unit"] = fill_rate1["Invoice Qty in Base Unit"].astype("float")

        fill_rate1["Order Qty in Base unit"] = fill_rate1["ab"]
        fill_rate1["Invoice Qty in Base Unit"] = fill_rate1["aa"]

        fill_rate1["Order Qty in Base unit"] = fill_rate1["Order Qty in Base unit"].astype("float")
        fill_rate1["Invoice Qty in Base Unit"] = fill_rate1["Invoice Qty in Base Unit"].astype("float")

        fill_rate1.drop(["ab", "aa"], axis=1, inplace=True)

        fill_rate1["kl_invoice"] = (fill_rate1["Invoice Qty in Base Unit"] * fill_rate1["vol_per_unit"]) / 1000000
        fill_rate1["kl_order"] = (fill_rate1["Order Qty in Base unit"] * fill_rate1["vol_per_unit"]) / 1000000

        print(fill_rate1["uom_reporting"].unique())

        # Making 10 days fill rate data..
        # Making block level data -  Changed following line code 
        fill_rate10 = fill_rate1[fill_rate1["day"] < self.day]

                # fill_rate10 = fill_rate10.groupby(by=["Customer", "SKU", "month", "year"], as_index=False).sum()
        groupby_columns = ["Customer", "SKU", "month", "year"]

        # List of columns to include in the aggregation (numeric columns)
        numeric_columns = ["Order Qty in Base unit", "Invoice Qty in Base Unit", "Case pack", "vol_per_unit", "kl_invoice", "kl_order"]

        # Group by the specified columns and sum the numeric columns
        fill_rate10 = fill_rate10.groupby(by=groupby_columns, as_index=False)[numeric_columns].sum()

        fill_rate10.rename(columns={"kl_invoice": "10_kl_invoice", "kl_order": "10_kl_order"}, inplace=True)
        fill_rate10.rename(columns={"Invoice Qty in Base Unit": "10_Invoice Qty in Base Unit",
                                    "Order Qty in Base unit": "10_Order Qty in Base unit"}, inplace=True)

        # Grouping by fill_Rate
        # fill_rate2 = fill_rate1.groupby(by=["Customer", "SKU", "month", "year"], as_index=False).sum()

        numeric_columns = ["Order Qty in Base unit", "Invoice Qty in Base Unit", "Case pack", "vol_per_unit", "kl_invoice", "kl_order"]
        fill_rate1[numeric_columns] = fill_rate1[numeric_columns].apply(pd.to_numeric, errors="coerce")

        # Group by the specified columns and sum the numeric columns
        fill_rate2 = fill_rate1.groupby(by=["Customer", "SKU", "month", "year"], as_index=False)[numeric_columns].sum()

        # Merge fill rate with 10 days fill rate.
        try:
            fill_rate2 = pd.merge(fill_rate2, fill_rate10[
                ["Customer", "SKU", "month", "year", "10_Order Qty in Base unit", "10_Invoice Qty in Base Unit",
                 "10_kl_invoice", "10_kl_order"]], left_on=["Customer", "SKU", "month", "year"],
                                  right_on=["Customer", "SKU", "month", "year"], how="left")
        except Exception as e:
            print("Error while merging fill rate with 10 days fill rate..", e)

                    # fill_rate2["Customer"] = fill_rate2["Customer"].astype('float')
                    # fill_rate2["Customer"] = fill_rate2["Customer"].astype('int')
                    # fill_rate2["Customer"] = fill_rate2["Customer"].astype('str')

                    # fill_rate2['SKU'] = fill_rate2['SKU'].astype("float")
                    # fill_rate2['SKU'] = fill_rate2['SKU'].astype("int")
                    # fill_rate2['SKU'] = fill_rate2['SKU'].astype('str')

                    # fill_rate2['year'] = fill_rate2['year'].astype('int')
                    # fill_rate2['month'] = fill_rate2['month'].astype('int')

            column_conversions = {
                "Customer": "str",
                "SKU": "str",
                "year": "int",
                "month": "int"
            }

            # Apply the type conversions to the respective columns
            fill_rate2 = fill_rate2.astype(column_conversions)

        print("Cleaning fill rate file completed...")


        print("merging fill rate with vw table...")
        # Merging fill rate and vw and mtds.....
                    # try:
                    #     self.vw_mtds_fill_rate = pd.merge(self.merge_vw_mtds, fill_rate2,
                    #                                       left_on=["Distributor_Code", "material_code", "year", "month"],
                    #                                       right_on=["Customer", "SKU", "year", "month"], how='left')
                    # except Exception as e:
                    #     print("Error while merging vw_mtds and fill rate..", e)
                    #     raise ("Error")
        
        class CustomMergeError(Exception):
            pass

        try:
            fill_rate2["Customer"] = fill_rate2["Customer"].astype(object)

            left_columns = ["Distributor_Code", "material_code", "year", "month"]
            right_columns = ["Customer", "SKU", "year", "month"]

            self.vw_mtds_fill_rate = pd.merge(self.merge_vw_mtds, fill_rate2,
                                            left_on=left_columns,
                                            right_on=right_columns, how='left')

        except Exception as e:
            print("Error while merging vw_mtds and fill rate:", e)
            raise CustomMergeError("Error occurred during merge")

        print("Creating extra features from fill rate....")
#        self.vw_mtds_fill_rate['fill_rate'] = self.vw_mtds_fill_rate["Invoice Qty in Base Unit"] / \
#                                              self.vw_mtds_fill_rate["Order Qty in Base unit"]
#        self.vw_mtds_fill_rate['10_fill_rate'] = self.vw_mtds_fill_rate["10_Invoice Qty in Base Unit"] / \
#                                                 self.vw_mtds_fill_rate["10_Order Qty in Base unit"]

        # Deleting unsed files_11..
        self.merge_vw_mtds = None
        del fill_rate2
        del fill_rate_new
        del fill_rate10
        del fill_rate1

        gc.collect()


        print("Reading material master table...")
        # Reading material master..
        self.material = pd.read_parquet(
            os.path.join(self.data_path, "".join(('material', str(self.month), str(self.year), '.parquet.gzip'))))

        self.material = self.material.dropna(subset=["material_code"])
        self.material['material_code'] = self.material["material_code"].astype("float")
        self.material["material_code"] = self.material["material_code"].astype("int")
        self.material["material_code"] = self.material["material_code"].astype("str")

        self.material = self.material.dropna(subset=["material_code"])

        # Convert 'material_code' to string directly
        # self.material['material_code'] = self.material['material_code'].astype(str)

        # A
        self.material = self.material.groupby(by="material_code", as_index=False).first()

        print("Merging vw and materila matser table..")
        # Merging vw and material master table
        try:
            self.vw_mtds_fill_rate = pd.merge(self.vw_mtds_fill_rate, self.material[["material_code", "uom_reporting"]],
                                              left_on=["material_code"],
                                              right_on=["material_code"], how="left")
        except Exception as e:
            print("Error while merging material master and vw table...",e)

        self.vw_mtds_fill_rate["value_uom_reporting"] = self.vw_mtds_fill_rate["uom_reporting"]
        self.vw_mtds_fill_rate["value_uom_reporting"].replace({"L": 1000.0, "KL": 1.0, "TO": 1.0, "KG": 1000.0},
                                                              inplace=True)

        self.vw_mtds_fill_rate["value_uom_reporting"] = self.vw_mtds_fill_rate["value_uom_reporting"].astype("float")

        self.vw_mtds_fill_rate["kl_invoice"] = self.vw_mtds_fill_rate["kl_invoice"] * self.vw_mtds_fill_rate['value_uom_reporting']
        self.vw_mtds_fill_rate["kl_order"] = self.vw_mtds_fill_rate["kl_order"] * self.vw_mtds_fill_rate["value_uom_reporting"]
        self.vw_mtds_fill_rate["10_kl_invoice"] = self.vw_mtds_fill_rate["10_kl_invoice"] * self.vw_mtds_fill_rate['value_uom_reporting']
        self.vw_mtds_fill_rate["10_kl_order"] = self.vw_mtds_fill_rate["10_kl_order"] * self.vw_mtds_fill_rate["value_uom_reporting"]



        print("Reading customer master table...")
        # Reading customer master
        self.customer = pd.read_parquet(
            os.path.join(self.data_path, "".join(('customer', str(self.month), str(self.year), '.parquet.gzip'))))
        self.customer = self.customer.dropna(subset=["customer_code"])

                # self.customer["customer_code"] = self.customer["customer_code"].astype('float')
                # self.customer["customer_code"] = self.customer["customer_code"].astype('int')
                # self.customer["customer_code"] = self.customer["customer_code"].astype('str')
                # self.customer.loc[(self.customer.depot_code == "D355"),'depot_code'] = "D3A4"
                # self.customer.loc[(self.customer.depot_code == "D111"),'depot_code'] = "D115"
                
                # self.customer.loc[(self.customer.depot_code == "D118"),'depot_code'] = "D117"
                # self.customer.loc[(self.customer.depot_code == "D128"),'depot_code'] = "D117"
                # self.customer.loc[(self.customer.depot_code == "D116"),'depot_code'] = "D117"
                
                # self.customer.loc[(self.customer.depot_code == "D242"),'depot_code'] = "D236"
                # self.customer.loc[(self.customer.depot_code == "D258"),'depot_code'] = "D231"
                
                # self.customer.loc[(self.customer.depot_code == "D352"),'depot_code'] = "D356"
                # self.customer.loc[(self.customer.depot_code == "D353"),'depot_code'] = "D356"
                
                # self.customer.loc[(self.customer.depot_code == "D465"),'depot_code'] = "D248"
                # self.customer.loc[(self.customer.depot_code == "D467"),'depot_code'] = "D248"
                
                # self.customer.loc[(self.customer.depot_code == "D571"),'depot_code'] = "D530"
                # self.customer.loc[(self.customer.depot_code == "D675"),'depot_code'] = "D676"
                # self.customer.loc[(self.customer.asm_area_code == "DELM") & (self.customer.depot_code == "D112"),'depot_code'] = "D115"
                
                # self.customer['region_name'].fillna('Not Avail.',inplace = True)
                # self.customer['region'] = self.customer['region_name'].str.split(' ').apply(lambda x: x[-1])
                # self.customer.drop('region_name',axis=1,inplace=True)
                # self.customer.rename(columns = {'region':'region_name'},inplace=True)

                # Convert 'customer_code' to string
        self.customer['customer_code'] = self.customer['customer_code'].astype(str)

        # Create a mapping dictionary for depot_code replacements
        depot_mapping = {
            "D355": "D3A4",
            "D111": "D115",
            "D118": "D117",
            "D128": "D117",
            "D116": "D117",
            "D242": "D236",
            "D258": "D231",
            "D352": "D356",
            "D353": "D356",
            "D465": "D248",
            "D467": "D248",
            "D571": "D530",
            "D675": "D676",
            # Add more mappings as needed
        }

        # Apply the depot_code replacements using the mapping dictionary
        self.customer['depot_code'] = self.customer['depot_code'].map(depot_mapping).fillna(self.customer['depot_code'])

        self.customer.loc[(self.customer.asm_area_code == "DELM") & (self.customer.depot_code == "D112"),'depot_code'] = "D115"
        
        # Fill missing values in 'region_name' with 'Not Avail.'
        self.customer['region_name'].fillna('Not Avail.', inplace=True)

        # Extract 'region' from 'region_name' and rename the column
        self.customer['region_name'] = self.customer['region_name'].str.split(' ').apply(lambda x: x[-1])
                
        # Merging customer and vw_mtds_fill_rate
        print("Merging customer master and vw table...")
        try:
            self.vw_mtds_fill_rate_masters = pd.merge(self.vw_mtds_fill_rate, self.customer[
                ["customer_code", "channel_name", "depot_code", "asm_area_code","sub_channel_group", "region_name"]],
                                                      left_on=['Distributor_Code'], right_on=["customer_code"],
                                                      how="left")


        except Exception as e:
            print("Error while merging customer and vw_mtds_fill_rate..", e)
            raise ("Error")


        # try:
        #     print("Merging asm area code....")
        #     asm_mapping = pd.read_csv(os.path.join(self.outer_path,"asm_area_code_mapping.csv"))
        #     self.vw_mtds_fill_rate_masters = pd.merge(self.vw_mtds_fill_rate_masters, asm_mapping,
        #                                               left_on=['channel_name', 'sub_channel_group', 'region_name'],
        #                                               right_on=['Channel', 'Sub Channel', 'Region'], how='left')
        #
        #
        # except Exception as e:
        #     print("Error while merging asm area code.....")



        print(self.vw_mtds_fill_rate_masters['asm_area_code'])

        # Merging material and vw_mtds_fill_rate
        try:
            self.vw_mtds_fill_rate_masters = pd.merge(self.vw_mtds_fill_rate_masters, self.material[
                ["material_code", "parent_material_code", "parent_material1_code"]],
                                                      left_on=["material_code"], right_on=["material_code"], how="left")
        except Exception as e:
            print("Error while merging  vw_mtds_fill_rate_master and material..", e)
            raise ("Error")

        # Dropping those rows where parent_material1_code is none..
        self.vw_mtds_fill_rate_masters.dropna(subset=["parent_material1_code"], inplace=True)

        # Saving data_frame upto this point..
        try:
            pass
            # self.vw_mtds_fill_rate_masters.to_csv(
            #     os.path.join(self.data_path, "merge_vw_mtds_fill_rate_master", str(self.month),
            #                  str(self.year).format('.csv')), index=False)
        except Exception as e:
            print("Error while saving vw_mtds_fill_rate_master..", e)

        self.vw_mtds_fill_rate = None
        self.customer = None
        self.material = None
        gc.collect()


########################################################################## Reading CO Data
        # Reading CO data....
        print("Reading co data...")
        try:
            self.CO = pd.read_parquet(os.path.join(self.data_path, "".join(('co',str(self.month), str(self.year),'.parquet.gzip'))))
        except Exception as e:
            try:
                self.CO = pd.read_parquet(os.path.join(self.data_path, "".join(('co',str(self.month), str(self.year),'.parquet.gzip'))))
                # , encoding="ISO-8859–1")
            except Exception as e:
                print("Error while reading co data..", e)

        # self.CO = self.CO[self.CO['Year'] >= 2020]   #$ Changes made : filtering the month from 2020 nt form 2017 2023/08/04 Vishwajeet
        self.CO.reset_index(inplace = True)
        self.vw_mtds_fill_rate_masters = self.vw_mtds_fill_rate_masters.reset_index(drop=True)
        self.vw_mtds_fill_rate_masters["CO_applicable"] = 0

        print("applying co data...")
        self.apply_co_data()
        print("CO data integrated...")

        print("Saving data after co..")
                # self.vw_mtds_fill_rate_masters.to_csv(os.path.join(self.data_path, 'merge_data_after co.csv'), index=False)
        self.vw_mtds_fill_rate_masters.to_parquet(os.path.join(data_path, "merge_data_after co.parquet.gzip"), compression='gzip', index=False)

        # Realignment and removing inactive sku..

        # Reading csv of realignmnet and inactive....

        self.vw_mtds_fill_rate_masters = pd.read_parquet(os.path.join(self.data_path, 'merge_data_after co.parquet.gzip'))
        print("Realigning and removing inactive sku's.....")

        try:
            self.inactive = pd.read_parquet(os.path.join(self.data_path, "inactive.parquet.gzip"))
        except:
            self.inactive = pd.read_csv(os.path.join(self.data_path, "inactive.csv"), encoding="ISO-8859-1")

        # ,encoding="cp1252")
        # self.realignment = pd.read_csv(os.path.join(self.data_path, "realignment",str(self.month), str(self.year),".csv"))
        self.realignment = pd.read_parquet(os.path.join(self.data_path, "".join(('realignment',str(self.month), str(self.year),'.parquet.gzip'))))
        #self.sku_realignment = pd.read_csv(os.path.join(self.data_path, "sku_realignment.csv"))

        # Calling function to apply inactive and realignment.
        self.inactive_realignment()

        print("Inacive and realignmnet finished...")


        print("Performing depot realignment..")
        self.depot_realignment()
        print("Depot realignment finished...")

        # self.vw_mtds_fill_rate_masters_in_realignmnet['train_sku'] = self.vw_mtds_fill_rate_masters_in_realignmnet[
        #                                                                  'changed_parent_material1_code'].astype(
        #     'str') + "__" + \
        #                                                              self.vw_mtds_fill_rate_masters_in_realignmnet[
        #                                                                  'depot_code'].astype('str') + "__" + \
        #                                                              self.vw_mtds_fill_rate_masters_in_realignmnet[
        #                                                                  "asm_area_code"].astype('str')
        
        self.vw_mtds_fill_rate_masters_in_realignmnet['train_sku'] = (
        self.vw_mtds_fill_rate_masters_in_realignmnet['changed_parent_material1_code'].astype(int).astype(str) +
        "__" +
        self.vw_mtds_fill_rate_masters_in_realignmnet['depot_code'].astype(str) +
        "__" +
        self.vw_mtds_fill_rate_masters_in_realignmnet['asm_area_code'].astype(str)
            )


        self.vw_mtds_fill_rate_masters_in_realignmnet = self.vw_mtds_fill_rate_masters_in_realignmnet[
            self.vw_mtds_fill_rate_masters_in_realignmnet["year"] >= 2020]


        print("Saving final merged data...")

        self.vw_mtds_fill_rate_masters_in_realignmnet['changed_parent_material1_code'] =self.vw_mtds_fill_rate_masters_in_realignmnet['changed_parent_material1_code'].astype(int).astype(str)



        # Save to Parquet
        self.vw_mtds_fill_rate_masters_in_realignmnet.to_parquet(
            self.data_path + "/processed_frame.parquet.gzip", compression='gzip', index=False
        )

        
        # self.vw_mtds_fill_rate_masters_in_realignmnet.to_csv(self.data_path + "/processed_frame.csv", index=False)
        # self.vw_mtds_fill_rate_masters_in_realignmnet.to_parquet(self.data_path + "/processed_frame.parquet.gzip", compression='gzip', index=False)

        print("final merged data saved...")

    def depot_realignment(self):
        print("In depot realignmnet")

        ind = self.vw_mtds_fill_rate_masters_in_realignmnet[self.vw_mtds_fill_rate_masters_in_realignmnet['depot_code']=='D352'].index.tolist()
        self.vw_mtds_fill_rate_masters_in_realignmnet.loc[ind, 'depot_code'] = 'D356'

        ind = self.vw_mtds_fill_rate_masters_in_realignmnet[self.vw_mtds_fill_rate_masters_in_realignmnet['depot_code']=='D353'].index.tolist()
        self.vw_mtds_fill_rate_masters_in_realignmnet.loc[ind, 'depot_code'] = 'D356'



    def inactive_realignment(self):
        """This function is used for removing inactive SKU and realignment of SKU"""

        # Filter the DataFrame to get the relevant data
        relevant_data = self.vw_mtds_fill_rate_masters[
            (self.vw_mtds_fill_rate_masters["month"] == self.month) &
            (self.vw_mtds_fill_rate_masters["year"] == self.year)
        ]

        print("Sum of APO before removing inactive SKU:", relevant_data)

        # Getting unique inactive SKUs
        inactive_sku = self.inactive["PSKU"].unique()

        # List to store SKUs to include
        to_include = []

        # Iterate through inactive SKUs with tqdm
        for sku in tqdm(inactive_sku, desc="Processing SKUs"):
            # Filter the relevant data for the current SKU
            sku_data = relevant_data[relevant_data["parent_material1_code"] == sku]

            # Calculate the sum of "Sec_Vol_Apo_Plan_Rum_Month" for the SKU
            sum_apo = sku_data["Sec_Vol_Apo_Plan_Rum_Month"].sum()

            if sum_apo == 0:
                to_include.append(sku)

        # Removing inactive SKU from the DataFrame.
        self.vw_mtds_fill_rate_masters['inactive'] = 0
        ind = self.vw_mtds_fill_rate_masters[
            self.vw_mtds_fill_rate_masters["parent_material1_code"].isin(to_include)].index.tolist()
        self.vw_mtds_fill_rate_masters.loc[ind, 'inactive'] = 1

        self.vw_mtds_fill_rate_masters_in_realignmnet = self.vw_mtds_fill_rate_masters.copy()

        # print("Sum of APO after removing inactive SKU:", self.vw_mtds_fill_rate_masters_in_realignmnet[
        #     (self.vw_mtds_fill_rate_masters_in_realignmnet["month"] == self.month) &
        #     (self.vw_mtds_fill_rate_masters_in_realignmnet["year"] == self.year)]['Sec_Vol_Apo_Plan_Rum_Month'].sum())

        # Making a dummy column of parent_material1_code and changing its data type
        self.vw_mtds_fill_rate_masters_in_realignmnet["changed_parent_material1_code"] = \
            self.vw_mtds_fill_rate_masters_in_realignmnet["parent_material1_code"].astype(float)

        for i in tqdm(range(self.realignment.shape[0]), desc="Applying Realignment"):
            old_code_n = int(self.realignment.loc[i, "Old PSKU"])
            asm_n = str(self.realignment.loc[i, "ASM"])
            new_code_n = str(self.realignment.loc[i, "New PSKU"])
            channel_n = str(self.realignment.loc[i, "Channel"])
            sub_channel_group_n = str(self.realignment.loc[i, "Sub Channel"])

            try:
                if asm_n == "MT":
                    ind = self.vw_mtds_fill_rate_masters_in_realignmnet[
                        (self.vw_mtds_fill_rate_masters_in_realignmnet["changed_parent_material1_code"] == old_code_n) &
                        (self.vw_mtds_fill_rate_masters_in_realignmnet["channel_name"] == "MT")].index
                else:
                    if asm_n in ("MT & ECOM", "All_ASM", "All ASM", "All ASMs"):
                        ind = self.vw_mtds_fill_rate_masters_in_realignmnet[
                            (self.vw_mtds_fill_rate_masters_in_realignmnet["changed_parent_material1_code"] == old_code_n) &
                            (self.vw_mtds_fill_rate_masters_in_realignmnet["channel_name"] == channel_n) &
                            (self.vw_mtds_fill_rate_masters_in_realignmnet["sub_channel_group"] == sub_channel_group_n)].index
                    else:
                        ind = self.vw_mtds_fill_rate_masters_in_realignmnet[
                            (self.vw_mtds_fill_rate_masters_in_realignmnet["changed_parent_material1_code"] == old_code_n) &
                            (self.vw_mtds_fill_rate_masters_in_realignmnet["asm_area_code"] == asm_n)].index

                if len(ind) > 0:
                    self.vw_mtds_fill_rate_masters_in_realignmnet.loc[ind, "changed_parent_material1_code"] = new_code_n
            except Exception as e:
                print("Error in applying realignment:", e)




    def apply_co_data(self):
        print("apply_co_data")
        channel_map = {
            "MT+Ecom": lambda tmp: tmp,  # No filter
            "MT": lambda tmp: tmp[tmp["channel_name"] == "MT"],
            "Ecom": lambda tmp: tmp[tmp["channel_name"] == "E-Commerce"]
        }

        sub_channel_map = {
            "B2C": lambda tmp: tmp[tmp["sub_channel_group"] == "B2C"],
            "B2B": lambda tmp: tmp[tmp["sub_channel_group"] == "B2B"]
        }

        for i in tqdm(range(self.CO.shape[0])):
            material_code = str(self.CO["Child SKU Code"][i])
            month = int(self.CO["Month Number"][i])
            year = int(self.CO["Year"][i])
            depot = self.CO["Depot"][i]
            sub_channel = self.CO['Sub Channel '][i]
            channel = self.CO["Channel"][i]
            region = self.CO["Region"][i]

            # Subsetting the DataFrame with a single filter
            try:
                tmp = self.vw_mtds_fill_rate_masters[
                    (self.vw_mtds_fill_rate_masters["material_code"] == material_code) &
                    (self.vw_mtds_fill_rate_masters["month"] == month) &
                    (self.vw_mtds_fill_rate_masters["year"] == year)
                ]

                # Apply channel and sub_channel filters using dictionaries
                channel_filter = channel_map.get(channel, lambda tmp: tmp)
                sub_channel_filter = sub_channel_map.get(sub_channel, lambda tmp: tmp)

                tmp = channel_filter(tmp)
                tmp = sub_channel_filter(tmp)

                if depot != "All":
                    tmp = tmp[tmp["depot_code"] == depot]

                if region != "All":
                    tmp = tmp[tmp["region_name"] == region]

                # Applying the changes
                index = tmp.index.tolist()
                self.vw_mtds_fill_rate_masters.loc[index, "CO_applicable"] = 1

            except Exception as e:
                print("Error in searching material code in CO:", e)

    def run(self):
        """It is the driver function of data merge.."""
        print("In driver function of datamerge..")
        self.start_preprocess_data()


if __name__ == "__main__":
    ob = Datamerge()
    print(ob.data_path)
    ob.run()
