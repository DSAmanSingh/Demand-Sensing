import pandas as pd
import numpy as np

import datetime
import os
import pandas as pd
import datetime as dt
import json
from snowflake.sqlalchemy import URL
import sqlalchemy
from sqlalchemy import create_engine
import warnings
from ..helper import warnings, pd, time, datetime, URL, tqdm, os
from tqdm import tqdm
import time
from configs import config


warnings.filterwarnings('ignore')




class Datafetch():
    def __init__(self,day, month, year):
        """Calling contructor fucntion of data fetching."""

        self.day = day
        self.month = month
        self.year = year
        # Base directory where your project is located
        # base_directory = "/data/anuj/MTEcom Legacy/10 Nov" /
        base_directory = config.BASE_DIRECTORY
     
        self.outer_path = os.path.join(base_directory, "data", "interim")

        self.data_path = os.path.join(base_directory,  "data", "interim", str(self.month) + "_" + str(self.year))
        
        self.tables = ['vw', 'customer', 'material', 'sku_daily', 'ret_sku_daily','brand', 'turnover','co','realignment']
        # self.tables = ['co','realignment']
        self.connection = None
        self.start_time = time.time()

    def fetch_data(self, table_name, conn, month, year):

        """This function fetching data from database..
        table_name : Name of table from which data is to fetched.
        month: Month for which data is to fetched.
        year: Year for which data is to be fetched.
        conn: Connection object of database which hold the connection.
        """
        self.month = month
        self.year = year
        
        # sample = open('logs.txt', 'a')
        if table_name == "vw":
            """Given table is vw_102_ind_s_brand_mth_sbp""" # Date filter
            
            # query = "SELECT material_code, Distributor_Code, Asm_Area_Code,Sec_Vol_Actuals_Rum_Month, " \
			# 		"Sec_Vol_Apo_Plan_Rum_Month, Month_Date, channel_name " \
			# 		"FROM vw_ind_s_102_bpm_dist_brand_mth_sbp " \
            #         "WHERE Month_Date>=DATEFROMPARTS({}, {}, {})" \
            #         " and (channel_name='{}' or channel_name='{}')".format(2020, 3, 1, "E-Commerce", "MT")
			
            
            query = """
                    SELECT material_code, Distributor_Code, Asm_Area_Code,Sec_Vol_Actuals_Rum_Month, 
					Sec_Vol_Apo_Plan_Rum_Month, Month_Date, channel_name 
					FROM vw_ind_s_102_bpm_dist_brand_mth_sbp 
                    WHERE Month_Date >= DATEFROMPARTS(2020, 3, 1) 
                        and channel_name in ('E-Commerce','MT','Q-Commerce') --- add channel name 14May25
                        and ((Sec_Vol_Actuals_Rum_Month != 0) or (Sec_Vol_Apo_Plan_Rum_Month != 0))
                    """
            
            # 
            # query = """
            #         SELECT material_code, Distributor_Code, Asm_Area_Code,Sec_Vol_Actuals_Rum_Month, 
			# 		Sec_Vol_Apo_Plan_Rum_Month, Month_Date, channel_name 
			# 		FROM vw_ind_s_102_bpm_dist_brand_mth_sbp 
            #         WHERE Month_Date >= DATEFROMPARTS(2020, 3, 1) 
            #             and (channel_name = 'E-Commerce' OR channel_name = 'MT')
            #             and (Sec_Vol_Actuals_Rum_Month != 0) 
                    # """
            append_tag = 1

        # elif table_name == "mtds":
        #     """Given table is dwh_ind_s_mt_pri_Sec_mtds"""
        #     #This below query was wrong, changing it 07.01.2021
        #     #query = "SELECT * FROM dwh_ind_s_mt_pri_sec_daily_mtds" \
        #     #        " where Month(month_date)>={} and Year(month_date)={}".format(2, 2020)
        #     query = "SELECT * FROM dwh_ind_s_mt_pri_sec_daily_mtds" \
        #             " where month_date >= DATEFROMPARTS({}, {}, {})".format(2020,2,1)
        #     # append_tag = 1
            
        elif table_name == "sku_daily": 
            # "Given table is sku daily. This table contains the apo number of forecasting month." 
            
            query = """select last_day(month_date) as month_date, material_code, distributor_code, sum(sec_apo_plan_vol_rum) as APO from dwh_bpm_dist_sku_daily
                    where month(month_date)= {} and year(month_date) = {} and
                    distributor_code in (select customer_code from mst_customer
                    where channel_name in ('MT','E-Commerce','Q-Commerce')) --- add channel name 14May25
                    group by last_day(month_date), material_code, distributor_code""".format(month, year)

            
        elif table_name == "ret_sku_daily":
		
			# Given query will fetch sec_vol_actuals_rum of current month
            
            query = """select a.distributor_code, a.material_code, (a.sales_invoice_date) as month_date, sum(sec_vol_actuals_rum) as sec_vol_actuals_rum 
            from dwh_ret_sku_act_daily a inner join Mi_RetailerMasterDetails_For_Monthly b 
            on a.distributor_code = b.DD_Code and 
            a.retailer_code = b.Retailer_Code 
            where (year(sales_invoice_date) = {0} and month(sales_invoice_date) >= {1}) or (year(sales_invoice_date) > {0}) 
            and distributor_code in ( 
            select customer_code from mst_customer where channel_name in ('MT','E-Commerce','Q-Commerce') --- add channel name 14May25
            AND latest_record_ind = 1  AND company_code = 'MIL' and 
            midas_nonmidas_desc = 'Midas Installed') 
            and b.Channel_Code = 'CH0004' 
            group by (a.sales_invoice_date),a.material_code, a.distributor_code 
            union all 
            select distributor_code, material_code, (month_date) as month_date, sum(pri_actuals_vol_rum) as sec_vol_actuals_rum 
            from dwh_bpm_dist_sku_daily 
            where (year(month_date) = {0} and month(month_date) >= {1}) or (year(month_date) > {0}) 
            and distributor_code in (select customer_code from mst_customer 
            where channel_name in ('MT','E-Commerce','Q-Commerce') --- add channel name 14May25
            AND latest_record_ind = 1 AND company_code = 'MIL' and midas_nonmidas_desc = 'No Midas') 
            group by (month_date),material_code, distributor_code""".format(2022,4)
			
		

        elif table_name == "customer":
            """Given table is  mst_customer it contains depot_code, asm_are_name..."""
            query = "SELECT * FROM mst_customer where company_code='{}' and latest_record_ind={}".format('MIL',1)
            # replace_tag = 1

        elif table_name == "material":
            """Given table is mst_sap_material_master_latest"""
            query = "SELECT * FROM mst_sap_material_master_latest where company_code='{}' and latest_record_ind={}".format('MIL',1)
            # replace_tag = 1

        elif table_name == "brand":
            """Given table  mst_brand"""
            query = "SELECT * from mst_brand where company_code='{}' and latest_record_ind={}".format('MIL',1)
            # replace_tag = 1

        elif table_name == "turnover":
            """Given table is trn_index_rates_qtr"""
            #query = "select * from trn_index_rates_qtr"
            query = "select dateadd(day,-day(date)+1,DATE) MONTH_DATE, BRAND_CODE brand, TURNOVER QTR_IND_RATE, TURNOVER FY_IND_RATE from DWH_SAP_INDEX_TURNOVER_MONTHWISE"
        elif table_name == "co":
            
            query = "select * from mst_demand_sensing_co"
            
            
        elif table_name == "realignment":
            
            query = "select * from mst_demand_sensing_psku_realignment where month(month_date) = {} and year(month_date) = {} and channel in ('MT','E-Commerce','Q-Commerce')".format(month,year)
        # elif table_name == "inactive":
        #     query = "select * from vw_inactive where year(month_date) = {} and month(month_date) = {}".format(month,year)

        # Making an empty dataframe..
        df = pd.DataFrame()
        try:
            print("Query is..",query, datetime.now())
            results = pd.read_sql(con=conn, sql=query)

            df = pd.DataFrame(results)
            if table_name == "brand":
                df.rename(columns={"Material_Group_Code":"material_group_code",
                                   "Portfolio_Name":"portfolio_name"}, inplace=True)
                
            elif table_name == "co":
                
                df.rename(columns={'month_year':'Month/Year','month':'Month','month_number':'Month Number','year':'Year',
                                   'category':'Category','parent_sku_code':'Parent SKU Code','parent_sku':'Parent SKU',
                                   'child_sku_code':'Child SKU Code','child_sku_desc':'Child SKU Desc',
                                   'region_asm_where_applicable':'Region/ASM Where applicable','channel':'Channel',
                                   'sub_channel':'Sub Channel ','chains':'Chains','depot':'Depot','depot_name':'Depot Name',
                                   'region':'Region','type_of_co':'Type of CO','cost_piece':'Cost/Piece'},inplace=True)
                
                
            elif table_name == "realignment":
                df.rename(columns = {'brand':'Brand','old_psku':'Old PSKU','old_psku_desc':'Old PSKU Desc',
                                     'asm':'ASM', 'channel':'Channel','sub_channel':'Sub Channel', 
                                     'new_psku':'New PSKU', 'new_psku_desc':'New PSKU Desc'},inplace=True)
                
            

            print("time is..{},  Query executed...".format(time.time()))
        except Exception as e:
            print("Error while fetching data  from database..", e)

        print("shape of fetched data..{},", df.shape)

        if df.empty == False:
            if os.path.exists(self.data_path):
    
                print("Saving table as Parquet...", str(table_name), datetime.now())
                parquet_filename = os.path.join(self.data_path, "".join((table_name, str(month), str(year), '.parquet.gzip')))
                df.to_parquet(parquet_filename, compression='gzip', index=False)
                
                print("time is..{},  table saved.".format(time.time()))
            else:
                print(f"Path {self.data_path} does not exist for Parquet in data fetch...")

        # sample.close()
        # Returning to fetch other tables if left....


    def make_connection(self):
        """This function is for making the connection with database..."""
        snowflake_engine = None
        snowflake_engine_dev = None
        try:
            server_credentials_path = os.path.join(self.outer_path, "server_credentials.json")
            sql_credential = open(server_credentials_path)
            sql_credential = json.load(sql_credential)
            # sql_engine = create_engine(f"mssql+pyodbc://{sql_credential.get('salespoc').get('username')}:{sql_credential.get('salespoc').get('password')}@{sql_credential.get('salespoc').get('host')}/{sql_credential.get('salespoc').get('database')}?driver=ODBC+Driver+17+for+SQL+Server")
            snowflake_engine = sqlalchemy.create_engine(URL(
			account = sql_credential.get('snowflake').get('company'),
			user = sql_credential.get('snowflake').get('username'),
			password = sql_credential.get('snowflake').get('password'),
			database = sql_credential.get('snowflake').get('db'),
			schema = sql_credential.get('snowflake').get('schema'),
			warehouse = sql_credential.get('snowflake').get('warehouse'),
            role = sql_credential.get('snowflake').get('role')
			))

        except Exception as e:
            print("Error while connecting to database..", e)
            
        try:

            server_credentials_path = os.path.join(self.outer_path, "server_credentials_dev.json")
            sql_credential = open(server_credentials_path)
            sql_credential = json.load(sql_credential)
      
             # sql_engine = create_engine(f"mssql+pyodbc://{sql_credential.get('salespoc').get('username')}:{sql_credential.get('salespoc').get('password')}@{sql_credential.get('salespoc').get('host')}/{sql_credential.get('salespoc').get('database')}?driver=ODBC+Driver+17+for+SQL+Server")
            snowflake_engine_dev = sqlalchemy.create_engine(URL(
 			account = sql_credential.get('snowflake').get('company'),
 			user = sql_credential.get('snowflake').get('username'),
 			password = sql_credential.get('snowflake').get('password'),
 			database = sql_credential.get('snowflake').get('db'),
 			schema = sql_credential.get('snowflake').get('schema'),
 			warehouse = sql_credential.get('snowflake').get('warehouse'),
            role = sql_credential.get('snowflake').get('role')
 			))

        except Exception as e:
            print(f"Error while connecting to database: {e}. Path: {os.path.abspath(self.data_path)}")

        
        
        return snowflake_engine, snowflake_engine_dev

    def run(self):
        """This function is the driver function for fetch database.."""

        for i in range(0, 5, 1):
            self.connection,self.dev_conn = self.make_connection()
            if self.connection != None or self.dev_conn != None:
                print("Connection successful!")
                break

        if self.connection != None:

            for table in tqdm(self.tables):
                print(f'Downloading {table} Data From Wharehouse')
                
                if table in ['co','realignment']:
                    print(f'Downloading {table} Data From Wharehouse')
                    self.fetch_data(table, self.dev_conn, self.month, self.year)
                    
                else:
                    self.fetch_data(table, self.connection, self.month, self.year)
        else:
            print("Connection with database can't be made.")

        print("total time take to run data fetch...", time.time() - self.start_time)
        # print("total time taken to run data fetch module is..", time.time() - self.time.)


if __name__ == '__main__':
    ob = Datafetch()
    ob.run()
