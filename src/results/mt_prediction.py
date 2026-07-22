from src.helper import pd, np, datetime, timedelta, relativedelta, tqdm, sqlalchemy, write_pandas, sc

from configs import config




class MTPredictions():
    
    
    def __init__(self, block_date = None,day=None ,push =True):

        self.conn = sc.connect(
                                user='dev_ds',
                                password='Devds@2022',
                                account='marico-analytics',
                                warehouse='PRD_BI_COMPUTE_WHS',
                                database='DEV_DB',
                                schema='DATA_SCIENCE'
                                )
        
        self.block_date =block_date
        self.push =push
        self.day =day


    def data_cleaning(self, df):


        
        df_filtered = df.copy()

        df_filtered['block_date'] = self.block_date

        df_filtered['day'] =self.day

        df_filtered['UID'] = config.UID

        if config.MODE == 'Auto':
            if self.day <= 7:
                snowflake_table = 'dwh_demand_sensing_mt_block7_predictions'

            elif self.day <= 20:
                snowflake_table = 'dwh_demand_sensing_mt_block12_predictions'

            else:
                snowflake_table = 'dwh_demand_sensing_mt_block21_predictions'
        else:
            snowflake_table = 'dwh_demand_sensing_mt_temp_predictions'


        return df_filtered,snowflake_table
        
    def upload_mt_predictions(self, df, snowflake_table):
        """
       
        
        """
        try:

            print("Pushing MT Final Predition to :", snowflake_table)
            snowflake_table_name = snowflake_table
            

            write_pandas(
                        self.conn,
                        df= df,
                        table_name=snowflake_table_name,
                        auto_create_table= True,
                        overwrite= False
                      
                        )
                    

            return True
        except Exception as e:
            
            print(f'Error as {e}')

 


        
    def run(self, df):
        """

        """
        
        print("Verifying MT Predictions")
        
        #Download BTL data fro snowflake
        clean_data, snowflake_table = self.data_cleaning(df)

        upload_data_status =self.upload_mt_predictions(clean_data, snowflake_table)

        return upload_data_status, snowflake_table







    
    
        
    
    