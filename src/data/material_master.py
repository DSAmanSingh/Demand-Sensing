"""
Author : Anuj Chavan

Description: This code downloads the material Master data 
"""


from ..helper import pd, sqlalchemy
from ..helper import SnowflakeConnectionManager
from ..helper import read_files

# from maricovault.MaricoDB import MaricoSnowflake

# from ..helper import azure_snowflake_key_vault

from datetime import datetime, timedelta


class MaterialMaster():
    
    def __init__(self):

        self.snowflake_df = pd.DataFrame()
        self.connection_manager = SnowflakeConnectionManager()
        self.dev_db_connection = self.connection_manager.create_connection('dev')
        self.prod_db_connection = self.connection_manager.create_connection('prod')

    
    def snowflake_material_master_download(self):
        
        try:
            print("Fetching Material Master Data")
            snowflake_table_name = 'Material_Master_Prod_Query'
            
            query = """
                      
                      select material_code, material_desc, parent_material_code, parent_material_desc, trn.material_group_code, trn.material_group_desc, mcs.portfolio_new as portfolio, indr.turnover as index_rate from mst_material trn
                        left join (select * from mst_brand where company_code = 'MIL' and latest_record_ind = 1) as mcs 
                        on trn.material_group_code = mcs.material_group_code
                        left join (select * from tmp_x_turnover_qtr) indr 
                        on trn.material_group_code = indr.brand_code
                        where material_code between '700000' and '900000' and trn.company_code = 'MIL' and trn.latest_record_ind = 1

                        """
           
            results = pd.read_sql(con=self.prod_db_connection, sql=query) 

            # azure_key_vault_obj = azure_snowflake_key_vault()

            # results = azure_key_vault_obj.fetch(query)

            df_mst = pd.DataFrame(results)
            
            
            print(f'Sucessfully Fetched:{snowflake_table_name}')


            df_size_mb = df_mst.memory_usage(deep=True).sum() / (1024 * 1024)  # Convert bytes to MB
            print(f'Size of {snowflake_table_name}: {df_size_mb:.2f} MB')


            #Convert the datatype after downloading from snowflake. Now, convert the sqlalchemy.sql cols to str type

            for col_name in df_mst.columns:
                if isinstance(col_name, sqlalchemy.sql.elements.quoted_name):
                    df_mst.rename(columns={col_name: str(col_name)}, inplace=True)
                    
            df_mst.columns = df_mst.columns.astype(str)
            df_mst.columns = df_mst.columns.str.lower()
            
         
            
            df_mst.rename(columns={'material_group_code': 'brand'}, inplace=True)
           
            return df_mst
        
        except Exception as e:
            print(e)
    
