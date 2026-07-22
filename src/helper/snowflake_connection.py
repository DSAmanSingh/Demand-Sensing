"""
Author : Anuj Chavan
"""

from .forecast_engine_packages import sqlalchemy, URL, json, sc

class SnowflakeConnectionManager:
    def __init__(self):
        sql_credential = open('data/processed/server_credentials.json')
        self.sql_credential = json.load(sql_credential)

    def create_connection(self, db_type):
        """
        """
        print(db_type)
        if db_type == "dev":
            fetch_creds = "snowflake_dev"
        if db_type == "prod":
            fetch_creds = "snowflake_prod"
        snowflake_engine = sqlalchemy.create_engine(URL(
                account = self.sql_credential.get(fetch_creds).get('company'),
                user = self.sql_credential.get(fetch_creds).get('username'),
                password = self.sql_credential.get(fetch_creds).get('password'),
                database = self.sql_credential.get(fetch_creds).get('db'),
                schema = self.sql_credential.get(fetch_creds).get('schema'),
                warehouse = self.sql_credential.get(fetch_creds).get('warehouse'),
                role = self.sql_credential.get(fetch_creds).get('role')
                ))
        return snowflake_engine
    
    def snowflake_upload():
        conn = sc.connect(
            user='dev_ds',
            password='Devds@2022',
            account='marico-analytics',
            warehouse='PRD_BI_COMPUTE_WHS',
            database='DEV_DB',
            schema='DATA_SCIENCE'
            )
        return conn


        

