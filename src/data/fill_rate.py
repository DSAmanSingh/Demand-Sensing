

from ..helper import pd, sqlalchemy
from ..helper import SnowflakeConnectionManager
from ..helper import read_files
from configs import config

from datetime import datetime, timedelta

class FillRate():
    
    def __init__(self):
        self.snowflake_df = pd.DataFrame()
        self.connection_manager = SnowflakeConnectionManager()
        self.dev_db_connection = self.connection_manager.create_connection('dev')
        self.prod_db_connection = self.connection_manager.create_connection('prod')
        self.day = int(config.DAY)
        self.month = int(config.MONTH)
        self.year = int(config.YEAR)

    def get_last_month_first_day(self):
        # Get current date from config
        current_date = datetime(self.year, self.month, self.day)
        
        # Get the first day of the current month
        first_day_current_month = current_date.replace(day=1)
        
        # Subtract one day to get the last day of the previous month
        last_day_prev_month = first_day_current_month - timedelta(days=1)
        
        # Return the first day of the previous month
        first_day_last_month = last_day_prev_month.replace(day=1)
        
        return first_day_last_month.strftime('%Y-%m-%d')

    def snowflake_fill_rate_download(self):
        try:
            print("Fetching Fill Rate Data")
            snowflake_table_name = 'dwh_mt_fillrate_with_obd'
            
            # Get the first day of the previous month dynamically
            last_month_first_day = self.get_last_month_first_day()
            
            query =  f"""
                SELECT * FROM {snowflake_table_name} 
                WHERE PO_DATE >= '{last_month_first_day}' AND DOC_DATE <= CURRENT_DATE()
            """
            
            results = pd.read_sql(con=self.prod_db_connection, sql=query) 
            df_fill_rate = pd.DataFrame(results)
            
            print(f'Query: {query}')
            print(f'Successfully Fetched: {snowflake_table_name}')
            
            df_size_mb = df_fill_rate.memory_usage(deep=True).sum() / (1024 * 1024)  # Convert bytes to MB
            print(f'Size of {snowflake_table_name}: {df_size_mb:.2f} MB')
            
             
            df_fill_rate.columns = df_fill_rate.columns.str.lower()
            df_fill_rate.rename(columns={'material_group_code': 'brand'}, inplace=True)
            
            column_mapping = {
                'sales_order_no': 'Sales Order No.',
                'plant': 'Plant',
                'po_line_number': 'P.O. Line No',
                'division': 'Division',
                'plant_name': 'Plant Name',
                'customer_name': 'Name',
                'po_number': 'P.O. Number',
                'customer_no': 'Customer',
                'sku': 'SKU',
                'description': 'Description',
                'po_date': 'P.O. Date',
                'delivery_date': 'Delivery Date',
                'barcode': 'Bar Code',
                'brand': 'Brand',
                'reason_code_description': 'Reason for not service',
                'category': 'Category',
                'exception': 'Expection type',
                'chain_type': 'Chain Type',
                'asm_area': 'ASM Area',
                'doc_date': 'Invoice Date',
                'order_qty_sales_unit': 'Order_Cs',
                'order_qty_base_unit': 'Order_NOS',
                'obd_qty_sales_unit': 'OBD_CS',
                'obd_qty_base_unit': 'OBD_NOS',
                'invoice_qty_sales_unit': 'Invoice_Cs',
                'invoice_qty_base_unit': 'Invoice Qty in Base Unit',
                # 'Invoice_Nos' : 'Invoice Qty in Base Unit',
                'pending_qty_cases': 'Pending for Allocation_CS',
                'pending_qty_base_unit': 'Pending for Invoice_Cs',
                'pending_for_invoice_cases': 'Pending for Allocation_Nos',
                'pending_for_invoice_base_unit': 'Pending for Invoice_NOS',
                'price_per_case': 'Price per Case',
                'issue_type': 'Reason Category',
                'unit_per_case_nbr' : 'Case pack'
            }
            

            df_fill_rate.rename(columns=column_mapping, inplace=True)
            print("Processing Fill Rate")
            df_fill_rate['Expection type'] = df_fill_rate['Expection type'].replace('', 'No') 
            # df_fill_rate['Expection type'] = df_fill_rate['Expection type'].fillna('No') 
            
            print("Saving Fill Rate")
            df_fill_rate.to_parquet(f"data/interim/{self.month}_{self.year}/fill_rate_new.parquet.gzip", compression='gzip')
            df_fill_rate.to_csv(f"data/interim/{self.month}_{self.year}/fill_rate_new.csv", index=False)
           
            return None
        
        except Exception as e:
            print(f"Exception Error in fill_rate.py :{e}")



