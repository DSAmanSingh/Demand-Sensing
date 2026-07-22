class GetSalesDataClass(object):
    def __init__(self, input_dict, day, month, year):
        # ... (your existing initialization code)

    def select_columns(self, data, day):
        # ... (your existing code)

    def process_data(self, data, year, month, day):
        data = data[data.year >= 2020]
        data = data.drop(data[(data['month'] > month) & (data['year'] >= year)].index)

        key_keep = data[(data['Sec_Vol_Apo_Plan_Rum_Month_sum'] > 0) & (data['month'] == month) & (data['year'] == year)]
        key_keep = key_keep[['train_sku']]
        key_keep.drop_duplicates()

        data = data[data['train_sku'].isin(key_keep['train_sku'])]

        data.fillna(0, inplace=True)

        # The issue is here: portfolio_not_to_include is not defined or passed.
        # You should either define it or pass it as a parameter to this function.

        # self.select_columns(data, day)  # Uncomment this line if needed.

        data = data.reset_index(drop=True)

        # ... (the rest of your code)

        return data

    def run(self):
        extra_cols_to_drop = self.input_dict['extra_cols_to_drop']
        if self.input_dict['read_data_from_snowflake'] in [True, "TRUE", "True", "true"]:
            df = self.fetch_data_from_snowflake()
        else:
            input_sales_file_path = self.input_dict['input_sales_file_path']
            df = read_files(input_file_path=input_sales_file_path)
            print(df.columns)
            
            # You should define or pass portfolio_not_to_include here.
            portfolio_not_to_include = []  # Define it as needed.

            df = self.process_data(df, self.year, self.month, self.day, portfolio_not_to_include)
            print(df.columns)
