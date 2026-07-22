import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

class SKUEncoding:
    def __init__(self):
        """
        Initialize the SKUEncoding class.
        """
        pass


    def encode_column(self, column_name, encoding_type="label"):
        """
        Encodes the specified column in the DataFrame.
        
        Parameters:
        column_name (str): The name of the column to encode.
        encoding_type (str): The type of encoding to apply ("label" or "one_hot").
        
        Returns:
        pandas.DataFrame: The DataFrame with the encoded column added.
        """
        if column_name not in self.df.columns:
            raise ValueError(f"Column '{column_name}' not found in DataFrame.")

        if encoding_type == "label":
            self.df[f"encoded_{column_name}"] = self._label_encode(column_name)
        elif encoding_type == "one_hot":
            self.df = self._one_hot_encode(column_name)
        else:
            raise ValueError("Invalid encoding type. Choose 'label' or 'one_hot'.")
        
        return self.df

    def _label_encode(self, column_name):
        """
        Label encode the specified column.
        
        Parameters:
        column_name (str): The name of the column to encode.
        
        Returns:
        pandas.Series: The label-encoded column.
        """
        le = LabelEncoder()
        return le.fit_transform(self.df[column_name])

    def _one_hot_encode(self, column_name):
        """
        One-hot encode the specified column and add it to the DataFrame.

        Parameters:
        column_name (str): The name of the column to encode.

        Returns:
        pandas.DataFrame: The DataFrame with one-hot encoded columns added.
        """
        ohe = OneHotEncoder(sparse=False, drop='first')
        encoded_df = pd.DataFrame(
            ohe.fit_transform(self.df[[column_name]]),
            columns=[f"encoded_{col}" for col in ohe.get_feature_names_out([column_name])]
        )
        self.df = pd.concat([self.df, encoded_df], axis=1)
        return self.df


    def run(self, df, column_name, categorical=True, one_hot=None):
        """
        Run the encoding process on the specified column in the DataFrame.

        Parameters:
        df (pandas.DataFrame): The DataFrame that contains the data.
        column_name (str): The name of the column to encode.
        categorical (bool): If True, perform label encoding. Defaults to True.
        one_hot (bool): If True, perform one-hot encoding. Defaults to None.

        Returns:
        pandas.DataFrame: The DataFrame with the encoded column added.
        """
        self.df = df.copy()  # To avoid modifying the original DataFrame
        
        if categorical:
            return self.encode_column(column_name, encoding_type="label")
        elif one_hot:
            return self.encode_column(column_name, encoding_type="one_hot")
        else:
            raise ValueError("Either categorical or one_hot must be True.")