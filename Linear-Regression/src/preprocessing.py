import pandas as pd
from sklearn.datasets import fetch_california_housing
import numpy as np
from pathlib import Path
class DataPreprocessor:
    def __init__(self):
        self.data = None

    def load_data(self):
        self.data = fetch_california_housing()
        X = self.data.data
        y = self.data.target

        df = pd.DataFrame(X,columns = self.data.feature_names)
        df["MedHouseVal"] = np.asarray(y)

        self.data = df
        return df

    def inspect_data(self):
        if self.data is None:
            return "First load the dataset"
        head = self.data.head()
        shapes = self.data.shape
        About_data = self.data.describe()
        Missing_Values = self.data.isnull().sum()
        Duplicated_Values = self.data.duplicated().sum()

        return head,shapes,About_data,Missing_Values,Duplicated_Values
    def save_data(self):
        if self.data is None:
            return "First load the dataset"
        destination = Path(__file__).resolve().parent.parent / "data" / "processed"
        destination.mkdir(parents=True, exist_ok=True)

        file_path = destination /"California_housing.csv"
        self.data.to_csv(file_path,index = False)
        return "Data Saved Successfully"

# Testing
processor = DataPreprocessor()
df = processor.load_data()
results = processor.inspect_data()
print(results)
processor.save_data()
