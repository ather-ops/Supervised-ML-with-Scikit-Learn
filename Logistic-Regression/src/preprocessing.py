import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.datasets import load_breast_cancer

class DataProcessor:
    def __init__(self):
        self.data = None
        self.X = None
        self.y = None

    def load_data(self):
        self.data = load_breast_cancer()
        self.X = self.data.data
        self.y = self.data.target

        df = pd.DataFrame(self.X,columns=self.data.feature_names)

        df["target"] = np.asarray(self.y)
        self.data = df
        return df

    def inspect_data(self):
        if self.data is None:
            return "Firts Load the data"
        head = self.data.head()
        shapes = self.data.shape
        about_data = self.data.describe()
        missing_values = self.data.isnull().sum()
        duplicated_values = self.data.duplicated().sum()
        number_of_samples = pd.Series(self.y).value_counts()

        return head,shapes,about_data,missing_values,duplicated_values,number_of_samples
    def save_data(self):
        if self.data is None:
            return "First Load the data"
        destination = Path(__file__).resolve().parent.parent/"data"/"processed"
        destination.mkdir(parents=True,exist_ok=True)

        file_path = destination/"Breast_cancer.csv"
        self.data.to_csv(file_path,index = False)
        return "Data Saved successfully"

# Testing
processor = DataProcessor()
df = processor.load_data()
results = processor.inspect_data()

print(results)
processor.save_data()
