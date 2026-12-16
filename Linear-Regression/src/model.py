import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

class LinearRegressionModel:
    def __init__(self):
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.model = None
        self.y_pred = None
    def prepare_data(self):
        df = pd.read_csv("data/processed/California_housing.csv")

        X = df.drop(columns=["MedHouseVal"])
        y = df["MedHouseVal"]

        self.X_train,self.X_test , self.y_train,self.y_test = train_test_split(X,y, random_state=42, test_size=0.2)

        return self.X_train, self.X_test,self.y_train, self.y_test
    def train_model(self):
        self.model = LinearRegression()
        self.model.fit(self.X_train,self.y_train)
        return self.model
    def predict(self):
        self.y_pred = self.model.predict(self.X_test)
        return self.y_pred

# Manual Testing
model = LinearRegressionModel()
model.prepare_data()
model.train_model()
prediction = model.predict()

print(model.X_train.shape)
print(model.X_test.shape)

print("Model :",model.model)
print("Training Completed")

print("Actual values :",model.y_test.head().values)
print("Predicted Values :",prediction[:5])
