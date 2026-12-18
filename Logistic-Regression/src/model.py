import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from pathlib import Path

class LogisticRegressionModel:
    def __init__(self):
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.model = None
        self.y_pred = None
        self.y_proba = None

    def prepare_data(self):
        data_path = Path(__file__).resolve().parent.parent / "data" / "processed" / "Breast_cancer.csv"
        df = pd.read_csv(data_path)

        X = df.drop(columns=["target"])
        y = df["target"]

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X,
            y,
            random_state=42,
            test_size=0.2,
            stratify=y
        )

        return self.X_train, self.X_test, self.y_train, self.y_test

    def train_model(self):
        self.model = Pipeline([
            ("scaler",StandardScaler()),
            ("classifier",LogisticRegression(max_iter=1000))
        ])
        self.model.fit(self.X_train, self.y_train)

        return self.model

    def predict(self):
        self.y_pred = self.model.predict(self.X_test)
        return self.y_pred
    def predict_proba(self):
        self.y_proba = self.model.predict_proba(self.X_test)
        return self.y_proba


# Manual Testing
if __name__ == "__main__":
    model = LogisticRegressionModel()
    model.prepare_data()
    model.train_model()
    prediction = model.predict()
    probabilities = model.predict_proba()

    print(model.X_train.shape)
    print(model.X_test.shape)

    print("Model :",model.model)
    print("Training Completed")

    print("Actual values :",model.y_test.head().values)
    print("Predicted Values :",prediction[:5])

    print("First 5 probabilities :",probabilities[:5])
