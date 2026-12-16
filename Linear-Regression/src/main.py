import pandas as pd
from src.model import LinearRegressionModel
from evalution.evaluate import ModelEvaluation

if __name__ == "__main__":
    model = LinearRegressionModel()
    model.prepare_data()
    model.train_model()
    predictions = model.predict()

    evaluate = ModelEvaluation()
    results = evaluate.evalute(model.y_test,predictions)

    print(results)
