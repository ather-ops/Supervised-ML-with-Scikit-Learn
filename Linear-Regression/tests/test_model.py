from src.model import LinearRegressionModel
from evalution.evaluate import ModelEvaluation
import numpy as np

def test_prepare_data():
    model = LinearRegressionModel()
    model.prepare_data()

    assert model.X_train.shape[0] == 16512
    assert model.y_train.shape[0] == 16512

    assert model.X_test.shape[0] == 4128
    assert model.y_test.shape[0] == 4128

    assert model.X_train.shape[0] == model.y_train.shape[0]
    assert model.X_test.shape[0] == model.y_test.shape[0]

    assert model.X_train.shape[1] == 8
    assert model.X_test.shape[1] == 8

def test_model():
    model = LinearRegressionModel()
    model.prepare_data()
    model.train_model()

    assert model.model is not None

def test_predict():
    model = LinearRegressionModel()
    model.prepare_data()
    model.train_model()
    model.predict()

    assert len(model.y_test) == len(model.y_pred)

# test data for evaluate
def test_evalute():
    y_true = np.array([10,20,30,40])
    y_pred = np.array([12,18,32,38])

    evaluation = ModelEvaluation()
    results = evaluation.evalute(y_true,y_pred)

    assert evaluation.MSE is not None
    assert evaluation.MAE is not None
    assert evaluation.RMSE is not None
    assert evaluation.R2_SCORE is not None
