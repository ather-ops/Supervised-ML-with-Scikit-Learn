
from src.model import LogisticRegressionModel
from evaluation.evaluate import ModelEvaluation

def test_model_pipeline():

    model = LogisticRegressionModel()

    # Prepare dataset
    X_train, X_test, y_train, y_test = model.prepare_data()

    assert len(X_train) == 455
    assert len(X_test) == 114

    # Train model
    trained_model = model.train_model()

    assert trained_model is not None

    # Generate predictions
    predictions = model.predict()

    assert len(predictions) == len(y_test)

    # Generate probabilities
    probabilities = model.predict_proba()

    assert probabilities.shape == (114, 2)

    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()

    assert abs(probabilities.sum(axis=1) - 1).max() < 1e-9

    # Evaluate model
    evaluation = ModelEvaluation(y_test, predictions)

    results = evaluation.eval()

    accuracy, precision, recall, f1, confusion, report = results

    assert 0 <= accuracy <= 1
    assert 0 <= precision <= 1
    assert 0 <= recall <= 1
    assert 0 <= f1 <= 1

    assert confusion.shape == (2, 2)

    assert isinstance(report, str)

    print("\nAll Logistic Regression pipeline checks passed!")

if __name__ == "__main__":
    test_model_pipeline()
