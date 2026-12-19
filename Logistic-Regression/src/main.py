from src.model import LogisticRegressionModel
from evaluation.evaluate import ModelEvaluation

if __name__ == "__main__":
    model = LogisticRegressionModel()
    model.prepare_data()
    model.train_model()
    predictions = model.predict()
    probabilities = model.predict_proba()

    evaluation = ModelEvaluation(
    model.y_test,
    predictions
    )

    results = evaluation.eval()

    print("Accuracy:", results[0])
    print("Malignant Precision:", results[1])
    print("Malignant Recall:", results[2])
    print("Malignant F1:", results[3])
    print("Confusion Matrix:\n", results[4])
    print("Classification Report:\n", results[5])
