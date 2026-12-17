# Linear Regression — California Housing

A Linear Regression project built using **Scikit-Learn**, with a complete workflow covering data preprocessing, model training, prediction, evaluation, and testing.

## Project Overview

The goal is to predict California housing prices using eight input features from the California Housing dataset.

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-Learn
- Pytest

## Project Structure

```text
Linear-Regression/
├── data/
│   └── processed/
│       └── California_housing.csv
├── src/
│   ├── preprocessing.py
│   ├── model.py
│   └── main.py
├── evalution/
│   └── evaluate.py
├── tests/
│   └── test_model.py
├── notes/
│   └── notes.txt
├── requirements.txt
└── Readme.md
```

## Workflow

1. Load the California Housing dataset.
2. Inspect and save the processed dataset.
3. Split data into training and testing sets (80:20).
4. Train a Linear Regression model.
5. Generate predictions.
6. Evaluate using regression metrics.
7. Run automated tests using Pytest.

## Model Evaluation

| Metric | Result |
|---|---:|
| MSE | 0.5559 |
| MAE | 0.5332 |
| RMSE | 0.7456 |
| R² Score | 0.5758 |

The model explains approximately 57.6% of the variance in the test data.

## Testing

Run tests from the `Linear-Regression` directory:

```cmd
python -m pytest tests/test_model.py -v
```

**Test Status:** 4 tests passed.

## What I Learned

- Loading and inspecting real-world datasets.
- Separating preprocessing, modeling, and evaluation logic.
- Splitting datasets into training and testing sets.
- Training and making predictions with Scikit-Learn.
- Understanding regression evaluation metrics.
- Writing automated tests with Pytest.


Part of my Supervised Machine Learning with Scikit-Learn learning journey.
