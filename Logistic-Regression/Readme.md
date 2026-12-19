
# Logistic Regression — Breast Cancer Classification

A binary classification project built using Scikit-Learn's Logistic Regression algorithm.

The project uses the Breast Cancer Wisconsin dataset to classify samples into two categories:

- 0 — Malignant
- 1 — Benign

## Project Structure

```text
Logistic-Regression/
│
├── data/
│   ├── raw/
│   └── processed/
│       └── Breast_cancer.csv
│
├── src/
│   ├── preprocessing.py
│   ├── model.py
│   └── main.py
│
├── evaluation/
│   └── evaluate.py
│
├── tests/
│   └── finaltest.py
│
├── notes/
│   └── notes.txt
│
├── requirements.txt
├── .gitignore
└── Readme.md
```

## Technologies

- Python
- NumPy
- Pandas
- Scikit-Learn
- Matplotlib
- Pytest

## Machine Learning Workflow

1. Load the Breast Cancer Wisconsin dataset.
2. Convert the dataset into a Pandas DataFrame.
3. Save the processed dataset as CSV.
4. Split data into training and testing sets.
5. Apply StandardScaler using a Scikit-Learn Pipeline.
6. Train the Logistic Regression model.
7. Generate predictions and probabilities.
8. Evaluate model performance.

## Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | Logistic Regression |
| Dataset samples | 569 |
| Features | 30 |
| Training samples | 455 |
| Testing samples | 114 |
| Test size | 20% |
| Random state | 42 |
| Max iterations | 1000 |
| Scaling | StandardScaler |

## Evaluation Results

Results from the current test split:

| Metric | Result |
|---|---:|
| Accuracy | 98.25% |
| Malignant Precision | 97.62% |
| Malignant Recall | 97.62% |
| Malignant F1-score | 97.62% |

### Confusion Matrix

```text
[[41  1]
 [ 1 71]]
```

### Classification Report

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Malignant | 0.98 | 0.98 | 0.98 |
| Benign | 0.99 | 0.99 | 0.99 |

## Run the Project

Activate your virtual environment from the repository root:

```cmd
.venv\Scripts\activate
```

Move into the project:

```cmd
cd Logistic-Regression
```

Run the main pipeline:

```cmd
python -m src.main
```

Run tests:

```cmd
python -m pytest tests -v
```

## Important Note

This is an educational machine learning project using a public dataset. Its predictions are not medical diagnoses and should not be used for clinical decisions.

## Learning Objectives

- Understand binary classification.
- Implement Logistic Regression using Scikit-Learn.
- Understand feature scaling.
- Work with Scikit-Learn Pipelines.
- Generate class probabilities.
- Evaluate classification models.
- Organize a modular machine learning project.
