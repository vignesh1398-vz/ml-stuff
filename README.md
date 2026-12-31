# ML Coursework Findings

This repository contains small machine-learning experiments built with Python and scikit-learn. The projects demonstrate core data-preparation and regression techniques using compact teaching datasets.

## Key findings

| Experiment | Main result | Finding |
| --- | --- | --- |
| [Data preprocessing](./data-preprocessing/) | Mean imputation, encoding, train/test split, and scaling | Missing numeric values can be filled reliably with column means. Categorical data should be encoded before model training, and numeric features should be scaled when a model is scale-sensitive. |
| [Simple linear regression](./regression/linear-regression/) | Salary vs. years of experience | Experience explains most of the salary variation in the training data, but the test score is lower than the training score. This is a useful reminder that fit quality alone does not measure generalization. |
| [Multiple linear regression](./regression/multiple-linear-regression/) | Startup profit from spending and state | The model generalizes well on the supplied split, with a test R-squared of 0.935. R&D, administration, marketing spend, and state provide a strong combined estimate of startup profit. |
| [Polynomial regression](./regression/polynomial-regression/) | Degree-4 salary curve | A fourth-degree model captures the sharp salary growth in the Position-Salaries data far better than a straight line. It raises training R-squared from 0.669 to 0.997, but should be checked for overfitting outside the observed range. |
| [Decision tree regression](./regression/decision-tree-regression/) | Single position level to salary | The unconstrained tree fits every training observation, but this flexibility can create step-like predictions and poor behavior between samples. It predicts a salary of 150,000 for level 6.5. |
| [Random forest regression](./regression/random-forest/) | Ensemble of 10 regression trees | Averaging multiple trees produces a smoother and less extreme prediction than one tree. With 10 estimators, the model predicts 167,000 for level 6.5. |

## Simple linear regression

The notebook uses a 20% test split and 80% training split.

- Training R-squared: **0.968**
- Test R-squared: **0.762**
- Test RMSE: **7,165**
- Fitted relationship: **salary = 25,610 + 9,333 * years of experience**

The positive coefficient is consistent with the data: each additional year of experience is associated with an estimated salary increase of about 9,333 in this simple model.

## Multiple linear regression

The startup dataset has a split of 80% training and 20% testing with `random_state=0`. The categorical state feature is one-hot encoded, with the first state category omitted to avoid a dummy-variable trap.

- Training R-squared: **0.950**
- Test R-squared: **0.935**
- Test RMSE: **9,138**

The model predicts startup profit from R&D spend, administration spend, marketing spend, and the encoded state.

## Polynomial, decision tree, and random forest regression

These notebooks use the Position-Salaries dataset, where level and salary have a strongly nonlinear relationship.

| Model | Training R-squared | Prediction at level 6.5 |
| --- | ---: | ---: |
| Linear regression | 0.669 | 330,379 |
| Polynomial regression, degree 4 | 0.997 | 158,862 |
| Decision tree | 1.000 | 150,000 |
| Random forest, 10 estimators | 0.970 | 167,000 |

The polynomial and tree-based models reproduce the nonlinear salary curve much better than linear regression. The degree-4 polynomial is the closest to the adjacent observed values around level 6.5, while the random forest combines multiple tree predictions and produces a more stable estimate than a single decision tree.

## Data preprocessing

The preprocessing exercise demonstrates:

- Loading tabular data with pandas
- Mean-imputing missing age and salary values
- Label encoding a binary target
- One-hot encoding country categories
- Splitting data into 80% training and 20% testing sets
- Standard scaling the numeric features

The `Data.csv` file contains 10 records, and the pipeline preserves the encoded country structure while preventing missing numeric values from blocking training.

## Repository structure

- `data-preprocessing/` - missing values, encoding, splitting, and feature scaling
- `regression/linear-regression/` - simple linear regression
- `regression/multiple-linear-regression/` - multiple regression with categorical state encoding
- `regression/polynomial-regression/` - linear and degree-4 polynomial comparison
- `regression/decision-tree-regression/` - nonlinear step-wise regression
- `regression/random-forest/` - ensemble random forest regression

## Running the notebooks

Open a notebook in Jupyter or VS Code and run it from the notebook's directory so relative dataset paths resolve correctly.

```bash
python3 -m pip install pandas numpy matplotlib scikit-learn
jupyter notebook
```