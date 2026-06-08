# Bank Fraud Detection with Machine Learning

This repository contains a machine learning project developed to detect fraud in banking transactions using supervised classification models.

The project explores transactional behavior, creates new predictive variables and compares different machine learning algorithms to identify fraudulent operations in a highly imbalanced classification problem.

## Objective

Build and evaluate classification models capable of detecting fraudulent banking transactions based on transaction amount, balance variation, transaction type, time patterns and behavioral deviations from each customer’s typical activity.

## Dataset

The dataset used in this project is available on Kaggle:

https://www.kaggle.com/code/rozyshindra/fraud-detection-using-supervised-ml-techniques

The target variable is:

```text
isFraud
```

Where:

```text
0 = Non-fraudulent transaction
1 = Fraudulent transaction
```

## Models

The project compares three supervised machine learning models:

* XGBoost
* Random Forest
* Logistic Regression

## Feature Engineering

The notebook creates additional variables to improve fraud detection, including:

* Transaction sender and receiver type
* Balance variation for sender and receiver
* Transaction value decile
* Transaction hour
* Time of day category
* Difference from the customer’s usual transaction time
* Customer’s typical transaction amount
* Percentage deviation from the customer’s usual transaction amount

## Methodology

The modeling pipeline includes:

* Data loading and initial exploration
* Feature engineering
* Removal of non-predictive identifiers
* One-hot encoding of categorical variables
* Log transformation of skewed numerical variables
* Stratified train-test split
* Feature scaling with StandardScaler
* Hyperparameter tuning with RandomizedSearchCV
* Stratified cross-validation
* Model evaluation on train and test sets

## Evaluation Metrics

The models are evaluated using:

* Precision
* Recall
* F1-score
* Average Precision
* ROC AUC
* Confusion Matrix
* ROC Curve

Since fraud detection is an imbalanced classification problem, metrics focused on the minority class are especially important.

## Requirements

Install the main dependencies:

```bash
pip install pandas numpy matplotlib scikit-learn xgboost
```

## Usage

Open the notebook:

```bash
jupyter notebook FraudDetectionModeling.ipynb
```

Update the dataset path if necessary:

```python
caminho = "RegistrosFraude.csv"
```

Then run the cells in order to train and evaluate the models.

## Applications

* Banking fraud detection
* Transaction monitoring
* Risk analysis
* Anomaly detection
* Supervised machine learning for imbalanced datasets

## Authorship

This project was developed by Peterson Oliveira Florindo.

The use, study, adaptation and sharing of this code are allowed, as long as proper credit is given to the author. This project is made available for educational, academic and research purposes.
