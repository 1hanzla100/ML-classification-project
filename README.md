# Occupancy Classification Project

This project predicts whether a room is occupied or not occupied using simple room sensor data.

The target column is:

- `Occupancy`
- `0` means not occupied
- `1` means occupied

The model uses these input features:

- `Temperature` in Celsius
- `Humidity` as relative humidity percentage
- `Light` in Lux
- `CO2` in ppm
- `HumidityRatio` in kgwater-vapor/kg-air

## Project Files

```text
raw_data/
  datatraining.csv
  datatest.csv
  datatest2.csv

preprocessor.py
decision_tree.py
knn.py
logistic_regression.py
random_forest.py
naive_bayes.py
requirements.txt
```

## What Each File Does

### `raw_data/`

This folder contains the original CSV files.

There are 3 CSV files. The preprocessing script combines them into one dataset.

### `preprocessor.py`

This file cleans and prepares the data.

It does these steps:

- Loads all 3 CSV files
- Combines them into one dataframe
- Checks number of rows and features
- Checks data types
- Checks missing values
- Checks invalid dates
- Checks correlation with `Occupancy`
- Checks possible outliers using IQR
- Fills missing values if any exist
- Drops the `date` column before training
- Scales numeric features
- Saves the final clean file as `processed_data.csv`

### `processed_data.csv`

This is the cleaned dataset created by `preprocessor.py`.

All model files use this file for training.

### `decision_tree.py`

Trains a Decision Tree model.

Model parameters:

- `max_depth=5`: limits the tree depth so the model does not grow too complex.
- `min_samples_leaf=200`: each final leaf must have at least 200 samples, which helps reduce overfitting.
- `random_state=42`: makes results repeatable every time the script runs.

Output model file:

```text
decision_tree_model.pkl
```

### `knn.py`

Trains a K-Nearest Neighbors model.

Model parameters:

- `n_neighbors=801`: uses many nearby records for each prediction, which makes the model smoother and less sensitive to noise.

Output model file:

```text
knn_model.pkl
```

### `logistic_regression.py`

Trains a Logistic Regression model.

Model parameters:

- `C=0.001`: uses strong regularization so the model does not fit too sharply to the training data.
- `max_iter=1000`: gives the model enough iterations to finish training.
- `random_state=42`: makes results repeatable every time the script runs.

Output model file:

```text
logistic_regression_model.pkl
```

### `random_forest.py`

Trains a Random Forest model.

This random forest uses:

- 3 decision trees
- Bagging using random records across trees
- Random feature selection across trees

Model parameters:

- `n_estimators=3`: builds 3 decision trees in the forest.
- `bootstrap=True`: trains each tree on a random sample of records.
- `max_features="sqrt"`: lets each split consider only a random subset of features.
- `max_depth=5`: limits each tree depth so trees do not become too complex.
- `min_samples_leaf=200`: each final leaf must have at least 200 samples, which helps reduce overfitting.
- `random_state=42`: makes results repeatable every time the script runs.

Output model file:

```text
random_forest_model.pkl
```

### `naive_bayes.py`

Trains a Naive Bayes model.

This project uses Gaussian Naive Bayes because the dataset has continuous numeric sensor values.

Model parameters:

- `var_smoothing=1`: adds smoothing to variance calculations so the model is more stable and less overconfident.

Output model file:

```text
naive_bayes_model.pkl
```

## Setup Guide

### 1. Open the project folder

```bash
cd /Users/MacBook/Documents/ML/Project
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

### 3. Activate the virtual environment

On macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 4. Install required packages

```bash
pip install -r requirements.txt
```

## How To Run The Project

Run preprocessing first:

```bash
python3 preprocessor.py
```

This creates:

```text
processed_data.csv
```

Then run any model file:

```bash
python3 decision_tree.py
python3 knn.py
python3 logistic_regression.py
python3 random_forest.py
python3 naive_bayes.py
```

Each model prints:

- 5-fold cross-validation accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Classification report

Each model also saves a `.pkl` file.

## Recommended Run Order

```bash
python3 preprocessor.py
python3 decision_tree.py
python3 knn.py
python3 logistic_regression.py
python3 random_forest.py
python3 naive_bayes.py
```

## What Is 5-Fold Cross-Validation?

5-fold cross-validation splits the training data into 5 parts.

The model trains on 4 parts and validates on 1 part.

This repeats 5 times, so every part gets used for validation once.

This gives a more reliable score than using only one train/test split.

## Metrics Explained

### Accuracy

How many total predictions were correct.

### Precision

When the model predicts occupied, how often it is correct.

### Recall

Out of all truly occupied cases, how many the model found.

### F1-score

A balance between precision and recall.

### Confusion Matrix

Shows correct and wrong predictions for both classes.

For this project:

- Class `0` means not occupied
- Class `1` means occupied

## Notes

- The `date` column is checked, but not used for model training.
- The model uses only sensor readings as input features.
- Missing values are handled with simple median/mode filling.
- Numeric features are scaled using standardization.
- Outliers are reported but not removed because they look like real sensor readings.

## Simple Workflow

1. Put raw CSV files in `raw_data/`
2. Run `preprocessor.py`
3. Run a model file
4. Read printed metrics
5. Use the saved `.pkl` model file if needed
