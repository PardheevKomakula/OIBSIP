# Iris Flower Classification — Data Science Track (Task 1)

## Objective
Train a machine learning classification model to identify the species of an iris flower (Setosa, Versicolor, or Virginica) based on its sepal and petal measurements.

## Dataset
Built-in `sklearn.datasets.load_iris()` — no external download required. 150 samples, 4 features, 3 balanced classes.

## Approach
1. Exploratory Data Analysis — null checks, descriptive stats, pairplots, box plots by species.
2. Identified petal length/width as the most discriminative features.
3. 80/20 train/test split with stratification.
4. Trained and compared 3 classifiers: Logistic Regression, K-Nearest Neighbors, Decision Tree.
5. Evaluated each using accuracy, confusion matrix, and classification report (precision/recall/F1).
6. Selected the best-performing model based on test accuracy.

## Tech Stack
Python, scikit-learn, pandas, matplotlib, seaborn, Jupyter Notebook

## How to Run
1. Open `iris_classification.ipynb` in Jupyter Notebook / JupyterLab / VS Code.
2. Run all cells top to bottom — no dataset download needed.

## Results
All three models achieve high accuracy on this dataset due to strong class separability, especially on petal measurements. See the notebook's final section for the declared best model and its accuracy score.
