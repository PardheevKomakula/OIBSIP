# Sales Prediction Using Python — Data Science Track (Task 5)

## Objective
Build a regression model that predicts product sales based on advertising spend across TV, Radio, and Newspaper channels.

## Dataset
**Advertising.csv** — search "Advertising dataset" on Kaggle.com (classic dataset, columns: TV, Radio, Newspaper, Sales). Place `Advertising.csv` in this folder before running.

## Approach
1. EDA — null check, descriptive stats, pairplot of all features.
2. Individual scatter plots: Sales vs each advertising channel.
3. Correlation matrix heatmap.
4. 80/20 train/test split.
5. Trained Linear Regression (baseline) and Random Forest Regressor.
6. Evaluated using MAE, RMSE, R² score.
7. Actual vs Predicted scatter plots for both models.
8. Residual plot for the best-performing model.
9. Feature impact analysis — coefficients (Linear Regression) and feature importance (Random Forest) to identify which channel drives sales most.

## Tech Stack
Python, pandas, scikit-learn, matplotlib, seaborn, Jupyter Notebook

## How to Run
1. Download the dataset and save as `Advertising.csv` in this folder.
2. Open `sales_prediction.ipynb` and run all cells top to bottom.

## Results
TV advertising spend consistently shows the strongest positive impact on sales across both models. Newspaper spend contributes the least. See the notebook for exact MAE/RMSE/R² values and the residual analysis.
