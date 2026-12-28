# Holistic Data Preparer: Customer Credit Risk

Beginner-friendly preprocessing and feature engineering project on 1,000 synthetic customers.

## Files
| File | Purpose |
|---|---|
| credit_risk_preprocessing.ipynb | Main code (Parts B to H), already run |
| datasets/transactions.csv | Main CSV data |
| datasets/customer_metadata.json | Customer details |
| datasets/sql_repayment_history.csv | Dummy SQL query result |
| datasets/api_economic_indicators.json | Dummy API response |
| datasets/final_processed_data.csv | Final output |
| images/ | Charts from the notebook |
| project_report.html | Project report |
| theory_part_A.pdf | Theory answers (Part A) |

## How to run
1. `pip install numpy pandas matplotlib seaborn scikit-learn notebook`
2. Keep the datasets in `/Users/darshan/Desktop/Credit_Risk_Project/datasets` (or change `path` in the first code cell).
3. Open the notebook and choose **Run All**.

## Libraries
numpy, pandas, matplotlib, seaborn and sklearn.preprocessing only. Because of this limit:

| Assignment item | Done with |
|---|---|
| SimpleImputer | pandas `fillna` |
| KNN Imputer, MICE | numpy |
| Pandas Profiling | quality report table in pandas |
| ColumnTransformer | separate transforms joined with `pd.concat` |

## Note
For real modelling, split into train and test first and fit all preprocessing on the training data only.
