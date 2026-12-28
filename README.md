# 💳 Holistic Data Preparer – Customer Credit Risk Project

**Data Preprocessing | Missing Value Imputation | Outlier Handling | Feature Engineering**

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Pandas](https://img.shields.io/badge/Pandas-Data_Cleaning-purple)
![NumPy](https://img.shields.io/badge/NumPy-Scientific_Computing-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Preprocessing-orange)
![Project](https://img.shields.io/badge/Project-Completed-success)

## 🎯 Project Overview

This project prepares a customer credit risk dataset for a Machine Learning model that predicts loan default.

**Business Problem:** A fintech company has customer data in four sources, with missing values and extreme readings. It must be combined and cleaned without losing customer records.

**Machine Learning Problem:** Supervised Learning – Binary Classification.

- `default_flag = 1` → Default.
- `default_flag = 0` → No Default.

> ⚠️ **Learning-purpose dataset only:** The data is synthetic and must not be used for real lending decisions.

## 🎯 Project Objectives

- Load data from CSV, JSON, a dummy SQL result and a dummy API response.
- Explore the data and create a data quality report.
- Impute missing values with several methods and compare them.
- Detect and treat outliers.
- Encode, scale and transform features.
- Construct new features.
- Export a dataset ready for Machine Learning.

## 📂 Project Structure

```text
Credit_Risk_Project/
│
├── README.md
├── credit_risk_preprocessing.ipynb
├── project_report.html
├── theory_part_A.pdf
│
├── datasets/
│   ├── transactions.csv
│   ├── customer_metadata.json
│   ├── sql_repayment_history.csv
│   ├── api_economic_indicators.json
│   └── final_processed_data.csv
│
└── images/
    ├── 01_missing_values.png
    └── ... 14 charts
```

## ▶️ How to Run

1. `pip install numpy pandas matplotlib seaborn scikit-learn notebook`
2. Keep the data in `/Users/darshan/Desktop/Credit_Risk_Project/datasets`, or change `path` in the first code cell.
3. Open the notebook and choose **Restart** and **Run All**.

On Mac, if you get `PermissionError`, allow your editor to access the Desktop folder in **System Settings > Privacy & Security > Files and Folders**.

## 📊 Dataset Information

- **Records:** 1,000 customers
- **Columns After Merging:** 18
- **Duplicate Records:** 0
- **Columns With Missing Values:** 5
- **Final Shape:** 1,000 rows × 37 columns

| Source | Columns |
|---|---|
| `transactions.csv` | customer_id, annual_income, loan_amount, loan_purpose, transaction_count, spending_ratio, default_flag |
| `customer_metadata.json` | customer_id, age, gender, region, education_level, employment_type, join_date |
| `sql_repayment_history.csv` | customer_id, repayment_history, credit_score |
| `api_economic_indicators.json` | region, inflation_rate, unemployment_rate, interest_rate |

### Raw Numerical Summary

| Column | Mean | Std | Min | Median | Max |
|---|---|---|---|---|---|
| age | 43.26 | 13.13 | 21 | 43 | 65 |
| annual_income | 466,266 | 479,195 | 56,432 | 380,666 | 9,501,567 |
| loan_amount | 593,462 | 963,993 | 20,237 | 389,261 | 19,558,126 |
| credit_score | 656.99 | 86.96 | 113.8 | 651.5 | 996.7 |
| spending_ratio | 40.73 | 19.48 | 6.36 | 36.33 | 147.72 |
| transaction_count | 80.83 | 45.80 | 11 | 77 | 190 |

## 🔍 Missing Value Analysis

| Column | Missing Count | Missing % | Final Method |
|---|---|---|---|
| annual_income | 95 | 9.5% | MICE + missing indicator |
| age | 89 | 8.9% | Median |
| employment_type | 83 | 8.3% | Most frequent |
| credit_score | 78 | 7.8% | MICE |
| gender | 47 | 4.7% | Most frequent |

![Missing values](images/01_missing_values.png)

Mean, random sample, KNN and complete case analysis were also tried. Complete case analysis would keep only 670 rows.

![Imputation comparison](images/05_imputation_comparison.png)

## 🚨 Outlier Detection and Treatment

| Column | Z-score Outliers | IQR Outliers |
|---|---|---|
| annual_income | 11 | 37 |
| loan_amount | 9 | 72 |
| credit_score | 13 | 26 |

**Treatment:** Winsorization at the 1st and 99th percentiles, then `credit_score` limited to 300–850. No customer was removed.

### Boxplots Before Treatment

![Before treatment](images/06_outliers_before.png)

### Boxplots After Treatment

![After treatment](images/07_outliers_after.png)

### Spread Before vs After (Standard Deviation)

| Column | Raw Std | After Treatment |
|---|---|---|
| annual_income | 479,195 | 254,322 |
| loan_amount | 963,993 | 519,847 |
| credit_score | 87.0 | 73.8 |

## ⚙️ Feature Engineering

| Task | Method |
|---|---|
| Ordinal encoding | education_level |
| Label encoding | gender |
| One-hot encoding | region, loan_purpose, employment_type |
| Binning | annual_income, repayment_history, transaction_count |
| Binarization | credit_score above 700 |
| Date features | year, month, day, weekday from join_date |
| Scaling | Standard, Normalizer, MinMax, MaxAbs, Robust (compared) |
| Transformations | Log, reciprocal, square root, Box-Cox, Yeo-Johnson |
| New features | debt_to_income, avg_monthly_transactions, spending_to_income |

## 📈 Final Visualizations

### Default Distribution

![Default distribution](images/02_target_balance.png)

### Correlation Heatmap

![Correlation heatmap](images/14_correlation_heatmap.png)

## 💡 Key Insights

1. 25.4% of customers defaulted, so the classes are imbalanced.
2. `repayment_history` has the strongest correlation with default (0.37), followed by `credit_score` (-0.33).
3. `debt_to_income` has a weak correlation with default (0.07).
4. Log transform reduced the skew of `spending_ratio` from 1.35 to about 0.
5. Box-Cox and Yeo-Johnson reduced the skew of income and loan amount to about 0.

## ⚠️ Limitations

- Results from synthetic data may not match real customers.
- Preprocessing is fitted on all rows. For real modelling, split into train and test first.
- Some extreme incomes or loans may be real and important.
- No Machine Learning model is trained.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data Manipulation |
| NumPy | Numerical Operations |
| Matplotlib and Seaborn | Visualization |
| scikit-learn | Preprocessing and Imputation |
| Jupyter Notebook | Development Environment |

## 🔮 Future Improvements

- Train Logistic Regression and Random Forest models.
- Put preprocessing in a pipeline to avoid data leakage.
- Handle class imbalance.
- Evaluate using Precision, Recall, F1-Score and ROC-AUC.

## 👨‍💻 Author

**Darshan Patil**

Data Science | Artificial Intelligence & Machine Learning

---

**Thank You!**
