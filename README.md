# Credit Default Predictor

This project aims to predict credit default using a dataset of loans from Lending Club. The analysis, feature engineering, model training, and evaluation are performed in the `creditdefault.ipynb` notebook.

## Table of Contents
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Data](#data)
- [Exploratory Data Analysis (EDA)](#exploratory-data-analysis-eda)
- [Feature Engineering](#feature-engineering)
- [Modeling](#modeling)
- [Evaluation](#evaluation)
- [Results](#results)

## Installation

To run this project, you need to install the required Python packages. You can do this by running the following command:

```bash
pip install -r requirements.txt
```

## Usage

The main analysis and model development can be found in the Jupyter Notebook:

[creditdefault.ipynb](creditdefault.ipynb)

To use it, start a Jupyter Notebook server:

```bash
jupyter notebook
```

Then, open `creditdefault.ipynb` in your browser.

## Project Structure

```
.
├── creditdefault.ipynb
├── datasets
│   ├── archive
│   │   ├── accepted_2007_to_2018q4
│   │   │   └── accepted_2007_to_2018Q4.csv
│   │   └── rejected_2007_to_2018q4
│   │       └── rejected_2007_to_2018Q4.csv
├── plots
│   ├── gains_lift_chart.png
│   ├── ks_curves.png
│   ├── roc_pr_curves.png
│   └── score_distributions.png
├── README.md
├── requirements.txt
└── src
    ├── feature_engineering.py
    └── lending_club_eda.py
```

## Data

The dataset used is the "Lending Club Loan Data" from 2007 to 2018. It contains information on accepted and rejected loans. The primary file used for this analysis is `accepted_2007_to_2018Q4.csv`.

## Exploratory Data Analysis (EDA)

Key insights from the EDA include:
- **Missing Values:** Several columns related to joint applications and hardship plans have a high percentage of missing values and were dropped.
- **Target Variable:** The `loan_status` column was used to create the binary target variable `is_default`.
- **Correlations:** Strong correlations were found between `loan_amnt`, `funded_amnt`, and `installment`. `int_rate` showed a negative correlation with `fico_range_low`.

## Feature Engineering

A feature engineering pipeline was created to transform the raw data into a format suitable for modeling. This included:
- Converting `term` to a numeric feature.
- Ordinal encoding for `grade` and `sub_grade`.
- Log transformations for skewed features like `loan_amnt` and `annual_inc`.
- Creating binary flags for features like `delinq_2yrs` and `pub_rec`.
- Creating interaction features like `int_rate_x_dti`.

## Modeling

Three different models were trained to predict credit default:
1.  **Logistic Regression**
2.  **Gradient Boosting Machine (GBM)**
3.  **Random Forest**

A time-based split was used to create training (pre-2017) and testing (2017-2018) sets.

## Evaluation

The models were evaluated using several credit-risk-specific metrics:
- **AUC (Area Under the ROC Curve)**
- **Gini Coefficient**
- **KS (Kolmogorov-Smirnov) Statistic**
- **Average Precision**

Visualizations were created to compare the models:
- **ROC and Precision-Recall Curves:** [plots/roc_pr_curves.png](plots/roc_pr_curves.png)
- **Score Distributions:** [plots/score_distributions.png](plots/score_distributions.png)
- **KS Curves:** [plots/ks_curves.png](plots/ks_curves.png)
- **Cumulative Gains and Lift Charts:** [plots/gains_lift_chart.png](plots/gains_lift_chart.png)

## Results

The evaluation metrics showed that the Gradient Boosting Machine (GBM) model performed the best across most metrics, particularly in terms of Gini coefficient and KS statistic, which are crucial for credit risk modeling. The decile tables provide a detailed breakdown of model performance across different risk segments.
 
