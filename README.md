# Food Delivery Time Prediction

An end-to-end machine-learning project that predicts **food delivery time (in minutes)** from order, rider, weather, traffic and location data, using the Swiggy delivery dataset. The best models reach about **3.0 to 3.1 minutes MAE** and an **R² of about 0.83**.

## Overview

Accurate delivery-time estimates improve customer trust, reduce cancellations and support calls, and help plan riders and routes. This project covers the full workflow: data cleaning, feature engineering, EDA with hypothesis tests, missing-value experiments, model selection with Optuna, hyperparameter tuning, and a stacking regressor, with experiments tracked in MLflow (DagsHub).

## Dataset

- **Source:** Swiggy delivery data, `swiggy.csv`
- **Raw size:** 45,593 rows × 20 columns
- **Target:** `Time_taken(min)`, delivery time in minutes (range 10 to 54, mean 26.3, bimodal)
- **After cleaning:** 45,502 rows × 26 columns
- **Modelling set (rows with no missing values):** 37,695 rows, split 80/20 into 30,156 train and 7,539 test

Main inputs include rider age and ratings, restaurant and delivery coordinates, order date and time, weather, traffic density, vehicle condition and type, type of order, multiple deliveries, festival flag and city type.

## Workflow

1. **Data cleaning** (`data_clean_utils.py`)
   - Missing values hidden as the string `"NaN "` were converted to real `NaN` (9,131 entries, about 9.27% of rows).
   - Text columns were converted to numbers and dates; the target was stripped of its `(min)` prefix.
   - 38 riders aged 15 and 53 rows with an invalid rating of 6 were removed.
   - Negative coordinates were fixed with `abs()`, and near-zero coordinates were set to `NaN`.
2. **Feature engineering**
   - Haversine distance between restaurant and delivery location, plus a distance category.
   - Day, month, weekend flag, time of day, and pickup time in minutes.
3. **EDA and hypothesis tests**
   - One-way ANOVA, chi-square tests and a normality check.
   - Strongest drivers: festival days (about 45.5 vs 26.0 minutes), multiple deliveries, traffic density and weather. Distance has only a weak correlation with time (r ≈ 0.32).
4. **Preprocessing**
   - `ColumnTransformer` with MinMax scaling, one-hot encoding, and ordinal encoding for traffic and distance category.
   - Yeo-Johnson power transform on the target through `TransformedTargetRegressor`.
5. **Missing-value experiments**
   - Drop rows vs impute (KNN, median, mode, constant) vs impute with missing indicators.
6. **Model selection and tuning**
   - Optuna search across SVR, Random Forest, KNN, Gradient Boosting and XGBoost.
   - Focused tuning of Random Forest and LightGBM with 5-fold cross-validation.
7. **Stacking**
   - Random Forest and LightGBM as base models with a Linear Regression meta-model.

## Results

| Experiment | Test MAE | Test R² |
|---|---|---|
| Linear Regression baseline | 4.68 | 0.60 |
| Random Forest, drop missing rows | 3.08 | 0.83 |
| Random Forest, impute missing values | 3.30 | 0.80 |
| Random Forest, impute + missing indicator | 3.29 | 0.80 |

| Tuned model | CV MAE |
|---|---|
| Random Forest (479 trees, `max_depth=17`) | 3.083 |
| LightGBM | 3.145 |
| Stacking (RF + LightGBM, Linear Regression meta) | about 3.07 to 3.08 |

**Key findings**

- Dropping rows with missing values beat all imputation strategies in this setup.
- Tree ensembles clearly beat Linear Regression, so the relationships are non-linear.
- Stacking gives only a very small gain over the tuned Random Forest, so a single Random Forest is the simpler choice.

## Limitations and next steps

- Compare the drop and impute strategies on the same held-out rows for a fully fair comparison.
- Use a time-based split and tune only with cross-validation (some model-selection steps scored on the test set).
- Check whether `pickup_time_minutes` is available at prediction time; it may leak information for a checkout-time ETA.
- Replace straight-line distance with road distance, and use live traffic and weather data.
- Add SHAP or permutation importance and residual analysis.
- Log one fitted pipeline (preprocessing plus model) to MLflow and serve it through an API.

## Tech stack

Python, pandas, NumPy, scikit-learn, LightGBM, XGBoost, Optuna, MLflow, DagsHub, SciPy, Matplotlib, Seaborn, missingno, Jupyter.
