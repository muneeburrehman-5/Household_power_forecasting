# Household Energy Consumption Forecasting

## 1) Task objective

The goal of this project is to build an end-to-end **time series forecasting pipeline** for household electricity demand using the UCI *Individual Household Electric Power Consumption* dataset.

The specific objective is to forecast **`Global_active_power`** (in kW) for the next **168 hours (1 week)** so that energy demand patterns can be better anticipated for planning, load balancing, and smarter home/utility decisions.

---

## 2) My approach

### a) Data loading and quality handling
- Loaded ~**1,048,575** minute-level rows from `household_power_consumption.csv`.
- Treated `'?'` as missing values during ingestion (`na_values='?'`) to avoid incorrect object dtypes.
- Combined `Date` + `Time` into a proper `DatetimeIndex`, sorted chronologically.
- Interpolated missing values using **time-based interpolation** to preserve temporal continuity.
- Confirmed all missing values were resolved after interpolation.

### b) Time-series preprocessing
- Resampled minute-level data to **hourly frequency** to reduce noise and computational cost.
- Aggregation strategy:
  - Mean for continuous electrical measurements (`Global_active_power`, `Voltage`, etc.)
  - Sum for sub-metering channels (`Sub_metering_1/2/3`)
- Final hourly dataset shape: **17,477 rows × 7 columns**

### c) Exploratory data analysis (EDA)
Performed focused EDA on target behavior and seasonality:
- Full-history trend plot of hourly `Global_active_power`
- Average demand by:
  - Hour of day (daily load curve)
  - Day of week
  - Month (seasonality)
- Correlation heatmap across electrical variables
- ACF/PACF analysis for autocorrelation structure and ARIMA order guidance

### d) Feature engineering (for ML model)
Engineered leakage-aware time features from the target series:
- **Calendar features:** hour, dayofweek, weekend flag, month, day, night flag
- **Lag features:** 1h, 2h, 3h, 24h, 168h
- **Rolling features:** 24h rolling mean and std (computed using past-only values)

> Important modeling choice: concurrent predictors like `Global_intensity`, `Voltage`, and sub-metering were intentionally excluded from XGBoost features to avoid unfair near-contemporaneous leakage and keep forecasting realistic.

### e) Modeling strategy and fair evaluation
Used a chronological split with last **168 hours** as test set.

Compared 3 paradigms:
1. **ARIMA (2,1,2)** – classical statistical baseline informed by ACF/PACF  
2. **Prophet** – additive trend + daily/weekly seasonality  
3. **XGBoost** – supervised regression with engineered time features using **recursive multi-step forecasting** for fair horizon prediction

Evaluation metrics:
- **MAE**
- **RMSE**
- **R²**

---

## 3) Results and insights

### Model performance (1-week horizon)

- **ARIMA**  
  - MAE: **0.7564**  
  - RMSE: **0.9242**  
  - R²: **-0.0204**

- **Prophet**  
  - MAE: **0.5594**  
  - RMSE: **0.7297**  
  - R²: **0.3639**

- **XGBoost**  
  - MAE: **0.5277**  
  - RMSE: **0.7191**  
  - R²: **0.3822**

### Key insights
- **XGBoost performed best overall** on this dataset for 168-hour forecasting, with the lowest MAE/RMSE and highest R².
- **Prophet was a strong second**, effectively capturing daily/weekly consumption seasonality.
- **ARIMA underperformed** for this horizon, suggesting limited capacity for the dataset’s nonlinear and multi-seasonal structure.
- EDA confirms clear **intra-day and weekly demand cycles**, validating the value of lag and calendar-based features.
- Strong correlation between `Global_active_power` and `Global_intensity` is physically expected and highlights why careful feature design is necessary to prevent unrealistic leakage.

---

## Repository contents
- `Household_power_forecasting.ipynb` — complete end-to-end analysis, modeling, and visualizations  
- `household_power_consumption.csv` — input dataset (expected locally)  
- `README.md` — project summary and outcomes

---

## How to run
1. Install dependencies:
   - `numpy`, `pandas`, `matplotlib`, `seaborn`
   - `statsmodels`, `prophet`, `xgboost`, `scikit-learn`
2. Place `household_power_consumption.csv` in the project root.
3. Run the notebook:
   - `Household_power_forecasting.ipynb`
4. Reproduce preprocessing, model training, and 168-hour forecast comparison.

---

## Author
**Muneeb-ur-Rehman**
