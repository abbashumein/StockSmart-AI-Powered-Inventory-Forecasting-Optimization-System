# ================================
# 1. Imports
# ================================
import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from pathlib import Path
import joblib
import matplotlib

matplotlib.use('Agg')  # Use non-interactive backend for saving plots
import matplotlib.pyplot as plt

# ================================
# 2. Load Data
# ================================
df = pd.read_csv("data/Warehouse_and_Retail_Sales.csv")

print("Initial Shape:", df.shape)
print(df.head())
print(df.info())

# ================================
# 3. Basic Data Quality Checks
# ================================
print("\nMissing Values:\n", df.isnull().sum())
print("\nDuplicate Rows:", df.duplicated().sum())
print("\nUnique Item Types:", df['ITEM TYPE'].unique())
print("\nUnique Years:", sorted(df['YEAR'].unique()))

# ================================
# 4. Cleaning
# ================================
df_clean = df.dropna(subset=['RETAIL SALES']).copy()
df_clean = df_clean[df_clean['RETAIL SALES'] >= 0]
df_clean['SUPPLIER'] = df_clean['SUPPLIER'].fillna('Unknown')
df_clean['ITEM TYPE'] = df_clean['ITEM TYPE'].fillna('Unknown')

# Remove extreme warehouse outliers
df_clean = df_clean[df_clean['WAREHOUSE SALES'] >= -1000]

# Filter high-sparsity items (>80% zeros)
item_zero_pct = df_clean.groupby('ITEM TYPE')['RETAIL SALES'].apply(lambda x: (x == 0).mean())
low_quality_items = item_zero_pct[item_zero_pct > 0.8].index
df_clean = df_clean[~df_clean['ITEM TYPE'].isin(low_quality_items)]
print(f"\nFiltered out high-sparsity items: {low_quality_items.tolist()}")

print("\nCleaned Shape:", df_clean.shape)
print(df_clean.isnull().sum())

# ================================
# 5. EDA (Business-level)
# ================================
monthly_total = (
    df_clean.groupby('MONTH')['RETAIL SALES']
    .sum()
    .reset_index()
)
print("\nMonthly Sales Pattern:\n", monthly_total)

item_share = (
    df_clean.groupby('ITEM TYPE')['RETAIL SALES']
    .sum()
    .sort_values(ascending=False)
)
print("\nSales Share by Item Type:\n", item_share)

zero_sales_pct = (df_clean['RETAIL SALES'] == 0).mean() * 100
print(f"\nZero-sales rows: {zero_sales_pct:.2f}%")

# ================================
# 6. Baseline Model (Benchmark) - FIXED: Proper aggregation, no leakage, monthly totals
# ================================
train_data = df_clean[df_clean['YEAR'] < 2020]
test_data = df_clean[df_clean['YEAR'] == 2020]

# FIXED: Avg monthly total per (MONTH, ITEM TYPE) across pre-2020 years
baseline_monthly_avg = (
    train_data.groupby(['YEAR', 'MONTH', 'ITEM TYPE'])['RETAIL SALES']
    .sum()
    .reset_index(name='monthly_total')
    .groupby(['MONTH', 'ITEM TYPE'])['monthly_total']
    .mean()
    .reset_index(name='RETAIL SALES_pred')
)

# Test: 2020 monthly totals per (MONTH, ITEM TYPE)
test_monthly = (
    test_data.groupby(['MONTH', 'ITEM TYPE'])['RETAIL SALES']
    .sum()
    .reset_index(name='RETAIL SALES')
)

# Merge on ['MONTH', 'ITEM TYPE']
baseline_test = test_monthly.merge(
    baseline_monthly_avg,
    on=['MONTH', 'ITEM TYPE'],
    how='left'
).fillna(0)  # Predict 0 for unseen month-items

baseline_mae = mean_absolute_error(
    baseline_test['RETAIL SALES'],
    baseline_test['RETAIL SALES_pred']
)
non_zero = baseline_test['RETAIL SALES'] > 0
baseline_mape = mean_absolute_percentage_error(
    baseline_test[non_zero]['RETAIL SALES'],
    baseline_test[non_zero]['RETAIL SALES_pred']
) * 100 if non_zero.any() else np.inf

print(f"\nBaseline MAE (Monthly Totals): {baseline_mae:.2f}")
print(f"Baseline MAPE (Monthly Totals): {baseline_mape:.2f}%")


# ================================
# 7. Inventory Policy Logic - IMPROVED: Historical std
# ================================
def inventory_policy(historical_data, forecast, lead_time=1, service_level=0.95):
    avg_demand = forecast['yhat'].mean()
    hist_std = historical_data['y'].std() if len(historical_data) > 1 else 0.0

    z = 1.65  # ~95% service level
    safety_stock = z * hist_std
    reorder_point = avg_demand * lead_time + safety_stock

    return {
        "avg_monthly_demand": round(avg_demand, 2),
        "safety_stock": round(safety_stock, 2),
        "reorder_point": round(reorder_point, 2)
    }


# ================================
# 8. Prophet Forecast + Inventory - FIXED: Ensure 12-month forecast alignment
# ================================
def train_prophet_by_item(df_clean, item_types):
    results = {}
    models = {}

    train_data = df_clean[df_clean['YEAR'] < 2020]
    test_data = df_clean[df_clean['YEAR'] == 2020]

    for item in item_types:
        print(f"\n--- Processing {item} ---")

        train_item = train_data[train_data['ITEM TYPE'] == item].copy()
        if len(train_item) == 0:
            print("Skipped: no train data")
            continue

        train_item['ds'] = pd.to_datetime(
            train_item[['YEAR', 'MONTH']].assign(day=1)
        )
        train_monthly = (
            train_item.groupby('ds')['RETAIL SALES']
            .sum()
            .reset_index()
            .rename(columns={'RETAIL SALES': 'y'})
            .sort_values('ds')
        )

        if len(train_monthly) < 12:
            print("Skipped: insufficient train data")
            continue

        test_item = test_data[test_data['ITEM TYPE'] == item].copy()
        if len(test_item) == 0:
            print("Skipped: no test data")
            continue

        test_item['ds'] = pd.to_datetime(
            test_item[['YEAR', 'MONTH']].assign(day=1)
        )
        test_monthly = (
            test_item.groupby('ds')['RETAIL SALES']
            .sum()
            .reset_index()
            .rename(columns={'RETAIL SALES': 'y'})
            .sort_values('ds')
        )

        # Pad to 12 months if incomplete
        if len(test_monthly) < 12:
            full_range = pd.date_range('2020-01-01', '2020-12-01', freq='MS')
            test_monthly = test_monthly.set_index('ds').reindex(full_range, fill_value=0).reset_index().rename(
                columns={'index': 'ds'})

        # Fit on full train history
        model = Prophet(
            yearly_seasonality=True,
            changepoint_prior_scale=0.05  # Tune for volatility
        )
        model.fit(train_monthly)

        # FIXED: Create future dates for exactly 12 months of 2020
        future_dates = pd.date_range('2020-01-01', '2020-12-01', freq='MS')
        future = pd.DataFrame({'ds': future_dates})

        # Get predictions for these specific dates
        forecast = model.predict(future)
        forecast['yhat'] = forecast['yhat'].clip(lower=0)

        # Now forecast_2020 should have exactly 12 rows
        forecast_2020 = forecast.copy()
        print(f"Forecast shape: {forecast_2020.shape}, Test shape: {test_monthly.shape}")

        # Ensure both have 12 months
        if len(forecast_2020) > 12:
            forecast_2020 = forecast_2020.head(12)
        if len(test_monthly) > 12:
            test_monthly = test_monthly.head(12)

        # Align by dates to ensure correct matching
        forecast_2020 = forecast_2020.set_index('ds')
        test_monthly_aligned = test_monthly.set_index('ds')

        # Get common dates
        common_dates = forecast_2020.index.intersection(test_monthly_aligned.index)

        if len(common_dates) == 0:
            print(f"Warning: No common dates between forecast and test for {item}")
            continue

        forecast_2020 = forecast_2020.loc[common_dates]
        test_monthly_aligned = test_monthly_aligned.loc[common_dates]

        y_pred = forecast_2020['yhat'].values
        test_y = test_monthly_aligned['y'].values

        # Debug print
        print(f"Aligned dates count: {len(common_dates)}")

        mae = mean_absolute_error(test_y, y_pred)
        non_zero_idx = test_y > 0
        mape = mean_absolute_percentage_error(test_y[non_zero_idx],
                                              y_pred[non_zero_idx]) * 100 if non_zero_idx.any() else np.inf

        policy = inventory_policy(train_monthly, forecast_2020.reset_index())

        print(f"MAE: {mae:.2f} | MAPE: {mape:.2f}%")
        print("Inventory Policy:", policy)

        results[item] = {
            "mae": mae,
            "mape": mape,
            "inventory_policy": policy
        }
        models[item] = model

        # Plot forecast
        fig = model.plot(forecast)
        plt.title(f"Prophet Forecast for {item}")
        fig.savefig(f"forecast_{item}.png", bbox_inches='tight')
        plt.close(fig)

    if models:
        Path("models").mkdir(exist_ok=True)
        joblib.dump(models, "models/prophet_models.pkl")
        joblib.dump(results, "models/results.pkl")

        best_item = min(results, key=lambda x: results[x]['mape'])
        print(
            f"\nBest Item: {best_item} | MAE: {results[best_item]['mae']:.2f} | MAPE: {results[best_item]['mape']:.2f}%")

    return results


# ================================
# 9. Run Models
# ================================
ITEM_TYPES = ['LIQUOR', 'BEER', 'WINE']
results = train_prophet_by_item(df_clean, ITEM_TYPES)

print("\nFinal Results:\n", results)

# ================================
# 10. Summary Report
# ================================
print("\n" + "=" * 50)
print("SUMMARY REPORT")
print("=" * 50)
print(f"Baseline Model:")
print(f"  MAE:  {baseline_mae:.2f}")
print(f"  MAPE: {baseline_mape:.2f}%")

print(f"\nProphet Models Performance:")
for item in ITEM_TYPES:
    if item in results:
        print(f"\n{item}:")
        print(f"  MAE:  {results[item]['mae']:.2f}")
        print(f"  MAPE: {results[item]['mape']:.2f}%")
        print(f"  Inventory Policy:")
        print(f"    Avg Monthly Demand: {results[item]['inventory_policy']['avg_monthly_demand']}")
        print(f"    Safety Stock:       {results[item]['inventory_policy']['safety_stock']}")
        print(f"    Reorder Point:      {results[item]['inventory_policy']['reorder_point']}")

# Calculate improvement over baseline
print("\n" + "=" * 50)
print("IMPROVEMENT OVER BASELINE")
print("=" * 50)
for item in ITEM_TYPES:
    if item in results:
        mape_improvement = baseline_mape - results[item]['mape']
        print(f"{item}: {mape_improvement:+.2f}% MAPE improvement")

def train_and_save_all_models():
    """Train models once and save them"""
    global results
    ITEM_TYPES = ['LIQUOR', 'BEER', 'WINE']
    results = train_prophet_by_item(df_clean, ITEM_TYPES)
    return results

# This runs when the script starts
if __name__ == "__main__":
    print("Training models...")
    train_and_save_all_models()
    print("Models trained and saved!")