import pandas as pd
import numpy as np

# Load NLP predictions
train = pd.read_parquet("forecast_train_predictions.parquet")
test = pd.read_parquet("forecast_test_predictions.parquet")

df = pd.concat([train, test], ignore_index=True)
df["month"] = pd.to_datetime(df["month"])

# Exclude September 2025 because it is incomplete
df = df[df["month"] < "2025-09-01"].copy()

# Create a complete monthly grid
months = pd.date_range(
    df["month"].min(), df["month"].max(), freq="MS"
)
regions = sorted(df["region"].unique())
event_types = sorted(df["event_type"].unique())

grid = pd.MultiIndex.from_product(
    [months, regions, event_types],
    names=["month", "region", "event_type"]
)

# Actual monthly event counts
actual = df.groupby(
    ["month", "region", "event_type"]
).size().rename("actual_count")

# Monthly counts based on NLP predictions
nlp = df.groupby(
    ["month", "region", "predicted_event_type"]
).size().rename("nlp_count")

nlp.index = nlp.index.set_names(
    ["month", "region", "event_type"]
)

# Combine actual and NLP-predicted counts
monthly = pd.DataFrame(index=grid)
monthly = monthly.join(actual).join(nlp)
monthly = monthly.fillna(0).reset_index()

# Total events per region
monthly["regional_total"] = monthly.groupby(
    ["month", "region"]
)["actual_count"].transform("sum")

monthly["actual_share"] = (
    monthly["actual_count"]
    / monthly["regional_total"].replace(0, np.nan)
).fillna(0)

print("Monthly dataset shape:", monthly.shape)
print("Months:", monthly["month"].nunique())
print("Regions:", monthly["region"].nunique())
print("Event types:", monthly["event_type"].nunique())
print(monthly.head(12))

monthly.to_parquet("monthly_forecast_data.parquet", index=False)

from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Sort chronologically within each region and event type
monthly = monthly.sort_values(
    ["region", "event_type", "month"]
).reset_index(drop=True)

# Historical NLP counts as forecasting features
groups = monthly.groupby(["region", "event_type"])

monthly["lag_1"] = groups["nlp_count"].shift(1)
monthly["lag_2"] = groups["nlp_count"].shift(2)
monthly["lag_3"] = groups["nlp_count"].shift(3)

monthly["rolling_mean_3"] = (
    monthly[["lag_1", "lag_2", "lag_3"]].mean(axis=1)
)

# Seasonal features
monthly["month_sin"] = np.sin(
    2 * np.pi * monthly["month"].dt.month / 12
)
monthly["month_cos"] = np.cos(
    2 * np.pi * monthly["month"].dt.month / 12
)

# Remove observations without sufficient history
model_data = monthly.dropna(
    subset=["lag_1", "lag_2", "lag_3"]
).copy()

# Preserve original chronological train/test split
train_data = model_data[
    model_data["month"] <= "2024-05-01"
].copy()

test_data = model_data[
    model_data["month"] >= "2024-06-01"
].copy()

numeric_features = [
    "lag_1", "lag_2", "lag_3",
    "rolling_mean_3", "month_sin", "month_cos"
]

categorical_features = ["region", "event_type"]
features = numeric_features + categorical_features

preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), numeric_features),
    ("categorical", OneHotEncoder(handle_unknown="ignore"),
     categorical_features)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regression", PoissonRegressor(alpha=0.1, max_iter=2000))
])

# Train forecasting model
model.fit(
    train_data[features],
    train_data["actual_count"]
)

# Predict held-out monthly event counts
test_data["predicted_count"] = model.predict(
    test_data[features]
)

# Previous-month baseline
test_data["baseline_count"] = test_data["lag_1"]

print("\nFORECASTING RESULTS")
print("Training observations:", len(train_data))
print("Testing observations:", len(test_data))

for name, column in [
    ("Previous-month baseline", "baseline_count"),
    ("Poisson regression", "predicted_count")
]:
    mae = mean_absolute_error(
        test_data["actual_count"], test_data[column]
    )
    rmse = np.sqrt(mean_squared_error(
        test_data["actual_count"], test_data[column]
    ))
    print(f"{name}: MAE = {mae:.2f}, RMSE = {rmse:.2f}")

# Calculate predicted regional totals and event type shares
test_data["predicted_regional_total"] = test_data.groupby(
    ["month", "region"]
)["predicted_count"].transform("sum")

test_data["predicted_share"] = (
    test_data["predicted_count"]
    / test_data["predicted_regional_total"].replace(0, np.nan)
).fillna(0)

test_data.to_parquet(
    "forecast_evaluation.parquet", index=False
)

print("\nForecast evaluation saved.")

# Poisson regression with log-transformed count features
count_features = [
    "lag_1", "lag_2", "lag_3", "rolling_mean_3"
]

train_log = train_data.copy()
test_log = test_data.copy()

for col in count_features:
    train_log[col] = np.log1p(train_log[col])
    test_log[col] = np.log1p(test_log[col])

model.fit(train_log[features], train_log["actual_count"])

test_data["log_poisson_count"] = model.predict(
    test_log[features]
)

mae = mean_absolute_error(
    test_data["actual_count"],
    test_data["log_poisson_count"]
)

rmse = np.sqrt(mean_squared_error(
    test_data["actual_count"],
    test_data["log_poisson_count"]
))

print("\nLOG-TRANSFORMED POISSON RESULTS")
print(f"MAE = {mae:.2f}, RMSE = {rmse:.2f}")

test_data.to_parquet(
    "forecast_evaluation.parquet", index=False
)

# Evaluate regional totals and event type shares
print("\nREGIONAL FORECAST EVALUATION")

for name, column in [
    ("Previous-month baseline", "baseline_count"),
    ("Original Poisson", "predicted_count"),
    ("Log-transformed Poisson", "log_poisson_count")
]:
    regional = test_data.groupby(
        ["month", "region"]
    )[["actual_count", column]].sum()

    regional_mae = mean_absolute_error(
        regional["actual_count"], regional[column]
    )

    regional_rmse = np.sqrt(mean_squared_error(
        regional["actual_count"], regional[column]
    ))

    predicted_total = test_data.groupby(
        ["month", "region"]
    )[column].transform("sum")

    predicted_share = (
        test_data[column]
        / predicted_total.replace(0, np.nan)
    ).fillna(0)

    # Evaluate shares only where actual events occurred
    valid = test_data["regional_total"] > 0

    share_mae = mean_absolute_error(
        test_data.loc[valid, "actual_share"],
        predicted_share[valid]
    )

    print(f"\n{name}")
    print(f"Regional count MAE: {regional_mae:.2f}")
    print(f"Regional count RMSE: {regional_rmse:.2f}")
    print(f"Event type share MAE: {share_mae * 100:.2f} percentage points")

# Approximate geographic adjacency between ACLED regions
edges = [
    ("North America", "Central America"),
    ("Central America", "South America"),
    ("Central America", "Caribbean"),
    ("Europe", "Middle East"),
    ("Europe", "Caucasus and Central Asia"),
    ("Northern Africa", "Western Africa"),
    ("Northern Africa", "Middle Africa"),
    ("Northern Africa", "Eastern Africa"),
    ("Northern Africa", "Middle East"),
    ("Western Africa", "Middle Africa"),
    ("Middle Africa", "Eastern Africa"),
    ("Middle Africa", "Southern Africa"),
    ("Eastern Africa", "Southern Africa"),
    ("Middle East", "South Asia"),
    ("Middle East", "Caucasus and Central Asia"),
    ("Caucasus and Central Asia", "South Asia"),
    ("Caucasus and Central Asia", "East Asia"),
    ("South Asia", "East Asia"),
    ("South Asia", "Southeast Asia"),
    ("East Asia", "Southeast Asia")
]

neighbors = {region: [] for region in regions}

for a, b in edges:
    neighbors[a].append(b)
    neighbors[b].append(a)

lookup = monthly.set_index(
    ["month", "region", "event_type"]
)["nlp_count"]

def neighbor_lag(row):
    previous_month = row["month"] - pd.DateOffset(months=1)

    return sum(
        lookup.get(
            (previous_month, region, row["event_type"]), 0
        )
        for region in neighbors[row["region"]]
    )

model_data["neighbor_lag"] = model_data.apply(
    neighbor_lag, axis=1
)

spatial_data = model_data.copy()

spatial_numeric = numeric_features + ["neighbor_lag"]
spatial_features = spatial_numeric + categorical_features

for col in count_features + ["neighbor_lag"]:
    spatial_data[col] = np.log1p(spatial_data[col])

spatial_train = spatial_data[
    spatial_data["month"] <= "2024-05-01"
].copy()

spatial_test = spatial_data[
    spatial_data["month"] >= "2024-06-01"
].copy()

spatial_model = Pipeline([
    ("preprocessor", ColumnTransformer([
        ("numeric", StandardScaler(), spatial_numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ])),
    ("regression", PoissonRegressor(alpha=0.1, max_iter=2000))
])

spatial_model.fit(
    spatial_train[spatial_features],
    spatial_train["actual_count"]
)

test_data["spatial_poisson_count"] = spatial_model.predict(
    spatial_test[spatial_features]
)

print("\nSPATIAL POISSON RESULTS")

print("MAE:", round(mean_absolute_error(
    test_data["actual_count"],
    test_data["spatial_poisson_count"]
), 2))

print("RMSE:", round(np.sqrt(mean_squared_error(
    test_data["actual_count"],
    test_data["spatial_poisson_count"]
)), 2))

test_data.to_parquet(
    "forecast_evaluation.parquet", index=False
)

from sklearn.base import clone

# Use March-May 2024 for validation
validation_start = pd.Timestamp("2024-03-01")

candidates = {
    "Original Poisson": (model, train_data, features),
    "Log-transformed Poisson": (model, train_log, features),
    "Spatial Poisson": (spatial_model, spatial_train, spatial_features)
}

validation_scores = {}

print("\nVALIDATION RESULTS")

for name, (estimator, data, cols) in candidates.items():
    candidate = clone(estimator)

    fit = data[data["month"] < validation_start]
    val = data[data["month"] >= validation_start]

    candidate.fit(fit[cols], fit["actual_count"])
    predictions = candidate.predict(val[cols])

    mae = mean_absolute_error(val["actual_count"], predictions)
    validation_scores[name] = mae

    print(f"{name}: MAE = {mae:.2f}")

val = train_data[train_data["month"] >= validation_start]

baseline_mae = mean_absolute_error(
    val["actual_count"], val["lag_1"]
)

validation_scores["Previous-month baseline"] = baseline_mae

print(f"Previous-month baseline: MAE = {baseline_mae:.2f}")

best_model = min(validation_scores, key=validation_scores.get)

print("\nBest validation model:", best_model)

# Refit selected model using all complete historical months
final_data = model_data.copy()

for col in count_features:
    final_data[col] = np.log1p(final_data[col])

final_model = clone(model)

final_model.fit(
    final_data[features],
    final_data["actual_count"]
)

# Create next-month forecast rows
next_month = monthly["month"].max() + pd.DateOffset(months=1)

future = pd.MultiIndex.from_product(
    [[next_month], regions, event_types],
    names=["month", "region", "event_type"]
).to_frame(index=False)

# Use historical NLP predictions for lagged features
for lag in [1, 2, 3]:
    future[f"lag_{lag}"] = future.apply(
        lambda row: lookup.loc[
            (
                next_month - pd.DateOffset(months=lag),
                row["region"],
                row["event_type"]
            )
        ],
        axis=1
    )

future["rolling_mean_3"] = future[
    ["lag_1", "lag_2", "lag_3"]
].mean(axis=1)

future["month_sin"] = np.sin(
    2 * np.pi * next_month.month / 12
)

future["month_cos"] = np.cos(
    2 * np.pi * next_month.month / 12
)

for col in count_features:
    future[col] = np.log1p(future[col])

future["predicted_count"] = final_model.predict(
    future[features]
)

future["predicted_regional_total"] = future.groupby(
    ["month", "region"]
)["predicted_count"].transform("sum")

future["predicted_share"] = (
    future["predicted_count"]
    / future["predicted_regional_total"]
)

# Prepare dashboard output
output = future[[
    "month", "region", "event_type",
    "predicted_count",
    "predicted_regional_total",
    "predicted_share"
]].copy()

# Verify forecast output
assert len(output) == len(regions) * len(event_types)
assert np.isfinite(output["predicted_count"]).all()
assert (output["predicted_count"] >= 0).all()
assert np.allclose(
    output.groupby("region")["predicted_share"].sum(), 1
)

output.to_parquet("final_forecasts.parquet", index=False)

print("\nFINAL FORECAST")
print("Forecast month:", next_month)
print("Forecast rows:", len(output))
print(output.head(12).to_string(index=False))
print("\nFinal forecasts saved successfully.")
