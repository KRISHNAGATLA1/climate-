
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# 1. FILE SETTINGS
# ==========================================

INPUT_FILE = "climate2.csv"

OUTPUT_FILE = "crop_monitoring_results.csv"

METRICS_FILE = "sensor_evaluation_metrics.csv"

ACCURACY_TOLERANCE = 5  # ±5%


# ==========================================
# 2. READ INPUT CSV
# ==========================================

df = pd.read_csv(INPUT_FILE)

df.columns = df.columns.str.strip()

# Remove unnecessary empty columns
df = df.loc[
    :,
    ~df.columns.str.contains("^Unnamed")
]

# Required columns
required_columns = [
    "time",
    "temperature",
    "humidity",
    "soil_moisture",
    "light",
    "target_temperature",
    "target_humidity",
    "target_soil_moisture",
    "target_light"
]

# Check required columns
missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

# Remove rows with missing values
df = df.dropna(
    subset=required_columns
).copy()

df.reset_index(drop=True, inplace=True)

if len(df) < 5:
    raise ValueError("Insufficient sensor readings.")

print("Total Input Readings:", len(df))


# ==========================================
# 3. SENSOR AND TARGET COLUMNS
# ==========================================

sensor_columns = [
    "temperature",
    "humidity",
    "soil_moisture",
    "light"
]

target_columns = [
    "target_temperature",
    "target_humidity",
    "target_soil_moisture",
    "target_light"
]

sensor_names = [
    "Temperature",
    "Humidity",
    "Soil Moisture",
    "Light Intensity"
]


# ==========================================
# 4. TIME PROCESSING
# ==========================================

time_values = pd.to_datetime(
    df["time"].astype(str).str.strip().str.replace(
        " ", "", regex=False
    ),
    format="%I:%M%p",
    errors="coerce"
)

if time_values.isna().any():
    raise ValueError(
        "Invalid time format. Use values like 6:00 AM."
    )

minutes = (
    time_values.dt.hour * 60
    + time_values.dt.minute
)

# Cyclic time features
df["time_sin"] = np.sin(
    2 * np.pi * minutes / 1440
)

df["time_cos"] = np.cos(
    2 * np.pi * minutes / 1440
)


# ==========================================
# 5. PREPARE INPUT AND TARGET DATA
# ==========================================

feature_columns = sensor_columns + [
    "time_sin",
    "time_cos"
]

X = df[feature_columns]

Y = df[target_columns]


# ==========================================
# 6. TRAIN AND TEST SPLIT
# ==========================================

split_index = int(len(df) * 0.80)

if split_index < 2 or split_index >= len(df):
    raise ValueError(
        "Not enough records for training and testing."
    )

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

Y_train = Y.iloc[:split_index]
Y_test = Y.iloc[split_index:]

print("\nTraining Readings:", len(X_train))
print("Testing Readings:", len(X_test))


# ==========================================
# 7. RANDOM FOREST REGRESSION
# ==========================================

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, Y_train)

print("\nRandom Forest Model Training Completed")


# ==========================================
# 8. EVALUATION METRICS
# ==========================================

# Evaluate only on unseen test readings
test_predictions = model.predict(X_test)

test_predicted_df = pd.DataFrame(
    test_predictions,
    columns=target_columns,
    index=Y_test.index
)

evaluation_results = []

for i, sensor in enumerate(sensor_names):

    actual = Y_test.iloc[:, i].values

    predicted = test_predicted_df.iloc[:, i].values

    # Mean Absolute Error
    mae = mean_absolute_error(
        actual, predicted
    )

    # Mean Squared Error
    mse = mean_squared_error(
        actual, predicted
    )

    # Root Mean Squared Error
    rmse = np.sqrt(mse)

    # R2 Score
    r2 = r2_score(
        actual, predicted
    )

    # Percentage Error
    percentage_error = (
        np.abs(actual - predicted)
        / np.maximum(np.abs(actual), 1e-8)
    ) * 100

    # Prediction Accuracy
    accuracy = np.mean(
        percentage_error <= ACCURACY_TOLERANCE
    ) * 100

    # Mean Absolute Percentage Error
    mape = np.mean(percentage_error)

    evaluation_results.append({
        "Sensor": sensor,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2,
        "MAPE (%)": mape,
        "Accuracy (%)": accuracy
    })


# ==========================================
# 9. OVERALL EVALUATION
# ==========================================

all_actual = Y_test.values

all_predicted = test_predicted_df.values

overall_percentage_error = (
    np.abs(all_actual - all_predicted)
    / np.maximum(np.abs(all_actual), 1e-8)
) * 100

overall_accuracy = np.mean(
    overall_percentage_error <= ACCURACY_TOLERANCE
) * 100

evaluation_results.append({
    "Sensor": "Overall",
    "MAE": np.nan,
    "MSE": np.nan,
    "RMSE": np.nan,
    "R2 Score": np.nan,
    "MAPE (%)": np.mean(overall_percentage_error),
    "Accuracy (%)": overall_accuracy
})

metrics_df = pd.DataFrame(
    evaluation_results
)


# ==========================================
# 10. PREDICT ALL SENSOR READINGS
# ==========================================

all_predictions = model.predict(X)

all_predicted_df = pd.DataFrame(
    all_predictions,
    columns=target_columns,
    index=df.index
)

# Create output CSV
results = pd.DataFrame({
    "time": df["time"].values
})


# ==========================================
# 11. TIME-WISE SENSOR EVALUATION
# ==========================================

accuracy_columns = []

for i, sensor in enumerate(sensor_names):

    actual = Y.iloc[:, i].values

    predicted = all_predicted_df.iloc[:, i].values

    # Absolute Error
    absolute_error = np.abs(
        actual - predicted
    )

    # Percentage Error
    percentage_error = (
        absolute_error
        / np.maximum(np.abs(actual), 1e-8)
    ) * 100

    # Accuracy within ±5%
    accuracy = np.where(
        percentage_error <= ACCURACY_TOLERANCE,
        100,
        0
    )

    results[f"actual_{sensor}"] = actual

    results[f"predicted_{sensor}"] = predicted

    results[f"{sensor}_absolute_error"] = absolute_error

    results[f"{sensor}_error_percentage"] = percentage_error

    results[f"{sensor}_accuracy"] = accuracy

    accuracy_columns.append(
        f"{sensor}_accuracy"
    )


# Overall accuracy for each timestamp
results["overall_time_accuracy"] = (
    results[accuracy_columns].mean(axis=1)
)


# ==========================================
# 12. ADD CURRENT SENSOR AND TARGET VALUES
# ==========================================

for sensor in sensor_columns:

    results[sensor] = df[sensor].values

for target in target_columns:

    results["provided_" + target] = Y[target].values


# ==========================================
# 13. EQUIPMENT RECOMMENDATIONS
# ==========================================

results["heater_recommendation"] = np.where(
    df["temperature"].values
    < all_predicted_df["target_temperature"].values,
    "ON", "OFF"
)

results["mist_pump_recommendation"] = np.where(
    df["humidity"].values
    < all_predicted_df["target_humidity"].values,
    "ON", "OFF"
)

results["water_pump_recommendation"] = np.where(
    df["soil_moisture"].values
    < all_predicted_df["target_soil_moisture"].values,
    "ON", "OFF"
)

results["grow_light_recommendation"] = np.where(
    df["light"].values
    < all_predicted_df["target_light"].values,
    "ON", "OFF"
)


# ==========================================
# 14. SAVE OUTPUT CSV FILES
# ==========================================

results.to_csv(
    OUTPUT_FILE,
    index=False
)

metrics_df.to_csv(
    METRICS_FILE,
    index=False
)


# ==========================================
# 15. DISPLAY FINAL RESULTS
# ==========================================

print("\n================================")
print("     SENSOR EVALUATION RESULTS")
print("================================")

print(
    metrics_df.to_string(index=False)
)

print("\n================================")
print("     TIME-WISE PREDICTIONS")
print("================================")

print(
    results.to_string(index=False)
)

print("\n================================")
print("         FINAL SUMMARY")
print("================================")

print("Total Input Readings:", len(df))

print("Total Predictions:", len(results))

print("Training Readings:", len(X_train))

print("Testing Readings:", len(X_test))

print(
    "Overall Test Accuracy:",
    round(overall_accuracy, 2), "%"
)

print("\nCSV Files Saved Successfully!")

print("Prediction File:", OUTPUT_FILE)

print("Evaluation File:", METRICS_FILE)

print("\nProgram Completed Successfully!")
