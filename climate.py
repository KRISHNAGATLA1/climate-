from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# ---------------- FILE SETTINGS ----------------
INPUT_FILE = "climate2.csv"       # Can also be an .xlsx file
OUTPUT_FILE = "crop_monitoring_results.xlsx"
EXCEL_SHEET_NAME = 0                 # First sheet when input is .xlsx

INPUT_COLUMNS = [
    "temperature",
    "humidity",
    "soil_moisture",
    "light",
]

TARGET_COLUMNS = [
    "target_temperature",
    "target_humidity",
    "target_soil_moisture",
    "target_light",
]

# Tolerance bands prevent recommendations from changing due to tiny fluctuations.
TEMP_TOLERANCE = 0.5       # °C
HUMIDITY_TOLERANCE = 2.0   # percentage points
SOIL_TOLERANCE = 2.0       # percentage points
LIGHT_TOLERANCE = 300      # lux


# ---------------- LOAD DATA ----------------
def load_sensor_data(file_name):
    path = Path(file_name)

    if not path.exists():
        raise FileNotFoundError(
            f"Cannot find {file_name}. Put it in the same folder as this Python file."
        )

    if path.suffix.lower() == ".csv":
        data = pd.read_csv(path)
    elif path.suffix.lower() in [".xlsx", ".xls"]:
        data = pd.read_excel(path, sheet_name=EXCEL_SHEET_NAME)
    else:
        raise ValueError("Input file must be CSV or Excel (.xlsx/.xls).")

    # Remove empty unnamed columns, such as the blank column in the supplied CSV.
    data = data.loc[:, ~data.columns.astype(str).str.startswith("Unnamed")]

    required_columns = INPUT_COLUMNS + TARGET_COLUMNS
    missing = [col for col in required_columns if col not in data.columns]

    if missing:
        raise ValueError(f"Missing required columns in input file: {missing}")

    # Keep original time column if available.
    if "time" not in data.columns:
        data.insert(0, "time", range(1, len(data) + 1))

    # Convert model columns to numeric and remove rows with missing values.
    data[required_columns] = data[required_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    data = data.dropna(subset=required_columns).reset_index(drop=True)

    if len(data) < 10:
        raise ValueError("At least 10 complete labelled rows are recommended.")

    return data


# ---------------- TRAIN RANDOM FOREST MODEL ----------------
def train_random_forest(data):
    X = data[INPUT_COLUMNS]
    y = data[TARGET_COLUMNS]

    # Evaluate on held-out rows to estimate generalization.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    evaluation_model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        min_samples_leaf=2
    )
    evaluation_model.fit(X_train, y_train)

    test_predictions = evaluation_model.predict(X_test)
    mae = mean_absolute_error(y_test, test_predictions)
    print(f"Validation Mean Absolute Error: {mae:.3f}")

    # Refit the final model using all available labelled rows.
    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        min_samples_leaf=2
    )
    model.fit(X, y)

    print(f"Random Forest trained using {len(data)} rows.")
    return model, mae


# ---------------- GENERATE ACTUATOR RECOMMENDATIONS ----------------
def get_recommendations(actual, target):
    # This is a software recommendation only. It does not switch real hardware.
    if actual["temperature"] < target["target_temperature"] - TEMP_TOLERANCE:
        heater = "ON"
    else:
        heater = "OFF"

    if actual["humidity"] < target["target_humidity"] - HUMIDITY_TOLERANCE:
        mist_pump = "ON"
    else:
        mist_pump = "OFF"

    if actual["soil_moisture"] < target["target_soil_moisture"] - SOIL_TOLERANCE:
        water_pump = "ON"
    else:
        water_pump = "OFF"

    # Corrected interpretation: low light -> grow light ON; high light -> OFF.
    if actual["light"] < target["target_light"] - LIGHT_TOLERANCE:
        grow_light = "ON"
    else:
        grow_light = "OFF"

    recommendations = {
        "heater_recommendation": heater,
        "mist_pump_recommendation": mist_pump,
        "water_pump_recommendation": water_pump,
        "grow_light_recommendation": grow_light,
    }

    return recommendations


# ---------------- PROCESS ALL EXCEL/CSV ROWS ----------------
def main():
    data = load_sensor_data(INPUT_FILE)
    model, validation_mae = train_random_forest(data)

    # Predict target values for every sensor row in the input file.
    predicted_values = model.predict(data[INPUT_COLUMNS])

    results = data[["time"] + INPUT_COLUMNS].copy()

    # Keep the target labels supplied in the original file for comparison.
    for target_col in TARGET_COLUMNS:
        results[f"provided_{target_col}"] = data[target_col].values

    # Store Random Forest predicted targets separately.
    predicted_target_names = [
        "predicted_target_temperature",
        "predicted_target_humidity",
        "predicted_target_soil_moisture",
        "predicted_target_light",
    ]

    predicted_targets_df = pd.DataFrame(
        predicted_values,
        columns=predicted_target_names
    )
    results = pd.concat(
        [results.reset_index(drop=True), predicted_targets_df],
        axis=1
    )

    # Generate recommendations using the predicted targets.
    recommendation_rows = []
    for row_index in range(len(data)):
        actual = data.loc[row_index, INPUT_COLUMNS].to_dict()

        target = {
            "target_temperature": predicted_values[row_index][0],
            "target_humidity": predicted_values[row_index][1],
            "target_soil_moisture": predicted_values[row_index][2],
            "target_light": predicted_values[row_index][3],
        }

        recommendation_rows.append(get_recommendations(actual, target))

    recommendations_df = pd.DataFrame(recommendation_rows)
    results = pd.concat(
        [results.reset_index(drop=True), recommendations_df],
        axis=1
    )

    # Save results and model evaluation information in an Excel workbook.
    summary = pd.DataFrame({
        "Metric": [
            "Input file",
            "Number of processed readings",
            "Reading interval",
            "Model",
            "Validation MAE (average across target columns)",
            "Hardware connection",
        ],
        "Value": [
            INPUT_FILE,
            len(data),
            "5 minutes (based on the supplied time column)",
            "RandomForestRegressor",
            round(float(validation_mae), 4),
            "None - recommendations only",
        ]
    })

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        results.to_excel(writer, sheet_name="Monitoring_Results", index=False)
        summary.to_excel(writer, sheet_name="Model_Summary", index=False)

    print("\nCrop monitoring completed.")
    print(f"Processed readings: {len(results)}")
    print(f"Excel results saved to: {OUTPUT_FILE}")
    print("\nFirst five recommendations:")
    display_columns = [
        "time",
        "temperature",
        "predicted_target_temperature",
        "heater_recommendation",
        "humidity",
        "predicted_target_humidity",
        "mist_pump_recommendation",
        "soil_moisture",
        "predicted_target_soil_moisture",
        "water_pump_recommendation",
        "light",
        "predicted_target_light",
        "grow_light_recommendation",
    ]
    print(results[display_columns].head().to_string(index=False))


if __name__ == "__main__":
    main()
