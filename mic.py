import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# STEP 1: Load crop dataset
# STEP 1: Load crop dataset
data = pd.read_csv(
    "C:/Users/krishna/Desktop/micro/sensor.csv",
    header=2
)

# Remove empty columns
data = data.dropna(axis=1, how='all')

# Clean column names
data.columns = data.columns.str.strip().str.lower()

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)
print("Columns:", data.columns.tolist())
# STEP 2: Define sensor input parameters
features = [
    "temperature",
    "humidity",
    "soil_moisture",
    "light",
    "ph",
    "nitrogen",
    "phosphorus",
    "potassium"
]

# STEP 3: Define ideal target parameters
targets = [
    "target_temperature",
    "target_humidity",
    "target_soil_moisture",
    "target_light",
    "target_ph",
    "target_nitrogen",
    "target_phosphorus",
    "target_potassium"
]

X = data[features]
y = data[targets]
print("Input shape:", X.shape)
print("Output shape:", y.shape)
# STEP 4: Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# STEP 5: Create Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# STEP 6: Train the model
model.fit(X_train, y_train)

# STEP 7: Test model performance
predictions = model.predict(X_test)

error = mean_absolute_error(y_test, predictions)

print("Model Training Completed!")
print("Mean Absolute Error:", round(error, 2))

# STEP 8: Get live sensor readings
sensor_data = pd.DataFrame([{
    "temperature": 38,
    "humidity": 35,
    "soil_moisture": 20,
    "light": 5000,
    "ph": 5.0,
    "nitrogen": 30,
    "phosphorus": 20,
    "potassium": 25
}])

# STEP 9: Predict ideal parameters
predicted = model.predict(sensor_data)[0]

# STEP 10: Compare actual and predicted values
print("\nCROP MONITORING REPORT")

for actual, target, ideal in zip(
    features, targets, predicted
):
    current = sensor_data.iloc[0][actual]

    # Tolerance for avoiding unnecessary adjustments
    tolerance = max(abs(ideal) * 0.05, 0.5)

    print("\nParameter:", actual)
    print("Current Value:", round(current, 2))
    print("Predicted Target:", round(ideal, 2))

    if current < ideal - tolerance:
        print("Recommendation: INCREASE")

    
    elif current > ideal + tolerance:
        print("Recommendation: DECREASE")

    else:
        print("Recommendation: MAINTAIN")

print("\nCrop Prediction Completed!")
