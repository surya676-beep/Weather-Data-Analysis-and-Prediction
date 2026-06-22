import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# Load Dataset
df = pd.read_csv("DailyDelhiClimateTrain.csv")

print(df.head())

# Convert date column
df["date"] = pd.to_datetime(df["date"])

# Check missing values
print(df.isnull().sum())

# Plot temperature trend
plt.figure(figsize=(12,5))
plt.plot(df["date"], df["meantemp"])
plt.title("Daily Mean Temperature")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.grid(True)
plt.show()

# Features
X = df[["humidity", "wind_speed", "meanpressure"]]
y = df["meantemp"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
pred = model.predict(X_test)

# Evaluation
print("MAE:", mean_absolute_error(y_test, pred))
print("R2 Score:", r2_score(y_test, pred))

# User Prediction
humidity = float(input("Humidity: "))
wind = float(input("Wind Speed: "))
pressure = float(input("Pressure: "))

result = model.predict([[humidity, wind, pressure]])

print(f"Predicted Temperature: {result[0]:.2f} °C")
