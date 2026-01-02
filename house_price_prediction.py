import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

import matplotlib.pyplot as plt

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "indian_house_prices_20k.csv")

df = pd.read_csv(CSV_PATH)


features = [
    "Area_sqft",
    "Bedrooms",
    "Bathrooms",
    "OverallQuality",
    "YearBuilt",
    "ParkingSpots",
    "Distance_to_City_Center_km"
]

X = df[features]
y = df["Price_INR"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("R² Score:", round(r2, 3))
print("RMSE:", round(rmse, 2))

errors = y_test - y_pred

plt.figure(figsize=(6, 6))
sc = plt.scatter(
    y_test,
    y_pred,
    c=errors,
    cmap="coolwarm",
    alpha=0.6
)

plt.colorbar(sc, label="Prediction Error (INR)")
plt.xlabel("Actual Prices (INR)")
plt.ylabel("Predicted Prices (INR)")
plt.title("Actual vs Predicted House Prices (Error Colored)")
plt.grid(True)
plt.show()

print("\n--- House Price Prediction (User Input) ---")

area = float(input("Enter area in sqft: "))
bedrooms = int(input("Enter number of bedrooms: "))
bathrooms = int(input("Enter number of bathrooms: "))
quality = int(input("Enter overall quality (1-10): "))
year_built = int(input("Enter year built: "))
parking = int(input("Enter parking spots: "))
distance = float(input("Enter distance to city center (km): "))

user_data = pd.DataFrame([[
    area,
    bedrooms,
    bathrooms,
    quality,
    year_built,
    parking,
    distance
]], columns=features)

predicted_price = model.predict(user_data)[0]

print("\nPredicted House Price: ₹{:,.2f}".format(predicted_price))
