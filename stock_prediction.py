import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("stock_data.csv")

# Show columns
print("Columns:")
print(df.columns)

# Convert date column
df['date'] = pd.to_datetime(df['date'])

# Convert last_value to numeric
df['last_value'] = pd.to_numeric(df['last_value'], errors='coerce')

# Remove missing values
df = df.dropna(subset=['last_value'])

# Create numeric day feature
df['Days'] = (df['date'] - df['date'].min()).dt.days

# Features and target
X = df[['Days']]
y = df['last_value']

# Train model
model = LinearRegression()
model.fit(X, y)

# Predictions on existing data
predictions = model.predict(X)

# Accuracy
score = r2_score(y, predictions)
print("\nModel Accuracy:", score)

# Predict next 30 days
future_days = pd.DataFrame({
    'Days': range(df['Days'].max() + 1,
                  df['Days'].max() + 31)
})

future_predictions = model.predict(future_days)

print("\nNext 30 Days Predicted Prices:")
for i, price in enumerate(future_predictions, start=1):
    print(f"Day {i}: {price:.2f}")

# Plot graph
plt.figure(figsize=(10, 5))
plt.scatter(X, y, label="Actual Prices")
plt.plot(X, predictions, label="Prediction Line")

plt.xlabel("Days")
plt.ylabel("Stock Price")
plt.title("Stock Price Prediction Using Historical Data")
plt.legend()

plt.show()