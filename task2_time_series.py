# Level 2 - Task 2: Time Series Analysis (NO statsmodels)
# Intern: Numaya Kurangi

import pandas as pd
import matplotlib.pyplot as plt
import os

# Ensure outputs folder exists
if not os.path.exists("outputs"):
    os.makedirs("outputs")

# Load dataset
df = pd.read_csv("datasets/stock_prices.csv")

print("Original Data:")
print(df.head())

# Convert date column
df['date'] = pd.to_datetime(df['date'], errors='coerce')

# Remove invalid dates
df = df.dropna(subset=['date'])

# Sort by date
df = df.sort_values('date')

# Plot closing price
plt.figure(figsize=(10,5))
plt.plot(df['date'], df['close'], label='Close Price')
plt.title("Stock Price Trend")
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig("outputs/stock_trend.png")
plt.show()

# ✅ Moving Average (Trend analysis)
df['moving_avg'] = df['close'].rolling(window=7).mean()

plt.figure(figsize=(10,5))
plt.plot(df['date'], df['close'], label='Original')
plt.plot(df['date'], df['moving_avg'], label='7-Day Moving Avg', linewidth=3)
plt.title("Stock Price with Moving Average")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/moving_average.png")
plt.show()

print("✅ Time Series Analysis Completed (Trend + Moving Average)")