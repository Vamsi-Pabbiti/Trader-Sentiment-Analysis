import pandas as pd
import matplotlib.pyplot as plt

# ==============================
# 1. LOAD DATA
# ==============================

sentiment = pd.read_csv("D:\\Trader-Sentiment-Analysis\\data\\fear_greed_index.csv")
trades = pd.read_csv("D:\\Trader-Sentiment-Analysis\\data\\historical_data.csv")

print("Sentiment shape:", sentiment.shape)
print("Trades shape:", trades.shape)

# ==============================
# 2. DATA CLEANING
# ==============================

# Convert sentiment date
sentiment['date'] = pd.to_datetime(sentiment['date']).dt.date

# Convert trader timestamp (IMPORTANT → dayfirst=True)
trades['Timestamp IST'] = pd.to_datetime(
    trades['Timestamp IST'],
    dayfirst=True,
    errors='coerce'
)

# Create daily date
trades['date'] = trades['Timestamp IST'].dt.date

# ==============================
# 3. MERGE DATASETS (INNER JOIN)
# ==============================

data = pd.merge(trades, sentiment, on='date', how='inner')

print("\nMerged data preview:")
print(data.head())

print("\nMissing sentiment rows:", data['classification'].isnull().sum())

# ==============================
# 4. CREATE METRICS (ORDER FIXED)
# ==============================

# Create win column FIRST
data['win'] = data['Closed PnL'] > 0

# Daily trader-level metrics (REQUIRED)
daily = data.groupby(
    ['date', 'Account', 'classification']
).agg(
    daily_pnl=('Closed PnL', 'sum'),
    trades_count=('Closed PnL', 'count'),
    win_rate=('win', 'mean')
).reset_index()

print("\nDaily trader-level metrics preview:")
print(daily.head())

# ==============================
# 5. BASIC ANALYSIS
# ==============================

print("\nPnL by sentiment:")
print(data.groupby('classification')['Closed PnL'].mean())

print("\nWin rate by sentiment:")
print(data.groupby('classification')['win'].mean())

# ==============================
# 6. VISUALIZATIONS
# ==============================

# PnL boxplot
data.boxplot(column='Closed PnL', by='classification')
plt.title("PnL distribution by sentiment")
plt.suptitle("")
plt.show()

# Long vs Short
pd.crosstab(data['classification'], data['Side']).plot(kind='bar')
plt.title("Long vs Short by sentiment")
plt.show()

# Trade frequency
trades_per_day = data.groupby('date').size()
trades_per_day.plot()
plt.title("Trades per day")
plt.show()
