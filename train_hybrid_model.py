import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import joblib

# Load Data
df = pd.read_csv(r"C:\Users\devar\Downloads\new_stock\nifty50_historical_cleaned.csv")
df = df.sort_values("Date")

# Use only 'Close' prices for LSTM
close_data = df[['Close']].values
scaler_lstm = MinMaxScaler()
close_scaled = scaler_lstm.fit_transform(close_data)

# Prepare LSTM data
X_lstm, y_lstm = [], []
for i in range(60, len(close_scaled)-1):
    X_lstm.append(close_scaled[i-60:i])
    y_lstm.append(close_scaled[i+1])
X_lstm, y_lstm = np.array(X_lstm), np.array(y_lstm)

# Build LSTM Model
model_lstm = Sequential([
    LSTM(units=50, return_sequences=True, input_shape=(X_lstm.shape[1], 1)),
    LSTM(units=50),
    Dense(1)
])
model_lstm.compile(optimizer='adam', loss='mse')
model_lstm.fit(X_lstm, y_lstm, epochs=10, batch_size=32)

# Save LSTM model and scaler
model_lstm.save("model_lstm.h5")
joblib.dump(scaler_lstm, "scaler_lstm.pkl")

# Prepare features for XGBoost
df['Prev_Close'] = df['Close'].shift(1)
df['MA_5'] = df['Close'].rolling(window=5).mean()
df['MA_10'] = df['Close'].rolling(window=10).mean()
df = df.dropna()

features = ['Open', 'High', 'Low', 'Prev_Close', 'MA_5', 'MA_10']
X_xgb = df[features]
y_xgb = df['Close'].shift(-1).dropna()
X_xgb = X_xgb.iloc[:-1]

model_xgb = xgb.XGBRegressor()
model_xgb.fit(X_xgb, y_xgb)

model_xgb.save_model("model_xgb.json")
