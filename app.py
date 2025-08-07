import streamlit as st
import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
from tensorflow.keras.models import load_model

# Load models and scalers
lstm_model = load_model("model_lstm.h5")
xgb_model = xgb.XGBRegressor()
xgb_model.load_model("model_xgb.json")
scaler_lstm = joblib.load("scaler_lstm.pkl")

# Load data
df = pd.read_csv(r"C:\Users\devar\Downloads\new_stock\nifty50_historical_cleaned.csv")

st.title("📈 Hybrid LSTM + XGBoost Stock Price Predictor")

# Display last rows
st.subheader("📊 Last Available Data")
st.write(df.tail())

# Prepare LSTM input
last_60 = df[['Close']].values[-60:]
scaled_60 = scaler_lstm.transform(last_60)
X_input_lstm = scaled_60.reshape(1, 60, 1)
lstm_pred = scaler_lstm.inverse_transform(lstm_model.predict(X_input_lstm))[0][0]

# Prepare XGBoost input
df['Prev_Close'] = df['Close'].shift(1)
df['MA_5'] = df['Close'].rolling(window=5).mean()
df['MA_10'] = df['Close'].rolling(window=10).mean()
df = df.dropna()

xgb_input = df[['Open', 'High', 'Low', 'Prev_Close', 'MA_5', 'MA_10']].iloc[-1:]
xgb_pred = xgb_model.predict(xgb_input)[0]

# Ensemble Prediction
final_pred = (lstm_pred + xgb_pred) / 2

st.subheader("📌 Predictions")
st.write(f"📉 LSTM Prediction: `{lstm_pred:.2f}`")
st.write(f"📊 XGBoost Prediction: `{xgb_pred:.2f}`")
st.success(f"📈 Final Hybrid Prediction (Next Close): `{final_pred:.2f}`")
