import streamlit as st
import matplotlib.pyplot as plt
from datetime import date
from lstm_model import create_lstm_model
from utils import fetch_data, preprocess_data
from sklearn.metrics import mean_squared_error
import numpy as np

st.title("📈 Stock Price Prediction using LSTM")
ticker = st.text_input("Enter Stock Ticker", "AAPL")

start_date = st.date_input("Start Date", date(2015, 1, 1))
end_date = st.date_input("End Date", date.today())

if st.button("Train and Predict"):
    df = fetch_data(ticker, start_date, end_date)
    st.line_chart(df)

    X, y, scaler = preprocess_data(df)
    model = create_lstm_model((X.shape[1], 1))
    model.fit(X, y, epochs=5, batch_size=32, verbose=0)

    preds = model.predict(X)
    preds_rescaled = scaler.inverse_transform(preds)
    real = scaler.inverse_transform(y.reshape(-1, 1))

    st.subheader("📊 Real vs Predicted")
    fig, ax = plt.subplots()
    ax.plot(real, label="Real")
    ax.plot(preds_rescaled, label="Predicted")
    ax.legend()
    st.pyplot(fig)

    mse = mean_squared_error(real, preds_rescaled)
    st.write(f"Mean Squared Error: **{mse:.4f}**")
