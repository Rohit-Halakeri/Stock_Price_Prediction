import numpy as np
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Function to create the LSTM model
def create_lstm_model(input_shape):
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=True, input_shape=input_shape))
    model.add(LSTM(units=50))
    model.add(Dense(units=1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

# Load stock data (e.g., Apple stock)
data = yf.download('AAPL', start='2010-01-01', end='2022-01-01')
close_prices = data['Close'].values.reshape(-1, 1)

# Scale data to the range [0, 1]
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(close_prices)

# Prepare data for LSTM (using 60 previous days to predict next day's price)
X, y = [], []
for i in range(60, len(scaled_data)):
    X.append(scaled_data[i-60:i, 0])  # 60 days of data as the input sequence
    y.append(scaled_data[i, 0])      # The next day's price as the output

X = np.array(X)
y = np.array(y)

# Reshape X to fit the LSTM input shape (samples, time steps, features)
X = np.reshape(X, (X.shape[0], X.shape[1], 1))

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create the LSTM model
model = create_lstm_model((X_train.shape[1], 1))

# Train the model
model.fit(X_train, y_train, epochs=5, batch_size=32)

# Make predictions on the test data
predictions = model.predict(X_test)

# Inverse scale predictions to get the original values
predictions_rescaled = scaler.inverse_transform(predictions)
y_test_rescaled = scaler.inverse_transform(y_test.reshape(-1, 1))

# Plot real vs predicted prices
plt.plot(y_test_rescaled, color='blue', label='Real Stock Price')
plt.plot(predictions_rescaled, color='red', label='Predicted Stock Price')
plt.title('Stock Price Prediction')
plt.xlabel('Time')
plt.ylabel('Stock Price')
plt.legend()
plt.show()
