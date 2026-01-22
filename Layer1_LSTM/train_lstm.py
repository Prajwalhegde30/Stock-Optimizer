# Layer1_LSTM/train_lstm.py

import numpy as np
from sklearn.preprocessing import MinMaxScaler
from .lstm_model import build_lstm_model
from utils.config import LOOKBACK_WINDOW, TRAIN_SPLIT, LSTM_EPOCHS, LSTM_BATCH_SIZE

def train_lstm_model(stock_data):
    if len(stock_data) < 200:
        raise ValueError("Not enough data for LSTM.")

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(stock_data)

    training_data_len = int(np.ceil(len(stock_data) * TRAIN_SPLIT))
    train_data = scaled_data[:training_data_len]

    x_train, y_train = [], []
    for i in range(LOOKBACK_WINDOW, len(train_data)):
        x_train.append(train_data[i-LOOKBACK_WINDOW:i, 0])
        y_train.append(train_data[i, 0])

    x_train = np.array(x_train)
    y_train = np.array(y_train)
    x_train = x_train.reshape(x_train.shape[0], x_train.shape[1], 1)

    model = build_lstm_model((x_train.shape[1], 1))
    model.fit(x_train, y_train, batch_size=LSTM_BATCH_SIZE, epochs=LSTM_EPOCHS, verbose=0)

    return model, scaler, training_data_len
