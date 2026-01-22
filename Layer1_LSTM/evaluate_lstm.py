# Layer1_LSTM/evaluate_lstm.py

import numpy as np

def lstm_predict(model, scaler, stock_data, training_data_len, lookback_window):
    scaled_data = scaler.transform(stock_data)

    test_data = scaled_data[training_data_len - lookback_window:]
    x_test = []
    for i in range(lookback_window, len(test_data)):
        x_test.append(test_data[i-lookback_window:i, 0])

    if len(x_test) == 0:
        return None, None

    x_test = np.array(x_test).reshape(-1, lookback_window, 1)
    y_test = stock_data[training_data_len:, 0]

    predictions = model.predict(x_test)
    predictions = scaler.inverse_transform(predictions)

    return predictions.flatten(), y_test.flatten()
