import pandas as pd
from stock_prediction import predict_next_trading_day

# Load historical AAPL data
data = pd.read_csv(
    "data/raw/sp500_stocks.csv",
    usecols=["date", "close", "volume", "symbol"]
)

data = data[data["symbol"] == "AAPL"].copy()

# Generate next trading day prediction
result = predict_next_trading_day(data)

print("\n===== AAPL NEXT TRADING DAY ML PREDICTION =====")
print(f"Latest Closing Price: ${result['latest_close']:.2f}")
print(f"Predicted Closing Price: ${result['predicted_close']:.2f}")
print(f"Predicted Return: {result['predicted_return']:.2f}%")
print(f"Predicted Direction: {result['predicted_direction']}")