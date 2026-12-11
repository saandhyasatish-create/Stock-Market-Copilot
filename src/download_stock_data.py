import yfinance as yf

ticker = "AAPL"

data = yf.download(
    ticker,
    start="2025-01-01",
    end="2026-01-01",
    auto_adjust=False
)

data.to_csv("data/raw/AAPL_2025.csv")

print("Apple stock data saved successfully!")