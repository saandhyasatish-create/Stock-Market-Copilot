from pathlib import Path
import pandas as pd

from stock_prediction import prepare_stock_features, train_stock_models


# Find the main project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset location
STOCKS_PATH = PROJECT_ROOT / "data" / "raw" / "sp500_stocks.csv"

# Output location
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "ml_results.csv"


def main():

    print("Loading stock market dataset...")

    # Load only the columns required for ML
    stocks = pd.read_csv(
        STOCKS_PATH,
        usecols=["date", "close", "volume", "symbol"]
    )

    stocks["date"] = pd.to_datetime(stocks["date"])
    stocks["symbol"] = stocks["symbol"].str.upper()

    results = []

    symbols = stocks["symbol"].dropna().unique()

    print(f"Total companies found: {len(symbols)}")
    print("Starting ML training...\n")

    for count, symbol in enumerate(symbols, start=1):

        try:
            # Select one company's historical data
            company_data = stocks[
                stocks["symbol"] == symbol
            ].copy()

            company_data = company_data.sort_values("date")

            # Prepare ML features
            prepared_data = prepare_stock_features(company_data)

            if len(prepared_data) < 100:
                print(f"Skipping {symbol}: insufficient data")
                continue

            # Train and evaluate models
            model_results = train_stock_models(prepared_data)

            results.append({
                "symbol": symbol,
                "training_records": len(prepared_data),
                "price_mae": model_results["price_mae"],
                "price_rmse": model_results["price_rmse"],
                "direction_accuracy": model_results["direction_accuracy"]
            })

            print(
                f"{count}/{len(symbols)} - {symbol} completed"
            )

        except Exception as error:
            print(f"Could not train {symbol}: {error}")

    # Create output folder if it does not exist
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Save all results
    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\n========== ML TRAINING COMPLETED ==========")
    print(f"Companies successfully trained: {len(results_df)}")
    print(f"Results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()