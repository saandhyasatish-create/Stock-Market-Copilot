
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score

def prepare_stock_features(df):
    """
    Prepare historical stock data for machine learning.

    Creates features for:
    1. Next-day closing price prediction.
    2. Next-day UP/DOWN prediction.
    """

    # Work on a copy so the original data is not changed
    data = df.copy()

    # Sort stock data by date
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values("date").reset_index(drop=True)

    # Previous closing prices
    data["previous_close"] = data["close"].shift(1)
    data["close_2_days_ago"] = data["close"].shift(2)
    data["close_3_days_ago"] = data["close"].shift(3)

    # Moving averages
    data["moving_average_5"] = data["close"].shift(1).rolling(5).mean()
    data["moving_average_20"] = data["close"].shift(1).rolling(20).mean()

    # Previous trading volume
    data["previous_volume"] = data["volume"].shift(1)

    # Previous day's price change
    data["previous_return"] = data["close"].pct_change().shift(1)
    # Additional momentum and volatility features
    data["daily_return"] = data["close"].pct_change().shift(1)

    data["momentum_5"] = (
        data["close"].pct_change(5).shift(1)
    )

    data["volatility_5"] = (
        data["close"].pct_change().shift(1).rolling(5).std()
    )

    # Target 1: Next trading day's closing price
    data["target_next_close"] = data["close"].shift(-1)

    data["target_next_return"] = (
        data["target_next_close"] / data["close"]
    ) - 1

    # Target 2: Next trading day's direction
    data["target_direction"] = (
        data["target_next_close"] > data["close"]
    ).astype(int)

    # Remove rows with missing feature values
    data = data.dropna().reset_index(drop=True)

    return data


def train_stock_models(data):
    """
    Train regression and classification models
    using historical stock data.
    """

    # Select the input features
    features = [
        "previous_close",
        "close_2_days_ago",
        "close_3_days_ago",
        "moving_average_5",
        "moving_average_20",
        "previous_volume",
        "previous_return",
        "daily_return",
        "momentum_5",
        "volatility_5"
    ]

    X = data[features]

    # Prediction targets
    y_price = data["target_next_return"]
    y_direction = data["target_direction"]

    # Chronological 80/20 split (no random shuffling)
    split_index = int(len(data) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_price_train = y_price.iloc[:split_index]
    y_price_test = y_price.iloc[split_index:]

    y_direction_train = y_direction.iloc[:split_index]
    y_direction_test = y_direction.iloc[split_index:]

    # Model 1: Closing price prediction
    price_model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    price_model.fit(X_train, y_price_train)

    predicted_returns = price_model.predict(X_test)

    current_prices = data.loc[X_test.index, "close"]

    price_predictions = current_prices * (1 + predicted_returns)

    # Model 2: UP/DOWN prediction
    direction_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    direction_model.fit(X_train, y_direction_train)

    direction_predictions = direction_model.predict(X_test)

    # Evaluate both models
    actual_prices = data.loc[X_test.index, "target_next_close"]
    price_mae = mean_absolute_error(
        actual_prices, price_predictions
    )

    price_rmse = mean_squared_error(
        actual_prices, price_predictions
    ) ** 0.5

    direction_accuracy = accuracy_score(
        y_direction_test, direction_predictions
    )

    return {
        "price_model": price_model,
        "direction_model": direction_model,
        "features": features,
        "price_mae": price_mae,
        "price_rmse": price_rmse,
        "direction_accuracy": direction_accuracy
    }
def prepare_latest_prediction_features(df):
    """
    Prepare the latest available stock data for next-day prediction.
    """

    data = df.copy()

    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values("date").reset_index(drop=True)

    # Create the same features used during model training
    data["previous_close"] = data["close"].shift(1)
    data["close_2_days_ago"] = data["close"].shift(2)
    data["close_3_days_ago"] = data["close"].shift(3)

    data["moving_average_5"] = data["close"].shift(1).rolling(5).mean()
    data["moving_average_20"] = data["close"].shift(1).rolling(20).mean()

    data["previous_volume"] = data["volume"].shift(1)
    data["previous_return"] = data["close"].pct_change().shift(1)
    data["daily_return"] = data["close"].pct_change().shift(1)

    data["momentum_5"] = data["close"].pct_change(5).shift(1)

    data["volatility_5"] = (
        data["close"].pct_change().shift(1).rolling(5).std()
    )

    features = [
        "previous_close",
        "close_2_days_ago",
        "close_3_days_ago",
        "moving_average_5",
        "moving_average_20",
        "previous_volume",
        "previous_return",
        "daily_return",
        "momentum_5",
        "volatility_5"
    ]

    latest_features = data[features].iloc[[-1]]

    if latest_features.isnull().any().any():
        raise ValueError("Not enough historical data to make a prediction.")

    return latest_features, data["close"].iloc[-1]
def predict_next_trading_day(df):
    """
    Train Random Forest models on available historical data
    and predict the next trading day's closing price and direction.
    """

    # Prepare training data
    training_data = prepare_stock_features(df)

    features = [
        "previous_close",
        "close_2_days_ago",
        "close_3_days_ago",
        "moving_average_5",
        "moving_average_20",
        "previous_volume",
        "previous_return",
        "daily_return",
        "momentum_5",
        "volatility_5"
    ]

    X = training_data[features]

    y_price = training_data["target_next_return"]
    y_direction = training_data["target_direction"]

    # Train models using all available historical training records
    price_model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    direction_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    price_model.fit(X, y_price)
    direction_model.fit(X, y_direction)

    # Prepare the latest data for future prediction
    latest_features, latest_close = prepare_latest_prediction_features(df)

    # Generate predictions
    predicted_return = price_model.predict(latest_features)[0]

    predicted_close = latest_close * (1 + predicted_return)

    predicted_direction = direction_model.predict(latest_features)[0]

    return {
        "latest_close": latest_close,
        "predicted_close": predicted_close,
        "predicted_return": predicted_return * 100,
        "predicted_direction": "UP" if predicted_direction == 1 else "DOWN"
    }