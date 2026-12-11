import pandas as pd


def analyze_stock(history):
    """
    Calculate historical price statistics for a selected stock.
    """

    if history.empty:
        raise ValueError("No stock history is available.")

    history = history.sort_values("date").copy()
    history = history.dropna(subset=["close"])

    if history.empty:
        raise ValueError("No valid closing prices are available.")

    first_price = float(history["close"].iloc[0])
    latest_price = float(history["close"].iloc[-1])

    previous_price = (
        float(history["close"].iloc[-2])
        if len(history) >= 2
        else None
    )

    price_change = latest_price - first_price

    total_return = (
        (latest_price - first_price) / first_price * 100
        if first_price != 0
        else None
    )

    daily_change = (
        latest_price - previous_price
        if previous_price is not None
        else None
    )

    daily_change_percentage = (
        (daily_change / previous_price) * 100
        if previous_price is not None and previous_price != 0
        else None
    )

    daily_returns = history["close"].pct_change().dropna()

    volatility = (
        float(daily_returns.std() * 100)
        if len(daily_returns) > 1
        else None
    )

    return {
        "starting_price": first_price,
        "latest_price": latest_price,
        "price_change": float(price_change),
        "total_return_percentage": (
            float(total_return) if total_return is not None else None
        ),
        "highest_price": float(history["high"].max()),
        "lowest_price": float(history["low"].min()),
        "average_closing_price": float(history["close"].mean()),
        "average_volume": float(history["volume"].mean()),
        "daily_change": daily_change,
        "daily_change_percentage": daily_change_percentage,
        "daily_volatility_percentage": volatility,
        "moving_average_20": float(history["close"].tail(20).mean()),
        "first_date": str(history["date"].iloc[0].date()),
        "latest_date": str(history["date"].iloc[-1].date()),
        "total_trading_days": len(history),
    }