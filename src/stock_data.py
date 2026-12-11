
from pathlib import Path

import pandas as pd


# ==================================================
# FILE PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

STOCK_DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "sp500_stocks.csv"
)

COMPANY_DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "sp500_companies.csv"
)


# ==================================================
# LOAD HISTORICAL STOCK DATA
# ==================================================

def load_stock_data():
    """Load historical prices for all available stocks."""

    if not STOCK_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Stock dataset not found: {STOCK_DATA_PATH}"
        )

    df = pd.read_csv(
        STOCK_DATA_PATH,
        usecols=[
            "date",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "symbol",
        ],
        parse_dates=["date"],
        dtype={"symbol": "string"},
    )

    df["symbol"] = df["symbol"].str.strip().str.upper()

    numeric_columns = [
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df = df.dropna(
        subset=["date", "symbol", "close"]
    )

    return df.sort_values(
        ["symbol", "date"]
    ).reset_index(drop=True)


# ==================================================
# LOAD COMPANY INFORMATION
# ==================================================

def load_company_data():
    """Load company names, tickers, and sector information."""

    if not COMPANY_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Company dataset not found: {COMPANY_DATA_PATH}"
        )

    companies = pd.read_csv(
        COMPANY_DATA_PATH,
        dtype={"symbol": "string"},
    )

    companies["symbol"] = (
        companies["symbol"].str.strip().str.upper()
    )

    companies["company"] = (
        companies["company"].fillna("").str.strip()
    )

    companies["sector"] = (
        companies["sector"].fillna("Unknown").str.strip()
    )

    return companies.dropna(
        subset=["symbol"]
    ).drop_duplicates(
        subset=["symbol"]
    ).reset_index(drop=True)


# ==================================================
# SEARCH COMPANIES
# ==================================================

def search_companies(companies, query):
    """
    Search using a company name or ticker symbol.

    Examples:
        Apple
        AAPL
        Microsoft
    """

    query = query.strip().casefold()

    if not query:
        return companies.iloc[0:0].copy()

    company_matches = companies["company"].str.casefold().str.contains(
        query,
        regex=False,
        na=False,
    )

    symbol_matches = companies["symbol"].str.casefold().str.contains(
        query,
        regex=False,
        na=False,
    )

    results = companies.loc[
        company_matches | symbol_matches
    ]

    return results.sort_values("company").reset_index(drop=True)


# ==================================================
# GET HISTORICAL DATA FOR A SELECTED STOCK
# ==================================================

def get_stock_history(stock_data, symbol):
    """Return price history and technical features for one ticker."""

    symbol = symbol.strip().upper()

    history = stock_data.loc[
        stock_data["symbol"] == symbol
    ].copy()

    if history.empty:
        raise ValueError(
            f"No historical price data found for {symbol}."
        )

    history = history.sort_values("date")

    history["daily_return"] = (
        history["close"].pct_change() * 100
    )

    history["moving_average_20"] = (
        history["close"].rolling(window=20).mean()
    )

    return history.reset_index(drop=True)


# ==================================================
# GET COMPANY DETAILS
# ==================================================

def get_company_details(companies, symbol):
    """Return the company information for a ticker."""

    symbol = symbol.strip().upper()

    result = companies.loc[
        companies["symbol"] == symbol
    ]

    if result.empty:
        return None

    return result.iloc[0].to_dict()

