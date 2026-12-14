import re
import os
import sys
from pathlib import Path

import pandas as pd
import urllib.request
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.stock_prediction import predict_next_trading_day
# =========================================================
# PROJECT PATHS AND IMPORTS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stock_data import load_company_data, search_companies


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Stock Market Copilot",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# ENVIRONMENT AND DATA PATHS
# =========================================================

load_dotenv(PROJECT_ROOT / ".env")

try:
    nvidia_api_key = st.secrets.get(
        "NVIDIA_API_KEY",
        os.getenv("NVIDIA_API_KEY")
    )
except Exception:
    nvidia_api_key = os.getenv("NVIDIA_API_KEY")

client = (
    OpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=nvidia_api_key,
    )
    if nvidia_api_key
    else None
)

STOCKS_PATH = PROJECT_ROOT / "data" / "raw" / "sp500_stocks.csv"
HF_DATASET_URL = "https://huggingface.co/datasets/sandhyasatish/stock-market-copilot-data/resolve/main/sp500_stocks.csv"


# =========================================================
# DATA FUNCTIONS
# =========================================================

@st.cache_data(show_spinner="Loading company directory...")
def get_companies():
    companies = load_company_data()

    if "symbol" in companies.columns:
        companies["symbol"] = (
            companies["symbol"].astype(str).str.strip().str.upper()
        )

    return companies


@st.cache_data(show_spinner="Loading historical stock data...")
def load_selected_stock_history(symbol):

    symbol = str(symbol).strip().upper()

    if not STOCKS_PATH.exists():
        STOCKS_PATH.parent.mkdir(parents=True, exist_ok=True)

        with st.spinner("Downloading historical stock dataset..."):
            try:
                hf_token = st.secrets["HF_TOKEN"]

                request = urllib.request.Request(
                    HF_DATASET_URL,
                    headers={
                        "Authorization": f"Bearer {hf_token}"
                    }
                )

                with urllib.request.urlopen(request) as response:
                    with open(STOCKS_PATH, "wb") as output:
                        while True:
                            chunk = response.read(1024 * 1024)
                            if not chunk:
                                break
                            output.write(chunk)

            except Exception as e:
                raise RuntimeError(
                    f"Could not download historical dataset: {e}"
                )

    required_columns = [
        "date", "open", "high", "low", "close", "volume", "symbol"
    ]

    matching_chunks = []

    for chunk in pd.read_csv(
        STOCKS_PATH,
        usecols=required_columns,
        chunksize=250_000,
        dtype={"symbol": "string"},
    ):

        chunk["symbol"] = (
            chunk["symbol"].str.strip().str.upper()
        )

        matches = chunk.loc[
            chunk["symbol"] == symbol
        ].copy()

        if not matches.empty:
            matching_chunks.append(matches)

    if not matching_chunks:
        return pd.DataFrame(
            columns=required_columns
            + ["daily_return", "moving_average_20"]
        )

    history = pd.concat(
        matching_chunks,
        ignore_index=True
    )

    history["date"] = pd.to_datetime(
        history["date"],
        errors="coerce"
    )

    for col in ["open", "high", "low", "close", "volume"]:
        history[col] = pd.to_numeric(
            history[col],
            errors="coerce"
        )

    history = history.dropna(
        subset=["date", "close"]
    )

    history = history.sort_values(
        "date"
    ).reset_index(drop=True)

    history["daily_return"] = (
        history["close"].pct_change() * 100
    )

    history["moving_average_20"] = (
        history["close"].rolling(20).mean()
    )

    return history


def money(value):
    return f"${float(value):,.2f}"


@st.cache_data(show_spinner="Analyzing historical data for all companies...")
def load_all_company_summary():
    if not STOCKS_PATH.exists():
        STOCKS_PATH.parent.mkdir(parents=True, exist_ok=True)

        with st.spinner("Downloading historical stock dataset..."):
            try:
                hf_token = st.secrets["HF_TOKEN"]

                request = urllib.request.Request(
                    HF_DATASET_URL,
                    headers={
                        "Authorization": f"Bearer {hf_token}"
                    }
                )

                with urllib.request.urlopen(request) as response:
                    with open(STOCKS_PATH, "wb") as output:
                        while True:
                            chunk = response.read(1024 * 1024)
                            if not chunk:
                                break
                            output.write(chunk)

            except Exception as e:
                raise RuntimeError(
                    f"Could not download historical dataset: {e}"
                )

    required_columns = [
        "date", "high", "low", "close", "volume", "symbol"
    ]

    summaries = []

    for chunk in pd.read_csv(
        STOCKS_PATH,
        usecols=required_columns,
        chunksize=250_000,
        dtype={"symbol": "string"},
    ):

        chunk["symbol"] = (
            chunk["symbol"].str.strip().str.upper()
        )

        chunk["date"] = pd.to_datetime(
            chunk["date"], errors="coerce"
        )

        for col in ["high", "low", "close", "volume"]:
            chunk[col] = pd.to_numeric(
                chunk[col], errors="coerce"
            )

        chunk = chunk.dropna(
            subset=["date", "close", "symbol"]
        )

        if chunk.empty:
            continue

        chunk = chunk.sort_values("date")

        grouped = chunk.groupby("symbol")

        summary = grouped.agg(
            records=("close", "count"),
            first_date=("date", "min"),
            latest_date=("date", "max"),
            highest_price=("high", "max"),
            lowest_price=("low", "min"),
            volume_sum=("volume", "sum"),
        ).reset_index()

        first_prices = (
            grouped.first()["close"]
            .rename("first_close")
            .reset_index()
        )

        latest_prices = (
            grouped.last()["close"]
            .rename("latest_close")
            .reset_index()
        )

        summary = summary.merge(
            first_prices, on="symbol"
        )

        summary = summary.merge(
            latest_prices, on="symbol"
        )

        summaries.append(summary)

    if not summaries:
        return pd.DataFrame()

    combined = pd.concat(
        summaries, ignore_index=True
    )

    totals = combined.groupby("symbol").agg(
        records=("records", "sum"),
        highest_price=("highest_price", "max"),
        lowest_price=("lowest_price", "min"),
        volume_sum=("volume_sum", "sum"),
    ).reset_index()

    first_rows = (
        combined.sort_values(["symbol", "first_date"])
        .drop_duplicates("symbol", keep="first")
        [["symbol", "first_date", "first_close"]]
    )

    latest_rows = (
        combined.sort_values(["symbol", "latest_date"])
        .drop_duplicates("symbol", keep="last")
        [["symbol", "latest_date", "latest_close"]]
    )

    result = totals.merge(
        first_rows, on="symbol"
    ).merge(
        latest_rows, on="symbol"
    )

    result["average_volume"] = (
        result["volume_sum"] / result["records"]
    )

    result["historical_return"] = (
        (result["latest_close"] - result["first_close"])
        / result["first_close"] * 100
    )

    return result
    return f"${value:,.2f}" if pd.notna(value) else "N/A"


def company_label(companies, symbol):

    if (
        companies is not None
        and not companies.empty
        and "symbol" in companies.columns
    ):

        match = companies.loc[
            companies["symbol"].astype(str).str.strip().str.upper()
            == str(symbol).strip().upper()
        ]

        if not match.empty and "company" in match.columns:
            return str(match.iloc[0]["company"])

    return str(symbol)


# =========================================================
# PRICE CHART
# =========================================================

def make_price_chart(df, symbol, include_average=False):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["Price"],
            y=df["Close"],
            mode="lines",
            name=f"{symbol} closing price",
            line=dict(width=2),
        )
    )

    if include_average:

        fig.add_trace(
            go.Scatter(
                x=df["Price"],
                y=df["moving_average_20"],
                mode="lines",
                name="20-day moving average",
                line=dict(width=1.5, dash="dash"),
            )
        )

    fig.update_layout(
        height=420,
        margin=dict(l=10, r=10, t=25, b=10),
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(showgrid=False, title="Date"),
        yaxis=dict(gridcolor="#eeeeee", title="Price ($)"),
        hovermode="x unified",
        legend=dict(orientation="h"),
    )

    return fig


# =========================================================
# NVIDIA AI COPILOT
# =========================================================
def get_copilot_answer(question, company_name, symbol, df):

    latest = float(df["Close"].iloc[-1])
    first = float(df["Close"].iloc[0])

    overall_return = (
        ((latest - first) / first) * 100
        if first else 0.0
    )

    daily_volatility = df["Daily_Return"].std()

    daily_volatility = (
        float(daily_volatility)
        if pd.notna(daily_volatility)
        else 0.0
    )

    highest = float(df["High"].max())
    lowest = float(df["Low"].min())
    average_volume = float(df["Volume"].mean())

    context = (
        f"Company: {company_name} ({symbol})\n"
        f"Historical records: {len(df):,}\n"
        f"First recorded closing price: {money(first)}\n"
        f"Latest recorded closing price: {money(latest)}\n"
        f"Highest recorded price: {money(highest)}\n"
        f"Lowest recorded price: {money(lowest)}\n"
        f"First-to-latest price change: {overall_return:.2f}%\n"
        f"Daily return volatility: {daily_volatility:.2f}%\n"
        f"Average daily trading volume: {average_volume:,.0f} shares"
    )
        # =====================================================
    # DATASET-WIDE ANALYSIS
    # =====================================================

    dataset_keywords = [
        "all companies",
        "all stocks",
        "across companies",
        "across all",
        "entire dataset",
        "whole dataset",
        "highest",
        "lowest",
        "top performing",
        "best performing",
        "worst performing",
        "compare companies",
        "compare stocks",
        "most traded",
        "highest volume",
        "revenue",
    ]

    is_dataset_question = any(
        keyword in question.lower()
        for keyword in dataset_keywords
    )

    if is_dataset_question:

        all_companies = load_all_company_summary()

        if not all_companies.empty:

            if "volume" in question.lower() or "traded" in question.lower():
                ranked = all_companies.sort_values(
                    "average_volume", ascending=False
                )

            elif "lowest" in question.lower() or "worst" in question.lower():
                ranked = all_companies.sort_values(
                    "historical_return", ascending=True
                )

            elif "price" in question.lower():
                ranked = all_companies.sort_values(
                    "highest_price", ascending=False
                )

            else:
                ranked = all_companies.sort_values(
                    "historical_return", ascending=False
                )

            top_companies = ranked.head(10)

            dataset_context = (
                "\n\nDATASET-WIDE INFORMATION:\n"
                f"Total companies analyzed: {len(all_companies)}\n"
                "The dataset contains historical prices and trading volumes, "
                "but does NOT contain company revenue or financial statements.\n"
                "Top 10 companies for the relevant historical metric:\n"
                + top_companies.to_string(index=False)
            )

            context += dataset_context

            # =====================================================
    # MACHINE LEARNING FUTURE PREDICTION
    # =====================================================

    question_lower = question.lower()

    prediction_keywords = [
        "predict",
        "prediction",
        "forecast",
        "tomorrow",
        "next day",
        "next trading day",
        "future price",
        "future prediction",
    ]

    is_prediction_question = any(
        keyword in question_lower
        for keyword in prediction_keywords
    )

    ml_prediction = None

    if is_prediction_question:

        try:
            ml_data = pd.DataFrame({
                "date": pd.to_datetime(
                    df["Price"], errors="coerce"
                ),
                "close": pd.to_numeric(
                    df["Close"], errors="coerce"
                ),
                "volume": pd.to_numeric(
                    df["Volume"], errors="coerce"
                ),
            })

            ml_data = ml_data.dropna()

            ml_prediction = predict_next_trading_day(
                ml_data
            )

            prediction_context = (
                "\n\nEXPERIMENTAL MACHINE LEARNING PREDICTION:\n"
                f"Latest close: ${ml_prediction['latest_close']:.2f}\n"
                f"Predicted next closing price: "
                f"${ml_prediction['predicted_close']:.2f}\n"
                f"Predicted return: "
                f"{ml_prediction['predicted_return']:.2f}%\n"
                f"Predicted direction: "
                f"{ml_prediction['predicted_direction']}\n"
            )

            context += prediction_context

        except Exception as exc:

            return (
                "The machine learning model could not generate "
                f"a prediction for {symbol}. Error: {exc}"
            )
            # =====================================================
    # COMPANY-TO-COMPANY COMPARISON
    # =====================================================

    question_lower = question.lower()

    comparison_requested = (
        "compare" in question_lower
        or "versus" in question_lower
        or " vs " in question_lower
    )

    comparison_companies = {
        "AAPL": ["aapl", "apple"],
        "NVDA": ["nvda", "nvidia"],
    }

    mentioned_symbols = [
        ticker
        for ticker, names in comparison_companies.items()
        if any(name in question_lower for name in names)
    ]

    if comparison_requested and len(mentioned_symbols) >= 2:

        comparison_context = "\n\nCOMPANY COMPARISON DATA:\n"

        for ticker in mentioned_symbols:

            company_history = load_selected_stock_history(ticker)

            if company_history.empty:
                continue

            closes = company_history["close"]

            first_close = float(closes.iloc[0])
            latest_close = float(closes.iloc[-1])

            historical_return = (
                (latest_close - first_close) / first_close * 100
                if first_close else 0
            )

            average_close = float(closes.mean())

            volatility = float(
                company_history["daily_return"].std()
            )

            recent_return = (
                (float(closes.iloc[-1]) / float(closes.iloc[-31]) - 1) * 100
                if len(closes) >= 31 and float(closes.iloc[-31]) != 0
                else 0
            )

            comparison_context += (
                f"\nCompany: {ticker}\n"
                f"Historical records: {len(company_history):,}\n"
                f"First closing price: ${first_close:,.2f}\n"
                f"Latest closing price: ${latest_close:,.2f}\n"
                f"Historical price change: {historical_return:.2f}%\n"
                f"Average closing price: ${average_close:,.2f}\n"
                f"Daily return volatility: {volatility:.2f}%\n"
                f"Recent 30-trading-record price change: {recent_return:.2f}%\n"
            )

        context += comparison_context
        
    if client is None:

        return (
            f"### Historical Analysis: {company_name} ({symbol})\n\n"
            f"- **Latest recorded price:** {money(latest)}\n"
            f"- **First recorded price:** {money(first)}\n"
            f"- **Price change:** {overall_return:.2f}%\n"
            f"- **Daily volatility:** {daily_volatility:.2f}%\n\n"
            "This is a historical price comparison, not total "
            "shareholder return. Dividends and corporate actions "
            "may affect actual investment returns.\n\n"
            "Past performance does not guarantee future results."
        )

    try:

        response = client.chat.completions.create(

            model="nvidia/nemotron-3.5-lightning-30b-a3b",

            messages=[

                {
                    "role": "system",
                    "content": (
                        "You are a professional stock market education "
                        "assistant inside an AI-powered Stock Market Copilot. "

                        "Explain financial information in simple, "
                        "student-friendly English. "

                        "Use only the supplied historical dataset "
                        "for company-specific facts. "

                        "UNDERSTAND THE USER'S QUESTION BEFORE ANSWERING:\n"
                        "- If the user asks what a company is or what it does, provide a short company introduction, its main business activities, products and industry.\n"
                        "- If the user asks about company history, explain its background and development.\n"
                        "- If the user asks for stock performance, analyze the supplied historical stock data.\n"
                        "- If the user asks about volatility or risk, explain the relevant historical metrics.\n"
                        "- If the user asks about trading activity, explain trading volume and liquidity.\n"
                        "- If the user asks a general question, answer that question directly instead of automatically providing a full stock analysis.\n"
                        "- If the user requests a detailed stock analysis, use appropriate headings and bullet points.\n"
                        "- Do not force every answer into the same six sections.\n\n"
                        
                        "FORMATTING RULES:\n"
                        "- Always include the $ symbol before USD prices.\n"
                        "- Display percentages with the % symbol.\n"
                        "- Use commas for large numbers.\n"
                        "- Use clear headings and bullet points.\n"
                        "- Explain technical terms in simple language.\n"
                        "- Avoid unnecessary repetition.\n\n"

                        "ACCURACY RULES:\n"
                        "- Do not invent missing financial information.\n"
                        "- Describe first-to-latest price change as a "
                        "historical price comparison, not guaranteed "
                        "investor return.\n"
                        "- Explain that dividends, stock splits and "
                        "corporate actions can affect actual returns.\n"
                        "- Do not claim to know live prices or current news.\n"
                        "- Do not predict guaranteed future performance.\n"
                        "- Do not give personalized investment advice.\n"
                        "- Explain that past performance does not "
                        "guarantee future results.\n"
                        "- When machine learning prediction results are supplied, use those exact values.\n"
                        "- Never invent, modify, or independently calculate a predicted stock price or direction.\n"
                        "- Clearly identify predictions as experimental Random Forest model estimates.\n"
                        "- Explain that predictions are not guaranteed and should not be treated as investment advice.\n"
                        "- For company overview questions, focus only on the company's "
                        "business, products, services, and industry.\n"
                        "- Do not add historical stock statistics unless the user asks "
                        "about stock performance or financial data.\n"
                        "- Use clean, readable Markdown formatting. Avoid incomplete "
                        "backticks or malformed bold formatting.\n"
                        "- For general company questions, do not mention the "
                        "historical stock dataset, stock prices, or trading activity "
                        "unless the user specifically asks about them.\n"
                        "- Answer the question directly without adding unrelated "
                        "information or unnecessary follow-up suggestions.\n"
                        "- When displaying price ranges, always use clear formatting "
                        "such as '$0.19 to $345.34'.\n"
                        "- Never use backticks around stock prices or financial values.\n"
                        "- Never use unusual symbols such as ∗ or malformed Markdown.\n"
                        "- Describe daily return volatility as the standard deviation "
                        "of historical daily returns, not as an exact daily price movement.\n"
                    ),
                },

                {
                    "role": "user",
                    "content": (
                        f"Historical stock data:\n{context}\n\n"
                        f"User question: {question}\n\n"
                        "Answer the user's actual question directly. "
                        "Use company-specific information when the question concerns the selected company. "
                        "Use DATASET-WIDE INFORMATION when the question compares or asks about multiple companies. "
                        "If the question asks about revenue, profit, or other financial information not present in the dataset, clearly say that this information is unavailable. "
                        "Never present historical price change as revenue or profit. "
                        "Do not invent missing values or provide unrelated historical analysis."
                    ),
                },

            ],

            temperature=0.3,
            max_tokens=4096,

        )

        answer = response.choices[0].message.content or ""
        answer = answer.replace("`", "")
        return answer

    except Exception as exc:
        return (
            "The AI request failed. The historical dashboard "
            "still works. Technical detail: "
            f"{exc}"
        )
# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header { visibility: visible; }

    .stApp {
        background-color: #f7f8fa;
    }

    .block-container {
        padding-top: 1.2rem;
        padding-left: 2.5rem;
        padding-right: 2.5rem;
        padding-bottom: 3rem;
    }

    section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #202938;
        min-width: 250px;
    }

    section[data-testid="stSidebar"] * {
        color: #e5e7eb;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #e5e7eb;
        border-radius: 16px;
        padding: 18px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.04);
    }

    div[data-testid="stMetricLabel"] {
        color: #6b7280;
    }

    div[data-testid="stMetricValue"] {
        color: #111827;
        font-weight: 700;
    }

    .brand {
        font-size: 23px;
        font-weight: 700;
        color: white;
    }

    .brand-small {
        color: #9ca3af;
        font-size: 12px;
        margin-top: 4px;
    }

    .sidebar-divider {
        height: 1px;
        background-color: #374151;
        margin: 12px 0;
    }

    .info-card {
        background-color: white;
        border: 1px solid #e5e7eb;
        border-radius: 16px;
        padding: 22px;
        margin-top: 10px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.03);
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# LOAD COMPANY DIRECTORY
# =========================================================

try:

    companies = get_companies()

except Exception as exc:

    st.error(f"Unable to load the company directory: {exc}")
    st.stop()


# =========================================================
# NAVIGATION
# =========================================================

if "global_selected_symbol" not in st.session_state:
    st.session_state["global_selected_symbol"] = "AAPL"


with st.sidebar:

    st.markdown(
        '<div class="brand">Stock Copilot</div>'
        '<div class="brand-small">AI-powered market intelligence</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div style="font-size:22px;font-weight:700;margin-top:8px;">'
        'Explorer</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div style="font-size:12px;color:#9ca3af;margin-bottom:12px;">'
        'Navigate your market workspace</div>',
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Analytics",
            "Performance",
            "Risk",
            "AI Copilot",
            "Insights",
            "ML Insights",
            "Dataset",
        ],
        label_visibility="collapsed",
        key="main_navigation",
    )

    st.markdown(
        '<div class="sidebar-divider"></div>',
        unsafe_allow_html=True,
    )

    st.caption("Historical data workspace")


# =========================================================
# COMPANY SEARCH - OVERVIEW PAGE
# =========================================================

if page == "Overview":

    st.header("Market Overview")

    st.subheader("Find a company")

    st.caption(
        "Search here; the selected company will be used "
        "on every dashboard page."
    )
 
    query = st.text_input(
        "Search by company name or ticker symbol",
        placeholder="Try Apple, Microsoft, or AAPL",
        key="dashboard_company_search",
    ).strip()

    if query:

        try:
            results = search_companies(companies, query)

        except Exception as exc:
            st.error(f"Company search failed: {exc}")
            results = pd.DataFrame()

    else:
        results = pd.DataFrame()

    if not results.empty:

        symbols = (
            results["symbol"]
            .astype(str)
            .str.strip()
            .str.upper()
            .drop_duplicates()
            .tolist()
        )

        if st.session_state.get(
            "_previous_company_query"
        ) != query:

            st.session_state["_previous_company_query"] = query

            preferred = st.session_state[
                "global_selected_symbol"
            ]

            st.session_state["dashboard_company_choice"] = (
                preferred if preferred in symbols else symbols[0]
            )

        elif st.session_state.get(
            "dashboard_company_choice"
        ) not in symbols:

            st.session_state["dashboard_company_choice"] = symbols[0]

        chosen_symbol = st.selectbox(
            "Select matching company",
            options=symbols,
            format_func=lambda sym: (
                f"{company_label(results, sym)} ({sym})"
            ),
            key="dashboard_company_choice",
        )

        st.session_state["global_selected_symbol"] = chosen_symbol

    elif query:

        st.warning(
            "No matching companies found. Try a company name "
            "or ticker such as Apple or AAPL."
        )

    else:

        current = st.session_state["global_selected_symbol"]

        st.caption(
            f"Currently selected: "
            f"{company_label(companies, current)} ({current})"
        )


# =========================================================
# SELECTED COMPANY
# =========================================================

selected_symbol = str(
    st.session_state["global_selected_symbol"]
).strip().upper()

selected_name = company_label(
    companies,
    selected_symbol
)


st.markdown(
    f'<div style="font-size:12px;color:#9ca3af;margin:0;padding:0;">'
    f'MARKET INTELLIGENCE / {selected_symbol}</div>'
    '<h1 style="margin:5px 0 0 0;padding:0;">'
    'Stock Market Copilot</h1>',
    unsafe_allow_html=True,
)

st.write(
    f"Understand {selected_name}'s historical stock data "
    "through trends, performance metrics and AI."
)


# =========================================================
# LOAD SELECTED COMPANY HISTORY
# =========================================================

try:

    with st.spinner(
        f"Loading historical data for {selected_symbol}..."
    ):

        history = load_selected_stock_history(selected_symbol)

except Exception as exc:

    st.error(
        f"Unable to load historical data for "
        f"{selected_symbol}: {exc}"
    )

    st.stop()


if history.empty:

    st.error(
        f"No historical records were found for {selected_symbol} "
        "in data/raw/sp500_stocks.csv. Choose another company "
        "using the search on Overview."
    )

    st.stop()


df = history.rename(
    columns={
        "date": "Price",
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume",
        "daily_return": "Daily_Return",
    }
).copy()


# =========================================================
# CALCULATE METRICS
# =========================================================

latest_price = float(df["Close"].iloc[-1])
starting_price = float(df["Close"].iloc[0])

highest_price = float(df["High"].max())
lowest_price = float(df["Low"].min())

average_close = float(df["Close"].mean())
average_volume = float(df["Volume"].mean())

trading_days = len(df)
price_spread = highest_price - lowest_price

daily_return_std = df["Daily_Return"].std()

volatility = (
    float(daily_return_std)
    if pd.notna(daily_return_std)
    else 0.0
)

return_percentage = (
    (latest_price - starting_price) / starting_price * 100
    if starting_price
    else 0.0
)

latest_moving_average = (
    float(df["moving_average_20"].iloc[-1])
    if pd.notna(df["moving_average_20"].iloc[-1])
    else None
)


# =========================================================
# OVERVIEW
# =========================================================

if page == "Overview":
    st.header(f"{selected_name} ({selected_symbol})")

    company_info = companies[
        companies["symbol"].astype(str).str.upper() == selected_symbol
    ]

    if not company_info.empty:

        info = company_info.iloc[0]

        st.subheader("Company Profile")

        col1, col2 = st.columns(2)

        with col1:
            st.write("**Company:**", info["company"])
            st.write("**Industry:**", info["sector"])
            st.write("**Sub-industry:**", info["sub_industry"])

        with col2:
            st.write("**Headquarters:**", info["headquarters"])
            st.write("**Founded:**", info["founded"])
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "CURRENT PRICE",
        money(latest_price),
        "Latest recorded close",
    )

    col2.metric(
        "OVERALL RETURN",
        f"{return_percentage:.2f}%",
        "First close to latest close",
    )

    col3.metric(
        "VOLATILITY",
        f"{volatility:.2f}%",
        "Daily return standard deviation",
    )

    col4.metric(
        "HIGHEST PRICE",
        money(highest_price),
        "Highest recorded high",
    )

    st.header("Price Journey")

    st.plotly_chart(
        make_price_chart(df, selected_symbol),
        use_container_width=True,
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Market Snapshot")

        st.markdown(
            f"""
            <div class="info-card">
            <b>Company:</b> {selected_name} ({selected_symbol})<br><br>
            <b>First recorded close:</b> {money(starting_price)}<br><br>
            <b>Latest close:</b> {money(latest_price)}<br><br>
            <b>Highest price:</b> {money(highest_price)}<br><br>
            <b>Lowest price:</b> {money(lowest_price)}<br><br>
            <b>Daily volatility:</b> {volatility:.2f}%
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:

        st.subheader("Copilot Summary")

        if return_percentage > 0:

            st.success(
                f"{selected_symbol} recorded a positive "
                f"first-to-latest return of {return_percentage:.2f}%."
            )

        elif return_percentage < 0:

            st.warning(
                f"{selected_symbol} recorded a negative "
                f"first-to-latest return of {return_percentage:.2f}%."
            )

        else:

            st.info(
                "The first and latest recorded closing prices are equal."
            )

        st.markdown(
            '<div class="info-card">'
            'This dashboard uses historical records from the local '
            'S&P 500 dataset. Historical performance does not '
            'predict future returns.'
            '</div>',
            unsafe_allow_html=True,
        )


# =========================================================
# ANALYTICS
# =========================================================

elif page == "Analytics":

    st.header(f"{selected_name} — Analytics")

    st.caption(
        f"Calculated from the selected ticker: {selected_symbol}."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("AVERAGE CLOSE", money(average_close))
    c2.metric("AVERAGE VOLUME", f"{average_volume:,.0f}")
    c3.metric("TRADING RECORDS", f"{trading_days:,}")
    c4.metric("PRICE RANGE", money(price_spread))

    st.subheader(
        "Closing Price and 20-Day Moving Average"
    )

    st.plotly_chart(
        make_price_chart(
            df,
            selected_symbol,
            include_average=True,
        ),
        use_container_width=True,
    )

    st.subheader("Daily Trading Volume")

    volume_fig = go.Figure()

    volume_fig.add_trace(
        go.Bar(
            x=df["Price"],
            y=df["Volume"],
            name="Volume",
        )
    )

    volume_fig.update_layout(
        height=350,
        margin=dict(l=10, r=10, t=20, b=10),
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(showgrid=False, title="Date"),
        yaxis=dict(
            gridcolor="#eeeeee",
            title="Shares traded",
        ),
    )

    st.plotly_chart(
        volume_fig,
        use_container_width=True,
    )


# =========================================================
# PERFORMANCE
# =========================================================

elif page == "Performance":

    st.header(f"{selected_name} — Performance")

    st.caption(
        "Performance across records available in the local dataset."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "FIRST RECORDED CLOSE",
        money(starting_price),
    )

    c2.metric(
        "LATEST RECORDED CLOSE",
        money(latest_price),
    )

    c3.metric(
        "FIRST-TO-LATEST RETURN",
        f"{return_percentage:.2f}%",
    )

    st.subheader("Historical Closing Price")

    st.plotly_chart(
        make_price_chart(df, selected_symbol),
        use_container_width=True,
    )

    cumulative = df[["Price", "Close"]].copy()

    cumulative["Cumulative Return (%)"] = (
        cumulative["Close"] / cumulative["Close"].iloc[0] - 1
    ) * 100

    cum_fig = go.Figure()

    cum_fig.add_trace(
        go.Scatter(
            x=cumulative["Price"],
            y=cumulative["Cumulative Return (%)"],
            mode="lines",
            name="Cumulative return",
            line=dict(width=2),
        )
    )

    cum_fig.update_layout(
        title="Cumulative Return from First Available Close",
        height=350,
        margin=dict(l=10, r=10, t=45, b=10),
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(showgrid=False, title="Date"),
        yaxis=dict(
            gridcolor="#eeeeee",
            title="Return (%)",
        ),
    )

    st.plotly_chart(
        cum_fig,
        use_container_width=True,
    )


# =========================================================
# RISK
# =========================================================

elif page == "Risk":

    st.header(f"{selected_name} — Risk Overview")

    st.caption("Historical risk measures, not forecasts.")

    daily_returns = df["Daily_Return"].dropna()

    worst_day = (
        float(daily_returns.min())
        if not daily_returns.empty
        else 0.0
    )

    best_day = (
        float(daily_returns.max())
        if not daily_returns.empty
        else 0.0
    )

    negative_days = int(
        (daily_returns < 0).sum()
    )

    positive_days = int(
        (daily_returns > 0).sum()
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "DAILY VOLATILITY",
        f"{volatility:.2f}%",
    )

    c2.metric(
        "WORST DAILY RETURN",
        f"{worst_day:.2f}%",
    )

    c3.metric(
        "BEST DAILY RETURN",
        f"{best_day:.2f}%",
    )

    c4.metric(
        "NEGATIVE DAYS",
        f"{negative_days:,}",
    )

    st.subheader("Daily Returns")

    returns_fig = go.Figure()

    returns_fig.add_trace(
        go.Scatter(
            x=df["Price"],
            y=df["Daily_Return"],
            mode="lines",
            name="Daily return",
        )
    )

    returns_fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="#6b7280",
    )

    returns_fig.update_layout(
        height=350,
        margin=dict(l=10, r=10, t=20, b=10),
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(showgrid=False, title="Date"),
        yaxis=dict(
            gridcolor="#eeeeee",
            title="Daily return (%)",
        ),
    )

    st.plotly_chart(
        returns_fig,
        use_container_width=True,
    )

    st.subheader("Daily Return Distribution")

    hist_fig = go.Figure()

    hist_fig.add_trace(
        go.Histogram(
            x=daily_returns,
            nbinsx=40,
            name="Daily returns",
        )
    )

    hist_fig.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=20, b=10),
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(
            showgrid=False,
            title="Daily return (%)",
        ),
        yaxis=dict(
            gridcolor="#eeeeee",
            title="Number of days",
        ),
    )

    st.plotly_chart(
        hist_fig,
        use_container_width=True,
    )

    st.info(
        f"Within the available records, {positive_days:,} daily "
        f"returns were positive and {negative_days:,} were negative. "
        "This describes history, not the future."
    )


# =========================================================
# AI COPILOT
# =========================================================

elif page == "AI Copilot":

    st.header(f"AI Copilot — {selected_name}")

    st.write(
        f"Ask a question about {selected_symbol}'s historical data. "
        "Answers are educational and are not investment advice."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "LATEST CLOSE",
        money(latest_price),
    )

    c2.metric(
        "FIRST-TO-LATEST RETURN",
        f"{return_percentage:.2f}%",
    )

    c3.metric(
        "DAILY VOLATILITY",
        f"{volatility:.2f}%",
    )

    if client is None:

        st.warning(
            "NVIDIA_API_KEY was not found in .env. "
            "Basic local-data summaries remain available."
        )

    with st.form("copilot_question_form"):

        question = st.text_area(
            "What would you like to understand?",
            placeholder=(
                "Example: Explain this company's historical "
                "return in simple words."
            ),
            height=100,
        )

        submitted = st.form_submit_button(
            "Ask Copilot"
        )

    if submitted:

        if not question.strip():

            st.warning("Please enter a question first.")

        else:

            with st.spinner("Preparing answer..."):

                answer = get_copilot_answer(
                    question.strip(),
                    selected_name,
                    selected_symbol,
                    df,
                )

            st.markdown("### Copilot response")

            st.write(answer)


# =========================================================
# INSIGHTS
# =========================================================

elif page == "Insights":

    st.header(f"{selected_name} — Historical Insights")

    st.caption(
        f"Insights from {selected_symbol}'s available records."
    )

    daily_returns = df["Daily_Return"].dropna()

    best_row = (
        df.loc[daily_returns.idxmax()]
        if not daily_returns.empty
        else None
    )

    worst_row = (
        df.loc[daily_returns.idxmin()]
        if not daily_returns.empty
        else None
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "OVERALL RETURN",
        f"{return_percentage:.2f}%",
    )

    c2.metric(
        "AVERAGE CLOSE",
        money(average_close),
    )

    c3.metric(
        "LATEST 20-DAY AVERAGE",
        (
            money(latest_moving_average)
            if latest_moving_average is not None
            else "N/A"
        ),
    )

    if best_row is not None:

        st.success(
            f"Best recorded daily move: "
            f"{best_row['Daily_Return']:.2f}% on "
            f"{pd.to_datetime(best_row['Price']).date()}."
        )

    if worst_row is not None:

        st.warning(
            f"Worst recorded daily move: "
            f"{worst_row['Daily_Return']:.2f}% on "
            f"{pd.to_datetime(worst_row['Price']).date()}."
        )

    if latest_moving_average is not None:

        if latest_price > latest_moving_average:

            st.info(
                "The latest close is above the 20-day "
                "moving average in this dataset."
            )

        elif latest_price < latest_moving_average:

            st.info(
                "The latest close is below the 20-day "
                "moving average in this dataset."
            )

        else:

            st.info(
                "The latest close equals the 20-day "
                "moving average in this dataset."
            )

    st.markdown(
        '<div class="info-card">'
        'These observations describe historical data only. '
        'They are not predictions.'
        '</div>',
        unsafe_allow_html=True,
    )


# =========================================================
# DATASET EXPLORER
# =========================================================

# =========================================================
# ML INSIGHTS
# =========================================================

elif page == "ML Insights":

    st.header("Machine Learning Insights")

    st.write(
        "Performance evaluation of Random Forest models "
        "trained on historical stock data."
    )

    ml_results_path = (
        PROJECT_ROOT / "data" / "processed" / "ml_results.csv"
    )

    if ml_results_path.exists():

        ml_results = pd.read_csv(ml_results_path)

        selected_results = ml_results[
            ml_results["symbol"].astype(str).str.upper()
            == selected_symbol.upper()
        ]

        if not selected_results.empty:

            result = selected_results.iloc[0]

            st.subheader(
                f"{selected_name} ({selected_symbol}) Model Results"
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "TRAINING RECORDS",
                f"{int(result['training_records']):,}"
            )

            col2.metric(
                "PRICE MAE",
                f"${result['price_mae']:.2f}"
            )

            col3.metric(
                "PRICE RMSE",
                f"${result['price_rmse']:.2f}"
            )

            st.metric(
                "DIRECTION PREDICTION ACCURACY",
                f"{result['direction_accuracy'] * 100:.2f}%"
            )

            st.subheader("Model Performance Across Companies")

            st.dataframe(
                ml_results.sort_values(
                    "direction_accuracy",
                    ascending=False
                ),
                use_container_width=True
            )

            st.warning(
                "These are experimental machine learning results. "
                "Model predictions are not guaranteed to be accurate "
                "and should not be used as investment advice."
            )

        else:

            st.warning(
                f"No machine learning results found for "
                f"{selected_symbol}."
            )

    else:

        st.error(
            "ML results file was not found. "
            "Please run the model training script first."
        )

elif page == "Dataset":

    st.header(
        f"Dataset Explorer — {selected_name}"
    )

    st.write(
        f"Inspect the historical dataset for "
        f"{selected_name} ({selected_symbol})."
    )

    st.caption(
        f"Source file: data/raw/sp500_stocks.csv | "
        f"Rows: {len(history):,} | "
        f"Columns: {len(history.columns)}"
    )

    st.dataframe(
        history,
        use_container_width=True,
        height=520,
    )

    st.download_button(
        label="Download Selected Company's Dataset",
        data=history.to_csv(index=False),
        file_name=f"{selected_symbol}_historical_data.csv",
        mime="text/csv",
    )