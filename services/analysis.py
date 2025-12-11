import yfinance as yf
import pandas as pd


def get_basic_info(symbol: str):
    stock = yf.Ticker(symbol)
    info = stock.info

    return {
        "symbol": symbol.upper(),
        "longName": info.get("longName"),
        "currentPrice": info.get("currentPrice"),
        "marketCap": info.get("marketCap"),
        "sector": info.get("sector"),
        "industry": info.get("industry")
    }


def get_price_history(symbol: str, period: str, interval: str):
    stock = yf.Ticker(symbol)
    data = stock.history(period=period, interval=interval)

    if data.empty:
        raise ValueError("Invalid symbol or no data available.")

    data.reset_index(inplace=True)
    return data.to_dict(orient="records")


def calculate_technical_indicators(symbol: str, period: str):
    stock = yf.Ticker(symbol)
    df = stock.history(period=period)

    if df.empty:
        raise ValueError("Invalid symbol or data unavailable.")

    # Simple Moving Average
    df["SMA_20"] = df["Close"].rolling(window=20).mean()

    # Exponential Moving Average
    df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()

    # RSI
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))

    # MACD
    df["EMA12"] = df["Close"].ewm(span=12, adjust=False).mean()
    df["EMA26"] = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = df["EMA12"] - df["EMA26"]
    df["Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    df.reset_index(inplace=True)
    return df.tail(60).to_dict(orient="records")
