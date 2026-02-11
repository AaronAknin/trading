from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.enums import DataFeed
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from loguru import logger

from algo_trading.config import StrategyConfig


def fetch_bars(
    client: StockHistoricalDataClient,
    symbol: str,
    lookback_days: int = 60,
    timeframe: TimeFrame = TimeFrame(15, TimeFrameUnit.Minute),
) -> pd.DataFrame:
    """Récupère les barres OHLCV historiques pour un symbole."""
    end = datetime.now()
    start = end - timedelta(days=lookback_days)

    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=timeframe,
        start=start,
        end=end,
        feed=DataFeed.IEX,
    )
    bars = client.get_stock_bars(request)
    df = bars.df

    if isinstance(df.index, pd.MultiIndex):
        df = df.xs(symbol, level="symbol")

    df = df.sort_index()
    logger.debug(f"{symbol}: {len(df)} barres récupérées ({start.date()} → {end.date()})")
    return df


def fetch_daily_bars(
    client: StockHistoricalDataClient,
    symbol: str,
    lookback_days: int = 300,
) -> pd.DataFrame:
    """Récupère les barres journalières pour le calcul de la SMA 200."""
    end = datetime.now()
    start = end - timedelta(days=lookback_days)

    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame(1, TimeFrameUnit.Day),
        start=start,
        end=end,
        feed=DataFeed.IEX,
    )
    bars = client.get_stock_bars(request)
    df = bars.df

    if isinstance(df.index, pd.MultiIndex):
        df = df.xs(symbol, level="symbol")

    df = df.sort_index()
    logger.debug(f"{symbol}: {len(df)} barres journalières récupérées")
    return df


def compute_zscore(prices: pd.Series, window: int) -> pd.Series:
    """Calcule le Z-Score glissant."""
    mean = prices.rolling(window=window).mean()
    std = prices.rolling(window=window).std()
    return (prices - mean) / std


def compute_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """Calcule le RSI (Relative Strength Index)."""
    delta = prices.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()

    # Utiliser la méthode exponentielle après la première moyenne valide
    for i in range(period + 1, len(avg_gain)):
        avg_gain.iloc[i] = (avg_gain.iloc[i - 1] * (period - 1) + gain.iloc[i]) / period
        avg_loss.iloc[i] = (avg_loss.iloc[i - 1] * (period - 1) + loss.iloc[i]) / period

    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def compute_bollinger_bands(
    prices: pd.Series, window: int = 20, num_std: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Calcule les bandes de Bollinger. Retourne (upper, middle, lower)."""
    middle = prices.rolling(window=window).mean()
    std = prices.rolling(window=window).std()
    upper = middle + num_std * std
    lower = middle - num_std * std
    return upper, middle, lower


def compute_avg_volume(volume: pd.Series, window: int = 20) -> pd.Series:
    """Calcule la moyenne glissante du volume."""
    return volume.rolling(window=window).mean()


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calcule l'Average True Range (ATR).

    True Range = max(high - low, |high - prev_close|, |low - prev_close|)
    ATR = rolling mean du True Range.
    """
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()

    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return true_range.rolling(window=period).mean()


def compute_sma(prices: pd.Series, window: int) -> pd.Series:
    """Calcule la Simple Moving Average."""
    return prices.rolling(window=window).mean()


def get_trend_filter(
    client: StockHistoricalDataClient,
    symbol: str,
    sma_period: int = 200,
) -> dict:
    """Récupère les données journalières et détermine la tendance via SMA.

    Retourne {"trend": "up"/"down", "valid": bool, "sma_200": float}.
    """
    df = fetch_daily_bars(client, symbol, lookback_days=sma_period + 100)

    if len(df) < sma_period:
        logger.warning(f"{symbol}: pas assez de barres journalières pour SMA {sma_period} ({len(df)} barres)")
        return {"sma_200": None, "current_price": None, "trend": None, "valid": False}

    sma = compute_sma(df["close"], sma_period)
    current_price = df["close"].iloc[-1]
    sma_value = sma.iloc[-1]

    trend = "up" if current_price > sma_value else "down"

    logger.debug(f"{symbol}: prix={current_price:.2f}, SMA{sma_period}={sma_value:.2f}, tendance={trend}")
    return {"sma_200": sma_value, "current_price": current_price, "trend": trend, "valid": True}


def compute_indicators(df: pd.DataFrame, config: StrategyConfig) -> pd.DataFrame:
    """Ajoute tous les indicateurs techniques au DataFrame."""
    close = df["close"]

    df["zscore"] = compute_zscore(close, config.lookback_period)
    df["rsi"] = compute_rsi(close, config.rsi_period)
    df["bb_upper"], df["bb_middle"], df["bb_lower"] = compute_bollinger_bands(
        close, config.lookback_period, config.bollinger_std
    )
    df["below_lower_bb"] = close < df["bb_lower"]

    # Volume
    df["avg_volume"] = compute_avg_volume(df["volume"], config.volume_avg_period)
    df["volume_ratio"] = df["volume"] / df["avg_volume"]

    # ATR
    df["atr"] = compute_atr(df, config.atr_period)

    logger.debug(
        f"Indicateurs calculés. Z-Score: {df['zscore'].iloc[-1]:.2f}, "
        f"RSI: {df['rsi'].iloc[-1]:.1f}, "
        f"ATR: {df['atr'].iloc[-1]:.2f}, "
        f"Vol Ratio: {df['volume_ratio'].iloc[-1]:.2f}"
    )
    return df
