from dataclasses import dataclass
from enum import Enum

import pandas as pd
from loguru import logger

from algo_trading.config import StrategyConfig


class Signal(Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass
class TradeSignal:
    symbol: str
    signal: Signal
    price: float
    zscore: float
    rsi: float
    reason: str
    atr: float = 0.0
    atr_multiplier: float = 2.0


def evaluate_signal(
    symbol: str,
    df: pd.DataFrame,
    config: StrategyConfig,
    trend: str | None = None,
) -> TradeSignal:
    """Évalue le signal de trading pour un symbole basé sur les indicateurs Mean Reversion.

    Logique :
    - Filtre volume : ratio volume/avg_volume >= seuil
    - Filtre tendance : BUY seulement en uptrend, SELL seulement en downtrend
    - BUY  : au moins 2 conditions sur 3 (Z-Score bas, sous Bollinger, RSI oversold)
    - SELL : Z-Score > seuil de sortie ET RSI > overbought (les deux requis)
    - HOLD : sinon
    """
    latest = df.iloc[-1]
    price = latest["close"]
    zscore = latest["zscore"]
    rsi = latest["rsi"]
    below_bb = latest["below_lower_bb"]

    # Extraire ATR (rétrocompatible)
    atr = latest.get("atr", 0.0)
    if pd.isna(atr):
        atr = 0.0

    def _hold(reason: str) -> TradeSignal:
        return TradeSignal(symbol, Signal.HOLD, price, zscore if not pd.isna(zscore) else 0.0,
                           rsi if not pd.isna(rsi) else 0.0, reason, atr=atr,
                           atr_multiplier=config.atr_multiplier)

    # Vérifier qu'on a assez de données
    if pd.isna(zscore) or pd.isna(rsi):
        return _hold("Données insuffisantes")

    # Filtre volume
    volume_ratio = latest.get("volume_ratio", float("nan"))
    if pd.notna(volume_ratio) and volume_ratio < config.volume_threshold:
        return _hold(f"Volume trop faible (ratio={volume_ratio:.2f} < {config.volume_threshold})")

    # Signal d'achat : au moins 2 conditions sur 3
    buy_conditions = [
        zscore <= config.z_entry_threshold,
        below_bb,
        rsi <= config.rsi_oversold,
    ]
    if sum(buy_conditions) >= 2:
        # Filtre tendance : bloquer BUY en downtrend
        if trend == "down":
            return _hold(f"BUY bloqué: downtrend (prix < SMA{config.sma_trend_period})")

        reason_parts = []
        if zscore <= config.z_entry_threshold:
            reason_parts.append(f"Z={zscore:.2f} <= {config.z_entry_threshold}")
        if below_bb:
            reason_parts.append("sous BB")
        if rsi <= config.rsi_oversold:
            reason_parts.append(f"RSI={rsi:.1f} <= {config.rsi_oversold}")
        reason = ", ".join(reason_parts)
        logger.info(f"🟢 BUY {symbol} @ {price:.2f} — {reason}")
        return TradeSignal(symbol, Signal.BUY, price, zscore, rsi, reason,
                           atr=atr, atr_multiplier=config.atr_multiplier)

    # Signal de vente : les deux conditions requises
    if zscore >= config.z_exit_threshold and rsi >= config.rsi_overbought:
        # Filtre tendance : bloquer SHORT en uptrend
        if trend == "up":
            return _hold(f"SELL bloqué: uptrend (prix > SMA{config.sma_trend_period})")

        reason = f"Z={zscore:.2f} >= {config.z_exit_threshold}, RSI={rsi:.1f} >= {config.rsi_overbought}"
        logger.info(f"🔴 SELL {symbol} @ {price:.2f} — {reason}")
        return TradeSignal(symbol, Signal.SELL, price, zscore, rsi, reason,
                           atr=atr, atr_multiplier=config.atr_multiplier)

    return _hold("Pas de signal clair")
