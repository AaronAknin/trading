from dataclasses import dataclass, field

import pandas as pd
from loguru import logger

from algo_trading.config import StrategyConfig, RiskConfig
from algo_trading.data import compute_indicators, compute_sma
from algo_trading.strategy import evaluate_signal, Signal


@dataclass
class BacktestResult:
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    total_pnl: float = 0.0
    max_drawdown: float = 0.0
    trades: list[dict] = field(default_factory=list)

    @property
    def win_rate(self) -> float:
        return self.winning_trades / self.total_trades if self.total_trades > 0 else 0.0

    @property
    def avg_pnl(self) -> float:
        return self.total_pnl / self.total_trades if self.total_trades > 0 else 0.0

    def summary(self) -> str:
        return (
            f"=== Résultats du Backtest ===\n"
            f"Trades: {self.total_trades} (W: {self.winning_trades}, L: {self.losing_trades})\n"
            f"Win Rate: {self.win_rate:.1%}\n"
            f"PnL Total: ${self.total_pnl:.2f}\n"
            f"PnL Moyen: ${self.avg_pnl:.2f}\n"
            f"Max Drawdown: {self.max_drawdown:.1%}"
        )


def _build_trend_series(daily_df: pd.DataFrame, sma_period: int) -> pd.Series:
    """Construit une série de tendance ('up'/'down') à partir de barres journalières."""
    daily = daily_df.copy()
    daily["sma"] = compute_sma(daily["close"], sma_period)
    daily["trend"] = daily.apply(
        lambda row: "up" if row["close"] > row["sma"] else "down"
        if pd.notna(row["sma"]) else None,
        axis=1,
    )
    return daily["trend"]


def _get_trend_for_date(trend_series: pd.Series | None, bar_index) -> str | None:
    """Trouve la tendance daily la plus récente pour une barre intraday."""
    if trend_series is None:
        return None

    # Extraire la date de la barre
    if hasattr(bar_index, "date"):
        bar_date = bar_index.date()
    else:
        bar_date = bar_index

    # Trouver la tendance daily <= cette date
    for i in range(len(trend_series) - 1, -1, -1):
        idx = trend_series.index[i]
        idx_date = idx.date() if hasattr(idx, "date") else idx
        if idx_date <= bar_date:
            return trend_series.iloc[i]

    return None


def backtest(
    df: pd.DataFrame,
    symbol: str,
    strategy_config: StrategyConfig,
    risk_config: RiskConfig,
    initial_capital: float = 100_000.0,
    daily_df: pd.DataFrame | None = None,
) -> BacktestResult:
    """Backtest de la stratégie Mean Reversion sur des données historiques.

    Args:
        df: DataFrame OHLCV (barres 15 min ou journalières)
        symbol: Symbole à backtester
        strategy_config: Config de la stratégie
        risk_config: Config de gestion du risque
        initial_capital: Capital initial
        daily_df: DataFrame journalier optionnel pour le filtre SMA 200
    """
    df = compute_indicators(df.copy(), strategy_config)
    result = BacktestResult()

    # Préparer le filtre de tendance si daily_df fourni
    trend_series = None
    if daily_df is not None and strategy_config.use_trend_filter:
        trend_series = _build_trend_series(daily_df, strategy_config.sma_trend_period)

    capital = initial_capital
    peak_capital = initial_capital
    position_qty = 0
    entry_price = 0.0
    entry_atr = 0.0

    lookback = max(strategy_config.lookback_period, strategy_config.rsi_period)

    for i in range(lookback, len(df)):
        window = df.iloc[: i + 1]

        # Déterminer la tendance pour cette barre
        trend = _get_trend_for_date(trend_series, df.index[i])

        signal = evaluate_signal(symbol, window, strategy_config, trend=trend)
        price = signal.price

        # Pas en position → chercher un BUY
        if position_qty == 0 and signal.signal == Signal.BUY:
            max_value = capital * risk_config.max_position_pct
            position_qty = int(max_value / price)
            if position_qty > 0:
                entry_price = price
                entry_atr = signal.atr
                capital -= position_qty * price

        # En position → chercher un SELL ou vérifier stop-loss
        elif position_qty > 0:
            # Stop-loss adaptatif (ATR) ou fixe
            if entry_atr > 0:
                stop_price = entry_price - (entry_atr * strategy_config.atr_multiplier)
                # Cap à 10% max
                stop_price = max(stop_price, entry_price * 0.90)
            else:
                stop_price = entry_price * (1 - risk_config.stop_loss_pct)

            if signal.signal == Signal.SELL or price <= stop_price:
                pnl = (price - entry_price) * position_qty
                capital += position_qty * price
                result.total_trades += 1
                result.total_pnl += pnl

                if pnl > 0:
                    result.winning_trades += 1
                else:
                    result.losing_trades += 1

                if price <= stop_price:
                    reason = f"Stop-loss ({'ATR' if entry_atr > 0 else 'fixe'})"
                else:
                    reason = signal.reason

                result.trades.append({
                    "date": df.index[i],
                    "entry": entry_price,
                    "exit": price,
                    "qty": position_qty,
                    "pnl": pnl,
                    "reason": reason,
                })

                position_qty = 0
                entry_price = 0.0
                entry_atr = 0.0

        # Suivi du drawdown
        total_value = capital + position_qty * price
        if total_value > peak_capital:
            peak_capital = total_value
        drawdown = (peak_capital - total_value) / peak_capital
        if drawdown > result.max_drawdown:
            result.max_drawdown = drawdown

    # Fermer la position ouverte à la fin
    if position_qty > 0:
        final_price = df["close"].iloc[-1]
        pnl = (final_price - entry_price) * position_qty
        result.total_trades += 1
        result.total_pnl += pnl
        if pnl > 0:
            result.winning_trades += 1
        else:
            result.losing_trades += 1
        result.trades.append({
            "date": df.index[-1],
            "entry": entry_price,
            "exit": final_price,
            "qty": position_qty,
            "pnl": pnl,
            "reason": "Fin du backtest",
        })

    logger.info(result.summary())
    return result
