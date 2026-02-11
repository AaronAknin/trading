from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
import os

from alpaca.trading.client import TradingClient
from alpaca.data.historical import StockHistoricalDataClient

# Charger .env depuis la racine du projet
load_dotenv(Path(__file__).resolve().parents[2] / ".env")


@dataclass
class AlpacaConfig:
    api_key: str = field(default_factory=lambda: os.environ["ALPACA_API_KEY"])
    secret_key: str = field(default_factory=lambda: os.environ["ALPACA_SECRET_KEY"])
    paper: bool = True


@dataclass
class StrategyConfig:
    """Paramètres de la stratégie Mean Reversion."""

    symbols: list[str] = field(default_factory=lambda: [
        # ETFs majeurs
        "SPY", "QQQ", "IWM", "DIA",
        # Tech
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "NFLX",
        "AMD", "INTC", "CRM", "ADBE", "ORCL", "CSCO", "AVGO", "QCOM",
        "TXN", "AMAT", "MU", "NOW", "SNOW", "UBER", "SHOP", "SQ",
        "PANW", "CRWD", "ZS", "DDOG", "NET", "PLTR", "MRVL", "KLAC",
        # Finance
        "JPM", "BAC", "WFC", "GS", "MS", "C", "BLK", "SCHW",
        "V", "MA", "AXP", "COF",
        # Santé
        "UNH", "JNJ", "PFE", "ABBV", "MRK", "LLY", "TMO", "ABT",
        "BMY", "AMGN", "GILD", "ISRG", "MDT", "DHR",
        # Consommation
        "DIS", "NKE", "SBUX", "MCD", "HD", "LOW", "TGT", "COST",
        "WMT", "PG", "KO", "PEP", "CL", "EL",
        # Industrie & Énergie
        "BA", "CAT", "HON", "GE", "RTX", "LMT", "DE", "UPS",
        "XOM", "CVX", "COP", "SLB", "EOG",
        # Telecom & Media
        "T", "VZ", "CMCSA", "TMUS",
        # Autres large-caps
        "PYPL", "IBM", "INTU", "ADP", "FIS", "ABNB", "RIVN",
    ])
    lookback_period: int = 20  # jours pour calculer la moyenne/écart-type
    z_entry_threshold: float = -1.5  # Z-score pour signal d'achat (était -2.0)
    z_exit_threshold: float = 0.5  # Z-score pour signal de sortie (était 0.0)
    rsi_period: int = 14
    rsi_oversold: float = 35.0  # un peu moins strict (était 30.0)
    rsi_overbought: float = 70.0
    bollinger_std: float = 2.0  # nombre d'écarts-types pour Bollinger
    # Volume filter
    volume_avg_period: int = 20  # période pour la moyenne de volume
    volume_threshold: float = 1.0  # ratio min volume/avg_volume pour trader
    # ATR stop-loss adaptatif
    atr_period: int = 14  # période pour l'Average True Range
    atr_multiplier: float = 2.0  # stop-loss = entry ± (ATR * multiplier)
    # Trend filter (SMA sur barres journalières)
    sma_trend_period: int = 200  # SMA 200 jours
    use_trend_filter: bool = True  # activer/désactiver le filtre de tendance


@dataclass
class RiskConfig:
    """Paramètres de gestion du risque."""

    max_position_pct: float = 0.02  # 2% max du portfolio par position
    stop_loss_pct: float = 0.03  # stop-loss fallback (ATR prioritaire)
    max_positions: int = 50  # pas de limite pratique, on prend tout ce qui est bon
    max_drawdown_pct: float = 0.10  # arrêt si drawdown > 10%


@dataclass
class AppConfig:
    alpaca: AlpacaConfig = field(default_factory=AlpacaConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    scan_interval_seconds: int = 60  # 1 minute entre chaque scan


def get_trading_client(config: AlpacaConfig) -> TradingClient:
    return TradingClient(config.api_key, config.secret_key, paper=config.paper)


def get_data_client(config: AlpacaConfig) -> StockHistoricalDataClient:
    return StockHistoricalDataClient(config.api_key, config.secret_key)
