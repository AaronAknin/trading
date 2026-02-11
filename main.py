import sys
import time
from datetime import datetime

from loguru import logger

from algo_trading.config import AppConfig, get_trading_client, get_data_client
from algo_trading.data import fetch_bars, compute_indicators, get_trend_filter
from algo_trading.strategy import evaluate_signal, Signal
from algo_trading.execution import OrderManager
from algo_trading.risk import RiskManager

# Configuration du logger
logger.remove()
logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss} | {level:<7} | {message}")
logger.add("trades.log", level="DEBUG", rotation="1 MB")

# Cache journalier pour les données de tendance (SMA 200)
_trend_cache: dict[str, dict] = {}
_trend_cache_date: str | None = None


def get_cached_trend(data_client, symbol: str, config: AppConfig) -> str | None:
    """Récupère la tendance depuis le cache (1 fetch daily par symbole par jour)."""
    global _trend_cache, _trend_cache_date

    if not config.strategy.use_trend_filter:
        return None

    today = datetime.now().strftime("%Y-%m-%d")
    if _trend_cache_date != today:
        _trend_cache = {}
        _trend_cache_date = today

    if symbol not in _trend_cache:
        _trend_cache[symbol] = get_trend_filter(
            data_client, symbol, config.strategy.sma_trend_period
        )

    trend_data = _trend_cache[symbol]
    return trend_data["trend"] if trend_data["valid"] else None


def run_scan(config: AppConfig, order_manager: OrderManager, risk_manager: RiskManager) -> None:
    """Exécute un scan complet : check marché → fetch data → signaux → exécution."""
    # Vérifier si le marché est ouvert
    clock = risk_manager.client.get_clock()
    if not clock.is_open:
        logger.info(f"Marché fermé. Prochaine ouverture: {clock.next_open}")
        return

    data_client = get_data_client(config.alpaca)

    if not risk_manager.check_drawdown():
        logger.error("Trading arrêté — drawdown max dépassé")
        return

    for symbol in config.strategy.symbols:
        try:
            # 1. Récupérer les données 15 min
            df = fetch_bars(data_client, symbol, lookback_days=config.strategy.lookback_period * 3)

            if len(df) < config.strategy.lookback_period:
                logger.warning(f"{symbol}: pas assez de données ({len(df)} barres)")
                continue

            # 2. Calculer les indicateurs (Z-Score, RSI, BB, Volume, ATR)
            df = compute_indicators(df, config.strategy)

            # 3. Récupérer la tendance (SMA 200 daily, caché 1x/jour)
            # Si le symbole a déjà une position, on passe trend=None
            # pour ne pas bloquer les signaux de sortie
            has_position = risk_manager.has_position(symbol)
            trend = None if has_position else get_cached_trend(data_client, symbol, config)

            # 4. Évaluer le signal
            signal = evaluate_signal(symbol, df, config.strategy, trend=trend)

            # 5. Exécuter si nécessaire
            if signal.signal != Signal.HOLD:
                order_manager.execute_signal(signal)

        except Exception as e:
            logger.error(f"Erreur pour {symbol}: {e}")


def main() -> None:
    config = AppConfig()
    trading_client = get_trading_client(config.alpaca)
    risk_manager = RiskManager(trading_client, config.risk)
    order_manager = OrderManager(trading_client, risk_manager)

    # Afficher l'état du compte
    account = trading_client.get_account()
    logger.info(f"Compte: ${float(account.equity):.2f} equity, ${float(account.buying_power):.2f} buying power")
    logger.info(f"Mode: {'PAPER' if config.alpaca.paper else 'LIVE'}")
    logger.info(f"Symboles: {len(config.strategy.symbols)} symboles")
    logger.info(f"Trend filter: {'ON (SMA ' + str(config.strategy.sma_trend_period) + ')' if config.strategy.use_trend_filter else 'OFF'}")
    logger.info(f"Scan toutes les {config.scan_interval_seconds}s")

    # Boucle principale
    while True:
        try:
            logger.info("--- Début du scan ---")
            run_scan(config, order_manager, risk_manager)
            logger.info(f"--- Scan terminé. Prochain dans {config.scan_interval_seconds}s ---")
            time.sleep(config.scan_interval_seconds)
        except KeyboardInterrupt:
            logger.info("Arrêt demandé par l'utilisateur")
            break
        except Exception as e:
            logger.error(f"Erreur inattendue: {e}")
            time.sleep(60)


if __name__ == "__main__":
    main()
