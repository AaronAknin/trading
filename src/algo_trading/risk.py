from alpaca.trading.client import TradingClient
from loguru import logger

from algo_trading.config import RiskConfig


class RiskManager:
    def __init__(self, trading_client: TradingClient, config: RiskConfig):
        self.client = trading_client
        self.config = config
        self.peak_equity: float | None = None

    def get_account_equity(self) -> float:
        account = self.client.get_account()
        return float(account.equity)

    def get_open_positions_count(self) -> int:
        positions = self.client.get_all_positions()
        return len(positions)

    def has_position(self, symbol: str) -> bool:
        try:
            self.client.get_open_position(symbol)
            return True
        except Exception:
            return False

    def has_pending_order(self, symbol: str) -> bool:
        """Vérifie s'il y a déjà un ordre en attente pour ce symbole."""
        orders = self.client.get_orders()
        return any(o.symbol == symbol for o in orders)

    def get_position_side(self, symbol: str) -> str | None:
        """Retourne 'long' ou 'short' si une position existe, None sinon."""
        try:
            pos = self.client.get_open_position(symbol)
            return pos.side
        except Exception:
            return None

    def compute_stop_loss_price_short(self, entry_price: float, atr: float = 0.0, atr_multiplier: float = 2.0) -> float:
        """Calcule le prix de stop-loss pour un short (au-dessus du prix d'entrée).

        Si ATR > 0 : entry + (ATR * multiplier). Sinon fallback sur % fixe.
        """
        if atr > 0:
            stop = entry_price + (atr * atr_multiplier)
            # Cap à max 10% de distance
            max_stop = entry_price * (1 + 0.10)
            stop = min(stop, max_stop)
            logger.debug(f"ATR stop-loss (short): {entry_price:.2f} + ({atr:.2f} * {atr_multiplier}) = {stop:.2f}")
            return stop
        return entry_price * (1 + self.config.stop_loss_pct)

    def compute_position_size(self, symbol: str, price: float) -> int:
        """Calcule le nombre d'actions à acheter selon la taille max de position."""
        equity = self.get_account_equity()
        max_value = equity * self.config.max_position_pct
        qty = int(max_value / price)
        logger.debug(f"{symbol}: position size = {qty} actions (max ${max_value:.0f} @ ${price:.2f})")
        return qty

    def can_open_position(self, symbol: str) -> bool:
        """Vérifie si on peut ouvrir une nouvelle position."""
        if self.has_position(symbol):
            logger.debug(f"{symbol}: position déjà ouverte, skip")
            return False

        if self.has_pending_order(symbol):
            logger.debug(f"{symbol}: ordre déjà en attente, skip")
            return False

        count = self.get_open_positions_count()
        pending_count = len(self.client.get_orders())
        total = count + pending_count
        if total >= self.config.max_positions:
            logger.warning(f"Max positions atteint ({count} ouvertes + {pending_count} en attente / {self.config.max_positions})")
            return False

        return True

    def check_drawdown(self) -> bool:
        """Vérifie si le drawdown max est dépassé. Retourne True si OK, False si stop."""
        equity = self.get_account_equity()

        if self.peak_equity is None or equity > self.peak_equity:
            self.peak_equity = equity

        drawdown = (self.peak_equity - equity) / self.peak_equity

        if drawdown >= self.config.max_drawdown_pct:
            logger.error(
                f"DRAWDOWN MAX ATTEINT: {drawdown:.1%} >= {self.config.max_drawdown_pct:.1%}. "
                f"Equity: ${equity:.2f}, Peak: ${self.peak_equity:.2f}"
            )
            return False

        if drawdown > self.config.max_drawdown_pct * 0.7:
            logger.warning(f"Drawdown élevé: {drawdown:.1%}")

        return True

    def compute_stop_loss_price(self, entry_price: float, atr: float = 0.0, atr_multiplier: float = 2.0) -> float:
        """Calcule le prix de stop-loss pour un long (en dessous du prix d'entrée).

        Si ATR > 0 : entry - (ATR * multiplier). Sinon fallback sur % fixe.
        """
        if atr > 0:
            stop = entry_price - (atr * atr_multiplier)
            # Cap à max 10% de distance
            max_stop = entry_price * (1 - 0.10)
            stop = max(stop, max_stop)
            logger.debug(f"ATR stop-loss (long): {entry_price:.2f} - ({atr:.2f} * {atr_multiplier}) = {stop:.2f}")
            return stop
        return entry_price * (1 - self.config.stop_loss_pct)
