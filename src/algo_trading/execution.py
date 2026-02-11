from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, StopLossRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass
from loguru import logger

from algo_trading.risk import RiskManager
from algo_trading.strategy import TradeSignal, Signal


class OrderManager:
    def __init__(self, trading_client: TradingClient, risk_manager: RiskManager):
        self.client = trading_client
        self.risk = risk_manager

    def execute_signal(self, signal: TradeSignal) -> None:
        """Exécute un signal de trading en respectant les règles de risque."""
        if signal.signal == Signal.HOLD:
            return

        if signal.signal == Signal.BUY:
            self._close_if_opposite(signal.symbol, "short")
            self._open_long(signal)
        elif signal.signal == Signal.SELL:
            self._close_if_opposite(signal.symbol, "long")
            self._open_short(signal)

    def _cancel_stop_orders(self, symbol: str) -> None:
        """Annule tous les ordres stop pendants pour un symbole."""
        orders = self.client.get_orders()
        for order in orders:
            if order.symbol == symbol and order.order_type == "stop":
                self.client.cancel_order_by_id(order.id)
                logger.debug(f"Stop-loss annulé pour {symbol} (id: {order.id})")

    def _close_if_opposite(self, symbol: str, expected_side: str) -> None:
        """Ferme la position si elle est du côté opposé au nouveau signal."""
        side = self.risk.get_position_side(symbol)
        if side == expected_side:
            try:
                self.client.close_position(symbol)
                logger.info(f"POSITION {expected_side.upper()} FERMÉE {symbol}")
                self._cancel_stop_orders(symbol)
            except Exception as e:
                logger.error(f"Erreur fermeture {expected_side} {symbol}: {e}")

    def _open_long(self, signal: TradeSignal) -> None:
        if not self.risk.can_open_position(signal.symbol):
            return

        qty = self.risk.compute_position_size(signal.symbol, signal.price)
        if qty <= 0:
            logger.warning(f"{signal.symbol}: quantité calculée = 0, skip")
            return

        stop_price = round(self.risk.compute_stop_loss_price(
            signal.price, atr=signal.atr, atr_multiplier=signal.atr_multiplier
        ), 2)

        try:
            order_req = MarketOrderRequest(
                symbol=signal.symbol,
                qty=qty,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.DAY,
                order_class=OrderClass.OTO,
                stop_loss=StopLossRequest(stop_price=stop_price),
            )
            order = self.client.submit_order(order_req)
            logger.info(
                f"LONG {signal.symbol} x{qty} + stop-loss @ ${stop_price:.2f} "
                f"soumis (id: {order.id})"
            )

        except Exception as e:
            logger.error(f"Erreur ouverture long {signal.symbol}: {e}")

    def _open_short(self, signal: TradeSignal) -> None:
        if not self.risk.can_open_position(signal.symbol):
            return

        qty = self.risk.compute_position_size(signal.symbol, signal.price)
        if qty <= 0:
            logger.warning(f"{signal.symbol}: quantité calculée = 0, skip")
            return

        stop_price = round(self.risk.compute_stop_loss_price_short(
            signal.price, atr=signal.atr, atr_multiplier=signal.atr_multiplier
        ), 2)

        try:
            order_req = MarketOrderRequest(
                symbol=signal.symbol,
                qty=qty,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.DAY,
                order_class=OrderClass.OTO,
                stop_loss=StopLossRequest(stop_price=stop_price),
            )
            order = self.client.submit_order(order_req)
            logger.info(
                f"SHORT {signal.symbol} x{qty} + stop-loss @ ${stop_price:.2f} "
                f"soumis (id: {order.id})"
            )

        except Exception as e:
            logger.error(f"Erreur ouverture short {signal.symbol}: {e}")
