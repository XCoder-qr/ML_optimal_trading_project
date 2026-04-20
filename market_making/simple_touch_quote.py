from dataclasses import dataclass

import numpy as np
import polars as pl

from config import MarketConfig, StrategyConfig
from helpers import clip
from market_making.feature_engineering import _prepare_base


@dataclass
class Portfolio:
    inventory: int = 0
    cash: float = 0.0
    eod_liq_cost: float = 0.0

    def mtm(self, mid: float) -> dict:
        unreal = self.inventory * mid
        return {
            "inventory": self.inventory,
            "cash": self.cash,
            "unrealized_pnl": unreal,
            "realized_pnl": self.cash,
            "eod_liq_cost": self.eod_liq_cost,
            "mm_pnl": self.cash + unreal - self.eod_liq_cost,
            "total_pnl": self.cash + unreal,
        }

    def fill(self, side: str, qty: int, px: float) -> None:
        if qty <= 0:
            return
        signed = qty if side == "buy" else -qty if side == "sell" else None
        if signed is None:
            raise ValueError(f"Unknown fill side: {side}")
        self.inventory += signed
        self.cash -= signed * px

    def liquidate(self, mkt_cfg: MarketConfig, row: dict) -> None:
        inv = self.inventory
        if inv == 0:
            return

        if inv > 0:
            px = row["bid_px_00"] - mkt_cfg.tick_size * max(
                0, int(inv / max(1, row["bid_sz_00"])) - 1
            )
        else:
            px = row["ask_px_00"] + mkt_cfg.tick_size * max(
                0, int(abs(inv) / max(1, row["ask_sz_00"])) - 1
            )

        self.cash += inv * px
        self.eod_liq_cost += abs(float(row["mid"]) - px) * abs(inv)
        self.inventory = 0


@dataclass
class LiveQuote:
    side: str
    price: float | None = None
    qty: int = 0
    effective_front: float = 0.0
    active: bool = False

    def clear(self) -> None:
        self.price, self.qty, self.effective_front, self.active = None, 0, 0.0, False

    def set(self, px: float, qty: int, queue_size: float, front_coeff: float) -> None:
        if qty <= 0:
            self.clear()
            return
        self.price, self.qty, self.effective_front, self.active = (
            px,
            qty,
            front_coeff * queue_size,
            True,
        )

    def consume_front(self, trade_size: int) -> int:
        if not self.active or self.qty <= 0 or trade_size <= 0:
            return 0

        front = min(self.effective_front, trade_size)
        self.effective_front -= front
        remaining = max(0, trade_size - front)
        fill = min(self.qty, remaining)
        self.qty -= fill

        if self.qty == 0:
            self.clear()
        return fill


class SimpleQuoter:
    def __init__(self, mkt_cfg: MarketConfig, strat_cfg: StrategyConfig):
        self.mkt_cfg = mkt_cfg
        self.strat_cfg = strat_cfg

    def _session_frac(self, ts) -> float:
        t = ts.time() if hasattr(ts, "time") else ts
        open_s = (
            self.mkt_cfg.market_open.hour * 3600
            + self.mkt_cfg.market_open.minute * 60
            + self.mkt_cfg.market_open.second
        )
        close_s = (
            self.mkt_cfg.market_close.hour * 3600
            + self.mkt_cfg.market_close.minute * 60
            + self.mkt_cfg.market_close.second
        )
        now_s = t.hour * 3600 + t.minute * 60 + t.second
        return clip((now_s - open_s) / max(close_s - open_s, 1), 0.0, 1.0)

    def _size_scale(self, ts) -> float:
        frac = self._session_frac(ts)
        return clip(
            1.0 + (self.strat_cfg.eod_quote_size_mult - 1.0) * frac,
            0.05,
            5.0,
        )

    def sizes(self, inventory: int, ts) -> tuple[int, int]:
        scale = self._size_scale(ts)

        inv_ratio = np.tanh(
            inventory
            / self.strat_cfg.inventory_soft_limit_frac
            * self.strat_cfg.max_inventory
        )

        bid_qty = round(
            self.strat_cfg.base_quote_size * scale * clip(1.0 - inv_ratio, 0.0, 1.5)
        )
        ask_qty = round(
            self.strat_cfg.base_quote_size * scale * clip(1.0 + inv_ratio, 0.0, 1.5)
        )

        if inventory >= self.strat_cfg.max_inventory:
            bid_qty = 0
        if inventory <= -self.strat_cfg.max_inventory:
            ask_qty = 0

        return bid_qty, ask_qty

    def quotes(self, row: dict, inventory: int) -> tuple[float, float, int, int]:
        bid_qty, ask_qty = self.sizes(inventory, row["ts_event"])
        return row["bid_px_00"], row["ask_px_00"], bid_qty, ask_qty


class MarketMakingSimulator:
    def __init__(
        self,
        mkt_cfg: MarketConfig,
        strat_cfg: StrategyConfig,
        fill_model: str = "trade_through_haircut",
        seed: int | None = 12345,
    ):
        self.mkt_cfg = mkt_cfg
        self.strat_cfg = strat_cfg
        self.fill_model = fill_model
        self.rng = np.random.default_rng(seed)
        self.portfolio = Portfolio()
        self.bid_quote = LiveQuote("bid")
        self.ask_quote = LiveQuote("ask")
        self.quoter = SimpleQuoter(mkt_cfg, strat_cfg)

    def reset_quotes(self) -> None:
        self.bid_quote.clear()
        self.ask_quote.clear()

    def _should_requote(self, current: int, desired: int) -> bool:
        if current <= 0:
            return desired > 0
        rel = abs(desired - current) / max(current, 1)
        return rel >= self.strat_cfg.requote_min_size_rel_change

    def _update_quote(
        self, q: LiveQuote, px: float, qty: int, queue_size: float
    ) -> None:
        qty = max(0, qty)
        if qty == 0:
            q.clear()
            return
        if not q.active:
            q.set(px, qty, queue_size, self.mkt_cfg.size_threshold_coeff)
            return

        price_changed = abs(q.price - px) >= self.mkt_cfg.tick_size / 2.0
        size_changed = q.qty != qty and self._should_requote(q.qty, qty)
        if price_changed or size_changed:
            q.set(px, qty, queue_size, self.mkt_cfg.size_threshold_coeff)

    def _compute_fill_qty(
        self,
        q: LiveQuote,
        trade_size: int,
        visible_queue: int,
    ) -> int:
        if self.fill_model == "trade_through_haircut":
            fill = min(
                q.qty, int(np.floor(self.mkt_cfg.trade_through_alpha * trade_size))
            )
        elif self.fill_model == "probabilistic":
            hit = self.rng.random() < min(1.0, trade_size / max(1, visible_queue))
            fill = min(q.qty, trade_size) if hit else 0
        elif self.fill_model == "size_threshold_haircut":
            return q.consume_front(trade_size)
        else:
            return 0

        q.qty -= fill
        if q.qty == 0:
            q.clear()
        return fill

    def _process_fill(
        self, row: dict, prev_row: dict
    ) -> tuple[str | None, int, float | None, bool, bool]:
        if row["action"] != "T":
            return None, 0, None, False, False

        side, size = row["side"], row["size"]

        if side == "B" and self.ask_quote.active and self.ask_quote.qty > 0:
            fill = self._compute_fill_qty(self.ask_quote, size, prev_row["ask_sz_00"])
            return (
                ("sell", fill, self.ask_quote.price, False, True)
                if fill > 0
                else (None, 0, None, False, False)
            )

        if side == "A" and self.bid_quote.active and self.bid_quote.qty > 0:
            fill = self._compute_fill_qty(self.bid_quote, size, prev_row["bid_sz_00"])
            return (
                ("buy", fill, self.bid_quote.price, True, False)
                if fill > 0
                else (None, 0, None, False, False)
            )

        return None, 0, None, False, False

    def _snapshot(
        self,
        row: dict,
        day_date,
        fill_qty: int,
        fill_price: float | None,
        bid_filled: bool,
        ask_filled: bool,
    ) -> dict:
        mid = float(row["mid"])
        state = self.portfolio.mtm(mid)

        return {
            "ts_event": row["ts_event"],
            "date": day_date,
            "symbol": row["symbol"],
            "mid": mid,
            "spread": row.get("spread"),
            "queue_imbalance": row.get("queue_imbalance"),
            "bid_px_00": row["bid_px_00"],
            "ask_px_00": row["ask_px_00"],
            "bid_quote": self.bid_quote.price if self.bid_quote.active else None,
            "ask_quote": self.ask_quote.price if self.ask_quote.active else None,
            "bid_qty": self.bid_quote.qty if self.bid_quote.active else 0,
            "ask_qty": self.ask_quote.qty if self.ask_quote.active else 0,
            "bid_filled": bid_filled,
            "ask_filled": ask_filled,
            "fill_qty": fill_qty,
            "fill_price": fill_price,
            "bid_effective_front": (
                self.bid_quote.effective_front
                if self.bid_quote.active and self.fill_model == "size_threshold_haircut"
                else None
            ),
            "ask_effective_front": (
                self.ask_quote.effective_front
                if self.ask_quote.active and self.fill_model == "size_threshold_haircut"
                else None
            ),
            "terminal_liq": False,
            "pre_eod_inventory": state["inventory"],
            "pre_eod_cash": state["cash"],
            "pre_eod_unrealized_pnl": state["unrealized_pnl"],
            "overnight_gap_pnl": 0.0,
            **state,
        }

    def run(self, df: pl.DataFrame) -> pl.DataFrame:
        base = _prepare_base(self.mkt_cfg, self.strat_cfg, df)
        records = []

        for day_data in base.partition_by("date", maintain_order=True):
            self.reset_quotes()
            prev_row = None
            day_date = day_data["date"][0]

            for row in day_data.iter_rows(named=True):
                fill_qty, fill_price = 0, None
                bid_filled = ask_filled = False

                if prev_row is not None:
                    fill_side, fill_qty, fill_price, bid_filled, ask_filled = (
                        self._process_fill(row, prev_row)
                    )
                    if fill_side and fill_price is not None:
                        self.portfolio.fill(fill_side, fill_qty, fill_price)

                bid_px, ask_px, bid_qty, ask_qty = self.quoter.quotes(
                    row, self.portfolio.inventory
                )
                self._update_quote(self.bid_quote, bid_px, bid_qty, row["bid_sz_00"])
                self._update_quote(self.ask_quote, ask_px, ask_qty, row["ask_sz_00"])

                records.append(
                    self._snapshot(
                        row, day_date, fill_qty, fill_price, bid_filled, ask_filled
                    )
                )
                prev_row = row

            self.reset_quotes()
            last_row = day_data.tail(1).to_dicts()[0]

            if self.portfolio.inventory != 0:
                self.portfolio.liquidate(self.mkt_cfg, last_row)
                records[-1] = {
                    **records[-1],
                    **self.portfolio.mtm(last_row["mid"]),
                }

            records[-1]["terminal_liq"] = True

        return pl.DataFrame(records, infer_schema_length=None)


def simulate_strategy(
    mkt_cfg: MarketConfig,
    strat_cfg: StrategyConfig,
    df: pl.DataFrame,
    fill_model: str = "trade_through_haircut",
    seed: int | None = 12345,
) -> pl.DataFrame:
    return MarketMakingSimulator(
        mkt_cfg=mkt_cfg,
        strat_cfg=strat_cfg,
        fill_model=fill_model,
        seed=seed,
    ).run(df)
