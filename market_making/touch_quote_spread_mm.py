from dataclasses import dataclass

import numpy as np
import polars as pl

from config import MarketConfig, StrategyConfig
from helpers import clip, ceil_to_tick, floor_to_tick, round_to_tick
from market_making.feature_engineering import _prepare_base


class SessionClock:
    def __init__(self, mkt_cfg: MarketConfig, strat_cfg: StrategyConfig):
        self.mkt_cfg = mkt_cfg
        self.strat_cfg = strat_cfg

    @staticmethod
    def _secs(x) -> int:
        t = x.time() if hasattr(x, "time") else x
        return t.hour * 3600 + t.minute * 60 + t.second

    def elapsed_frac(self, ts) -> float:
        open_s = self._secs(self.mkt_cfg.market_open)
        close_s = self._secs(self.mkt_cfg.market_close)
        return clip((self._secs(ts) - open_s) / max(close_s - open_s, 1), 0.0, 1.0)

    def seconds_to_close(self, ts) -> int:
        return max(0, self._secs(self.mkt_cfg.market_close) - self._secs(ts))

    def lambda_t(self, ts) -> float:
        return 1.0 + (self.strat_cfg.eod_skew_mult - 1.0) * self.elapsed_frac(ts)

    def quote_size_scale(self, ts) -> float:
        return 1.0 + (self.strat_cfg.eod_quote_size_mult - 1.0) * self.elapsed_frac(ts)


@dataclass
class Portfolio:
    inventory: int = 0
    cash: float = 0.0
    eod_liq_cost: float = 0.0

    def apply_fill(self, cash_delta: float, inv_delta: int) -> None:
        self.cash += cash_delta
        self.inventory += inv_delta

    def mark_to_market(self, mid: float) -> dict:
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

    def liquidate(self, mkt_cfg: MarketConfig, row: dict) -> None:
        inv = self.inventory
        if inv == 0:
            return

        if inv > 0:
            touch_sz = max(1, row["bid_sz_00"])
            px = row["bid_px_00"] - mkt_cfg.tick_size * max(0, int(inv / touch_sz) - 1)
        else:
            touch_sz = max(1, row["ask_sz_00"])
            px = row["ask_px_00"] + mkt_cfg.tick_size * max(
                0, int(abs(inv) / touch_sz) - 1
            )

        self.cash += inv * px
        self.eod_liq_cost += abs(row["mid"] - px) * abs(inv)
        self.inventory = 0


@dataclass
class LiveQuote:
    side: str
    price: float | None = None
    qty: int = 0
    effective_front: float = 0.0

    @property
    def active(self) -> bool:
        return self.price is not None and self.qty > 0

    def cancel(self) -> None:
        self.price, self.qty, self.effective_front = None, 0, 0.0

    def submit(
        self,
        price: float,
        qty: int,
        row: dict,
        mkt_cfg: MarketConfig,
        fill_model: str,
    ) -> None:
        if qty <= 0:
            self.cancel()
            return
        self.price = price
        self.qty = qty
        if fill_model == "size_threshold_haircut":
            touch_sz = row["bid_sz_00"] if self.side == "bid" else row["ask_sz_00"]
            self.effective_front = mkt_cfg.size_threshold_coeff * touch_sz
        else:
            self.effective_front = 0.0

    def consume_front(self, trade_size: int) -> int:
        if not self.active or trade_size <= 0:
            return 0
        front = min(self.effective_front, float(trade_size))
        self.effective_front -= front
        remain = trade_size - int(front)
        if remain <= 0:
            return 0
        fill = min(self.qty, remain)
        self.qty -= fill
        if self.qty == 0:
            self.cancel()
        return int(fill)


class QuotePolicy:
    def __init__(self, mkt_cfg: MarketConfig, strat_cfg: StrategyConfig):
        self.mkt_cfg = mkt_cfg
        self.strat_cfg = strat_cfg
        self.clock = SessionClock(mkt_cfg, strat_cfg)

    def inventory_zone(self, inventory: int) -> str:
        caution = max(
            1, round(self.strat_cfg.inv_caution_frac * self.strat_cfg.max_inventory)
        )
        unwind = max(
            caution,
            round(self.strat_cfg.inv_unwind_frac * self.strat_cfg.max_inventory),
        )
        inv_abs = abs(inventory)
        if inv_abs >= self.strat_cfg.max_inventory:
            return "lockout"
        if inv_abs >= unwind:
            return "unwind"
        if inv_abs >= caution:
            return "caution"
        return "normal"

    def _apply_inventory_zone(
        self, inventory: int, bqty: int, aqty: int
    ) -> tuple[int, int]:
        zone = self.inventory_zone(inventory)

        if zone == "normal":
            return bqty, aqty

        if zone == "caution":
            same = self.strat_cfg.caution_same_side_mult
            reduce = self.strat_cfg.caution_reduce_side_mult
            if inventory > 0:
                bqty = np.floor(bqty * same)
                aqty = max(aqty, np.ceil(aqty * reduce))
            elif inventory < 0:
                aqty = np.floor(aqty * same)
                bqty = max(bqty, np.ceil(bqty * reduce))
            return max(0, int(bqty)), max(0, int(aqty))

        if zone == "unwind":
            if inventory > 0:
                return 0, aqty
            if inventory < 0:
                return bqty, 0
            return bqty, aqty

        if inventory > 0:
            return 0, max(0, aqty)
        if inventory < 0:
            return max(0, bqty), 0
        return bqty, aqty

    def _apply_close_policy(
        self, inventory: int, ts_event, bqty: int, aqty: int
    ) -> tuple[int, int]:
        secs_left = self.clock.seconds_to_close(ts_event)

        if secs_left <= self.strat_cfg.no_new_inventory_before_close_secs:
            if inventory > 0:
                return 0, aqty
            if inventory < 0:
                return bqty, 0
            return 0, 0

        if secs_left <= self.strat_cfg.reduce_only_before_close_secs:
            if inventory > 0:
                return 0, aqty
            if inventory < 0:
                return bqty, 0

        return bqty, aqty

    def touch_quote_sizes(self, inventory: int, qty_scale: float) -> tuple[int, int]:
        qty_scale = clip(qty_scale, 0.05, 5.0)

        inv_ratio = np.tanh(
            inventory
            / max(
                self.strat_cfg.inventory_soft_limit_frac * self.strat_cfg.max_inventory,
                1,
            )
        )
        bqty = round(self.strat_cfg.base_quote_size * (1.0 - inv_ratio) * qty_scale)
        aqty = round(self.strat_cfg.base_quote_size * (1.0 + inv_ratio) * qty_scale)

        if inventory >= self.strat_cfg.max_inventory:
            bqty = 0
        if inventory <= -self.strat_cfg.max_inventory:
            aqty = 0

        return self._apply_inventory_zone(inventory, bqty, aqty)

    def _state_quotes(
        self,
        row: dict,
        inventory: int,
        lambda_t: float,
        qty_scale: float,
    ) -> tuple[float, float, int, int]:
        soft_limit = (
            self.strat_cfg.inventory_soft_limit_frac * self.strat_cfg.max_inventory
        )
        inv_ratio_abs = min(abs(inventory) / max(soft_limit, 1), 2.0)

        raw_skew = (
            inventory
            * self.strat_cfg.inventory_skew_ticks_per_share
            * self.mkt_cfg.tick_size
            * lambda_t
        )
        max_skew = self.strat_cfg.max_skew_ticks * self.mkt_cfg.tick_size
        inv_skew = clip(raw_skew, -max_skew, max_skew)

        reservation = row["fair_price"] - inv_skew
        half_spread = row["half_spread"] * (
            1.0 + self.strat_cfg.inventory_widen_mult * inv_ratio_abs
        )

        best_bid, best_ask = row["bid_px_00"], row["ask_px_00"]
        if self.strat_cfg.passive_only:
            bq = floor_to_tick(
                min(reservation - half_spread, best_bid), self.mkt_cfg.tick_size
            )
            aq = ceil_to_tick(
                max(reservation + half_spread, best_ask), self.mkt_cfg.tick_size
            )
        else:
            bq = round_to_tick(reservation - half_spread, self.mkt_cfg.tick_size)
            aq = round_to_tick(reservation + half_spread, self.mkt_cfg.tick_size)

        bq = min(bq, aq - self.mkt_cfg.tick_size)
        aq = max(aq, bq + self.mkt_cfg.tick_size)

        tb, ta = self.touch_quote_sizes(inventory, qty_scale)
        bid_at_touch = abs(bq - best_bid) < self.strat_cfg.quote_tolerance_ticks / 2.0
        ask_at_touch = abs(aq - best_ask) < self.strat_cfg.quote_tolerance_ticks / 2.0

        return (
            best_bid,
            best_ask,
            (tb if bid_at_touch else 0),
            (ta if ask_at_touch else 0),
        )

    def desired_quotes(
        self,
        row: dict,
        inventory: int,
        ts_event,
        naive_mode: bool,
    ) -> tuple[float, float, int, int, float]:
        qty_scale = self.clock.quote_size_scale(ts_event)
        lambda_t = self.clock.lambda_t(ts_event)

        if naive_mode:
            bq, aq = row["bid_px_00"], row["ask_px_00"]
            bqty, aqty = self.touch_quote_sizes(inventory, qty_scale)
        else:
            bq, aq, bqty, aqty = self._state_quotes(row, inventory, lambda_t, qty_scale)

        bqty, aqty = self._apply_close_policy(inventory, ts_event, bqty, aqty)
        return bq, aq, bqty, aqty, lambda_t


class FillEngine:
    VALID_MODELS = {"trade_through_haircut", "probabilistic", "size_threshold_haircut"}

    def __init__(
        self, mkt_cfg: MarketConfig, fill_model: str, seed: int | None = 12345
    ):
        if fill_model not in self.VALID_MODELS:
            raise ValueError(f"Unsupported fill_model={fill_model}")
        self.mkt_cfg = mkt_cfg
        self.fill_model = fill_model
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def should_requote_size(
        current_qty: int, desired_qty: int, threshold: float
    ) -> bool:
        if current_qty <= 0:
            return desired_qty > 0
        return abs(desired_qty - current_qty) / max(current_qty, 1) >= threshold

    def update_live_quote(
        self,
        q: LiveQuote,
        desired_price: float,
        desired_qty: int,
        row: dict,
        strat_cfg: StrategyConfig,
    ) -> None:
        desired_qty = max(0, int(desired_qty))
        if desired_qty == 0:
            q.cancel()
            return

        if (
            not q.active
            or abs(q.price - desired_price) >= self.mkt_cfg.tick_size / 2.0
            or (
                q.qty != desired_qty
                and self.should_requote_size(
                    q.qty, desired_qty, strat_cfg.requote_min_size_rel_change
                )
            )
        ):
            q.cancel()
            q.submit(desired_price, desired_qty, row, self.mkt_cfg, self.fill_model)

    def _fill_qty(self, q: LiveQuote, trade_size: int, visible_size: int) -> int:
        if self.fill_model == "trade_through_haircut":
            fq = min(q.qty, np.floor(self.mkt_cfg.trade_through_alpha * trade_size))
        elif self.fill_model == "probabilistic":
            fq = (
                min(q.qty, trade_size)
                if self.rng.random() < min(1.0, trade_size / max(1, visible_size))
                else 0
            )
        else:
            return q.consume_front(trade_size)

        q.qty -= int(fq)
        if q.qty == 0:
            q.cancel()
        return int(fq)

    def process_fill(
        self,
        row: dict,
        prev_row: dict,
        bid_live: LiveQuote,
        ask_live: LiveQuote,
    ) -> tuple[float, int, int, float | None, bool, bool]:
        if row["action"] != "T":
            return 0.0, 0, 0, None, False, False

        trade_size, side = int(row["size"]), row["side"]
        q, touch_px, cash_sign, inv_sign, bid_filled, ask_filled = (
            (ask_live, prev_row["ask_px_00"], +1, -1, False, True)
            if side == "B"
            else (bid_live, prev_row["bid_px_00"], -1, +1, True, False)
            if side == "A"
            else (None, None, 0, 0, False, False)
        )
        if q is None or not q.active or q.qty <= 0:
            return 0.0, 0, 0, None, False, False

        fill_price = float(q.price)
        at_touch = abs(fill_price - float(touch_px)) < self.mkt_cfg.tick_size / 2.0
        if not at_touch:
            return 0.0, 0, 0, None, False, False

        visible = prev_row["ask_sz_00"] if side == "B" else prev_row["bid_sz_00"]
        fq = self._fill_qty(q, trade_size, int(visible))
        if fq <= 0:
            return 0.0, 0, 0, None, False, False

        return (
            cash_sign * fq * fill_price,
            inv_sign * fq,
            fq,
            fill_price,
            bid_filled,
            ask_filled,
        )


class MarketMakingSimulator:
    def __init__(
        self,
        mkt_cfg: MarketConfig,
        strat_cfg: StrategyConfig,
        fill_model: str = "trade_through_haircut",
        naive_mode: bool = False,
        seed: int | None = 12345,
    ):
        self.mkt_cfg = mkt_cfg
        self.strat_cfg = strat_cfg
        self.naive_mode = naive_mode
        self.portfolio = Portfolio()
        self.policy = QuotePolicy(mkt_cfg, strat_cfg)
        self.fills = FillEngine(mkt_cfg, fill_model, seed)

    def _record(
        self,
        row: dict,
        day_date,
        bid_live: LiveQuote,
        ask_live: LiveQuote,
        bq_des: float,
        aq_des: float,
        bqty_des: int,
        aqty_des: int,
        lambda_t: float,
        fill_qty: int,
        fill_price: float | None,
        bid_filled: bool,
        ask_filled: bool,
    ) -> dict:
        state = self.portfolio.mark_to_market(float(row["mid"]))
        return {
            "ts_event": row["ts_event"],
            "date": day_date,
            "symbol": row["symbol"],
            "mid": float(row["mid"]),
            "spread": row.get("spread"),
            "queue_imbalance": row.get("queue_imbalance"),
            "bid_px_00": row["bid_px_00"],
            "ask_px_00": row["ask_px_00"],
            "bid_quote": bid_live.price if bid_live.active else None,
            "ask_quote": ask_live.price if ask_live.active else None,
            "bid_qty": bid_live.qty if bid_live.active else 0,
            "ask_qty": ask_live.qty if ask_live.active else 0,
            "bid_desired_quote": bq_des if bqty_des > 0 else None,
            "ask_desired_quote": aq_des if aqty_des > 0 else None,
            "bid_desired_qty": bqty_des,
            "ask_desired_qty": aqty_des,
            "bid_effective_front": bid_live.effective_front
            if bid_live.active and self.fills.fill_model == "size_threshold_haircut"
            else None,
            "ask_effective_front": ask_live.effective_front
            if ask_live.active and self.fills.fill_model == "size_threshold_haircut"
            else None,
            "bid_filled": bid_filled,
            "ask_filled": ask_filled,
            "fill_qty": fill_qty,
            "fill_price": fill_price,
            "terminal_liq": False,
            "pre_eod_inventory": state["inventory"],
            "pre_eod_cash": state["cash"],
            "pre_eod_unrealized_pnl": state["unrealized_pnl"],
            "lambda_t": lambda_t,
            "naive_mode": self.naive_mode,
            "overnight_gap_pnl": 0.0,
            **state,
        }

    def _apply_liq(self, last_row: dict, records: list[dict], terminal: bool) -> None:
        self.portfolio.liquidate(self.mkt_cfg, last_row)
        liq_state = {
            "inventory": 0,
            "cash": self.portfolio.cash,
            "unrealized_pnl": 0.0,
            "realized_pnl": self.portfolio.cash,
            "eod_liq_cost": self.portfolio.eod_liq_cost,
            "mm_pnl": self.portfolio.cash - self.portfolio.eod_liq_cost,
            "total_pnl": self.portfolio.cash,
        }
        rec = {
            **records[-1],
            **liq_state,
            "bid_filled": False,
            "ask_filled": False,
            "fill_qty": 0,
            "fill_price": None,
            "terminal_liq": terminal,
        }
        if terminal:
            records.append(rec)
        else:
            records[-1] = rec

    def run(self, df: pl.DataFrame) -> pl.DataFrame:
        base = _prepare_base(self.mkt_cfg, self.strat_cfg, df, self.naive_mode)
        records, last_row = [], None

        for day_data in base.partition_by("date", maintain_order=True):
            day_date = day_data["date"][0]
            bid_live, ask_live = LiveQuote("bid"), LiveQuote("ask")
            prev_row = None

            for row in day_data.iter_rows(named=True):
                fill_qty = 0
                fill_price = None
                bid_filled = ask_filled = False

                if prev_row is not None:
                    cash_d, inv_d, fill_qty, fill_price, bid_filled, ask_filled = (
                        self.fills.process_fill(row, prev_row, bid_live, ask_live)
                    )
                    self.portfolio.apply_fill(cash_d, inv_d)

                bq, aq, bqty, aqty, lambda_t = self.policy.desired_quotes(
                    row=row,
                    inventory=self.portfolio.inventory,
                    ts_event=row["ts_event"],
                    naive_mode=self.naive_mode,
                )

                self.fills.update_live_quote(bid_live, bq, bqty, row, self.strat_cfg)
                self.fills.update_live_quote(ask_live, aq, aqty, row, self.strat_cfg)

                records.append(
                    self._record(
                        row,
                        day_date,
                        bid_live,
                        ask_live,
                        bq,
                        aq,
                        bqty,
                        aqty,
                        lambda_t,
                        fill_qty,
                        fill_price,
                        bid_filled,
                        ask_filled,
                    )
                )
                prev_row = row

            last_row = day_data.tail(1).to_dicts()[0]
            bid_live.cancel()
            ask_live.cancel()

            if self.portfolio.inventory != 0:
                self._apply_liq(last_row, records, terminal=False)

        if last_row is not None:
            self._apply_liq(last_row, records, terminal=True)

        return pl.DataFrame(records, infer_schema_length=None)


def simulate_strategy(
    mkt_cfg: MarketConfig,
    strat_cfg: StrategyConfig,
    df: pl.DataFrame,
    fill_model: str = "trade_through_haircut",
    naive_mode: bool = False,
    seed: int | None = 12345,
) -> pl.DataFrame:
    return MarketMakingSimulator(
        mkt_cfg=mkt_cfg,
        strat_cfg=strat_cfg,
        fill_model=fill_model,
        naive_mode=naive_mode,
        seed=seed,
    ).run(df)
