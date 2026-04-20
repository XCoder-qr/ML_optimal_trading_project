from dataclasses import dataclass

import numpy as np
import polars as pl

from config import MarketConfig, StrategyConfig
from helpers import clip
from market_making.feature_engineering import _prepare_base


class SessionClock:
    def __init__(self, mkt_cfg: MarketConfig):
        self.mkt_cfg = mkt_cfg

    @staticmethod
    def _secs(ts) -> int:
        t = ts.time() if hasattr(ts, "time") else ts
        return t.hour * 3600 + t.minute * 60 + t.second

    def elapsed_frac(self, ts) -> float:
        open_s = self._secs(self.mkt_cfg.market_open)
        close_s = self._secs(self.mkt_cfg.market_close)
        return clip((self._secs(ts) - open_s) / max(close_s - open_s, 1), 0.0, 1.0)

    def seconds_to_close(self, ts) -> int:
        return max(0, self._secs(self.mkt_cfg.market_close) - self._secs(ts))

    def quote_size_scale(self, strat_cfg: StrategyConfig, ts) -> float:
        frac = self.elapsed_frac(ts)
        return 1.0 + (strat_cfg.eod_quote_size_mult - 1.0) * frac


@dataclass
class Portfolio:
    inventory: int = 0
    cash: float = 0.0
    eod_liq_cost: float = 0.0

    def state(self, mid: float) -> dict:
        unrealized = self.inventory * mid
        return {
            "inventory": self.inventory,
            "cash": self.cash,
            "unrealized_pnl": unrealized,
            "realized_pnl": self.cash,
            "eod_liq_cost": self.eod_liq_cost,
            "mm_pnl": self.cash + unrealized - self.eod_liq_cost,
            "total_pnl": self.cash + unrealized,
        }

    def apply_cash_inventory_delta(self, cash_delta: float, inv_delta: int) -> None:
        self.cash += cash_delta
        self.inventory += inv_delta

    def liquidation_price(self, mkt_cfg: MarketConfig, row: dict) -> float:
        if self.inventory > 0:
            sz = max(1, row["bid_sz_00"])
            return row["bid_px_00"] - mkt_cfg.tick_size * max(
                0, int(self.inventory / sz) - 1
            )
        sz = max(1, int(row["ask_sz_00"]))
        return row["ask_px_00"] + mkt_cfg.tick_size * max(
            0, int(abs(self.inventory) / sz) - 1
        )

    def liquidate(self, mkt_cfg: MarketConfig, row: dict) -> None:
        if self.inventory == 0:
            return
        px = self.liquidation_price(mkt_cfg, row)
        self.eod_liq_cost += abs(row["mid"] - px) * abs(self.inventory)
        self.cash += self.inventory * px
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

    def post(
        self, price: float, qty: int, touch_size: int, size_threshold_coeff: float
    ) -> None:
        if qty <= 0:
            self.cancel()
            return
        self.price = price
        self.qty = qty
        self.effective_front = size_threshold_coeff * max(1, touch_size)

    def consume_effective_front_and_fill(self, trade_size: int) -> int:
        if not self.active or trade_size <= 0:
            return 0
        front = min(self.effective_front, trade_size)
        self.effective_front -= front
        remaining = trade_size - front
        if remaining <= 0:
            return 0
        fill_qty = min(self.qty, remaining)
        self.qty -= fill_qty
        if self.qty == 0:
            self.cancel()
        return int(fill_qty)


class InventoryPolicy:
    def __init__(self, strat_cfg: StrategyConfig):
        self.strat_cfg = strat_cfg

    def zone(self, inventory: int) -> str:
        max_inv = self.strat_cfg.max_inventory
        caution = max(1, round(self.strat_cfg.inv_caution_frac * max_inv))
        unwind = max(caution, round(self.strat_cfg.inv_unwind_frac * max_inv))
        inv_abs = abs(inventory)

        if inv_abs >= max_inv:
            return "lockout"
        if inv_abs >= unwind:
            return "unwind"
        if inv_abs >= caution:
            return "caution"
        return "normal"

    def base_touch_sizes(
        self, inventory: int, qty_time_scale: float
    ) -> tuple[int, int]:
        qty_time_scale = clip(qty_time_scale, 0.05, 5.0)
        inv_ratio = np.tanh(
            inventory
            / max(
                self.strat_cfg.inventory_soft_limit_frac * self.strat_cfg.max_inventory,
                1,
            )
        )
        bqty = round(
            self.strat_cfg.base_quote_size * (1.0 - inv_ratio) * qty_time_scale
        )
        aqty = round(
            self.strat_cfg.base_quote_size * (1.0 + inv_ratio) * qty_time_scale
        )

        if inventory >= self.strat_cfg.max_inventory:
            bqty = 0
        if inventory <= -self.strat_cfg.max_inventory:
            aqty = 0

        return bqty, aqty

    def apply_zone_adjustment(
        self, inventory: int, bqty: int, aqty: int
    ) -> tuple[int, int]:
        zone = self.zone(inventory)

        if zone == "normal":
            return bqty, aqty

        if zone == "caution":
            if inventory > 0:
                bqty = np.floor(bqty * self.strat_cfg.caution_same_side_mult)
                aqty = max(
                    aqty, np.ceil(aqty * self.strat_cfg.caution_reduce_side_mult)
                )
            elif inventory < 0:
                aqty = np.floor(aqty * self.strat_cfg.caution_same_side_mult)
                bqty = max(
                    bqty, np.ceil(bqty * self.strat_cfg.caution_reduce_side_mult)
                )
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


class QuotePolicy:
    def __init__(self, mkt_cfg: MarketConfig, strat_cfg: StrategyConfig):
        self.mkt_cfg = mkt_cfg
        self.strat_cfg = strat_cfg
        self.clock = SessionClock(mkt_cfg)
        self.inventory_policy = InventoryPolicy(strat_cfg)

    def apply_close_policy(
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

    def touch_participation_scores(
        self, row: dict, inventory: int
    ) -> tuple[float, float]:
        half_spread = 0.5 * (row["ask_px_00"] - row["bid_px_00"])
        alpha = row["fair_price"] - row["mid"]
        inv_norm = clip(inventory / self.strat_cfg.max_inventory, -1.0, 1.0)

        score_bid = (
            self.strat_cfg.touch_w_alpha * alpha
            + self.strat_cfg.touch_w_spread * half_spread
            - self.strat_cfg.touch_w_inv * inv_norm * self.mkt_cfg.tick_size
        )
        score_ask = (
            -self.strat_cfg.touch_w_alpha * alpha
            + self.strat_cfg.touch_w_spread * half_spread
            + self.strat_cfg.touch_w_inv * inv_norm * self.mkt_cfg.tick_size
        )
        return score_bid, score_ask

    def _score_to_target_qty(
        self, score: float, base_qty: int, currently_live: bool
    ) -> int:
        if base_qty <= 0:
            return 0

        maintain_threshold = max(0.0, 0.75 * self.strat_cfg.touch_join_threshold)
        threshold = (
            maintain_threshold
            if currently_live
            else self.strat_cfg.touch_join_threshold
        )
        if score <= threshold:
            return 0

        excess = max(score - self.strat_cfg.touch_join_threshold, 0.0)
        mult = clip(
            1.0 + self.strat_cfg.touch_size_slope * excess,
            1.0,
            max(1.0, self.strat_cfg.touch_max_size_mult),
        )
        return max(1, round(base_qty * mult))

    def desired_quotes(
        self,
        row: dict,
        inventory: int,
        naive_mode: bool,
        bid_live_active: bool,
        ask_live_active: bool,
    ) -> tuple[float, float, int, int, float, float]:
        best_bid, best_ask = row["bid_px_00"], row["ask_px_00"]

        qty_scale = self.clock.quote_size_scale(self.strat_cfg, row["ts_event"])
        bqty, aqty = self.inventory_policy.base_touch_sizes(inventory, qty_scale)
        bqty, aqty = self.inventory_policy.apply_zone_adjustment(inventory, bqty, aqty)
        bqty, aqty = self.apply_close_policy(inventory, row["ts_event"], bqty, aqty)

        if naive_mode:
            return best_bid, best_ask, bqty, aqty, 0.0, 0.0

        bid_score, ask_score = self.touch_participation_scores(row, inventory)
        bqty = self._score_to_target_qty(bid_score, bqty, bid_live_active)
        aqty = self._score_to_target_qty(ask_score, aqty, ask_live_active)

        return best_bid, best_ask, bqty, aqty, bid_score, ask_score


class FillEngine:
    def __init__(self, mkt_cfg: MarketConfig, fill_model: str, seed: int | None):
        self.mkt_cfg = mkt_cfg
        self.fill_model = fill_model
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def touch_size_for_side(side: str, row: dict) -> int:
        return max(1, row["bid_sz_00"] if side == "bid" else row["ask_sz_00"])

    @staticmethod
    def should_requote_size(
        current_qty: int, desired_qty: int, rel_change_threshold: float
    ) -> bool:
        if current_qty <= 0:
            return desired_qty > 0
        return (
            abs(desired_qty - current_qty) / max(current_qty, 1) >= rel_change_threshold
        )

    def submit_quote(self, q: LiveQuote, price: float, qty: int, row: dict) -> None:
        q.post(
            price=price,
            qty=qty,
            touch_size=self.touch_size_for_side(q.side, row),
            size_threshold_coeff=self.mkt_cfg.size_threshold_coeff,
        )

    def update_live_quote(
        self,
        q: LiveQuote,
        desired_price: float,
        desired_qty: int,
        row: dict,
        strat_cfg: StrategyConfig,
    ) -> None:
        desired_qty = int(max(0, desired_qty))

        if desired_qty == 0:
            q.cancel()
            return

        if not q.active:
            self.submit_quote(q, desired_price, desired_qty, row)
            return

        assert q.price is not None
        price_changed = abs(q.price - desired_price) >= self.mkt_cfg.tick_size / 2.0
        size_changed = q.qty != desired_qty and self.should_requote_size(
            q.qty, desired_qty, strat_cfg.requote_min_size_rel_change
        )

        if price_changed or size_changed:
            q.cancel()
            self.submit_quote(q, desired_price, desired_qty, row)

    def compute_fill_qty(
        self, q: LiveQuote, trade_size: int, visible_queue: int
    ) -> int:
        if self.fill_model == "trade_through_haircut":
            return min(
                int(q.qty), int(np.floor(self.mkt_cfg.trade_through_alpha * trade_size))
            )
        if self.fill_model == "probabilistic":
            hit = self.rng.random() < min(1.0, trade_size / max(1, visible_queue))
            return min(int(q.qty), int(trade_size)) if hit else 0
        if self.fill_model == "size_threshold_haircut":
            return q.consume_effective_front_and_fill(trade_size)
        return 0

    def process_fill(
        self,
        row: dict,
        prev_row: dict,
        bid_live: LiveQuote,
        ask_live: LiveQuote,
    ) -> tuple[float, int, int, float | None, bool, bool]:
        if row["action"] != "T":
            return 0.0, 0, 0, None, False, False

        side = row["side"]
        trade_size = row["size"]

        if side == "B":
            q = ask_live
            touch_px = prev_row["ask_px_00"]
            visible = max(1, int(prev_row["ask_sz_00"]))
            cash_sign, inv_sign = +1, -1
            bid_filled, ask_filled = False, True
        elif side == "A":
            q = bid_live
            touch_px = prev_row["bid_px_00"]
            visible = max(1, int(prev_row["bid_sz_00"]))
            cash_sign, inv_sign = -1, +1
            bid_filled, ask_filled = True, False
        else:
            return 0.0, 0, 0, None, False, False

        if not q.active or q.qty <= 0:
            return 0.0, 0, 0, None, False, False

        assert q.price is not None
        if abs(q.price - touch_px) >= self.mkt_cfg.tick_size / 2.0:
            return 0.0, 0, 0, None, False, False

        quote_px = float(q.price)
        fq = self.compute_fill_qty(q=q, trade_size=trade_size, visible_queue=visible)

        if fq <= 0:
            return 0.0, 0, 0, None, False, False

        if self.fill_model != "size_threshold_haircut":
            q.qty -= fq
            if q.qty == 0:
                q.cancel()

        return (
            cash_sign * fq * quote_px,
            inv_sign * fq,
            fq,
            quote_px,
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

    def _apply_liquidation_to_records(
        self, last_row: dict, records: list[dict], terminal: bool
    ) -> None:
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

        rec = records[-1]
        if terminal:
            records.append(
                {
                    **rec,
                    **liq_state,
                    "terminal_liq": True,
                    "bid_filled": False,
                    "ask_filled": False,
                    "fill_qty": 0,
                    "fill_price": None,
                }
            )
        else:
            records[-1] = {**rec, **liq_state}

    def _snapshot(
        self,
        row: dict,
        day_date,
        bid_live: LiveQuote,
        ask_live: LiveQuote,
        bid_score: float,
        ask_score: float,
        fill_qty: int,
        fill_price: float | None,
        bid_filled: bool,
        ask_filled: bool,
    ) -> dict:
        state = self.portfolio.state(float(row["mid"]))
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
            "bid_score": bid_score,
            "ask_score": ask_score,
            "bid_filled": bid_filled,
            "ask_filled": ask_filled,
            "fill_qty": fill_qty,
            "fill_price": fill_price,
            "bid_effective_front": bid_live.effective_front
            if bid_live.active
            else None,
            "ask_effective_front": ask_live.effective_front
            if ask_live.active
            else None,
            "terminal_liq": False,
            "inventory": state["inventory"],
            "pre_eod_inventory": state["inventory"],
            "cash": state["cash"],
            "pre_eod_cash": state["cash"],
            "unrealized_pnl": state["unrealized_pnl"],
            "pre_eod_unrealized_pnl": state["unrealized_pnl"],
            "realized_pnl": state["realized_pnl"],
            "overnight_gap_pnl": 0.0,
            "eod_liq_cost": state["eod_liq_cost"],
            "mm_pnl": state["mm_pnl"],
            "total_pnl": state["total_pnl"],
        }

    def run(self, df: pl.DataFrame) -> pl.DataFrame:
        base = _prepare_base(self.mkt_cfg, self.strat_cfg, df, self.naive_mode)
        records: list[dict] = []
        last_row = None

        for day_data in base.partition_by("date", maintain_order=True):
            day_date = day_data["date"][0]
            bid_live, ask_live = LiveQuote("bid"), LiveQuote("ask")
            prev_row = None

            for row in day_data.iter_rows(named=True):
                fill_qty = 0
                fill_price = None
                bid_filled = False
                ask_filled = False

                if prev_row is not None:
                    cash_d, inv_d, fill_qty, fill_price, bid_filled, ask_filled = (
                        self.fills.process_fill(
                            row=row,
                            prev_row=prev_row,
                            bid_live=bid_live,
                            ask_live=ask_live,
                        )
                    )
                    self.portfolio.apply_cash_inventory_delta(cash_d, inv_d)

                bq_des, aq_des, bqty_des, aqty_des, bid_score, ask_score = (
                    self.policy.desired_quotes(
                        row=row,
                        inventory=self.portfolio.inventory,
                        naive_mode=self.naive_mode,
                        bid_live_active=bid_live.active,
                        ask_live_active=ask_live.active,
                    )
                )

                self.fills.update_live_quote(
                    q=bid_live,
                    desired_price=bq_des,
                    desired_qty=bqty_des,
                    row=row,
                    strat_cfg=self.strat_cfg,
                )
                self.fills.update_live_quote(
                    q=ask_live,
                    desired_price=aq_des,
                    desired_qty=aqty_des,
                    row=row,
                    strat_cfg=self.strat_cfg,
                )

                records.append(
                    self._snapshot(
                        row=row,
                        day_date=day_date,
                        bid_live=bid_live,
                        ask_live=ask_live,
                        bid_score=bid_score,
                        ask_score=ask_score,
                        fill_qty=fill_qty,
                        fill_price=fill_price,
                        bid_filled=bid_filled,
                        ask_filled=ask_filled,
                    )
                )
                prev_row = row

            last_row = day_data.tail(1).to_dicts()[0]
            bid_live.cancel()
            ask_live.cancel()

            if self.portfolio.inventory != 0 and last_row is not None:
                self._apply_liquidation_to_records(
                    last_row=last_row,
                    records=records,
                    terminal=False,
                )

        if last_row is not None:
            self._apply_liquidation_to_records(
                last_row=last_row,
                records=records,
                terminal=True,
            )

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
