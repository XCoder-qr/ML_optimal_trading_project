import datetime as dt
from typing import Tuple
from dataclasses import dataclass


@dataclass(frozen=True)
class MarketConfig:
    # Cache paths
    cache_raw_path: str = None
    cache_processed_path: str = None
    cache_raw_dir: str = "data/cache_raw"
    cache_processed_dir: str = "data/cache_processed"
    # Data / schema
    symbol_col: str = "symbol"
    date_col: str = "date"
    ts_col: str = "ts_event"
    group_keys: Tuple[str, ...] = ("symbol", "date")
    sampling_period: str = "10s"

    # Market structure
    tick_size: float = 0.01

    # Trading session
    market_open: dt.time = dt.time(9, 30)
    market_close: dt.time = dt.time(16, 0)

    # Analysis / trading window in the data
    start_time: dt.time = dt.time(10, 30)
    end_time: dt.time = dt.time(15, 0)

    # Reduced-form queue / fill mechanics
    new_order_priority: float = 0.10
    priority_maturity_rate: float = 0.02
    repost_cooldown_events: int = 3
    min_quote_life_events: int = 5
    effective_queue_mult: float = 2.5

    # Execution cost / venue mechanics
    maker_rebate_per_share: float = 0.0
    taker_fee_per_share: float = 0.0
    active_exit_slip_ticks: float = 0.0
    liq_impact_mult: float = 1.0

    # Fill model parameters
    trade_through_alpha: float = 1.0
    best_size_beta: float = 1.0
    size_threshold_coeff: float = 0.7


@dataclass(frozen=True)
class StrategyConfig:
    # Fair-price model
    w_imb: float = 0.3
    max_fair_edge_ticks: float = 5.0

    # Feature-estimation windows
    vol_window_events: int = 200
    flow_window_events: int = 50

    # Half-spread model
    min_half_spread_ticks: float = 0.5
    max_half_spread_ticks: float = 3.0
    spread_weight: float = 0.50
    vol_weight_ticks: float = 3.0
    flow_weight_ticks: float = 0.75

    # Inventory management
    inventory_skew_ticks_per_share: float = 0.002
    inventory_widen_mult: float = 0.20
    inventory_soft_limit_frac: float = 0.5
    max_inventory: int = 1000
    eod_skew_mult: float = 5.0
    eod_quote_size_mult: float = 1.0
    requote_min_size_rel_change: float = 0.3
    quote_tolerance_ticks: float = 2.0

    # Quote sizing
    base_quote_size: int = 100
    min_quote_size: int = 25

    # Decision policy
    decision_every_n_events: int = 5
    reprice_threshold_ticks: float = 1.0
    cancel_alpha_threshold_ticks: float = 0.5
    repost_alpha_guard_ticks: float = 0.5
    passive_only: bool = True

    # Regime / market-state admissibility
    min_spread_to_quote: float = 0.01
    max_sigma_to_quote: float = 5.0

    # Active exit policy
    max_expected_wait_events: float = 50.0
    force_exit_minutes: float = 15.0
    force_exit_score: float = 3.0
    exit_vol_scale: float = 2.0
    active_exit_clip_size: int = 100

    w_inv_exit: float = 1.0
    w_time_exit: float = 1.0
    w_alpha_exit: float = 1.0
    w_vol_exit: float = 0.5

    inv_caution_frac: float = 0.50
    inv_unwind_frac: float = 0.80
    caution_same_side_mult: float = 0.35
    caution_reduce_side_mult: float = 1.15
    reduce_only_before_close_secs: int = 15 * 60
    no_new_inventory_before_close_secs: int = 3 * 60
    max_skew_ticks: float = 4.0

    # touch participation model weights
    touch_w_alpha: float = 1.0
    touch_w_spread: float = 1.0
    touch_w_inv: float = 1.0
    touch_size_slope: float = 20.0
    touch_max_size_mult: float = 2.0

    # threshold / sizing
    touch_join_threshold: float = 0.0
    touch_size_slope: float = 0.0
    touch_max_size_mult: float = 2.0
