"""
Metrics and reporting for Part V backtests (touch-quote score MM simulator).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from market_making.touch_quote_score_mm import simulate_strategy


def _ensure_datetime(sim: pl.DataFrame) -> pl.DataFrame:
    if sim.schema["ts_event"] == pl.Datetime:
        return sim
    return sim.with_columns(pl.col("ts_event").cast(pl.Datetime))


def _sort_sim(sim: pl.DataFrame) -> pl.DataFrame:
    return _ensure_datetime(sim).sort(["symbol", "date", "ts_event"])


def _terminal_rows(sim: pl.DataFrame) -> pl.DataFrame:
    sim = _sort_sim(sim)
    return sim.filter(pl.col("terminal_liq"))


def _filled_rows(sim: pl.DataFrame) -> pl.DataFrame:
    return _sort_sim(sim).filter(
        (pl.col("bid_filled") | pl.col("ask_filled"))
        & pl.col("fill_price").is_not_null()
        & (pl.col("fill_qty") > 0)
    )


def _signed_fill_side_expr() -> pl.Expr:
    return (
        pl.when(pl.col("bid_filled"))
        .then(pl.lit(1))
        .when(pl.col("ask_filled"))
        .then(pl.lit(-1))
        .otherwise(pl.lit(0))
        .alias("fill_side")
    )


def _equity_curve_df(sim: pl.DataFrame) -> pl.DataFrame:
    sim = _sort_sim(sim)
    return sim.select(["symbol", "date", "ts_event", "total_pnl"]).sort(
        ["symbol", "date", "ts_event"]
    )


def _max_drawdown_from_series(x: np.ndarray) -> float:
    if len(x) == 0:
        return 0.0
    peak = np.maximum.accumulate(x)
    dd = x - peak
    return float(dd.min())


def _first_existing_col(df: pl.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def total_pnl(sim: pl.DataFrame) -> float:
    term = _terminal_rows(sim)
    if term.height == 0:
        return float(sim["total_pnl"][-1]) if sim.height else 0.0
    return float(term["total_pnl"].sum())


def pnl_per_day(sim: pl.DataFrame) -> pl.DataFrame:
    """
    Daily PnL = change in cumulative total_pnl / mm_pnl at end of each session day.
    (Raw total_pnl on each row is cumulative since the start of that backtest run.)
    """
    sim = _sort_sim(sim)
    daily = (
        sim.group_by(["symbol", "date"], maintain_order=True)
        .agg(
            pl.col("total_pnl").last().alias("_cum_total"),
            pl.col("mm_pnl").last().alias("_cum_mm"),
            pl.col("realized_pnl").last().alias("_cum_rlz"),
            pl.col("eod_liq_cost").last().alias("_cum_liq"),
        )
        .sort(["symbol", "date"])
    )
    return daily.with_columns(
        (
            pl.col("_cum_total")
            - pl.col("_cum_total").shift(1).over("symbol").fill_null(0.0)
        ).alias("day_total_pnl"),
        (
            pl.col("_cum_mm") - pl.col("_cum_mm").shift(1).over("symbol").fill_null(0.0)
        ).alias("day_mm_pnl"),
        (
            pl.col("_cum_rlz")
            - pl.col("_cum_rlz").shift(1).over("symbol").fill_null(0.0)
        ).alias("day_realized_pnl"),
        (
            pl.col("_cum_liq")
            - pl.col("_cum_liq").shift(1).over("symbol").fill_null(0.0)
        ).alias("day_eod_liq_cost"),
    ).drop(["_cum_total", "_cum_mm", "_cum_rlz", "_cum_liq"])


def pnl_summary(sim: pl.DataFrame) -> Dict[str, float]:
    daily = pnl_per_day(sim)
    pnl = daily["day_total_pnl"].to_numpy() if daily.height else np.array([])
    return {
        "total_pnl": float(pnl.sum()) if pnl.size else 0.0,
        "avg_pnl_per_day": float(pnl.mean()) if pnl.size else 0.0,
        "median_pnl_per_day": float(np.median(pnl)) if pnl.size else 0.0,
        "std_pnl_per_day": float(pnl.std(ddof=1)) if pnl.size > 1 else 0.0,
        "positive_days_frac": float((pnl > 0).mean()) if pnl.size else 0.0,
    }


def inventory_distribution(sim: pl.DataFrame) -> pl.DataFrame:
    sim = _sort_sim(sim)
    trading = sim.filter(~pl.col("terminal_liq"))
    return (
        trading.group_by("inventory")
        .len()
        .rename({"len": "count"})
        .with_columns((pl.col("count") / pl.col("count").sum()).alias("freq"))
        .sort("inventory")
    )


def average_holding_time(sim: pl.DataFrame) -> Dict[str, float]:
    """
    Mean duration of episodes where inventory is non-zero until it returns to 0
    (within each symbol-day path).
    """
    sim = _sort_sim(sim)
    trading = sim.filter(~pl.col("terminal_liq"))

    out = trading.with_columns(
        (pl.col("inventory") != 0).alias("in_pos"),
        pl.col("inventory")
        .shift(1)
        .over(["symbol", "date"])
        .fill_null(0)
        .alias("prev_inventory"),
    ).with_columns(
        ((pl.col("prev_inventory") == 0) & (pl.col("inventory") != 0)).alias(
            "episode_start"
        ),
        ((pl.col("prev_inventory") != 0) & (pl.col("inventory") == 0)).alias(
            "episode_end"
        ),
    )

    episodes: List[Dict[str, Any]] = []
    for (_sym, _d), sdf in out.partition_by(["symbol", "date"], as_dict=True).items():
        open_ts = None
        for row in sdf.select(["ts_event", "episode_start", "episode_end"]).iter_rows(
            named=True
        ):
            if row["episode_start"]:
                open_ts = row["ts_event"]
            if row["episode_end"] and open_ts is not None:
                dur = (row["ts_event"] - open_ts).total_seconds()
                episodes.append(
                    {"symbol": _sym, "date": _d, "holding_seconds": float(dur)}
                )
                open_ts = None

    ep = (
        pl.DataFrame(episodes)
        if episodes
        else pl.DataFrame(
            schema={"symbol": pl.Utf8, "date": pl.Date, "holding_seconds": pl.Float64}
        )
    )
    vals = ep["holding_seconds"].to_numpy() if ep.height else np.array([])
    return {
        "n_episodes_to_flat": int(ep.height),
        "avg_holding_seconds": float(vals.mean()) if vals.size else 0.0,
        "median_holding_seconds": float(np.median(vals)) if vals.size else 0.0,
    }


def fill_stats(sim: pl.DataFrame) -> Dict[str, float]:
    fills = _filled_rows(sim)
    if fills.height == 0:
        return {
            "n_fills": 0,
            "bid_fills": 0,
            "ask_fills": 0,
            "fill_imbalance": 0.0,
            "gross_filled_qty": 0.0,
            "net_fill_qty": 0.0,
        }

    bid_fills = int(fills["bid_filled"].sum())
    ask_fills = int(fills["ask_filled"].sum())
    gross_qty = float(fills["fill_qty"].sum())

    fills = fills.with_columns(_signed_fill_side_expr())
    signed_qty = float((fills["fill_side"] * fills["fill_qty"]).sum())

    denom = bid_fills + ask_fills
    imbalance = (bid_fills - ask_fills) / denom if denom > 0 else 0.0

    return {
        "n_fills": denom,
        "bid_fills": bid_fills,
        "ask_fills": ask_fills,
        "fill_imbalance": float(imbalance),
        "gross_filled_qty": gross_qty,
        "net_fill_qty": signed_qty,
    }


def mean_quoted_spread_captured(
    sim: pl.DataFrame, tick_size: float = 0.01
) -> Dict[str, float]:
    fills = _filled_rows(sim)
    if fills.height == 0:
        return {
            "mean_capture_$": 0.0,
            "mean_capture_ticks": 0.0,
            "qty_weighted_capture_$": 0.0,
            "qty_weighted_capture_ticks": 0.0,
        }

    fills = fills.with_columns(
        pl.when(pl.col("bid_filled"))
        .then(pl.col("mid") - pl.col("fill_price"))
        .otherwise(pl.col("fill_price") - pl.col("mid"))
        .alias("capture_$")
    )

    mean_cap = float(fills["capture_$"].mean())
    w = float(fills["fill_qty"].sum())
    qty_w_cap = (
        float((fills["capture_$"] * fills["fill_qty"]).sum() / w) if w > 0 else 0.0
    )

    fills = fills.with_columns((pl.col("capture_$") / tick_size).alias("capture_ticks"))
    return {
        "mean_capture_$": mean_cap,
        "qty_weighted_capture_$": qty_w_cap,
        "mean_capture_ticks": float(fills["capture_ticks"].mean()),
        "qty_weighted_capture_ticks": float(
            (fills["capture_ticks"] * fills["fill_qty"]).sum() / w
        )
        if w > 0
        else 0.0,
    }


def adverse_selection_after_fills(
    sim: pl.DataFrame,
    horizons: Sequence[int] = (1, 10, 50),
) -> pl.DataFrame:
    sim = _sort_sim(sim).with_columns(_signed_fill_side_expr())

    work = sim.select(
        [
            "symbol",
            "date",
            "ts_event",
            "mid",
            "fill_price",
            "fill_qty",
            "bid_filled",
            "ask_filled",
            "fill_side",
        ]
    )

    for h in horizons:
        work = work.with_columns(
            pl.col("mid").shift(-h).over(["symbol", "date"]).alias(f"mid_fwd_{h}")
        )

    fills = work.filter((pl.col("bid_filled") | pl.col("ask_filled")))

    out_frames: List[pl.DataFrame] = []
    for h in horizons:
        tmp = fills.with_columns(
            (-pl.col("fill_side") * (pl.col(f"mid_fwd_{h}") - pl.col("mid"))).alias(
                "adverse_move_$"
            ),
        ).select(
            [
                "symbol",
                "date",
                "ts_event",
                "fill_qty",
                "bid_filled",
                "ask_filled",
                pl.lit(h).alias("horizon_events"),
                "adverse_move_$",
            ]
        )
        out_frames.append(tmp)

    out = pl.concat(out_frames) if out_frames else pl.DataFrame()

    if out.height == 0:
        return pl.DataFrame(
            {
                "horizon_events": list(horizons),
                "mean_adverse_move_$": [0.0] * len(horizons),
                "qty_weighted_adverse_move_$": [0.0] * len(horizons),
                "adverse_fill_frac": [0.0] * len(horizons),
            }
        )

    return (
        out.group_by("horizon_events")
        .agg(
            pl.col("adverse_move_$").mean().alias("mean_adverse_move_$"),
            (
                (pl.col("adverse_move_$") * pl.col("fill_qty")).sum()
                / pl.col("fill_qty").sum()
            ).alias("qty_weighted_adverse_move_$"),
            (pl.col("adverse_move_$") > 0).mean().alias("adverse_fill_frac"),
        )
        .sort("horizon_events")
    )


def maximum_drawdown(sim: pl.DataFrame) -> Dict[str, float]:
    """
    Worst (most negative) peak-to-trough drawdown across per-symbol paths.
    Concatenated multi-symbol sims reset PnL at each symbol, so we never mix paths.
    """
    sim = _sort_sim(sim)
    if sim.height == 0:
        return {"max_drawdown": 0.0}
    dds: List[float] = []
    for sym in sim["symbol"].unique().to_list():
        pnl = sim.filter(pl.col("symbol") == sym)["total_pnl"].to_numpy()
        if len(pnl):
            dds.append(_max_drawdown_from_series(pnl))
    return {"max_drawdown": float(min(dds)) if dds else 0.0}


def summary_table(sim: pl.DataFrame, tick_size: float = 0.01) -> pl.DataFrame:
    pnl_stats = pnl_summary(sim)
    hold = average_holding_time(sim)
    fills = fill_stats(sim)
    spread_cap = mean_quoted_spread_captured(sim, tick_size=tick_size)
    adv = adverse_selection_after_fills(sim, horizons=(1, 10, 50))
    dd = maximum_drawdown(sim)

    adv_map: Dict[str, float] = {}
    for row in adv.iter_rows(named=True):
        h = row["horizon_events"]
        adv_map[f"adverse_{h}ev_midmove_$"] = row["mean_adverse_move_$"]
        adv_map[f"adverse_{h}ev_frac"] = row["adverse_fill_frac"]

    row = {**pnl_stats, **hold, **fills, **spread_cap, **dd, **adv_map}
    return pl.DataFrame([row])


def performance_by_symbol(sim: pl.DataFrame) -> pl.DataFrame:
    daily = pnl_per_day(sim)
    fills = _filled_rows(sim).with_columns(_signed_fill_side_expr())

    fill_by_symbol = (
        fills.group_by("symbol").agg(
            pl.len().alias("n_fill_events"),
            pl.col("fill_qty").sum().alias("gross_fill_qty"),
            (pl.col("fill_side") * pl.col("fill_qty")).sum().alias("net_fill_qty"),
        )
        if fills.height
        else pl.DataFrame(
            schema={
                "symbol": pl.Utf8,
                "n_fill_events": pl.UInt32,
                "gross_fill_qty": pl.Int64,
                "net_fill_qty": pl.Int64,
            }
        )
    )

    pnl_by_symbol = daily.group_by("symbol").agg(
        pl.col("day_total_pnl").sum().alias("total_pnl"),
        pl.col("day_total_pnl").mean().alias("avg_day_pnl"),
        pl.col("day_total_pnl").std().fill_null(0.0).alias("std_day_pnl"),
        (pl.col("day_total_pnl") > 0).mean().alias("positive_days_frac"),
        pl.len().alias("n_days"),
    )

    out = pnl_by_symbol.join(fill_by_symbol, on="symbol", how="left").fill_null(0)
    return out.sort("total_pnl")


def identify_poor_symbols(sim: pl.DataFrame, n: int = 5) -> pl.DataFrame:
    return performance_by_symbol(sim).sort("total_pnl").head(n)


def regime_performance(sim: pl.DataFrame) -> Dict[str, pl.DataFrame]:
    sim = _sort_sim(sim)

    time_buckets = (
        sim.filter(~pl.col("terminal_liq"))
        .with_columns(pl.col("ts_event").dt.hour().alias("hour"))
        .group_by("hour")
        .agg(
            ((pl.col("bid_filled")) | (pl.col("ask_filled"))).sum().alias("fills"),
            pl.col("inventory").abs().mean().alias("avg_abs_inventory"),
        )
        .sort("hour")
    )

    out: Dict[str, pl.DataFrame] = {"by_hour": time_buckets}

    s = sim.filter(~pl.col("terminal_liq"))
    if "spread" in s.columns:
        by_spread = (
            s.with_columns(
                pl.when(pl.col("spread") <= 0.01)
                .then(pl.lit("1c"))
                .when(pl.col("spread") <= 0.02)
                .then(pl.lit("1-2c"))
                .when(pl.col("spread") <= 0.05)
                .then(pl.lit("2-5c"))
                .otherwise(pl.lit(">5c"))
                .alias("spread_bucket")
            )
            .group_by("spread_bucket")
            .agg(
                ((pl.col("bid_filled")) | (pl.col("ask_filled"))).sum().alias("fills"),
                pl.col("inventory").abs().mean().alias("avg_abs_inventory"),
            )
            .sort("spread_bucket")
        )
        out["by_spread_bucket"] = by_spread

    if "queue_imbalance" in s.columns:
        by_imb = (
            s.with_columns(
                pl.when(pl.col("queue_imbalance") < -0.5)
                .then(pl.lit("<-0.5"))
                .when(pl.col("queue_imbalance") < 0.0)
                .then(pl.lit("-0.5,0"))
                .when(pl.col("queue_imbalance") < 0.5)
                .then(pl.lit("[0,0.5)"))
                .otherwise(pl.lit(">=0.5"))
                .alias("imb_bucket")
            )
            .group_by("imb_bucket")
            .agg(
                ((pl.col("bid_filled")) | (pl.col("ask_filled"))).sum().alias("fills"),
                pl.col("inventory").abs().mean().alias("avg_abs_inventory"),
            )
            .sort("imb_bucket")
        )
        out["by_imb_bucket"] = by_imb

    return out


def compare_strategies(
    sims: Dict[str, pl.DataFrame], tick_size: float = 0.01
) -> pl.DataFrame:
    rows: List[Dict[str, Any]] = []
    for name, sim in sims.items():
        s = summary_table(sim, tick_size=tick_size).to_dicts()[0]
        s["strategy"] = name
        rows.append(s)
    if not rows:
        return pl.DataFrame()
    cols = ["strategy"] + [c for c in rows[0].keys() if c != "strategy"]
    return pl.DataFrame(rows).select(cols)


def filter_remove_open_close_windows(
    df: pl.DataFrame,
    mkt_cfg: Any,
    minutes: int = 30,
) -> pl.DataFrame:
    open_secs = (
        mkt_cfg.market_open.hour * 3600
        + mkt_cfg.market_open.minute * 60
        + mkt_cfg.market_open.second
    )
    close_secs = (
        mkt_cfg.market_close.hour * 3600
        + mkt_cfg.market_close.minute * 60
        + mkt_cfg.market_close.second
    )

    return (
        df.with_columns(
            (
                pl.col("ts_event").dt.hour() * 3600
                + pl.col("ts_event").dt.minute() * 60
                + pl.col("ts_event").dt.second()
            ).alias("_sec")
        )
        .filter(
            (pl.col("_sec") >= open_secs + 60 * minutes)
            & (pl.col("_sec") <= close_secs - 60 * minutes)
        )
        .drop("_sec")
    )


def filter_one_cent_spread(df: pl.DataFrame, tol: float = 1e-9) -> pl.DataFrame:
    if "spread" in df.columns:
        return df.filter((pl.col("spread") - 0.01).abs() <= tol)
    return df.filter(((pl.col("ask_px_00") - pl.col("bid_px_00")) - 0.01).abs() <= tol)


def run_robustness_checks(
    simulate_fn: Callable[..., pl.DataFrame],
    mkt_cfg: Any,
    strat_cfg: Any,
    df_base: pl.DataFrame,
    fill_model: str,
    naive_mode: bool = False,
    extra_named_dfs: Optional[Dict[str, pl.DataFrame]] = None,
) -> Dict[str, pl.DataFrame]:
    checks: Dict[str, pl.DataFrame] = {
        "base": df_base,
        "no_first_last_30m": filter_remove_open_close_windows(
            df_base, mkt_cfg, minutes=30
        ),
        "one_cent_spread_only": filter_one_cent_spread(df_base),
    }
    if extra_named_dfs:
        checks.update(extra_named_dfs)

    sims: Dict[str, pl.DataFrame] = {}
    for name, df_i in checks.items():
        if df_i.height == 0:
            continue
        sims[name] = simulate_fn(
            mkt_cfg=mkt_cfg,
            strat_cfg=strat_cfg,
            df_in=df_i,
            fill_model=fill_model,
            naive_mode=naive_mode,
        )
    return sims


def robustness_summary(
    robust_sims: Dict[str, pl.DataFrame], tick_size: float = 0.01
) -> pl.DataFrame:
    rows: List[Dict[str, Any]] = []
    for name, sim in robust_sims.items():
        row = summary_table(sim, tick_size=tick_size).to_dicts()[0]
        row["scenario"] = name
        rows.append(row)
    if not rows:
        return pl.DataFrame()
    cols = ["scenario"] + [c for c in rows[0] if c != "scenario"]
    return pl.DataFrame(rows).select(cols)


def robustness_pnl_by_symbol(
    robust_sims: Dict[str, pl.DataFrame],
) -> pl.DataFrame:
    """
    Per (scenario, symbol) total PnL: same as ``performance_by_symbol(sim)["total_pnl"]``
    for each scenario’s simulation.

    The aggregate ``total_pnl`` in :func:`robustness_summary` is the **sum** of all
    symbol–day ``day_total_pnl`` in that run (entire basket), not an average per symbol.
    """
    parts: List[pl.DataFrame] = []
    for scenario, sim in robust_sims.items():
        ps = performance_by_symbol(sim)
        if ps.height == 0:
            continue
        parts.append(
            ps.select(
                pl.lit(scenario).alias("scenario"),
                "symbol",
                pl.col("total_pnl"),
            )
        )
    if not parts:
        return pl.DataFrame(
            schema={
                "scenario": pl.Utf8,
                "symbol": pl.Utf8,
                "total_pnl": pl.Float64,
            }
        )
    return pl.concat(parts, how="vertical_relaxed")


def robustness_pnl_by_symbol_wide(
    robust_sims: Dict[str, pl.DataFrame],
) -> pl.DataFrame:
    """Wide table: rows = symbols, columns = scenario total PnL (order follows ``robust_sims`` keys)."""
    long = robustness_pnl_by_symbol(robust_sims)
    if long.height == 0:
        return long
    long = long.group_by(["scenario", "symbol"]).agg(pl.col("total_pnl").sum())

    order = [k for k in robust_sims.keys() if k in set(long["scenario"].to_list())]
    if not order:
        order = long["scenario"].unique().sort().to_list()

    # Build without chained joins (avoids Polars DuplicateError on repeated *_right keys).
    by_sym: Dict[str, Dict[str, float]] = {}
    for row in long.iter_rows(named=True):
        sym = str(row["symbol"])
        scen = str(row["scenario"])
        by_sym.setdefault(sym, {})[scen] = float(row["total_pnl"])

    rows: List[Dict[str, Any]] = []
    for sym in sorted(by_sym.keys()):
        r: Dict[str, Any] = {"symbol": sym}
        for scen in order:
            r[scen] = by_sym[sym].get(scen)
        rows.append(r)
    return pl.DataFrame(rows)


def plot_robustness_by_symbol(
    robust_sims: Dict[str, pl.DataFrame],
    title: str = "Robustness: total PnL by symbol (one panel per scenario)",
) -> None:
    """
    Faceted bar charts: each scenario gets a row of bars, one bar per ticker.
    """
    long = robustness_pnl_by_symbol(robust_sims)
    if long.height == 0:
        return

    scenario_order = [
        k for k in robust_sims.keys() if k in set(long["scenario"].to_list())
    ]
    if not scenario_order:
        scenario_order = long["scenario"].unique().sort().to_list()

    syms = sorted(long["symbol"].unique().to_list())
    n_y = len(scenario_order)
    fig_w = max(9.0, 0.45 * len(syms))
    fig_h = max(2.8 * n_y, 4.0)
    _, axes = plt.subplots(n_y, 1, figsize=(fig_w, fig_h), squeeze=False)

    for i, scen in enumerate(scenario_order):
        ax = axes[i, 0]
        sub = long.filter(pl.col("scenario") == scen)
        mp = {r["symbol"]: float(r["total_pnl"]) for r in sub.iter_rows(named=True)}
        vals = [mp.get(s, 0.0) for s in syms]
        x = np.arange(len(syms))
        ax.bar(x, vals, color="steelblue")
        ax.axhline(0.0, color="k", linewidth=0.9)
        ax.set_ylabel("Total PnL ($)")
        ax.set_title(scen)
        ax.set_xticks(x)
        ax.set_xticklabels(syms, rotation=35, ha="right")

    plt.suptitle(title, y=1.002, fontsize=11)
    plt.tight_layout()
    plt.show()


def plot_robustness_by_symbol_delta_vs_base(
    robust_sims: Dict[str, pl.DataFrame],
    baseline: str = "base",
    title: str = "Robustness: Δ total PnL vs base (by symbol, one subplot per scenario)",
) -> None:
    """
    For each scenario except ``baseline``, one row of bars: per-symbol
    ``total_pnl(scenario) − total_pnl(baseline)``. The baseline scenario is omitted
    (it would be all zeros).
    """
    long = robustness_pnl_by_symbol(robust_sims)
    if long.height == 0:
        return
    long = long.group_by(["scenario", "symbol"]).agg(pl.col("total_pnl").sum())

    base_df = long.filter(pl.col("scenario") == baseline)
    if base_df.height == 0:
        return

    base_map = {
        str(r["symbol"]): float(r["total_pnl"]) for r in base_df.iter_rows(named=True)
    }

    scenario_order = [
        k for k in robust_sims.keys() if k in set(long["scenario"].to_list())
    ]
    if not scenario_order:
        scenario_order = long["scenario"].unique().sort().to_list()

    compare_scens = [s for s in scenario_order if s != baseline]
    if not compare_scens:
        return

    syms = sorted(long["symbol"].unique().to_list())
    n_y = len(compare_scens)
    fig_w = max(9.0, 0.45 * len(syms))
    fig_h = max(2.8 * n_y, 4.0)
    _, axes = plt.subplots(n_y, 1, figsize=(fig_w, fig_h), squeeze=False)

    for i, scen in enumerate(compare_scens):
        ax = axes[i, 0]
        sub = long.filter(pl.col("scenario") == scen)
        mp = {
            str(r["symbol"]): float(r["total_pnl"])
            for r in sub.iter_rows(named=True)
        }
        vals = [mp.get(s, 0.0) - base_map.get(s, 0.0) for s in syms]
        x = np.arange(len(syms))
        colors = np.where(np.asarray(vals) >= 0.0, "#2e8b57", "#cd5c5c")
        ax.bar(x, vals, color=colors)
        ax.axhline(0.0, color="k", linewidth=0.9)
        ax.set_ylabel(f"Δ vs {baseline} ($)")
        ax.set_title(f"{scen} − {baseline}")
        ax.set_xticks(x)
        ax.set_xticklabels(syms, rotation=35, ha="right")

    plt.suptitle(title, y=1.002, fontsize=11)
    plt.tight_layout()
    plt.show()


def plot_pnl_per_day(sim: pl.DataFrame, title: str = "PnL per day") -> None:
    daily = pnl_per_day(sim)
    if daily.height == 0:
        return

    x = np.arange(daily.height)
    y = daily["day_total_pnl"].to_numpy()

    plt.figure(figsize=(10, 4))
    plt.bar(x, y)
    plt.axhline(0.0, linewidth=1)
    plt.xticks(
        x,
        [
            f"{s}\n{d}"
            for s, d in zip(daily["symbol"].to_list(), daily["date"].to_list())
        ],
        rotation=45,
        ha="right",
    )
    plt.ylabel("PnL")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_inventory_distribution(
    sim: pl.DataFrame, title: str = "Inventory distribution"
) -> None:
    dist = inventory_distribution(sim)
    if dist.height == 0:
        return

    plt.figure(figsize=(10, 4))
    plt.bar(dist["inventory"].to_numpy(), dist["freq"].to_numpy())
    plt.xlabel("Inventory")
    plt.ylabel("Frequency")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_equity_curve(sim: pl.DataFrame, title: str = "Equity curve") -> None:
    curve = _equity_curve_df(sim)
    if curve.height == 0:
        return

    plt.figure(figsize=(10, 4))
    plt.plot(np.arange(curve.height), curve["total_pnl"].to_numpy())
    plt.xlabel("Event index")
    plt.ylabel("Total PnL")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_fill_imbalance(
    sim: pl.DataFrame, title: str = "Fill count and imbalance"
) -> None:
    fills = fill_stats(sim)

    plt.figure(figsize=(6, 4))
    plt.bar(["Bid fills", "Ask fills"], [fills["bid_fills"], fills["ask_fills"]])
    plt.title(f"{title} | imbalance={fills['fill_imbalance']:.3f}")
    plt.tight_layout()
    plt.show()


def plot_spread_capture(
    sim: pl.DataFrame, title: str = "Spread captured per fill"
) -> None:
    fills = _filled_rows(sim)
    if fills.height == 0:
        return

    fills = fills.with_columns(
        pl.when(pl.col("bid_filled"))
        .then(pl.col("mid") - pl.col("fill_price"))
        .otherwise(pl.col("fill_price") - pl.col("mid"))
        .alias("capture_$")
    )

    plt.figure(figsize=(8, 4))
    plt.hist(fills["capture_$"].to_numpy(), bins=40)
    plt.axvline(0.0, linewidth=1)
    plt.xlabel("Capture per fill ($)")
    plt.ylabel("Count")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_adverse_selection(
    sim: pl.DataFrame,
    horizons: Sequence[int] = (1, 10, 50),
    title: str = "Adverse selection after fills",
) -> None:
    adv = adverse_selection_after_fills(sim, horizons=horizons)
    if adv.height == 0:
        return

    plt.figure(figsize=(8, 4))
    plt.plot(
        adv["horizon_events"].to_numpy(),
        adv["mean_adverse_move_$"].to_numpy(),
        marker="o",
    )
    plt.axhline(0.0, linewidth=1)
    plt.xlabel("Horizon (events)")
    plt.ylabel("Mean adverse mid move ($)")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_drawdown(sim: pl.DataFrame, title: str = "Drawdown curve") -> None:
    curve = _equity_curve_df(sim)
    if curve.height == 0:
        return

    pnl = curve["total_pnl"].to_numpy()
    peak = np.maximum.accumulate(pnl)
    dd = pnl - peak

    plt.figure(figsize=(10, 4))
    plt.plot(dd)
    plt.axhline(0.0, linewidth=1)
    plt.xlabel("Event index")
    plt.ylabel("Drawdown")
    plt.title(f"{title} | max DD = {_max_drawdown_from_series(pnl):.2f}")
    plt.tight_layout()
    plt.show()


def plot_symbol_performance(
    sim: pl.DataFrame, title: str = "Performance by symbol"
) -> None:
    by_sym = performance_by_symbol(sim)
    if by_sym.height == 0:
        return

    plt.figure(figsize=(8, 4))
    plt.bar(by_sym["symbol"].to_list(), by_sym["total_pnl"].to_numpy())
    plt.axhline(0.0, linewidth=1)
    plt.ylabel("Total PnL")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def compare_performance_by_symbol(
    sim_a: pl.DataFrame,
    sim_b: pl.DataFrame,
    name_a: str = "touch_score",
    name_b: str = "naive_nbbo",
) -> pl.DataFrame:
    """
    Align `performance_by_symbol` for two runs (e.g. touch-score vs naive NBBO) and add ΔPnL.
    """
    a = performance_by_symbol(sim_a)
    b = performance_by_symbol(sim_b)
    if a.height == 0 and b.height == 0:
        return pl.DataFrame()

    a2 = a.select(
        "symbol",
        pl.col("total_pnl").alias(f"pnl_{name_a}"),
        pl.col("n_fill_events").alias(f"n_fills_{name_a}"),
    )
    b2 = b.select(
        "symbol",
        pl.col("total_pnl").alias(f"pnl_{name_b}"),
        pl.col("n_fill_events").alias(f"n_fills_{name_b}"),
    )
    out = a2.join(b2, on="symbol", how="outer").fill_null(0.0)
    out = out.with_columns(
        (pl.col(f"pnl_{name_a}") - pl.col(f"pnl_{name_b}")).alias("delta_pnl")
    )
    return out.sort("symbol")


def plot_strategy_comparison_by_symbol(
    sims: Dict[str, pl.DataFrame],
    value_col: str = "total_pnl",
    title: str = "Total PnL by symbol",
) -> None:
    """Grouped bars: one cluster per ticker, one bar per strategy."""
    if not sims:
        return

    per_strat: Dict[str, Dict[str, float]] = {}
    all_syms: set[str] = set()
    for name, sim in sims.items():
        ps = performance_by_symbol(sim)
        if ps.height == 0:
            per_strat[name] = {}
            continue
        d = {
            s: float(v) for s, v in zip(ps["symbol"].to_list(), ps[value_col].to_list())
        }
        per_strat[name] = d
        all_syms.update(d.keys())

    syms = sorted(all_syms)
    if not syms:
        return

    names = list(sims.keys())
    n_sym = len(syms)
    n_strat = len(names)
    x = np.arange(n_sym, dtype=float)
    w = min(0.8 / max(n_strat, 1), 0.28)

    plt.figure(figsize=(max(9.0, 0.5 * n_sym + 3.0), 4.5))
    for i, strat_name in enumerate(names):
        vals = [per_strat[strat_name].get(s, 0.0) for s in syms]
        plt.bar(
            x + (i - (n_strat - 1) / 2.0) * w,
            vals,
            width=w,
            label=strat_name,
        )
    plt.axhline(0.0, color="k", linewidth=0.9)
    plt.ylabel(value_col.replace("_", " "))
    plt.title(title)
    plt.xticks(x, syms, rotation=35, ha="right")
    plt.legend(fontsize=8, loc="best")
    plt.tight_layout()
    plt.show()


def plot_per_symbol_pnl_delta(
    sim_main: pl.DataFrame,
    sim_bench: pl.DataFrame,
    main_name: str = "touch_score",
    bench_name: str = "naive_nbbo",
    title: str = "Δ total PnL vs naive (NBBO both sides), by symbol",
) -> None:
    """Bars: touch-score total PnL minus naive total PnL for each symbol."""
    tab = compare_performance_by_symbol(sim_main, sim_bench, main_name, bench_name)
    if tab.height == 0 or "delta_pnl" not in tab.columns:
        return

    syms = tab["symbol"].to_list()
    d = tab["delta_pnl"].to_numpy()
    plt.figure(figsize=(max(8.0, 0.55 * len(syms)), 4.0))
    x = np.arange(len(syms))
    colors = np.where(d >= 0.0, "#2e8b57", "#cd5c5c")
    plt.bar(x, d, color=colors)
    plt.axhline(0.0, color="k", linewidth=0.9)
    plt.xticks(x, syms, rotation=35, ha="right")
    plt.ylabel("Δ $ (main − naive)")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_strategy_comparison(
    sims: Dict[str, pl.DataFrame], title: str = "Strategy comparison"
) -> None:
    comp = compare_strategies(sims)
    if comp.height == 0 or "total_pnl" not in comp.columns:
        return

    plt.figure(figsize=(8, 4))
    plt.bar(comp["strategy"].to_list(), comp["total_pnl"].to_numpy())
    plt.axhline(0.0, linewidth=1)
    plt.ylabel("Total PnL")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_robustness(
    robust_sims: Dict[str, pl.DataFrame], title: str = "Robustness checks"
) -> None:
    rob = robustness_summary(robust_sims)
    if rob.height == 0 or "total_pnl" not in rob.columns:
        return

    plt.figure(figsize=(9, 4))
    plt.bar(rob["scenario"].to_list(), rob["total_pnl"].to_numpy())
    plt.axhline(0.0, linewidth=1)
    plt.xticks(rotation=20, ha="right")
    plt.ylabel("Total PnL")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_regime_panels(sim: pl.DataFrame) -> None:
    regs = regime_performance(sim)

    if "by_hour" in regs:
        df = regs["by_hour"]
        plt.figure(figsize=(8, 4))
        plt.bar(df["hour"].to_numpy(), df["fills"].to_numpy())
        plt.xlabel("Hour")
        plt.ylabel("Fill count")
        plt.title("Fill count by hour")
        plt.tight_layout()
        plt.show()

    if "by_spread_bucket" in regs:
        df = regs["by_spread_bucket"]
        plt.figure(figsize=(8, 4))
        plt.bar(df["spread_bucket"].to_list(), df["fills"].to_numpy())
        plt.ylabel("Fill count")
        plt.title("Fill count by spread bucket")
        plt.tight_layout()
        plt.show()

    if "by_imb_bucket" in regs:
        df = regs["by_imb_bucket"]
        plt.figure(figsize=(8, 4))
        plt.bar(df["imb_bucket"].to_list(), df["fills"].to_numpy())
        plt.ylabel("Fill count")
        plt.title("Fill count by imbalance bucket")
        plt.tight_layout()
        plt.show()


def make_backtest_report(
    sim: pl.DataFrame,
    title: str = "Backtest report",
    adverse_horizons: Sequence[int] = (1, 10, 50),
    tick_size: float = 0.01,
    print_summary: bool = True,
) -> Dict[str, Any]:
    report = {
        "summary": summary_table(sim, tick_size=tick_size),
        "pnl_per_day": pnl_per_day(sim),
        "inventory_distribution": inventory_distribution(sim),
        "adverse_selection": adverse_selection_after_fills(
            sim, horizons=adverse_horizons
        ),
        "by_symbol": performance_by_symbol(sim),
        "poor_symbols": identify_poor_symbols(sim, n=5),
        "regimes": regime_performance(sim),
    }

    if print_summary:
        print(f"\n=== {title} ===")
        print(report["summary"])

    return report


def plot_full_backtest_report(sim: pl.DataFrame, title_prefix: str = "MM") -> None:
    plot_equity_curve(sim, title=f"{title_prefix} — equity curve")
    plot_pnl_per_day(sim, title=f"{title_prefix} — PnL per day")
    plot_inventory_distribution(sim, title=f"{title_prefix} — inventory distribution")
    plot_fill_imbalance(sim, title=f"{title_prefix} — fill count and imbalance")
    plot_spread_capture(sim, title=f"{title_prefix} — mean quoted spread captured")
    plot_adverse_selection(sim, title=f"{title_prefix} — adverse selection after fills")
    plot_drawdown(sim, title=f"{title_prefix} — drawdown")
    plot_symbol_performance(sim, title=f"{title_prefix} — performance by symbol")
    plot_regime_panels(sim)


def plot_full_backtest_report_by_symbol(
    sim: pl.DataFrame, title_prefix: str = "MM"
) -> None:
    """
    Call `plot_full_backtest_report` once per distinct `symbol`, when that column exists.

    Concatenated multi-ticker simulations are not one continuous time series; plot each
    name separately.
    """
    if "symbol" not in sim.columns:
        plot_full_backtest_report(sim, title_prefix=title_prefix)
        return
    for sym in sim["symbol"].unique().sort().to_list():
        plot_full_backtest_report(
            sim.filter(pl.col("symbol") == sym),
            title_prefix=f"{title_prefix} ({sym})",
        )


def prepare_symbol_df(
    df: pl.DataFrame,
    mkt_cfg: Any,
    symbol: str,
    selected_dates: List[Any],
) -> pl.DataFrame:
    return (
        df.filter(
            (pl.col("symbol") == symbol)
            & (pl.col("date").is_in(selected_dates))
            & (
                pl.col("ts_event")
                .dt.time()
                .is_between(mkt_cfg.market_open, mkt_cfg.market_close)
            )
        )
        .filter(pl.col("bid_px_00").is_not_null() & pl.col("ask_px_00").is_not_null())
        .filter(pl.col("ask_px_00") > pl.col("bid_px_00"))
        .sort("ts_event")
    )


def run_touch_score_backtest(
    mkt_cfg: Any,
    strat_cfg: Any,
    df: pl.DataFrame,
    symbols: Sequence[str],
    start_day: int,
    n_days: int,
    fill_model: str = "size_threshold_haircut",
    naive_mode: bool = False,
) -> pl.DataFrame:
    """One concatenated simulation path per symbol (each starts PnL at 0)."""
    parts: List[pl.DataFrame] = []
    for sym in symbols:
        all_dates = df.filter(pl.col("symbol") == sym)["date"].unique().sort()
        if all_dates.len() <= start_day:
            continue
        selected = all_dates[start_day : start_day + n_days].to_list()
        if not selected:
            continue
        d_sym = prepare_symbol_df(df, mkt_cfg, sym, selected)
        if d_sym.height == 0:
            continue
        parts.append(
            simulate_strategy(
                mkt_cfg,
                strat_cfg,
                d_sym,
                fill_model=fill_model,
                naive_mode=naive_mode,
            )
        )
    if not parts:
        return pl.DataFrame()
    # Per-symbol runs can infer Int64 vs Float64 on the same logical column; align dtypes.
    return pl.concat(parts, how="vertical_relaxed")


def make_touch_score_runner(
    symbols: Sequence[str],
    start_day: int,
    n_days: int,
) -> Callable[..., pl.DataFrame]:
    """
    Adapter for run_robustness_checks: fixes symbol list / calendar window while varying df or mkt_cfg.
    """

    def _run(
        mkt_cfg: Any,
        strat_cfg: Any,
        df_in: pl.DataFrame,
        fill_model: str = "size_threshold_haircut",
        naive_mode: bool = False,
    ) -> pl.DataFrame:
        return run_touch_score_backtest(
            mkt_cfg,
            strat_cfg,
            df_in,
            symbols,
            start_day,
            n_days,
            fill_model=fill_model,
            naive_mode=naive_mode,
        )

    return _run
