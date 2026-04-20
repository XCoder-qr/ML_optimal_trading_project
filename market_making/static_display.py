import polars as pl
from config import MarketConfig, StrategyConfig
from helpers import floor_to_tick, ceil_to_tick, round_to_tick
from market_making import (
    add_basic_features,
    add_rolling_state,
    add_fair_price,
    add_half_spread,
)


def zero_inventory_frame(df: pl.DataFrame) -> pl.DataFrame:
    return df.select(["event_idx"]).with_columns(pl.lit(0.0).alias("inventory"))


def add_inventory_quotes(
    mkt_cfg: MarketConfig,
    strat_cfg: StrategyConfig,
    df: pl.DataFrame,
    inventory_df: pl.DataFrame,
) -> pl.DataFrame:
    inv_ratio = (pl.col("inventory").abs() / strat_cfg.inventory_soft_limit).clip(
        0.0, 2.0
    )

    out = (
        df.join(
            inventory_df.select(["event_idx", "inventory"]),
            on="event_idx",
            how="left",
        )
        .with_columns(
            inventory_skew=(
                pl.col("inventory")
                * strat_cfg.inventory_skew_ticks_per_share
                * mkt_cfg.tick_size
            )
        )
        .with_columns(
            reservation_price=pl.col("fair_price") - pl.col("inventory_skew"),
            half_spread_inv=pl.col("half_spread")
            * (1.0 + strat_cfg.inventory_widen_mult * inv_ratio),
        )
        .with_columns(
            bid_quote_raw=pl.col("reservation_price") - pl.col("half_spread_inv"),
            ask_quote_raw=pl.col("reservation_price") + pl.col("half_spread_inv"),
        )
    )

    if strat_cfg.passive_only:
        out = out.with_columns(
            bid_quote=floor_to_tick(
                pl.min_horizontal(pl.col("bid_quote_raw"), pl.col("bid_px_00")),
                mkt_cfg.tick_size,
            ),
            ask_quote=ceil_to_tick(
                pl.max_horizontal(pl.col("ask_quote_raw"), pl.col("ask_px_00")),
                mkt_cfg.tick_size,
            ),
        )
    else:
        out = out.with_columns(
            bid_quote=round_to_tick(pl.col("bid_quote_raw"), mkt_cfg.tick_size),
            ask_quote=round_to_tick(pl.col("ask_quote_raw"), mkt_cfg.tick_size),
        )

    return out.with_columns(
        [
            pl.min_horizontal(
                pl.col("bid_quote"), pl.col("ask_quote") - mkt_cfg.tick_size
            ).alias("bid_quote"),
            pl.max_horizontal(
                pl.col("ask_quote"), pl.col("bid_quote") + mkt_cfg.tick_size
            ).alias("ask_quote"),
        ]
    ).sort("event_idx")


def add_quote_sizes(strat_cfg: StrategyConfig, df: pl.DataFrame) -> pl.DataFrame:
    bid_scale = (1.0 - pl.col("inventory") / strat_cfg.max_inventory).clip(0.0, 1.5)
    ask_scale = (1.0 + pl.col("inventory") / strat_cfg.max_inventory).clip(0.0, 1.5)

    return (
        df.with_columns(
            bid_qty_raw=(bid_scale * strat_cfg.base_quote_size).round(),
            ask_qty_raw=(ask_scale * strat_cfg.base_quote_size).round(),
        )
        .with_columns(
            bid_qty_raw=pl.max_horizontal(
                pl.lit(strat_cfg.min_quote_size), pl.col("bid_qty_raw")
            ),
            ask_qty_raw=pl.max_horizontal(
                pl.lit(strat_cfg.min_quote_size), pl.col("ask_qty_raw")
            ),
        )
        .with_columns(
            bid_qty=pl.when(pl.col("inventory") >= strat_cfg.max_inventory)
            .then(0)
            .otherwise(pl.col("bid_qty_raw")),
            ask_qty=pl.when(pl.col("inventory") <= -strat_cfg.max_inventory)
            .then(0)
            .otherwise(pl.col("ask_qty_raw")),
        )
        .drop(["bid_qty_raw", "ask_qty_raw"])
    )


def build_quote_model(
    mkt_cfg: MarketConfig,
    strat_cfg: StrategyConfig,
    df: pl.DataFrame,
    inventory_df: pl.DataFrame,
) -> pl.DataFrame:
    return (
        df.pipe(lambda x: add_basic_features(x))
        .pipe(lambda x: add_rolling_state(mkt_cfg, strat_cfg, x))
        .pipe(lambda x: add_fair_price(mkt_cfg, strat_cfg, x))
        .pipe(lambda x: add_half_spread(mkt_cfg, strat_cfg, x))
        .pipe(lambda x: add_inventory_quotes(mkt_cfg, strat_cfg, x, inventory_df))
        .pipe(lambda x: add_quote_sizes(strat_cfg, x))
    )
