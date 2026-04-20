import polars as pl
from config import MarketConfig, StrategyConfig
from helpers import clip


def add_top_of_book_features(mkt_cfg, df: pl.DataFrame) -> pl.DataFrame:
    valid_book = (
        pl.col("bid_px_00").is_not_null()
        & pl.col("ask_px_00").is_not_null()
        & (pl.col("bid_px_00") > 0)
        & (pl.col("ask_px_00") > 0)
        & (pl.col("ask_px_00") >= pl.col("bid_px_00"))
        & (pl.col("bid_sz_00") > 0)
        & (pl.col("ask_sz_00") > 0)
    )

    out = (
        df.with_columns(
            [
                valid_book.alias("valid_book"),
            ]
        )
        .with_columns(
            [
                pl.when(pl.col("valid_book"))
                .then((pl.col("bid_px_00") + pl.col("ask_px_00")) / 2.0)
                .otherwise(None)
                .alias("midprice"),
                pl.when(pl.col("valid_book"))
                .then(pl.col("ask_px_00") - pl.col("bid_px_00"))
                .otherwise(None)
                .alias("spread"),
                pl.when(pl.col("valid_book"))
                .then((pl.col("ask_px_00") - pl.col("bid_px_00")) / mkt_cfg.tick_size)
                .otherwise(None)
                .alias("spread_ticks"),
            ]
        )
        .with_columns(
            [
                pl.when(pl.col("valid_book"))
                .then(pl.col("spread") / pl.col("midprice") * 1e4)
                .otherwise(None)
                .alias("rel_spread_bps"),
                pl.when(pl.col("valid_book"))
                .then(
                    (pl.col("bid_sz_00") - pl.col("ask_sz_00"))
                    / (pl.col("bid_sz_00") + pl.col("ask_sz_00"))
                )
                .otherwise(None)
                .alias("queue_imbalance"),
                pl.when(pl.col("valid_book"))
                .then(
                    (
                        pl.col("bid_px_00") * pl.col("ask_sz_00")
                        + pl.col("ask_px_00") * pl.col("bid_sz_00")
                    )
                    / (pl.col("bid_sz_00") + pl.col("ask_sz_00"))
                )
                .otherwise(None)
                .alias("microprice"),
            ]
        )
    )

    return out


def add_basic_features(df: pl.DataFrame) -> pl.DataFrame:
    """
    Base microstructure features.
    """
    return df.with_columns(
        mid=(pl.col("bid_px_00") + pl.col("ask_px_00")) / 2.0,
        spread=pl.col("ask_px_00") - pl.col("bid_px_00"),
        queue_imbalance=(
            (pl.col("bid_sz_00") - pl.col("ask_sz_00"))
            / (pl.col("bid_sz_00") + pl.col("ask_sz_00") + 1e-9)
        ),
        microprice=(
            pl.col("ask_px_00") * pl.col("bid_sz_00")
            + pl.col("bid_px_00") * pl.col("ask_sz_00")
        )
        / (pl.col("bid_sz_00") + pl.col("ask_sz_00") + 1e-9),
    ).with_columns(alpha_micro=(pl.col("microprice") - pl.col("mid")))


def add_rolling_state(
    mkt_cfg: MarketConfig, strat_cfg: StrategyConfig, df: pl.DataFrame
) -> pl.DataFrame:

    return df.with_columns(
        spread_ticks=pl.col("spread") / mkt_cfg.tick_size,
        dmid_ticks=(pl.col("mid") - pl.col("mid").shift(1).over(mkt_cfg.group_keys))
        / mkt_cfg.tick_size,
        buyer_mo_size=pl.when((pl.col("action") == "T") & (pl.col("side") == "B"))
        .then(pl.col("size"))
        .otherwise(0.0),
        seller_mo_size=pl.when((pl.col("action") == "T") & (pl.col("side") == "A"))
        .then(pl.col("size"))
        .otherwise(0.0),
    ).with_columns(
        sigma_mid_ticks=pl.col("dmid_ticks")
        .rolling_std(
            window_size=strat_cfg.vol_window_events,
            min_samples=2,
        )
        .over(mkt_cfg.group_keys),
        buy_mo_rate=pl.col("buyer_mo_size")
        .rolling_mean(
            window_size=strat_cfg.flow_window_events,
            min_samples=1,
        )
        .over(mkt_cfg.group_keys),
        sell_mo_rate=pl.col("seller_mo_size")
        .rolling_mean(
            window_size=strat_cfg.flow_window_events,
            min_samples=1,
        )
        .over(mkt_cfg.group_keys),
    )


def add_fair_price(
    mkt_cfg: MarketConfig, strat_cfg: StrategyConfig, df: pl.DataFrame
) -> pl.DataFrame:
    max_dev = strat_cfg.max_fair_edge_ticks * mkt_cfg.tick_size

    imb_edge = strat_cfg.w_imb * pl.col("queue_imbalance") * (pl.col("spread") / 2.0)
    fair_edge = clip(imb_edge, -max_dev, max_dev)

    return df.with_columns(fair_price=(pl.col("mid") + fair_edge))


def add_half_spread(
    mkt_cfg: MarketConfig, strat_cfg: StrategyConfig, df: pl.DataFrame
) -> pl.DataFrame:
    half_spread_ticks_raw = strat_cfg.spread_weight * pl.col(
        "spread_ticks"
    ) + strat_cfg.vol_weight_ticks * pl.col("sigma_mid_ticks")

    return df.with_columns(
        half_spread_ticks=clip(
            half_spread_ticks_raw,
            strat_cfg.min_half_spread_ticks,
            strat_cfg.max_half_spread_ticks,
        )
    ).with_columns(half_spread=(pl.col("half_spread_ticks") * mkt_cfg.tick_size))


def prepare_simulation_input(
    mkt_cfg: MarketConfig, strat_cfg: StrategyConfig, df: pl.DataFrame
) -> pl.DataFrame:
    return (
        df.pipe(lambda x: add_basic_features(x))
        .pipe(lambda x: add_rolling_state(mkt_cfg, strat_cfg, x))
        .pipe(lambda x: add_fair_price(mkt_cfg, strat_cfg, x))
        .pipe(lambda x: add_half_spread(mkt_cfg, strat_cfg, x))
        .drop_nulls(
            subset=[
                "mid",
                "spread",
                "bid_px_00",
                "ask_px_00",
                "fair_price",
                "half_spread",
                "sigma_mid_ticks",
                "buy_mo_rate",
                "sell_mo_rate",
            ]
        )
        .sort("event_idx")
    )


def _prepare_base(
    mkt_cfg: MarketConfig,
    strat_cfg: StrategyConfig,
    df: pl.DataFrame,
    naive_mode: bool = False,
) -> pl.DataFrame:
    if naive_mode:
        return (
            df.pipe(lambda x: add_basic_features(x))
            .drop_nulls(subset=["mid", "bid_px_00", "ask_px_00"])
            .sort("event_idx")
        )
    return (
        df.pipe(lambda x: add_basic_features(x))
        .pipe(lambda x: add_rolling_state(mkt_cfg, strat_cfg, x))
        .pipe(lambda x: add_fair_price(mkt_cfg, strat_cfg, x))
        .pipe(lambda x: add_half_spread(mkt_cfg, strat_cfg, x))
        .drop_nulls(
            subset=["mid", "bid_px_00", "ask_px_00", "fair_price", "half_spread"]
        )
        .sort("event_idx")
    )
