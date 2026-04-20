import os
import polars as pl


def preprocess_trades(
    mkt_cfg, df: pl.DataFrame, force_rewrite=True, verbose=True
) -> pl.DataFrame:
    if (
        mkt_cfg.cache_raw_path
        and os.path.exists(mkt_cfg.cache_raw_path)
        and not force_rewrite
    ):
        if verbose:
            print(f"Loading from cache: {mkt_cfg.cache_raw_path}")
        return pl.read_parquet(mkt_cfg.cache_raw_path)

    keys = ["symbol", "ts_event"]

    state_cols = [
        "bid_px_00",
        "ask_px_00",
        "bid_sz_00",
        "ask_sz_00",
        "bid_ct_00",
        "ask_ct_00",
    ]

    keep_cols = [
        "ts_event",
        "event_idx",
        "action",
        "side",
        "depth",
        "price",
        "size",
        *state_cols,
        "symbol",
    ]

    if verbose:
        print("\n=== PREPROCESS TRADES ===")
        print(f"Initial rows: {df.height}")

    # ------------------------------------------------------------
    # 1) Prepare + relabel T/N -> A/B
    # ------------------------------------------------------------
    df = (
        df.with_columns(
            pl.when((pl.col("action") == "T") & (pl.col("side") == "N"))
            .then(
                pl.when(pl.col("price") == pl.col("bid_px_00"))
                .then(pl.lit("A"))
                .when(pl.col("price") == pl.col("ask_px_00"))
                .then(pl.lit("B"))
                .otherwise(pl.lit("N"))
            )
            .otherwise(pl.col("side"))
            .alias("side"),
        )
        .filter(
            (pl.col("action") != "T")
            | (pl.col("price") == pl.col("bid_px_00"))
            | (pl.col("price") == pl.col("ask_px_00"))
        )
        .with_row_index("event_idx")
        .select(keep_cols)
        .sort(keys + ["event_idx"])
    )

    if verbose:
        print(f"After BBO filter: {df.height}")

    # ------------------------------------------------------------
    # 2) Identify clusters (same timestamp)
    # ------------------------------------------------------------
    cluster_info = (
        df.group_by(keys)
        .agg(
            (pl.col("action") == "T").any().alias("has_T"),
            pl.col("action").last().alias("last_action"),
        )
        .with_columns(
            (pl.col("has_T") & (pl.col("last_action") == "C")).alias("valid_cluster"),
            (pl.col("has_T") & (pl.col("last_action") != "C")).alias(
                "anomalous_cluster"
            ),
        )
        .drop("last_action")
    )

    if verbose:
        print(f"Total clusters: {cluster_info.height}")
        print(f"Valid clusters: {cluster_info.filter(pl.col('valid_cluster')).height}")
        print(
            f"Anomalous clusters (dropped): {cluster_info.filter(pl.col('anomalous_cluster')).height}"
        )

    df = df.join(cluster_info, on=keys, how="left", validate="m:1")

    # ------------------------------------------------------------
    # 3) Get POST-trade state = last cancel in cluster
    # ------------------------------------------------------------
    post_state = (
        df.filter(pl.col("valid_cluster") & (pl.col("action") == "C"))
        .group_by(keys)
        .agg(
            pl.col("event_idx").max().alias("post_event_idx"),
            *[
                pl.col(c).sort_by("event_idx").last().alias(f"{c}_post")
                for c in state_cols
            ],
        )
    )

    # ------------------------------------------------------------
    # 4) Get all trades inside valid clusters
    # ------------------------------------------------------------
    valid_trades = (
        df.filter(pl.col("valid_cluster") & (pl.col("action") == "T"))
        .join(post_state, on=keys)
        .sort(keys + ["event_idx"])
    )

    if verbose:
        print(f"Trade rows in valid clusters: {valid_trades.height}")

    # ------------------------------------------------------------
    # 5) Merge trades per cluster
    # ------------------------------------------------------------
    merged_trades = (
        valid_trades.group_by(keys)
        .agg(
            pl.lit("T").alias("action"),
            pl.col("side").first().alias("side"),
            pl.col("depth").first().alias("depth"),
            ((pl.col("price") * pl.col("size")).sum() / pl.col("size").sum()).alias(
                "price"
            ),  # VWAP
            pl.col("size").sum().alias("size"),
            pl.col("event_idx").last().alias("event_idx"),
            *[
                pl.col(f"{c}_post").last().alias(c) for c in state_cols
            ],  # Post-trade book state
        )
        .select(keep_cols)
    )

    if verbose:
        print(f"Merged trades: {merged_trades.height}")
        print(
            f"Size before: {valid_trades['size'].sum()} | after: {merged_trades['size'].sum()}"
        )

    # ------------------------------------------------------------
    # 6) Keep rows not part of any trade cluster
    # ------------------------------------------------------------
    remaining = df.filter(
        (~pl.col("valid_cluster") & ~pl.col("anomalous_cluster"))
        | (pl.col("valid_cluster") & ~pl.col("action").is_in(["T", "C"]))
    ).select(keep_cols)

    if verbose:
        print(f"Remaining rows kept: {remaining.height}")

        n_removed_T = df.filter(
            pl.col("valid_cluster") & (pl.col("action") == "T")
        ).height
        n_removed_C = df.filter(
            pl.col("valid_cluster") & (pl.col("action") == "C")
        ).height

        print(f"Removed T rows: {n_removed_T}")
        print(f"Removed C rows: {n_removed_C}")

    out = pl.concat([remaining, merged_trades], how="vertical").sort(
        ["symbol", "ts_event", "event_idx"]
    )

    if verbose:
        print(f"Final rows: {out.height}")
        print("=== DONE ===\n")

    out = out.with_columns(
        [
            pl.col("ts_event").dt.convert_time_zone("America/New_York"),
            pl.col("ts_event").dt.date().alias("date"),
            pl.col("bid_sz_00").cast(pl.Float64),
            pl.col("ask_sz_00").cast(pl.Float64),
            pl.col("size").cast(pl.Float64),
        ]
    ).with_columns(
        minute_of_day=pl.col("ts_event").dt.hour().cast(pl.Int32) * 60
        + pl.col("ts_event").dt.minute().cast(pl.Int32)
    )

    if mkt_cfg.cache_raw_path:
        dirpath = os.path.dirname(mkt_cfg.cache_raw_path)
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)
        out.write_parquet(mkt_cfg.cache_raw_path)
        if verbose:
            print(f"Saved processed data to cache: {mkt_cfg.cache_raw_path}")

    return out
