import polars as pl
import numpy as np
import matplotlib.pyplot as plt


def _prepare_exec_view(sim: pl.DataFrame) -> pl.DataFrame:
    cols = set(sim.columns)

    has_old_passive = {"passive_fill_qty", "passive_fill_price"}.issubset(cols)
    has_old_active = {"active_exit_qty", "active_exit_price"}.issubset(cols)
    has_new_fill = {"fill_qty", "fill_price"}.issubset(cols)

    out = sim

    if has_old_passive:
        pass
    elif has_new_fill:
        out = out.with_columns(
            passive_fill_qty=pl.col("fill_qty"),
            passive_fill_price=pl.col("fill_price"),
        )
    else:
        out = out.with_columns(
            passive_fill_qty=pl.lit(0),
            passive_fill_price=pl.lit(0.0),
        )

    if has_old_active:
        pass
    else:
        out = out.with_columns(
            active_exit_qty=pl.lit(0),
            active_exit_price=pl.lit(0.0),
        )

    out = out.with_columns(
        fill_qty_eff=(pl.col("passive_fill_qty") + pl.col("active_exit_qty")),
        fill_price_eff=pl.when(pl.col("passive_fill_qty") > 0)
        .then(pl.col("passive_fill_price"))
        .otherwise(
            pl.when(pl.col("active_exit_qty") > 0)
            .then(pl.col("active_exit_price"))
            .otherwise(
                pl.when(
                    pl.col("bid_filled") | pl.col("ask_filled")
                    if {"bid_filled", "ask_filled"}.issubset(cols)
                    else pl.lit(False)
                )
                .then(pl.col("passive_fill_price"))
                .otherwise(pl.lit(0.0))
            )
        ),
    )

    return out


def _print_summary(name: str, sim: pl.DataFrame) -> None:
    simx = _prepare_exec_view(sim)

    trading = simx.filter(~pl.col("terminal_liq"))
    terminal = simx.filter(pl.col("terminal_liq"))

    fills = trading.filter(
        (pl.col("bid_filled") | pl.col("ask_filled")) | (pl.col("active_exit_qty") > 0)
    )

    sc = (
        fills.with_columns(
            ((pl.col("fill_price_eff") - pl.col("mid")).abs()).alias("sc")
        )["sc"].mean()
        if fills.height > 0
        else float("nan")
    )

    pre_inv = int(trading[-1]["inventory"][0]) if trading.height > 0 else 0
    post_inv = int(terminal[-1]["inventory"][0]) if terminal.height > 0 else pre_inv
    last = terminal[-1] if terminal.height > 0 else trading[-1]

    print(f"\n{'─' * 60}")
    print(f"  {name}")
    print(f"{'─' * 60}")
    print(
        f"  Bid / Ask fills           : {trading['bid_filled'].sum():,} / {trading['ask_filled'].sum():,}"
    )
    print(f"  Passive fill volume       : {trading['passive_fill_qty'].sum():,} shares")
    print(f"  Active exit volume        : {trading['active_exit_qty'].sum():,} shares")
    print(f"  Total executed volume     : {fills['fill_qty_eff'].sum():,} shares")
    print(f"  Avg execution distance    : ${sc:.4f}")
    print(f"  Inventory before terminal liq: {pre_inv:+,}")
    print(f"  Inventory after  terminal liq: {post_inv:+,}")
    print(f"  Final realized PnL        : ${float(last['realized_pnl'][0]):,.2f}")
    print(f"  Final overnight gap PnL   : ${float(last['overnight_gap_pnl'][0]):,.2f}")
    print(f"  Final EOD liq cost        : ${float(last['eod_liq_cost'][0]):,.2f}")
    print(f"  Final MM PnL              : ${float(last['mm_pnl'][0]):,.2f}")
    print(f"  Final total PnL           : ${float(last['total_pnl'][0]):,.2f}")

    dates_sorted = simx["date"].unique().sort().to_list()

    night_gaps: dict = {}
    for i, d in enumerate(dates_sorted):
        if i == len(dates_sorted) - 1:
            night_gaps[d] = 0.0
        else:
            nd = dates_sorted[i + 1]
            ovn_at_next_open = float(
                simx.filter(pl.col("date") == nd)["overnight_gap_pnl"][0]
            )
            ovn_at_this_close = float(
                trading.filter(pl.col("date") == d)[-1]["overnight_gap_pnl"][0]
            )
            night_gaps[d] = ovn_at_next_open - ovn_at_this_close

    has_pre_eod = "pre_eod_inventory" in simx.columns
    if has_pre_eod:
        hdr = (
            f"\n  {'Date':<12}  {'Execs':>6}  {'Inv (pre-liq)':>14}  {'Cash (pre-liq)':>16}"
            f"  {'InvVal (pre-liq)':>18}  {'Inv (close)':>12}  {'Cash (close)':>15}"
            f"  {'Inv Val (close)':>18}  {'Day PnL':>10}  {'Day MM PnL':>10}"
            f"  {'Gap(→next)':>10}  {'Day LiqCost':>11}"
        )
    else:
        hdr = (
            f"\n  {'Date':<12}  {'Execs':>6}  {'Inv (close)':>12}"
            f"  {'Cash (close)':>15}  {'Inv Val (close)':>18}"
            f"  {'Day PnL':>10}  {'Day MM PnL':>10}  {'Gap(→next)':>10}  {'Day LiqCost':>11}"
        )
    print(hdr)

    prev_total_pnl = 0.0
    prev_mm_pnl = 0.0
    prev_liq_cost = 0.0

    for d in dates_sorted:
        dd_trade = trading.filter(pl.col("date") == d)
        dd_all = simx.filter(pl.col("date") == d)

        dfl = dd_trade.filter(
            (pl.col("bid_filled") | pl.col("ask_filled"))
            | (pl.col("active_exit_qty") > 0)
        )
        ref = dd_all[-1]
        last_trade = dd_trade[-1]

        close_inv = int(last_trade["inventory"][0])
        close_cash = float(last_trade["cash"][0])
        close_invval = float(last_trade["unrealized_pnl"][0])

        if has_pre_eod:
            pre_liq_inv = int(last_trade["pre_eod_inventory"][0])
            pre_liq_cash = float(last_trade["pre_eod_cash"][0])
            pre_liq_invval = float(last_trade["pre_eod_unrealized_pnl"][0])

        cum_total = float(ref["total_pnl"][0])
        cum_mm = float(ref["mm_pnl"][0])
        cum_liq = float(ref["eod_liq_cost"][0])

        day_total = cum_total - prev_total_pnl
        day_mm = cum_mm - prev_mm_pnl
        day_liq = cum_liq - prev_liq_cost

        prev_total_pnl = cum_total
        prev_mm_pnl = cum_mm
        prev_liq_cost = cum_liq

        if has_pre_eod:
            print(
                f"  {str(d):<12}  {dfl.height:>6,}"
                f"  {pre_liq_inv:>+14,}  {pre_liq_cash:>+16,.2f}"
                f"  {pre_liq_invval:>+18,.2f}  {close_inv:>+12,}"
                f"  {close_cash:>+15,.2f}  {close_invval:>+18,.2f}"
                f"  {day_total:>+10.2f}  {day_mm:>+10.2f}"
                f"  {night_gaps[d]:>+10.2f}  {day_liq:>+11.2f}"
            )
        else:
            print(
                f"  {str(d):<12}  {dfl.height:>6,}"
                f"  {close_inv:>+12,}"
                f"  {close_cash:>+15,.2f}  {close_invval:>+18,.2f}"
                f"  {day_total:>+10.2f}  {day_mm:>+10.2f}"
                f"  {night_gaps[d]:>+10.2f}  {day_liq:>+11.2f}"
            )


def plot_pnl_decomposition_comparison(
    sims: dict,
    strat_cfg,
    symbol: str,
    show: bool = True,
):

    _STYLE_CYCLE = ["-", "--", "-.", (0, (3, 1, 1, 1)), (0, (5, 2)), (0, (1, 1))]
    _DAY_COLORS = ["#e8f0fb", "#fef3e2"]

    sims_norm = {lbl: _prepare_exec_view(sim) for lbl, sim in sims.items()}

    labels = list(sims_norm.keys())
    sim_list = list(sims_norm.values())

    cmap = plt.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(len(labels))]
    styles = [_STYLE_CYCLE[i % len(_STYLE_CYCLE)] for i in range(len(labels))]

    sim_ref = sim_list[0]

    def _build_time_map(sim_ref: pl.DataFrame, gap_units: float = 120.0):
        """
        Build a compressed x-axis across trading days.

        Each day is plotted using only its observed event span:
            x = day_offset + seconds_since_day_start

        Non-trading gaps between days are removed and replaced by a small
        artificial separator of size `gap_units`.
        """
        day_dates = sim_ref["date"].unique().sort().to_list()

        day_starts = []
        day_ends = []
        day_durations = []

        for d in day_dates:
            day_df = sim_ref.filter(pl.col("date") == d).sort("ts_event")
            t0 = day_df["ts_event"][0]
            t1 = day_df["ts_event"][-1]
            day_starts.append(t0)
            day_ends.append(t1)
            day_durations.append((t1 - t0).total_seconds())

        offsets = []
        cur = 0.0
        for dur in day_durations:
            offsets.append(cur)
            cur += dur + gap_units

        day_centers = [off + dur / 2.0 for off, dur in zip(offsets, day_durations)]
        total_span = cur - gap_units if len(day_dates) > 0 else 0.0

        day_start_np = np.array(day_starts, dtype="datetime64[ns]")
        offsets_np = np.array(offsets, dtype=float)

        def map_ts(ts_array):
            ts_np = np.asarray(ts_array, dtype="datetime64[ns]")
            day_idx = np.searchsorted(day_start_np, ts_np, side="right") - 1
            day_idx = np.clip(day_idx, 0, len(day_start_np) - 1)

            secs_from_day_start = (ts_np - day_start_np[day_idx]).astype(
                "timedelta64[ns]"
            ).astype(np.int64) / 1e9
            return offsets_np[day_idx] + secs_from_day_start

        return {
            "day_dates": day_dates,
            "day_starts": day_starts,
            "day_ends": day_ends,
            "day_durations": day_durations,
            "offsets": offsets,
            "day_centers": day_centers,
            "total_span": total_span,
            "gap_units": gap_units,
            "map_ts": map_ts,
        }

    def _format_compact_time(seconds):
        seconds = float(seconds)
        if seconds < 60:
            return f"{seconds:.0f}s"
        minutes = seconds / 60.0
        if minutes < 60:
            return f"{minutes:.0f}m"
        hours = minutes / 60.0
        return f"{hours:.1f}h"

    def _add_day_lines(ax, time_map):
        """
        Shade each trading day, draw separators, and label day centers.
        """
        ylim = ax.get_ylim()
        day_dates = time_map["day_dates"]
        day_starts = time_map["day_starts"]
        day_ends = time_map["day_ends"]
        offsets = time_map["offsets"]

        for i, (d, t0, t1, off) in enumerate(
            zip(day_dates, day_starts, day_ends, offsets)
        ):
            dur = (t1 - t0).total_seconds()
            x0 = off
            x1 = off + dur

            ax.axvspan(x0, x1, color=_DAY_COLORS[i % 2], alpha=0.35, zorder=0)

            if i > 0:
                ax.axvline(x0, color="#888888", lw=0.9, ls="--", alpha=0.8, zorder=1)

            ax.text(
                (x0 + x1) / 2.0,
                ylim[1],
                str(d),
                fontsize=7,
                color="#444444",
                va="top",
                ha="center",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.6),
            )

        ax.set_xlim(0, time_map["total_span"])

    time_map = _build_time_map(sim_ref, gap_units=120.0)
    day_dates = time_map["day_dates"]

    detailed_figs = {}

    for sim, lbl, col, ls in zip(sim_list, labels, colors, styles):
        sp = sim.filter(~pl.col("terminal_liq")).sort("ts_event")
        ts_raw = sp["ts_event"].to_numpy()
        x = time_map["map_ts"](ts_raw)
        mid = sp["mid"].to_numpy()

        fig, axes = plt.subplots(4, 1, figsize=(14, 15), sharex=True)

        axes[0].plot(
            x,
            sp["total_pnl"].to_numpy(),
            label="Total P&L (MtM)",
            color="steelblue",
            lw=1.0,
        )
        axes[0].plot(
            x,
            sp["mm_pnl"].to_numpy(),
            label="MM P&L (ex gap+liq)",
            color="seagreen",
            lw=0.9,
            ls="--",
        )
        axes[0].plot(
            x,
            sp["overnight_gap_pnl"].to_numpy(),
            label="Overnight gap (cumul)",
            color="tomato",
            lw=0.8,
            ls=":",
        )
        axes[0].axhline(0, color="k", lw=0.4)
        axes[0].set_ylabel("P&L ($)")
        axes[0].legend(fontsize=8, loc="upper left")
        axes[0].set_title(f"Part IV — {lbl} ({symbol}, {len(day_dates)} days)")

        axes[1].plot(x, sp["inventory"].to_numpy(), color="purple", lw=0.8)
        axes[1].axhline(0, color="k", lw=0.4, ls="--")
        axes[1].set_ylabel("Inventory")

        bid_idx = np.where(sp["bid_filled"].to_numpy())[0]
        ask_idx = np.where(sp["ask_filled"].to_numpy())[0]
        fp = sp["fill_price_eff"].to_numpy()

        axes[2].scatter(
            x[bid_idx],
            fp[bid_idx],
            s=4,
            color="green",
            label="bid fill",
            alpha=0.6,
            zorder=3,
        )
        axes[2].scatter(
            x[ask_idx],
            fp[ask_idx],
            s=4,
            color="red",
            label="ask fill",
            alpha=0.6,
            zorder=3,
        )
        axes[2].plot(x, mid, color="grey", lw=0.5, label="mid", alpha=0.6)
        axes[2].set_ylabel("Price ($)")
        axes[2].legend(fontsize=8, loc="upper left")

        fills_idx = np.where(sp["bid_filled"].to_numpy() | sp["ask_filled"].to_numpy())[
            0
        ]
        sc = np.abs(sp["fill_price_eff"].to_numpy()[fills_idx] - mid[fills_idx])
        axes[3].scatter(x[fills_idx], sc * 100, s=4, color="darkorange", alpha=0.7)
        axes[3].set_ylabel("Exec distance (¢)")
        axes[3].set_xlabel("Compressed trading time")

        for ax in axes:
            ax.autoscale()
            _add_day_lines(ax, time_map)
            ax.grid(alpha=0.2)

        plt.tight_layout()

        if show:
            plt.show()
        else:
            plt.close(fig)

        detailed_figs[lbl] = fig

    fig_comp, axes2 = plt.subplots(4, 1, figsize=(14, 13), sharex=True)

    for sim, lbl, col, ls in zip(sim_list, labels, colors, styles):
        sp = sim.filter(~pl.col("terminal_liq")).sort("ts_event")
        x = time_map["map_ts"](sp["ts_event"].to_numpy())

        axes2[0].plot(
            x,
            sp["total_pnl"].to_numpy(),
            lw=0.9,
            label=lbl,
            color=col,
            ls=ls,
        )
        axes2[1].plot(
            x,
            sp["mm_pnl"].to_numpy(),
            lw=0.9,
            label=lbl,
            color=col,
            ls=ls,
        )
        axes2[2].plot(
            x,
            sp["inventory"].to_numpy(),
            lw=0.9,
            label=lbl,
            color=col,
            ls=ls,
        )

        cum_vol = np.cumsum(sp["fill_qty_eff"].to_numpy())
        total_vol = int(cum_vol[-1]) if len(cum_vol) > 0 else 0
        axes2[3].plot(
            x,
            cum_vol,
            lw=0.9,
            label=f"{lbl}  (total: {total_vol:,})",
            color=col,
            ls=ls,
        )

    axes2[0].axhline(0, color="k", lw=0.4)
    axes2[0].set_ylabel("Total P&L ($)")
    axes2[0].legend(fontsize=8, loc="upper left")
    axes2[0].set_title(f"Part IV — Strategy comparison ({symbol})")

    axes2[1].axhline(0, color="k", lw=0.4)
    axes2[1].set_ylabel("MM P&L ($)\n(ex overnight & liq)")
    axes2[1].legend(fontsize=8, loc="upper left")

    axes2[2].axhline(0, color="k", lw=0.4, ls="--")
    axes2[2].set_ylabel("Inventory (shares)")
    axes2[2].legend(fontsize=8, loc="upper left")

    axes2[3].set_ylabel("Cumulative volume")
    axes2[3].set_xlabel("Compressed trading time")
    axes2[3].legend(fontsize=8, loc="upper left")

    for ax in axes2:
        ax.autoscale()
        _add_day_lines(ax, time_map)
        ax.grid(alpha=0.2)

    plt.tight_layout()

    if show:
        plt.show()
    else:
        plt.close(fig_comp)

    def _daily_increments(sim, col):
        prev = 0.0
        out = []
        for d in day_dates:
            day_rows = sim.filter(pl.col("date") == d).sort("ts_event")
            v = float(day_rows[-1][col][0])
            out.append(v - prev)
            prev = v
        return out

    fig_daily, axes3 = plt.subplots(1, 2, figsize=(14, 5))

    n_strats = len(sim_list)
    w = 0.7 / n_strats
    xbar = np.arange(len(day_dates))
    xlbls = [str(d) for d in day_dates]

    for k, (sim, lbl, col) in enumerate(zip(sim_list, labels, colors)):
        offset = (k - (n_strats - 1) / 2) * w
        axes3[0].bar(
            xbar + offset,
            _daily_increments(sim, "total_pnl"),
            width=w,
            label=lbl,
            color=col,
            alpha=0.8,
        )
        axes3[1].bar(
            xbar + offset,
            _daily_increments(sim, "mm_pnl"),
            width=w,
            label=lbl,
            color=col,
            alpha=0.8,
        )

    for ax in axes3:
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(xbar)
        ax.set_xticklabels(xlbls, rotation=15, fontsize=8)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(axis="y", alpha=0.2)

    axes3[0].set_title("Daily Total P&L by strategy")
    axes3[0].set_ylabel("$")
    axes3[1].set_title("Daily MM P&L (ex gap+liq) by strategy")
    axes3[1].set_ylabel("$")

    plt.tight_layout()

    if show:
        plt.show()
    else:
        plt.close(fig_daily)

    def _row(sim):
        trading = sim.filter(~pl.col("terminal_liq")).sort("ts_event")
        terminal = sim.filter(pl.col("terminal_liq")).sort("ts_event")[-1]

        return [
            float(trading["bid_filled"].sum()),
            float(trading["ask_filled"].sum()),
            float(trading["passive_fill_qty"].sum()),
            float(trading["active_exit_qty"].sum()),
            float(trading["fill_qty_eff"].sum()),
            float(trading[-1]["inventory"][0]),
            round(float(terminal["realized_pnl"][0]), 2),
            round(float(terminal["overnight_gap_pnl"][0]), 2),
            round(float(terminal["eod_liq_cost"][0]), 2),
            round(float(terminal["mm_pnl"][0]), 2),
            round(float(terminal["total_pnl"][0]), 2),
        ]

    metrics = [
        "Bid fills",
        "Ask fills",
        "Passive fill volume (shares)",
        "Active exit volume (shares)",
        "Total executed volume (shares)",
        "Inventory before terminal liq",
        "Realized PnL ($)",
        "Overnight gap PnL ($)",
        "EOD liq cost ($)",
        "MM PnL ($)",
        "Total PnL ($)",
    ]

    summary = pl.DataFrame(
        {"Metric": metrics, **{lbl: _row(sim) for lbl, sim in sims_norm.items()}}
    )

    return {
        "detailed_figs": detailed_figs,
        "fig_comparison": fig_comp,
        "fig_daily": fig_daily,
        "summary": summary,
        "time_map": time_map,
    }


def plot_pnl_decomposition_comparison_by_symbol(
    sims: dict,
    strat_cfg,
    symbols=None,
    show: bool = True,
):
    first = next(iter(sims.values()))
    if "symbol" not in first.columns:
        return {
            "": plot_pnl_decomposition_comparison(
                sims, strat_cfg, symbol="—", show=show
            )
        }
    if symbols is None:
        symbols = first["symbol"].unique().sort().to_list()
    out = {}
    for sym in symbols:
        sims_sym = {k: v.filter(pl.col("symbol") == sym) for k, v in sims.items()}
        if any(s.height == 0 for s in sims_sym.values()):
            continue
        out[sym] = plot_pnl_decomposition_comparison(
            sims_sym, strat_cfg, symbol=sym, show=show
        )
    return out
