from __future__ import annotations

from dataclasses import replace, is_dataclass
from typing import Any, Callable, Dict, List, Tuple, Optional
import copy

import numpy as np
import optuna
import polars as pl
from optuna.samplers import TPESampler, CmaEsSampler
from optuna.pruners import HyperbandPruner


# ============================================================
# 1) Split utilities
# ============================================================
def split_days_train_test(
    df: pl.DataFrame,
    train_frac: float = 0.8,
) -> dict:
    """
    Chronological split by unique trading day.
    Test is the final untouched block.
    """
    all_days = df["date"].unique().sort().to_list()
    n_days = len(all_days)
    n_train = max(1, round(n_days * train_frac))
    n_test = n_days - n_train

    if n_test < 1:
        n_test = 1
        n_train = n_days - 1

    train_days = all_days[:n_train]
    test_days = all_days[n_train:]

    return {
        "train_days": train_days,
        "test_days": test_days,
        "train_df": df.filter(pl.col("date").is_in(train_days)),
        "test_df": df.filter(pl.col("date").is_in(test_days)),
    }


def combine_day_sets(df: pl.DataFrame, days: List[Any]) -> pl.DataFrame:
    return df.filter(pl.col("date").is_in(days))


# ============================================================
# 2) Metrics
# ============================================================
def _intraday_cumulative_increments(
    sim: pl.DataFrame, col: str, sampling_freq="5m"
) -> np.ndarray:
    trading = (
        sim.filter(~pl.col("terminal_liq"))
        .select(["date", "ts_event", col])
        .sort(["date", "ts_event"])
    )

    if trading.height == 0:
        return np.asarray([], dtype=float)

    out = []

    for day_df in trading.partition_by("date", maintain_order=True):
        if day_df.height == 0:
            continue

        sampled = (
            day_df.group_by_dynamic(
                "ts_event",
                every=sampling_freq,
                period=sampling_freq,
                closed="right",
                label="right",
            )
            .agg(pl.col(col).last().alias(col))
            .drop_nulls()
            .sort("ts_event")
        )

        if sampled.height == 0:
            continue

        vals = sampled[col].to_numpy()
        inc = np.diff(vals, prepend=vals[0])

        if len(inc) > 1:
            out.extend(inc[1:])
        else:
            out.extend([])

    return np.asarray(out, dtype=float)


def _max_drawdown_from_curve(curve: np.ndarray) -> float:
    if len(curve) == 0:
        return 0.0
    running_peak = np.maximum.accumulate(curve)
    dd = running_peak - curve
    return float(dd.max()) if len(dd) else 0.0


def _downside_std(x: np.ndarray) -> float:
    if len(x) == 0:
        return 0.0
    neg = x[x < 0]
    if len(neg) == 0:
        return 0.0
    return np.std(neg, ddof=1) if len(neg) > 1 else abs(neg[0])


def _default_executed_volume(sim_trading: pl.DataFrame) -> float:
    if "fill_qty_eff" in sim_trading.columns:
        return float(sim_trading["fill_qty_eff"].sum())
    if "fill_qty" in sim_trading.columns:
        return float(sim_trading["fill_qty"].sum())
    return 0.0


def compute_simulation_metrics(
    sim: pl.DataFrame,
    *,
    executed_volume_fn: Optional[Callable[[pl.DataFrame], float]] = None,
) -> Dict[str, Any]:
    trading = sim.filter(~pl.col("terminal_liq"))
    if trading.height == 0:
        raise ValueError("Simulation produced no trading rows.")

    terminal = sim.filter(pl.col("terminal_liq"))
    last = terminal[-1] if terminal.height > 0 else sim[-1]

    # Intraday 5-minute increments
    pnl_5m_total = _intraday_cumulative_increments(sim, "total_pnl", sampling_freq="5m")
    pnl_5m_mm = _intraday_cumulative_increments(sim, "mm_pnl", sampling_freq="5m")

    total_curve = trading["total_pnl"].to_numpy()
    mm_curve = trading["mm_pnl"].to_numpy()
    inv_curve = trading["inventory"].to_numpy()

    vol_fn = executed_volume_fn or _default_executed_volume
    exec_vol = vol_fn(trading)

    bid_fills = trading["bid_filled"].sum() if "bid_filled" in trading.columns else 0.0
    ask_fills = trading["ask_filled"].sum() if "ask_filled" in trading.columns else 0.0

    final_total_pnl = last["total_pnl"][0]
    final_mm_pnl = last["mm_pnl"][0]

    return {
        "n_days": sim["date"].n_unique(),
        "final_total_pnl": final_total_pnl,
        "final_mm_pnl": final_mm_pnl,
        "abs_final_total_pnl": abs(final_total_pnl),
        # now intraday, sampled at 5m
        "mean_intraday_total": np.mean(pnl_5m_total) if len(pnl_5m_total) else 0.0,
        "mean_intraday_mm": np.mean(pnl_5m_mm) if len(pnl_5m_mm) else 0.0,
        "std_intraday_total": np.std(pnl_5m_total, ddof=1)
        if len(pnl_5m_total) > 1
        else 0.0,
        "std_intraday_mm": np.std(pnl_5m_mm, ddof=1) if len(pnl_5m_mm) > 1 else 0.0,
        "downside_std_intraday_total": _downside_std(pnl_5m_total),
        "max_drawdown_total": _max_drawdown_from_curve(total_curve),
        "max_drawdown_mm": _max_drawdown_from_curve(mm_curve),
        "avg_abs_inventory": np.mean(np.abs(inv_curve)) if len(inv_curve) else 0.0,
        "max_abs_inventory": np.max(np.abs(inv_curve)) if len(inv_curve) else 0.0,
        "bid_fills": bid_fills,
        "ask_fills": ask_fills,
        "total_fills": bid_fills + ask_fills,
        "executed_volume": exec_vol,
        # keep the series for diagnostics
        "intraday_total_series": pnl_5m_total,
        "intraday_mm_series": pnl_5m_mm,
    }


def objective_from_metrics(metrics: Dict[str, float]) -> float:
    mean_mm = float(metrics["mean_intraday_mm"])
    mean_total = float(metrics["mean_intraday_total"])
    std_total = float(metrics["std_intraday_total"])
    downside_std = float(metrics["downside_std_intraday_total"])
    max_dd = float(metrics["max_drawdown_total"])
    avg_abs_inv = float(metrics["avg_abs_inventory"])
    max_abs_inv = float(metrics["max_abs_inventory"])
    exec_vol = float(metrics["executed_volume"])
    total_fills = float(metrics["total_fills"])
    final_total = float(metrics["final_total_pnl"])
    final_mm = float(metrics["final_mm_pnl"])

    base_score = (
        2.0 * 6 * 12 * mean_mm
        + 1.0 * 6 * 12 * mean_total
        + 0.10 * final_mm
        + 0.08 * np.sqrt(6 * 12) * final_total
        - 0.8 * np.sqrt(6 * 12) * std_total
        - 0.8 * downside_std
        - 0.10 * max_dd
        - 0.02 * avg_abs_inv
        - 0.01 * max_abs_inv
    )

    neg_pnl_penalty = (
        20.0 * max(-mean_mm, 0.0)
        + 12.0 * max(-mean_total, 0.0)
        + 0.50 * max(-final_mm, 0.0)
        + 0.40 * max(-final_total, 0.0)
    )

    target_fills = 50.0
    target_volume = 300.0
    target_abs_final_pnl = 25.0

    fill_shortfall = max(target_fills - total_fills, 0.0) / target_fills
    vol_shortfall = max(target_volume - exec_vol, 0.0) / target_volume
    pnl_shortfall = (
        max(target_abs_final_pnl - abs(final_total), 0.0) / target_abs_final_pnl
    )

    inactivity_penalty = (
        200.0 * fill_shortfall**2 + 200.0 * vol_shortfall**2 + 100.0 * pnl_shortfall**2
    )

    return base_score - neg_pnl_penalty - inactivity_penalty


# ============================================================
# 3) Generic config update helpers
# ============================================================
def clone_and_update_cfg(cfg: Any, updates: Dict[str, Any]) -> Any:
    if is_dataclass(cfg):
        try:
            return replace(cfg, **updates)
        except Exception:
            pass

    new_cfg = copy.deepcopy(cfg)
    for k, v in updates.items():
        setattr(new_cfg, k, v)
    return new_cfg


class FrozenTrialLike:
    """
    Rebuild config from a dict of Optuna params by replaying the same
    search-space logic.
    """

    def __init__(self, params: Dict[str, Any], base_cfg: Any):
        self.params = params
        self.base_cfg = base_cfg

    def suggest_int(self, name, low, high, step=1):
        return int(self.params[name])

    def suggest_float(self, name, low, high, step=None, log=False):
        if name in self.params:
            return float(self.params[name])
        if hasattr(self.base_cfg, name):
            return float(getattr(self.base_cfg, name))
        raise KeyError(name)


# ============================================================
# 4) Strategy adapter
# ============================================================
class StrategyOptunaAdapter:
    """
    Strategy-specific pieces are injected here.

    You implement:
      - suggest_config()
      - robustness_spec()
      - perturb_param()   (optional custom constraint handling)
    """

    def __init__(
        self,
        *,
        name: str,
        suggest_config_fn: Callable[[optuna.Trial, Any], Any],
        robustness_spec_fn: Callable[[Any], Dict[str, List[float]]],
        perturb_param_fn: Callable[[Any, str, float], Any],
        executed_volume_fn: Optional[Callable[[pl.DataFrame], float]] = None,
        metric_objective_fn: Callable[
            [Dict[str, float]], float
        ] = objective_from_metrics,
    ):
        self.name = name
        self.suggest_config_fn = suggest_config_fn
        self.robustness_spec_fn = robustness_spec_fn
        self.perturb_param_fn = perturb_param_fn
        self.executed_volume_fn = executed_volume_fn
        self.metric_objective_fn = metric_objective_fn

    def suggest_config(self, trial: optuna.Trial, base_cfg: Any) -> Any:
        return self.suggest_config_fn(trial, base_cfg)

    def build_cfg_from_best_params(
        self, base_cfg: Any, best_params: Dict[str, Any]
    ) -> Any:
        return self.suggest_config_fn(FrozenTrialLike(best_params, base_cfg), base_cfg)

    def robustness_spec(self, best_cfg: Any) -> Dict[str, List[float]]:
        return self.robustness_spec_fn(best_cfg)

    def perturb_param(self, best_cfg: Any, param: str, rel_shift: float) -> Any:
        return self.perturb_param_fn(best_cfg, param, rel_shift)


# ============================================================
# 5) Generic evaluation
# ============================================================
def evaluate_strategy_on_df(
    *,
    simulate_fn: Callable[..., pl.DataFrame],
    adapter: StrategyOptunaAdapter,
    mkt_cfg: Any,
    strat_cfg: Any,
    df_slice: pl.DataFrame,
    fill_model: str,
) -> Tuple[float, Dict[str, Any], pl.DataFrame]:
    sim = simulate_fn(
        mkt_cfg=mkt_cfg,
        strat_cfg=strat_cfg,
        df=df_slice,
        fill_model=fill_model,
    )
    metrics = compute_simulation_metrics(
        sim,
        executed_volume_fn=adapter.executed_volume_fn,
    )
    score = adapter.metric_objective_fn(metrics)
    return score, metrics, sim


def train_only_score(
    *,
    simulate_fn: Callable[..., pl.DataFrame],
    adapter: StrategyOptunaAdapter,
    mkt_cfg: Any,
    strat_cfg: Any,
    train_df: pl.DataFrame,
    fill_model: str,
) -> Dict[str, Any]:
    train_score, train_metrics, train_sim = evaluate_strategy_on_df(
        simulate_fn=simulate_fn,
        adapter=adapter,
        mkt_cfg=mkt_cfg,
        strat_cfg=strat_cfg,
        df_slice=train_df,
        fill_model=fill_model,
    )

    return {
        "score": train_score,
        "train_score": train_score,
        "train_metrics": train_metrics,
        "train_sim": train_sim,
    }


# ============================================================
# 6) Generic study runners
# ============================================================
def _attach_trial_metrics(
    trial: optuna.Trial, metrics: Dict[str, Any], score: float
) -> None:
    trial.set_user_attr("train_score", score)
    trial.set_user_attr("train_mean_intraday_mm", metrics["mean_intraday_mm"])
    trial.set_user_attr("train_mean_intraday_total", metrics["mean_intraday_total"])
    trial.set_user_attr("train_std_intraday_total", metrics["std_intraday_total"])
    trial.set_user_attr("train_max_drawdown_total", metrics["max_drawdown_total"])
    trial.set_user_attr("train_avg_abs_inventory", metrics["avg_abs_inventory"])
    trial.set_user_attr("train_final_total_pnl", metrics["final_total_pnl"])
    trial.set_user_attr("train_final_mm_pnl", metrics["final_mm_pnl"])
    trial.set_user_attr("train_total_fills", metrics["total_fills"])
    trial.set_user_attr("train_executed_volume", metrics["executed_volume"])
    trial.set_user_attr("train_abs_final_total_pnl", metrics["abs_final_total_pnl"])


def _print_trial_log(prefix: str, trial_num: int, result: Dict[str, Any]) -> None:
    tm = result["train_metrics"]
    print(
        f"[{prefix} trial {trial_num:03d}] "
        f"score={result['train_score']:.4f} | "
        f"pnl={tm['final_total_pnl']:.2f} | "
        f"mm_pnl={tm['final_mm_pnl']:.2f} | "
        f"mean_intraday_total={tm['mean_intraday_total']:.4f} | "
        f"std_intraday_total={tm['std_intraday_total']:.4f} | "
        f"mdd={tm['max_drawdown_total']:.2f} | "
        f"fills={tm['total_fills']:.0f} | "
        f"vol={tm['executed_volume']:.2f}"
    )


def run_global_search_tpe(
    *,
    simulate_fn: Callable[..., pl.DataFrame],
    adapter: StrategyOptunaAdapter,
    mkt_cfg: Any,
    base_strat_cfg: Any,
    split: dict,
    fill_model: str,
    n_trials: int = 150,
    seed: int = 42,
):
    train_df = split["train_df"]

    sampler = TPESampler(seed=seed, multivariate=True)
    pruner = HyperbandPruner()

    study = optuna.create_study(
        study_name=f"{adapter.name}_global_search",
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
    )

    def objective(trial: optuna.Trial) -> float:
        strat_cfg = adapter.suggest_config(trial, base_strat_cfg)

        result = train_only_score(
            simulate_fn=simulate_fn,
            adapter=adapter,
            mkt_cfg=mkt_cfg,
            strat_cfg=strat_cfg,
            train_df=train_df,
            fill_model=fill_model,
        )

        trial.report(result["train_score"], step=0)
        if trial.should_prune():
            raise optuna.TrialPruned()

        _attach_trial_metrics(trial, result["train_metrics"], result["train_score"])
        _print_trial_log("TPE", trial.number, result)

        return result["score"]

    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    return study


def run_local_refinement_cmaes(
    *,
    simulate_fn: Callable[..., pl.DataFrame],
    adapter: StrategyOptunaAdapter,
    mkt_cfg: Any,
    base_strat_cfg: Any,
    split: dict,
    fill_model: str,
    best_params_from_tpe: Dict[str, Any],
    n_trials: int = 80,
    seed: int = 123,
):
    sampler = CmaEsSampler(
        seed=seed,
        x0=best_params_from_tpe,
        sigma0=0.2,
        n_startup_trials=5,
    )

    study = optuna.create_study(
        study_name=f"{adapter.name}_local_refinement",
        direction="maximize",
        sampler=sampler,
    )

    def objective(trial: optuna.Trial) -> float:
        strat_cfg = adapter.suggest_config(trial, base_strat_cfg)

        result = train_only_score(
            simulate_fn=simulate_fn,
            adapter=adapter,
            mkt_cfg=mkt_cfg,
            strat_cfg=strat_cfg,
            train_df=split["train_df"],
            fill_model=fill_model,
        )

        _attach_trial_metrics(trial, result["train_metrics"], result["train_score"])
        _print_trial_log("CMA", trial.number, result)

        return result["score"]

    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    return study


# ============================================================
# 7) Generic final evaluation
# ============================================================
def final_train_and_test(
    *,
    simulate_fn: Callable[..., pl.DataFrame],
    adapter: StrategyOptunaAdapter,
    mkt_cfg: Any,
    base_strat_cfg: Any,
    split: dict,
    fill_model: str,
    best_params: Dict[str, Any],
):
    best_cfg = adapter.build_cfg_from_best_params(base_strat_cfg, best_params)

    train_score, train_metrics, train_sim = evaluate_strategy_on_df(
        simulate_fn=simulate_fn,
        adapter=adapter,
        mkt_cfg=mkt_cfg,
        strat_cfg=best_cfg,
        df_slice=split["train_df"],
        fill_model=fill_model,
    )

    test_score, test_metrics, test_sim = evaluate_strategy_on_df(
        simulate_fn=simulate_fn,
        adapter=adapter,
        mkt_cfg=mkt_cfg,
        strat_cfg=best_cfg,
        df_slice=split["test_df"],
        fill_model=fill_model,
    )

    return {
        "best_cfg": best_cfg,
        "train_score": train_score,
        "train_metrics": train_metrics,
        "train_sim": train_sim,
        "test_score": test_score,
        "test_metrics": test_metrics,
        "test_sim": test_sim,
    }


# ============================================================
# 8) Generic robustness
# ============================================================
def robustness_scan(
    *,
    simulate_fn: Callable[..., pl.DataFrame],
    adapter: StrategyOptunaAdapter,
    mkt_cfg: Any,
    best_cfg: Any,
    train_df: pl.DataFrame,
    fill_model: str,
    verbose: bool = True,
) -> pl.DataFrame:
    scan_spec = adapter.robustness_spec(best_cfg)

    base_score, base_metrics, _ = evaluate_strategy_on_df(
        simulate_fn=simulate_fn,
        adapter=adapter,
        mkt_cfg=mkt_cfg,
        strat_cfg=best_cfg,
        df_slice=train_df,
        fill_model=fill_model,
    )

    if verbose:
        print(
            f"[robustness] Base score={base_score:.4f} | "
            f"pnl={base_metrics['final_total_pnl']:.2f} | "
            f"mm_pnl={base_metrics['final_mm_pnl']:.2f}"
        )

    rows = []
    total_tests = sum(len(v) for v in scan_spec.values())
    test_counter = 0

    for param, shifts in scan_spec.items():
        if verbose:
            print(f"\n[robustness] Scanning param: {param}")

        for shift in shifts:
            test_counter += 1
            current = getattr(best_cfg, param)
            cfg = adapter.perturb_param(best_cfg, param, shift)

            if verbose:
                print(
                    f"[robustness] ({test_counter}/{total_tests}) "
                    f"{param} shift={shift:+.2f} | "
                    f"{current} -> {getattr(cfg, param)}"
                )

            score, metrics, _ = evaluate_strategy_on_df(
                simulate_fn=simulate_fn,
                adapter=adapter,
                mkt_cfg=mkt_cfg,
                strat_cfg=cfg,
                df_slice=train_df,
                fill_model=fill_model,
            )

            if verbose:
                print(
                    f"    -> score={score:.4f} | "
                    f"delta={score - base_score:+.4f} | "
                    f"pnl={metrics['final_total_pnl']:.2f} | "
                    f"mdd={metrics['max_drawdown_total']:.2f}"
                )

            rows.append(
                {
                    "param": param,
                    "rel_shift": shift,
                    "base_value": current,
                    "new_value": getattr(cfg, param),
                    "score": score,
                    "delta_score": score - base_score,
                    "mean_intraday_mm": metrics["mean_intraday_mm"],
                    "std_intraday_total": metrics["std_intraday_total"],
                    "max_drawdown_total": metrics["max_drawdown_total"],
                    "avg_abs_inventory": metrics["avg_abs_inventory"],
                }
            )

    return pl.DataFrame(rows).sort(["param", "rel_shift"])


# ============================================================
# 9) Generic end-to-end runner
# ============================================================
def optimize_strategy_pipeline(
    *,
    simulate_fn: Callable[..., pl.DataFrame],
    adapter: StrategyOptunaAdapter,
    mkt_cfg: Any,
    base_strat_cfg: Any,
    df_sym: pl.DataFrame,
    fill_model: str = "trade_through_haircut",
    train_frac: float = 0.8,
    n_trials_tpe: int = 150,
    n_trials_cma: int = 80,
    seed: int = 42,
    run_cma: bool = True,
    run_robustness: bool = True,
):
    split = split_days_train_test(df_sym, train_frac=train_frac)

    print("Days split:")
    print(
        "  train:",
        split["train_days"][0],
        "->",
        split["train_days"][-1],
        f"({len(split['train_days'])} days)",
    )
    print(
        "  test :",
        split["test_days"][0],
        "->",
        split["test_days"][-1],
        f"({len(split['test_days'])} days)",
    )

    study_tpe = run_global_search_tpe(
        simulate_fn=simulate_fn,
        adapter=adapter,
        mkt_cfg=mkt_cfg,
        base_strat_cfg=base_strat_cfg,
        split=split,
        fill_model=fill_model,
        n_trials=n_trials_tpe,
        seed=seed,
    )

    print("\nBest TPE score:", study_tpe.best_value)
    print("Best TPE params:")
    for k, v in study_tpe.best_params.items():
        print(f"  {k}: {v}")

    best_tpe_trial = study_tpe.best_trial
    print(
        "Best TPE train pnl:"
        f" total={best_tpe_trial.user_attrs.get('train_final_total_pnl', float('nan')):.2f},"
        f" mm={best_tpe_trial.user_attrs.get('train_final_mm_pnl', float('nan')):.2f},"
        f" fills={best_tpe_trial.user_attrs.get('train_total_fills', float('nan')):.0f},"
        f" vol={best_tpe_trial.user_attrs.get('train_executed_volume', float('nan')):.2f}"
    )

    study_cma = None
    if run_cma:
        study_cma = run_local_refinement_cmaes(
            simulate_fn=simulate_fn,
            adapter=adapter,
            mkt_cfg=mkt_cfg,
            base_strat_cfg=base_strat_cfg,
            split=split,
            fill_model=fill_model,
            best_params_from_tpe=study_tpe.best_params,
            n_trials=n_trials_cma,
            seed=seed + 1,
        )

    if study_cma is not None and study_cma.best_value >= study_tpe.best_value:
        best_study = study_cma
    else:
        best_study = study_tpe

    best_params = best_study.best_params

    print("\nChosen best score:", best_study.best_value)
    print("Chosen best params:")
    for k, v in best_params.items():
        print(f"  {k}: {v}")

    best_trial = best_study.best_trial
    print(
        "Chosen best train pnl:"
        f" total={best_trial.user_attrs.get('train_final_total_pnl', float('nan')):.2f},"
        f" mm={best_trial.user_attrs.get('train_final_mm_pnl', float('nan')):.2f},"
        f" fills={best_trial.user_attrs.get('train_total_fills', float('nan')):.0f},"
        f" vol={best_trial.user_attrs.get('train_executed_volume', float('nan')):.2f}"
    )

    final = final_train_and_test(
        simulate_fn=simulate_fn,
        adapter=adapter,
        mkt_cfg=mkt_cfg,
        base_strat_cfg=base_strat_cfg,
        split=split,
        fill_model=fill_model,
        best_params=best_params,
    )

    print(
        "\nFinal evaluation:"
        f"\n  train_score={final['train_score']:.4f}"
        f"\n  train_total_pnl={final['train_metrics']['final_total_pnl']:.2f}"
        f"\n  train_mm_pnl={final['train_metrics']['final_mm_pnl']:.2f}"
        f"\n  test_score={final['test_score']:.4f}"
        f"\n  test_total_pnl={final['test_metrics']['final_total_pnl']:.2f}"
        f"\n  test_mm_pnl={final['test_metrics']['final_mm_pnl']:.2f}"
    )

    robustness = None
    if run_robustness:
        robustness = robustness_scan(
            simulate_fn=simulate_fn,
            adapter=adapter,
            mkt_cfg=mkt_cfg,
            best_cfg=final["best_cfg"],
            train_df=split["train_df"],
            fill_model=fill_model,
        )

    return {
        "split": split,
        "study_tpe": study_tpe,
        "study_cma": study_cma,
        "best_study": best_study,
        "best_params": best_params,
        "best_cfg": final["best_cfg"],
        "train_score": final["train_score"],
        "train_metrics": final["train_metrics"],
        "train_sim": final["train_sim"],
        "test_score": final["test_score"],
        "test_metrics": final["test_metrics"],
        "test_sim": final["test_sim"],
        "robustness": robustness,
    }
