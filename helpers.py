import math
import polars as pl


def round_to_tick(x, tick: float):
    if isinstance(x, pl.Expr):
        return (x / tick).round() * tick
    else:
        return round(x / tick) * tick


def floor_to_tick(x, tick: float):
    if isinstance(x, pl.Expr):
        return (x / tick).floor() * tick
    else:
        return math.floor(x / tick) * tick


def ceil_to_tick(x, tick: float):
    if isinstance(x, pl.Expr):
        return (x / tick).ceil() * tick
    else:
        return math.ceil(x / tick) * tick


def clip(x, lo: float, hi: float):
    if isinstance(x, pl.Expr):
        return pl.when(x < lo).then(lo).when(x > hi).then(hi).otherwise(x)
    return max(lo, min(x, hi))
