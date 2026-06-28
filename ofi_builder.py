"""
Order Flow Imbalance (OFI) feature engineering.

All per-tick calculations are Numba-JIT compiled for near-native
throughput on large tick arrays. Rolling aggregations are vectorised
with NumPy strided windows.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numba import njit, float64, int64
from numba.types import UniTuple


def _ensure_lob_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Normalize alternative LOB column names to the canonical feature builder schema."""
    column_map = {
        "bid_price": ["bid_price", "best_bid_price"],
        "ask_price": ["ask_price", "best_ask_price"],
        "bid_size":  ["bid_size",  "best_bid_qty"],
        "ask_size":  ["ask_size",  "best_ask_qty"],
    }

    rename_map: dict[str, str] = {}
    for canonical, alternatives in column_map.items():
        if canonical in df.columns:
            continue
        for alt in alternatives:
            if alt in df.columns:
                rename_map[alt] = canonical
                break
        else:
            raise ValueError(
                "OFI feature builder requires LOB columns: "
                f"{', '.join(column_map.keys())}."
            )

    if rename_map:
        df = df.rename(rename_map)
    return df


# ---------------------------------------------------------------------------
# Numba kernel: tick-by-tick OFI
# ---------------------------------------------------------------------------

@njit(
    float64[:](float64[:], int64[:], float64[:], int64[:]),
    cache=True,
    fastmath=True,
)
def _compute_ofi_kernel(
    bid_price: np.ndarray,
    bid_size:  np.ndarray,
    ask_price: np.ndarray,
    ask_size:  np.ndarray,
) -> np.ndarray:
    """
    Vectorised OFI computation (Numba JIT).

    OFI_t = e_t - f_t

    Bid-side pressure  e_t:
        +V_t^b           if P_t^b > P_{t-1}^b   (bid moved up → buy aggression)
        V_t^b - V_{t-1}^b if P_t^b == P_{t-1}^b  (depth change at same level)
        -V_{t-1}^b       if P_t^b < P_{t-1}^b   (bid moved down → sell pressure)

    Ask-side pressure  f_t:
        -V_{t-1}^a       if P_t^a > P_{t-1}^a   (ask moved up → buy pressure)
         V_t^a - V_{t-1}^a if P_t^a == P_{t-1}^a
        +V_t^a           if P_t^a < P_{t-1}^a   (ask moved down → sell aggression)
    """
    n   = len(bid_price)
    ofi = np.empty(n, dtype=np.float64)
    ofi[0] = 0.0

    for t in range(1, n):
        # Bid-side
        if bid_price[t] > bid_price[t - 1]:
            e_t = float(bid_size[t])
        elif bid_price[t] == bid_price[t - 1]:
            e_t = float(bid_size[t] - bid_size[t - 1])
        else:
            e_t = -float(bid_size[t - 1])

        # Ask-side
        if ask_price[t] > ask_price[t - 1]:
            f_t = -float(ask_size[t - 1])
        elif ask_price[t] == ask_price[t - 1]:
            f_t = float(ask_size[t] - ask_size[t - 1])
        else:
            f_t = float(ask_size[t])

        ofi[t] = e_t - f_t

    return ofi


@njit(
    UniTuple(float64[:], 3)(float64[:], float64[:], int64[:], int64[:]),
    cache=True,
    fastmath=True,
)
def _compute_micro_price_and_spread(
    bid_price: np.ndarray,
    ask_price: np.ndarray,
    bid_size:  np.ndarray,
    ask_size:  np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Micro-price: P^micro = (V^a * P^b + V^b * P^a) / (V^a + V^b)
    Also returns mid-price and spread.
    """
    n           = len(bid_price)
    micro_price = np.empty(n, dtype=np.float64)
    mid_price   = np.empty(n, dtype=np.float64)
    spread      = np.empty(n, dtype=np.float64)

    for t in range(n):
        va  = float(ask_size[t])
        vb  = float(bid_size[t])
        denom = va + vb
        if denom > 0.0:
            micro_price[t] = (va * bid_price[t] + vb * ask_price[t]) / denom
        else:
            micro_price[t] = (bid_price[t] + ask_price[t]) / 2.0
        mid_price[t] = (bid_price[t] + ask_price[t]) / 2.0
        spread[t]    = ask_price[t] - bid_price[t]

    return micro_price, mid_price, spread


# ---------------------------------------------------------------------------
# Rolling aggregation helpers (vectorised NumPy)
# ---------------------------------------------------------------------------

def _rolling_sum(arr: np.ndarray, window: int) -> np.ndarray:
    """O(n) rolling sum via cumsum trick."""
    cs  = np.empty(len(arr) + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(arr, out=cs[1:])
    out        = cs[window:] - cs[:-window]
    result     = np.full(len(arr), np.nan)
    result[window - 1:] = out
    return result


def _rolling_mean(arr: np.ndarray, window: int) -> np.ndarray:
    rs = _rolling_sum(arr, window)
    rs[window - 1:] /= window
    return rs


def _rolling_std(arr: np.ndarray, window: int) -> np.ndarray:
    """Welford-style rolling std via rolling sum of squares."""
    n   = len(arr)
    out = np.full(n, np.nan)
    if n < window:
        return out

    # Efficient via (E[X²] - E[X]²)^0.5
    sq  = arr ** 2
    s1  = _rolling_sum(arr, window)
    s2  = _rolling_sum(sq,  window)
    var = (s2[window - 1:] / window) - (s1[window - 1:] / window) ** 2
    var = np.maximum(var, 0.0)   # numerical guard
    out[window - 1:] = np.sqrt(var)
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# 🔥 UPGRADE: Added 500 and 2000 tick rolling windows to capture macro trends
ROLL_WINDOWS = (10, 50, 100, 500, 2000)


def build_features(df: pl.DataFrame) -> pl.DataFrame:
    """
    Compute all features from a LOB snapshot dataframe.

    Input columns required:
        bid_price (f64), bid_size (i64), ask_price (f64), ask_size (i64)

    Returns the original dataframe augmented with:
        ofi, micro_price, mid_price, spread
        ofi_roll_{w}_sum, ofi_roll_{w}_mean, ofi_roll_{w}_std  for w in ROLL_WINDOWS
        imbalance (bid_size / (bid_size + ask_size))
        spread_norm (spread / mid_price)
        ofi_z (z-scored OFI over 50-tick window)
    """
    df = _ensure_lob_columns(df)
    bid_p = df["bid_price"].to_numpy().astype(np.float64)
    ask_p = df["ask_price"].to_numpy().astype(np.float64)
    bid_v = df["bid_size"].to_numpy().astype(np.int64)
    ask_v = df["ask_size"].to_numpy().astype(np.int64)

    # Core calculations
    ofi                          = _compute_ofi_kernel(bid_p, bid_v, ask_p, ask_v)
    micro_price, mid_price, spread = _compute_micro_price_and_spread(
        bid_p, ask_p, bid_v, ask_v
    )

    # Volume imbalance  [0,1]
    total_vol  = bid_v.astype(np.float64) + ask_v.astype(np.float64)
    imbalance  = np.where(total_vol > 0, bid_v / total_vol, 0.5)
    spread_norm = spread / (mid_price + 1e-10)

    # Rolling aggregates
    extra_cols: dict[str, np.ndarray] = {
        "ofi":         ofi,
        "micro_price": micro_price,
        "mid_price":   mid_price,
        "spread":      spread,
        "imbalance":   imbalance,
        "spread_norm": spread_norm,
    }

    for w in ROLL_WINDOWS:
        extra_cols[f"ofi_roll_{w}_sum"]  = _rolling_sum(ofi,  w)
        extra_cols[f"ofi_roll_{w}_mean"] = _rolling_mean(ofi, w)
        extra_cols[f"ofi_roll_{w}_std"]  = _rolling_std(ofi,  w)

    # Z-scored OFI (50-tick)
    mu50  = extra_cols["ofi_roll_50_mean"]
    sd50  = extra_cols["ofi_roll_50_std"]
    ofi_z = np.where(sd50 > 1e-8, (ofi - mu50) / sd50, 0.0)
    extra_cols["ofi_z"] = ofi_z

    # Append to dataframe
    for col_name, arr in extra_cols.items():
        df = df.with_columns(pl.Series(col_name, arr))

    return df


def build_target(
    df:        pl.DataFrame,
    horizon:   int   = 10,
    threshold: float = 0.0002,  # 2 bps
) -> pl.DataFrame:
    """
    Multi-class directional target based on micro-price N ticks ahead.
    ...
    """
    mp   = df["micro_price"].to_numpy()
    n    = len(mp)
    tgt  = np.zeros(n, dtype=np.int8)

    future_mp  = np.empty(n)
    future_mp[:n - horizon] = mp[horizon:]
    future_mp[n - horizon:] = np.nan

    rel_change = (future_mp - mp) / (mp + 1e-10)

    tgt[ rel_change >  threshold] =  1
    tgt[ rel_change < -threshold] = -1
    tgt[np.isnan(future_mp)]       =  0   # will be masked out

    df = df.with_columns(pl.Series("target", tgt))
    df = df.with_columns(pl.Series("has_target", ~np.isnan(future_mp)))
    return df