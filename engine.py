"""
HFT Market-Making Backtester  (v2 — Inventory-Aware)
=====================================================

State machine
─────────────

  FLAT ──[signal & flat]──► PENDING
  PENDING ──[queue clears]──► LONG or SHORT      (limit fill, maker)
  PENDING ──[price moves away]──► FLAT            (cancelled)
  LONG / SHORT ──[horizon OR reverse signal]──► FLAT  (market exit, taker)

The critical fix over v1
────────────────────────
v1 filled AND closed the trade on the same tick using the current
micro-price, guaranteeing a theoretical edge with zero holding risk
and producing an unrealistic 100 % win rate.

v2 separates execution into two strict phases:

  Phase 1 — Entry (limit order)
    The order sits in the queue.  `entry_price` is recorded only once
    cumulative market-order volume at our price exceeds the volume that
    was ahead of us at submission.  `position` changes to LONG or SHORT;
    no PnL is booked yet.

  Phase 2 — Holding
    The position is held open every tick, fully exposed to live prices.
    No closing assumption is made until an exit trigger fires.

  Phase 3 — Exit (market order)
    Triggered by:
      a) `exit_horizon` ticks elapsed since the fill tick, OR
      b) A reverse model signal.

    Long  → market sell at bid_price[t]   (we lift the bid)
    Short → market buy  at ask_price[t]   (we lift the ask)

    Total realised PnL for the trade is booked IN FULL at the exit tick:

        pnl = gross_pnl
            + maker_rebate × entry_price × size   (rebate from entry)
            - taker_fee    × exit_price  × size    (cost from exit)

    Booking everything at the exit tick means `pnl[exit_mask]` gives the
    true per-trade PnL vector, making win rate, profit factor, and Sharpe
    directly interpretable.

Adverse selection during PENDING
─────────────────────────────────
  • Price moves away before queue clears → order cancelled, zero PnL.
  • Ask crosses below our bid (gap-down) in a single tick → immediate
    adverse fill; we are now LONG into a falling market.  The crash fill
    is treated as taker on entry (we pay taker_fee instead of receiving
    maker_rebate) and the position enters the normal holding phase.

All inner-loop arrays are pre-allocated.  The tick loop is Numba-JIT
compiled with fastmath for near-native throughput.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl
from numba import njit


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
MAKER_REBATE = 0.0002   # 2 bps rebate on limit-order fill
TAKER_FEE    = 0.0005   # 5 bps fee on market-order exit
ORDER_SIZE   = 1.0      # Updated to float for fractional crypto sizes
EXIT_HORIZON = 20       # holding period in ticks before forced exit

# Engine states — plain ints for Numba compatibility
_FLAT    = 0
_PENDING = 1
_LONG    = 2
_SHORT   = 3

# Entry fee type
_MAKER_ENTRY = 0   # normal limit fill
_TAKER_ENTRY = 1   # crash-through adverse fill


# ---------------------------------------------------------------------------
# Numba kernel
# ---------------------------------------------------------------------------

@njit(cache=True, fastmath=True)
def _backtest_kernel(
    bid_price:    np.ndarray,   # float64[n]
    ask_price:    np.ndarray,   # float64[n]
    bid_size:     np.ndarray,   # int64[n]
    ask_size:     np.ndarray,   # int64[n]
    signals:      np.ndarray,   # int8[n]  {-1, 0, +1}
    order_size:   float,        # Changed to float
    maker_rebate: float,
    taker_fee:    float,
    exit_horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Two-phase inventory-aware simulation.

    PnL is booked ENTIRELY at the exit tick so that pnl[exit_mask]
    gives the true per-trade realised PnL vector.

    Returns
    -------
    pnl         : float64[n]  realised PnL, non-zero only at exit ticks
    entry_mask  : bool[n]     True at limit-order fill ticks
    exit_mask   : bool[n]     True at market-order exit ticks
    cancel_mask : bool[n]     True when a pending order is cancelled
    """
    n = len(bid_price)

    pnl         = np.zeros(n, dtype=np.float64)
    entry_mask  = np.zeros(n, dtype=np.bool_)
    exit_mask   = np.zeros(n, dtype=np.bool_)
    cancel_mask = np.zeros(n, dtype=np.bool_)

    # ── Persistent state ─────────────────────────────────────────────────────
    state        = _FLAT
    order_side   = 0       # +1 buy-at-bid / -1 sell-at-ask
    order_price  = 0.0
    queue_ahead  = 0       # volume in front of us at order submission
    cum_exec     = 0       # cumulative volume matched at our price level
    entry_price  = 0.0     # recorded on fill
    entry_fee_type = _MAKER_ENTRY
    fill_tick    = 0

    for t in range(1, n):
        sig = int(signals[t])

        # ════════════════════════════════════════════════════════════════════
        # PHASE 1 — PENDING
        # Advance the queue counter; check fill / cancel / crash conditions.
        # On a normal fill, transition to LONG or SHORT without booking PnL.
        # ════════════════════════════════════════════════════════════════════
        if state == _PENDING:

            if order_side == 1:   # ── limit BUY at bid ─────────────────────

                # Volume consumed at our price level by market sell orders
                if bid_price[t] == order_price:
                    delta = bid_size[t - 1] - bid_size[t]
                    if delta > 0:
                        cum_exec += delta

                if cum_exec > queue_ahead:
                    # ── Normal maker fill ────────────────────────────────
                    entry_price      = order_price
                    entry_fee_type   = _MAKER_ENTRY
                    fill_tick        = t
                    entry_mask[t]    = True
                    state            = _LONG
                    # PnL deferred to exit — fall through to LONG block

                elif bid_price[t] < order_price:
                    # ── Bid moved away → cancel ──────────────────────────
                    cancel_mask[t] = True
                    state          = _FLAT
                    continue

                elif ask_price[t] < order_price:
                    # ── Ask crashed below our bid → adverse immediate fill
                    entry_price      = order_price
                    entry_fee_type   = _TAKER_ENTRY   # we pay taker on crash
                    fill_tick        = t
                    entry_mask[t]    = True
                    state            = _LONG
                    # Fall through to LONG block while holding a losing entry

            else:                 # ── limit SELL at ask ────────────────────

                if ask_price[t] == order_price:
                    delta = ask_size[t - 1] - ask_size[t]
                    if delta > 0:
                        cum_exec += delta

                if cum_exec > queue_ahead:
                    entry_price      = order_price
                    entry_fee_type   = _MAKER_ENTRY
                    fill_tick        = t
                    entry_mask[t]    = True
                    state            = _SHORT

                elif ask_price[t] > order_price:
                    cancel_mask[t] = True
                    state          = _FLAT
                    continue

                elif bid_price[t] > order_price:
                    entry_price      = order_price
                    entry_fee_type   = _TAKER_ENTRY
                    fill_tick        = t
                    entry_mask[t]    = True
                    state            = _SHORT

        # ════════════════════════════════════════════════════════════════════
        # PHASE 2 — HOLDING
        # Position is live.  Check exit triggers every tick.
        # PnL = gross move + entry fee credit/cost + exit taker fee.
        # ════════════════════════════════════════════════════════════════════
        if state == _LONG:
            ticks_held  = t - fill_tick
            should_exit = (ticks_held >= exit_horizon) or (sig == -1)

            if should_exit:
                # Market-sell: cross the spread, hit the bid
                exit_price = bid_price[t]
                gross      = (exit_price - entry_price) * order_size

                # Entry fee: maker rebate (credit) or taker cost (crash fill)
                if entry_fee_type == _MAKER_ENTRY:
                    entry_fee = maker_rebate * entry_price * order_size
                else:
                    entry_fee = -taker_fee * entry_price * order_size

                exit_fee   = -taker_fee * exit_price * order_size
                pnl[t]     = gross + entry_fee + exit_fee
                exit_mask[t] = True
                state      = _FLAT

                # Immediately re-enter short if this was a reverse-signal exit
                if sig == -1:
                    state       = _PENDING
                    order_side  = -1
                    order_price = ask_price[t]
                    queue_ahead = int(ask_size[t])
                    cum_exec    = 0
                continue

        elif state == _SHORT:
            ticks_held  = t - fill_tick
            should_exit = (ticks_held >= exit_horizon) or (sig == 1)

            if should_exit:
                # Market-buy: cross the spread, lift the ask
                exit_price = ask_price[t]
                gross      = (entry_price - exit_price) * order_size

                if entry_fee_type == _MAKER_ENTRY:
                    entry_fee = maker_rebate * entry_price * order_size
                else:
                    entry_fee = -taker_fee * entry_price * order_size

                exit_fee   = -taker_fee * exit_price * order_size
                pnl[t]     = gross + entry_fee + exit_fee
                exit_mask[t] = True
                state      = _FLAT

                if sig == 1:
                    state       = _PENDING
                    order_side  = 1
                    order_price = bid_price[t]
                    queue_ahead = int(bid_size[t])
                    cum_exec    = 0
                continue

        # ════════════════════════════════════════════════════════════════════
        # PHASE 0 — FLAT
        # Place a fresh limit order if there is a signal.
        # ════════════════════════════════════════════════════════════════════
        if state == _FLAT and sig != 0:
            state       = _PENDING
            order_side  = sig
            cum_exec    = 0

            if sig == 1:
                order_price = bid_price[t]
                queue_ahead = int(bid_size[t])
            else:
                order_price = ask_price[t]
                queue_ahead = int(ask_size[t])

    return pnl, entry_mask, exit_mask, cancel_mask


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class BacktestResult:
    pnl:            np.ndarray   # full tick-level array; non-zero at exit ticks
    entry_mask:     np.ndarray   # True at limit-fill ticks
    exit_mask:      np.ndarray   # True at market-exit ticks
    cancel_mask:    np.ndarray   # True when a pending order is cancelled

    # Derived — computed in __post_init__
    cumulative_pnl: np.ndarray = field(init=False)
    total_pnl:      float      = field(init=False)
    n_entries:      int        = field(init=False)
    n_exits:        int        = field(init=False)
    n_cancels:      int        = field(init=False)
    fill_rate:      float      = field(init=False)   # fills / (fills + cancels)
    win_rate:       float      = field(init=False)   # winning exits / total exits
    profit_factor:  float      = field(init=False)   # gross profit / gross loss
    sharpe:         float      = field(init=False)   # annualised Sharpe (tick-level)
    max_drawdown:   float      = field(init=False)   # peak-to-trough on cum PnL

    def __post_init__(self) -> None:
        self.cumulative_pnl = np.cumsum(self.pnl)
        self.total_pnl      = float(self.cumulative_pnl[-1]) if len(self.pnl) else 0.0
        self.n_entries      = int(self.entry_mask.sum())
        self.n_exits        = int(self.exit_mask.sum())
        self.n_cancels      = int(self.cancel_mask.sum())

        attempted        = self.n_entries + self.n_cancels
        self.fill_rate   = self.n_entries / max(attempted, 1)

        # pnl[exit_mask] holds the FULL per-trade PnL (entry + exit fees + gross)
        trade_pnl        = self.pnl[self.exit_mask]
        wins             = int((trade_pnl > 0).sum())
        self.win_rate    = wins / max(self.n_exits, 1)

        gross_profit     = float(trade_pnl[trade_pnl > 0].sum())
        gross_loss       = float(abs(trade_pnl[trade_pnl < 0].sum()))
        self.profit_factor = gross_profit / max(gross_loss, 1e-10)

        # Annualised Sharpe on the per-tick PnL stream
        mu            = self.pnl.mean()
        sigma         = self.pnl.std() + 1e-10
        self.sharpe   = (mu / sigma) * np.sqrt(252 * 390 * 60)

        # Maximum peak-to-trough drawdown
        roll_max          = np.maximum.accumulate(self.cumulative_pnl)
        self.max_drawdown = float((self.cumulative_pnl - roll_max).min())

    def summary(self) -> str:
        w = 44
        sep = "═" * w

        def row(label: str, val: str) -> str:
            pad = w - 4 - len(label) - len(val)
            return f"║  {label}{' ' * max(pad, 1)}{val}  ║"

        lines = [
            f"╔{sep}╗",
            f"║{'HFT BACKTEST  (v2 — Inventory-Aware)':^{w}}║",
            f"╠{sep}╣",
            row("Total PnL",          f"${self.total_pnl:>12,.2f}"),
            row("Entries (fills)",     f"{self.n_entries:>14,}"),
            row("Cancellations",       f"{self.n_cancels:>14,}"),
            row("Exits",               f"{self.n_exits:>14,}"),
            row("Fill Rate",           f"{self.fill_rate:>13.2%}"),
            row("Win Rate",            f"{self.win_rate:>13.2%}"),
            row("Profit Factor",       f"{self.profit_factor:>14.3f}"),
            row("Sharpe (annualised)", f"{self.sharpe:>14.4f}"),
            row("Max Drawdown",        f"${self.max_drawdown:>11,.2f}"),
            f"╚{sep}╝",
        ]
        return "\n" + "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_backtest(
    df:           pl.DataFrame,
    signals:      np.ndarray,
    order_size:   float = ORDER_SIZE,   # Changed to float
    maker_rebate: float = MAKER_REBATE,
    taker_fee:    float = TAKER_FEE,
    exit_horizon: int   = EXIT_HORIZON,
) -> BacktestResult:
    """
    Run the inventory-aware queue-position backtest.

    Parameters
    ----------
    df            : Polars DataFrame with columns
                    bid_price (f64), ask_price (f64),
                    bid_size (i64),  ask_size (i64)
    signals       : int8 array, same length as df, values in {-1, 0, +1}
    order_size    : fixed lot size per trade (e.g. 0.1)
    maker_rebate  : fractional rebate on limit-order fills  (e.g. 0.0002)
    taker_fee     : fractional fee on market-order exits    (e.g. 0.0005)
    exit_horizon  : maximum ticks to hold before forced exit
    """
    bid_p = df["bid_price"].to_numpy().astype(np.float64)
    ask_p = df["ask_price"].to_numpy().astype(np.float64)
    bid_v = df["bid_size"].to_numpy().astype(np.int64)
    ask_v = df["ask_size"].to_numpy().astype(np.int64)
    sigs  = signals.astype(np.int8)

    pnl, entries, exits, cancels = _backtest_kernel(
        bid_p, ask_p, bid_v, ask_v, sigs,
        float(order_size), maker_rebate, taker_fee, exit_horizon,
    )

    return BacktestResult(
        pnl         = pnl,
        entry_mask  = entries,
        exit_mask   = exits,
        cancel_mask = cancels,
    )