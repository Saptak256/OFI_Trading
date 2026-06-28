"""Wrapper module exposing the local backtest engine as hft_ofi.backtest.engine."""

from engine import BacktestResult, run_backtest

__all__ = ["BacktestResult", "run_backtest"]
