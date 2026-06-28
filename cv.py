"""
Walk-Forward (Time-Series) Cross-Validation with Purge & Embargo.

Financial time-series CV must preserve temporal order and eliminate
information leakage through rolling features:

  ┌──────────────┬──────────┬─────────┬──────────────┐
  │  TRAIN FOLD  │  PURGE   │ EMBARGO │  TEST FOLD   │
  └──────────────┴──────────┴─────────┴──────────────┘

Purge  : removes the tail of the training set whose labels overlap
         with the look-ahead window used to build test targets.
Embargo: additional buffer after the purge zone to prevent rolling
         feature leakage (e.g., a 100-tick rolling window needs a
         100-tick gap before the test set begins).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np


@dataclass(frozen=True)
class WalkForwardSplit:
    """Single train/test index pair from a walk-forward fold."""
    fold:       int
    train_idx:  np.ndarray
    test_idx:   np.ndarray
    train_size: int = field(init=False)
    test_size:  int = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "train_size", len(self.train_idx))
        object.__setattr__(self, "test_size",  len(self.test_idx))

    def __repr__(self) -> str:
        return (
            f"WalkForwardSplit(fold={self.fold}, "
            f"train=[{self.train_idx[0]}, {self.train_idx[-1]}], "
            f"test=[{self.test_idx[0]}, {self.test_idx[-1]}])"
        )


def walk_forward_splits(
    n_samples:       int,
    n_folds:         int   = 5,
    horizon:         int   = 10,   # target look-ahead ticks (purge)
    max_roll_window: int   = 100,  # largest rolling feature window (embargo)
    min_train_frac:  float = 0.5,  # minimum fraction of data for training
) -> Iterator[WalkForwardSplit]:
    """
    Generate walk-forward train/test splits with purge & embargo.

    Strategy
    --------
    Divide the full timeline into (n_folds + 1) roughly equal blocks.
    Each fold expands the training window by one block, then tests on
    the next block.  The purge+embargo gap sits between them.

    Parameters
    ----------
    n_samples       : total number of samples
    n_folds         : number of CV folds
    horizon         : look-ahead ticks (= target label horizon)
    max_roll_window : largest rolling feature window (sets embargo size)
    min_train_frac  : minimum training set fraction (skip folds below this)

    Yields
    ------
    WalkForwardSplit for each valid fold
    """
    purge_size   = horizon                         # rows whose labels bleed forward
    embargo_size = max_roll_window                 # rows whose features bleed backward
    gap          = purge_size + embargo_size

    # Divide into blocks; first block is always "burn-in" for features
    block_size = n_samples // (n_folds + 1)

    for fold in range(n_folds):
        # Training: blocks 0 … fold  (expanding window)
        train_end   = (fold + 1) * block_size - purge_size
        train_start = 0

        # Test: block fold+1
        test_start = train_end + gap
        test_end   = min((fold + 2) * block_size, n_samples)

        if train_end <= train_start or test_start >= test_end:
            continue

        train_frac = train_end / n_samples
        if train_frac < min_train_frac:
            continue

        yield WalkForwardSplit(
            fold      = fold,
            train_idx = np.arange(train_start, train_end),
            test_idx  = np.arange(test_start,  test_end),
        )


def final_oos_split(
    n_samples:       int,
    test_frac:       float = 0.2,
    horizon:         int   = 10,
    max_roll_window: int   = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Single final train/test split for out-of-sample evaluation.
    Applies the same purge + embargo logic.
    """
    gap        = horizon + max_roll_window
    test_start = int(n_samples * (1.0 - test_frac)) + gap
    train_end  = test_start - gap

    return np.arange(0, train_end), np.arange(test_start, n_samples)