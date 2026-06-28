"""
XGBoost classifier for micro-price directional prediction.

Walk-forward training loop with:
  - class-weight balancing (dominant '0' class)
  - early stopping per fold
  - aggregated out-of-fold metrics
"""

from __future__ import annotations

import pickle
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.preprocessing import LabelEncoder

from hft_ofi.models.cv import WalkForwardSplit, walk_forward_splits

warnings.filterwarnings("ignore", category=UserWarning)


# 🔥 UPGRADE: Added the 500 and 2000 macro features to the training list
FEATURE_COLS = [
    "ofi",
    "ofi_roll_10_sum",   "ofi_roll_10_mean",   "ofi_roll_10_std",
    "ofi_roll_50_sum",   "ofi_roll_50_mean",   "ofi_roll_50_std",
    "ofi_roll_100_sum",  "ofi_roll_100_mean",  "ofi_roll_100_std",
    "ofi_roll_500_sum",  "ofi_roll_500_mean",  "ofi_roll_500_std",
    "ofi_roll_2000_sum", "ofi_roll_2000_mean", "ofi_roll_2000_std",
    "ofi_z",
    "imbalance",
    "spread_norm",
]

XGB_PARAMS = {
    "objective":        "multi:softprob",
    "num_class":        3,
    "eval_metric":      "mlogloss",
    "n_estimators":     400,
    "max_depth":        5,
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 10,      # high → prevents overfit on sparse patterns
    "gamma":            0.1,
    "reg_alpha":        0.1,
    "reg_lambda":       1.0,
    "tree_method":      "hist",  # fastest exact method
    "device":           "cpu",
    "random_state":     42,
    "verbosity":        0,
    "early_stopping_rounds": 30,
}


@dataclass
class FoldResult:
    fold:          int
    accuracy:      float
    f1_macro:      float
    n_train:       int
    n_test:        int
    best_iter:     int
    pred_labels:   np.ndarray
    true_labels:   np.ndarray
    pred_proba:    np.ndarray
    test_idx:      np.ndarray


@dataclass
class ModelResults:
    fold_results:   list[FoldResult]
    feature_names:  list[str]
    importances:    np.ndarray   # mean gain across folds
    final_model:    xgb.XGBClassifier
    label_encoder:  LabelEncoder

    # Aggregate metrics (filled by _aggregate)
    mean_accuracy:  float = field(default=0.0)
    mean_f1_macro:  float = field(default=0.0)

    def summary(self) -> str:
        lines = [
            "=" * 60,
            "Walk-Forward CV Summary",
            "=" * 60,
        ]
        for fr in self.fold_results:
            lines.append(
                f"  Fold {fr.fold:02d} | train={fr.n_train:>7,} | test={fr.n_test:>6,} "
                f"| acc={fr.accuracy:.4f} | f1={fr.f1_macro:.4f} | best_iter={fr.best_iter}"
            )
        lines += [
            "-" * 60,
            f"  Mean Accuracy : {self.mean_accuracy:.4f}",
            f"  Mean F1 Macro : {self.mean_f1_macro:.4f}",
            "=" * 60,
        ]
        return "\n".join(lines)


def _class_weights(y: np.ndarray) -> np.ndarray:
    """
    Inverse-frequency sample weights.
    Corrects for the heavy class-0 imbalance in the '0=stationary' label.
    """
    classes, counts = np.unique(y, return_counts=True)
    freq = dict(zip(classes, counts / len(y)))
    weights = np.array([1.0 / freq[yi] for yi in y])
    weights /= weights.mean()   # normalise so sum ~ n_samples
    return weights


def train_walk_forward(
    X:               np.ndarray,
    y:               np.ndarray,
    n_folds:         int   = 5,
    horizon:         int   = 10,
    max_roll_window: int   = 100,
) -> ModelResults:
    """
    Train XGBoost with walk-forward CV.
    """
    # XGBoost requires 0-indexed classes
    le = LabelEncoder()
    y_enc = le.fit_transform(y)          # {-1,0,1} → {0,1,2}

    splits = list(
        walk_forward_splits(
            n_samples       = len(X),
            n_folds         = n_folds,
            horizon         = horizon,
            max_roll_window = max_roll_window,
        )
    )

    fold_results:    list[FoldResult]      = []
    importance_sum:  np.ndarray | None     = None

    for split in splits:
        tr, te = split.train_idx, split.test_idx

        X_tr, y_tr = X[tr], y_enc[tr]
        X_te, y_te = X[te], y_enc[te]

        w_tr = _class_weights(y_tr)

        model = xgb.XGBClassifier(**XGB_PARAMS)
        model.fit(
            X_tr, y_tr,
            sample_weight    = w_tr,
            eval_set         = [(X_te, y_te)],
            verbose          = False,
        )

        proba  = model.predict_proba(X_te)
        preds  = model.predict(X_te)

        acc    = accuracy_score(y_te, preds)
        f1     = f1_score(y_te, preds, average="macro", zero_division=0)

        fold_results.append(FoldResult(
            fold        = split.fold,
            accuracy    = acc,
            f1_macro    = f1,
            n_train     = len(tr),
            n_test      = len(te),
            best_iter   = model.best_iteration or XGB_PARAMS["n_estimators"],
            pred_labels = le.inverse_transform(preds),
            true_labels = le.inverse_transform(y_te),
            pred_proba  = proba,
            test_idx    = te,
        ))

        imp = model.feature_importances_
        if importance_sum is None:
            importance_sum = imp.copy()
        else:
            importance_sum += imp

        print(
            f"  [Fold {split.fold:02d}] train={len(tr):>7,} | test={len(te):>6,} | "
            f"acc={acc:.4f} | f1={f1:.4f} | best_iter={model.best_iteration}"
        )

    mean_imp = importance_sum / len(fold_results) if importance_sum is not None else np.zeros(X.shape[1])

    # Final model on all available data
    print("\n  Re-training final model on full dataset …")
    w_all    = _class_weights(y_enc)
    final    = xgb.XGBClassifier(**{**XGB_PARAMS, "early_stopping_rounds": None})
    final.fit(X, y_enc, sample_weight=w_all, verbose=False)

    results = ModelResults(
        fold_results  = fold_results,
        feature_names = FEATURE_COLS,
        importances   = mean_imp,
        final_model   = final,
        label_encoder = le,
    )
    results.mean_accuracy = float(np.mean([fr.accuracy  for fr in fold_results]))
    results.mean_f1_macro  = float(np.mean([fr.f1_macro for fr in fold_results]))

    return results


def predict(
    model:   ModelResults,
    X:       np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (labels, probabilities) decoded back to {-1, 0, 1}.
    """
    proba  = model.final_model.predict_proba(X)
    preds  = model.final_model.predict(X)
    labels = model.label_encoder.inverse_transform(preds)
    return labels, proba


def save_model(results: ModelResults, path: str | Path) -> None:
    """Persist trained ModelResults to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(results, f)


def load_model(path: str | Path) -> ModelResults:
    """Load a persisted ModelResults object from disk."""
    with Path(path).open("rb") as f:
        return pickle.load(f)