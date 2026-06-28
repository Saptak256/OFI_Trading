"""
Reporting and visualisation utilities.

Generates a comprehensive 6-panel figure covering:
  1. Cumulative PnL curve
  2. Drawdown profile
  3. Feature importances (top-N)
  4. Confusion matrix (last fold)
  5. OFI time series (sample)
  6. Per-fold walk-forward accuracy & F1
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from sklearn.metrics import confusion_matrix

from hft_ofi.backtest.engine import BacktestResult
from hft_ofi.models.trainer  import ModelResults


PALETTE = {
    "bg":      "#0d1117",
    "panel":   "#161b22",
    "accent1": "#58a6ff",
    "accent2": "#3fb950",
    "accent3": "#f85149",
    "accent4": "#d29922",
    "text":    "#c9d1d9",
    "grid":    "#21262d",
}

def _apply_dark_style():
    plt.rcParams.update({
        "figure.facecolor":  PALETTE["bg"],
        "axes.facecolor":    PALETTE["panel"],
        "axes.edgecolor":    PALETTE["grid"],
        "axes.labelcolor":   PALETTE["text"],
        "xtick.color":       PALETTE["text"],
        "ytick.color":       PALETTE["text"],
        "text.color":        PALETTE["text"],
        "grid.color":        PALETTE["grid"],
        "grid.alpha":        0.6,
        "legend.facecolor":  PALETTE["panel"],
        "legend.edgecolor":  PALETTE["grid"],
        "font.family":       "monospace",
        "font.size":         9,
    })


def generate_report(
    result:    BacktestResult,
    model:     ModelResults,
    ofi:       np.ndarray,
    save_path: str = "/mnt/user-data/outputs/hft_ofi_report.png",
) -> str:
    _apply_dark_style()

    fig = plt.figure(figsize=(20, 14), constrained_layout=True)
    fig.suptitle(
        "HFT Market-Making via OFI  ·  Performance Dashboard",
        fontsize=16, fontweight="bold", color=PALETTE["accent1"], y=0.98,
    )

    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ── 1. Cumulative PnL ────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    cum = result.cumulative_pnl
    x   = np.arange(len(cum))
    ax1.fill_between(x, cum, 0, where=cum >= 0, alpha=0.3, color=PALETTE["accent2"])
    ax1.fill_between(x, cum, 0, where=cum <  0, alpha=0.3, color=PALETTE["accent3"])
    ax1.plot(x, cum, color=PALETTE["accent2"], linewidth=1.2, label="Cumulative PnL")
    ax1.axhline(0, color=PALETTE["grid"], linewidth=0.8, linestyle="--")
    ax1.set_title("Cumulative PnL (USD)", color=PALETTE["accent2"])
    ax1.set_xlabel("Tick")
    ax1.set_ylabel("PnL ($)")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.4)

    # Annotate final PnL
    ax1.annotate(
        f"Final: ${result.total_pnl:,.2f}",
        xy=(len(cum) - 1, cum[-1]),
        xytext=(-80, 12),
        textcoords="offset points",
        color=PALETTE["accent2"],
        fontsize=9,
        arrowprops=dict(arrowstyle="->", color=PALETTE["accent2"], lw=0.8),
    )

    # ── 2. Drawdown ───────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, :2])
    roll_max   = np.maximum.accumulate(cum)
    drawdown   = cum - roll_max
    ax2.fill_between(x, drawdown, 0, alpha=0.6, color=PALETTE["accent3"])
    ax2.plot(x, drawdown, color=PALETTE["accent3"], linewidth=0.8)
    ax2.set_title(f"Drawdown  (Max: ${result.max_drawdown:,.2f})", color=PALETTE["accent3"])
    ax2.set_xlabel("Tick")
    ax2.set_ylabel("Drawdown ($)")
    ax2.grid(True, alpha=0.4)

    # ── 3. Feature Importances ────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    imp    = model.importances
    feat   = model.feature_names
    idx    = np.argsort(imp)[-12:]  # top 12
    colors = [PALETTE["accent1"]] * len(idx)
    ax3.barh(
        [feat[i] for i in idx],
        imp[idx],
        color=colors, edgecolor=PALETTE["grid"], linewidth=0.5,
    )
    ax3.set_title("Feature Importances\n(mean gain, all folds)", color=PALETTE["accent1"])
    ax3.set_xlabel("Mean Gain")
    ax3.grid(True, axis="x", alpha=0.4)

    # ── 4. Confusion Matrix (last fold) ───────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 2])
    last = model.fold_results[-1]
    cm   = confusion_matrix(last.true_labels, last.pred_labels, labels=[-1, 0, 1])
    cmap = LinearSegmentedColormap.from_list(
        "ofi_cm", [PALETTE["panel"], PALETTE["accent1"]]
    )
    sns.heatmap(
        cm, annot=True, fmt="d", cmap=cmap, ax=ax4,
        xticklabels=["Dn", "Flat", "Up"],
        yticklabels=["Dn", "Flat", "Up"],
        linewidths=0.5, linecolor=PALETTE["grid"],
        cbar_kws={"shrink": 0.7},
    )
    ax4.set_title(f"Confusion Matrix\n(Fold {last.fold}, acc={last.accuracy:.3f})",
                  color=PALETTE["accent4"])
    ax4.set_xlabel("Predicted")
    ax4.set_ylabel("True")

    # ── 5. OFI Sample ─────────────────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, :2])
    sample = min(2000, len(ofi))
    ofi_s  = ofi[-sample:]
    xs     = np.arange(len(ofi_s))
    ax5.bar(xs[ofi_s >= 0], ofi_s[ofi_s >= 0], color=PALETTE["accent2"],
            alpha=0.7, width=1.0, label="Buy pressure")
    ax5.bar(xs[ofi_s < 0],  ofi_s[ofi_s < 0],  color=PALETTE["accent3"],
            alpha=0.7, width=1.0, label="Sell pressure")
    ax5.axhline(0, color=PALETTE["text"], linewidth=0.5)
    ax5.set_title(f"OFI  (last {sample} ticks)", color=PALETTE["text"])
    ax5.set_xlabel("Tick offset")
    ax5.set_ylabel("OFI")
    ax5.legend(fontsize=8)
    ax5.grid(True, alpha=0.4)

    # ── 6. Walk-Forward CV Metrics ────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[2, 2])
    folds   = [fr.fold for fr in model.fold_results]
    accs    = [fr.accuracy  for fr in model.fold_results]
    f1s     = [fr.f1_macro  for fr in model.fold_results]
    bw = 0.35
    bars1 = ax6.bar(
        [f - bw / 2 for f in folds], accs,
        width=bw, color=PALETTE["accent1"], alpha=0.85, label="Accuracy"
    )
    bars2 = ax6.bar(
        [f + bw / 2 for f in folds], f1s,
        width=bw, color=PALETTE["accent4"], alpha=0.85, label="F1 Macro"
    )
    ax6.axhline(
        np.mean(accs), color=PALETTE["accent1"],
        linewidth=1.0, linestyle="--", alpha=0.7
    )
    ax6.axhline(
        np.mean(f1s), color=PALETTE["accent4"],
        linewidth=1.0, linestyle="--", alpha=0.7
    )
    ax6.set_title("Walk-Forward CV Scores\nper fold", color=PALETTE["text"])
    ax6.set_xlabel("Fold")
    ax6.set_ylabel("Score")
    ax6.set_xticks(folds)
    ax6.set_ylim(0, 1.0)
    ax6.legend(fontsize=8)
    ax6.grid(True, axis="y", alpha=0.4)

    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    return save_path