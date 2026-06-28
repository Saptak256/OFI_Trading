import polars as pl
import numpy as np
from pathlib import Path
from hft_ofi.features.ofi_builder import build_features, build_target
from hft_ofi.models.trainer import (
    FEATURE_COLS,
    train_walk_forward,
    predict,
    save_model,
    load_model,
)
from hft_ofi.backtest.engine import run_backtest
from hft_ofi.utils.reporting import generate_report

# 🔥 UPGRADE: Force saving to a new file so it doesn't load the old micro-scalper brain
MODEL_PATH = Path("models/xgb_model_macro.pkl")

# 🔥 UPGRADE: The New Macro Strategy Parameters
TARGET_HORIZON = 5000       # Predict 5,000 ticks into the future
TARGET_THRESHOLD = 0.0015   # Must move by at least 15 bps (clears the 5 bps exit fee)
MAX_ROLL_WINDOW = 2000      # Matches the longest rolling feature in ofi_builder


def main():
    print("1. Loading raw tick data...")
    # Load your downloaded crypto data here
    df = pl.read_csv("data/binance_btc_ticks.csv")
    
    print("2. Building OFI features (Macro Windows)...")
    df = build_features(df)
    
    # 🔥 Target upgraded to hunt for massive moves
    df = build_target(df, horizon=TARGET_HORIZON, threshold=TARGET_THRESHOLD)
    
    # Drop NaNs created by rolling windows and the target look-ahead
    df = df.drop_nulls()
    df = df.filter(pl.col("has_target"))
    
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("3. Loading or training XGBoost model...")
    # Convert Polars to NumPy for the ML models
    feature_cols = FEATURE_COLS
    X = df.select(feature_cols).to_numpy()
    y = df.select("target").to_numpy().flatten()

    if MODEL_PATH.exists():
        print(f"  Loading existing macro model from {MODEL_PATH}")
        model_results = load_model(MODEL_PATH)
    else:
        print("  No saved model found. Training NEW MACRO model...")
        # 🔥 Engine now passes the new horizon and max roll to the Cross-Validator
        model_results = train_walk_forward(
            X, y, 
            n_folds=5, 
            horizon=TARGET_HORIZON, 
            max_roll_window=MAX_ROLL_WINDOW
        )
        print(model_results.summary())
        print(f"  Saving trained model to {MODEL_PATH}")
        save_model(model_results, MODEL_PATH)

    print("4. Running Event-Driven Backtest (With Macro Sniper Filter)...")
    # Get out-of-sample predictions and probabilities from Miss Boost
    labels, proba = predict(model_results, X)
    
    # --- 🎯 SNIPER BRAIN UPGRADE START ---
    max_proba = np.max(proba, axis=1) if proba.ndim > 1 else proba
    
    # 🔥 UPGRADE: Dropped to 0.80. 
    # Predicting 5 minutes out is much harder than predicting 50ms out.
    # We need to give her room to actually place trades based on strong trends.
    CONFIDENCE_THRESHOLD = 0.80
    filtered_signals = np.where(max_proba > CONFIDENCE_THRESHOLD, labels, 0)
    
    # Calculate current spread and 50-tick rolling average spread
    df = df.with_columns(
        (pl.col("ask_price") - pl.col("bid_price")).alias("spread")
    ).with_columns(
        pl.col("spread").rolling_mean(window_size=50).alias("avg_spread")
    )
    
    spread = df["spread"].to_numpy()
    avg_spread = df["avg_spread"].to_numpy()
    
    # Spread Protection: Unplug her signal if the current spread is wider than average
    filtered_signals[spread > avg_spread] = 0
    # --- 🎯 SNIPER BRAIN UPGRADE END ---
    
    # Run the backtest with the filtered, safe signals and the massive horizon!
    backtest_result = run_backtest(
        df,
        filtered_signals,
        order_size=1,               # Trading 0.1 BTC to lower absolute risk
        exit_horizon=TARGET_HORIZON   # 🔥 Give her 5,000 ticks to ride the trend
    )
    print(backtest_result.summary())
    
    print("5. Generating Tear Sheet...")
    ofi_array = df.select("ofi").to_numpy().flatten()
    generate_report(backtest_result, model_results, ofi_array, "hft_tear_sheet.png")
    
if __name__ == "__main__":
    main()