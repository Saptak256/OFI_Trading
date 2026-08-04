import polars as pl
import numpy as np
from pathlib import Path

from hft_ofi.features.ofi_builder import build_features, build_target
from hft_ofi.models.cv import final_oos_split  # 🔥 IMPORT ADDED
from hft_ofi.models.trainer import (
    FEATURE_COLS,
    train_walk_forward,
    predict,
    save_model,
    load_model,
)
from hft_ofi.backtest.engine import run_backtest
from hft_ofi.utils.reporting import generate_report

MODEL_PATH = Path("models/xgb_model_macro.pkl")

TARGET_HORIZON = 5000       
TARGET_THRESHOLD = 0.0015   
MAX_ROLL_WINDOW = 2000      


def main():
    print("1. Loading raw tick data...")
    df = pl.read_csv("data/binance_btc_ticks.csv")
    
    print("2. Building OFI features (Macro Windows)...")
    df = build_features(df)
    df = build_target(df, horizon=TARGET_HORIZON, threshold=TARGET_THRESHOLD)
    
    df = df.drop_nulls()
    df = df.filter(pl.col("has_target"))
    
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("3. Slicing data into strict Train and OOS Test sets...")
    feature_cols = FEATURE_COLS
    X = df.select(feature_cols).to_numpy()
    y = df.select("target").to_numpy().flatten()
    
    # 🔥 UPGRADE: Generate the strict split with the 7,000 tick dead zone
    train_idx, test_idx = final_oos_split(
        n_samples=len(df),
        test_frac=0.2, 
        horizon=TARGET_HORIZON,
        max_roll_window=MAX_ROLL_WINDOW
    )
    
    # Apply the splits to our feature matrices and target arrays
    X_train, y_train = X[train_idx], y[train_idx]
    X_test = X[test_idx]
    
    # We only need the test portion of the dataframe for the backtest
    test_df = df[test_idx]

    print("4. Loading or training XGBoost model...")
    if MODEL_PATH.exists():
        print(f"  Loading existing macro model from {MODEL_PATH}")
        model_results = load_model(MODEL_PATH)
    else:
        print("  No saved model found. Training NEW MACRO model...")
        # 🔥 We now ONLY pass the isolated training data to the Cross-Validator
        model_results = train_walk_forward(
            X_train, y_train, 
            n_folds=5, 
            horizon=TARGET_HORIZON, 
            max_roll_window=MAX_ROLL_WINDOW
        )
        print(model_results.summary())
        print(f"  Saving trained model to {MODEL_PATH}")
        save_model(model_results, MODEL_PATH)

    print("5. Running Event-Driven Backtest (With Macro Sniper Filter)...")
    # 🔥 The model now generates predictions ONLY for the unseen test data
    labels, proba = predict(model_results, X_test)
    
    # --- 🎯 SNIPER BRAIN UPGRADE START ---
    max_proba = np.max(proba, axis=1) if proba.ndim > 1 else proba
    
    CONFIDENCE_THRESHOLD = 0.80
    filtered_signals = np.where(max_proba > CONFIDENCE_THRESHOLD, labels, 0)
    
    # Calculate current spread and 50-tick rolling average spread on test set
    test_df = test_df.with_columns(
        (pl.col("ask_price") - pl.col("bid_price")).alias("spread")
    ).with_columns(
        pl.col("spread").rolling_mean(window_size=50).alias("avg_spread")
    )
    
    spread = test_df["spread"].to_numpy()
    avg_spread = test_df["avg_spread"].to_numpy()
    
    # Spread Protection
    filtered_signals[spread > avg_spread] = 0
    # --- 🎯 SNIPER BRAIN UPGRADE END ---
    
    # 🔥 The backtest engine is now fed ONLY the unseen test_df
    backtest_result = run_backtest(
        test_df,
        filtered_signals,
        order_size=1,               
        exit_horizon=TARGET_HORIZON   
    )
    print(backtest_result.summary())
    
    print("6. Generating Tear Sheet...")
    # Get the OFI array for the visualizer strictly from the test data
    ofi_array = test_df.select("ofi").to_numpy().flatten()
    generate_report(backtest_result, model_results, ofi_array, "hft_tear_sheet.png")
    
if __name__ == "__main__":
    main()