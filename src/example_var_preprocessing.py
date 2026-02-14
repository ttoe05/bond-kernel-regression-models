"""
Example usage of VARDataPreprocessor for yield curve modeling.

Demonstrates how to preprocess raw DGS data and train a KernelRidge model.
"""

import pandas as pd
import numpy as np
from var_data_preprocessor import VARDataPreprocessor
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_squared_error, mean_absolute_error


def main():
    print("=" * 70)
    print("Vector Autoregressive Preprocessing Example")
    print("=" * 70)

    # Step 1: Load raw DGS data
    print("\n1. Loading raw DGS data...")
    df = pd.read_parquet("data/fred_prorcessed_daily.parquet")
    DGS_COLUMNS = [x for x in df.columns if "DGS" in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    print(f"   Loaded {len(df_DGS)} samples")
    print(f"   Date range: {df_DGS.index.min()} to {df_DGS.index.max()}")
    print(f"   DGS columns: {DGS_COLUMNS}")

    # Step 2: Create preprocessor
    print("\n2. Creating VARDataPreprocessor...")
    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,           # 7-day exponential weighted moving average
        n_lags=15,            # Use 15 lagged time periods
        rounding_digits=3     # Round to 3 decimal places
    )

    print(f"   EWM span: {preprocessor.ewm_span}")
    print(f"   Number of lags: {preprocessor.n_lags}")
    print(f"   Expected features: {preprocessor.get_n_features()}")
    print(f"   Output dimensions: {preprocessor.get_n_output_dimensions()}")

    # Step 3: Run preprocessing pipeline
    print("\n3. Running preprocessing pipeline...")
    df_processed, X, y = preprocessor.preprocess_pipeline(df_DGS)

    print(f"   Processed DataFrame shape: {df_processed.shape}")
    print(f"   X (features) shape: {X.shape}")
    print(f"   y (targets) shape: {y.shape}")

    # Step 4: Split data for training and testing
    print("\n4. Splitting data...")
    train_size = 5000
    test_size = 100

    X_train = X[:train_size]
    y_train = y[:train_size]
    X_test = X[train_size:train_size + test_size]
    y_test = y[train_size:train_size + test_size]

    print(f"   Training samples: {len(X_train)}")
    print(f"   Test samples: {len(X_test)}")

    # Step 5: Train KernelRidge model
    print("\n5. Training KernelRidge model...")
    model = KernelRidge(kernel='rbf', alpha=1.0, gamma=0.001)
    model.fit(X_train, y_train)
    print("   ✓ Model trained successfully")

    # Step 6: Make predictions
    print("\n6. Making predictions...")
    y_pred = model.predict(X_test)
    print(f"   Predictions shape: {y_pred.shape}")

    # Step 7: Evaluate predictions
    print("\n7. Evaluating predictions...")

    # Overall metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)

    print(f"   Overall RMSE: {rmse:.4f}")
    print(f"   Overall MAE: {mae:.4f}")

    # Per-yield-point metrics
    print("\n   Per yield point errors:")
    for i, col in enumerate(DGS_COLUMNS):
        yield_rmse = np.sqrt(mean_squared_error(y_test[:, i], y_pred[:, i]))
        print(f"   {col:10s}: RMSE = {yield_rmse:.4f}")

    # Step 8: Show sample predictions
    print("\n8. Sample predictions (first 3 test points):")
    print("\n   Index | Actual Curve (first 5 points) | Predicted Curve (first 5 points)")
    print("   " + "-" * 75)
    for i in range(min(3, len(y_test))):
        actual_str = ", ".join(f"{v:.3f}" for v in y_test[i][:5])
        pred_str = ", ".join(f"{v:.3f}" for v in y_pred[i][:5])
        print(f"   {i:5d} | {actual_str:27s} | {pred_str}")

    # Step 9: Demonstrate pipeline with shifted targets
    print("\n9. Running pipeline with shifted targets...")
    df_with_future, X_future, y_future = preprocessor.preprocess_pipeline(
        df_DGS,
        include_shifted_targets=True,
        shift_periods=1
    )

    print(f"   DGS_future column created: {'DGS_future' in df_with_future.columns}")
    print(f"   Can be used for horizon residual calculation")

    print("\n" + "=" * 70)
    print("✅ Example completed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
