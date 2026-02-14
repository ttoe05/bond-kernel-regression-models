"""
Comprehensive example of VARKernelRidgeModel usage.

Demonstrates end-to-end workflow from data preprocessing to prediction
and distribution sampling for multi-output yield curve forecasting.
"""

import pandas as pd
import numpy as np
import logging
from sklearn.metrics import mean_squared_error, mean_absolute_error

from var_data_preprocessor import VARDataPreprocessor
from var_kernel_ridge_model import VARKernelRidgeModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    print("=" * 80)
    print("Vector Autoregressive KernelRidge Model - Complete Example")
    print("=" * 80)

    # ==================================================================================
    # STEP 1: Load and Preprocess Data
    # ==================================================================================
    print("\n" + "=" * 80)
    print("STEP 1: Data Loading and Preprocessing")
    print("=" * 80)

    logger.info("Loading raw DGS data...")
    df = pd.read_parquet("data/fred_prorcessed_daily.parquet")

    # Extract DGS columns
    DGS_COLUMNS = [x for x in df.columns if "DGS" in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    logger.info(f"Loaded {len(df_DGS)} samples")
    logger.info(f"Date range: {df_DGS.index.min()} to {df_DGS.index.max()}")
    logger.info(f"DGS columns ({len(DGS_COLUMNS)}): {DGS_COLUMNS}")

    # Create preprocessor
    logger.info("\nCreating VARDataPreprocessor...")
    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,           # 7-day exponential weighted moving average
        n_lags=15,            # Use 15 lagged time periods
        rounding_digits=3     # Round to 3 decimal places
    )

    logger.info(f"EWM span: {preprocessor.ewm_span}")
    logger.info(f"Number of lags: {preprocessor.n_lags}")
    logger.info(f"Expected features: {preprocessor.get_n_features()}")
    logger.info(f"Output dimensions: {preprocessor.get_n_output_dimensions()}")

    # Run preprocessing pipeline
    logger.info("\nRunning preprocessing pipeline...")
    df_processed, X, y = preprocessor.preprocess_pipeline(df_DGS)

    logger.info(f"Processed DataFrame shape: {df_processed.shape}")
    logger.info(f"X (stacked features) shape: {X.shape}")
    logger.info(f"y (target vectors) shape: {y.shape}")

    # ==================================================================================
    # STEP 2: Split Data
    # ==================================================================================
    print("\n" + "=" * 80)
    print("STEP 2: Data Splitting")
    print("=" * 80)

    train_size = 5000
    test_size = 100

    X_train = X[:train_size]
    y_train = y[:train_size]
    X_test = X[train_size:train_size + test_size]
    y_test = y[train_size:train_size + test_size]

    logger.info(f"Training samples: {len(X_train)}")
    logger.info(f"Test samples: {len(X_test)}")
    logger.info(f"Training date range: {df_processed.index[0]} to {df_processed.index[train_size-1]}")
    logger.info(f"Test date range: {df_processed.index[train_size]} to "
                f"{df_processed.index[train_size+test_size-1]}")

    # ==================================================================================
    # STEP 3: Create and Train VAR Model
    # ==================================================================================
    print("\n" + "=" * 80)
    print("STEP 3: Model Training")
    print("=" * 80)

    logger.info("Creating VARKernelRidgeModel...")
    var_model = VARKernelRidgeModel(
        forecast_horizon=1,   # 1-day ahead forecast
        n_lags=15,            # Use 15 lagged periods
        n_outputs=11,         # 11 yield curve points
        n_jobs=-1             # Use all CPU cores
    )

    logger.info("Training model on historical data...")
    training_scores = var_model.train_historical(X_train, y_train, y_train)

    logger.info("\n" + "-" * 40)
    logger.info("Training Results:")
    logger.info("-" * 40)
    logger.info(f"Overall RMSE: {training_scores['overall_rmse']:.4f}")
    logger.info(f"Overall MAE: {training_scores['overall_mae']:.4f}")
    logger.info(f"Overall R²: {training_scores['overall_r2']:.4f}")

    logger.info("\nPer-Output Training RMSE:")
    for i, col in enumerate(DGS_COLUMNS):
        logger.info(f"  {col:10s}: {training_scores['rmse_per_output'][i]:.4f}")

    logger.info("\nPer-Output Horizon Std (for distribution):")
    for i, col in enumerate(DGS_COLUMNS):
        logger.info(f"  {col:10s}: {training_scores['horizon_std_per_output'][i]:.4f}")

    # ==================================================================================
    # STEP 4: Make Point Predictions
    # ==================================================================================
    print("\n" + "=" * 80)
    print("STEP 4: Point Predictions")
    print("=" * 80)

    logger.info("Making point predictions on test set...")
    predictions = var_model.predict_val(X_test)

    logger.info(f"Predictions shape: {predictions.shape}")

    # Calculate test metrics
    test_mse_per_output = np.zeros(11)
    test_rmse_per_output = np.zeros(11)
    test_mae_per_output = np.zeros(11)

    for i in range(11):
        test_mse_per_output[i] = mean_squared_error(y_test[:, i], predictions[:, i])
        test_rmse_per_output[i] = np.sqrt(test_mse_per_output[i])
        test_mae_per_output[i] = mean_absolute_error(y_test[:, i], predictions[:, i])

    logger.info("\n" + "-" * 40)
    logger.info("Test Set Results:")
    logger.info("-" * 40)
    logger.info(f"Overall Test RMSE: {test_rmse_per_output.mean():.4f}")
    logger.info(f"Overall Test MAE: {test_mae_per_output.mean():.4f}")

    logger.info("\nPer-Output Test RMSE:")
    for i, col in enumerate(DGS_COLUMNS):
        logger.info(f"  {col:10s}: {test_rmse_per_output[i]:.4f}")

    # ==================================================================================
    # STEP 5: Sample Predictions (First 3 test points)
    # ==================================================================================
    print("\n" + "=" * 80)
    print("STEP 5: Sample Predictions")
    print("=" * 80)

    logger.info("\nFirst 3 test point predictions:")
    logger.info("\nActual vs Predicted Yield Curves:")
    logger.info("-" * 80)

    for idx in range(min(3, len(y_test))):
        test_date = df_processed.index[train_size + idx]
        logger.info(f"\nDate: {test_date}")
        logger.info(f"{'Maturity':12s} {'Actual':>10s} {'Predicted':>10s} {'Error':>10s}")
        logger.info("-" * 50)

        for i, col in enumerate(DGS_COLUMNS):
            actual = y_test[idx, i]
            pred = predictions[idx, i]
            error = pred - actual
            logger.info(f"{col:12s} {actual:10.4f} {pred:10.4f} {error:10.4f}")

    # ==================================================================================
    # STEP 6: Generate Distribution Samples
    # ==================================================================================
    print("\n" + "=" * 80)
    print("STEP 6: Distribution Sampling")
    print("=" * 80)

    logger.info("Generating distribution samples for first 5 test points...")
    n_samples = 1000
    samples = var_model.predict_val_distribution(X_test[:5], n_samples=n_samples)

    logger.info(f"Distribution samples shape: {samples.shape}")
    logger.info(f"  (n_samples={n_samples}, n_predictions=5, n_outputs=11)")

    # Analyze distribution statistics
    logger.info("\nDistribution Statistics (First Test Point):")
    logger.info("-" * 60)

    for i, col in enumerate(DGS_COLUMNS):
        point_pred = predictions[0, i]
        sample_mean = samples[:, 0, i].mean()
        sample_std = samples[:, 0, i].std()
        percentile_5 = np.percentile(samples[:, 0, i], 5)
        percentile_95 = np.percentile(samples[:, 0, i], 95)

        logger.info(f"{col:10s}: Point={point_pred:.4f}, "
                    f"Mean={sample_mean:.4f}, Std={sample_std:.4f}, "
                    f"90% CI=[{percentile_5:.4f}, {percentile_95:.4f}]")

    # ==================================================================================
    # STEP 7: Multi-Step Recursive Forecasting
    # ==================================================================================
    print("\n" + "=" * 80)
    print("STEP 7: Multi-Step Recursive Forecasting")
    print("=" * 80)

    logger.info("Generating 5-step ahead forecasts for first 3 test points...")
    batch_predictions = var_model.predict_autoregressive_batch(X_test[:3], steps=5)

    logger.info(f"Batch predictions shape: {batch_predictions.shape}")
    logger.info(f"  (n_predictions=3, n_steps=5, n_outputs=11)")

    logger.info("\nFirst test point 5-step forecast (DGS10 only):")
    logger.info("-" * 40)
    dgs10_idx = DGS_COLUMNS.index('DGS10')

    for step in range(5):
        value = batch_predictions[0, step, dgs10_idx]
        logger.info(f"  Step {step+1}: {value:.4f}")

    # ==================================================================================
    # STEP 8: Model Summary
    # ==================================================================================
    print("\n" + "=" * 80)
    print("STEP 8: Model Summary")
    print("=" * 80)

    summary = var_model.get_model_summary()

    logger.info("Model Configuration:")
    logger.info("-" * 40)
    logger.info(f"Model Type: {summary['model_type']}")
    logger.info(f"Forecast Horizon: {summary['forecast_horizon']}")
    logger.info(f"Number of Lags: {summary['n_lags']}")
    logger.info(f"Output Dimensions: {summary['n_outputs']}")
    logger.info(f"Total Features: {summary['total_features']}")
    logger.info(f"Training Status: {summary['is_trained']}")

    # ==================================================================================
    # STEP 9: Comparison Summary
    # ==================================================================================
    print("\n" + "=" * 80)
    print("STEP 9: Performance Summary")
    print("=" * 80)

    logger.info("\nModel Performance Comparison:")
    logger.info("-" * 60)
    logger.info(f"{'Metric':<30s} {'Training':<15s} {'Test':<15s}")
    logger.info("-" * 60)
    logger.info(f"{'RMSE (Overall)':<30s} "
                f"{training_scores['overall_rmse']:>14.4f} "
                f"{test_rmse_per_output.mean():>14.4f}")
    logger.info(f"{'MAE (Overall)':<30s} "
                f"{training_scores['overall_mae']:>14.4f} "
                f"{test_mae_per_output.mean():>14.4f}")
    logger.info(f"{'R² (Overall)':<30s} "
                f"{training_scores['overall_r2']:>14.4f} "
                f"{'N/A':>14s}")

    # ==================================================================================
    # Completion
    # ==================================================================================
    print("\n" + "=" * 80)
    print("✅ EXAMPLE COMPLETED SUCCESSFULLY!")
    print("=" * 80)

    logger.info("\nKey Takeaways:")
    logger.info("  1. VAR model successfully predicts 11-dimensional yield curves")
    logger.info("  2. Recursive forecasting handles vector predictions correctly")
    logger.info("  3. Per-output metrics enable granular performance analysis")
    logger.info("  4. Distribution sampling provides uncertainty quantification")
    logger.info("  5. Multi-step forecasting enables horizon predictions")


if __name__ == "__main__":
    main()
