"""
Test suite for VARKernelRidgeModel.

Validates multi-output forecasting, vector lag handling, and recursive predictions.
"""

import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from var_kernel_ridge_model import VARKernelRidgeModel
from var_data_preprocessor import VARDataPreprocessor


def test_vector_lag_update():
    """Test critical vector lag feature updating."""
    print("Testing vector lag update...")

    # Simple case: 3 lags, 2 outputs
    model = VARKernelRidgeModel(n_lags=3, n_outputs=2)

    current_lags = np.array([1, 2, 3, 4, 5, 6])  # [lag_1, lag_2, lag_3]
    new_pred = np.array([7, 8])

    new_lags = model._create_future_features(current_lags, new_pred)

    expected = np.array([7, 8, 1, 2, 3, 4])  # [new_pred, lag_1, lag_2]
    assert np.allclose(new_lags, expected), \
        f"Lag update failed: expected {expected}, got {new_lags}"

    print("  ✓ Vector lag update works correctly")

    # Real case: 15 lags, 11 outputs
    model_real = VARKernelRidgeModel(n_lags=15, n_outputs=11)
    current_lags_real = np.arange(165)  # 0-164
    new_pred_real = np.arange(11) + 1000  # 1000-1010

    new_lags_real = model_real._create_future_features(current_lags_real, new_pred_real)

    # Check new prediction at front
    assert np.allclose(new_lags_real[:11], new_pred_real), "New prediction not at front"

    # Check old lag_1 moved to lag_2 position
    assert np.allclose(new_lags_real[11:22], current_lags_real[:11]), "Lag shifting incorrect"

    # Check oldest lag removed
    assert len(new_lags_real) == 165, "Lag length changed"

    print("  ✓ Real-world lag update (15 lags, 11 outputs) works correctly")


def test_get_lag_from_stacked():
    """Test extracting individual lag vectors from stacked features."""
    print("\nTesting lag extraction from stacked features...")

    model = VARKernelRidgeModel(n_lags=15, n_outputs=11)

    # Create stacked lags where each lag is identifiable
    stacked = np.zeros(165)
    for i in range(15):
        start = i * 11
        end = start + 11
        stacked[start:end] = i  # Fill each lag with its index

    # Extract specific lags
    lag_0 = model.get_lag_from_stacked(stacked, 0)  # Most recent
    lag_5 = model.get_lag_from_stacked(stacked, 5)
    lag_14 = model.get_lag_from_stacked(stacked, 14)  # Oldest

    assert np.allclose(lag_0, np.zeros(11)), "Lag 0 extraction failed"
    assert np.allclose(lag_5, np.full(11, 5)), "Lag 5 extraction failed"
    assert np.allclose(lag_14, np.full(11, 14)), "Lag 14 extraction failed"

    print("  ✓ Lag extraction works correctly")


def test_forecast_recursive_shape():
    """Test recursive forecasting produces correct shapes."""
    print("\nTesting recursive forecasting shapes...")

    # Load and preprocess data
    df = pd.read_parquet("data/fred_prorcessed_daily.parquet")
    DGS_COLUMNS = [x for x in df.columns if "DGS" in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15,
        rounding_digits=3
    )
    df_processed, X, y = preprocessor.preprocess_pipeline(df_DGS)

    # Train model
    model = VARKernelRidgeModel(forecast_horizon=5, n_lags=15, n_outputs=11)
    model.train_historical(X[:500], y[:500], y[:500])

    # Test recursive forecasting
    initial_lags = X[500]  # Shape: (165,)
    predictions = model._forecast_recursive(initial_lags, steps=5)

    assert predictions.shape == (5, 11), \
        f"Recursive forecast shape incorrect: expected (5, 11), got {predictions.shape}"

    print(f"  ✓ Recursive forecasting produces correct shape: {predictions.shape}")

    # Test with different steps
    predictions_10 = model._forecast_recursive(initial_lags, steps=10)
    assert predictions_10.shape == (10, 11), "10-step forecast shape incorrect"

    print("  ✓ Multi-step forecasting works correctly")


def test_horizon_residuals_shape():
    """Test per-output horizon residuals calculation."""
    print("\nTesting horizon residuals calculation...")

    df = pd.read_parquet("data/fred_prorcessed_daily.parquet")
    DGS_COLUMNS = [x for x in df.columns if "DGS" in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15,
        rounding_digits=3
    )
    df_processed, X, y = preprocessor.preprocess_pipeline(df_DGS)

    # Train model
    model = VARKernelRidgeModel(forecast_horizon=1, n_lags=15, n_outputs=11)
    model.train_historical(X[:500], y[:500], y[:500])

    # Check horizon residuals
    assert model.horizon_std_per_output.shape == (11,), \
        f"Horizon std shape incorrect: expected (11,), got {model.horizon_std_per_output.shape}"

    assert np.all(model.horizon_std_per_output > 0), \
        "Some horizon std values are non-positive"

    print(f"  ✓ Horizon residuals shape correct: {model.horizon_std_per_output.shape}")
    print(f"  ✓ Mean horizon std: {model.horizon_std_per_output.mean():.4f}")
    print(f"  ✓ Min/Max std: {model.horizon_std_per_output.min():.4f} / "
          f"{model.horizon_std_per_output.max():.4f}")


def test_prediction_shapes():
    """Test all prediction methods produce correct shapes."""
    print("\nTesting prediction method shapes...")

    df = pd.read_parquet("data/fred_prorcessed_daily.parquet")
    DGS_COLUMNS = [x for x in df.columns if "DGS" in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15,
        rounding_digits=3
    )
    df_processed, X, y = preprocessor.preprocess_pipeline(df_DGS)

    # Train model
    model = VARKernelRidgeModel(forecast_horizon=1, n_lags=15, n_outputs=11)
    model.train_historical(X[:500], y[:500], y[:500])

    X_test = X[500:510]

    # Test predict_val
    predictions = model.predict_val(X_test)
    assert predictions.shape == (10, 11), \
        f"predict_val shape incorrect: expected (10, 11), got {predictions.shape}"
    print(f"  ✓ predict_val shape: {predictions.shape}")

    # Test predict_val_distribution
    samples = model.predict_val_distribution(X_test[:3], n_samples=100)
    assert samples.shape == (100, 3, 11), \
        f"Distribution shape incorrect: expected (100, 3, 11), got {samples.shape}"
    print(f"  ✓ predict_val_distribution shape: {samples.shape}")

    # Test predict_autoregressive_batch
    batch_preds = model.predict_autoregressive_batch(X_test[:3], steps=5)
    assert batch_preds.shape == (3, 5, 11), \
        f"Batch predictions shape incorrect: expected (3, 5, 11), got {batch_preds.shape}"
    print(f"  ✓ predict_autoregressive_batch shape: {batch_preds.shape}")


def test_training_metrics_structure():
    """Test training metrics are calculated per output."""
    print("\nTesting training metrics structure...")

    df = pd.read_parquet("data/fred_prorcessed_daily.parquet")
    DGS_COLUMNS = [x for x in df.columns if "DGS" in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15,
        rounding_digits=3
    )
    df_processed, X, y = preprocessor.preprocess_pipeline(df_DGS)

    # Train model
    model = VARKernelRidgeModel(forecast_horizon=1, n_lags=15, n_outputs=11)
    scores = model.train_historical(X[:500], y[:500], y[:500])

    # Check metric structure
    assert 'mse_per_output' in scores, "Missing mse_per_output"
    assert 'rmse_per_output' in scores, "Missing rmse_per_output"
    assert 'mae_per_output' in scores, "Missing mae_per_output"
    assert 'r2_per_output' in scores, "Missing r2_per_output"
    assert 'overall_mse' in scores, "Missing overall_mse"
    assert 'overall_rmse' in scores, "Missing overall_rmse"

    # Check shapes
    assert scores['mse_per_output'].shape == (11,), "mse_per_output shape incorrect"
    assert scores['rmse_per_output'].shape == (11,), "rmse_per_output shape incorrect"
    assert scores['mae_per_output'].shape == (11,), "mae_per_output shape incorrect"
    assert scores['r2_per_output'].shape == (11,), "r2_per_output shape incorrect"

    # Check values are reasonable
    assert np.all(scores['mse_per_output'] > 0), "MSE values not positive"
    assert np.all(scores['r2_per_output'] <= 1), "R2 values > 1"

    print("  ✓ Training metrics structure correct")
    print(f"  ✓ Overall RMSE: {scores['overall_rmse']:.4f}")
    print(f"  ✓ Overall R2: {scores['overall_r2']:.4f}")


def test_yield_constraints():
    """Test that predictions and samples respect yield constraints."""
    print("\nTesting yield constraints...")

    df = pd.read_parquet("data/fred_prorcessed_daily.parquet")
    DGS_COLUMNS = [x for x in df.columns if "DGS" in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15,
        rounding_digits=3
    )
    df_processed, X, y = preprocessor.preprocess_pipeline(df_DGS)

    # Train model
    model = VARKernelRidgeModel(forecast_horizon=1, n_lags=15, n_outputs=11)
    model.train_historical(X[:500], y[:500], y[:500])

    # Test predictions
    predictions = model.predict_val(X[500:510])
    assert np.all(predictions >= 0), "Some predictions are negative"
    print("  ✓ Point predictions are non-negative")

    # Test distribution samples
    samples = model.predict_val_distribution(X[500:505], n_samples=100)
    assert np.all(samples >= 0), "Some distribution samples are negative"
    print("  ✓ Distribution samples are non-negative")


def test_model_summary():
    """Test model summary contains all expected information."""
    print("\nTesting model summary...")

    df = pd.read_parquet("data/fred_prorcessed_daily.parquet")
    DGS_COLUMNS = [x for x in df.columns if "DGS" in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15,
        rounding_digits=3
    )
    df_processed, X, y = preprocessor.preprocess_pipeline(df_DGS)

    # Test untrained model
    model = VARKernelRidgeModel(forecast_horizon=1, n_lags=15, n_outputs=11)
    summary_untrained = model.get_model_summary()
    assert summary_untrained['status'] == 'not_trained', "Untrained model status incorrect"
    print("  ✓ Untrained model summary correct")

    # Train and test
    model.train_historical(X[:500], y[:500], y[:500])
    summary = model.get_model_summary()

    assert summary['model_type'] == 'VARKernelRidgeModel', "Model type incorrect"
    assert summary['forecast_horizon'] == 1, "Forecast horizon incorrect"
    assert summary['n_lags'] == 15, "n_lags incorrect"
    assert summary['n_outputs'] == 11, "n_outputs incorrect"
    assert summary['total_features'] == 165, "total_features incorrect"
    assert summary['is_trained'] == True, "is_trained flag incorrect"

    print("  ✓ Trained model summary complete and correct")


def test_recursive_consistency():
    """Test that recursive forecasting is consistent with multiple calls."""
    print("\nTesting recursive forecasting consistency...")

    df = pd.read_parquet("data/fred_prorcessed_daily.parquet")
    DGS_COLUMNS = [x for x in df.columns if "DGS" in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15,
        rounding_digits=3
    )
    df_processed, X, y = preprocessor.preprocess_pipeline(df_DGS)

    # Train model
    model = VARKernelRidgeModel(forecast_horizon=3, n_lags=15, n_outputs=11)
    model.train_historical(X[:500], y[:500], y[:500])

    # Test same initial conditions produce same results
    initial_lags = X[500]

    pred1 = model._forecast_recursive(initial_lags.copy(), steps=3)
    pred2 = model._forecast_recursive(initial_lags.copy(), steps=3)

    assert np.allclose(pred1, pred2), "Recursive forecasting not deterministic"
    print("  ✓ Recursive forecasting is deterministic")

    # Test that 1-step + 1-step = 2-step forecast
    pred_step1 = model._forecast_recursive(initial_lags.copy(), steps=1)

    # Update lags with step 1 prediction
    updated_lags = model._create_future_features(initial_lags.copy(), pred_step1[0])
    pred_step2 = model._forecast_recursive(updated_lags, steps=1)

    # Compare with direct 2-step
    pred_2step = model._forecast_recursive(initial_lags.copy(), steps=2)

    assert np.allclose(pred_step1[0], pred_2step[0]), "Step 1 predictions don't match"
    assert np.allclose(pred_step2[0], pred_2step[1]), "Step 2 predictions don't match"

    print("  ✓ Multi-step forecasting is consistent")


if __name__ == "__main__":
    print("=" * 70)
    print("VARKernelRidgeModel Test Suite")
    print("=" * 70)

    try:
        test_vector_lag_update()
        test_get_lag_from_stacked()
        test_forecast_recursive_shape()
        test_horizon_residuals_shape()
        test_prediction_shapes()
        test_training_metrics_structure()
        test_yield_constraints()
        test_model_summary()
        test_recursive_consistency()

        print("\n" + "=" * 70)
        print("🎉 ALL TESTS PASSED! 🎉")
        print("=" * 70)

    except AssertionError as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
