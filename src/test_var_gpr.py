"""
Test suite for VARGaussianProcessModel.

Validates GPR-specific functionality, uncertainty quantification,
and comparison with VARKernelRidgeModel.
"""

import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from var_gaussian_process_model import VARGaussianProcessModel
from var_kernel_ridge_model import VARKernelRidgeModel
from var_data_preprocessor import VARDataPreprocessor


def test_multioutput_gpr_integration():
    """Test MultiOutputRegressor integration."""
    print("Testing MultiOutputRegressor integration...")

    from sklearn.multioutput import MultiOutputRegressor

    df = pd.read_parquet("data/fred_prorcessed_daily.parquet")
    DGS_COLUMNS = [x for x in df.columns if "DGS" in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15
    )
    df_processed, X, y = preprocessor.preprocess_pipeline(df_DGS)

    # Train model
    model = VARGaussianProcessModel(n_outputs=11, max_training_samples=300)
    model.train_historical(X[:300], y[:300], y[:300])

    assert isinstance(model.best_model, MultiOutputRegressor), \
        "Model should be MultiOutputRegressor"
    assert len(model.best_model.estimators_) == 11, \
        "Should have 11 GP estimators"

    print("  ✓ MultiOutputRegressor integration works")


def test_predict_with_uncertainty():
    """Test predictions with uncertainty estimates."""
    print("\nTesting predictions with uncertainty...")

    df = pd.read_parquet("data/fred_prorcessed_daily.parquet")
    DGS_COLUMNS = [x for x in df.columns if "DGS" in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15
    )
    df_processed, X, y = preprocessor.preprocess_pipeline(df_DGS)

    # Train model
    model = VARGaussianProcessModel(max_training_samples=300)
    model.train_historical(X[:300], y[:300], y[:300])

    # Test predictions with uncertainty
    pred_mean, pred_std = model.predict_with_uncertainty(X[300:310])

    assert pred_mean.shape == (10, 11), \
        f"Prediction mean shape incorrect: {pred_mean.shape}"
    assert pred_std.shape == (10, 11), \
        f"Prediction std shape incorrect: {pred_std.shape}"
    assert np.all(pred_std > 0), \
        "All uncertainties should be positive"

    print(f"  ✓ Uncertainty predictions shape: {pred_mean.shape}, {pred_std.shape}")
    print(f"  ✓ Mean uncertainty: {pred_std.mean():.4f}")
    print(f"  ✓ All uncertainties positive")


def test_sample_y_functionality():
    """Test GPR's sample_y() integration."""
    print("\nTesting sample_y() functionality...")

    df = pd.read_parquet("data/fred_prorcessed_daily.parquet")
    DGS_COLUMNS = [x for x in df.columns if "DGS" in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15
    )
    df_processed, X, y = preprocessor.preprocess_pipeline(df_DGS)

    # Train model
    model = VARGaussianProcessModel(
        max_training_samples=300,
        use_recursive_sampling=True  # Test recursive sampling
    )
    model.train_historical(X[:300], y[:300], y[:300])

    # Test distribution sampling
    samples = model.predict_val_distribution(X[300:305], n_samples=50)

    print(f"  ✓ Samples shape: {samples.shape}")

    # Check shape
    expected_shape = (50, 5, 11)
    assert samples.shape == expected_shape, \
        f"Samples shape incorrect: expected {expected_shape}, got {samples.shape}"

    # Check constraints
    assert np.all(samples >= 0), \
        "Some samples are negative (yield constraint violated)"

    print("  ✓ Sample shape correct")
    print("  ✓ Yield constraints applied")


def test_gpr_specific_methods():
    """Test GPR-specific inspection methods."""
    print("\nTesting GPR-specific methods...")

    df = pd.read_parquet("data/fred_prorcessed_daily.parquet")
    DGS_COLUMNS = [x for x in df.columns if "DGS" in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15
    )
    df_processed, X, y = preprocessor.preprocess_pipeline(df_DGS)

    # Train model
    model = VARGaussianProcessModel(max_training_samples=300)
    model.train_historical(X[:300], y[:300], y[:300])

    # Test lengthscales
    lengthscales = model.get_optimized_lengthscales()
    if lengthscales is not None:
        assert lengthscales.shape[0] == 11, \
            "Should have lengthscales for 11 outputs"
        print(f"  ✓ Lengthscales shape: {lengthscales.shape}")
    else:
        print("  ⚠ Lengthscales not available")

    # Test noise levels
    noise_levels = model.get_noise_levels()
    assert noise_levels.shape == (11,), \
        "Should have noise levels for 11 outputs"
    assert np.all(noise_levels >= 0), \
        "Noise levels should be non-negative"
    print(f"  ✓ Noise levels shape: {noise_levels.shape}")

    # Test log marginal likelihood
    lml = model.get_log_marginal_likelihood()
    assert isinstance(lml, (int, float)), \
        "LML should be a scalar"
    print(f"  ✓ Log Marginal Likelihood: {lml:.2f}")


def test_compare_with_kernelridge():
    """Compare GPR with KernelRidge on same dataset."""
    print("\nComparing GPR with KernelRidge...")

    df = pd.read_parquet("data/fred_prorcessed_daily.parquet")
    DGS_COLUMNS = [x for x in df.columns if "DGS" in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15
    )
    df_processed, X, y = preprocessor.preprocess_pipeline(df_DGS)

    # Use small dataset for fair comparison
    X_train = X[:300]
    y_train = y[:300]
    X_test = X[300:310]
    y_test = y[300:310]

    # Train both models
    kr_model = VARKernelRidgeModel(forecast_horizon=1)
    gp_model = VARGaussianProcessModel(forecast_horizon=1, max_training_samples=300)

    print("  Training KernelRidge...")
    kr_model.train_historical(X_train, y_train, y_train)

    print("  Training GPR...")
    gp_model.train_historical(X_train, y_train, y_train)

    # Compare predictions
    kr_pred = kr_model.predict_val(X_test)
    gp_pred = gp_model.predict_val(X_test)

    # Calculate RMSE
    kr_rmse = np.sqrt(np.mean((y_test - kr_pred) ** 2))
    gp_rmse = np.sqrt(np.mean((y_test - gp_pred) ** 2))

    print(f"  ✓ KernelRidge RMSE: {kr_rmse:.4f}")
    print(f"  ✓ GPR RMSE: {gp_rmse:.4f}")

    # Predictions should be reasonably correlated
    correlation = np.corrcoef(kr_pred.flatten(), gp_pred.flatten())[0, 1]
    print(f"  ✓ Prediction correlation: {correlation:.4f}")

    assert correlation > 0.8, \
        f"Predictions should be correlated (got {correlation:.4f})"


def test_training_scores_structure():
    """Test training scores include GPR-specific metrics."""
    print("\nTesting training scores structure...")

    df = pd.read_parquet("data/fred_prorcessed_daily.parquet")
    DGS_COLUMNS = [x for x in df.columns if "DGS" in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15
    )
    df_processed, X, y = preprocessor.preprocess_pipeline(df_DGS)

    # Train model
    model = VARGaussianProcessModel(max_training_samples=300)
    scores = model.train_historical(X[:300], y[:300], y[:300])

    # Check standard metrics
    assert 'mse_per_output' in scores
    assert 'rmse_per_output' in scores
    assert 'mae_per_output' in scores
    assert 'r2_per_output' in scores
    assert 'overall_mse' in scores
    assert 'overall_rmse' in scores

    # Check GPR-specific metric
    assert 'log_marginal_likelihood' in scores, \
        "Should include log_marginal_likelihood"

    print("  ✓ All standard metrics present")
    print("  ✓ GPR-specific metrics present")
    print(f"  ✓ Overall RMSE: {scores['overall_rmse']:.4f}")


def test_recursive_forecasting_consistency():
    """Test that recursive forecasting works with GPR."""
    print("\nTesting recursive forecasting consistency...")

    df = pd.read_parquet("data/fred_prorcessed_daily.parquet")
    DGS_COLUMNS = [x for x in df.columns if "DGS" in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15
    )
    df_processed, X, y = preprocessor.preprocess_pipeline(df_DGS)

    # Train model
    model = VARGaussianProcessModel(forecast_horizon=3, max_training_samples=300)
    model.train_historical(X[:300], y[:300], y[:300])

    # Test deterministic forecasting
    initial_lags = X[300]

    pred1 = model._forecast_recursive(initial_lags.copy(), steps=3)
    pred2 = model._forecast_recursive(initial_lags.copy(), steps=3)

    assert np.allclose(pred1, pred2), \
        "Recursive forecasting should be deterministic"

    print("  ✓ Recursive forecasting is deterministic")
    print(f"  ✓ Forecast shape: {pred1.shape}")


def test_batch_predictions():
    """Test batch prediction functionality."""
    print("\nTesting batch predictions...")

    df = pd.read_parquet("data/fred_prorcessed_daily.parquet")
    DGS_COLUMNS = [x for x in df.columns if "DGS" in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15
    )
    df_processed, X, y = preprocessor.preprocess_pipeline(df_DGS)

    # Train model
    model = VARGaussianProcessModel(max_training_samples=300)
    model.train_historical(X[:300], y[:300], y[:300])

    # Test batch predictions
    batch_preds = model.predict_autoregressive_batch(X[300:305], steps=5)

    expected_shape = (5, 5, 11)
    assert batch_preds.shape == expected_shape, \
        f"Batch predictions shape incorrect: expected {expected_shape}, got {batch_preds.shape}"

    print(f"  ✓ Batch predictions shape: {batch_preds.shape}")


def test_model_summary():
    """Test model summary includes GPR-specific info."""
    print("\nTesting model summary...")

    df = pd.read_parquet("data/fred_prorcessed_daily.parquet")
    DGS_COLUMNS = [x for x in df.columns if "DGS" in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15
    )
    df_processed, X, y = preprocessor.preprocess_pipeline(df_DGS)

    # Test untrained model
    model = VARGaussianProcessModel()
    summary_untrained = model.get_model_summary()
    assert summary_untrained['status'] == 'not_trained'
    print("  ✓ Untrained model summary correct")

    # Train and test
    model.train_historical(X[:300], y[:300], y[:300])
    summary = model.get_model_summary()

    assert summary['model_type'] == 'VARGaussianProcessModel'
    assert 'use_independent_gps' in summary
    assert 'use_recursive_sampling' in summary
    assert 'n_restarts_optimizer' in summary
    assert 'best_kernel_name' in summary
    assert 'training_samples' in summary

    print("  ✓ Trained model summary complete")
    print(f"  ✓ Best kernel: {summary['best_kernel_name']}")
    print(f"  ✓ Training samples: {summary['training_samples']}")


if __name__ == "__main__":
    print("=" * 70)
    print("VARGaussianProcessModel Test Suite")
    print("=" * 70)

    try:
        test_multioutput_gpr_integration()
        test_predict_with_uncertainty()
        test_sample_y_functionality()
        test_gpr_specific_methods()
        test_compare_with_kernelridge()
        test_training_scores_structure()
        test_recursive_forecasting_consistency()
        test_batch_predictions()
        test_model_summary()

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
