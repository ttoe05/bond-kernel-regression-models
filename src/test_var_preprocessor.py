"""
Test suite for VARDataPreprocessor.

Validates preprocessing pipeline against existing processed data.
"""

import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from var_data_preprocessor import VARDataPreprocessor


def test_full_pipeline():
    """Test complete preprocessing pipeline matches existing processed data."""
    print("Testing full preprocessing pipeline...")

    # Load existing processed data for comparison
    df_existing = pd.read_parquet('data/DGS_Sample_delete_later.parquet')

    # Load raw data
    df = pd.read_parquet('data/fred_prorcessed_daily.parquet')
    DGS_COLUMNS = [x for x in df.columns if 'DGS' in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    # Create preprocessor
    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15,
        rounding_digits=3
    )

    # Run preprocessing
    df_processed, X, y = preprocessor.preprocess_pipeline(df_DGS)

    # Validate shapes
    assert df_processed.shape == df_existing.shape, \
        f"DataFrame shape mismatch: {df_processed.shape} vs {df_existing.shape}"
    assert X.shape == (8540, 165), f"X shape mismatch: {X.shape}"
    assert y.shape == (8540, 11), f"y shape mismatch: {y.shape}"

    print("✓ Shapes match")

    # Validate DGS_EWM_curve column
    for idx in [0, 100, 1000]:
        assert np.allclose(
            df_processed['DGS_EWM_curve'].iloc[idx],
            df_existing['DGS_EWM_curve'].iloc[idx]
        ), f"DGS_EWM_curve mismatch at index {idx}"

    print("✓ DGS_EWM_curve values match")

    # Validate lag columns
    for lag_col in [f'lag_{i+1}' for i in range(15)]:
        for idx in [0, 100, 1000]:
            assert np.allclose(
                df_processed[lag_col].iloc[idx],
                df_existing[lag_col].iloc[idx]
            ), f"{lag_col} mismatch at index {idx}"

    print("✓ Lag features match")

    # Validate stacked features
    feature_columns = [f'lag_{i+1}' for i in range(15)]
    X_manual = np.hstack([np.stack(df_processed[col].values) for col in feature_columns])
    assert np.allclose(X, X_manual), "Stacked features mismatch"

    print("✓ Stacked features match")

    # Validate target vectors
    y_manual = np.stack(df_processed['DGS_EWM_curve'].values)
    assert np.allclose(y, y_manual), "Target vectors mismatch"

    print("✓ Target vectors match")

    print("\n✅ Full pipeline test passed!")


def test_individual_methods():
    """Test individual preprocessing methods."""
    print("\nTesting individual methods...")

    # Load raw data
    df = pd.read_parquet('data/fred_prorcessed_daily.parquet')
    DGS_COLUMNS = [x for x in df.columns if 'DGS' in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15,
        rounding_digits=3
    )

    # Test EWM
    df_ewm = preprocessor.apply_ewm(df_DGS)
    assert f'DGS1MO_7' in df_ewm.columns, "EWM columns not created"
    assert len([c for c in df_ewm.columns if '_7' in c]) == len(DGS_COLUMNS), \
        "Not all EWM columns created"
    print("✓ apply_ewm works")

    # Test rounding
    df_rounded = preprocessor.round_ewm_columns(df_ewm)
    assert df_rounded['DGS1MO_7'].iloc[0] == round(df_ewm['DGS1MO_7'].iloc[0], 3), \
        "Rounding not applied correctly"
    print("✓ round_ewm_columns works")

    # Test vector column creation
    df_vector = preprocessor.create_vector_column(df_rounded)
    assert 'DGS_EWM_curve' in df_vector.columns, "Vector column not created"
    assert isinstance(df_vector['DGS_EWM_curve'].iloc[0], np.ndarray), \
        "Vector column not numpy array"
    assert len(df_vector['DGS_EWM_curve'].iloc[0]) == len(DGS_COLUMNS), \
        "Vector length incorrect"
    print("✓ create_vector_column works")

    # Test lag creation
    df_lagged = preprocessor.create_lag_features(df_vector)
    assert 'lag_1' in df_lagged.columns, "Lag columns not created"
    assert 'lag_15' in df_lagged.columns, "Not all lag columns created"
    # Verify lag_1 is previous timestep
    assert np.allclose(
        df_lagged['lag_1'].iloc[1],
        df_lagged['DGS_EWM_curve'].iloc[0]
    ), "Lag_1 not correctly shifted"
    print("✓ create_lag_features works")

    # Test NaN dropping
    df_clean = preprocessor.drop_na_rows(df_lagged)
    assert len(df_clean) == len(df_lagged) - 15, "NaN rows not dropped correctly"
    print("✓ drop_na_rows works")

    # Test stacking
    X_stacked = preprocessor.stack_lag_features(df_clean)
    assert X_stacked.shape == (len(df_clean), 15 * len(DGS_COLUMNS)), \
        f"Stacked shape incorrect: {X_stacked.shape}"
    assert X_stacked.ndim == 2, "Stacked array not 2D"
    print("✓ stack_lag_features works")

    # Test target extraction
    y_extracted = preprocessor.extract_target_vectors(df_clean)
    assert y_extracted.shape == (len(df_clean), len(DGS_COLUMNS)), \
        f"Target shape incorrect: {y_extracted.shape}"
    assert y_extracted.ndim == 2, "Target array not 2D"
    print("✓ extract_target_vectors works")

    print("\n✅ Individual methods test passed!")


def test_sklearn_compatibility():
    """Test that output works with sklearn models."""
    print("\nTesting sklearn compatibility...")

    from sklearn.kernel_ridge import KernelRidge
    from sklearn.gaussian_process import GaussianProcessRegressor

    # Load and preprocess data
    df = pd.read_parquet('data/fred_prorcessed_daily.parquet')
    DGS_COLUMNS = [x for x in df.columns if 'DGS' in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15,
        rounding_digits=3
    )

    df_processed, X, y = preprocessor.preprocess_pipeline(df_DGS)

    # Split data
    X_train = X[:100]
    y_train = y[:100]
    X_test = X[100:110]
    y_test = y[100:110]

    # Test KernelRidge
    kr_model = KernelRidge(kernel='rbf', alpha=1.0)
    kr_model.fit(X_train, y_train)
    kr_pred = kr_model.predict(X_test)
    assert kr_pred.shape == y_test.shape, "KernelRidge prediction shape mismatch"
    print("✓ KernelRidge works")

    # Test GaussianProcessRegressor (single output for speed)
    gpr_model = GaussianProcessRegressor()
    gpr_model.fit(X_train, y_train[:, 0])  # Train on first output only
    gpr_pred = gpr_model.predict(X_test)
    assert gpr_pred.shape == (len(X_test),), "GPR prediction shape mismatch"
    print("✓ GaussianProcessRegressor works")

    print("\n✅ Sklearn compatibility test passed!")


def test_shifted_targets():
    """Test shifted target creation."""
    print("\nTesting shifted targets...")

    df = pd.read_parquet('data/fred_prorcessed_daily.parquet')
    DGS_COLUMNS = [x for x in df.columns if 'DGS' in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15,
        rounding_digits=3
    )

    df_processed, X, y = preprocessor.preprocess_pipeline(
        df_DGS,
        include_shifted_targets=True,
        shift_periods=1
    )

    # Verify shifted column exists
    assert 'DGS_future' in df_processed.columns, "Shifted target column not created"

    # Verify shift is correct (compare non-NaN values)
    # DGS_future at t should equal DGS_EWM_curve at t+1
    # Check a few samples (skip last row which will be NaN)
    for idx in [0, 100, 1000]:
        future_val = df_processed['DGS_future'].iloc[idx]
        next_val = df_processed['DGS_EWM_curve'].iloc[idx + 1]
        assert isinstance(future_val, np.ndarray), "DGS_future not an array"
        assert np.allclose(future_val, next_val), \
            f"Shifted target mismatch at index {idx}"

    print("✓ Shifted targets created correctly")
    print("\n✅ Shifted targets test passed!")


def test_utility_methods():
    """Test utility methods."""
    print("\nTesting utility methods...")

    DGS_COLUMNS = ['DGS1MO', 'DGS3MO', 'DGS6MO', 'DGS1', 'DGS2',
                   'DGS3', 'DGS5', 'DGS7', 'DGS10', 'DGS20', 'DGS30']

    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15,
        rounding_digits=3
    )

    # Test feature names
    feature_names = preprocessor.get_feature_names()
    assert feature_names == [f'lag_{i+1}' for i in range(15)], \
        "Feature names incorrect"
    print("✓ get_feature_names works")

    # Test EWM column names
    ewm_names = preprocessor.get_ewm_column_names()
    assert ewm_names == [f'{col}_7' for col in DGS_COLUMNS], \
        "EWM column names incorrect"
    print("✓ get_ewm_column_names works")

    # Test n_features
    n_features = preprocessor.get_n_features()
    assert n_features == 15 * 11, f"n_features incorrect: {n_features}"
    print("✓ get_n_features works")

    # Test n_output_dimensions
    n_outputs = preprocessor.get_n_output_dimensions()
    assert n_outputs == 11, f"n_output_dimensions incorrect: {n_outputs}"
    print("✓ get_n_output_dimensions works")

    print("\n✅ Utility methods test passed!")


if __name__ == "__main__":
    print("=" * 60)
    print("VARDataPreprocessor Test Suite")
    print("=" * 60)

    try:
        test_full_pipeline()
        test_individual_methods()
        test_sklearn_compatibility()
        test_shifted_targets()
        test_utility_methods()

        print("\n" + "=" * 60)
        print("🎉 ALL TESTS PASSED! 🎉")
        print("=" * 60)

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
