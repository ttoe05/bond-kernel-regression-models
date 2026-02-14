"""
Example script demonstrating VAR model integration with walk-forward validation.

This script shows how to use the refactored WalkForwardValidator with VAR models
for multi-output yield curve forecasting.
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path

from data_loader import DataLoader
from var_data_preprocessor import VARDataPreprocessor
from var_gaussian_process_model import VARGaussianProcessModel
from var_kernel_ridge_model import VARKernelRidgeModel
from walk_forward import WalkForwardValidator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def example_var_gpr_walk_forward():
    """
    Example: VAR Gaussian Process Regression walk-forward validation.
    """
    logger.info("=" * 80)
    logger.info("VAR Gaussian Process Regression Walk-Forward Validation Example")
    logger.info("=" * 80)

    # Define DGS columns (11 yield curve points)
    DGS_COLUMNS = [
        'DGS1MO', 'DGS3MO', 'DGS6MO', 'DGS1', 'DGS2',
        'DGS3', 'DGS5', 'DGS7', 'DGS10', 'DGS20', 'DGS30'
    ]

    # Load data
    data_path = "data/fred_processed_daily.parquet"
    logger.info(f"Loading data from {data_path}")
    data_loader = DataLoader(data_path)
    data_loader.load_data(x=DGS_COLUMNS, y=DGS_COLUMNS, adj_close=False)

    # Create VAR preprocessor
    logger.info("Creating VAR preprocessor")
    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15,
        rounding_digits=3
    )

    # Create VAR Gaussian Process model
    logger.info("Creating VAR Gaussian Process model")
    var_gpr_model = VARGaussianProcessModel(
        forecast_horizon=1,
        n_lags=15,
        n_outputs=11,
        use_independent_gps=True,
        use_recursive_sampling=True,
        n_restarts_optimizer=2,
        normalize_y=True,
        max_training_samples=500,  # Limit for computational efficiency
        random_state=42,
        n_jobs=-1
    )

    # Create walk-forward validator
    logger.info("Creating walk-forward validator")
    validator = WalkForwardValidator(
        model=var_gpr_model,
        data_loader=data_loader,
        ticker="DGS_YIELD_CURVE",
        dgs_columns=DGS_COLUMNS,
        preprocessor=preprocessor,
        forecast_horizon=1,
        persist_samples=True,
        window_size=500,
        min_window_size=200,
        model_retrain_interval=20,
        use_scaling=False,
        window_type='sliding',
        model_type='var'
    )

    # Run validation
    logger.info("Running VAR walk-forward validation")
    validator.run_walk_forward_validation(dgs_columns=DGS_COLUMNS)

    # Export results
    output_dir = "results/var_gpr_validation"
    logger.info(f"Exporting results to {output_dir}")
    validator.export_results(output_dir)

    logger.info("VAR GPR walk-forward validation completed!")


def example_var_kernel_ridge_walk_forward():
    """
    Example: VAR Kernel Ridge walk-forward validation.
    """
    logger.info("=" * 80)
    logger.info("VAR Kernel Ridge Walk-Forward Validation Example")
    logger.info("=" * 80)

    # Define DGS columns (11 yield curve points)
    DGS_COLUMNS = [
        'DGS1MO', 'DGS3MO', 'DGS6MO', 'DGS1', 'DGS2',
        'DGS3', 'DGS5', 'DGS7', 'DGS10', 'DGS20', 'DGS30'
    ]

    # Load data
    data_path = "data/fred_processed_daily.parquet"
    logger.info(f"Loading data from {data_path}")
    data_loader = DataLoader(data_path)
    data_loader.load_data(x=DGS_COLUMNS, y=DGS_COLUMNS, adj_close=False)

    # Create VAR preprocessor
    logger.info("Creating VAR preprocessor")
    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15,
        rounding_digits=3
    )

    # Create VAR Kernel Ridge model
    logger.info("Creating VAR Kernel Ridge model")
    var_kr_model = VARKernelRidgeModel(
        forecast_horizon=1,
        n_lags=15,
        n_outputs=11,
        training_metric='mse',
        random_state=42,
        n_jobs=-1
    )

    # Create walk-forward validator
    logger.info("Creating walk-forward validator")
    validator = WalkForwardValidator(
        model=var_kr_model,
        data_loader=data_loader,
        ticker="DGS_YIELD_CURVE",
        dgs_columns=DGS_COLUMNS,
        preprocessor=preprocessor,
        forecast_horizon=1,
        persist_samples=True,
        window_size=500,
        min_window_size=200,
        model_retrain_interval=20,
        use_scaling=False,
        window_type='sliding',
        model_type='var'
    )

    # Run validation
    logger.info("Running VAR walk-forward validation")
    validator.run_walk_forward_validation(dgs_columns=DGS_COLUMNS)

    # Export results
    output_dir = "results/var_kr_validation"
    logger.info(f"Exporting results to {output_dir}")
    validator.export_results(output_dir)

    logger.info("VAR Kernel Ridge walk-forward validation completed!")


def analyze_var_results(results_dir: str):
    """
    Analyze VAR walk-forward validation results.

    Args:
        results_dir: Directory containing results files
    """
    logger.info("=" * 80)
    logger.info("Analyzing VAR Walk-Forward Validation Results")
    logger.info("=" * 80)

    # Load results
    results_path = Path(results_dir) / "DGS_YIELD_CURVE_var_results.parquet"
    if not results_path.exists():
        logger.error(f"Results file not found: {results_path}")
        return

    results_df = pd.read_parquet(results_path)
    logger.info(f"Loaded {len(results_df)} prediction results")

    # Get list of DGS columns from results
    dgs_columns = [col.replace('error_', '') for col in results_df.columns if col.startswith('error_')]

    # Calculate per-output metrics
    logger.info("\nPer-output error statistics:")
    for col in dgs_columns:
        error_col = f'error_{col}'
        if error_col in results_df.columns:
            mae = results_df[error_col].abs().mean()
            rmse = np.sqrt((results_df[error_col] ** 2).mean())
            logger.info(f"  {col}: MAE={mae:.4f}, RMSE={rmse:.4f}")

    # Overall statistics
    all_errors = results_df[[f'error_{col}' for col in dgs_columns]].values.flatten()
    logger.info(f"\nOverall statistics:")
    logger.info(f"  MAE: {np.abs(all_errors).mean():.4f}")
    logger.info(f"  RMSE: {np.sqrt((all_errors ** 2).mean()):.4f}")
    logger.info(f"  Mean Error: {all_errors.mean():.4f}")
    logger.info(f"  Std Error: {all_errors.std():.4f}")


if __name__ == "__main__":
    # Run VAR Gaussian Process example
    try:
        example_var_gpr_walk_forward()
        analyze_var_results("results/var_gpr_validation")
    except Exception as e:
        logger.error(f"Error in VAR GPR example: {str(e)}", exc_info=True)

    # Run VAR Kernel Ridge example
    try:
        example_var_kernel_ridge_walk_forward()
        analyze_var_results("results/var_kr_validation")
    except Exception as e:
        logger.error(f"Error in VAR Kernel Ridge example: {str(e)}", exc_info=True)
