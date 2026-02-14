"""
Vector Autoregressive (VAR) KernelRidge Model for yield curve forecasting.

Implements multi-output recursive forecasting where each prediction is an
11-dimensional yield curve vector using lagged yield curve features.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
import logging
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.gaussian_process.kernels import (
    WhiteKernel, ConstantKernel, RBF, RationalQuadratic, ExpSineSquared, DotProduct
)
import warnings

from base_ensemble_model import BaseEnsembleModel

logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')


class VARKernelRidgeModel(BaseEnsembleModel):
    """
    Vector Autoregressive model using KernelRidge for multi-output prediction.

    Predicts entire yield curves (11-dimensional vectors) using recursive
    forecasting with lagged yield curve features.
    """

    def __init__(
        self,
        forecast_horizon: int = 1,
        n_lags: int = 15,
        n_outputs: int = 11,
        # training_metric: str = 'mse',
        random_state: int = 42,
        n_jobs: int = -1
    ):
        """
        Initialize VAR KernelRidge Model.

        Args:
            forecast_horizon: Number of steps to forecast ahead (r)
            n_lags: Number of lagged time periods (p)
            n_outputs: Number of output dimensions (11 yield curve points)
            random_state: Random state for reproducibility
            n_jobs: Number of parallel jobs
        """
        super().__init__(random_state=random_state, n_jobs=n_jobs)

        self.forecast_horizon = forecast_horizon
        self.n_lags = n_lags
        self.n_outputs = n_outputs
        # self.training_metric = training_metric
        self.total_features = n_lags * n_outputs

        # Model components
        self.best_model = None
        self.best_params = None
        self.training_scores = {}
        self.horizon_std_per_output = None
        self.best_kernel_name = None

        # Kernel configurations
        self.kernel_configs = None

        # Grid search parameters
        self.param_grid = {
            'alpha': [0.001, 0.01, 0.1, 1.0, 10.0],
            'gamma': [0.001, 0.01, 0.1, 1.0, 10.0]
        }

        # Training data storage
        self.X_train = None
        self.y_train = None
        self.y_train_noise = None

        self.create_kernel_configuration()

    def create_kernel_configuration(self) -> List:
        """
        Create list of available kernels for VAR modeling.

        Returns:
            List of kernel configurations
        """
        kernel_test = (ConstantKernel(1.0, (1e-3, 1e3)) *
                       RBF(length_scale=1.5, length_scale_bounds=(1e-7, 1e7)) +
                       WhiteKernel(noise_level=1e-5))

        kernel_test2 = (ConstantKernel(1.0, (1e-3, 1e3)) *
                        RationalQuadratic(length_scale=1.0, alpha=0.1,
                                          length_scale_bounds=(1e-5, 1e5),
                                          alpha_bounds=(1e-5, 1e5)) +
                        WhiteKernel(noise_level=1e-5))

        kernel_test3 = (ConstantKernel(1.0, (1e-3, 1e3)) *
                        DotProduct() +
                        RationalQuadratic(length_scale=1.0, alpha=0.1,
                                          length_scale_bounds=(1e-5, 1e5),
                                          alpha_bounds=(1e-5, 1e5)) +
                        WhiteKernel(noise_level=1e-5))

        kernel_test4 = (ConstantKernel(1.0, (1e-3, 1e3)) *
                        DotProduct() +
                        ExpSineSquared(length_scale=2, periodicity=20.0,
                                       length_scale_bounds=(0.01, 10),
                                       periodicity_bounds=(1e-2, 1e2)) +
                        WhiteKernel(noise_level=1e-5))

        kernel_test5 = (ConstantKernel(1.0, (1e-3, 1e3)) *
                        ExpSineSquared(length_scale=2, periodicity=20.0,
                                       length_scale_bounds=(0.01, 10),
                                       periodicity_bounds=(1e-2, 1e2)) +
                        WhiteKernel(noise_level=1e-5))

        kernels = [
            {'kernel': kernel_test},
            {'kernel': kernel_test2},
            {'kernel': kernel_test3},
            {'kernel': kernel_test4},
            {'kernel': kernel_test5},
        ]

        self.kernel_configs = kernels
        logger.info(f"Created {len(kernels)} kernel configurations for VAR model")
        return kernels

    def train_historical(
        self,
        x: np.ndarray,
        y: np.ndarray,
        y_noise: np.ndarray
    ) -> Dict[str, Any]:
        """
        Train VAR model on historical data with multi-output support.

        Args:
            x: Features, shape (n_samples, n_lags × n_outputs) = (n, 165)
            y: Target yield curves, shape (n_samples, n_outputs) = (n, 11)
            y_noise: Unsmoothed actuals, shape (n_samples, n_outputs) = (n, 11)

        Returns:
            Dictionary with training metrics per output and overall
        """
        # Store training data
        self.X_train = x.copy()
        self.y_train = y.copy()
        self.y_train_noise = y_noise.copy()

        # Setup cross-validation
        tscv = TimeSeriesSplit(n_splits=3)

        best_score = float('inf')
        best_model = None
        best_params = None

        # Try different kernel configurations
        for kernel_config in self.kernel_configs:
            logger.debug(f"Training VAR with kernel: {kernel_config}")

            try:
                # Create kernel ridge model (supports multi-output natively)
                model = KernelRidge(**kernel_config)

                # Grid search with time series CV
                grid_search = GridSearchCV(
                    model,
                    self.param_grid,
                    cv=tscv,
                    scoring='neg_mean_squared_error',
                    n_jobs=self.n_jobs,
                    verbose=0
                )

                # Fit grid search (multi-output handled automatically)
                grid_search.fit(x, y)

                # Check if this is the best model
                if -grid_search.best_score_ < best_score:
                    best_score = -grid_search.best_score_
                    best_model = grid_search.best_estimator_
                    best_params = {
                        'kernel_config': kernel_config,
                        **grid_search.best_params_
                    }

            except Exception as e:
                logger.warning(f"Failed to train kernel {kernel_config}: {str(e)}")
                continue

        if best_model is None:
            raise ValueError("All kernel configurations failed during training")

        self.best_model = best_model
        self.best_kernel_name = best_params['kernel_config']['kernel'].__class__.__name__
        self.best_params = best_params

        # Calculate per-output horizon residuals
        self.horizon_std_per_output = self._calculate_horizon_residuals(
            x, y_noise
        )

        # Calculate training metrics per output
        train_pred = self.best_model.predict(x)  # Shape: (n_samples, 11)

        mse_per_output = np.zeros(self.n_outputs)
        rmse_per_output = np.zeros(self.n_outputs)
        mae_per_output = np.zeros(self.n_outputs)
        r2_per_output = np.zeros(self.n_outputs)

        for i in range(self.n_outputs):
            mse_per_output[i] = mean_squared_error(y[:, i], train_pred[:, i])
            rmse_per_output[i] = np.sqrt(mse_per_output[i])
            mae_per_output[i] = mean_absolute_error(y[:, i], train_pred[:, i])
            r2_per_output[i] = r2_score(y[:, i], train_pred[:, i])

        self.training_scores = {
            'mse_per_output': mse_per_output,
            'rmse_per_output': rmse_per_output,
            'mae_per_output': mae_per_output,
            'r2_per_output': r2_per_output,
            'overall_mse': np.mean(mse_per_output),
            'overall_rmse': np.mean(rmse_per_output),
            'overall_mae': np.mean(mae_per_output),
            'overall_r2': np.mean(r2_per_output),
            'horizon_std_per_output': self.horizon_std_per_output,
            'best_score': best_score
        }

        self.is_trained = True

        logger.info(f"VAR training completed. Overall RMSE: {self.training_scores['overall_rmse']:.4f}")

        return self.training_scores

    def predict_val(self, x: np.ndarray) -> np.ndarray:
        """
        Make point predictions using recursive forecasting.

        Args:
            x: Features, shape (n_samples, n_lags × n_outputs) = (n, 165)

        Returns:
            Predictions at forecast horizon, shape (n_samples, n_outputs) = (n, 11)
        """
        self._validate_trained()

        # Get predictions for each row
        predictions = []
        for idx in range(len(x)):
            initial_lags = x[idx]
            pred_sequence = self._forecast_recursive(initial_lags, self.forecast_horizon)
            predictions.append(pred_sequence[-1])  # Take final prediction at horizon

        predictions = np.array(predictions)  # Shape: (n_samples, 11)

        return predictions

    def predict_val_distribution(
        self,
        x: np.ndarray,
        y: Optional[np.ndarray] = None,
        n_samples: int = 1000
    ) -> np.ndarray:
        """
        Generate prediction distribution samples using per-output residuals.

        Args:
            x: Features, shape (n_samples, 165)
            y: Target (unused, for compatibility)
            n_samples: Number of samples to generate

        Returns:
            Samples, shape (n_samples, n_predictions, n_outputs) = (1000, n, 11)
        """
        self._validate_trained()

        # Get point predictions
        point_predictions = self.predict_val(x)  # Shape: (n_predictions, 11)

        # Generate samples for each prediction
        samples = []
        for pred_vector in point_predictions:
            # Sample for each output dimension independently
            sample_matrix = np.zeros((n_samples, self.n_outputs))

            for i in range(self.n_outputs):
                sample_matrix[:, i] = np.random.normal(
                    loc=pred_vector[i],
                    scale=self.horizon_std_per_output[i],
                    size=n_samples
                )

            samples.append(sample_matrix)

        samples = np.array(samples)  # Shape: (n_predictions, n_samples, 11)
        samples = np.transpose(samples, (1, 0, 2))  # Shape: (n_samples, n_predictions, 11)

        # Apply yield constraints (non-negative)
        samples = np.maximum(samples, 0.001)

        return samples

    def _forecast_recursive(
        self,
        initial_lags: np.ndarray,
        steps: int
    ) -> np.ndarray:
        """
        Recursively forecast r steps ahead for VAR model.

        Args:
            initial_lags: Stacked lag features, shape (n_lags × n_outputs,) = (165,)
            steps: Number of steps to forecast (r)

        Returns:
            Predictions, shape (steps, n_outputs) = (steps, 11)
        """
        predictions = []
        current_lags = initial_lags.copy()

        for step in range(steps):
            # Make prediction using current lag features
            pred = self.best_model.predict(current_lags.reshape(1, -1))[0]
            # pred shape: (11,)

            predictions.append(pred)

            # Update lag vector for next prediction
            current_lags = self._create_future_features(current_lags, pred)

        return np.array(predictions)  # Shape: (steps, 11)

    def _create_future_features(
        self,
        current_lags: np.ndarray,
        new_prediction: np.ndarray
    ) -> np.ndarray:
        """
        Update stacked lag features for VAR model.

        Critical: Correctly partition vector lags when updating.

        Current structure: [lag_1, lag_2, ..., lag_15] where each lag is 11-dim
        Positions: [0-10, 11-21, 22-32, ..., 154-164]

        After update: [new_pred, lag_1, lag_2, ..., lag_14]
        New positions: [0-10, 11-21, 22-32, ..., 143-153]

        Args:
            current_lags: Shape (n_lags × n_outputs,) = (165,)
            new_prediction: Shape (n_outputs,) = (11,)

        Returns:
            Updated lags, shape (165,)
        """
        new_lags = np.zeros_like(current_lags)

        # Add new prediction as first lag (positions 0-10)
        new_lags[:self.n_outputs] = new_prediction

        # Shift existing lags (keep first n_lags-1 lags, drop oldest)
        # Copy positions [0-10, 11-21, ..., 143-153] from current
        # to positions [11-21, 22-32, ..., 154-164] in new
        new_lags[self.n_outputs:] = current_lags[:(self.n_lags - 1) * self.n_outputs]

        return new_lags

    def _calculate_horizon_residuals(
        self,
        X_train: np.ndarray,
        y_train_noise: np.ndarray
    ) -> np.ndarray:
        """
        Calculate per-output residuals at forecast horizon for distribution modeling.

        Args:
            X_train: Training features, shape (n_samples, 165)
            y_train_noise: Unsmoothed actuals, shape (n_samples, 11)

        Returns:
            Horizon standard deviations per output, shape (11,)
        """
        if len(y_train_noise) < self.forecast_horizon + 1:
            logger.warning("Insufficient data for horizon validation, using training std")
            return y_train_noise.std(axis=0)

        # Create horizon-shifted targets
        y_horizon = y_train_noise[self.forecast_horizon:]
        X_horizon = X_train[:-self.forecast_horizon]

        if len(y_horizon) == 0:
            logger.warning("No valid horizon data, using training std")
            return y_train_noise.std(axis=0)

        # Make recursive predictions for horizon validation
        horizon_predictions = []
        for idx in range(len(X_horizon)):
            pred_sequence = self._forecast_recursive(X_horizon[idx], self.forecast_horizon)
            horizon_predictions.append(pred_sequence[-1])

        horizon_predictions = np.array(horizon_predictions)  # Shape: (n-r, 11)

        # Calculate per-output residuals
        residuals = np.abs(horizon_predictions - y_horizon)  # Shape: (n-r, 11)
        horizon_std = np.mean(residuals, axis=0)  # Shape: (11,)

        logger.debug(f"Calculated per-output std: mean={horizon_std.mean():.4f}, "
                     f"min={horizon_std.min():.4f}, max={horizon_std.max():.4f}")

        return horizon_std

    def predict_autoregressive_batch(
        self,
        X: np.ndarray,
        steps: int
    ) -> np.ndarray:
        """
        Generate full prediction sequences for multiple steps ahead.

        Args:
            X: Features, shape (n_samples, 165)
            steps: Number of forecast steps

        Returns:
            Predictions, shape (n_samples, steps, 11)
        """
        self._validate_trained()

        predictions = []
        for idx in range(len(X)):
            pred_sequence = self._forecast_recursive(X[idx], steps)
            predictions.append(pred_sequence)

        predictions = np.array(predictions)  # Shape: (n_samples, steps, 11)
        return predictions

    def get_model_summary(self) -> Dict[str, Any]:
        """
        Get summary of trained VAR model performance and parameters.

        Returns:
            Dictionary with model summary information
        """
        if not self.is_trained:
            return {"status": "not_trained"}

        return {
            "model_type": "VARKernelRidgeModel",
            "forecast_horizon": self.forecast_horizon,
            "n_lags": self.n_lags,
            "n_outputs": self.n_outputs,
            "total_features": self.total_features,
            "best_params": self.best_params,
            "training_scores": self.training_scores,
            "is_trained": self.is_trained
        }

    def get_feature_importance_proxy(self, X: np.ndarray) -> np.ndarray:
        """
        Get feature importance proxy for VAR model.

        Args:
            X: Feature array, shape (n_samples, 165)

        Returns:
            Feature importance scores, shape (165,)
        """
        if not self.is_trained:
            logger.warning("Model not trained, returning uniform importance")
            return np.ones(self.total_features) / self.total_features

        # For kernel methods, use dual coefficients as proxy
        if hasattr(self.best_model, 'dual_coef_'):
            # dual_coef_ shape: (n_samples, n_outputs) for multi-output
            importance = np.abs(self.best_model.dual_coef_).mean()
            importance_scores = np.full(self.total_features, importance)
        else:
            # Fallback to uniform importance
            importance_scores = np.ones(self.total_features) / self.total_features

        return importance_scores

    def get_lag_from_stacked(
        self,
        stacked_lags: np.ndarray,
        lag_index: int
    ) -> np.ndarray:
        """
        Extract specific lag vector from stacked features.

        Utility method for debugging and analysis.

        Args:
            stacked_lags: Stacked lag features, shape (165,)
            lag_index: Which lag to extract (0-indexed, 0 is most recent)

        Returns:
            Lag vector, shape (11,)
        """
        start = lag_index * self.n_outputs
        end = start + self.n_outputs
        return stacked_lags[start:end]


if __name__ == "__main__":
    """Example usage of VARKernelRidgeModel."""
    import logging
    from var_data_preprocessor import VARDataPreprocessor

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    # Load and preprocess data
    logger.info("Loading and preprocessing data...")
    df = pd.read_parquet("data/fred_prorcessed_daily.parquet")
    DGS_COLUMNS = [x for x in df.columns if "DGS" in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    # Preprocess
    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15,
        rounding_digits=3
    )
    df_processed, X, y = preprocessor.preprocess_pipeline(df_DGS)

    logger.info(f"Preprocessed data: X shape {X.shape}, y shape {y.shape}")

    # Split data
    train_size = 1000
    test_size = 100

    X_train = X[:train_size]
    y_train = y[:train_size]
    X_test = X[train_size:train_size + test_size]
    y_test = y[train_size:train_size + test_size]

    logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    # Create and train model
    logger.info("Training VAR KernelRidge model...")
    var_model = VARKernelRidgeModel(
        forecast_horizon=1,
        n_lags=15,
        n_outputs=11,
        n_jobs=-1
    )

    training_scores = var_model.train_historical(X_train, y_train, y_train)

    logger.info("Training completed!")
    logger.info(f"Overall RMSE: {training_scores['overall_rmse']:.4f}")
    logger.info(f"Overall MAE: {training_scores['overall_mae']:.4f}")
    logger.info(f"Per-output RMSE: {training_scores['rmse_per_output']}")

    # Make predictions
    logger.info("Making predictions...")
    predictions = var_model.predict_val(X_test)

    logger.info(f"Predictions shape: {predictions.shape}")

    # Calculate test metrics
    test_rmse_per_output = np.zeros(11)
    for i in range(11):
        test_rmse_per_output[i] = np.sqrt(
            mean_squared_error(y_test[:, i], predictions[:, i])
        )

    logger.info(f"Test RMSE per output: {test_rmse_per_output}")
    logger.info(f"Test overall RMSE: {test_rmse_per_output.mean():.4f}")

    # Generate distribution samples
    logger.info("Generating distribution samples...")
    samples = var_model.predict_val_distribution(X_test[:5], n_samples=100)
    logger.info(f"Distribution samples shape: {samples.shape}")

    # Test batch predictions
    logger.info("Testing batch predictions...")
    batch_preds = var_model.predict_autoregressive_batch(X_test[:5], steps=3)
    logger.info(f"Batch predictions shape: {batch_preds.shape}")

    # Model summary
    summary = var_model.get_model_summary()
    logger.info(f"Model type: {summary['model_type']}")
    logger.info(f"Forecast horizon: {summary['forecast_horizon']}")
    logger.info(f"Total features: {summary['total_features']}")

    logger.info("✅ Example completed successfully!")
