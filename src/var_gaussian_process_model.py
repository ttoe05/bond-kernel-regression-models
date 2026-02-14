"""
Vector Autoregressive (VAR) Gaussian Process Regression Model for yield curve forecasting.

Implements multi-output recursive forecasting with native uncertainty quantification
using sklearn's GaussianProcessRegressor. Provides proper Bayesian uncertainty
estimates through the posterior predictive distribution.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
import logging
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    WhiteKernel, ConstantKernel, RBF, RationalQuadratic, Matern
)
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
import time

from base_ensemble_model import BaseEnsembleModel

logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')


class VARGaussianProcessModel(BaseEnsembleModel):
    """
    Vector Autoregressive model using Gaussian Process Regression.

    Provides probabilistic multi-output predictions with native uncertainty
    quantification for yield curve forecasting.
    """

    def __init__(
        self,
        forecast_horizon: int = 1,
        n_lags: int = 15,
        n_outputs: int = 11,
        use_independent_gps: bool = True,
        use_recursive_sampling: bool = True,
        n_restarts_optimizer: int = 2,
        normalize_y: bool = True,
        max_training_samples: int = None,
        random_state: int = 42,
        n_jobs: int = -1
    ):
        """
        Initialize VAR Gaussian Process Model.

        Args:
            forecast_horizon: Number of steps to forecast ahead (r)
            n_lags: Number of lagged time periods (p)
            n_outputs: Number of output dimensions (11 yield curve points)
            use_independent_gps: If True, use separate GP per output (faster)
            use_recursive_sampling: If True, sample at each recursive step (more accurate)
            n_restarts_optimizer: Number of restarts for hyperparameter optimization
            normalize_y: Whether to normalize targets (recommended for GPR)
            max_training_samples: Maximum samples for training (GPR is O(n³))
            random_state: Random state for reproducibility
            n_jobs: Number of parallel jobs
        """
        super().__init__(random_state=random_state, n_jobs=n_jobs)

        self.forecast_horizon = forecast_horizon
        self.n_lags = n_lags
        self.n_outputs = n_outputs
        self.total_features = n_lags * n_outputs

        # GPR-specific parameters
        self.use_independent_gps = use_independent_gps
        self.use_recursive_sampling = use_recursive_sampling
        self.n_restarts_optimizer = n_restarts_optimizer
        self.normalize_y = normalize_y
        self.max_training_samples = max_training_samples

        # Model components
        self.best_model = None
        self.best_params = None
        self.training_scores = {}
        self.best_kernel_name = None

        # Kernel configurations
        self.kernel_configs = None

        # Training data storage
        self.X_train = None
        self.y_train = None
        self.y_train_noise = None

        self.create_kernel_configuration()

    def create_kernel_configuration(self) -> List:
        """
        Create GPR-specific kernel configurations.

        GPR kernels optimize hyperparameters automatically during training.

        Returns:
            List of kernel configurations
        """
        # RBF kernel with white noise
        kernel1 = (ConstantKernel(1.0, (1e-3, 1e3)) *
                   RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) +
                   WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-10, 1e-1)))

        # Rational Quadratic kernel
        kernel2 = (ConstantKernel(1.0, (1e-3, 1e3)) *
                   RationalQuadratic(length_scale=1.0, alpha=1.0,
                                     length_scale_bounds=(1e-2, 1e2),
                                     alpha_bounds=(1e-2, 1e2)) +
                   WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-10, 1e-1)))

        # Matern kernel (nu=2.5)
        kernel3 = (ConstantKernel(1.0, (1e-3, 1e3)) *
                   Matern(length_scale=1.0, nu=2.5,
                          length_scale_bounds=(1e-2, 1e2)) +
                   WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-10, 1e-1)))

        kernels = [
            {'kernel': kernel1, 'name': 'RBF'},
            {'kernel': kernel2, 'name': 'RationalQuadratic'},
            {'kernel': kernel3, 'name': 'Matern'},
        ]

        self.kernel_configs = kernels
        logger.info(f"Created {len(kernels)} GPR kernel configurations")
        return kernels

    def train_historical(
        self,
        x: np.ndarray,
        y: np.ndarray,
        y_noise: np.ndarray
    ) -> Dict[str, Any]:
        """
        Train VAR GPR model with multi-output support.

        Args:
            x: Features, shape (n_samples, n_lags × n_outputs) = (n, 165)
            y: Target yield curves, shape (n_samples, n_outputs) = (n, 11)
            y_noise: Unsmoothed actuals, shape (n_samples, n_outputs) = (n, 11)

        Returns:
            Dictionary with training metrics per output and overall
        """
        # Subsample if dataset is too large
        if self.max_training_samples is not None:
            logger.info(f"Max training samples set to {self.max_training_samples}")
            if len(x) > self.max_training_samples:
                logger.info(f"Subsampling training data from {len(x)} to {self.max_training_samples}")
                x = x[-self.max_training_samples:]
                y = y[-self.max_training_samples:]
                y_noise = y_noise[-self.max_training_samples:]

        # Store training data
        self.X_train = x.copy()
        self.y_train = y.copy()
        self.y_train_noise = y_noise.copy()

        best_model = None
        best_score = float('inf')
        best_kernel_name = None

        # Try different kernel configurations
        for kernel_config in self.kernel_configs:
            logger.debug(f"Training VAR GPR with kernel: {kernel_config['name']}")

            try:
                start_time = time.time()

                # Create base GP
                base_gpr = GaussianProcessRegressor(
                    kernel=kernel_config['kernel'],
                    n_restarts_optimizer=self.n_restarts_optimizer,
                    normalize_y=self.normalize_y,
                    random_state=self.random_state
                )

                # Wrap for multi-output (trains separate GP per output)
                if self.use_independent_gps:
                    model = MultiOutputRegressor(base_gpr, n_jobs=self.n_jobs)
                else:
                    model = base_gpr

                # Train (hyperparameters optimized automatically)
                model.fit(x, y)

                elapsed = time.time() - start_time
                logger.debug(f"Training completed in {elapsed:.2f}s")

                # Evaluate model
                train_pred = model.predict(x)
                mse = mean_squared_error(y, train_pred)

                if mse < best_score:
                    best_score = mse
                    best_model = model
                    best_kernel_name = kernel_config['name']

            except Exception as e:
                logger.warning(f"Failed to train kernel {kernel_config['name']}: {str(e)}")
                continue

        if best_model is None:
            raise ValueError("All kernel configurations failed during training")

        self.best_model = best_model
        self.best_kernel_name = best_kernel_name
        self.best_params = {'kernel_name': best_kernel_name}

        # Calculate training metrics per output
        train_pred = self.best_model.predict(x)

        mse_per_output = np.zeros(self.n_outputs)
        rmse_per_output = np.zeros(self.n_outputs)
        mae_per_output = np.zeros(self.n_outputs)
        r2_per_output = np.zeros(self.n_outputs)

        for i in range(self.n_outputs):
            mse_per_output[i] = mean_squared_error(y[:, i], train_pred[:, i])
            rmse_per_output[i] = np.sqrt(mse_per_output[i])
            mae_per_output[i] = mean_absolute_error(y[:, i], train_pred[:, i])
            r2_per_output[i] = r2_score(y[:, i], train_pred[:, i])

        # Get log marginal likelihood
        lml = self.get_log_marginal_likelihood()

        self.training_scores = {
            'mse_per_output': mse_per_output,
            'rmse_per_output': rmse_per_output,
            'mae_per_output': mae_per_output,
            'r2_per_output': r2_per_output,
            'overall_mse': np.mean(mse_per_output),
            'overall_rmse': np.mean(rmse_per_output),
            'overall_mae': np.mean(mae_per_output),
            'overall_r2': np.mean(r2_per_output),
            'log_marginal_likelihood': lml,
            'best_score': best_score
        }

        self.is_trained = True

        logger.info(f"VAR GPR training completed. Overall RMSE: {self.training_scores['overall_rmse']:.4f}")
        logger.info(f"Log Marginal Likelihood: {lml:.2f}")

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

        predictions = []
        for idx in range(len(x)):
            initial_lags = x[idx]
            pred_sequence = self._forecast_recursive(initial_lags, self.forecast_horizon)
            predictions.append(pred_sequence[-1])

        predictions = np.array(predictions)
        return predictions

    def predict_with_uncertainty(
        self,
        x: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get predictions with per-output uncertainty estimates.

        GPR-specific method leveraging predict(return_std=True).

        Args:
            x: Features, shape (n_samples, 165)

        Returns:
            predictions: Shape (n_samples, 11) - mean predictions
            uncertainties: Shape (n_samples, 11) - standard deviations
        """
        self._validate_trained()

        predictions = []
        uncertainties = []

        for idx in range(len(x)):
            initial_lags = x[idx]

            # Forecast to horizon
            pred_sequence = self._forecast_recursive(initial_lags, self.forecast_horizon)
            final_pred = pred_sequence[-1]

            # Get uncertainty at final step
            final_lags = self._update_lags_with_sequence(initial_lags, pred_sequence)
            std = self._get_uncertainty_at_lags(final_lags)

            predictions.append(final_pred)
            uncertainties.append(std)

        predictions = np.array(predictions)
        uncertainties = np.array(uncertainties)

        return predictions, uncertainties

    def predict_val_distribution(
        self,
        x: np.ndarray,
        y: Optional[np.ndarray] = None,
        n_samples: int = 1000
    ) -> np.ndarray:
        """
        Generate distribution samples using GPR's native sampling.

        Args:
            x: Features, shape (n_samples, 165)
            y: Target (unused, for compatibility)
            n_samples: Number of samples to generate

        Returns:
            Samples, shape (n_samples, n_predictions, n_outputs) = (1000, n, 11)
        """
        self._validate_trained()

        if self.use_recursive_sampling:
            # More accurate: sample at each recursive step
            samples = self._sample_recursive(x, n_samples)
        else:
            # Faster: sample only final predictions
            samples = self._sample_final_predictions(x, n_samples)

        # Apply yield constraints
        samples = np.maximum(samples, 0.001)

        return samples

    def _sample_recursive(self, x: np.ndarray, n_samples: int) -> np.ndarray:
        """
        Sample at each recursive step to propagate uncertainty.

        More accurate but computationally expensive.

        Args:
            x: Features, shape (n_predictions, 165)
            n_samples: Number of samples

        Returns:
            Samples, shape (n_samples, n_predictions, 11)
        """
        all_samples = []

        for idx in range(len(x)):
            initial_lags = x[idx]

            # Generate sample trajectories
            sample_trajectories = []

            for sample_idx in range(n_samples):
                # Sample trajectory through recursive forecasting
                trajectory = self._forecast_recursive_sample(
                    initial_lags.copy(),
                    self.forecast_horizon
                )
                sample_trajectories.append(trajectory[-1])

            all_samples.append(sample_trajectories)

        samples = np.array(all_samples)  # Shape: (n_predictions, n_samples, 11)
        samples = np.transpose(samples, (1, 0, 2))  # Shape: (n_samples, n_predictions, 11)

        return samples

    def _forecast_recursive_sample(
        self,
        initial_lags: np.ndarray,
        steps: int
    ) -> np.ndarray:
        """
        Recursive forecasting with sampling at each step.

        Args:
            initial_lags: Shape (165,)
            steps: Forecast horizon

        Returns:
            Sampled predictions, shape (steps, 11)
        """
        predictions = []
        current_lags = initial_lags.copy()

        for step in range(steps):
            # Sample from predictive distribution
            sample = self._sample_single_step(current_lags)
            predictions.append(sample)

            # Update lags with sampled value
            current_lags = self._create_future_features(current_lags, sample)

        return np.array(predictions)

    def _sample_single_step(self, lags: np.ndarray) -> np.ndarray:
        """
        Sample a single prediction from GPR predictive distribution.

        Uses sample_y() from each GP in MultiOutputRegressor.

        Args:
            lags: Shape (165,)

        Returns:
            Sample, shape (11,)
        """
        lags_reshaped = lags.reshape(1, -1)

        samples_per_output = []

        for estimator in self.best_model.estimators_:
            # sample_y returns shape (n_samples, n_test_points)
            sample = estimator.sample_y(lags_reshaped, n_samples=1, random_state=None)
            samples_per_output.append(sample[0, 0])

        return np.array(samples_per_output)

    def _sample_final_predictions(
        self,
        x: np.ndarray,
        n_samples: int
    ) -> np.ndarray:
        """
        Sample only final predictions (faster but less accurate).

        Args:
            x: Features, shape (n_predictions, 165)
            n_samples: Number of samples

        Returns:
            Samples, shape (n_samples, n_predictions, 11)
        """
        all_samples = []

        for idx in range(len(x)):
            initial_lags = x[idx]

            # Get final lags after recursive forecasting
            pred_sequence = self._forecast_recursive(initial_lags, self.forecast_horizon)
            final_lags = self._update_lags_with_sequence(initial_lags, pred_sequence)

            # Sample at final step
            samples_at_point = self._sample_at_lags(final_lags, n_samples)
            all_samples.append(samples_at_point)

        samples = np.array(all_samples)  # Shape: (n_predictions, n_samples, 11)
        samples = np.transpose(samples, (1, 0, 2))  # Shape: (n_samples, n_predictions, 11)

        return samples

    def _sample_at_lags(self, lags: np.ndarray, n_samples: int) -> np.ndarray:
        """
        Sample from GP at specific lag configuration.

        Args:
            lags: Shape (165,)
            n_samples: Number of samples

        Returns:
            Samples, shape (n_samples, 11)
        """
        lags_reshaped = lags.reshape(1, -1)

        samples = []
        for estimator in self.best_model.estimators_:
            output_samples = estimator.sample_y(
                lags_reshaped,
                n_samples=n_samples,
                random_state=None
            )  # Shape: (n_samples, 1)
            samples.append(output_samples[:, 0])

        samples = np.array(samples).T  # Shape: (n_samples, 11)
        return samples

    def _get_uncertainty_at_lags(self, lags: np.ndarray) -> np.ndarray:
        """
        Get predictive uncertainty at specific lag configuration.

        Uses GPR's predict(return_std=True).

        Args:
            lags: Shape (165,)

        Returns:
            Standard deviations, shape (11,)
        """
        lags_reshaped = lags.reshape(1, -1)

        stds = []
        for estimator in self.best_model.estimators_:
            _, std = estimator.predict(lags_reshaped, return_std=True)
            stds.append(std[0])

        return np.array(stds)

    def _update_lags_with_sequence(
        self,
        initial_lags: np.ndarray,
        pred_sequence: np.ndarray
    ) -> np.ndarray:
        """
        Update lags with full prediction sequence.

        Args:
            initial_lags: Shape (165,)
            pred_sequence: Shape (steps, 11)

        Returns:
            Updated lags after all predictions, shape (165,)
        """
        current_lags = initial_lags.copy()

        for pred in pred_sequence:
            current_lags = self._create_future_features(current_lags, pred)

        return current_lags

    def _forecast_recursive(
        self,
        initial_lags: np.ndarray,
        steps: int
    ) -> np.ndarray:
        """
        Recursively forecast r steps ahead.

        IDENTICAL to VARKernelRidgeModel implementation.

        Args:
            initial_lags: Shape (165,)
            steps: Forecast horizon

        Returns:
            Predictions, shape (steps, 11)
        """
        predictions = []
        current_lags = initial_lags.copy()

        for step in range(steps):
            pred = self.best_model.predict(current_lags.reshape(1, -1))[0]
            predictions.append(pred)
            current_lags = self._create_future_features(current_lags, pred)

        return np.array(predictions)

    def _create_future_features(
        self,
        current_lags: np.ndarray,
        new_prediction: np.ndarray
    ) -> np.ndarray:
        """
        Update stacked lag features for VAR model.

        IDENTICAL to VARKernelRidgeModel implementation.

        Args:
            current_lags: Shape (165,)
            new_prediction: Shape (11,)

        Returns:
            Updated lags, shape (165,)
        """
        new_lags = np.zeros_like(current_lags)
        new_lags[:self.n_outputs] = new_prediction
        new_lags[self.n_outputs:] = current_lags[:(self.n_lags - 1) * self.n_outputs]
        return new_lags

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

        predictions = np.array(predictions)
        return predictions

    def get_model_summary(self) -> Dict[str, Any]:
        """
        Get summary of trained VAR GPR model.

        Returns:
            Dictionary with model summary information
        """
        if not self.is_trained:
            return {"status": "not_trained"}

        return {
            "model_type": "VARGaussianProcessModel",
            "forecast_horizon": self.forecast_horizon,
            "n_lags": self.n_lags,
            "n_outputs": self.n_outputs,
            "total_features": self.total_features,
            "use_independent_gps": self.use_independent_gps,
            "use_recursive_sampling": self.use_recursive_sampling,
            "n_restarts_optimizer": self.n_restarts_optimizer,
            "normalize_y": self.normalize_y,
            "best_kernel_name": self.best_kernel_name,
            "training_samples": len(self.X_train),
            "training_scores": self.training_scores,
            "is_trained": self.is_trained
        }

    def get_feature_importance_proxy(self, X: np.ndarray) -> np.ndarray:
        """
        Get feature importance proxy from lengthscales.

        For GPR, smaller lengthscales indicate more important features.

        Args:
            X: Feature array (unused)

        Returns:
            Feature importance scores, shape (165,)
        """
        if not self.is_trained:
            logger.warning("Model not trained, returning uniform importance")
            return np.ones(self.total_features) / self.total_features

        # Get average lengthscales across outputs
        lengthscales = self.get_optimized_lengthscales()

        if lengthscales is not None and lengthscales.size > 0:
            # Inverse of lengthscale as importance (smaller = more important)
            importance = 1.0 / (lengthscales.mean(axis=0) + 1e-10)
            importance = importance / importance.sum()  # Normalize
            return importance
        else:
            return np.ones(self.total_features) / self.total_features

    def get_optimized_lengthscales(self) -> Optional[np.ndarray]:
        """
        Get optimized length scales from GPR kernels.

        Returns:
            Length scales per output, shape (11, n_features) or None
        """
        if not self.is_trained:
            return None

        lengthscales = []

        for estimator in self.best_model.estimators_:
            kernel = estimator.kernel_

            # Extract lengthscale from kernel
            if hasattr(kernel, 'get_params'):
                params = kernel.get_params()

                # Look for RBF or Matern lengthscale
                ls = None
                for key in ['k1__k2__length_scale', 'k2__length_scale', 'length_scale']:
                    if key in params:
                        ls = params[key]
                        break

                if ls is not None:
                    lengthscales.append(ls if isinstance(ls, np.ndarray) else np.array([ls]))

        if lengthscales:
            return np.array(lengthscales)
        else:
            return None

    def get_noise_levels(self) -> np.ndarray:
        """
        Get optimized noise levels per output.

        Indicates inherent uncertainty in each output.

        Returns:
            Noise levels, shape (11,)
        """
        if not self.is_trained:
            return np.zeros(self.n_outputs)

        noise_levels = []

        for estimator in self.best_model.estimators_:
            # Get alpha from estimator (effective noise level)
            alpha = estimator.alpha

            if isinstance(alpha, np.ndarray):
                alpha = alpha.mean()

            noise_levels.append(alpha)

        return np.array(noise_levels)

    def get_log_marginal_likelihood(self) -> float:
        """
        Get log marginal likelihood (model evidence).

        Useful for model comparison and selection.

        Returns:
            Average log marginal likelihood across outputs
        """
        if not self.is_trained:
            return float('-inf')

        lmls = []

        for estimator in self.best_model.estimators_:
            lml = estimator.log_marginal_likelihood_value_
            lmls.append(lml)

        return np.mean(lmls)

    def get_lag_from_stacked(
        self,
        stacked_lags: np.ndarray,
        lag_index: int
    ) -> np.ndarray:
        """
        Extract specific lag vector from stacked features.

        Utility method for debugging and analysis.

        Args:
            stacked_lags: Shape (165,)
            lag_index: Which lag to extract (0-indexed)

        Returns:
            Lag vector, shape (11,)
        """
        start = lag_index * self.n_outputs
        end = start + self.n_outputs
        return stacked_lags[start:end]


if __name__ == "__main__":
    """Example usage of VARGaussianProcessModel."""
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

    # Split data (use smaller set for GPR)
    train_size = 500  # GPR is slower
    test_size = 50

    X_train = X[:train_size]
    y_train = y[:train_size]
    X_test = X[train_size:train_size + test_size]
    y_test = y[train_size:train_size + test_size]

    logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    # Create and train model
    logger.info("Training VAR Gaussian Process model...")
    gp_model = VARGaussianProcessModel(
        forecast_horizon=1,
        n_lags=15,
        n_outputs=11,
        use_independent_gps=True,
        use_recursive_sampling=False,  # Faster for demo
        n_restarts_optimizer=2,
        max_training_samples=500,
        n_jobs=-1
    )

    training_scores = gp_model.train_historical(X_train, y_train, y_train)

    logger.info("Training completed!")
    logger.info(f"Overall RMSE: {training_scores['overall_rmse']:.4f}")
    logger.info(f"Overall MAE: {training_scores['overall_mae']:.4f}")
    logger.info(f"Log Marginal Likelihood: {training_scores['log_marginal_likelihood']:.2f}")

    # Make predictions
    logger.info("Making point predictions...")
    predictions = gp_model.predict_val(X_test)
    logger.info(f"Predictions shape: {predictions.shape}")

    # Predictions with uncertainty
    logger.info("Getting predictions with uncertainty...")
    pred_mean, pred_std = gp_model.predict_with_uncertainty(X_test[:5])
    logger.info(f"Prediction mean shape: {pred_mean.shape}")
    logger.info(f"Prediction std shape: {pred_std.shape}")
    logger.info(f"Sample uncertainty (first point): {pred_std[0]}")

    # Generate distribution samples
    logger.info("Generating distribution samples...")
    samples = gp_model.predict_val_distribution(X_test[:5], n_samples=100)
    logger.info(f"Distribution samples shape: {samples.shape}")

    # Test batch predictions
    logger.info("Testing batch predictions...")
    batch_preds = gp_model.predict_autoregressive_batch(X_test[:3], steps=3)
    logger.info(f"Batch predictions shape: {batch_preds.shape}")

    # GPR-specific analysis
    logger.info("\nGPR-Specific Analysis:")
    lengthscales = gp_model.get_optimized_lengthscales()
    if lengthscales is not None:
        logger.info(f"Lengthscales shape: {lengthscales.shape}")
        logger.info(f"Mean lengthscale: {lengthscales.mean():.4f}")

    noise_levels = gp_model.get_noise_levels()
    logger.info(f"Noise levels: {noise_levels}")

    # Model summary
    summary = gp_model.get_model_summary()
    logger.info(f"\nModel type: {summary['model_type']}")
    logger.info(f"Best kernel: {summary['best_kernel_name']}")
    logger.info(f"Training samples: {summary['training_samples']}")

    logger.info("\n✅ Example completed successfully!")
