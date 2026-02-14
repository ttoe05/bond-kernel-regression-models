"""
Vector Autoregressive (VAR) Data Preprocessor for yield curve modeling.

This module provides preprocessing functionality to transform raw DGS (Daily Treasury Yield)
data into properly formatted features and targets for KernelRidge and GPR models.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Optional


class VARDataPreprocessor:
    """
    Handles vector autoregressive preprocessing for yield curve data.

    Transforms raw DGS data through:
    1. Exponential weighted moving average smoothing
    2. Vector column creation (DGS_CURVE)
    3. Lag feature generation
    4. Horizontal stacking for sklearn compatibility
    5. Target shifting for future value prediction
    """

    def __init__(
        self,
        dgs_columns: List[str],
        ewm_span: int = 7,
        n_lags: int = 15,
        rounding_digits: int = 3
    ):
        """
        Initialize VAR preprocessor.

        Args:
            dgs_columns: List of DGS column names (e.g., ['DGS1MO', 'DGS1', ...])
            ewm_span: Span for exponential weighted moving average (default: 7)
            n_lags: Number of lag features to create (default: 15)
            rounding_digits: Decimal places for rounding (default: 3)
        """
        self.dgs_columns = dgs_columns
        self.ewm_span = ewm_span
        self.n_lags = n_lags
        self.rounding_digits = rounding_digits
        self.ewm_columns = [f"{col}_{ewm_span}" for col in dgs_columns]
        self.lag_columns = [f"lag_{i+1}" for i in range(n_lags)]

    def apply_ewm(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply exponential weighted moving average to DGS columns.

        Args:
            df: DataFrame with raw DGS columns

        Returns:
            DataFrame with EWM columns added
        """
        df = df.copy()

        for col in self.dgs_columns:
            ewm_col = f"{col}_{self.ewm_span}"
            df[ewm_col] = df[col].ewm(span=self.ewm_span, adjust=False).mean()

        return df

    def round_ewm_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Round EWM columns to specified decimal places.

        Args:
            df: DataFrame with EWM columns

        Returns:
            DataFrame with rounded EWM columns
        """
        df = df.copy()
        df[self.ewm_columns] = df[self.ewm_columns].round(self.rounding_digits)
        return df

    def create_vector_column(
        self,
        df: pd.DataFrame,
        vector_column_name: str = 'DGS_EWM_curve'
    ) -> pd.DataFrame:
        """
        Create vector column by grouping EWM DGS values as numpy arrays.

        Args:
            df: DataFrame with EWM columns
            vector_column_name: Name for the vector column (default: 'DGS_EWM_curve')

        Returns:
            DataFrame with vector column added
        """
        df = df.copy()
        df[vector_column_name] = df[self.ewm_columns].apply(np.array, axis=1)
        return df

    def create_lag_features(
        self,
        df: pd.DataFrame,
        vector_column: str = 'DGS_EWM_curve'
    ) -> pd.DataFrame:
        """
        Create lagged features from the vector column.

        Maintains chronological order: lag_1 = t-1, lag_2 = t-2, ..., lag_N = t-N

        Args:
            df: DataFrame with vector column
            vector_column: Name of the vector column to create lags from

        Returns:
            DataFrame with lag columns added
        """
        df = df.copy()

        for i in range(1, self.n_lags + 1):
            df[f'lag_{i}'] = df[vector_column].shift(i)

        return df

    def drop_na_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Drop rows with NaN values created by lagging.

        Drops the first n_lags rows where lag values are NaN.

        Args:
            df: DataFrame with lag columns

        Returns:
            DataFrame with NaN rows removed
        """
        return df.iloc[self.n_lags:].copy()

    def stack_lag_features(self, df: pd.DataFrame) -> np.ndarray:
        """
        Horizontally stack lag columns into a 2D array for sklearn models.

        Converts DataFrame of arrays to proper 2D numpy array.
        Shape: (n_samples, n_lags * n_yield_points)

        Args:
            df: DataFrame with lag columns

        Returns:
            2D numpy array with stacked features
        """
        return np.hstack([np.stack(df[col].values) for col in self.lag_columns])

    def extract_target_vectors(
        self,
        df: pd.DataFrame,
        target_column: str = 'DGS_EWM_curve'
    ) -> np.ndarray:
        """
        Extract target vectors as a 2D numpy array.

        Shape: (n_samples, n_yield_points)

        Args:
            df: DataFrame with target column
            target_column: Name of the target column

        Returns:
            2D numpy array with target vectors
        """
        return np.stack(df[target_column].values)

    def create_shifted_targets(
        self,
        df: pd.DataFrame,
        vector_column: str = 'DGS_EWM_curve',
        shift_periods: int = 1,
        shifted_column_name: str = 'DGS_future'
    ) -> pd.DataFrame:
        """
        Shift vector column forward to create future values as targets.

        Used for creating "actuals" for model evaluation and residual calculation.

        Args:
            df: DataFrame with vector column
            vector_column: Name of the vector column to shift
            shift_periods: Number of periods to shift forward (default: 1)
            shifted_column_name: Name for the shifted column

        Returns:
            DataFrame with shifted target column added
        """
        df = df.copy()
        df[shifted_column_name] = df[vector_column].shift(-shift_periods)
        return df

    def preprocess_pipeline(
        self,
        df_raw: pd.DataFrame,
        include_shifted_targets: bool = True,
        shift_periods: int = 1
    ) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """
        Execute full preprocessing pipeline.

        Steps:
        1. Apply EWM smoothing
        2. Round EWM values
        3. Create vector column (DGS_EWM_curve)
        4. Create lag features
        5. Drop NaN rows
        6. Stack lag features into 2D array
        7. Extract target vectors
        8. (Optional) Create shifted targets

        Args:
            df_raw: Raw DataFrame with DGS columns
            include_shifted_targets: If True, create shifted targets
            shift_periods: Periods to shift for future targets

        Returns:
            Tuple of:
                - Processed DataFrame with all columns
                - X_stacked: (n_samples, n_lags * n_yield_points)
                - y_vectors: (n_samples, n_yield_points)
        """
        # Sort by index (chronological order)
        df = df_raw.sort_index().copy()

        # Step 1: Apply EWM
        df = self.apply_ewm(df)

        # Step 2: Round EWM columns
        df = self.round_ewm_columns(df)

        # Step 3: Create vector column
        df = self.create_vector_column(df, vector_column_name='DGS_EWM_curve')

        # Step 4: Create lag features
        df = self.create_lag_features(df, vector_column='DGS_EWM_curve')

        # Step 5: Create shifted targets if requested
        if include_shifted_targets:
            df = self.create_shifted_targets(
                df,
                vector_column='DGS_EWM_curve',
                shift_periods=shift_periods,
                shifted_column_name='DGS_future'
            )

        # Step 6: Drop NaN rows from lagging
        df = self.drop_na_rows(df)

        # Step 7: Stack lag features
        X_stacked = self.stack_lag_features(df)

        # Step 8: Extract target vectors
        y_vectors = self.extract_target_vectors(df, target_column='DGS_EWM_curve')

        return df, X_stacked, y_vectors

    def get_feature_names(self) -> List[str]:
        """
        Get list of feature column names.

        Returns:
            List of lag column names
        """
        return self.lag_columns

    def get_ewm_column_names(self) -> List[str]:
        """
        Get list of EWM column names.

        Returns:
            List of EWM column names
        """
        return self.ewm_columns

    def get_n_features(self) -> int:
        """
        Get total number of features after stacking.

        Returns:
            Total number of features (n_lags * n_yield_points)
        """
        return self.n_lags * len(self.dgs_columns)

    def get_n_output_dimensions(self) -> int:
        """
        Get number of output dimensions (yield curve points).

        Returns:
            Number of yield curve points
        """
        return len(self.dgs_columns)

    def get_prediction_lags(
        self,
        data: pd.DataFrame,
        predict_idx: int
    ) -> np.ndarray:
        """
        Extract stacked lag features for a single prediction point.

        This method processes the raw data up to predict_idx to create
        the lag features needed for prediction, without reprocessing
        the entire dataset.

        Args:
            data: Raw DataFrame with DGS columns
            predict_idx: Index position for which to create lag features

        Returns:
            Stacked lag features as 1D array of shape (n_lags * n_outputs,)
        """
        # Get the date at predict_idx
        predict_date = data.index[predict_idx]

        # Extract raw DGS data up to and including the prediction point
        # We need n_lags historical points before predict_idx
        start_idx = max(0, predict_idx - self.n_lags - self.ewm_span)
        window_data = data.iloc[start_idx:predict_idx + 1][self.dgs_columns].copy()

        # Apply EWM smoothing
        window_data_ewm = self.apply_ewm(window_data)

        # Round EWM values
        window_data_ewm = self.round_ewm_columns(window_data_ewm)

        # Create vector column
        window_data_ewm = self.create_vector_column(
            window_data_ewm,
            vector_column_name='DGS_EWM_curve'
        )

        # Get the most recent smoothed vector (at predict_idx)
        # and the n_lags historical vectors
        recent_vectors = []
        for lag in range(1, self.n_lags + 1):
            lag_idx = len(window_data_ewm) - 1 - lag
            if lag_idx >= 0:
                recent_vectors.append(window_data_ewm.iloc[lag_idx]['DGS_EWM_curve'])
            else:
                # If not enough history, use zeros
                recent_vectors.append(np.zeros(len(self.dgs_columns)))

        # Stack the lag vectors horizontally
        stacked_lags = np.hstack(recent_vectors)

        return stacked_lags


if __name__ == "__main__":
    # Example usage
    import logging

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    # Load sample data
    df = pd.read_parquet("data/fred_prorcessed_daily.parquet")

    # Extract DGS columns
    DGS_COLUMNS = [x for x in df.columns if "DGS" in x and x != 'PPIDGS']
    df_DGS = df[DGS_COLUMNS].dropna()

    logger.info(f"Loaded data: {df_DGS.shape}")
    logger.info(f"Date range: {df_DGS.index.min()} to {df_DGS.index.max()}")

    # Create preprocessor
    preprocessor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=7,
        n_lags=15,
        rounding_digits=3
    )

    # Run preprocessing pipeline
    df_processed, X, y = preprocessor.preprocess_pipeline(df_DGS)

    logger.info(f"\nPreprocessing complete:")
    logger.info(f"Processed DataFrame shape: {df_processed.shape}")
    logger.info(f"X shape: {X.shape} (samples, features)")
    # logger.info(f"X columns: {X.columns}")
    logger.info(f"y shape: {y.shape} (samples, output_dimensions)")
    # logger.info(f"y columns: {y.columns}")
    logger.info(f"Expected features: {preprocessor.get_n_features()}")
    logger.info(f"Output dimensions: {preprocessor.get_n_output_dimensions()}")

    # Test with KernelRidge
    from sklearn.kernel_ridge import KernelRidge

    X_train = X[:100]
    y_train = y[:100]
    X_test = X[100:110]
    y_test = y[100:110]

    model = KernelRidge(kernel='rbf', alpha=1.0)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    logger.info(f"\nModel test:")
    logger.info(f"Training successful!")
    logger.info(f"Predictions shape: {predictions.shape}")
    logger.info(f"Sample prediction: {predictions[0]}")
    logger.info(f"Actual values: {y_test[0]}")
