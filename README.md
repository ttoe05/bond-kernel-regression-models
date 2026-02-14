# Bond Kernel Regression Models

> Multi-output yield curve forecasting using Vector Autoregressive Gaussian Process and Kernel Ridge models with walk-forward validation

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-active-success.svg)]()

---

## Table of Contents

- [Overview](#overview)
- [Project Architecture](#project-architecture)
- [Key Features](#key-features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Detailed Usage](#detailed-usage)
- [Model Types](#model-types)
- [Data Pipeline](#data-pipeline)
- [Configuration](#configuration)
- [Results & Output](#results--output)
- [Project Structure](#project-structure)
- [Technical Details](#technical-details)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

This project implements advanced machine learning models for forecasting U.S. Treasury yield curves using **Vector Autoregressive (VAR)** approaches with kernel-based methods. The system provides probabilistic multi-output predictions with uncertainty quantification through **Gaussian Process Regression (GPR)** and **Kernel Ridge Regression (KRR)**.

### Key Capabilities

- **Multi-output forecasting**: Simultaneously predict 11 Treasury yield maturities (1M to 30Y)
- **Probabilistic predictions**: Native uncertainty quantification via Gaussian Process posterior
- **Recursive forecasting**: Multi-step ahead predictions using autoregressive structure
- **Automated hyperparameter optimization**: Kernel selection via log marginal likelihood
- **Robust preprocessing**: EWM smoothing, lag feature engineering, and standardization
- **Walk-forward validation**: Time series cross-validation with sliding/growing windows
- **Sample persistence**: Save complete prediction distributions for risk analysis

### Visual Overview

<p align="center">
  <img src="src/images/var_modeling.png" alt="VAR Modeling Approach" width="700"/>
  <br>
  <em>Figure 1: Vector Autoregressive (VAR) modeling approach for multi-output yield curve forecasting</em>
</p>

<p align="center">
  <img src="src/images/factor_modeling.png" alt="Factor Modeling Approach" width="700"/>
  <br>
  <em>Figure 2: Factor-based modeling approach (alternative method)</em>
</p>

---

## Project Architecture

### High-Level System Flow

```
┌─────────────────────┐
│ Data Input          │
│ (DGS Parquet)       │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ DataLoader          │
│ - Load parquet      │
│ - Generate windows  │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐     ┌──────────────────┐
│ FeatureManager      │◄────│ YAML Config      │
│ - Load features     │     │ (features.yaml)  │
└──────────┬──────────┘     └──────────────────┘
           │
           ▼
┌─────────────────────┐
│ VARDataPreprocessor │
│ - EWM smoothing     │
│ - Lag creation      │
│ - Vector stacking   │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Model Training      │
│ - GPR / KRR         │
│ - Kernel selection  │
│ - Hyperparameter    │
│   optimization      │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ WalkForwardValidator│
│ - Time windows      │
│ - Retrain logic     │
│ - Predictions       │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Results Export      │
│ - Parquet results   │
│ - Sample files      │
│ - Model summaries   │
└─────────────────────┘
```

### Component Overview

| Component | Purpose | Key Methods |
|-----------|---------|-------------|
| **DataLoader** | Data I/O and windowing | `load_data()`, `get_var_window_data()` |
| **FeatureManager** | Feature configuration | `get_dependent_variables()`, `get_features_for_time_pred()` |
| **VARDataPreprocessor** | VAR data transformation | `preprocess_pipeline()`, `get_prediction_lags()` |
| **VARGaussianProcessModel** | GPR forecasting | `train_historical()`, `predict_val_distribution()` |
| **VARKernelRidgeModel** | KRR forecasting | `train_historical()`, `predict_val()` |
| **WalkForwardValidator** | Time series validation | `run_walk_forward_validation()`, `export_results()` |
| **BaseEnsembleModel** | Abstract base class | Standardized interface for all models |

---

## Key Features

### Model Features

- **Multiple Kernel Functions**: RBF, Rational Quadratic, Matern kernels with automatic selection
- **Multi-output Architecture**: Independent GPs per output or multivariate GP options
- **Recursive Forecasting**: Autoregressive prediction for multi-step horizons (1-7 days)
- **Native Uncertainty**: GPR provides calibrated uncertainty via posterior predictive distribution
- **Automatic Tuning**: Kernel hyperparameters optimized via maximum likelihood estimation

### Validation Features

- **Walk-Forward Validation**: Proper time series cross-validation avoiding look-ahead bias
- **Window Strategies**: Sliding (fixed-size) or growing (expanding) windows
- **Configurable Retraining**: Retrain at specified intervals (e.g., every 30 days)
- **Scaling Support**: Optional StandardScaler for features and targets
- **Sample Persistence**: Save 1000-sample prediction distributions for each forecast

### Data Processing Features

- **EWM Smoothing**: Exponential weighted moving average preprocessing (configurable span)
- **Lag Engineering**: Automated lag feature creation (t-1, t-2, ..., t-N)
- **Vector Stacking**: Horizontal stacking for scikit-learn compatibility (165 features)
- **Robust Validation**: Missing data handling, boundary checking, dimension validation

---

## Installation

### Requirements

- Python 3.8+
- pandas
- numpy
- scikit-learn
- pyyaml
- tqdm
- pyarrow (for parquet support)

### Setup

```bash
# Clone repository
git clone <repository-url>
cd bond-kernel-regression-models

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import sklearn; import pandas; import numpy; print('✓ Installation successful')"
```

### Requirements File

Create `requirements.txt` with:

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
pyyaml>=5.4.0
tqdm>=4.62.0
pyarrow>=6.0.0
```

---

## Quick Start

### Basic Example

```python
from data_loader import DataLoader
from feature_manager import FeatureManager
from var_data_preprocessor import VARDataPreprocessor
from var_gaussian_process_model import VARGaussianProcessModel
from walk_forward import WalkForwardValidator

# 1. Load data
data_loader = DataLoader(data_path="data/DGS.parquet")
feature_manager = FeatureManager(features_config_path="config/features_selected4.yaml")
DGS_COLUMNS = feature_manager.get_dependent_variables(time_prediction="seven-day-ahead")
data_loader.load_data(x=DGS_COLUMNS, y=DGS_COLUMNS)

# 2. Setup preprocessing
preprocessor = VARDataPreprocessor(
    dgs_columns=DGS_COLUMNS,
    ewm_span=14,
    n_lags=15,
    rounding_digits=4
)

# 3. Create model
model = VARGaussianProcessModel(
    forecast_horizon=7,
    n_lags=15,
    n_outputs=11,
    use_independent_gps=True,
    use_recursive_sampling=True,
    n_restarts_optimizer=2,
    max_training_samples=1000
)

# 4. Run validation
validator = WalkForwardValidator(
    model=model,
    data_loader=data_loader,
    asset_name='DGS_GPR',
    dgs_columns=DGS_COLUMNS,
    preprocessor=preprocessor,
    window_size=2500,
    model_retrain_interval=30,
    model_type='var'
)

# 5. Execute and export
validator.run_walk_forward_validation(dgs_columns=DGS_COLUMNS)
validator.export_results(filepath='results/samples/')
```

### Running the Main Experiment

```bash
cd src
python run_experiements.py
```

This will:
1. Load Treasury yield data
2. Train both GPR and KRR models
3. Run walk-forward validation
4. Export results to `results/samples/`

---

## Detailed Usage

### 1. Data Loading

The `DataLoader` class handles loading and windowing of Treasury yield data.

```python
from data_loader import DataLoader

# Initialize loader
data_loader = DataLoader(data_path="data/DGS.parquet")

# Load data with specific columns
DGS_COLUMNS = ['DGS1MO', 'DGS3MO', 'DGS6MO', 'DGS1', 'DGS2',
               'DGS3', 'DGS5', 'DGS7', 'DGS10', 'DGS20', 'DGS30']
data_loader.load_data(x=DGS_COLUMNS, y=DGS_COLUMNS)

# Generate time windows (sliding window)
windows = data_loader.get_time_windows(
    window_size=2500,
    min_window_size=2000,
    window_type='sliding'
)

print(f"Generated {len(windows)} time windows")
```

**Key Methods**:
- `load_data()`: Load parquet file and validate
- `get_time_windows()`: Generate validation windows
- `get_var_window_data()`: Extract VAR-formatted data for training
- `get_prediction_point()`: Get features for a single prediction

### 2. Feature Management

The `FeatureManager` loads feature configurations from YAML files.

```python
from feature_manager import FeatureManager

# Initialize with config path
feature_manager = FeatureManager(
    features_config_path="config/features_selected4.yaml"
)

# Get dependent variables (target yields)
dgs_columns = feature_manager.get_dependent_variables(
    time_prediction="seven-day-ahead"
)

# Get features for specific horizon (if using factor models)
features = feature_manager.get_features_for_time_pred(
    time_prediction="one-day-ahead"
)

print(f"Target variables: {dgs_columns}")
print(f"Number of features: {len(features)}")
```

### 3. Data Preprocessing

The `VARDataPreprocessor` transforms raw yields into VAR-formatted features.

```python
from var_data_preprocessor import VARDataPreprocessor
import pandas as pd

# Initialize preprocessor
preprocessor = VARDataPreprocessor(
    dgs_columns=DGS_COLUMNS,
    ewm_span=14,        # Smoothing window (days)
    n_lags=15,          # Number of lag periods
    rounding_digits=4   # Decimal precision
)

# Load raw data
df_raw = pd.read_parquet("data/DGS.parquet")[DGS_COLUMNS]

# Run preprocessing pipeline
df_processed, X, y = preprocessor.preprocess_pipeline(df_raw)

print(f"Feature matrix X: {X.shape}")  # (n_samples, 165)
print(f"Target matrix y: {y.shape}")   # (n_samples, 11)
```

**Pipeline Steps**:
1. Apply exponential weighted moving average (EWM)
2. Round values to specified precision
3. Create vector columns grouping yields
4. Generate lag features (t-1, t-2, ..., t-15)
5. Stack lags horizontally: 15 lags × 11 yields = **165 features**
6. Extract target vectors (11 yields)

### 4. Model Training

#### VARGaussianProcessModel (GPR)

```python
from var_gaussian_process_model import VARGaussianProcessModel

# Initialize GPR model
gpr_model = VARGaussianProcessModel(
    forecast_horizon=7,              # 7-day ahead forecasts
    n_lags=15,                       # Must match preprocessor
    n_outputs=11,                    # 11 yield maturities
    use_independent_gps=True,        # Separate GP per output (faster)
    use_recursive_sampling=True,     # Sample at each recursive step
    n_restarts_optimizer=2,          # Hyperparameter optimization restarts
    normalize_y=False,               # Set False if using StandardScaler
    max_training_samples=1000,       # Cap training size (GPR is O(n³))
    random_state=42,
    n_jobs=-1
)

# Train model
training_scores = gpr_model.train_historical(
    x=X_train,           # Shape: (n, 165)
    y=y_train,           # Shape: (n, 11)
    y_noise=y_train      # Unsmoothed actuals
)

print(f"Training RMSE: {training_scores['overall_rmse']:.4f}")
print(f"Best kernel: {gpr_model.best_kernel_name}")

# Make predictions with uncertainty
predictions, uncertainties = gpr_model.predict_with_uncertainty(X_test)

# Generate distribution samples
samples = gpr_model.predict_val_distribution(
    X_test,
    n_samples=1000
)
print(f"Samples shape: {samples.shape}")  # (1000, n_test, 11)
```

#### VARKernelRidgeModel (KRR)

```python
from var_kernel_ridge_model import VARKernelRidgeModel

# Initialize KRR model (faster than GPR)
krr_model = VARKernelRidgeModel(
    forecast_horizon=7,
    n_lags=15,
    n_outputs=11,
    random_state=42,
    n_jobs=-1
)

# Train model (grid search over kernels and alphas)
training_scores = krr_model.train_historical(
    x=X_train,
    y=y_train,
    y_noise=y_train
)

print(f"Training RMSE: {training_scores['overall_rmse']:.4f}")
print(f"Best kernel: {krr_model.best_kernel_name}")
print(f"Best alpha: {krr_model.best_alpha_name}")

# Make predictions
predictions = krr_model.predict_val(X_test)
```

### 5. Walk-Forward Validation

The `WalkForwardValidator` implements time series cross-validation.

```python
from walk_forward import WalkForwardValidator

# Initialize validator
validator = WalkForwardValidator(
    model=gpr_model,
    data_loader=data_loader,
    asset_name='DGS_GPR',
    dgs_columns=DGS_COLUMNS,
    preprocessor=preprocessor,
    lags=15,
    persist_samples=True,
    window_size=2500,              # Training window size (days)
    min_window_size=2000,          # Minimum initial window
    step_size=1,                   # Walk forward 1 day at a time
    model_retrain_interval=30,     # Retrain every 30 predictions
    use_scaling=True,              # Apply StandardScaler
    window_type='sliding',         # 'sliding' or 'growing'
    model_type='var',              # VAR workflow
    testing=False                  # Set True to test on last 30 windows
)

# Run validation
validator.run_walk_forward_validation(dgs_columns=DGS_COLUMNS)

# Export results
validator.export_results(filepath='results/samples/')
```

**Validation Process**:
1. Generate time windows (sliding or growing)
2. For each window:
   - Extract training data using preprocessor
   - Train/retrain model (based on interval)
   - Make 7-day ahead prediction
   - Generate 1000 distribution samples
   - Calculate errors and metrics
   - Save samples to parquet
3. Export aggregated results and model summaries

---

## Model Types

### Comparison: GPR vs KRR

| Feature | VARGaussianProcessModel | VARKernelRidgeModel |
|---------|------------------------|---------------------|
| **Speed** | Slower (O(n³)) | Faster (O(n²)) |
| **Training Time** | Minutes for n=1000 | Seconds for n=1000 |
| **Uncertainty** | Native (posterior) | Residual-based |
| **Hyperparameters** | Auto-optimized (MLE) | Grid search |
| **Scalability** | Limited (use max_training_samples) | Better |
| **Interpretability** | Lengthscales, noise levels | Kernel weights |
| **Probabilistic** | Yes (full posterior) | No (point estimates) |
| **Best For** | Small-medium data, uncertainty critical | Large data, speed critical |
| **Max Recommended Training Size** | 1000-2000 samples | 10000+ samples |

### When to Use Each Model

**Use VARGaussianProcessModel when**:
- You need calibrated uncertainty estimates for risk analysis
- Training data < 2000 samples per window
- Model interpretability is important (lengthscales, noise)
- You require log marginal likelihood for model selection
- Computational resources are available

**Use VARKernelRidgeModel when**:
- You have large datasets (>5000 samples)
- Speed is critical (production systems)
- Point predictions are sufficient
- You don't need full probabilistic outputs
- Memory is limited

### Kernel Options

Both models support multiple kernel functions:

1. **RBF (Radial Basis Function)**
   - Smooth, infinitely differentiable
   - Good default choice
   - `k(x, x') = σ² exp(-||x - x'||² / (2l²))`

2. **Rational Quadratic**
   - Mixture of RBF kernels with different scales
   - More flexible than RBF
   - `k(x, x') = σ² (1 + ||x - x'||² / (2αl²))^(-α)`

3. **Matern (ν=2.5)**
   - Less smooth than RBF
   - More realistic for financial data
   - `k(x, x') = σ² (1 + √5r/l + 5r²/(3l²)) exp(-√5r/l)`

---

## Data Pipeline

### Input Data Format

**Required Format**: Parquet file with DatetimeIndex

```python
# Example data structure
import pandas as pd

df = pd.read_parquet("data/DGS.parquet")
print(df.head())

#              DGS1MO  DGS3MO  DGS6MO   DGS1   DGS2   DGS3  ...
# date
# 2010-01-04    0.05    0.06    0.12   0.47   1.14   1.74  ...
# 2010-01-05    0.05    0.06    0.13   0.48   1.17   1.78  ...
# 2010-01-06    0.04    0.06    0.14   0.50   1.21   1.85  ...
```

**Required Columns** (11 Treasury yields):
- `DGS1MO`: 1-Month
- `DGS3MO`: 3-Month
- `DGS6MO`: 6-Month
- `DGS1`: 1-Year
- `DGS2`: 2-Year
- `DGS3`: 3-Year
- `DGS5`: 5-Year
- `DGS7`: 7-Year
- `DGS10`: 10-Year
- `DGS20`: 20-Year
- `DGS30`: 30-Year

### Preprocessing Flow

```
┌─────────────────────────────────────┐
│ Raw DGS Data                        │
│ Shape: (n_days, 11)                 │
└──────────────┬──────────────────────┘
               │ apply_ewm(span=14)
               ▼
┌─────────────────────────────────────┐
│ EWM Smoothed Data                   │
│ Columns: DGS1MO_14, DGS3MO_14, ...  │
└──────────────┬──────────────────────┘
               │ create_vector_column()
               ▼
┌─────────────────────────────────────┐
│ Vector Representation               │
│ Column: DGS_EWM_curve (np.array)    │
└──────────────┬──────────────────────┘
               │ create_lag_features(n_lags=15)
               ▼
┌─────────────────────────────────────┐
│ Lagged Vectors                      │
│ Columns: lag_1, lag_2, ..., lag_15  │
└──────────────┬──────────────────────┘
               │ stack_lag_features()
               ▼
┌─────────────────────────────────────┐
│ Feature Matrix X                    │
│ Shape: (n_samples, 165)             │
│ [lag_1(11), lag_2(11), ..., lag_15] │
└──────────────┬──────────────────────┘
               │ extract_target_vectors()
               ▼
┌─────────────────────────────────────┐
│ Target Matrix y                     │
│ Shape: (n_samples, 11)              │
│ [DGS1MO, DGS3MO, ..., DGS30]        │
└─────────────────────────────────────┘
```

### Feature Dimensionality

- **Input Features (X)**: `n_lags × n_outputs` = 15 × 11 = **165 features**
  - Each lag contains 11 yield values
  - Total: lag_1 (11) + lag_2 (11) + ... + lag_15 (11)

- **Output Targets (y)**: `n_outputs` = **11 yields**
  - Simultaneous prediction of entire yield curve

- **Training Samples**: Depends on data length minus lags
  - If raw data has 5000 days and n_lags=15
  - Training samples ≈ 5000 - 15 = 4985

---

## Configuration

### Main Configuration (run_experiements.py)

```python
# Data settings
DATA_PATH = "data/DGS.parquet"
DGS_COLUMNS = [11 yield column names from config]

# Preprocessing settings
N_LAGS = 15                    # Number of lag periods
EWM_SPAN = 14                  # EWM smoothing window (days)
ROUND_DIGITS = 4               # Decimal precision

# Model settings
FORECAST_HORIZON = 7           # Days ahead to forecast
RANDOM_STATE = 42              # Reproducibility
N_JOBS = 2                     # Parallel jobs (-1 for all cores)

# Validation settings
WINDOW_SIZE = 2500             # Training window size (days)
WINDOW_TYPE = 'sliding'        # 'sliding' or 'growing'
MODEL_TYPE = 'var'             # VAR workflow

# GPR-specific settings
USE_INDEPENDENT_GPS = True     # Separate GP per output
USE_RECURSIVE_SAMPLING = True  # Sample at each recursive step
N_RESTARTS_OPTIMIZER = 2       # Hyperparameter optimization restarts
NORMALIZE_Y = False            # Set False when using StandardScaler
MAX_TRAINING_SAMPLES = None    # Cap training size (None = no limit)

# Validation settings
MODEL_RETRAIN_INTERVAL = 30    # Retrain every N predictions
USE_SCALING = True             # Apply StandardScaler
PERSIST_SAMPLES = True         # Save prediction distributions
```

### Feature Configuration (YAML)

**File**: `config/features_selected4.yaml`

```yaml
seven-day-ahead:
  dependent_variables:
    - DGS1MO
    - DGS3MO
    - DGS6MO
    - DGS1
    - DGS2
    - DGS3
    - DGS5
    - DGS7
    - DGS10
    - DGS20
    - DGS30
  max_features:
    - [feature list for factor-based models]
```

### Customization Guide

**Change Forecast Horizon**:
```python
# 1-day ahead
model = VARGaussianProcessModel(forecast_horizon=1, ...)

# 30-day ahead (requires more training data)
model = VARGaussianProcessModel(forecast_horizon=30, ...)
```

**Adjust Training Window**:
```python
# Larger window (more training data, slower)
validator = WalkForwardValidator(window_size=5000, ...)

# Growing window (expanding window over time)
validator = WalkForwardValidator(window_type='growing', ...)
```

**Modify Lag Structure**:
```python
# More lags for longer memory
preprocessor = VARDataPreprocessor(n_lags=30, ...)
model = VARGaussianProcessModel(n_lags=30, ...)  # Must match!

# Fewer lags for faster training
preprocessor = VARDataPreprocessor(n_lags=5, ...)
model = VARGaussianProcessModel(n_lags=5, ...)
```

**Add Custom Kernel**:
```python
# In var_gaussian_process_model.py, modify create_kernel_configuration()
from sklearn.gaussian_process.kernels import DotProduct

def create_kernel_configuration(self):
    # Add custom kernel
    kernel_custom = (ConstantKernel(1.0) * DotProduct() +
                     WhiteKernel(noise_level=1e-5))

    kernels = [
        {'kernel': kernel_custom, 'name': 'DotProduct'},
        # ... existing kernels
    ]
    return kernels
```

---

## Results & Output

### Output Directory Structure

```
results/
└── samples/
    ├── DGS_GPR/                                    # GPR prediction samples
    │   ├── 2024-01-15_var_samples.parquet
    │   ├── 2024-01-16_var_samples.parquet
    │   └── ...
    ├── DGS_KernelRidge/                            # KRR prediction samples
    │   ├── 2024-01-15_var_samples.parquet
    │   └── ...
    ├── DGS_GPR_var_results.parquet                 # GPR aggregated results
    ├── DGS_GPR_var_model_summary.parquet           # GPR model metadata
    ├── DGS_KernelRidge_var_results.parquet         # KRR aggregated results
    └── DGS_KernelRidge_var_model_summary.parquet   # KRR model metadata
```

### Results Schema

#### Aggregated Results Parquet

Each row represents one prediction:

```python
# DGS_GPR_var_results.parquet
import pandas as pd

results = pd.read_parquet('results/samples/DGS_GPR_var_results.parquet')
print(results.columns)

# Columns:
# - date: Prediction date
# - actual_DGS1MO, actual_DGS3MO, ..., actual_DGS30: Actual yields
# - pred_DGS1MO, pred_DGS3MO, ..., pred_DGS30: Predicted yields
# - error_DGS1MO, error_DGS3MO, ..., error_DGS30: Prediction errors
# - uncertainty_DGS1MO, ..., uncertainty_DGS30: Uncertainty estimates (GPR only)
# - retrain: Boolean (True if model was retrained this step)
# - best_kernel: Selected kernel name
# - log_marginal_likelihood: Model evidence (GPR only)
```

#### Model Summary Parquet

Each row contains model metadata for one prediction:

```python
# DGS_GPR_var_model_summary.parquet
summary = pd.read_parquet('results/samples/DGS_GPR_var_model_summary.parquet')

# Columns:
# - date: Prediction date
# - model_type: 'VARGaussianProcessModel' or 'VARKernelRidgeModel'
# - training_samples: Number of training samples used
# - forecast_horizon: Forecast horizon (7)
# - n_lags: Number of lags (15)
# - best_kernel_name: Selected kernel
# - training_scores: Dict with MSE, RMSE, MAE, R² per output
# - feature_importance: Dict of feature importance scores
```

#### Sample Parquet (per prediction)

Each file contains 1000 samples from the prediction distribution:

```python
# 2024-01-15_var_samples.parquet
samples = pd.read_parquet('results/samples/DGS_GPR/2024-01-15_var_samples.parquet')
print(samples.shape)  # (1000, 11)

# Columns: DGS1MO, DGS3MO, DGS6MO, DGS1, DGS2, DGS3, DGS5, DGS7, DGS10, DGS20, DGS30
# Each row: One sample from the posterior predictive distribution

# Example: Calculate 95% confidence interval for DGS10
import numpy as np
ci_lower = np.percentile(samples['DGS10'], 2.5)
ci_upper = np.percentile(samples['DGS10'], 97.5)
print(f"DGS10 95% CI: [{ci_lower:.4f}, {ci_upper:.4f}]")
```

### Analyzing Results

#### Calculate Performance Metrics

```python
import pandas as pd
import numpy as np

# Load results
results = pd.read_parquet('results/samples/DGS_GPR_var_results.parquet')

# Calculate RMSE per yield
dgs_cols = ['DGS1MO', 'DGS3MO', 'DGS6MO', 'DGS1', 'DGS2',
            'DGS3', 'DGS5', 'DGS7', 'DGS10', 'DGS20', 'DGS30']

for col in dgs_cols:
    rmse = np.sqrt(np.mean(results[f'error_{col}']**2))
    print(f"{col} RMSE: {rmse:.4f}")

# Overall RMSE
all_errors = results[[f'error_{col}' for col in dgs_cols]].values
overall_rmse = np.sqrt(np.mean(all_errors**2))
print(f"\nOverall RMSE: {overall_rmse:.4f}")
```

#### Uncertainty Calibration Analysis

```python
# Check if uncertainties are well-calibrated
for col in dgs_cols:
    if f'uncertainty_{col}' in results.columns:
        # Calculate standardized residuals
        std_residuals = results[f'error_{col}'] / results[f'uncertainty_{col}']

        # Should be ~N(0,1) if well-calibrated
        print(f"{col} std residual mean: {std_residuals.mean():.4f}")
        print(f"{col} std residual std: {std_residuals.std():.4f}")
```

#### Sample Distribution Analysis

```python
# Load samples for a specific date
date = '2024-01-15'
samples = pd.read_parquet(f'results/samples/DGS_GPR/{date}_var_samples.parquet')

# Calculate percentiles
for col in dgs_cols:
    p10 = np.percentile(samples[col], 10)
    p50 = np.percentile(samples[col], 50)
    p90 = np.percentile(samples[col], 90)
    print(f"{col}: P10={p10:.4f}, Median={p50:.4f}, P90={p90:.4f}")
```

---

## Project Structure

```
bond-kernel-regression-models/
├── src/
│   ├── base_ensemble_model.py          # Abstract base class for models
│   ├── data_loader.py                  # Data loading & windowing
│   ├── feature_manager.py              # Feature configuration management
│   ├── var_data_preprocessor.py        # VAR preprocessing pipeline
│   ├── var_gaussian_process_model.py   # GPR model implementation
│   ├── var_kernel_ridge_model.py       # KRR model implementation
│   ├── walk_forward.py                 # Validation framework
│   ├── run_experiements.py             # Main orchestration script
│   │
│   ├── config/
│   │   └── features_selected4.yaml     # Feature configuration
│   │
│   ├── data/
│   │   └── DGS.parquet                 # Treasury yield data
│   │
│   ├── images/
│   │   ├── factor_modeling.png         # Factor modeling diagram
│   │   └── var_modeling.png            # VAR modeling diagram
│   │
│   └── results/
│       └── samples/                    # Output directory
│           ├── DGS_GPR/
│           ├── DGS_KernelRidge/
│           └── *.parquet
│
├── claude/
│   └── Readme_plan.md                  # README planning document
│
├── requirements.txt                    # Python dependencies
├── README.md                           # This file
└── LICENSE                             # License file
```

### Core Files Description

**Model Architecture**:
- `base_ensemble_model.py` (220 lines): Abstract base class defining standardized interface for all models with validation, boundary enforcement, and feature importance methods
- `var_gaussian_process_model.py` (853 lines): Multi-output GPR with recursive forecasting, uncertainty quantification, multiple kernels, and native sampling
- `var_kernel_ridge_model.py`: Fast multi-output KRR alternative with grid search optimization

**Data Pipeline**:
- `data_loader.py` (373 lines): Parquet I/O, time window generation (sliding/growing), VAR data extraction with preprocessor integration
- `var_data_preprocessor.py` (407 lines): EWM smoothing → vector creation → lag features → horizontal stacking (11 yields × 15 lags = 165 features)
- `feature_manager.py` (108 lines): YAML configuration loader for features and dependent variables

**Validation & Execution**:
- `walk_forward.py` (664 lines): Time series cross-validation framework with retrain logic, scaling support, and sample persistence
- `run_experiements.py` (108 lines): Main entry point orchestrating complete pipeline for both GPR and KRR models

---

## Technical Details

### Mathematical Framework

#### Vector Autoregressive (VAR) Model

The VAR model predicts the yield curve vector at time `t` using historical values:

```
y_t = f(y_{t-1}, y_{t-2}, ..., y_{t-p}) + ε_t
```

where:
- **y_t**: 11-dimensional yield curve vector at time t
- **p**: Number of lags (15)
- **f**: Non-linear kernel function (learned by GP or KR)
- **ε_t**: Error term (GP noise or residuals)

#### Recursive Multi-Step Forecasting

For forecast horizon `h`, predictions are generated recursively:

```
Step 1: ŷ_{t+1} = f(y_t, y_{t-1}, ..., y_{t-14})
Step 2: ŷ_{t+2} = f(ŷ_{t+1}, y_t, ..., y_{t-13})
...
Step h: ŷ_{t+h} = f(ŷ_{t+h-1}, ..., ŷ_{t+1}, y_t, ..., y_{t-15+h})
```

This autoregressive structure propagates predictions forward, with uncertainty increasing at each step.

#### Gaussian Process Regression

For GPR, the predictive distribution is:

```
p(y* | X*, X, y) = N(μ*, Σ*)

μ* = K(X*, X)[K(X, X) + σ²I]^{-1}y
Σ* = K(X*, X*) - K(X*, X)[K(X, X) + σ²I]^{-1}K(X, X*)
```

where:
- **μ***: Predictive mean (point prediction)
- **Σ***: Predictive covariance (uncertainty)
- **K**: Kernel function (RBF, Matern, etc.)
- **σ²**: Noise variance

### Kernel Functions

#### 1. RBF (Radial Basis Function)

```
k(x, x') = σ² exp(-||x - x'||² / (2l²))
```

- **σ²**: Signal variance (ConstantKernel)
- **l**: Length scale (controls smoothness)
- **Properties**: Infinitely differentiable, smooth predictions
- **Best for**: General-purpose, smooth time series

#### 2. Rational Quadratic

```
k(x, x') = σ² (1 + ||x - x'||² / (2αl²))^{-α}
```

- **α**: Scale mixture parameter
- **Interpretation**: Mixture of RBF kernels with different length scales
- **Properties**: More flexible than RBF, captures multi-scale patterns
- **Best for**: Data with multiple characteristic timescales

#### 3. Matern (ν=2.5)

```
k(x, x') = σ² (1 + √5r/l + 5r²/(3l²)) exp(-√5r/l)
where r = ||x - x'||
```

- **ν=2.5**: Smoothness parameter (twice differentiable)
- **Properties**: Less smooth than RBF, more realistic for financial data
- **Best for**: Financial time series with jumps/discontinuities

### Uncertainty Quantification

#### GPR: Native Posterior Uncertainty

GPR provides calibrated uncertainty through the posterior predictive distribution:

```python
# Predictive variance for each output
σ²(x*) = k(x*, x*) - k(x*, X)[K + σ²I]^{-1}k(X, x*)

# Uncertainty grows with:
# 1. Distance from training data
# 2. Number of recursive steps (forecast horizon)
# 3. Model noise level
```

**Advantages**:
- Theoretically grounded
- Calibrated under model assumptions
- Accounts for epistemic and aleatoric uncertainty

**Limitations**:
- Assumes correct model specification
- Computationally expensive for large datasets

#### KRR: Residual-Based Uncertainty

KRR estimates uncertainty from training residuals:

```python
# Per-output standard deviation
σ_i = std(y_train_i - ŷ_train_i)

# Prediction interval (95%)
[ŷ - 1.96σ, ŷ + 1.96σ]
```

**Advantages**:
- Simple and fast
- Empirically grounded
- Works well in practice

**Limitations**:
- Assumes homoscedastic errors
- No spatial uncertainty variation
- Underestimates uncertainty in extrapolation

### Computational Complexity

| Operation | GPR | KRR |
|-----------|-----|-----|
| **Training** | O(n³) | O(n³) |
| **Prediction** | O(nm²) | O(nm) |
| **Memory** | O(n²) | O(nm) |
| **Hyperparameter Opt** | MLE (expensive) | Grid search (parallelizable) |

where:
- **n**: Number of training samples
- **m**: Number of output dimensions (11)

**Scalability Recommendations**:
- **GPR**: Use `max_training_samples=1000` for n > 1000
- **KRR**: Can handle n > 10000 without subsampling
- **Parallelization**: Use `n_jobs=-1` for all cores

### Multi-Output Strategy

#### Independent GPs (Default)

Train separate GP for each yield maturity:

```python
# 11 independent GPs
GP_1MO = GaussianProcessRegressor(kernel_1MO)
GP_3MO = GaussianProcessRegressor(kernel_3MO)
...
GP_30Y = GaussianProcessRegressor(kernel_30Y)
```

**Advantages**:
- Parallelizable training
- Per-output hyperparameters
- Faster than full multivariate GP

**Disadvantages**:
- Ignores cross-yield correlations
- 11× more models to store

#### Alternative: Multivariate GP

Single GP with multi-output kernel (not implemented):

```python
# Single GP for all outputs
kernel = RBF() ⊗ CoregionalizationKernel()
GP_multi = GaussianProcessRegressor(kernel)
```

**Advantages**:
- Models cross-yield correlations
- Single unified model

**Disadvantages**:
- O(11³ n³) complexity
- Difficult hyperparameter optimization
- Not implemented in current codebase

---

## Troubleshooting

### Common Issues

#### Issue: "All kernel configurations failed during training"

**Symptoms**: Model training raises ValueError after trying all kernels

**Causes**:
- Numerical instability in GP Cholesky decomposition
- Insufficient or low-quality training data
- Extreme values or NaNs in features
- Poor scaling leading to ill-conditioned matrices

**Solutions**:

```python
# 1. Enable feature scaling
validator = WalkForwardValidator(
    use_scaling=True,  # Apply StandardScaler
    ...
)

# 2. Reduce training samples to avoid numerical issues
model = VARGaussianProcessModel(
    max_training_samples=500,  # Smaller, more stable
    ...
)

# 3. Check for NaNs and outliers
import pandas as pd
df = pd.read_parquet("data/DGS.parquet")
print(df.isnull().sum())  # Check for missing values
print(df.describe())       # Check for outliers

# 4. Increase optimizer restarts
model = VARGaussianProcessModel(
    n_restarts_optimizer=5,  # More optimization attempts
    ...
)
```

#### Issue: Memory error during GPR training

**Symptoms**: `MemoryError` or system freeze during `train_historical()`

**Cause**: GPR requires O(n³) memory for n training samples. Storing Gram matrix becomes prohibitive for large n.

**Solutions**:

```python
# 1. Set maximum training samples (RECOMMENDED)
model = VARGaussianProcessModel(
    max_training_samples=1000,  # Cap at 1000 samples
    ...
)

# 2. Use KRR instead (more memory-efficient)
from var_kernel_ridge_model import VARKernelRidgeModel
model = VARKernelRidgeModel(...)  # Better for large datasets

# 3. Reduce window size
validator = WalkForwardValidator(
    window_size=1000,  # Smaller training window
    ...
)

# 4. Use growing window with early stopping
validator = WalkForwardValidator(
    window_type='growing',
    ...
)
```

#### Issue: Predictions are flat or unrealistic

**Symptoms**: All predictions are similar, or yields are negative/extreme

**Causes**:
- Over-smoothing from EWM
- Model not learning (poor hyperparameters)
- Scaling issues
- Insufficient training data

**Solutions**:

```python
# 1. Reduce EWM smoothing
preprocessor = VARDataPreprocessor(
    ewm_span=7,  # Reduce from 14 to preserve variation
    ...
)

# 2. Enable scaling if not already
validator = WalkForwardValidator(
    use_scaling=True,
    ...
)

# 3. Check training data quality
print(f"Training samples: {len(X_train)}")
print(f"Feature variance: {X_train.std()}")
print(f"Target variance: {y_train.std()}")

# 4. Uncomment boundary enforcement
# In base_ensemble_model.py, line 139-179
# Uncomment the _apply_prediction_boundaries logic

# 5. Verify model is learning
training_scores = model.train_historical(X_train, y_train, y_train)
print(f"Training R²: {training_scores['overall_r2']}")
# Should be > 0.5 for decent fit
```

#### Issue: Slow prediction speed

**Symptoms**: Walk-forward validation takes hours

**Causes**:
- GPR with large training sets
- Recursive sampling enabled
- Too many restarts for hyperparameter optimization

**Solutions**:

```python
# 1. Use faster sampling (GPR)
model = VARGaussianProcessModel(
    use_recursive_sampling=False,  # Faster, less accurate
    ...
)

# 2. Reduce optimizer restarts
model = VARGaussianProcessModel(
    n_restarts_optimizer=1,  # Faster training
    ...
)

# 3. Switch to KRR for production
model = VARKernelRidgeModel(...)  # 10-100× faster

# 4. Increase step size (validate less frequently)
validator = WalkForwardValidator(
    step_size=7,  # Validate weekly instead of daily
    ...
)

# 5. Disable sample persistence
validator = WalkForwardValidator(
    persist_samples=False,  # Skip saving distributions
    ...
)
```

#### Issue: Unrealistic uncertainty estimates

**Symptoms**: GPR uncertainties too narrow or too wide

**Cause**: Uncertainty miscalibration due to model assumptions

**Solutions**:

```python
# 1. Check if using scaling correctly
# If using scaling in validator, must set normalize_y=False
model = VARGaussianProcessModel(
    normalize_y=False,  # Let StandardScaler handle normalization
    ...
)

# 2. Verify uncertainty calibration
results = pd.read_parquet('results/samples/DGS_GPR_var_results.parquet')
for col in ['DGS1', 'DGS2', 'DGS10']:
    std_resid = results[f'error_{col}'] / results[f'uncertainty_{col}']
    print(f"{col} std residual mean: {std_resid.mean():.2f}")
    print(f"{col} std residual std: {std_resid.std():.2f}")
# Mean should be ~0, std should be ~1

# 3. Use residual-based uncertainty (KRR) as baseline
# Compare GPR uncertainties to KRR residual std
```

### Performance Optimization

#### Speed Up Training

```python
# 1. Limit training samples
model = VARGaussianProcessModel(max_training_samples=500, ...)

# 2. Use independent GPs (default)
model = VARGaussianProcessModel(use_independent_gps=True, ...)

# 3. Reduce hyperparameter search
model = VARGaussianProcessModel(n_restarts_optimizer=1, ...)

# 4. Parallelize across cores
model = VARGaussianProcessModel(n_jobs=-1, ...)

# 5. Reduce kernel configurations
# In var_gaussian_process_model.py, keep only RBF kernel
```

#### Improve Forecast Accuracy

```python
# 1. Increase training window
validator = WalkForwardValidator(window_size=5000, ...)

# 2. Optimize lag structure
# Try different n_lags values (5, 10, 15, 30)
preprocessor = VARDataPreprocessor(n_lags=20, ...)

# 3. Tune EWM smoothing
# Try ewm_span in [7, 14, 21, 30]
preprocessor = VARDataPreprocessor(ewm_span=21, ...)

# 4. Enable scaling
validator = WalkForwardValidator(use_scaling=True, ...)

# 5. Use recursive sampling for GPR
model = VARGaussianProcessModel(use_recursive_sampling=True, ...)
```

#### Reduce Storage Requirements

```python
# 1. Disable sample persistence
validator = WalkForwardValidator(persist_samples=False, ...)

# 2. Reduce number of samples
# In walk_forward.py, line 273/431, change n_samples
prediction_samples = model.predict_val_distribution(x, n_samples=100)

# 3. Archive old results
import os
import shutil
shutil.move('results/samples/', 'results/archive/')
```

---

## Contributing

We welcome contributions! Please follow these guidelines:

### Development Setup

```bash
# Fork and clone
git clone https://github.com/yourusername/bond-kernel-regression-models.git
cd bond-kernel-regression-models

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install in development mode
pip install -e .
pip install -r requirements-dev.txt  # Includes testing tools
```

### Code Style

- Follow PEP 8 style guide
- Use type hints for function signatures
- Add docstrings for all public methods
- Keep line length ≤ 100 characters
- Use meaningful variable names

### Testing

```bash
# Run tests
pytest tests/

# Run with coverage
pytest --cov=src tests/

# Run specific test
pytest tests/test_var_preprocessor.py
```

### Pull Request Process

1. Create a feature branch: `git checkout -b feature/your-feature`
2. Make changes and add tests
3. Ensure all tests pass: `pytest`
4. Update documentation if needed
5. Commit with clear messages: `git commit -m "Add feature X"`
6. Push to your fork: `git push origin feature/your-feature`
7. Open a pull request with description

### Areas for Contribution

- **New kernels**: Implement additional kernel functions
- **Performance**: Optimize computational bottlenecks
- **Visualization**: Add plotting utilities for results
- **Documentation**: Improve examples and tutorials
- **Testing**: Increase test coverage
- **Features**: Add new preprocessing methods or models

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{bond-kernel-regression-2024,
  title={Bond Kernel Regression Models: Multi-output Yield Curve Forecasting},
  author={[Your Name]},
  year={2024},
  publisher={GitHub},
  howpublished={https://github.com/yourusername/bond-kernel-regression-models}
}
```

---

## Acknowledgments

- **Harvard Capstone Project**: This work was developed as part of a Harvard capstone project
- **Data Source**: Federal Reserve Economic Data (FRED) - U.S. Treasury yield curve data
- **Libraries**: Built with scikit-learn, pandas, numpy, and pyarrow
- **References**:
  - Rasmussen & Williams (2006): *Gaussian Processes for Machine Learning*
  - Hamilton (1994): *Time Series Analysis* (VAR models)
  - Marcos López de Prado (2018): *Advances in Financial Machine Learning*

---

## Contact & Support

- **Issues**: [GitHub Issues](https://github.com/yourusername/bond-kernel-regression-models/issues)
- **Discussions**: [GitHub Discussions](https://github.com/yourusername/bond-kernel-regression-models/discussions)
- **Email**: your.email@example.com

---

## Changelog

### Version 1.0.0 (Current)
- Initial release
- VAR Gaussian Process Model implementation
- VAR Kernel Ridge Model implementation
- Walk-forward validation framework
- Sample persistence and export
- Comprehensive documentation

### Planned Features
- Multi-output GP with correlation modeling
- Bayesian hyperparameter optimization
- Real-time prediction API
- Interactive visualization dashboard
- Model ensemble methods

---

<p align="center">
  <em>Built for robust, probabilistic yield curve forecasting</em>
</p>
