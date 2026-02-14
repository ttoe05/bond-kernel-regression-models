from feature_manager import FeatureManager
from data_loader import DataLoader
from var_data_preprocessor import VARDataPreprocessor
from var_gaussian_process_model import VARGaussianProcessModel
from var_kernel_ridge_model import VARKernelRidgeModel
from walk_forward import WalkForwardValidator
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

if __name__ == "__main__":
    # create the data loader, pre-processing, VARGaussianProcessModel, VARKernelRidgeModel, and walk-forward objects
    DATA_PATH = "data/DGS.parquet"
    # set static variables
    DGS_COLUMNS = FeatureManager(features_config_path="config/features_selected4.yaml").get_dependent_variables(time_prediction="seven-day-ahead")
    N_LAGS = 15
    EWM_SPAN = 14
    ROUND_DIGITS = 4
    FORECAST_HORIZON = 7
    RANDOM_STATE = 42
    N_JOBS = 2
    WINDOW_SIZE = 2500
    WINDOW_TYPE = 'sliding'
    MODEL_TYPE = 'var'

    logger.info(f"DGS_COLUMNS: {DGS_COLUMNS}")
    data_loader = DataLoader(
        data_path=DATA_PATH
    )
    # load data
    data_loader.load_data(x=DGS_COLUMNS, y=DGS_COLUMNS)
    pre_processor = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=EWM_SPAN,
        n_lags=N_LAGS,
        rounding_digits=ROUND_DIGITS
    )
    pre_processor_II = VARDataPreprocessor(
        dgs_columns=DGS_COLUMNS,
        ewm_span=EWM_SPAN,
        n_lags=N_LAGS,
        rounding_digits=ROUND_DIGITS
    )
    # build the VARGauss and VARKernel
    var_gauss = VARGaussianProcessModel(
        forecast_horizon=FORECAST_HORIZON,
        n_lags=N_LAGS,
        n_outputs=len(DGS_COLUMNS),
        use_independent_gps=True,
        use_recursive_sampling=True,
        n_restarts_optimizer=2,
        normalize_y=False, # set to false when using standard scaler in pre-processing.
        max_training_samples=None, # set if you want to cap the training, keep it to None
        random_state=RANDOM_STATE,
        n_jobs=2

    )
    var_kernel = VARKernelRidgeModel(
        forecast_horizon=FORECAST_HORIZON,
        n_lags=N_LAGS,
        n_outputs=len(DGS_COLUMNS),
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS
    )

    # GPR walk-forward validator
    gpr_walks = WalkForwardValidator(
        model=var_gauss,
        data_loader=data_loader,
        asset_name='DGS_GPR',
        dgs_columns=DGS_COLUMNS,
        preprocessor=pre_processor,
        lags=N_LAGS,
        persist_samples=True,
        window_size=WINDOW_SIZE,
        min_window_size=WINDOW_SIZE,
        step_size=1,
        model_retrain_interval=30,
        use_scaling=True,
        model_type=MODEL_TYPE,
        testing=True
    )

    kernel_ridge_walks = WalkForwardValidator(
        model=var_kernel,
        data_loader=data_loader,
        asset_name='DGS_KernelRidge',
        dgs_columns=DGS_COLUMNS,
        preprocessor=pre_processor_II,
        lags=N_LAGS,
        persist_samples=True,
        window_size=WINDOW_SIZE,
        min_window_size=WINDOW_SIZE,
        step_size=1,
        model_retrain_interval=30,
        use_scaling=True,
        model_type=MODEL_TYPE,
        testing=False
    )

    # run the walks for kernel ridge
    kernel_ridge_walks.run_walk_forward_validation(dgs_columns=DGS_COLUMNS)
    kernel_ridge_walks.export_results(filepath='results/samples/')

    # run the walks for gpr
    gpr_walks.run_walk_forward_validation(dgs_columns=DGS_COLUMNS)
    gpr_walks.export_results(filepath='results/samples/')