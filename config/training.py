from dataclasses import dataclass


@dataclass
class TrainingConfig:
    """XGBoost hyperparameters and train/test split settings."""

    # Defaults from outputs/optuna/best_params_not_qe_and_shot.json
    n_estimators: int = 1102
    learning_rate: float = 0.00764514784964445
    max_depth: int = 3
    min_child_weight: float = 3.342611509266695
    subsample: float = 0.8608572020306634
    colsample_bytree: float = 0.9948542689550214
    reg_lambda: float = 0.0006331320486194086
    reg_alpha: float = 3.0052726120012443e-06
    objective: str = "reg:squarederror"
    tree_method: str = "hist"
    random_state: int = 42

    test_size: float = 0.2
