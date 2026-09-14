"""
Unified CLI for the MCX + XGBoost skin parameter estimation pipeline.

Usage:
    python run.py simulate --n-samples 50
    python run.py train --input-dir outputs/simulations/qe_and_shot
    python run.py evaluate --model outputs/models/qe_and_shot.joblib
    python run.py importance --model outputs/models/qe_and_shot.joblib --save
    python run.py all --n-samples 50
"""

import argparse
from pathlib import Path


def cmd_simulate(args: argparse.Namespace) -> Path:
    from main import run_simulation

    out_dir = Path(args.output_dir)
    run_simulation(
        out_dir=out_dir,
        n_samples=args.n_samples,
        nphoton=args.nphoton,
        mode=args.mode,
        response_enabled=not args.disable_response,
        use_qe=not args.disable_qe,
        band_sigma_nm=args.band_sigma_nm,
    )
    return out_dir


def cmd_train(args: argparse.Namespace) -> Path:
    from train import run_training
    from config.training import TrainingConfig

    cfg = TrainingConfig()
    if args.n_estimators is not None:
        cfg.n_estimators = args.n_estimators
    if args.learning_rate is not None:
        cfg.learning_rate = args.learning_rate
    if args.max_depth is not None:
        cfg.max_depth = args.max_depth
    if args.min_child_weight is not None:
        cfg.min_child_weight = args.min_child_weight
    if args.test_size is not None:
        cfg.test_size = args.test_size

    output_model = Path(args.output_model)
    run_training(
        input_dirs=[Path(d) for d in args.input_dir],
        output_model=output_model,
        cfg=cfg,
        mode=args.mode,
    )
    return output_model


def cmd_evaluate(args: argparse.Namespace) -> None:
    from detect import run_evaluate

    run_evaluate(
        model_path=Path(args.model),
        data_folders=[Path(f) for f in args.data_folders],
        mode=args.mode,
    )


def cmd_importance(args: argparse.Namespace) -> None:
    from importance import run_importance

    run_importance(
        model_path=Path(args.model),
        top_k=args.top_k,
        save=args.save,
        output_dir=Path(args.output_dir),
        data_dir=Path(args.data_dir) if args.data_dir else None,
    )


def cmd_all(args: argparse.Namespace) -> None:
    """Chain: simulate -> train -> evaluate."""
    sim_dir = Path(args.sim_dir)
    model_path = Path(args.model_path)

    # 1. Simulate
    print("=" * 60)
    print("STEP 1/3: Simulate")
    print("=" * 60)
    from main import run_simulation

    run_simulation(
        out_dir=sim_dir,
        n_samples=args.n_samples,
        nphoton=args.nphoton,
        mode=args.mode,
        response_enabled=not args.disable_response,
        use_qe=not args.disable_qe,
        band_sigma_nm=args.band_sigma_nm,
    )

    # 2. Train
    print("=" * 60)
    print("STEP 2/3: Train")
    print("=" * 60)
    from train import run_training

    run_training(
        input_dirs=sim_dir,
        output_model=model_path,
        mode=args.mode,
    )

    # 3. Evaluate
    print("=" * 60)
    print("STEP 3/3: Evaluate")
    print("=" * 60)
    from detect import run_evaluate

    run_evaluate(
        model_path=model_path,
        data_folders=[sim_dir],
        mode=args.mode,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run",
        description="MCX + XGBoost skin parameter estimation pipeline",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── simulate ─────────────────────────────────────────────────────────
    p_sim = sub.add_parser(
        "simulate", help="Run Monte Carlo photon transport simulations"
    )
    p_sim.add_argument(
        "--output-dir",
        default="outputs/simulations/qe_and_shot",
        help="Directory for .npy outputs and manifest.csv",
    )
    p_sim.add_argument(
        "--n-samples",
        type=int,
        default=None,
        help="Number of LHS samples (default: SimulationConfig.n_samples)",
    )
    p_sim.add_argument(
        "--nphoton",
        type=float,
        default=None,
        help="Photons per simulation (default: SimulationConfig.nphoton)",
    )
    p_sim.add_argument(
        "--mode",
        choices=["skin", "phantom"],
        default="skin",
        help="Simulation structure mode",
    )
    p_sim.add_argument(
        "--disable-response",
        action="store_true",
        help="Disable spectral response integration and save raw simulated spectra",
    )
    p_sim.add_argument(
        "--disable-qe",
        action="store_true",
        help="Disable QE weighting inside spectral response integration",
    )
    p_sim.add_argument(
        "--band-sigma-nm",
        type=float,
        default=None,
        help="Override Gaussian bandpass sigma in nm for all bands",
    )
    p_sim.set_defaults(func=cmd_simulate)

    # ── train ────────────────────────────────────────────────────────────
    p_train = sub.add_parser("train", help="Train XGBoost model on simulation data")
    p_train.add_argument(
        "--input-dir",
        nargs="+",
        default=["outputs/simulations/qe_and_shot/"],
        help="One or more folders containing .npy + manifest.csv",
    )
    p_train.add_argument(
        "--output-model",
        default="outputs/models/qe_and_shot.joblib",
        help="Path to save trained model",
    )
    p_train.add_argument(
        "--n-estimators", type=int, default=None, help="XGBoost n_estimators"
    )
    p_train.add_argument(
        "--learning-rate", type=float, default=None, help="XGBoost learning rate"
    )
    p_train.add_argument(
        "--max-depth", type=int, default=None, help="XGBoost max tree depth"
    )
    p_train.add_argument(
        "--min-child-weight", type=float, default=None, help="XGBoost min_child_weight"
    )
    p_train.add_argument(
        "--test-size", type=float, default=None, help="Fraction held out for testing"
    )
    p_train.add_argument(
        "--mode",
        choices=["skin", "phantom"],
        default="skin",
        help="Training target mode",
    )
    p_train.set_defaults(func=cmd_train)

    # ── evaluate ─────────────────────────────────────────────────────────
    p_eval = sub.add_parser("evaluate", help="Evaluate model on simulation folders")
    p_eval.add_argument(
        "--model",
        default="outputs/models/qe_and_shot.joblib",
        help="Path to .joblib model",
    )
    p_eval.add_argument(
        "--data-folders",
        nargs="+",
        default=["outputs/simulations/qe_and_shot"],
        help="One or more folders with .npy + manifest.csv",
    )
    p_eval.add_argument(
        "--mode",
        choices=["skin", "phantom"],
        default="skin",
        help="Evaluation target mode",
    )
    p_eval.set_defaults(func=cmd_evaluate)

    # ── importance ───────────────────────────────────────────────────────
    p_imp = sub.add_parser("importance", help="Feature importance analysis")
    p_imp.add_argument(
        "--model",
        default="outputs/models/qe_and_shot.joblib",
        help="Path to .joblib model",
    )
    p_imp.add_argument(
        "--top-k", type=int, default=15, help="Number of top features per target"
    )
    p_imp.add_argument("--save", action="store_true", help="Save figures and CSV")
    p_imp.add_argument(
        "--output-dir", default="outputs/figures", help="Directory for saved figures"
    )
    p_imp.add_argument(
        "--data-dir",
        default=None,
        help="Simulation folder for SHAP analysis (enables beeswarm plot)",
    )
    p_imp.set_defaults(func=cmd_importance)

    # ── all (pipeline) ───────────────────────────────────────────────────
    p_all = sub.add_parser(
        "all", help="Run full pipeline: simulate -> train -> evaluate"
    )
    p_all.add_argument(
        "--n-samples", type=int, default=None, help="Number of LHS samples"
    )
    p_all.add_argument(
        "--nphoton", type=float, default=None, help="Photons per simulation"
    )
    p_all.add_argument(
        "--sim-dir",
        default="outputs/simulations/qe_and_shot",
        help="Simulation output directory",
    )
    p_all.add_argument(
        "--model-path",
        default="outputs/models/qe_and_shot.joblib",
        help="Model output path",
    )
    p_all.add_argument(
        "--mode",
        choices=["skin", "phantom"],
        default="skin",
        help="Simulation and model target mode",
    )
    p_all.add_argument(
        "--disable-response",
        action="store_true",
        help="Disable spectral response integration during simulation",
    )
    p_all.add_argument(
        "--disable-qe",
        action="store_true",
        help="Disable QE weighting during spectral response integration",
    )
    p_all.add_argument(
        "--band-sigma-nm",
        type=float,
        default=None,
        help="Override Gaussian bandpass sigma in nm for all bands",
    )
    p_all.set_defaults(func=cmd_all)

    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
