import argparse
import csv
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from metrics import relative_l2_error, temporal_relative_l2, pde_residual_l2_norm
from plots import temperature_heatmaps, temporal_accuracy, spatial_generalization


def read_json(pred_file):
    metrics_file = pred_file.with_name(pred_file.name.replace("_predictions.npz", "_metrics.json"))
    if not metrics_file.exists():
        raise FileNotFoundError(f"Missing matching training metrics: {metrics_file}")
    return json.loads(metrics_file.read_text(encoding="utf-8"))


def load_model_results(path, kind, reference):
    """Load the teammates' two prediction formats and verify common test data."""
    path = Path(path)
    info = read_json(path)
    result = {"info": info, "path": path}
    with np.load(path) as predictions:
        for split in ("test_random", "test_spatial"):
            expected = reference[f"{split}_idx"]
            if kind == "nn":
                np.testing.assert_array_equal(
                    predictions[f"{split}_idx"], expected,
                    err_msg=f"{path.name}: {split} indices differ from shared dataset")
                truth = np.asarray(predictions[f"{split}_u_true"]).ravel()
                pred = np.asarray(predictions[f"{split}_u_pred"]).ravel()
            else:
                pred = np.asarray(predictions[f"u_pred_{split}"]).ravel()
                truth = np.asarray(predictions[f"u_exact_{split}"]).ravel()
                np.testing.assert_allclose(predictions[f"x_{split}"], reference["x_flat"][expected], atol=1e-6)
                np.testing.assert_allclose(predictions[f"t_{split}"], reference["t_flat"][expected], atol=1e-6)
            np.testing.assert_allclose(truth, reference["u_flat"][expected], rtol=1e-5, atol=1e-6,
                                       err_msg=f"{path.name}: {split} truth differs from analytical solution")
            result[f"{split}_true"] = truth
            result[f"{split}_pred"] = pred
            result[f"{split}_rel_l2"] = float(relative_l2_error(truth, pred))

        if kind == "pinn":
            if all(k in predictions for k in ("x_grid", "t_grid", "u_pred_grid", "u_exact_grid")):
                np.testing.assert_allclose(predictions["x_grid"], reference["x_flat"], atol=1e-6)
                np.testing.assert_allclose(predictions["t_grid"], reference["t_flat"], atol=1e-6)
                np.testing.assert_allclose(predictions["u_exact_grid"], reference["u_flat"], atol=1e-6)
                result["full_pred"] = np.asarray(predictions["u_pred_grid"]).ravel()
            if "residual_grid" in predictions:
                result["grid_pde_residual_l2"] = float(np.linalg.norm(predictions["residual_grid"]))

    n_time = len(reference["t"])
    n_held = len(reference["test_x_idx"])
    np.testing.assert_array_equal(
        reference["test_spatial_idx"],
        (reference["test_x_idx"][:, None] * n_time + np.arange(n_time)[None, :]).ravel(),
        err_msg="Held-out x test split is not in expected space-major order")
    true_ts = result["test_spatial_true"].reshape(n_held, n_time).T
    pred_ts = result["test_spatial_pred"].reshape(n_held, n_time).T
    result["temporal_relative_l2"] = temporal_relative_l2(true_ts, pred_ts)
    return result


def load_nn_model(script_path, checkpoint_path, info):
    """Use the actual NN class from train_nn.py to load its saved weights."""
    script_path = Path(script_path)
    spec = importlib.util.spec_from_file_location("teammate_train_nn", script_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot import NN architecture from {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.MLP(hidden=int(info.get("hidden", 50)), depth=int(info.get("depth", 4)))
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def nn_full_grid_predictions_and_pde(model, reference, alpha, batch_size=256):
    """Compute predictions and PDE residual L2 on the PINN's 100x100 grid."""
    xt = np.column_stack((reference["x_flat"], reference["t_flat"]))
    predictions, residual_sq_sum = [], 0.0
    for first in range(0, len(xt), batch_size):
        inputs = torch.tensor(xt[first:first + batch_size], dtype=torch.float32)
        with torch.no_grad():
            predictions.append(model(inputs).detach().numpy().reshape(-1))
        residual_norm = pde_residual_l2_norm(model, inputs, alpha)
        residual_sq_sum += residual_norm ** 2
    return np.concatenate(predictions), float(np.sqrt(residual_sq_sum))


def assert_same_reference(result, reference, label):
    info = result["info"]
    if not np.isclose(float(info["alpha"]), float(reference["alpha"])):
        raise ValueError(f"{label}: thermal diffusivity differs from the shared reference")
    dataset = Path(str(info.get("data", info.get("args", {}).get("data", "")))).name
    expected_dataset = f"heat1d_alpha{float(reference['alpha']):g}_seed{int(reference['seed'])}.npz"
    if dataset and dataset != expected_dataset:
        raise ValueError(f"{label}: dataset {dataset} does not match {expected_dataset}")
    seed = info.get("split_seed", info.get("seed"))
    if seed is not None and int(seed) != int(reference["seed"]):
        raise ValueError(f"{label}: dataset/experiment seed differs from shared reference")


def assert_matching_icbc(nn, icbc):
    ni, ii = nn["info"], icbc["info"]
    if not ii.get("ic_bc", False):
        raise ValueError("--nn-icbc file was not trained with the IC/BC loss terms")
    for key, title in (("pattern", "sampling pattern"), ("n_train", "number of labeled observations"),
                       ("noise", "noise level"), ("model_seed", "initialization seed")):
        if ni.get(key) != ii.get(key):
            raise ValueError(f"NN and NN + IC/BC have different {title}: {ni.get(key)} vs {ii.get(key)}")


def assert_matching_conditions(nn, pinn):
    ni, pi = nn["info"], pinn["info"]
    pairs = (
        (ni.get("pattern"), pi.get("args", {}).get("pattern"), "sampling pattern"),
        (ni.get("n_train"), pi.get("n_labels"), "number of labeled observations"),
        (ni.get("noise"), pi.get("args", {}).get("noise"), "noise level"),
        (ni.get("model_seed"), pi.get("seed"), "initialization seed"),
    )
    for a, b, title in pairs:
        if a is not None and b is not None and a != b:
            raise ValueError(f"NN and PINN have different {title}: {a} vs {b}")
    if pi.get("physics_only", False):
        raise ValueError("The paired --pinn must be the labeled PINN; pass zero-label run as --physics-only")


def main():
    parser = argparse.ArgumentParser(
        description="Batch evaluation of NN and PINN experiments"
    )
    parser.add_argument("--data", type=Path, default=Path("data/heat1d_alpha0.1_seed0.npz"))
    parser.add_argument("--nn", type=Path, required=True, help="Standard NN *_predictions.npz")
    parser.add_argument("--pinn", type=Path, help="Matched labeled PINN *_predictions.npz")
    parser.add_argument("--physics-only", type=Path,
                        help="Optional results/pinn_physics_only_predictions.npz (0 labels used in loss)")
    parser.add_argument("--nn-icbc", type=Path,
                        help="Matched NN + IC/BC *_predictions.npz (auto-detected next to --nn if present)")
    parser.add_argument("--nn-model", type=Path,
                        help="NN checkpoint for heatmaps and PDE residual (auto-detected if present)")
    parser.add_argument("--nn-script", type=Path, default=Path("train_nn.py"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/evaluation"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    if args.physics_only and not args.pinn:
        parser.error("--physics-only also requires --pinn, for a three-model comparison")
    with np.load(args.data) as shared:
        reference = {k: shared[k] for k in shared.files}

    nn = load_model_results(args.nn, "nn", reference)
    icbc_path = args.nn_icbc
    if icbc_path is None and args.nn.name.startswith("nn_") and not args.nn.name.startswith("nn_icbc_"):
        candidate = args.nn.with_name("nn_icbc_" + args.nn.name[len("nn_"):])
        icbc_path = candidate if candidate.is_file() else None
    icbc = load_model_results(icbc_path, "nn", reference) if icbc_path else None
    pinn = load_model_results(args.pinn, "pinn", reference) if args.pinn else None
    zero = load_model_results(args.physics_only, "pinn", reference) if args.physics_only else None

    assert_same_reference(nn, reference, "NN")
    if icbc is not None:
        assert_same_reference(icbc, reference, "NN + IC/BC")
        assert_matching_icbc(nn, icbc)
        print(f"NN + IC/BC: {icbc_path}")
    if pinn is not None:
        assert_same_reference(pinn, reference, "PINN")
        assert_matching_conditions(nn, pinn)
    if zero is not None:
        assert_same_reference(zero, reference, "Physics-only PINN")
        info = zero["info"]
        if not info.get("physics_only", False) or not info.get("args", {}).get("no_data", False):
            raise ValueError("--physics-only file is not a verified no-data PINN")
        print("Physics-only PINN: zero temperature labels used in its loss "
              "(saved metadata n_labels counts selected, unused indices).")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, result in (("NN", nn), ("NN + IC/BC", icbc), ("PINN", pinn), ("PINN (physics only)", zero)):
        if result is None:
            continue
        info = result["info"]
        physics = result is zero
        rows.append({
            "model": label,
            "pattern": "not applicable" if physics else info.get("pattern", info.get("args", {}).get("pattern", "")),
            "n_train": 0 if physics else info.get("n_train", info.get("n_labels", "")),
            "physics_only": physics,
            "test_random_relative_l2": result["test_random_rel_l2"],
            "test_spatial_relative_l2": result["test_spatial_rel_l2"],
            "pde_residual_l2_norm_grid": result.get("grid_pde_residual_l2", ""),
            "training_time_s": info.get("train_time_s", ""),
            "inference_time_reported_s": info.get("test_random_inference_s", info.get("infer_time_grid_s", "")),
            "inference_time_scope": ("1,000 random test points" if result in (nn, icbc)
                                     else "10,000 full-grid points"),
            "device": info.get("device", "CPU (NN training script)"),
        })
        print(f"{label}: random L2={result['test_random_rel_l2']:.6g}; "
              f"held-out spatial L2={result['test_spatial_rel_l2']:.6g}")

    nn_model_path = args.nn_model or args.nn.with_name(args.nn.name.replace("_predictions.npz", "_model.pt"))
    nn_grid = None
    if nn_model_path.is_file():
        model = load_nn_model(args.nn_script, nn_model_path, nn["info"])
        nn_grid, nn_pde = nn_full_grid_predictions_and_pde(model, reference, float(reference["alpha"]))
        rows[0]["pde_residual_l2_norm_grid"] = nn_pde
        print(f"NN full-grid PDE residual L2 norm: {nn_pde:.6g}")
    else:
        print(f"NN checkpoint not found at {nn_model_path}; skipping NN full-grid heatmaps/PDE residual")
    if icbc is not None:
        icbc_model_path = icbc_path.with_name(icbc_path.name.replace("_predictions.npz", "_model.pt"))
        if icbc_model_path.is_file():
            model = load_nn_model(args.nn_script, icbc_model_path, icbc["info"])
            _, icbc_pde = nn_full_grid_predictions_and_pde(model, reference, float(reference["alpha"]))
            rows[1]["pde_residual_l2_norm_grid"] = icbc_pde
            print(f"NN + IC/BC full-grid PDE residual L2 norm: {icbc_pde:.6g}")

    if pinn is not None:
        fig, _ = temporal_accuracy(reference["t"], nn["temporal_relative_l2"], pinn["temporal_relative_l2"],
                                   physics_only=zero["temporal_relative_l2"] if zero else None,
                                   nn_icbc=icbc["temporal_relative_l2"] if icbc else None,
                                   save_path=args.figures_dir / "temporal_accuracy.png")
        plt.close(fig)
        fig, _ = spatial_generalization(nn["test_spatial_rel_l2"], pinn["test_spatial_rel_l2"],
                                        physics_only=zero["test_spatial_rel_l2"] if zero else None,
                                        n_labels=nn["info"].get("n_train"),
                                        nn_icbc=icbc["test_spatial_rel_l2"] if icbc else None,
                                        save_path=args.figures_dir / "spatial_generalization.png")
        plt.close(fig)
        print("Saved temporal and spatial generalization figures")

        if nn_grid is not None and "full_pred" in pinn and (zero is None or "full_pred" in zero):
            nx, nt = len(reference["x"]), len(reference["t"])
            reshape = lambda arr: np.asarray(arr).reshape(nx, nt).T
            fig, _ = temperature_heatmaps(
                reference["x"], reference["t"], reshape(reference["u_flat"]),
                reshape(nn_grid), reshape(pinn["full_pred"]),
                physics_only=reshape(zero["full_pred"]) if zero else None,
                save_path=args.figures_dir / "temperature_heatmaps.png")
            plt.close(fig)
            print("Saved temperature heatmaps")

    csv_file = args.out_dir / "comparison.csv"
    with csv_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {csv_file}")
    print("Note: reported training/inference durations are not a controlled cross-device comparison.")


if __name__ == "__main__":
    main()
