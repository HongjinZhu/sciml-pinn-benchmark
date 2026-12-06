import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from metrics import relative_l2_error, temporal_relative_l2, pde_residual_l2_norm
from plots import temperature_heatmaps, temporal_accuracy, spatial_generalization

def read_json(pred_file):
    metrics_file = pred_file.with_name(pred_file.name.replace("_predictions.npz", "_metrics.json"))
    return json.loads(metrics_file.read_text()) if metrics_file.exists() else {}

def load_model_results(path, kind, reference):
    path = Path(path)
    info = read_json(path)
    result = {"info": info, "path": path}
    with np.load(path) as predictions:
        for split in ("test_random", "test_spatial"):
            expected = reference[f"{split}_idx"]
            if kind == "nn":
                indices = predictions[f"{split}_idx"]
                np.testing.assert_array_equal(
                    indices, expected,
                    err_msg=f"{path.name}: {split} indices do not match shared data"
                )
                truth = predictions[f"{split}_u_true"]
                predicted = predictions[f"{split}_u_pred"]
            else:
                predicted = np.asarray(predictions[f"u_pred_{split}"]).reshape(-1)
                truth = np.asarray(predictions[f"u_exact_{split}"]).reshape(-1)
                np.testing.assert_allclose(predictions[f"x_{split}"], reference["x_flat"][expected],
                                                           rtol=1e-6, atol=1e-6,
                                                           err_msg=f"{path.name}: {split} x coordinates differ")
                np.testing.assert_allclose(predictions[f"t_{split}"], reference["t_flat"][expected],
                                                           rtol=1e-6, atol=1e-6,
                                                           err_msg=f"{path.name}: {split} t coordinates differ")
                np.testing.assert_allclose(truth, reference["u_flat"][expected],
                                                       rtol=1e-5, atol=1e-6,
                                                       err_msg=f"{path.name}: {split} analytical temperatures differ")
            result[f"{split}_pred"] = predicted
            result[f"{split}_true"] = truth
            result[f"{split}_rel_l2"] = relative_l2_error(truth, predicted)

        if kind == 'pinn':
            if all(key in predictions for key in ("x_grid", "t_grid", "u_pred_grid", "u_exact_grid")):
                np.testing.assert_allclose(predictions["x_grid"], reference["x_flat"], atol=1e-6)
                np.testing.assert_allclose(predictions["t_grid"], reference["t_flat"], atol=1e-6)
                np.testing.assert_allclose(predictions["u_exact_grid"], reference["u_flat"], atol=1e-6)
                result["full_pred"] = np.asarray(predictions["u_pred_grid"]).reshape(-1)
            if "residual_grid" in predictions:
                result["grid_pde_residual_l2"] = float(np.linalg.norm(predictions["residual_grid"]))

    spatial_indices = reference["test_spatial_idx"]
    n_time = len(reference["t"])
    n_space = len(reference["test_x_idx"])
    expected_order = (reference["test_x_idx"][:, None] * n_time +
                        np.arange(n_time)[None, :]).ravel()
    np.testing.assert_array_equal(spatial_indices, expected_order,
                                    err_msg="Cannot reshape spatial split: unexpected index order")
    truth_time_space = result["test_spatial_true"].reshape(n_space, n_time).T
    pred_time_space = result["test_spatial_pred"].reshape(n_space, n_time).T
    result["temporal_relative_l2"] = temporal_relative_l2(truth_time_space, pred_time_space)
    return result

def load_nn_model(script_path, checkpoint_path, info):
    script_path, checkpoint_path = Path(script_path), Path(checkpoint_path)
    spec = importlib.util.spec_from_file_location("teammate_train_nn", script_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot import NN model architecture from {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.MLP(hidden=int(info.get("hidden", 50)), depth=int(info.get("depth", 4)))
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    model.eval()
    return model

def nn_full_grid_predictions_and_pde(model, reference, alpha, batch_size=256):
    xt = np.column_stack((reference["x_flat"], reference["t_flat"]))
    predictions = []
    residual_sum_squares = 0.0
    for first in range(0, len(xt), batch_size):
        inputs = torch.tensor(xt[first:first + batch_size], dtype=torch.float32)
        with torch.no_grad():
            u = model(inputs)
        predictions.append(u.numpy().reshape(-1))
        residual_norm = pde_residual_l2_norm(model, inputs, alpha)
        residual_sum_squares += residual_norm ** 2
    return np.concatenate(predictions), float(np.sqrt(residual_sum_squares))

def assert_matching_conditions(nn, pinn, reference):
    """
    Rejects comparisons that could produce a misleading result.
    """
    ni, pi = nn["info"], pinn["info"]
    pairs = (("pattern", "pattern"), ("n_train", "n_labels"),
             ("noise", "args.noise"), ("model_seed", "seed"))
    for nn_key, pinn_key in pairs:
        nn_value = ni.get(nn_key)
        pinn_value = pi.get(pinn_key) if pinn_key != "args.noise" else pi.get("args", {}).get("noise")
        if nn_value is not None and pinn_value is not None and nn_value != pinn_value:
            raise ValueError(f"Mismatched experiment: NN {nn_key}={nn_value}, PINN {pinn_key}={pinn_value}")
    for label, info in (("NN", ni), ("PINN", pi)):
        if "alpha" in info and not np.isclose(float(info["alpha"]), float(reference["alpha"])):
            raise ValueError(f"{label} alpha does not match shared dataset")
    if pi.get("physics_only", False):
        raise ValueError("Selected PINN is physics-only; not a matched NN/PINN data comparison")

def main():
    parser = argparse.ArgumentParser(
            description="Batch evaluation of NN and PINN experiments"
    )
    parser.add_argument("--data", type=Path, default=Path("data/heat1d_alpha0.1_seed0.npz"))
    parser.add_argument("--nn", type=Path, required=True, help="NN *_predictions.npz)")
    parser.add_argument("--pinn", type=Path, default=None, help="PINN *_predictions.npz)")
    parser.add_argument("--nn-model", type=Path, help="NN *_model.pt, for heatmaps and NN PDE residual")
    parser.add_argument("--nn-script", type=Path, default=Path("train_nn.py"), help="Path to the NN training script")
    parser.add_argument("--out-dir", type=Path, default=Path("results/evaluation"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"), help="Directory to save figures")
    args = parser.parse_args()

    with np.load(args.data) as shared:
        reference = {key: shared[key] for key in shared.files}

    nn = load_model_results(args.nn, 'nn', reference)

    pinn = load_model_results(args.pinn, 'pinn', reference)
    if pinn is not None:
            assert_matching_conditions(nn, pinn, reference)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, result in (("NN", nn), ("PINN", pinn)):
        if result is None:
            continue
        info = result["info"]
        row = {
            "model": name,
            "pattern": info.get("pattern", info.get("args", {}).get("pattern", "")),
            "n_train": info.get("n_train", info.get("n_labels", "")),
            "test_random_relative_l2": result["test_random_rel_l2"],
            "test_spatial_relative_l2": result["test_spatial_rel_l2"],
            "pde_residual_l2_norm_grid": result.get("grid_pde_residual_l2", ""),
            "training_time_s": info.get("train_time_s", ""),
            "inference_time_reported_s": (info.get("test_random_inference_s", "") if name == "NN"
                                            else info.get("infer_time_grid_s", "")),
            "inference_time_scope": ("1,000 random-test points" if name == "NN" else "10,000 grid points"),
            "device": info.get("device", "CPU (NN training script)"),
        }
        rows.append(row)
        print(f"{name}: random-test relative L2={row['test_random_relative_l2']:.6g}; "
                      f"spatial-test relative L2={row['test_spatial_relative_l2']:.6g}")

    if args.nn_model is not None:
        model = load_nn_model(args.nn_script, args.nn_model, nn["info"])
        nn_grid, nn_pde = nn_full_grid_predictions_and_pde(model, reference, float(reference["alpha"]))
        rows[0]["pde_residual_l2_norm_grid"] = nn_pde
        print(f"NN full-grid PDE residual L2: {nn_pde:.6g}")
        if pinn is not None and "full_pred" in pinn:
            n_space, n_time = len(reference["x"]), len(reference["t"])
            reshape = lambda z: np.asarray(z).reshape(n_space, n_time).T
            temperature_heatmaps(reference["x"], reference["t"],
                                        reshape(reference["u_flat"]), reshape(nn_grid),
                                        reshape(pinn["full_pred"]),
                                        save_path=args.figures_dir / "temperature_heatmaps.png")
            print("Saved temperature heatmaps")

        if pinn is not None:
            temporal_accuracy(reference["t"], nn["temporal_relative_l2"],
                               pinn["temporal_relative_l2"],
                               save_path=args.figures_dir / "temporal_accuracy.png")
            spatial_generalization(nn["test_spatial_rel_l2"],
                               pinn["test_spatial_rel_l2"],
                               save_path=args.figures_dir / "spatial_generalization.png")
            print("Saved temporal and spatial generalization plots")

    csv_file = args.out_dir / "comparison.csv"
    with csv_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {csv_file}")

if __name__ == "__main__":
    main()
