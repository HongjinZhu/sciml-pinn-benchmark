import argparse
import csv
import json
from pathlib import Path

import numpy as np

from metrics import relative_l2_error, temporal_relative_l2
from plots import temporal_accuracy, spatial_generalization

def load_model_results(prediction_file, reference):
    prediction_file = Path(prediction_file)
    with np.load(prediction_file) as predictions:
        result = {}
        for split in ("test_random", "test_spatial"):
            indices = predictions[f"{split}_idx"]
            expected = reference[f"{split}_idx"]
            np.testing.assert_array_equal(
                indices, expected,
                err_msg=f"{prediction_file.name}: {split} indices do not match shared data"
            )
            truth = predictions[f"{split}_u_true"]
            predicted = predictions[f"{split}_u_pred"]
            np.testing.assert_allclose(truth, reference["u_flat"][expected], rtol=1e-6, atol=1e-7)
            result[f"{split}_l2"] = relative_l2_error(truth, predicted)
            if split == "test_spatial":
                n_time = len(reference["t"])
                n_heldout = len(reference["test_x_idx"])
                expected_shape = (n_heldout * n_time,)
                if truth.shape != expected_shape or predicted.shape != expected_shape:
                    raise ValueError(f"Expected spatial test arrays with shape {expected_shape}")
                truth_by_time = truth.reshape(n_heldout, n_time).T
                predicted_by_time = predicted.reshape(n_heldout, n_time).T
                result["temporal_l2"] = temporal_relative_l2(truth_by_time, predicted_by_time)
                
    metrics_file = prediction_file.with_name(
        prediction_file.name.replace("_predictions.npz", "_metrics.json")
    )
    if metrics_file.exists():
        with metrics_file.open(encoding="utf-8") as f:
            result["training_info"] = json.load(f)
    else:
        result["training_info"] = {}
    return result

def print_summary(name, result):
    info = result["training_info"]
    print(f"\n{name}")
    print(f"  Random test relative L2:  {result['test_random_l2']:.6f}")
    print(f"  Spatial test relative L2: {result['test_spatial_l2']:.6f}")
    if "train_time_s" in info:
        print(f"  Training time:            {info['train_time_s']:.2f} s")
    for split in ("test_random", "test_spatial"):
        key = f"{split}_inference_s"
        if key in info:
            print(f"  {split} inference: {info[key]:.6f} s")

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/heat1d_alpha0.1_seed0.npz"))
    parser.add_argument("--nn", type=Path, required=True, help="NN prediction export (.npz)")
    parser.add_argument("--pinn", type=Path, default=None, help="PINN prediction export (.npz), if available")
    parser.add_argument("--out-dir", type=Path, default=Path("results/evaluation"))
    args = parser.parse_args()

    with np.load(args.data) as shared:
        reference = {key: shared[key] for key in shared.files}

    nn = load_model_results(args.nn, reference)
    print_summary("NN", nn)

    if args.pinn is None:
        print("\nPINN predictions not supplied yet. NN evaluation is ready.")
        return

    pinn = load_model_results(args.pinn, reference)
    print_summary("PINN", pinn)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    temporal_accuracy(
        reference["t"], nn["temporal_l2"], pinn["temporal_l2"],
        save_path=args.out_dir / "temporal_accuracy.png"
    )
    spatial_generalization(
        nn["test_spatial_l2"], pinn["test_spatial_l2"],
        save_path=args.out_dir / "spatial_generalization.png"
    )

    rows = []
    for name, result in (("NN", nn), ("PINN", pinn)):
        info = result["training_info"]
        rows.append({
            "model": name,
            "pattern": info.get("pattern", ""),
            "n_train": info.get("n_train", ""),
            "test_random_relative_l2": result["test_random_l2"],
            "test_spatial_relative_l2": result["test_spatial_l2"],
            "training_time_s": info.get("train_time_s", ""),
            "test_random_inference_s": info.get("test_random_inference_s", ""),
            "test_spatial_inference_s": info.get("test_spatial_inference_s", ""),
        })
    with (args.out_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved comparison figures and table to {args.out_dir}")
    print("Heatmaps need full-grid predictions; data-efficiency curves need more training runs.")
    print("PDE residuals need differentiable trained models and common collocation coordinates.")

if __name__ == "__main__":
    main()
