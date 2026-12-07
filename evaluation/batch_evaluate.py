from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from plots import data_efficiency
import matplotlib.pyplot as plt


def _float(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _integer(value, default=None):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _clean_name(s):
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", str(s))


def collect_run(path, include_noise=False, include_quick=False):
    with path.open(encoding="utf-8") as f:
        m = json.load(f)
    args = m.get("args", {})
    if not isinstance(args, dict):
        args = {}
    stem = path.name.removesuffix("_metrics.json")
    kind = "pinn" if stem.startswith("pinn_") else "nn" if stem.startswith("nn_") else None
    if not kind:
        return None

    pattern = m.get("pattern", args.get("pattern"))
    if pattern not in {"random", "sensor"}:
        if stem.startswith(("nn_random_", "pinn_random_")):
            pattern = "random"
        elif "_sensor_" in stem:
            pattern = "sensor"
    n_train = _integer(m.get("n_train", m.get("n_labels", args.get("n_train"))))
    noise = _float(m.get("noise", args.get("noise", 0)), default=0.0)
    alpha = _float(m.get("alpha"))
    seed = _integer(m.get("model_seed", m.get("seed", args.get("seed"))))
    data_file = Path(str(m.get("data", args.get("data", "")))).name
    hidden = _integer(m.get("hidden", args.get("width")))
    depth = _integer(m.get("depth", args.get("depth")))

    excluded = []
    if pattern not in {"random", "sensor"}:
        excluded.append("missing/unknown sampling pattern")
    if n_train is None:
        excluded.append("missing training observation count")
    if alpha is None:
        excluded.append("missing alpha")
    if seed is None:
        excluded.append("missing initialization seed")
    if noise is None:
        excluded.append("missing noise level")
    if kind == "pinn" and any(tag in stem for tag in ("_alphapde", "_lamdata")):
        excluded.append("PINN parameter sensitivity run, not the main baseline")
    if kind == "nn" and m.get("ic_bc", False):
        excluded.append("optional NN initial/boundary-constraint variant")
    if kind == "pinn" and m.get("physics_only", False):
        excluded.append("physics-only PINN (not a matched supervised comparison)")
    if kind == "pinn" and args.get("act", "tanh") != "tanh":
        excluded.append("PINN activation differs from default NN tanh")
    if not include_noise and noise is not None and not math.isclose(noise, 0, abs_tol=1e-12):
        excluded.append("noise experiment outside core proposal")
    if not include_quick:
        nsteps = _integer(args.get("adam_steps")) if kind == "pinn" else _integer(m.get("steps"))
        if nsteps is not None and nsteps < 20000:
            excluded.append("short/smoke training run")

    base = path.with_name(stem)
    pred_path = path.with_name(stem + "_predictions.npz")
    model_path = path.with_name(stem + "_model.pt")
    return {
        "kind": kind,
        "name": stem,
        "metrics_file": str(path),
        "predictions_file": str(pred_path) if pred_path.exists() else "",
        "model_file": str(model_path) if model_path.exists() else "",
        "pattern": pattern,
        "n_train": n_train,
        "noise": noise,
        "alpha": alpha,
        "seed": seed,
        "dataset": data_file,
        "hidden": hidden,
        "depth": depth,
        "test_random_rel_l2": _float(m.get("test_random_rel_l2", m.get("rel_l2_test_random"))),
        "test_spatial_rel_l2": _float(m.get("test_spatial_rel_l2", m.get("rel_l2_test_spatial"))),
        "pde_residual_l2": _float(m.get("residual_l2_norm_grid")),
        "training_time_s": _float(m.get("train_time_s")),
        "inference_time_s": _float(m.get("test_random_inference_s", m.get("infer_time_grid_s"))),
        "inference_scope": "random test split" if kind == "nn" else "10,000-point full grid",
        "exclude_reason": "; ".join(excluded),
    }


def pair_key(run):
    return (run["pattern"], run["n_train"], round(run["noise"], 8),
            run["alpha"], run["seed"], run["dataset"],
            run["hidden"], run["depth"])


def csv_write(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Batch evaluation of NN and PINN experiments"
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"),
                        help="Folder containing all *_metrics.json files, including subfolders")
    parser.add_argument("--out-dir", type=Path, default=Path("results/evaluation_batch"))
    parser.add_argument('--figures-dir', type=Path, default=Path("figures"), help="Directory to save figures")
    parser.add_argument("--include-noise", action="store_true", help="Also compare noisy labeled runs")
    parser.add_argument("--no-physics-only", action="store_true",
                        help="Omit the zero-label physics-only baseline from tables and plots")
    parser.add_argument("--include-sensitivity", action="store_true",
                        help="Export an extra CSV of incorrect-diffusivity and data-weight experiments")
    parser.add_argument("--include-quick", action="store_true", help="Also include short/smoke runs")
    args = parser.parse_args()

    paths = sorted(args.results_dir.rglob("*_metrics.json"))
    if not paths:
        raise SystemExit(f"No *_metrics.json files found under {args.results_dir}")

    runs = []
    for path in paths:
        try:
            run = collect_run(path, args.include_noise, args.include_quick)
            if run is not None:
                runs.append(run)
        except (OSError, ValueError, json.JSONDecodeError) as ex:
            print(f"WARNING: unable to read {path}: {ex}")
    if not runs:
        raise SystemExit("No recognized NN/PINN metric files found")

    inventory_fields = ["kind", "name", "pattern", "n_train", "noise", "alpha", "seed",
                        "dataset", "hidden", "depth", "test_random_rel_l2",
                        "test_spatial_rel_l2", "pde_residual_l2", "training_time_s",
                        "inference_time_s", "inference_scope", "metrics_file",
                        "predictions_file", "model_file", "exclude_reason"]
    csv_write(args.out_dir / "run_inventory.csv", runs, inventory_fields)

    buckets = defaultdict(lambda: defaultdict(list))
    for r in runs:
        if not r["exclude_reason"]:
            buckets[pair_key(r)][r["kind"]].append(r)

    paired = []
    unmatched = []
    for key, models in sorted(buckets.items(), key=lambda x: str(x[0])):
        nns, pinns = models.get("nn", []), models.get("pinn", [])
        if len(nns) == 1 and len(pinns) == 1:
            nn, pinn = nns[0], pinns[0]
            paired.append({
                "pattern": nn["pattern"], "n_train": nn["n_train"], "noise": nn["noise"],
                "alpha": nn["alpha"], "seed": nn["seed"], "dataset": nn["dataset"],
                "nn_name": nn["name"], "pinn_name": pinn["name"],
                "nn_random_l2": nn["test_random_rel_l2"],
                "pinn_random_l2": pinn["test_random_rel_l2"],
                "nn_spatial_l2": nn["test_spatial_rel_l2"],
                "pinn_spatial_l2": pinn["test_spatial_rel_l2"],
                "nn_train_s": nn["training_time_s"],
                "pinn_train_s": pinn["training_time_s"],
                "pinn_pde_l2": pinn["pde_residual_l2"],
                "nn_pde_l2": "",
                "nn_predictions_file": nn["predictions_file"],
                "pinn_predictions_file": pinn["predictions_file"],
                "nn_checkpoint_file": nn["model_file"],
                "pinn_checkpoint_file": pinn["model_file"],
            })
        else:
            why = "missing NN" if not nns else "missing PINN" if not pinns else "ambiguous duplicate runs"
            for r in nns + pinns:
                unmatched.append({"name": r["name"], "kind": r["kind"],
                                  "pattern": r["pattern"], "n_train": r["n_train"],
                                  "reason": why, "metrics_file": r["metrics_file"]})

    paired_fields = ["pattern", "n_train", "noise", "alpha", "seed", "dataset",
                     "nn_name", "pinn_name", "nn_random_l2", "pinn_random_l2",
                     "nn_spatial_l2", "pinn_spatial_l2", "nn_train_s", "pinn_train_s",
                     "nn_pde_l2", "pinn_pde_l2", "nn_predictions_file",
                     "pinn_predictions_file", "nn_checkpoint_file", "pinn_checkpoint_file"]
    csv_write(args.out_dir / "matched_pairs.csv", paired, paired_fields)
    csv_write(args.out_dir / "unmatched_runs.csv", unmatched,
              ["name", "kind", "pattern", "n_train", "reason", "metrics_file"])
    physics_runs = [r for r in runs if r["name"] == "pinn_physics_only"]
    physics = None
    if physics_runs and not args.no_physics_only:
        candidate = physics_runs[0]
        raw = json.loads(Path(candidate["metrics_file"]).read_text(encoding="utf-8"))
        if raw.get("physics_only") is True and raw.get("args", {}).get("no_data") is True:
            physics = candidate
        else:
            print("WARNING: pinn_physics_only exists but does not confirm no-data training; omitted")

    comparison_fields = ["run", "model", "labeled_observations", "sampling_pattern",
                         "physics_only", "noise", "random_test_relative_l2",
                         "spatial_test_relative_l2", "pde_residual_l2_norm_grid",
                         "training_time_s", "training_device"]
    core_rows = []
    if physics is not None:
        core_rows.append({
            "run": physics["name"], "model": "PINN (physics only)",
            "labeled_observations": 0, "sampling_pattern": "not applicable",
            "physics_only": True, "noise": 0.0,
            "random_test_relative_l2": physics["test_random_rel_l2"],
            "spatial_test_relative_l2": physics["test_spatial_rel_l2"],
            "pde_residual_l2_norm_grid": physics["pde_residual_l2"],
            "training_time_s": physics["training_time_s"],
            "training_device": json.loads(Path(physics["metrics_file"]).read_text(encoding="utf-8")).get("device", ""),
        })
    for pair in paired:
        for kind, prefix in (("NN", "nn"), ("PINN", "pinn")):
            run_name = pair[f"{prefix}_name"]
            run = next(r for r in runs if r["name"] == run_name)
            device = json.loads(Path(run["metrics_file"]).read_text(encoding="utf-8")).get("device", "CPU" if kind == "NN" else "")
            core_rows.append({
                "run": run_name, "model": kind, "labeled_observations": pair["n_train"],
                "sampling_pattern": pair["pattern"], "physics_only": False,
                "noise": pair["noise"], "random_test_relative_l2": run["test_random_rel_l2"],
                "spatial_test_relative_l2": run["test_spatial_rel_l2"],
                "pde_residual_l2_norm_grid": run["pde_residual_l2"] if kind == "PINN" else "",
                "training_time_s": run["training_time_s"], "training_device": device,
            })
    csv_write(args.out_dir / "core_comparison_with_physics_only.csv", core_rows, comparison_fields)
    if physics is not None:
        csv_write(args.out_dir / "physics_only_baseline.csv", [core_rows[0]], comparison_fields)

    if args.include_sensitivity:
        sensitivity_rows = []
        for run in runs:
            if run["kind"] != "pinn" or not any(k in run["name"] for k in ("_alphapde", "_lamdata")):
                continue
            raw = json.loads(Path(run["metrics_file"]).read_text(encoding="utf-8"))
            original_args = raw.get("args", {})
            sensitivity_rows.append({
                "run": run["name"],
                "experiment_type": "PDE diffusivity" if "_alphapde" in run["name"] else "data loss weight and noise",
                "sampling_pattern": run["pattern"], "n_labels": run["n_train"],
                "noise": run["noise"], "true_alpha": run["alpha"],
                "pde_alpha": raw.get("alpha_pde", original_args.get("alpha_pde", run["alpha"])),
                "lambda_data": original_args.get("lam_data", 1),
                "random_test_relative_l2": run["test_random_rel_l2"],
                "spatial_test_relative_l2": run["test_spatial_rel_l2"],
            })
        csv_write(args.out_dir / "supplementary_sensitivity_experiments.csv", sensitivity_rows,
                  ["run", "experiment_type", "sampling_pattern", "n_labels", "noise",
                   "true_alpha", "pde_alpha", "lambda_data",
                   "random_test_relative_l2", "spatial_test_relative_l2"])

    groups = defaultdict(list)
    for pair in paired:
        g = (pair["pattern"], pair["noise"], pair["alpha"], pair["seed"], pair["dataset"])
        if pair["nn_random_l2"] is not None and pair["pinn_random_l2"] is not None:
            groups[g].append(pair)
    plots = 0
    for (pattern, noise, alpha, seed, dataset), group in groups.items():
        obs = sorted(group, key=lambda z: z["n_train"])
        counts = [r["n_train"] for r in obs]
        if len(set(counts)) < 2 or len(set(counts)) != len(counts):
            continue
        path = args.figures_dir / (f"data_efficiency_{_clean_name(pattern)}_noise{noise:g}"
                            f"_seed{seed}_{_clean_name(Path(dataset).stem or 'data')}.png")
        zero_error = None
        if (physics is not None and abs(noise) < 1e-12
                and physics["alpha"] == alpha and physics["seed"] == seed
                and physics["dataset"] == dataset):
            zero_error = physics["test_random_rel_l2"]
        fig, _ = data_efficiency(
            counts,
            [r["nn_random_l2"] for r in obs],
            [r["pinn_random_l2"] for r in obs],
            save_path=path,
            sampling_label=f"{pattern} observations (random held-out test set)",
            physics_only=zero_error,
        )
        plt.close(fig)
        plots += 1

    excluded = sum(bool(r["exclude_reason"]) for r in runs)
    print(f"Discovered {len(runs)} NN/PINN run metric files; excluded {excluded} from core comparisons")
    print(f"Matched {len(paired)} NN/PINN experiment pairs; unmatched/ambiguous {len(unmatched)} runs")
    print(f"Saved {plots} data-efficiency figure(s)")
    if physics is not None:
        print("Included the physics-only PINN as a separate 0-label reference (not a matched run)")
    print(f"Review {args.out_dir / 'run_inventory.csv'} and {args.out_dir / 'matched_pairs.csv'}")

if __name__ == "__main__":
    main()
