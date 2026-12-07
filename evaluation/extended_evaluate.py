"""Extend the evaluation to the NN + IC/BC ablation and the wrong-alpha runs.

batch_evaluate.py compares NN and PINN on the clean label-count runs. This
script adds the third model (NN + IC/BC) and the runs it leaves out:

  results/evaluation_batch/three_model_comparison.csv
      NN, NN + IC/BC and PINN for every labeled scenario: relative L2 error
      on both test sets and the PDE residual L2 norm on the 100 x 100 grid.
      NN residuals are computed here from the saved weights.
  figures/data_efficiency_three_models.png
  figures/physical_consistency_three_models.png
  figures/noise_robustness_three_models.png
  figures/temporal_accuracy_misspecified_alpha.png

Run from the repository root:  python evaluation/extended_evaluate.py
All runs use one seed; residuals always use the true diffusivity.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # train_nn.py
from metrics import pde_residual_l2_norm, temporal_relative_l2
from plots import NN_COLOR, PHYSICS_COLOR, PINN_COLOR, _save
from train_nn import MLP

R, F = Path("results"), Path("figures")
ICBC_COLOR = "#CC79A7"
MODELS = (("NN", NN_COLOR, "o"), ("NN + IC/BC", ICBC_COLOR, "^"), ("PINN", PINN_COLOR, "s"))

data = np.load("data/heat1d_alpha0.1_seed0.npz")
alpha = float(data["alpha"])
grid_xt = np.column_stack((data["x_flat"], data["t_flat"]))


def load(name):
    return json.loads((R / f"{name}_metrics.json").read_text(encoding="utf-8"))


def nn_residual(name, m):
    model = MLP(hidden=m["hidden"], depth=m["depth"])
    model.load_state_dict(torch.load(R / f"{name}_model.pt", map_location="cpu", weights_only=True))
    return pde_residual_l2_norm(model, grid_xt, alpha)


def summarize(name):
    m = load(name)
    pinn = name.startswith("pinn_")
    return {
        "run": name,
        "random_test_relative_l2": m["rel_l2_test_random" if pinn else "test_random_rel_l2"],
        "spatial_test_relative_l2": m["rel_l2_test_spatial" if pinn else "test_spatial_rel_l2"],
        "pde_residual_l2_norm_grid": m["residual_l2_norm_grid"] if pinn else nn_residual(name, m),
        "training_device": m["device"],
    }


def scenario_runs(pattern, n, noise):
    tag = f"{pattern}_n{n}" + (f"_noise{noise * 100:g}pct" if noise else "")
    pinn = f"pinn_{tag}"
    if not (R / f"{pinn}_metrics.json").exists():  # 10% noise: only the weight sweep ran it
        pinn += "_lamdata1"
    return {"NN": f"nn_{tag}", "NN + IC/BC": f"nn_icbc_{tag}", "PINN": pinn}


SCENARIOS = ([("random", n, 0.0) for n in (50, 100, 500, 1000)]
             + [("sensor", 50, 0.0)] + [("sensor", 100, z) for z in (0.0, 0.05, 0.1)])
table = {}
for pattern, n, noise in SCENARIOS:
    for model, name in scenario_runs(pattern, n, noise).items():
        table[pattern, n, noise, model] = summarize(name)
physics = summarize("pinn_physics_only")

fields = ["sampling_pattern", "labeled_observations", "noise", "model", "run",
          "random_test_relative_l2", "spatial_test_relative_l2",
          "pde_residual_l2_norm_grid", "training_device"]
out = R / "evaluation_batch" / "three_model_comparison.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for (pattern, n, noise, model), row in table.items():
        w.writerow({"sampling_pattern": pattern, "labeled_observations": n,
                    "noise": noise, "model": model, **row})
    w.writerow({"sampling_pattern": "not applicable", "labeled_observations": 0,
                "noise": 0.0, "model": "PINN (physics only)", **physics})
print(f"saved {out}")


def by_label_count(key, ylabel, title, path):
    """One panel per sampling pattern, the three models against the label count."""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5), sharey=True, constrained_layout=True,
                             gridspec_kw={"width_ratios": [4, 2.4]})
    for ax, pattern, counts in zip(axes, ("random", "sensor"), ((50, 100, 500, 1000), (50, 100))):
        xp = np.arange(len(counts))
        for model, color, marker in MODELS:
            ax.plot(xp, [table[pattern, n, 0.0, model][key] for n in counts],
                    marker + "-", lw=2, color=color, label=model)
        ax.axhline(physics[key], color=PHYSICS_COLOR, lw=1.5, ls="--",
                   label="PINN (physics only; 0 labels)")
        ax.set_xticks(xp, map(str, counts))
        ax.set_xlim(-.4, len(counts) - .6)
        ax.set_yscale("log")
        ax.set_xlabel("Number of labeled observations")
        ax.set_title("Random sampling" if pattern == "random" else "Fixed sensors")
        ax.grid(axis="y", which="both", alpha=.23)
    axes[0].set_ylabel(ylabel)
    axes[1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, .5))
    fig.suptitle(title, fontsize=12)
    _save(fig, path)
    plt.close(fig)
    print(f"saved {path}")


by_label_count("random_test_relative_l2", "Relative L2 error (log scale)",
               "Data efficiency — random held-out test set",
               F / "data_efficiency_three_models.png")
by_label_count("pde_residual_l2_norm_grid", "PDE residual L2 norm (log scale)",
               "Physical consistency — heat-equation residual on the 100 × 100 grid",
               F / "physical_consistency_three_models.png")

# Noise robustness: 100 sensor labels, error at the held-out locations.
fig, ax = plt.subplots(figsize=(6.6, 4.5), constrained_layout=True)
levels = (0.0, 0.05, 0.1)
for model, color, marker in MODELS:
    ax.plot(range(3), [table["sensor", 100, z, model]["spatial_test_relative_l2"] for z in levels],
            marker + "-", lw=2, color=color, label=model)
ax.set_xticks(range(3), ["0%", "5%", "10%"])
ax.set_xlim(-.3, 2.3)
ax.set_yscale("log")
ax.set_xlabel("Label noise (fraction of std(u))")
ax.set_ylabel("Relative L2 error (log scale)")
ax.set_title("Noise robustness — 100 sensor labels, held-out locations")
ax.grid(axis="y", which="both", alpha=.23)
ax.legend(frameon=False)
_save(fig, F / "noise_robustness_three_models.png")
plt.close(fig)
print(f"saved {F / 'noise_robustness_three_models.png'}")

# Temporal accuracy when the residual uses 1.1x the true diffusivity.
n_held, n_time = len(data["test_x_idx"]), len(data["t"])


def nn_time_error(name):
    with np.load(R / f"{name}_predictions.npz") as p:
        np.testing.assert_array_equal(p["test_spatial_idx"], data["test_spatial_idx"])
        true = p["test_spatial_u_true"].reshape(n_held, n_time).T
        pred = p["test_spatial_u_pred"].reshape(n_held, n_time).T
    return temporal_relative_l2(true, pred)


def pinn_time_error(name):
    m = load(name)
    assert m["rel_l2_vs_time_on"] == "test_spatial"
    return np.array(list(m["rel_l2_vs_time"].values()))


WRONG = "#7A2E00"
curves = [
    (nn_time_error("nn_sensor_n100"), "NN", NN_COLOR, "-"),
    (pinn_time_error("pinn_sensor_n100_alphapde0.11"), "PINN, 1.1× α, λ_data = 1", WRONG, "-"),
    (pinn_time_error("pinn_misspec1.1x_sensor_n100_lamdata10"), "PINN, 1.1× α, λ_data = 10", WRONG, "--"),
    (pinn_time_error("pinn_misspec1.1x_sensor_n100_lamdata100"), "PINN, 1.1× α, λ_data = 100", WRONG, ":"),
    (nn_time_error("nn_icbc_sensor_n100"), "NN + IC/BC", ICBC_COLOR, "-"),
    (pinn_time_error("pinn_sensor_n100"), "PINN, correct α", PINN_COLOR, "-"),
]
fig, ax = plt.subplots(figsize=(8.6, 4.6), constrained_layout=True)
for y, label, color, ls in curves:
    assert len(y) == n_time
    ax.plot(data["t"], y, lw=2, color=color, ls=ls, label=label)
ax.set_yscale("log")
ax.set_xlabel("Time t")
ax.set_ylabel("Relative L2 error (log scale)")
ax.set_title("Temporal accuracy with a 10% diffusivity error — 100 sensor labels, held-out locations")
ax.grid(axis="y", which="both", alpha=.23)
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, .5))
_save(fig, F / "temporal_accuracy_misspecified_alpha.png")
plt.close(fig)
print(f"saved {F / 'temporal_accuracy_misspecified_alpha.png'}")

print("\nPDE residual L2 norm on the grid (true alpha)")
for (pattern, n, noise, model), row in table.items():
    print(f"{pattern:7s} n={n:<5d} noise={noise:<5g} {model:11s} "
          f"{row['pde_residual_l2_norm_grid']:.4g}")
