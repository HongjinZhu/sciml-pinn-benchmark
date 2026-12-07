#!/usr/bin/env python3
"""Summarize the data-loss-weight x label-noise sweep (single seed, sensitivity study).

Reads results/pinn_sensor_n100[_noise<p>pct]_lamdata<w>_metrics.json, written by
  python train_pinn.py --pattern sensor --n-train 100 --noise <p> --lam-data <w> \\
      --name pinn_sensor_n100[_noise<p>pct]_lamdata<w>
and the matching NN baselines. Prints a markdown table of relative L2 error at the
held-out locations (against the clean analytical solution) and saves a figure.
"""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "results"
runs = [json.load(open(f)) for f in glob.glob(f"{R}/pinn_sensor_n100*_lamdata*_metrics.json")]
noises = sorted({m["args"]["noise"] for m in runs})
lams = sorted({m["args"]["lam_data"] for m in runs})
get = {(m["args"]["noise"], m["args"]["lam_data"]): m for m in runs}


def nn(tag, z):
    p = Path(f"{R}/{tag}_sensor_n100" + (f"_noise{z * 100:g}pct" if z else "") + "_metrics.json")
    return json.loads(p.read_text())["test_spatial_rel_l2"] if p.exists() else None


fmt = lambda v: "—" if v is None else f"{v:.2e}"
print("| Label noise | " + " | ".join(f"PINN, λ_data = {w:g}" for w in lams) + " | NN | NN + IC/BC |")
print("| --- |" + " --- |" * (len(lams) + 2))
fig, ax = plt.subplots(figsize=(5.5, 3.8))
for i, z in enumerate(noises):
    y = [get[z, w]["rel_l2_test_spatial"] if (z, w) in get else None for w in lams]
    print(f"| {z * 100:g}% | " + " | ".join(fmt(v) for v in y) + f" | {fmt(nn('nn', z))} | {fmt(nn('nn_icbc', z))} |")
    ax.plot(lams, y, "o-", color=f"C{i}", label=f"PINN, {z * 100:g}% noise")
    if nn("nn", z) is not None:
        ax.axhline(nn("nn", z), color=f"C{i}", ls=":", lw=1.2, label=f"NN, {z * 100:g}% noise")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("data loss weight λ_data (other weights = 1)")
ax.set_ylabel("relative L₂ error, held-out locations")
ax.set_title("Sensor labels, n = 100 (single seed)", fontsize=10)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig("figures/lamdata_noise.png", dpi=200)
print("\nsaved figures/lamdata_noise.png")
