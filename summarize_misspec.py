#!/usr/bin/env python3
"""Summarize the misspecified-physics sweep (single seed, sensitivity study).

Reads results/pinn_<pattern>_n100_alphapde<a>_metrics.json (written by
`train_pinn.py --alpha-pde <a>`) and the existing NN baselines, prints a
markdown table, and saves figures/misspecified_alpha.png.

All errors are relative L2 against the analytical solution with the TRUE alpha.
"""
import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--n-train", type=int, default=100)
    ap.add_argument("--fig", default="figures/misspecified_alpha.png")
    a = ap.parse_args()
    R, n = a.results, a.n_train

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    rows = []
    for ax, pattern in zip(axes, ("sensor", "random")):
        runs = [json.load(open(f)) for f in glob.glob(f"{R}/pinn_{pattern}_n{n}_alphapde*_metrics.json")]
        runs.sort(key=lambda m: m["alpha_pde_ratio"])
        for m in runs:
            rows.append((pattern, f"PINN, α_pde = {m['alpha_pde']:g} ({m['alpha_pde_ratio']:g}×)",
                         m["rel_l2_test_spatial"], m["rel_l2_test_random"], m["residual_rms_grid"]))
        ratio = [m["alpha_pde_ratio"] for m in runs]
        for key, label, mk in (("rel_l2_test_spatial", "PINN, held-out locations", "o-"),
                               ("rel_l2_test_random", "PINN, random held-out points", "s--")):
            ax.plot(ratio, [m[key] for m in runs], mk, label=label, ms=5)

        ref = load(f"{R}/pinn_{pattern}_n{n}_metrics.json")       # original correct-alpha run
        if ref:
            rows.append((pattern, "PINN, correct α (original run)", ref["rel_l2_test_spatial"],
                         ref["rel_l2_test_random"], ref["residual_rms_grid"]))
        for tag, label, color in (("nn", "NN (labels only)", "tab:red"),
                                  ("nn_icbc", "NN + IC/BC", "tab:green")):
            b = load(f"{R}/{tag}_{pattern}_n{n}_metrics.json")
            if b:
                rows.append((pattern, label, b["test_spatial_rel_l2"], b["test_random_rel_l2"], None))
                ax.axhline(b["test_spatial_rel_l2"], color=color, ls=":", lw=1.5,
                           label=f"{label}, held-out locations")
        ax.axvline(1.0, color="gray", lw=0.6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(ratio)
        ax.set_xticklabels([f"{r:g}" for r in ratio])
        ax.minorticks_off()
        ax.set_xlabel("α in PINN residual / true α")
        ax.set_title(f"{pattern} labels, n = {n}")
        ax.grid(True, which="major", alpha=0.3)
    axes[0].set_ylabel("relative L₂ test error")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Misspecified physics: PINN test error vs. diffusivity error (single seed)", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    Path(a.fig).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.fig, dpi=200)

    print("| Labels | Model | Rel. L₂, held-out locations | Rel. L₂, random held-out | Residual RMS (true α) |")
    print("| --- | --- | --- | --- | --- |")
    for pattern, label, s, r, res in rows:
        print(f"| {pattern} | {label} | {s:.2e} | {r:.2e} | {'—' if res is None else f'{res:.2e}'} |")
    print(f"\nsaved {a.fig}")


if __name__ == "__main__":
    main()
