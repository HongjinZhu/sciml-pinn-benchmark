from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from metrics import relative_l2_error

NN_COLOR = "#0072B2"
PINN_COLOR = "#D55E00"
ICBC_COLOR = "#CC79A7"
PHYSICS_COLOR = "#009E73"

def set_plot_style():
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

def _save(fig, save_path):
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches="tight")

def _check_fields(x, t, *fields):
    x, t = np.asarray(x).ravel(), np.asarray(t).ravel()
    expected = (len(t), len(x))
    arrays = [np.asarray(field) for field in fields]
    for field in arrays:
        if field.shape != expected:
            raise ValueError(f"Temperature arrays must have shape {expected} (time, space); got {field.shape}")
    return x, t, arrays

def temperature_heatmaps(x, t, U_true, U_nn, U_pinn, save_path=None, physics_only=None):
    fields = [U_true, U_nn, U_pinn] + ([physics_only] if physics_only is not None else [])
    x, t, fields = _check_fields(x, t, *fields)
    U_true, predictions = fields[0], fields[1:]
    labels = ["NN", "PINN"] + (["PINN, physics only (0 labels)"] if physics_only is not None else [])
    errors = [np.abs(p - U_true) for p in predictions]
    vmin = min(float(p.min()) for p in fields)
    vmax = max(float(p.max()) for p in fields)
    emax = max(1e-12, *(float(e.max()) for e in errors))
    ncols = len(fields)  # three columns normally, four with the physics-only PINN

    fig = plt.figure(figsize=(4.15 * ncols + .7, 7.2), constrained_layout=True)
    gs = fig.add_gridspec(2, ncols + 1, width_ratios=[1] * ncols + [.055])
    temp_axes = [fig.add_subplot(gs[0, j]) for j in range(ncols)]
    err_axes = [fig.add_subplot(gs[1, j]) for j in range(ncols - 1)]
    summary_ax = fig.add_subplot(gs[1, ncols - 1])
    temp_cb = fig.add_subplot(gs[0, ncols])
    err_cb = fig.add_subplot(gs[1, ncols])
    extent = [x.min(), x.max(), t.min(), t.max()]

    for ax, field, title in zip(temp_axes, fields, ["Analytical solution"] + labels):
        temp_im = ax.imshow(field, cmap="viridis", origin="lower", aspect="auto",
                            extent=extent, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Spatial coordinate x")
        ax.set_ylabel("Time t")
    fig.colorbar(temp_im, cax=temp_cb, label="Temperature u(x, t)")

    for ax, err, label in zip(err_axes, errors, labels):
        err_im = ax.imshow(err, cmap="magma", origin="lower", aspect="auto",
                           extent=extent, vmin=0, vmax=emax)
        ax.set_title(f"{label}: absolute error", fontsize=10.5)
        ax.set_xlabel("Spatial coordinate x")
        ax.set_ylabel("Time t")
    fig.colorbar(err_im, cax=err_cb, label="Absolute error")

    summary_ax.axis("off")
    lines = ["Full-grid relative L2 error", ""]
    for label, prediction in zip(labels, predictions):
        lines.append(f"{label}: {relative_l2_error(U_true, prediction):.3e}")
    lines.extend(["", "Maximum absolute error", ""])
    for label, err in zip(labels, errors):
        lines.append(f"{label}: {err.max():.3e}")
    summary_ax.text(.05, .92, "\n".join(lines), va="top", ha="left", fontsize=10,
                    transform=summary_ax.transAxes,
                    bbox=dict(boxstyle="round,pad=.5", facecolor="#f8f8f8", edgecolor="#cccccc"))
    summary_ax.set_title("Error summary", fontsize=10.5)
    _save(fig, save_path)
    return fig, {"temperature": temp_axes, "absolute_error": err_axes, "summary": summary_ax}


def data_efficiency(obs_counts, nn_errors, pinn_errors, save_path=None,
                    sampling_label=None, physics_only=None):
    counts = np.asarray(obs_counts, dtype=int).ravel()
    nn_errors, pinn_errors = np.asarray(nn_errors, dtype=float), np.asarray(pinn_errors, dtype=float)
    if counts.size == 0 or nn_errors.shape != counts.shape or pinn_errors.shape != counts.shape:
        raise ValueError("Observation counts and both error arrays must be matching, nonempty 1D arrays")
    if (counts <= 0).any() or len(np.unique(counts)) != len(counts):
        raise ValueError("Labeled observation counts must be positive and unique")
    order = np.argsort(counts)
    counts, nn_errors, pinn_errors = counts[order], nn_errors[order], pinn_errors[order]

    fig, ax = plt.subplots(figsize=(7.1, 4.6), constrained_layout=True)
    if physics_only is None:
        xp = counts
        ax.set_xticks(counts)
    else:
        xp = np.arange(1, len(counts) + 1)
        ax.set_xticks([0, *xp], ["0*", *map(str, counts)])
        if not np.isfinite(physics_only) or physics_only <= 0:
            raise ValueError("Physics-only relative L2 error must be finite and positive")
        ax.scatter(0, physics_only, marker="D", s=83, zorder=5,
                   color=PHYSICS_COLOR, label="PINN (physics only; 0 labels)")
        ax.axvline(.5, color="gray", lw=1, ls="--", alpha=.55)
        ax.set_xlim(-.45, len(counts) + .45)
        ax.set_yscale("log")
    ax.plot(xp, nn_errors, "o-", lw=2, color=NN_COLOR, label="NN")
    ax.plot(xp, pinn_errors, "s-", lw=2, color=PINN_COLOR, label="PINN")
    ax.set_xlabel("Number of labeled observations" + (" (* physics-only reference)" if physics_only is not None else ""))
    ax.set_ylabel("Relative L2 error" + (" (log scale)" if physics_only is not None else ""))
    ax.set_title("Data efficiency" + (f" — {sampling_label}" if sampling_label else ""))
    ax.grid(axis="y", which="both", alpha=.23)
    ax.legend(frameon=False)
    _save(fig, save_path)
    return fig, ax


def temporal_accuracy(t, nn_time_error, pinn_time_error, save_path=None, physics_only=None,
                      nn_icbc=None):
    t, nn_time_error, pinn_time_error = [np.asarray(z).ravel() for z in
                                         (t, nn_time_error, pinn_time_error)]
    if not (len(t) == len(nn_time_error) == len(pinn_time_error)):
        raise ValueError("Temporal errors and time coordinates must have matching lengths")
    if physics_only is not None and len(np.asarray(physics_only).ravel()) != len(t):
        raise ValueError("Physics-only temporal error must match time coordinates")
    if nn_icbc is not None and len(np.asarray(nn_icbc).ravel()) != len(t):
        raise ValueError("NN + IC/BC temporal error must match time coordinates")
    fig, ax = plt.subplots(figsize=(7.1, 4.6), constrained_layout=True)
    curves = [(nn_time_error, "NN", NN_COLOR)]
    if nn_icbc is not None:
        curves.append((np.asarray(nn_icbc).ravel(), "NN + IC/BC", ICBC_COLOR))
    curves.append((pinn_time_error, "PINN", PINN_COLOR))
    if physics_only is not None:
        curves.append((np.asarray(physics_only).ravel(), "PINN (physics only; 0 labels)", PHYSICS_COLOR))
    for yy, label, color in curves:
        yy = np.where(np.isfinite(yy) & (yy > 0), yy, np.nan)
        ax.plot(t, yy, lw=2, color=color, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("Time t")
    ax.set_ylabel("Relative L2 error (log scale)")
    ax.set_title("Temporal accuracy at held-out spatial locations")
    ax.grid(axis="y", which="both", alpha=.23)
    if len(curves) > 3:  # four curves leave no free corner; put the legend under the axis
        fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="outside lower center", ncols=2)
    else:
        ax.legend(frameon=False)
    _save(fig, save_path)
    return fig, ax


def spatial_generalization(nn_error, pinn_error, save_path=None, physics_only=None, n_labels=None,
                           nn_icbc=None):
    names, colors = ["NN", "PINN"], [NN_COLOR, PINN_COLOR]
    values = [nn_error, pinn_error]
    if nn_icbc is not None:
        names.insert(1, "NN + IC/BC")
        colors.insert(1, ICBC_COLOR)
        values.insert(1, nn_icbc)
    if physics_only is not None:
        values.append(physics_only)
    values = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("Spatial relative L2 errors must be positive and finite for log-scale plotting")
    label_desc = f"{int(n_labels)} labels" if n_labels is not None else "labeled"
    labels = [f"{name}\n{label_desc}" for name in names] if physics_only is not None else names
    if physics_only is not None:
        labels += ["PINN physics only\n0 labels"]
        colors += [PHYSICS_COLOR]
    fig, ax = plt.subplots(figsize=(4.6 + 1.15 * (len(values) - 1), 4.4), constrained_layout=True)
    for i, (v, c) in enumerate(zip(values, colors)):
        ax.scatter(i, v, s=90, color=c, zorder=3)
        ax.annotate(f"{v:.3e}", (i, v), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=10)
    ax.set_xticks(np.arange(len(values)), labels)
    ax.set_xlim(-.5, len(values) - .5)
    ax.set_ylim(values.min() * .32, values.max() * 2.5)
    ax.set_yscale("log")
    ax.set_ylabel("Relative L2 error (log scale)")
    ax.set_title("Spatial generalization: held-out locations")
    ax.grid(axis="y", which="both", alpha=.25)
    _save(fig, save_path)
    return fig, ax

set_plot_style()