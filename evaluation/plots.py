from pathlib import Path
from metrics import relative_l2_error

import matplotlib.pyplot as plt
import numpy as np

NN_COLOR = "#0072B2"
PINN_COLOR = "#D55E00"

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
        fig.savefig(path, dpi=300, bbox_inches='tight')

def _check_fields(x, t, U_true, U_nn, U_pinn):
    x = np.asarray(x).ravel()
    t = np.asarray(t).ravel()
    arrays = [np.asarray(U) for U in (U_true, U_nn, U_pinn)]
    expected = (len(t), len(x))
    if any(U.shape != expected for U in arrays):
        raise ValueError(f'All temperature arrays must have shape {expected} (time, shape).')
    return x, t, arrays

def temperature_heatmaps(x, t, U_true, U_nn, U_pinn, save_path=None):
    x, t, (U_true, U_nn, U_pinn) = _check_fields(x, t, U_true, U_nn, U_pinn)
    error_nn = np.abs(U_nn - U_true)
    error_pinn = np.abs(U_pinn - U_true)
    temp_min = min(U.min() for U in (U_true, U_nn, U_pinn))
    temp_max = max(U.max() for U in (U_true, U_nn, U_pinn))
    error_max = max(error_nn.max(), error_pinn.max())
    fig = plt.figure(figsize=(13.2, 7.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.06])
    ax_true = fig.add_subplot(gs[0, 0])
    ax_nn = fig.add_subplot(gs[0, 1])
    ax_pinn = fig.add_subplot(gs[0, 2])
    cax_temp = fig.add_subplot(gs[0, 3])
    ax_err_nn = fig.add_subplot(gs[1, 0])
    ax_err_pinn = fig.add_subplot(gs[1, 1])
    ax_summary = fig.add_subplot(gs[1, 2])
    cax_err = fig.add_subplot(gs[1, 3])
    extent = [x.min(), x.max(), t.min(), t.max()]
    temp_axes = [ax_true, ax_nn, ax_pinn]
    temp_fields = [U_true, U_nn, U_pinn]
    temp_titles = ["Analytical solution", "NN prediction", "PINN prediction"]
    for ax, field, title in zip(temp_axes, temp_fields, temp_titles):
        im_temp = ax.imshow(
            field,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap="viridis",
            vmin=temp_min,
            vmax=temp_max,
        )
        ax.set_title(title)
        ax.set_xlabel("Spatial coordinate x")
        ax.set_ylabel("Time t")
    cb_temp = fig.colorbar(im_temp, cax=cax_temp)
    cb_temp.set_label("Temperature u(x, t)")
    err_axes = [ax_err_nn, ax_err_pinn]
    err_fields = [error_nn, error_pinn]
    err_titles = ["NN absolute error", "PINN absolute error"]
    for ax, field, title in zip(err_axes, err_fields, err_titles):
        im_err = ax.imshow(
            field,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap="magma",
            vmin=0,
            vmax=error_max,
        )
        ax.set_title(title)
        ax.set_xlabel("Spatial coordinate x")
        ax.set_ylabel("Time t")
    cb_err = fig.colorbar(im_err, cax=cax_err)
    cb_err.set_label("Absolute error")
    ax_summary.axis("off")
    nn_rel = relative_l2_error(U_true, U_nn)
    pinn_rel = relative_l2_error(U_true, U_pinn)
    summary = (
        "Error summary\n"
        "────────────\n"
        f"NN relative L2:    {nn_rel:.3e}\n"
        f"PINN relative L2:  {pinn_rel:.3e}\n\n"
        f"NN mean abs error:   {error_nn.mean():.3e}\n"
        f"PINN mean abs error: {error_pinn.mean():.3e}\n\n"
        f"NN max abs error:    {error_nn.max():.3e}\n"
        f"PINN max abs error:  {error_pinn.max():.3e}"
    )
    ax_summary.text(
        0.03,
        0.95,
        summary,
        transform=ax_summary.transAxes,
        va="top",
        ha="left",
        fontsize=10.5,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8f8f8", edgecolor="#cccccc"),
    )
    ax_summary.set_title("Comparison summary")
    axes = {
        "true": ax_true,
        "nn": ax_nn,
        "pinn": ax_pinn,
        "err_nn": ax_err_nn,
        "err_pinn": ax_err_pinn,
        "summary": ax_summary,
    }
    _save(fig, save_path)
    return fig, axes

def data_efficiency(obs_counts, nn_errors, pinn_errors, save_path=None, sampling_label=None):
    counts = np.asarray(obs_counts)
    nn_errors = np.asarray(nn_errors)
    pinn_errors = np.asarray(pinn_errors)
    if counts.ndim != 1 or any(v.shape != counts.shape for v in (nn_errors, pinn_errors)):
        raise ValueError("Observation counts and both error arrays must be matching 1D arrays.")
    order = np.argsort(counts)
    fig, ax = plt.subplots(figsize=(6.5, 4.3), constrained_layout=True)
    ax.plot(counts[order], nn_errors[order], "o-", lw=2, label="NN", color=NN_COLOR)
    ax.plot(counts[order], pinn_errors[order], "s-", lw=2, label="PINN", color=PINN_COLOR)
    ax.set_xlabel("Number of labeled observations")
    ax.set_ylabel("Relative L2 error")
    ax.set_title("Data efficiency" + (f" — {sampling_label}" if sampling_label else ""))
    ax.set_xticks(counts[order])
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    _save(fig, save_path)
    return fig, ax

def temporal_accuracy(t, nn_time_error, pinn_time_error, save_path=None):
    t = np.asarray(t).ravel()
    nn_time_error = np.asarray(nn_time_error).ravel()
    pinn_time_error = np.asarray(pinn_time_error).ravel()
    if not (len(t) == len(nn_time_error) == len(pinn_time_error)):
        raise ValueError("Time coordinates and temporal error arrays must have matching lengths.")
    eps = 1e-12
    nn_plot = np.clip(nn_time_error, eps, None)
    pinn_plot = np.clip(pinn_time_error, eps, None)
    fig, ax = plt.subplots(figsize=(6.7, 4.4), constrained_layout=True)
    ax.plot(t, nn_plot, lw=2, label="NN", color=NN_COLOR)
    ax.plot(t, pinn_plot, lw=2, label="PINN", color=PINN_COLOR)
    ax.set_yscale("log")
    ax.set_xlabel("Time t")
    ax.set_ylabel("Relative L2 error (log scale)")
    ax.set_title("Temporal accuracy")
    ax.grid(True, which="both", axis="y", alpha=0.25)
    ax.legend(frameon=False)
    _save(fig, save_path)
    return fig, ax

def spatial_generalization(nn_error, pinn_error, save_path=None):
    values = np.asarray([nn_error, pinn_error], dtype=float)
    labels = ["NN", "PINN"]
    xpos = np.arange(len(labels))
    plot_values = np.clip(values, 1e-12, None)
    fig, ax = plt.subplots(figsize=(5.8, 4.3), constrained_layout=True)
    ax.plot(xpos, plot_values, color="#888888", lw=1.5, zorder=1)
    ax.scatter(xpos[0], plot_values[0], s=90, color=NN_COLOR, label="NN", zorder=2)
    ax.scatter(xpos[1], plot_values[1], s=90, color=PINN_COLOR, label="PINN", zorder=2)
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels)
    ax.set_yscale("log")
    ax.set_ylabel("Relative L2 error at held-out positions (log scale)")
    ax.set_title("Spatial generalization")
    ax.grid(True, which="both", axis="y", alpha=0.25)
    for x0, val in zip(xpos, values):
        ax.annotate(
            f"{val:.3e}",
            xy=(x0, max(val, 1e-12)),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    _save(fig, save_path)
    return fig, ax

set_plot_style()

