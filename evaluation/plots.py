from pathlib import Path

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

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), constrained_layout=True)
    extent = [x.min(), x.max(), t.min(), t.max()]
    for ax, field, label in zip(
        axes[0], (U_true, U_nn, U_pinn),
        ("Analytical solution", "NN prediction", "PINN prediction")
    ):
        im_temp = ax.imshow(field, origin="lower", aspect="auto", extent=extent,
                            cmap="viridis", vmin=temp_min, vmax=temp_max)
        ax.set_title(label)
        ax.set_xlabel("Spatial coordinate x")
        ax.set_ylabel("Time t")
    fig.colorbar(im_temp, ax=list(axes[0]), label="Temperature u(x, t)", shrink=0.85)

    for ax, err, label in zip(
        axes[1, :2], (error_nn, error_pinn),
        ("NN absolute error", "PINN absolute error")
    ):
        im_err = ax.imshow(err, origin="lower", aspect="auto", extent=extent,
                           cmap="magma", vmin=0, vmax=max(error_max, 1e-12))
        ax.set_title(label)
        ax.set_xlabel("Spatial coordinate x")
        ax.set_ylabel("Time t")
    axes[1, 2].axis("off")
    fig.colorbar(im_err, ax=list(axes[1, :2]), label="Absolute error", shrink=0.85)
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
    fig, ax = plt.subplots(figsize=(6.5, 4.3), constrained_layout=True)
    ax.plot(t, nn_time_error, lw=2, label="NN", color=NN_COLOR)
    ax.plot(t, pinn_time_error, lw=2, label="PINN", color=PINN_COLOR)
    ax.set_xlabel("Time t")
    ax.set_ylabel("Relative L2 error")
    ax.set_title("Temporal accuracy")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    _save(fig, save_path)
    return fig, ax

def spatial_generalization(nn_error, pinn_error, save_path=None):
    values = np.asarray([nn_error, pinn_error], dtype=float)
    fig, ax = plt.subplots(figsize=(5.5, 4.2), constrained_layout=True)
    bars = ax.bar(["NN", "PINN"], values, color=[NN_COLOR, PINN_COLOR], width=0.55)
    ax.set_ylabel("Relative L2 error at held-out positions")
    ax.set_title("Spatial generalization")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values):
        ax.annotate(f"{value:.3g}",
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom")
    _save(fig, save_path)
    return fig, ax

set_plot_style()

