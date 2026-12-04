"""Generate and verify the shared reference data and split for the 1D heat equation.

Writes one .npz file that both the standard NN and the PINN load, plus a
figure of the temperature profile at t = 0, 0.5, and 1.

Layout of the saved arrays
--------------------------
x, t          : (nx,), (nt,) grid axes on [0, 1]
u             : (nx, nt) analytical solution, u[i, j] = u(x[i], t[j])
x_flat, t_flat, u_flat : (nx * nt,) flattened in C order, so flat index
                k = i * nt + j  <->  (x[i], t[j])
All split arrays hold flat indices k into the *_flat arrays.

Split
-----
test_x_idx        : indices into x of held-out interior spatial locations
test_spatial_idx  : every (x, t) point at those locations (all times)
test_random_idx   : random held-out points at the remaining locations
val_idx           : random validation points at the remaining locations
train_pool_idx    : everything left, in a fixed shuffled order
train_idx         : the labeled training points = train_pool_idx[:n_train]

Because train_pool_idx is shuffled once, other label budgets are nested
prefixes of it (train_pool_idx[:50], [:500], [:1000]).

Fixed-sensor pattern
--------------------
sensor_x_idx      : indices into x of the sensor locations, spread along
                    the rod (interior, never a held-out test location)
train_sensor_idx  : labeled points at those sensors, taken from
                    train_pool_idx so the validation and test sets are
                    untouched. Each sensor contributes its first n_times
                    points in pool order (i.e. random times). The array is
                    ordered one reading per sensor at a time, so
                    train_sensor_idx[:50] keeps 10 times per sensor and is
                    the matching 50-label set.

Label noise
-----------
noise_z           : (nx * nt,) one fixed standard-normal draw per grid point
noise_scale       : standard deviation of u over the whole grid
A noisy label at flat index k and noise level p (0.05 for 5%) is
    u_flat[k] + p * noise_scale * noise_z[k]
Every model, label set, and noise level reads the same draw, so runs are
paired: the 1%, 5%, and 10% labels differ only by the scale factor. The
draw uses its own random stream and leaves the split unchanged. Only
training labels get noise; scoring always uses the clean u.
"""

import argparse
from pathlib import Path

import numpy as np


def analytical_solution(x, t, alpha):
    return np.exp(-alpha * np.pi**2 * t) * np.sin(np.pi * x)


def make_grid(alpha, nx=100, nt=100):
    x = np.linspace(0, 1, nx)
    t = np.linspace(0, 1, nt)
    X, T = np.meshgrid(x, t, indexing="ij")
    u = analytical_solution(X, T, alpha)
    return x, t, X, T, u


def verify_reference(x, t, u, alpha, tol=1e-12):
    nx, nt = len(x), len(t)
    assert u.shape == (nx, nt)
    assert u.size == 10_000, f"expected 10,000 samples, got {u.size}"

    ic_err = np.abs(u[:, 0] - np.sin(np.pi * x)).max()
    assert ic_err < tol, f"t=0 slice deviates from sin(pi x) by {ic_err:.2e}"

    bc_left = np.abs(u[0, :]).max()
    bc_right = np.abs(u[-1, :]).max()
    assert bc_left < tol and bc_right < tol, (bc_left, bc_right)

    # The peak amplitude must decay monotonically as exp(-alpha pi^2 t).
    peak = u.max(axis=0)
    assert np.all(np.diff(peak) < 0), "profile does not decay monotonically"

    print(f"grid: {nx} x {nt} = {u.size} coordinate pairs")
    print(f"max |u(x,0) - sin(pi x)| = {ic_err:.2e}")
    print(f"max |u(0,t)| = {bc_left:.2e}, max |u(1,t)| = {bc_right:.2e}")
    print(f"peak temperature: t=0 {peak[0]:.4f} -> t=1 {peak[-1]:.4f} "
          f"(exp(-alpha pi^2) = {np.exp(-alpha * np.pi**2):.4f})")


def make_split(nx, nt, seed, n_test_x=10, n_test_random=1000, n_val=1000,
               n_train=100):
    rng = np.random.default_rng(seed)
    flat = np.arange(nx * nt).reshape(nx, nt)

    # 1. Hold out whole interior x locations (never the two endpoints).
    test_x_idx = np.sort(rng.choice(np.arange(1, nx - 1), n_test_x, replace=False))
    test_spatial_idx = flat[test_x_idx, :].ravel()

    # 2. Reserve random test and validation points from what remains.
    remaining = np.setdiff1d(flat.ravel(), test_spatial_idx)
    perm = rng.permutation(remaining)
    test_random_idx = np.sort(perm[:n_test_random])
    val_idx = np.sort(perm[n_test_random:n_test_random + n_val])

    # 3. Only then draw labeled training points from the leftover pool.
    train_pool_idx = perm[n_test_random + n_val:]
    train_idx = train_pool_idx[:n_train]

    return dict(test_x_idx=test_x_idx, test_spatial_idx=test_spatial_idx,
                test_random_idx=test_random_idx, val_idx=val_idx,
                train_pool_idx=train_pool_idx, train_idx=train_idx)


def make_sensor_split(split, x, nt, n_sensors=5, n_times=20):
    """Pick labeled points at a few fixed x locations from the existing pool.

    Uses no random numbers: the times at each sensor are the first n_times
    pool points at that location, in the pool's already-shuffled order.
    """
    nx = len(x)
    eligible = np.setdiff1d(np.arange(1, nx - 1), split["test_x_idx"])
    targets = np.arange(1, n_sensors + 1) / (n_sensors + 1)
    sensor_x_idx = np.array([eligible[np.abs(x[eligible] - g).argmin()]
                             for g in targets])
    assert len(np.unique(sensor_x_idx)) == n_sensors

    pool = split["train_pool_idx"]
    per_sensor = [pool[pool // nt == i][:n_times] for i in sensor_x_idx]
    short = [len(p) for p in per_sensor if len(p) < n_times]
    assert not short, f"pool has too few times at a sensor: {short}"

    # (n_times, n_sensors) -> flat, so any prefix of 5k points is balanced.
    train_sensor_idx = np.stack(per_sensor, axis=1).ravel()
    return dict(sensor_x_idx=sensor_x_idx, train_sensor_idx=train_sensor_idx)


def verify_sensor_split(split, x, t):
    nt = len(t)
    sensors, idx = split["sensor_x_idx"], split["train_sensor_idx"]
    n_sensors = len(sensors)
    assert len(np.unique(idx)) == len(idx)
    assert np.isin(idx, split["train_pool_idx"]).all()
    for name in ("test_spatial_idx", "test_random_idx", "val_idx"):
        assert not np.isin(idx, split[name]).any(), f"sensor labels overlap {name}"
    assert not np.isin(sensors, split["test_x_idx"]).any()
    assert sensors.min() > 0 and sensors.max() < len(x) - 1
    # Every prefix of whole rounds holds the same number of times per sensor.
    for n in (len(idx) // 2, len(idx)):
        loc, counts = np.unique(idx[:n] // nt, return_counts=True)
        assert np.array_equal(loc, np.sort(sensors)), "labels off the sensors"
        assert (counts == n // n_sensors).all(), counts

    for i in sensors:
        times = np.sort(t[idx[idx // nt == i] % nt])
        print(f"sensor x[{i:2d}] = {x[i]:.4f}: {len(times)} times, "
              f"t in [{times[0]:.3f}, {times[-1]:.3f}]")


def make_noise(u, seed):
    # Separate stream from the split's rng, so adding noise cannot move the split.
    rng = np.random.default_rng([seed, 1])
    return dict(noise_z=rng.standard_normal(u.size), noise_scale=u.std())


def verify_split(split, nx, nt):
    parts = [split[k] for k in
             ("test_spatial_idx", "test_random_idx", "val_idx", "train_pool_idx")]
    joined = np.concatenate(parts)
    assert len(np.unique(joined)) == len(joined) == nx * nt, "split is not a partition"
    assert np.isin(split["train_idx"], split["train_pool_idx"]).all()

    held_out_x = set(split["test_x_idx"].tolist())
    assert 0 not in held_out_x and nx - 1 not in held_out_x
    for name in ("train_pool_idx", "val_idx", "test_random_idx"):
        assert not held_out_x & set((split[name] // nt).tolist()), (
            f"{name} touches a held-out x location")

    for name, idx in split.items():
        print(f"{name:17s} {len(idx):5d}")


def plot_profiles(x, t, u, alpha, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for target in (0.0, 0.5, 1.0):
        j = int(np.abs(t - target).argmin())
        ax.plot(x, u[:, j], label=f"t = {t[j]:.3f}")
    ax.set_xlabel("x")
    ax.set_ylabel("u(x, t)")
    ax.set_title(f"Analytical solution, alpha = {alpha}")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--alpha", type=float, default=0.1, help="thermal diffusivity")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-train", type=int, default=100)
    p.add_argument("--n-sensors", type=int, default=5)
    p.add_argument("--sensor-times", type=int, default=20,
                   help="labeled times per sensor")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--fig", type=Path, default=Path("figures/reference_profiles.png"))
    args = p.parse_args()

    out = args.out or Path(f"data/heat1d_alpha{args.alpha:g}_seed{args.seed}.npz")

    x, t, X, T, u = make_grid(args.alpha)
    verify_reference(x, t, u, args.alpha)

    split = make_split(len(x), len(t), args.seed, n_train=args.n_train)
    split.update(make_sensor_split(split, x, len(t), args.n_sensors,
                                   args.sensor_times))
    verify_split(split, len(x), len(t))
    verify_sensor_split(split, x, t)

    noise = make_noise(u, args.seed)
    print(f"noise_scale = std(u) = {noise['noise_scale']:.4f}; "
          f"noise_z mean {noise['noise_z'].mean():+.3f}, std {noise['noise_z'].std():.3f}")

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, alpha=args.alpha, seed=args.seed, x=x, t=t, u=u,
             x_flat=X.ravel(), t_flat=T.ravel(), u_flat=u.ravel(), **split,
             **noise)
    print(f"saved {out}")

    plot_profiles(x, t, u, args.alpha, args.fig)


if __name__ == "__main__":
    main()
