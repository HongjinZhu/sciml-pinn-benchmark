"""Train the standard (purely supervised) MLP baseline on the shared split.

Loads the .npz written by generate_data.py, fits (x, t) -> u with MSE on the
labeled training points, and exports predictions on both held-out sets with
their coordinates and reference temperatures.

Run `python train_nn.py --sanity-check` first: it only checks that the
network can memorize a tiny batch.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


class MLP(nn.Module):
    """(x, t) -> u. The PINN should reuse this architecture."""

    def __init__(self, hidden=50, depth=4):
        super().__init__()
        layers, width = [], 2
        for _ in range(depth):
            layers += [nn.Linear(width, hidden), nn.Tanh()]
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, xt):
        return self.net(xt)


def load_points(data, idx):
    xt = np.stack([data["x_flat"][idx], data["t_flat"][idx]], axis=1)
    u = data["u_flat"][idx][:, None]
    return (torch.tensor(xt, dtype=torch.float32),
            torch.tensor(u, dtype=torch.float32))


def training_indices(data, pattern, n_train):
    """The labeled points for one experiment; the PINN must use the same ones."""
    source = data["train_pool_idx" if pattern == "random" else "train_sensor_idx"]
    if n_train > len(source):
        raise SystemExit(f"{pattern} pattern has only {len(source)} labels")
    if pattern == "sensor" and n_train % len(data["sensor_x_idx"]):
        raise SystemExit("--n-train must be a multiple of the number of sensors")
    return source[:n_train]


def training_labels(data, idx, noise):
    """Labels for the training points at noise level `noise` (0.05 = 5%).

    Uses the fixed draw stored in the data file, so the NN and the PINN get
    identical noisy labels. Validation and test labels stay clean.
    """
    u = data["u_flat"][idx]
    if noise:
        u = u + noise * float(data["noise_scale"]) * data["noise_z"][idx]
    return u


def default_name(pattern, n_train, noise):
    name = f"nn_{pattern}_n{n_train}"
    return name + (f"_noise{noise * 100:g}pct" if noise else "")


def rel_l2(pred, true):
    return float(np.linalg.norm(pred - true) / np.linalg.norm(true))


def fit(model, xt, u, steps, lr, xt_val=None, u_val=None, log_every=0):
    """Full-batch Adam. Returns the weights with the best validation MSE
    (or the final weights when no validation set is given)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best_val, best_state = float("inf"), None
    for step in range(1, steps + 1):
        opt.zero_grad()
        loss = loss_fn(model(xt), u)
        loss.backward()
        opt.step()
        if xt_val is not None and (step % 100 == 0 or step == steps):
            with torch.no_grad():
                val = loss_fn(model(xt_val), u_val).item()
            if val < best_val:
                best_val = val
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            if log_every and step % log_every == 0:
                print(f"step {step:6d}  train mse {loss.item():.3e}  val mse {val:.3e}")
    if best_state is not None:
        model.load_state_dict(best_state)
    return loss.item(), best_val


def sanity_check(data, args):
    """A healthy model and training loop must drive the loss on 8 points to ~0."""
    torch.manual_seed(args.seed)
    xt, u = load_points(data, data["train_idx"][:8])
    model = MLP(args.hidden, args.depth)
    loss, _ = fit(model, xt, u, steps=3000, lr=args.lr)
    print(f"tiny-batch (8 points) final mse: {loss:.3e}")
    assert loss < 1e-6, "model failed to fit a tiny batch"
    print("sanity check passed")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", type=Path, default=Path("data/heat1d_alpha0.1_seed0.npz"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--pattern", choices=("random", "sensor"), default="random",
                   help="random: train_pool_idx[:n]; sensor: train_sensor_idx[:n]")
    p.add_argument("--n-train", type=int, default=100)
    p.add_argument("--noise", type=float, default=0.0,
                   help="label noise level as a fraction of std(u), e.g. 0.05")
    p.add_argument("--name", default=None,
                   help="default nn_<pattern>_n<n-train>[_noise<pct>pct]")
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=50)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--seed", type=int, default=0, help="model init seed")
    p.add_argument("--sanity-check", action="store_true")
    args = p.parse_args()

    data = np.load(args.data)
    if args.sanity_check:
        sanity_check(data, args)
        return

    name = args.name or default_name(args.pattern, args.n_train, args.noise)
    train_idx = training_indices(data, args.pattern, args.n_train)

    torch.manual_seed(args.seed)
    xt_train, _ = load_points(data, train_idx)
    train_u = training_labels(data, train_idx, args.noise)
    u_train = torch.tensor(train_u[:, None], dtype=torch.float32)
    xt_val, u_val = load_points(data, data["val_idx"])
    print(f"training on {len(u_train)} labels, validating on {len(u_val)}")

    model = MLP(args.hidden, args.depth)
    start = time.perf_counter()
    train_mse, val_mse = fit(model, xt_train, u_train, args.steps, args.lr,
                             xt_val, u_val, log_every=2000)
    train_time = time.perf_counter() - start

    export, metrics = {}, {}
    for split in ("test_random", "test_spatial"):
        idx = data[f"{split}_idx"]
        xt, u = load_points(data, idx)
        start = time.perf_counter()
        with torch.no_grad():
            pred = model(xt).numpy()[:, 0]
        metrics[f"{split}_inference_s"] = time.perf_counter() - start
        true = data["u_flat"][idx]
        export[f"{split}_idx"] = idx
        export[f"{split}_x"] = data["x_flat"][idx]
        export[f"{split}_t"] = data["t_flat"][idx]
        export[f"{split}_u_true"] = true
        export[f"{split}_u_pred"] = pred
        metrics[f"{split}_rel_l2"] = rel_l2(pred, true)

    export["train_idx"] = train_idx
    export["train_u"] = train_u  # the labels actually trained on
    with torch.no_grad():
        fit_pred = model(xt_train).numpy()[:, 0]
    clean = data["u_flat"][train_idx]
    metrics.update(
        noise=args.noise, noise_sigma=args.noise * float(data["noise_scale"]),
        train_label_rel_l2=rel_l2(train_u, clean),  # noise in the labels
        train_fit_rel_l2_clean=rel_l2(fit_pred, clean),  # model vs clean truth
    )
    if args.pattern == "sensor":
        metrics["sensor_x"] = data["x"][data["sensor_x_idx"]].tolist()
    metrics.update(
        model="nn", pattern=args.pattern, data=str(args.data),
        alpha=float(data["alpha"]),
        split_seed=int(data["seed"]), model_seed=args.seed,
        n_train=len(u_train), steps=args.steps, lr=args.lr,
        hidden=args.hidden, depth=args.depth,
        final_train_mse=train_mse, best_val_mse=val_mse, train_time_s=train_time,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_dir / f"{name}_predictions.npz", **export)
    torch.save(model.state_dict(), args.out_dir / f"{name}_model.pt")
    (args.out_dir / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"train time {train_time:.1f}s")
    print(f"relative L2  random test: {metrics['test_random_rel_l2']:.4f}  "
          f"held-out x locations: {metrics['test_spatial_rel_l2']:.4f}")
    print(f"saved results to {args.out_dir}/{name}_*")


if __name__ == "__main__":
    main()
