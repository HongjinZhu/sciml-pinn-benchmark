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
    p.add_argument("--name", default="nn_random_n100")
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

    torch.manual_seed(args.seed)
    xt_train, u_train = load_points(data, data["train_idx"])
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

    metrics.update(
        model="nn", data=str(args.data), alpha=float(data["alpha"]),
        split_seed=int(data["seed"]), model_seed=args.seed,
        n_train=len(u_train), steps=args.steps, lr=args.lr,
        hidden=args.hidden, depth=args.depth,
        final_train_mse=train_mse, best_val_mse=val_mse, train_time_s=train_time,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_dir / f"{args.name}_predictions.npz", **export)
    torch.save(model.state_dict(), args.out_dir / f"{args.name}_model.pt")
    (args.out_dir / f"{args.name}_metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"train time {train_time:.1f}s")
    print(f"relative L2  random test: {metrics['test_random_rel_l2']:.4f}  "
          f"held-out x locations: {metrics['test_spatial_rel_l2']:.4f}")
    print(f"saved results to {args.out_dir}/{args.name}_*")


if __name__ == "__main__":
    main()
